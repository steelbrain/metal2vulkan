//! The submit thread: each queue's FIFO of command buffers, the holds at event waits, the groups
//! held while a queue's earlier submissions run, the upload that goes ahead of later commits, and
//! the submissions it passes to `vkQueueSubmit2`. docs/runtime/QUEUES.md says when a command buffer
//! goes, what a group holds and what sends it, and why; this names what holds it.
//!
//! While a queue has room ([`room`]), each of its command buffers goes with the ones already
//! committed and ready behind it that its group takes, each the next staged in commit order
//! ([`WorkState::takes_next`]). Without room, a group of at most [`GROUP`] is held; one it does not
//! take waits in the queue's list, not staged, with the queue's later commits behind it, each
//! scheduled there once its waits are met ([`WorkState::hold`]). A round of the completion thread
//! sees no completion until it ends, and sends nothing. The host's wait for a command buffer sends
//! what is held up to it ([`Work::send`]), and a command buffer of another queue that waits on a
//! fence one of the group updates sends the group as it goes (`crate::fence`).
//!
//! A command buffer joins a group while the members' expected GPU runs, summed, stay within
//! [`GROUP_RUN`], and at most [`UNSEEN_JOINS`] join while none of the queue's retires. A segment
//! that signals an event ends its group, so a command buffer that signals waits unstaged until its
//! queue has room for it ([`Awaits::Room`]): a signal staged is one its waiters take as submitted.
//! One that waits on a semaphore leads a new group, the one held going first.
//!
//! A command buffer with commands the CPU can name only once the GPU has run those before them
//! (`crate::later`) is held at their segment as at an event's wait, until its own part before it,
//! which ends its group, is seen complete ([`Awaits::Part`]). The thread then records them, with the
//! work lock let go.
//!
//! A group is one submission with one signal of the progress semaphore, or, past [`GROUP_RUN`] as
//! it goes, member by member one a member; its queue counts it one submission in flight. Uploads
//! the host waits for that go with a group ([`Work::flush`]) end a batch of their own ahead of the
//! group's, in the same `vkQueueSubmit2`, with a signal of their own, the value below the group's,
//! so that wait waits for none of the group's command buffers; where they use memory another API
//! shares, they go as a part of their own in that call, which acquires that memory at its head and
//! releases at its end what the group's first part does not use, ahead of that part, which acquires
//! only what they did not.
//!
//! A command buffer that takes no submission of its own (one with nothing for the GPU that no
//! copy-in waits for, or one ended with an error) and finds a group held joins it, and the group
//! goes at once: what it retires behind is then submitted, so its completion waits on nothing that
//! only a later completion or wait would send.
//!
//! An upload is numbered as the commit that ended its calls ([`WorkState::current`]), and goes
//! ahead of everything in the first submission whose command buffers' last was committed at or
//! after that number, as a copy-in does (`crate::capture`): what each submission carries follows
//! the program's calls and commits and the submission's command buffers alone, whenever the submit
//! thread takes it. The uploads not yet submitted are bounded by [`UPLOAD_ENTRIES`] calls and
//! [`UPLOAD_BYTES`] of memory they alone keep, and the release of an object one of them holds has
//! them go at once ([`Work::release`]). A new texture's move to its home layout holds nothing until
//! the submission that takes the upload of its commit, which records the moves of every upload it
//! takes in one barrier where the textures still live. Copies stage their bytes in the device's
//! staging regions ([`crate::staging`]), which a lock of their own guards ([`Staging`]): a copy
//! takes its span under it alone, and the work lock once, to record its copy; the uploads go
//! without a wait once their copies' spans take half a region. The copies of `replaceRegion` calls
//! with nothing else recorded between them share their two barriers (`crate::replaces`), and those
//! into textures held as their blocks the two around the unpacks behind them, at the upload's end
//! ([`crate::texture::blocks`]).
//!
//! A command buffer's commit takes the ranges named and not yet taken of the Managed buffers its
//! encoders name ([`crate::capture`]): its copy-in, GPU copies from the consumers' blocks into the
//! device copies, waits at that commit's number, and the first submission of a command buffer
//! numbered at or after it takes it, ahead of that command buffer's first segment and outside its
//! waits.

use crate::agreed::Agreed;
use crate::alias;
use crate::buffer::{BufferInner, BufferObject, DeviceCopy};
use crate::capture::{self, Captured, Changes, CopyIn, Modified};
use crate::coherence::{self, Point, Range, Ranges};
use crate::command::{self, CbInner, CommandBufferError, DeviceLoss, Pending, Segment};
use crate::command_states::Uncommitted;
use crate::complete::{self, Told};
use crate::counters::{home_moves, Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::either;
use crate::error::{Error, Refusal};
use crate::event::EventInner;
use crate::fault::{self, LossMetBy, Timed};
use crate::fill;
use crate::floor::DriverBug;
use crate::handed::{self, Hand, Handed, Owed};
use crate::later;
use crate::memory::{Block, BlockId, Due, Loose, Pass, Wake, QUIET_NANOS};
use crate::over::{self, Leans, PrivateOvers, Sides};
use crate::queue::QueueInner;
use crate::record::{self, Reach, Recorder};
use crate::replaces::{Replace, Replaces};
use crate::staging::{At, Oldest, Region, Stage, BAND_LEN, REGIONS, REGION_LEN};
use crate::texture::blocks::{self, Boxed, Unpacks};
use crate::texture::{Homing, Image, OverCopy, Restoring, TextureInner, TextureObject, Zeroing};
use crate::tiled;
use crate::times;
use crate::unsubmitted::{self, By, Spent, UnsubmittedCause};
use ash::vk;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

/// The command buffers one submission ends at most. A larger group is fewer submissions, until
/// the group grows past what a completion can release: on the UHD 630, sixteen ran a burst of 160
/// command buffers in half the time no bound did, measured with a probe build of the runtime.
pub(crate) const GROUP: usize = 16;

/// The most expected GPU run, in nanoseconds, of the command buffers one group holds, summed, and
/// of a queue's submissions behind its oldest not seen complete ([`room`]): 16 ms, under one frame
/// at 60 Hz. Each command buffer's expected run is its queue's (`QueueInner::expected_run`), from
/// the GPU times of the queue's command buffers as they retire. Command buffers each within the
/// driver's job timeout may pass it summed in one job.
pub(crate) const GROUP_RUN: u64 = 16_000_000;

/// The bytes copied into Managed buffers' device copies ahead of a command buffer
/// ([`Work::capture`]) that count as [`GROUP_RUN`] in its expected run, fewer in proportion
/// ([`copied_run`]), as no GPU time tells what such a copy takes; and the most that one submission
/// copies: a larger capture is cut into pieces of it (`crate::capture`), two of them in flight.
/// docs/runtime/QUEUES.md names the measurement.
pub(crate) const COPY_RUN: u64 = 16 << 20;

/// The GPU run, in nanoseconds, that `bytes` copied ahead of a command buffer add to its expected
/// run ([`COPY_RUN`]).
pub(crate) fn copied_run(bytes: u64) -> u64 {
    bytes.saturating_mul(GROUP_RUN) / COPY_RUN
}

/// The most command buffers that join one group while none of their queue's retires with its GPU
/// times: they join on an expected run no completion has updated, so a program whose command
/// buffers turn long all at once puts at most this many of them in one job before the estimate
/// rises. Four: the most GPU time summed over consecutive
/// command buffers of one queue in a recorded program on an RTX 3090 was 385.1 ms over four, within
/// a quarter of amdgpu's default job timeout of 2,000 ms, and 1,536.6 ms over sixteen, past it.
///
/// Its measured price, against sixteen, is paid where command buffers come faster than they
/// complete. On the UHD 630, a burst of 2,000 command buffers of one dispatch each made 344
/// submissions a run against 127 and took 40.2 ms against 19.8. A burst of 160 command buffers of
/// two dispatches made 27 against 10 and took 3.28 ms against 1.85. On an RTX 3090, sixteen ran
/// such bursts 5.1-6.5% faster. The three recorded programs played on a Radeon 780M do not pay it:
/// each frame made the same submissions under both, as none of their groups passed four.
pub(crate) const UNSEEN_JOINS: usize = 4;

/// The run a queue expects, in nanoseconds, where a command buffer of it ran untimed and none has
/// retired with its GPU times (`QueueInner::unmeasured`): the one at which [`UNSEEN_JOINS`] of them
/// fill a group, so no more than that many unmeasured command buffers go in one job.
pub(crate) const UNMEASURED_RUN: u64 = GROUP_RUN / UNSEEN_JOINS as u64;

/// Whether a command buffer whose queue's expected run is `run` (none before one of its command
/// buffers retired with its GPU times) joins a held group whose members' expected runs sum to
/// `held`, `unseen` of them joined since the queue's last retirement: only while the sum with its
/// own stays within [`GROUP_RUN`] and fewer than [`UNSEEN_JOINS`] joined unseen. Else the group
/// goes first and the command buffer leads the next.
pub(crate) fn joins(held: u64, unseen: usize, run: Option<u64>) -> bool {
    run.is_some_and(|run| held.saturating_add(run) <= GROUP_RUN) && unseen < UNSEEN_JOINS
}

/// Whether a group of `members` command buffers goes member by member as it is sent, its queue's
/// expected run being `run` then: where the members' expected runs, summed at that run, pass
/// [`GROUP_RUN`], or the run is not known. One member is one submission either way.
pub(crate) fn apart(members: u64, run: Option<u64>) -> bool {
    members > 1 && run.is_none_or(|run| run.saturating_mul(members) > GROUP_RUN)
}

/// The submissions of a queue not yet seen complete at which its command buffers are held in a
/// group ([`room`]). Three, not two: with two, the GPU idles between a group's end and the next
/// submission's start whenever the completion that sends the held group comes late. Behind three,
/// the frame of five command buffers on the UHD 630 completed in 420-429 us against 895-1137 us,
/// and the second of four long command buffers was seen complete 74.7 ms after its commit against
/// 99.2 ms (76.5 against 96.8 on an RTX 2080, 46.8 against 57.7 on an RX 550), while a burst of 160
/// kept its time within 0.5% on all three, measured with a probe build of the runtime that timed
/// each command buffer. On an RTX 3090 the frame's mean commit-to-complete came to 152-165 us
/// against 183-188 us, and the four long command buffers' to 32.6-32.9 ms against 44.3-67.2 ms, the
/// burst within 0.1%. Not four: behind four the UHD 630 ran that burst in 2768-2839 us against
/// 1850-1860 us, more of its command buffers going alone, and the RTX 2080's long rows came to
/// 78.1-78.2 ms against 42.8-43.2 ms.
pub(crate) const IN_FLIGHT: usize = 3;

/// Whether a queue whose submissions not seen complete have the expected runs `in_flight`, oldest
/// first (`u64::MAX` for one not known), has room for a group whose expected run is `run`: with
/// fewer than two of them always, so one waits on the GPU behind the one running and long command
/// buffers run back to back; with fewer than [`IN_FLIGHT`] while the runs behind the oldest, the
/// group's with them, stay within [`GROUP_RUN`]. So a queue keeps on the device's one `VkQueue`
/// no more than about that bound behind what runs, and another queue's command buffer committed
/// later waits behind no more of it.
pub(crate) fn room(in_flight: &VecDeque<(u64, u64)>, run: u64) -> bool {
    let behind = (in_flight.iter().skip(1)).fold(run, |sum, &(_, run)| sum.saturating_add(run));
    in_flight.len() < 2 || (in_flight.len() < IN_FLIGHT && behind <= GROUP_RUN)
}

/// How long nothing on the device completes before what a queue holds for room goes without it
/// ([`WorkState::overdue`]). A driver may tell a device's loss to a later submission alone, and the
/// work a fault cut off then never completes: with every queue waiting for room, nothing would
/// submit again. 15 s, past each time a driver measured or documented takes to end a hang: NVIDIA's
/// 4.3 s and 10.1 s after a fault on an RTX 3090 ("Known gaps" in docs/runtime/QUEUES.md) and
/// amdgpu's job timeout of 2 s. A submission before that time may succeed and tell nothing. Work
/// that runs longer than this gets one more submission behind it each time, in its place in the
/// order.
pub(crate) const ROOM_LIMIT: Duration = Duration::from_secs(15);

/// The uploads that completed and wait for a round of the completion side, past which a read's own
/// thread, or the reaper as it looks at a released texture, gives them back
/// (`Done::give_back_uploads`): the round takes them on its own thread where no handler holds it
/// back, so a plain loop of reads resets no command pool. A round takes at most one more than these
/// at once, as the read past them gives back the rest, so with those in flight a loop of reads
/// keeps at most twice that many recorders.
pub(crate) const UPLOADS_KEPT: usize = 8;

/// The calls the uploads not yet submitted record at most: a call past them waits for them to
/// complete.
pub(crate) const UPLOAD_ENTRIES: usize = 4096;

/// The memory the uploads not yet submitted alone keep, at most: the textures and blocks released
/// while they held them. A call past it waits for them to complete.
pub(crate) const UPLOAD_BYTES: u64 = 64 << 20;

/// The new textures awaiting their home layout, or the resources awaiting their making, at which
/// the dead among them are first dropped.
pub(crate) const HOMES_PRUNE: usize = 64;

/// For the device tests: the times this thread took the work lock ([`Work::lock`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) mod waits {
    use std::cell::Cell;

    thread_local! {
        static TAKEN: Cell<u64> = const { Cell::new(0) };
    }

    /// This thread took the work lock.
    pub(crate) fn took() {
        TAKEN.with(|taken| taken.set(taken.get() + 1));
    }

    /// The times this thread took the work lock.
    pub(crate) fn takes() -> u64 {
        TAKEN.with(Cell::get)
    }
}

/// The submit side: the FIFOs and the upload, and the submit thread's wake-up.
pub(crate) struct Work {
    /// The work lock. Lock order: the work lock, then the staging lock ([`Work::staging`]); no
    /// call takes the work lock while it holds the staging lock.
    state: Mutex<WorkState>,
    changed: Condvar,
    /// The staging lock: the staging regions and the calls that wait on them. Lock order: the
    /// work lock ([`Work::state`]), then this one; no call takes the work lock or the pool's lock
    /// while it holds this one.
    staging: Mutex<Staging>,
    /// Under the staging lock: a span of a staging region another call held was released, or the
    /// device closed or was lost: a staging call asleep for it looks again ([`Work::stage`]).
    /// Signalled only while one sleeps ([`Staging::span_sleepers`]), and at the end of each make
    /// of a staging region, for the calls waiting for it ([`Work::make_region`]).
    spans: Condvar,
    /// The progress value whose completion can leave room for what a queue holds, a group or a
    /// command buffer held for room: the first of that queue's submissions not seen complete
    /// ([`room`]), the lowest over the queues that hold. The completion thread wakes the thread
    /// for a completion that reaches it ([`Work::completed`]); 0 while the thread passes, so any
    /// completion then wakes it again, and `u64::MAX` while no queue holds.
    wake_at: AtomicU64,
    /// Bytes of textures and blocks released while an upload held them, since the last
    /// submission that left no upload unsent: they count against [`UPLOAD_BYTES`]. A texture's
    /// release adds without the work lock, which its drop may run under.
    released: AtomicU64,
    /// The Managed buffers whose released textures over their device copies owe copies back, each
    /// once, held weakly: the next group to go takes those copies ([`WorkState::close`]). A
    /// texture's release adds without the work lock, which its drop may run under.
    owed: Mutex<Vec<Weak<BufferInner>>>,
    /// The Managed buffers a texture over their device copies in an image of its own was made of,
    /// each once, held weakly ([`Work::list_over`]).
    over: Mutex<Vec<Weak<BufferInner>>>,
    /// For the device tests: a commit began its count of the wait for the work lock.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) counting: AtomicBool,
    /// For the device tests: a submission began its count of the wait for the runtime's queue
    /// lock.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) asking: AtomicBool,
    /// For the device tests: called by a commit once it let the work lock go.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) commit_let_go: Mutex<Option<crate::encoded::Hook>>,
    /// For the device tests: called by the submit thread once it handed a submission to the
    /// completion thread ([`Done::submitted`](crate::complete::Done::submitted)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) handed_over: Mutex<Option<crate::encoded::Hook>>,
    /// For the device tests: the times the thread was poked to pass again ([`Work::poke`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) pokes: AtomicU64,
    /// For the device tests: the calls that woke the submit thread ([`Work::wake`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) wakes: AtomicU64,
    /// For the device tests: each Direct3D 11 plane's acquire recorded ([`Upload::hand_over`]),
    /// in recording order, as the plane's image (its address) and the old layout its barrier
    /// names.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) acquired: Mutex<Vec<(usize, vk::ImageLayout)>>,
    /// For the device tests: each submit info a `vkQueueSubmit2` names that waits for anything
    /// ([`call`]), as its first command buffer and its waits' semaphores and stages.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) waiting_infos: Mutex<WaitingInfos>,
    /// For the device tests: each submit info that went ([`queue_submit2`]), in order, while a
    /// test keeps them; None where none does.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) gone_infos: Mutex<Option<Vec<GoneInfo>>>,
    /// For the device tests: a semaphore and its value that a segment of the next submission of a
    /// group's command buffers waits for on the GPU, and which one ([`Work::hold_next`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    held_back: Mutex<Option<(HoldAt, vk::Semaphore, u64)>>,
    /// For the device tests: the milliseconds that stand for [`ROOM_LIMIT`]; 0 for its own.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) room_limit: AtomicU64,
}

/// What the device was given so far that may change an image's texels: two that are equal have
/// nothing between them ([`Work::moment`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Moment {
    /// The progress value of the last submission.
    pub(crate) progress: u64,
    /// The calls recorded into uploads.
    pub(crate) uploads: u64,
}

pub(crate) struct WorkState {
    /// The queues with command buffers enqueued, committed, held or in flight.
    fifos: Vec<Fifo>,
    /// The device's queues made, those dropped since the last was made left out: whose last
    /// command buffers a lost device's fault report names (`crate::fault::recent`).
    queues: Vec<Weak<QueueInner>>,
    /// The queues made so far, which numbers the next.
    queues_made: u64,
    /// The next command buffer's place in the commit order.
    next_seq: u64,
    /// The next FIFO entry's place in its queue's order.
    next_place: u64,
    /// For the device tests: the entries and segments looked at to tell whether commands are held
    /// ([`held`](Self::held)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) walked: std::cell::Cell<usize>,
    /// The progress value of the last submission.
    progress: u64,
    /// The calls recorded into uploads so far ([`Moment`]).
    uploads: u64,
    /// The progress value at which the uploads the last submission to take any took complete:
    /// that submission's, or the one their own batch signals where the host waits for them
    /// ([`WorkState::close`]); 0 before the first.
    uploaded: u64,
    /// The upload recording: zero fills, copies and new textures' moves to a home layout, the
    /// calls made since the last commit, or before it where none has been made since
    /// ([`current`](WorkState::current)).
    upload: Option<Upload>,
    /// Uploads a later call or a flush ended the recording of, oldest first, not yet submitted.
    sealed: VecDeque<Upload>,
    /// How many of `sealed`, from the oldest, the next submission takes whatever its command
    /// buffers, alone where no group goes ([`flush`](WorkState::flush)); 0 for none.
    flush: usize,
    /// The number of the last upload begun before the host last raised an event's value
    /// ([`Work::host_raises`]), 0 before the first: a group takes every upload up to it, whatever
    /// its command buffers' numbers.
    raised: u64,
    /// Whether the host waits for the uploads `flush` sends ([`Work::flush`]): where a group goes,
    /// they then end a batch of their own ahead of the group's, which signals a progress value of
    /// its own ([`close`](WorkState::close)).
    awaited: bool,
    /// The Managed buffers' ranges named since the last commit.
    changes: Changes,
    /// Something changed that may let a held segment or group go.
    dirty: bool,
    /// The submit thread sleeps ([`Work::sleep`]): who changes something under the lock wakes it, and
    /// makes no call where it is awake, as it then takes the lock and reads what changed before it
    /// sleeps.
    asleep: bool,
    /// While a queue holds work for room: the progress value seen complete, and since when none
    /// above it was ([`overdue`](Self::overdue)).
    stood: Option<(u64, Instant)>,
    /// Quiesced or torn down: commits and uploads are refused, and the submit thread is to end:
    /// what is held in groups goes, then what is held at waits ends.
    closed: bool,
    /// The device's first loss, from which it is lost ([`Work::lose`]).
    loss: Option<DeviceLoss>,
    /// The submit thread has ended its work, at the loss or as it stopped: no submission is made
    /// after it ([`WorkState::submits_no_more`]).
    ended: bool,
    /// Uploads that a call recorded into, or that a making waits for, were dropped, never submitted
    /// ([`drop_uploads`](WorkState::drop_uploads)).
    dropped: bool,
    /// The command buffers scheduled while held for room so far ([`WorkState::hold`]).
    holds: u64,
    /// A thread that gave up its place as the submit thread still records a segment
    /// ([`hand_over`]), of the command buffer [`Pending::out`] marks: one at a time.
    out: bool,
    /// How long the submit thread was busy with submissions, for the cause
    /// of a command buffer's wait, and what it has been busy with since a host time not counted
    /// yet ([`WorkState::busy_until`]).
    spent: Spent,
    busy: Option<(u64, By)>,
    /// The textures over a buffer no host write reaches in an image of their own, and what each
    /// owes its copy in.
    private_overs: PrivateOvers,
    /// The Managed buffers whose device copy and consumer's bytes agree (`crate::agreed`).
    agreed: Agreed,
    /// For the device tests: the progress value of the last submission when the first loss came
    /// ([`Work::stall`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    lost_at: u64,
    /// For the device tests: each command buffer of a group as the group went, its place in the
    /// commit order and the progress value it retires at, in the order given ([`Work::assigned`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    assigned: Vec<(u64, u64)>,
    /// For the device tests: the submit thread passes no more until this clears
    /// ([`Work::pause`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    paused: bool,
    /// For the device tests: the submit thread waits, paused.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    parked: bool,
}

/// Why a progress value may never be signalled ([`WorkState::never_signals`]).
pub(crate) enum Unsignalled {
    /// The device is lost: the submission given it may have failed, or never been made.
    Lost,
    /// The device stopped, not lost, and no submission was given it.
    Stopped,
}

/// The staging regions and the calls that wait on them, under the staging lock
/// ([`Work::staging`]), so a copy takes its span with no work lock ([`Work::stage`]).
struct Staging {
    /// The staging regions, by slot: the first in slot 0, from the first copy on until the device
    /// is quiet and holds no block of the pool, and the further ones a copy that found no room
    /// made, until the idle rule gives them back ([`Work::idle_region`]).
    regions: [Option<Region>; REGIONS],
    /// A call is making a staging region ([`Work::make_region`]), with the lock dropped: no other
    /// call makes one meanwhile.
    region_making: bool,
    /// The staging calls asleep for a span of the region another call holds ([`Work::stage`]): a
    /// release signals [`Work::spans`] only while there are any, so with none it makes no call.
    span_sleepers: u32,
    /// Quiesced or torn down, as the work is ([`Work::stop`]): a staging call is refused.
    closed: bool,
    /// The device is lost, as the work learnt ([`Work::lose`]): a staging call that would sleep
    /// for a span fails instead.
    lost: bool,
    /// For the device tests: the calls waiting for another call's make of a staging region to
    /// end ([`Work::make_region`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    region_waiters: usize,
}

impl Staging {
    /// The staging region in slot `slot`, where one is made.
    fn region(&mut self, slot: usize) -> Option<&mut Region> {
        self.regions.get_mut(slot).and_then(Option::as_mut)
    }
}

struct Fifo {
    queue: Arc<QueueInner>,
    entries: VecDeque<Entry>,
    /// The group staged and not yet submitted.
    group: Option<Batch>,
    /// The progress values of the queue's submissions not yet seen complete, in order, each with
    /// its expected run ([`room`]).
    in_flight: VecDeque<(u64, u64)>,
    /// A host wait is to come for the command buffer at this place: a group from it or before
    /// goes at once, but for one that takes a piece of a capture cut ([`Batch::by_room`]).
    send_through: u64,
    /// The same, but for a fence's waiter on another queue or [`ROOM_LIMIT`], which such a group
    /// goes at too.
    press_through: u64,
    /// The progress value at which the last command buffer it ended with nothing held retires:
    /// the next retires no earlier.
    behind: u64,
    /// Its head's segment the submit thread holds for an event's value neither set nor promised
    /// by a submitted signal, found so with nothing left to stage ([`WorkState::mark_holds`]).
    held_since: Option<Hold>,
    /// How long its heads were held at events' waits, for the cause of a command buffer's wait.
    spent: Spent,
}

/// A queue's head held at an event's wait.
#[derive(Clone, Copy)]
struct Hold {
    /// The command buffer's number and the segment's index.
    at: (u64, usize),
    /// The first of the segment's waits then unmet.
    wait: usize,
    /// The host time the thread found it so.
    since: u64,
}

struct Entry {
    /// The command buffer that took the place as it was enqueued. The program's handles alone
    /// keep it until its commit, as it holds a handle of the device until then: one the program
    /// dropped keeps its place, and the queue's later command buffers behind it, as Metal's does.
    enqueued: Weak<CbInner>,
    /// The command buffer and its pending part, once committed.
    committed: Option<(Arc<CbInner>, Pending)>,
    /// Its place in its queue's order.
    place: u64,
}

impl Entry {
    /// Its pending part, where it is committed.
    fn pending(&self) -> Option<&Pending> {
        self.committed.as_ref().map(|(_, pending)| pending)
    }

    /// Its pending part, where it is committed and has not ended.
    fn runs(&self) -> Option<&Pending> {
        self.pending().filter(|pending| pending.error.is_none())
    }

    /// The number of its hold for room ([`Pending::held`]), where it had one.
    fn held(&self) -> Option<u64> {
        self.pending().and_then(|pending| pending.held)
    }
}

/// Commands recorded into one command buffer apart from any command buffer of the guest's (zero
/// fills, texture copies, and new textures' moves to their home layouts), the calls made before
/// one commit and after the one before it: submitted ahead of everything in the first submission
/// whose command buffers' last was committed at or after them, which keeps what they use until it
/// retires.
pub(crate) struct Upload {
    /// The recorder its command buffer came from, given back as it retires: its own, or, for a
    /// submission's hand-overs, which record in one recorder ([`Upload::hand_over`]), the one
    /// recorder of them all on the last of the submission's uploads, none on the others; a
    /// submission's uploads retire together once it completes.
    pub(crate) recorder: Option<Recorder>,
    command: vk::CommandBuffer,
    /// The commit number its calls come before ([`WorkState::current`]).
    number: u64,
    held: HeldList,
    /// How many of `held` it held at the last release of an object it held
    /// ([`Work::release`]): a release of one held from there on is the first since.
    met: usize,
    /// The calls recorded, and one for the home layouts recorded as it is submitted.
    entries: usize,
    /// The staging regions' spans its copies use, each its region's slot and its number, and
    /// their bytes.
    spans: Vec<(usize, u64)>,
    span_bytes: u64,
    /// Where the consumer waits for the makings this upload owes ([`Work::create`]): set to the
    /// progress value of the submission that takes it, 0 until then.
    ready: Option<Arc<AtomicU64>>,
    /// What was made in memory another API shares while it recorded, not held: the submission
    /// that takes it records the making of each that still lives at its head ([`Work::create`]).
    created: Vec<Owed>,
    /// The length of `created` at which the dead are dropped from it.
    created_prune_at: usize,
    /// The textures made while it recorded, not held: the submission that takes it moves each
    /// that still lives to its home layout ([`Work::home`]).
    homes: Vec<Weak<Image>>,
    /// The length of `homes` at which the dead are dropped from it.
    prune_at: usize,
    /// The moves home of the textures of `homes` that lived as the submission that takes it took
    /// it ([`WorkState::take_uploads`]), which that submission records off the work lock
    /// ([`submit`]).
    homing: Vec<Homing>,
    /// The flags of the restores it recorded ([`restore`](Self::restore)), each set where it goes
    /// with uploads that are a part of their own ahead of a group's ([`Part`], `submit`), for
    /// `Metrics::restoring_makes_shared`.
    restores: Vec<Arc<AtomicBool>>,
    /// The buffer ranges its zero fills and other ordered writes wrote since its last barrier
    /// ([`Work::fill`], [`Work::write`]), at most one a call ([`UPLOAD_ENTRIES`]).
    filled: Vec<Filled>,
    /// Where it recorded a barrier between its fills: the ranges its fills wrote before the
    /// first, which a fill of an upload before it in the same submission may meet
    /// ([`order_fills`]).
    leading: Option<Vec<Filled>>,
    /// The copies of `replaceRegion` calls it has yet to record, which go ahead of whatever else
    /// it records ([`command`](Self::command)).
    replaces: Replaces,
    /// The unpacks its copies into textures' blocks noted, which go behind them, at its end or
    /// ahead of a copy that meets the blocks of one ([`Work::blocks`]).
    unpacks: Unpacks,
}

/// The buffer and the range of bytes of a zero fill, or of another ordered write
/// ([`Work::write`]).
type Filled = (vk::Buffer, u64, u64);

/// For the device tests: submit infos that wait, each as its first command buffer and its waits'
/// semaphores and stages (`Work::waiting_infos`).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) type WaitingInfos = Vec<(
    Option<vk::CommandBuffer>,
    Vec<(vk::Semaphore, vk::PipelineStageFlags2)>,
)>;

/// For the device tests: a submit info as the driver was given it, its waits and its signals each
/// as the semaphore, the value and the stages (`Work::gone_infos`).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) struct GoneInfo {
    pub(crate) waits: Vec<(vk::Semaphore, u64, vk::PipelineStageFlags2)>,
    pub(crate) signals: Vec<(vk::Semaphore, u64, vk::PipelineStageFlags2)>,
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl GoneInfo {
    fn of(info: &vk::SubmitInfo2<'_>) -> Self {
        let read = |from: *const vk::SemaphoreSubmitInfo<'_>, count: u32| {
            (0..count as usize)
                // SAFETY: the info names `count` of them, which live for the call it goes with.
                .map(|at| unsafe { &*from.add(at) })
                .map(|one| (one.semaphore, one.value, one.stage_mask))
                .collect()
        };
        GoneInfo {
            waits: read(info.p_wait_semaphore_infos, info.wait_semaphore_info_count),
            signals: read(
                info.p_signal_semaphore_infos,
                info.signal_semaphore_info_count,
            ),
        }
    }
}

/// What an upload keeps until it retires.
pub(crate) enum Held {
    Block(Arc<Block>),
    /// A texture's image the upload moves to its home layout or copies bytes to or from.
    Texture(Arc<Image>),
    /// A Managed buffer's device copy the upload copies into.
    Copy(Arc<DeviceCopy>),
}

impl Held {
    /// The object's kind and address, which no other object it could be shares while it lives.
    fn key(&self) -> (u8, usize) {
        match self {
            Held::Block(block) => (0, Arc::as_ptr(block) as usize),
            Held::Texture(image) => (1, Arc::as_ptr(image) as usize),
            Held::Copy(copy) => (2, Arc::as_ptr(copy) as usize),
        }
    }
}

/// What an upload keeps, in the order it came to keep it, with each object's first place in that
/// order, so a look for one is one probe however many it keeps
/// ([`record_upload`](Work::record_upload), [`release`](Work::release)).
#[derive(Default)]
struct HeldList {
    list: Vec<Held>,
    first: HashMap<(u8, usize), usize>,
    /// The places of the device copies of each block, by its address, which they keep.
    copies: HashMap<usize, Vec<usize>>,
}

impl HeldList {
    fn push(&mut self, held: Held) {
        let at = self.list.len();
        self.first.entry(held.key()).or_insert(at);
        if let Held::Copy(copy) = &held {
            (self.copies.entry(copy.block_address()).or_default()).push(at);
        }
        self.list.push(held);
    }

    /// Where a Managed buffer's device copy in `block` first came, and whether nothing else holds
    /// any such copy, their buffers gone: None where it keeps none.
    fn copies(&self, block: &Arc<Block>) -> Option<(usize, bool)> {
        let copies = self.copies.get(&(Arc::as_ptr(block) as usize))?;
        let alone = (copies.iter()).all(|&at| match &self.list[at] {
            Held::Copy(copy) => Arc::strong_count(copy) == 1,
            Held::Block(_) | Held::Texture(_) => false,
        });
        Some((*copies.first()?, alone))
    }

    /// Where `held` first came: None where it keeps no such object.
    fn position(&self, held: &Held) -> Option<usize> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        HELD_LOOKS.fetch_add(1, Ordering::Relaxed);
        self.first.get(&held.key()).copied()
    }

    fn len(&self) -> usize {
        self.list.len()
    }

    fn iter(&self) -> std::slice::Iter<'_, Held> {
        self.list.iter()
    }
}

impl Extend<Held> for HeldList {
    fn extend<I: IntoIterator<Item = Held>>(&mut self, items: I) {
        for held in items {
            self.push(held);
        }
    }
}

/// For the device tests: the looks for an object an upload keeps, on every thread
/// ([`HeldList::position`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) static HELD_LOOKS: AtomicU64 = AtomicU64::new(0);

impl Upload {
    /// A new upload for the calls before the commit numbered `number`, its command buffer
    /// recording.
    ///
    /// Err: [`Error::Vulkan`] where a command pool or buffer cannot be made.
    fn begin(core: &Core, number: u64) -> Result<Upload, Error> {
        let mut recorder = core.recorders.take(core)?;
        match record::next_own(core, &mut recorder) {
            Ok(command) => Ok(Upload::recording(number, command, Some(recorder))),
            Err(error) => {
                core.recorders.give_back(core, recorder);
                Err(error)
            }
        }
    }

    /// An upload for the calls before the commit numbered `number`, `command` recording, from
    /// `recorder` where it is the upload's own.
    fn recording(number: u64, command: vk::CommandBuffer, recorder: Option<Recorder>) -> Upload {
        Upload {
            recorder,
            command,
            number,
            held: HeldList::default(),
            met: 0,
            entries: 0,
            spans: Vec::new(),
            span_bytes: 0,
            ready: None,
            created: Vec::new(),
            created_prune_at: HOMES_PRUNE,
            homes: Vec::new(),
            homing: Vec::new(),
            prune_at: HOMES_PRUNE,
            restores: Vec::new(),
            filled: Vec::new(),
            leading: None,
            replaces: Replaces::default(),
            unpacks: Unpacks::default(),
        }
    }

    /// Its command buffer, for a caller that records into it or is about to end it: the copies it
    /// kept ([`replace`](Self::replace)) are recorded first.
    fn command(&mut self, core: &Core) -> vk::CommandBuffer {
        // SAFETY: the upload's command buffer is recording, outside any rendering, and only this
        // thread records into it (a call under the work lock, or the submit thread once it took
        // the upload), which holds each image and stage a call's copy names until it retires
        // (`Work::record_upload`).
        unsafe { self.replaces.record(core, self.command) };
        self.command
    }

    /// Keeps `replace`, a copy whose texels no commands but the upload's own reach until it is
    /// submitted, behind those kept, which are recorded first where they do not take it
    /// ([`Replaces::takes`]).
    fn replace(&mut self, core: &Core, replace: Replace) {
        if !self.replaces.takes(&replace) {
            self.command(core);
        }
        self.replaces.push(replace);
    }

    /// Records the unpacks its copies noted ([`Work::blocks`]): the barriers recorded.
    fn unpack(&mut self, core: &Core) -> u64 {
        let command = self.command(core);
        // SAFETY: as in `command`; the unpacks' copies are in this command buffer, and the upload
        // holds their images and the memory they pass through.
        unsafe { self.unpacks.upload(core, command) }
    }

    /// Ends the upload's command buffer ([`record::end_own`]).
    fn end(&self, core: &Core) -> Result<(), vk::Result> {
        debug_assert!(self.replaces.is_empty(), "copies kept past the end");
        debug_assert!(self.unpacks.is_empty(), "unpacks kept past the end");
        record::end_own(core, self.command)
    }

    /// [`end`](Self::end), for a recording that records again where its end fails
    /// ([`record::retried`]): the upload, ended, or the failed end, the upload given back, its
    /// command buffer invalid (Vulkan 1.4, `vkEndCommandBuffer`) until its pool's reset.
    fn ended(self, core: &Core) -> Result<Upload, Error> {
        match self.end(core) {
            Ok(()) => Ok(self),
            Err(result) => {
                self.retire(core);
                Err(Error::Vulkan {
                    call: "vkEndCommandBuffer",
                    result,
                })
            }
        }
    }

    /// Records `homes`, images' moves from undefined to their home layouts
    /// ([`Image::homing`]): those in place over host memory's import between the saves and
    /// write-backs of the bytes under them ([`restore`](Self::restore)); the others in one
    /// barrier, with the acquires of the buffers' ranges under images over a dma-buf's import
    /// (each such image's move counted in
    /// [`Metrics::external_acquires`](crate::Metrics::external_acquires)), and where any is
    /// zeroed, its zeroing after that barrier and its move home in a second, each counted in
    /// `core`'s counters; the upload holds each image. Answers how many barriers it recorded but
    /// that second one ([`Metrics::texture_clear_barriers`](crate::Metrics::texture_clear_barriers)
    /// counts it), for a caller that counts them again.
    fn home(&mut self, core: &Core, homes: &[Homing]) -> u64 {
        if homes.is_empty() {
            return 0;
        }
        let command = self.command(core);
        let (restored, homes): (Vec<&Homing>, Vec<&Homing>) =
            homes.iter().partition(|home| home.restore.is_some());
        let restores = self.restore(core, &restored);
        if homes.is_empty() {
            return restores;
        }
        let device = &core.device;
        let barrier = |moves: &[vk::ImageMemoryBarrier2<'static>],
                       buffers: &[vk::BufferMemoryBarrier2<'static>]| {
            let dependency = vk::DependencyInfo::default()
                .image_memory_barriers(moves)
                .buffer_memory_barriers(buffers);
            // SAFETY: the upload's command buffer is recording, and only this thread records into
            // it (a call under the work lock, or the submit thread once it took the upload); each
            // image is the device's and held by the upload, and holds the import whose buffer an
            // acquire names, a dma-buf's, whose foreign family is enabled (`check_over`).
            unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
            core.counters.count(Metric::UploadBarriers);
            core.counters.count_by(Metric::HomeMoves, home_moves(moves));
        };
        let firsts: Vec<_> = homes.iter().map(|home| home.first).collect();
        let acquires: Vec<_> = homes.iter().filter_map(|home| home.buffer).collect();
        barrier(firsts.as_slice(), acquires.as_slice());
        for _ in &acquires {
            core.counters.count(Metric::ExternalAcquires);
        }
        let recorded = restores + 1;
        let zeroings: Vec<&Zeroing> = (homes.iter())
            .filter_map(|home| home.zero.as_ref())
            .collect();
        if zeroings.is_empty() {
            return recorded;
        }
        // Made before the upload holds an image whose zeroing copies from it (`Work::home`).
        let zeros = fill::made(core);
        for zeroing in &zeroings {
            // SAFETY: as above, outside any render pass; the first barrier moved the image to
            // the transfer destination layout.
            unsafe { zeroing.record(device, command, zeros) };
            core.counters.texture_cleared(zeroing.bytes);
        }
        let moves: Vec<_> = zeroings.iter().map(|zeroing| zeroing.home).collect();
        let filled: Vec<_> = (zeroings.iter())
            .filter_map(|zeroing| zeroing.filled())
            .collect();
        barrier(moves.as_slice(), filled.as_slice());
        core.counters.count(Metric::TextureClearBarriers);
        recorded
    }

    /// Records `restored`, the moves home of images in place over host memory's import
    /// ([`Restoring`]), which may discard the bytes under them (Vulkan 1.4, section 7.1.1: "If the
    /// old layout is VK_IMAGE_LAYOUT_UNDEFINED, the contents of that range may be discarded"):
    /// a barrier from every earlier command's writes, those of earlier submissions on the one
    /// queue among them, to the saves; the save of each image's texels into its block; one
    /// barrier with every image's move, after the saves' reads, that makes the saves' writes
    /// visible to the write-backs; each image's write-back, of its texels alone, a barrier
    /// between each two, as two imports of the same pages may meet; and a barrier from the
    /// write-backs to every later command and the host. Each copy counts as an over-copy of host
    /// memory ([`Counters::over_copied`]), and the upload holds each block until it retires.
    /// Nothing of the consumer's runs between a save and its write-back: they are in this one
    /// command buffer. Answers how many barriers it recorded.
    fn restore(&mut self, core: &Core, restored: &[&Homing]) -> u64 {
        let restores: Vec<&Restoring> = (restored.iter())
            .filter_map(|home| home.restore.as_ref())
            .collect();
        if restores.is_empty() {
            return 0;
        }
        type Stage = vk::PipelineStageFlags2;
        type Access = vk::AccessFlags2;
        let (device, command) = (&core.device, self.command);
        let recorded = Cell::new(0);
        let barrier = |moves: &[vk::ImageMemoryBarrier2<'static>],
                       (from, wrote): (Stage, Access),
                       (to, reach): (Stage, Access)| {
            let memory = [vk::MemoryBarrier2::default()
                .src_stage_mask(from)
                .src_access_mask(wrote)
                .dst_stage_mask(to)
                .dst_access_mask(reach)];
            let dependency = vk::DependencyInfo::default()
                .memory_barriers(&memory)
                .image_memory_barriers(moves);
            // SAFETY: the upload's command buffer is recording, and only this thread records into
            // it (as in `home`), outside any render pass; each image is the device's and held by
            // the upload.
            unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
            core.counters.count(Metric::UploadBarriers);
            core.counters.count_by(Metric::HomeMoves, home_moves(moves));
            recorded.set(recorded.get() + 1);
        };
        let copy = |from: (vk::Buffer, u64), to: (vk::Buffer, u64), restore: &Restoring| {
            let regions = restore.rows.regions(from.1, to.1);
            // SAFETY: as above; the import's buffer spans its memory, which holds the texels, and
            // the block holds their span, both held by the upload; no two rows overlap, the pitch
            // being at least a row's bytes.
            unsafe { device.cmd_copy_buffer(command, from.0, to.0, &regions) };
            // An image in place over the import: none of its own.
            let (class, kind) = (Some(restore.class), restore.kind);
            (core.counters).over_copied(restore.rows.len(), true, class, kind);
        };
        let copy_writes = (Stage::COPY, Access::TRANSFER_WRITE);
        barrier(
            &[],
            (Stage::ALL_COMMANDS, Access::MEMORY_WRITE),
            (Stage::COPY, Access::TRANSFER_READ),
        );
        for restore in &restores {
            let saved = restore.scratch.memory.range(0);
            copy((restore.buffer, restore.offset), saved, restore);
        }
        let moves: Vec<_> = restored.iter().map(|home| home.first).collect();
        barrier(
            &moves,
            copy_writes,
            (Stage::COPY, Access::TRANSFER_READ | Access::TRANSFER_WRITE),
        );
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some((size, word)) = *crate::device::lock(&core.stands.written_in_a_restore) {
            let filled = (Stage::CLEAR, Access::TRANSFER_WRITE);
            barrier(&[], copy_writes, filled);
            for restore in &restores {
                // SAFETY: as above; the test names bytes of the one import it restores over.
                unsafe { device.cmd_fill_buffer(command, restore.buffer, 0, size, word) };
            }
            barrier(&[], filled, copy_writes);
        }
        for (at, restore) in restores.iter().enumerate() {
            if at > 0 {
                barrier(&[], copy_writes, copy_writes);
            }
            let saved = restore.scratch.memory.range(0);
            copy(saved, (restore.buffer, restore.offset), restore);
        }
        barrier(
            &[],
            copy_writes,
            (
                Stage::ALL_COMMANDS | Stage::HOST,
                Access::MEMORY_READ | Access::MEMORY_WRITE,
            ),
        );
        (self.held).extend(
            restores
                .iter()
                .map(|restore| Held::Block(Arc::clone(&restore.scratch))),
        );
        (self.restores).extend(restores.iter().map(|restore| Arc::clone(&restore.shared)));
        recorded.get()
    }

    /// A new upload that hands `handed`, resources in memory another API shares, over
    /// (`crate::handed`) as `hand` says, in one barrier counted in `core`'s counters, its command
    /// buffer ended, recorded again where a call fails for want of memory
    /// ([`record::retried`]); Err: the failed call, which loses the device. An acquire follows a
    /// global barrier from and to every stage: an acquire's own first synchronization scope does
    /// not apply, and the release before it, an earlier submission's on the one queue or the
    /// making's at its own submission's head, must happen before it (Vulkan 1.4, section 7.7.6:
    /// "VK_PIPELINE_STAGE_ALL_COMMANDS_BIT is the only valid stage to wait on or wait for these
    /// operations"). A release or a making holds what it hands over until it retires.
    ///
    /// Its command buffer is the next of `hands`, the recorder of all of its submission's
    /// hand-overs, taken at the first of them: one command pool for them all, taken and reset
    /// once a submission, each still a command buffer of its own. The upload holds no recorder;
    /// the submission gives `hands` to its last upload ([`submit`]). A command buffer whose
    /// recording failed stays spent in that pool until its reset.
    fn hand_over(
        core: &Core,
        handed: &[Handed],
        hand: Hand,
        hands: &mut Option<Recorder>,
    ) -> Result<Upload, DeviceLoss> {
        // A making's images move out of the undefined layout first, within the runtime's queue
        // family, so that its release names the general layout. The moves are taken once, for
        // whichever recording is submitted.
        let moves = match hand {
            Hand::Make => handed::moves(handed),
            _ => Vec::new(),
        };
        record::retried(core, || Upload::handing(core, handed, hand, &moves, hands))
    }

    /// One recording of [`hand_over`](Self::hand_over)'s upload, `moves` ahead of the hand-over,
    /// ended, and only then counted; where a call fails, the upload begun retires, its command
    /// buffer spent in `hands`.
    fn handing(
        core: &Core,
        handed: &[Handed],
        hand: Hand,
        moves: &[vk::ImageMemoryBarrier2<'static>],
        hands: &mut Option<Recorder>,
    ) -> Result<Upload, Error> {
        let recorder = match hands.take() {
            Some(recorder) => recorder,
            None => core.recorders.take(core)?,
        };
        let command = record::next_own(core, hands.insert(recorder))?;
        let upload = Upload::recording(0, command, None);
        let device = &core.device;
        let acquire = hand == Hand::Acquire;
        let mut barriers = 0;
        if acquire {
            record::barrier(device, upload.command, Reach::Commands);
            barriers += 1;
        }
        if !moves.is_empty() {
            let dependency = vk::DependencyInfo::default().image_memory_barriers(moves);
            // SAFETY: the upload's command buffer is recording, and only the submit thread has
            // it; each image is the device's, held by the submission until it retires, undefined
            // and not yet used.
            unsafe { device.cmd_pipeline_barrier2(upload.command, &dependency) };
            barriers += 1;
        }
        let (images, buffers) = handed::barriers(handed, core.family, hand);
        let dependency = vk::DependencyInfo::default()
            .image_memory_barriers(&images)
            .buffer_memory_barriers(&buffers);
        // SAFETY: the upload's command buffer is recording, and only the submit thread has it;
        // each image and block is the device's, held by the submission until it retires, each
        // image general between commands, a making's moved there above, and a dma-buf's foreign
        // family is enabled.
        unsafe { device.cmd_pipeline_barrier2(upload.command, &dependency) };
        barriers += 1;
        let mut upload = upload.ended(core)?;
        for _ in 0..barriers {
            core.counters.count(Metric::UploadBarriers);
        }
        core.counters
            .count_by(Metric::HomeMoves, home_moves(moves) + home_moves(&images));
        core.counters.count_by(Metric::SubmitBarriers, barriers);
        core.counters.count(match acquire {
            true => Metric::ExternalAcquires,
            false => Metric::ExternalReleases,
        });
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if acquire {
            let recorded = (handed.iter())
                .filter_map(|item| match item {
                    Handed::Image(image) => Some(Arc::as_ptr(image) as usize),
                    Handed::Block(_) => None,
                })
                .zip(&images)
                .map(|(image, barrier)| (image, barrier.old_layout));
            lock(&core.work.acquired).extend(recorded);
        }
        if !acquire {
            upload.held.extend(handed.iter().map(Handed::held));
        }
        Ok(upload)
    }
}

/// One queue's group: what one `vkQueueSubmit2` submits of it. The empty one ([`Default`]) is a
/// submission of no command buffer's: an upload alone.
#[derive(Default)]
struct Batch {
    /// The place of the first command buffer with a segment in it.
    first: u64,
    segments: Vec<Staged>,
    /// Command buffers whose last segment is in it, and those that ended behind them, in the
    /// queue's order.
    finished: Vec<Finished>,
    /// For each of `finished`, how many command buffers led in it as that one joined: where it
    /// goes member by member, the part whose progress value it retires at (0, the part ahead of
    /// the first lead's).
    parts_of: Vec<usize>,
    /// The command buffers whose last segment is in it.
    count: usize,
    /// The expected GPU runs of its command buffers, summed, in nanoseconds ([`GROUP_RUN`]);
    /// `u64::MAX` where one's was not known.
    run: u64,
    /// Where each command buffer that leads in it begins among `segments`, the copy-ins it takes
    /// first, and its commit number, in the same order.
    starts: Vec<usize>,
    leads: Vec<u64>,
    /// It holds no segment: it goes ahead of its lead, its queue's head, with the first of the
    /// copy-ins that one takes, of [`COPY_RUN`] bytes at most ([`WorkState::step`]).
    pieces: bool,
    /// It takes a piece of a capture cut, or holds no segment (`crate::capture`): it goes with room
    /// alone, though a host wait is to come for a command buffer of it, as the completions of the
    /// pieces ahead of it send it, and it cannot run before them.
    by_room: bool,
    /// The copy-ins it took, which it keeps until it retires (`crate::capture`).
    copy_ins: Vec<CopyIn>,
    /// Its queue's completed command buffers when the last of its joins was counted, and the
    /// command buffers that joined since one of them completed ([`UNSEEN_JOINS`]).
    seen: u64,
    unseen: usize,
    /// It goes member by member ([`GROUP_RUN`], tested again as it goes).
    apart: bool,
    /// It was held as a pass ended, its queue without room ([`room`]); once closed, that it goes
    /// because a completion left room (`Metrics::held_starts`).
    held: bool,
    /// What its queue and the submit thread had spent as it went, and the host time from which
    /// the thread is busy with it: what a command buffer of it scheduled once submitted waited
    /// for (`crate::unsubmitted`).
    spent: Spent,
    began: Option<u64>,
    /// Events it signals that the completion thread is not yet watching.
    watch: Vec<Arc<EventInner>>,
    /// What its segments wrote of buffers under textures over a buffer in an image of their own
    /// (`crate::over`).
    leans: Leans,
    /// The copies into those textures' images its upload makes first: one for each texture a
    /// segment leans on the leading copy for (over a block no host write reaches, one an event
    /// owes, `crate::over::PrivateOvers`), and, taken as it goes ([`WorkState::close`]), each
    /// texture over a Managed buffer's device copy a command buffer of it keeps that owes one
    /// (`crate::over::ManagedOvers`).
    overs: Vec<OverCopy>,
    /// The copies back owed first by textures over a Managed buffer's device copy whose ranges
    /// meet those, for writes already submitted, with their images, which the upload keeps.
    backs: Vec<over::Back>,
    /// The Managed buffers its segments wrote whose textures over their device copies owe their
    /// copies in once it is submitted, each once for each command buffer that wrote it, with that
    /// command buffer's commit number.
    written: Vec<(Arc<BufferInner>, u64)>,
    /// The textures over a Managed buffer's device copy its segments wrote, one for each segment
    /// that wrote one, whose copies back its submission settles, each with whether its copy back
    /// is owed (`crate::command::Segment::managed_wrote`) and its command buffer's commit number.
    wrote: Vec<(Arc<TextureInner>, bool, u64)>,
    /// The textures over a Managed buffer's device copy in images that hold what its segments wrote
    /// of their bytes (`crate::command::Segment::managed_current`), each with the commit number of
    /// the command buffer that brought it so: its submission owes them no copy in.
    current: Vec<(over::Current, u64)>,
    /// Those of `wrote` whose copy back a later command buffer of the batch makes
    /// ([`owed`](Self::owed)), each with that one's commit number: withdrawn, it leaves it owed.
    backed: Vec<(u32, u64)>,
    /// The Managed buffers with textures over their device copies its segments reach, to which
    /// its upload takes the copies back owed by writes submitted before (`crate::over`).
    reached: Vec<Arc<BufferInner>>,
    /// The Managed buffers whose released textures' copies back its upload makes, whose device
    /// copies, which those copies write, the upload keeps (`crate::over::ManagedOvers`).
    released: Vec<Arc<BufferInner>>,
    /// What its segments use of memory another API shares (`Segment::handed`), by the part each
    /// segment is in where it goes member by member: the leads before it, 0 for the part ahead of
    /// the first lead's ([`cut`]). Empty where none uses any.
    handed: Vec<Vec<Handed>>,
    /// What it flushes before it is submitted, where the Shared type is not host-coherent and
    /// a command buffer with a segment in it or a copy-in it carries reaches Shared memory
    /// (`crate::coherence`); `None` where none does.
    flushes: Option<Box<Flushes>>,
    /// The first failed call recording a command buffer of moves that leads a segment of it
    /// (`crate::alias::stage`), which loses the device.
    lost: Option<DeviceLoss>,
}

/// What a batch flushes before it is submitted, where the Shared type is not host-coherent
/// (`crate::coherence`): what each command buffer with a segment in it reaches of Shared memory,
/// once each, and the Shared ranges its copy-ins read. Boxed at the first of them, so a batch
/// holds one `None` pointer in its place where it has none.
#[derive(Default)]
struct Flushes {
    reached: Vec<Arc<Ranges>>,
    copied: Vec<Range>,
}

/// One part of a submit info: a segment's or an upload's commands, waits and signals, and for a
/// submission's first, the wait for a sparse bind (`submit`). A segment of a command buffer of the
/// guest's also names that command buffer and itself (`segment`, the command buffer's commit number
/// and the segment's index in it; None for the runtime's own),
/// any command buffer and its `acquire_drawable` binary semaphore waits it carries
/// (`binary_waits`), the events whose signals it counted, each with the value its event had
/// submitted before ([`stage`]), and the moves of heap textures its commands record in place
/// (`crate::alias::Aliased`): what its withdrawal from a submission that failed for want of
/// memory undoes or records in its stead ([`withdraw`]).
#[derive(Default)]
pub(crate) struct Staged {
    pub(crate) waits: Vec<vk::SemaphoreSubmitInfo<'static>>,
    pub(crate) command: Option<vk::CommandBufferSubmitInfo<'static>>,
    /// The segment's command buffers before `command` (`Segment::before`), with it or not at all.
    pub(crate) before: Vec<vk::CommandBufferSubmitInfo<'static>>,
    /// The segment's copies that go ahead of `before` and `command` (`crate::joined`), with them or
    /// not at all.
    pub(crate) ahead: Option<vk::CommandBufferSubmitInfo<'static>>,
    pub(crate) signals: Vec<vk::SemaphoreSubmitInfo<'static>>,
    pub(crate) segment: Option<(u64, usize)>,
    pub(crate) counted: Vec<(Arc<EventInner>, u64)>,
    pub(crate) moves: Vec<vk::ImageMemoryBarrier2<'static>>,
    /// Command buffer and its
    /// [`CommandBuffer::acquire_drawable`](crate::CommandBuffer::acquire_drawable) binary
    /// semaphore waits carried in `waits`.
    pub(crate) binary_waits: Option<(Arc<CbInner>, Vec<vk::Semaphore>)>,
}

impl Staged {
    /// One command buffer of the runtime's and nothing else.
    fn of(command: vk::CommandBuffer) -> Staged {
        Staged {
            command: Some(vk::CommandBufferSubmitInfo::default().command_buffer(command)),
            ..Staged::default()
        }
    }

    /// Its command buffers, in the order they go.
    fn commands(&self) -> impl Iterator<Item = vk::CommandBufferSubmitInfo<'static>> + '_ {
        let before = self.before.iter().copied();
        (self.ahead.into_iter()).chain(before).chain(self.command)
    }

    /// Whether it leaves a submission nothing: no commands, waits, signals or events signalled,
    /// which its part's progress value tells.
    fn is_empty(&self) -> bool {
        self.command.is_none()
            && self.signals.is_empty()
            && self.waits.is_empty()
            && self.counted.is_empty()
    }
}

/// A semaphore's wait or signal at every command, at `value` of a timeline one, 0 for a binary one.
pub(crate) fn at_all(semaphore: vk::Semaphore, value: u64) -> vk::SemaphoreSubmitInfo<'static> {
    vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(value)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
}

/// One `VkSubmitInfo2` of a submission: the waits of its first segment, the commands of each of
/// its segments, and the signals of its last.
pub(crate) struct Info<'a> {
    pub(crate) waits: &'a [vk::SemaphoreSubmitInfo<'static>],
    pub(crate) commands: Vec<vk::CommandBufferSubmitInfo<'static>>,
    pub(crate) signals: &'a [vk::SemaphoreSubmitInfo<'static>],
}

impl Info<'_> {
    /// The `VkSubmitInfo2` it is.
    pub(crate) fn submit(&self) -> vk::SubmitInfo2<'_> {
        vk::SubmitInfo2::default()
            .wait_semaphore_infos(self.waits)
            .command_buffer_infos(&self.commands)
            .signal_semaphore_infos(self.signals)
    }
}

/// The submit infos of a submission's segments, in order: a segment that waits on nothing joins
/// the info before it where that one signals nothing, so only a signal, or a wait (a sparse
/// bind's, or an `acquire_drawable` binary semaphore wait), starts a
/// new one. The GPU runs the command buffers of one info in order, as it runs
/// those of consecutive infos, and a driver may pay for each info: the UHD 630's paid about 160 us
/// apiece, measured with a probe build of the runtime.
pub(crate) fn infos(segments: &[Staged]) -> Vec<Info<'_>> {
    let mut infos: Vec<Info<'_>> = Vec::with_capacity(1);
    for staged in segments {
        match infos.last_mut() {
            Some(last) if staged.waits.is_empty() && last.signals.is_empty() => {
                last.commands.extend(staged.commands());
                last.signals = &staged.signals;
            }
            _ => infos.push(Info {
                waits: &staged.waits,
                commands: staged.commands().collect(),
                signals: &staged.signals,
            }),
        }
    }
    infos
}

/// A command buffer of a submission: with an error where it ended before it was submitted.
pub(crate) type Finished = (Arc<CbInner>, Pending);

/// A command buffer that retires with no submission of its own: with how it ended, or with no
/// error where it had nothing to submit.
pub(crate) type Ended = Finished;

/// `cb` scheduled at `now`: what the completion side is to tell of it, where it has scheduled
/// handlers, taken of `pending`, or one of its queue's handlers is due, which its status waits for.
/// `cause` is as [`CbInner::scheduled`]'s.
fn scheduled(
    cb: &Arc<CbInner>,
    pending: &mut Pending,
    now: u64,
    cause: impl FnOnce() -> UnsubmittedCause,
) -> Option<Told> {
    let handlers = std::mem::take(&mut pending.handlers.scheduled);
    // From here, not from where the first of them runs: what is scheduled between comes behind.
    let told = !handlers.is_empty() || cb.queue.in_line.load(Ordering::Acquire);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if let (Some(core), true) = (cb.queue.core(), told) {
        (core.pool).meet(|at| matches!(at, crate::memory::GateAt::Telling));
    }
    if !handlers.is_empty() {
        cb.queue.in_line.store(true, Ordering::Release);
    }
    cb.scheduled(now, told, cause);
    told.then(|| Told(Arc::clone(cb), handlers))
}

/// [`scheduled`] as `cb` joins a submission or a held group, `spent` being what its queue and the
/// submit thread have spent.
fn schedules(
    cb: &Arc<CbInner>,
    pending: &mut Pending,
    now: u64,
    spent: (&Spent, &Spent),
) -> Option<Told> {
    let (committed, since) = (pending.committed, pending.since);
    scheduled(cb, pending, now, || {
        let spent = spent.0.with(spent.1);
        unsubmitted::cause(now.saturating_sub(committed), &since, &spent)
    })
}

/// What staging the next ready segment did.
enum Step {
    /// Nothing is ready.
    Idle,
    /// Something was staged or ended; no group goes yet.
    Staged,
    /// The group of the FIFO at this index goes now.
    Goes(usize),
    /// The next segment of the FIFO's head at this index is to be recorded now (`crate::later`).
    Records(usize),
}

impl Work {
    pub(crate) fn new() -> Work {
        Work {
            state: Mutex::new(WorkState {
                fifos: Vec::new(),
                queues: Vec::new(),
                queues_made: 0,
                next_seq: 0,
                uploads: 0,
                next_place: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                walked: std::cell::Cell::new(0),
                progress: 0,
                uploaded: 0,
                upload: None,
                sealed: VecDeque::new(),
                flush: 0,
                raised: 0,
                awaited: false,
                changes: Changes::default(),
                dirty: false,
                asleep: false,
                stood: None,
                closed: false,
                loss: None,
                ended: false,
                dropped: false,
                holds: 0,
                out: false,
                spent: Spent::default(),
                busy: None,
                private_overs: PrivateOvers::default(),
                agreed: Agreed::default(),
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                lost_at: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                assigned: Vec::new(),
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                paused: false,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                parked: false,
            }),
            changed: Condvar::new(),
            staging: Mutex::new(Staging {
                regions: [const { None }; REGIONS],
                region_making: false,
                span_sleepers: 0,
                closed: false,
                lost: false,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                region_waiters: 0,
            }),
            spans: Condvar::new(),
            wake_at: AtomicU64::new(u64::MAX),
            released: AtomicU64::new(0),
            owed: Mutex::new(Vec::new()),
            over: Mutex::new(Vec::new()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            counting: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            asking: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            commit_let_go: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            handed_over: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            pokes: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            wakes: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            acquired: Mutex::new(Vec::new()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            waiting_infos: Mutex::new(Vec::new()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            gone_infos: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            held_back: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            room_limit: AtomicU64::new(0),
        }
    }

    /// Keeps `texture`, over a buffer in `block`, which no host write reaches, in an image of its
    /// own whose copy is `copy` ([`PrivateOvers`]).
    pub(crate) fn private_over(
        &self,
        texture: &Arc<TextureInner>,
        copy: &OverCopy,
        block: &Arc<Block>,
    ) {
        self.lock().private_overs.add(texture, copy, block);
    }

    /// The bytes `range` of `block` changed ahead of every command buffer committed from now on,
    /// by work recorded into the upload (a zero fill) or by the other API's writes, which
    /// [`Block::external_writes_done`](crate::Block::external_writes_done) marks: the textures
    /// over them owe their copies in ([`PrivateOvers`]).
    pub(crate) fn private_changed(&self, block: BlockId, range: (u64, u64)) {
        let mut state = self.lock();
        let number = state.next_seq + 1;
        state.private_overs.owe(block, range, number);
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, WorkState> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        waits::took();
        lock(&self.state)
    }

    /// The staging lock ([`Work::staging`]).
    fn staging(&self) -> MutexGuard<'_, Staging> {
        lock(&self.staging)
    }

    /// For the device tests: the submit thread passes no more until [`resume`](Self::resume).
    /// Returns once it waits between passes, or panics after ten seconds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn pause(&self) {
        use std::time::{Duration, Instant};
        let mut state = self.lock();
        state.paused = true;
        state.dirty = true;
        self.wake(state);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !self.lock().parked {
            assert!(
                Instant::now() < deadline,
                "the submit thread paused within 10 s"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// For the device tests: the submit thread passes again ([`pause`](Self::pause)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn resume(&self) {
        let mut state = self.lock();
        state.paused = false;
        state.dirty = true;
        self.wake(state);
    }

    /// For the device tests: whether a flush waits for the submit thread to send the uploads
    /// ([`flush`](Self::flush)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn flushing(&self) -> bool {
        self.lock().flush > 0
    }

    /// For the device tests: a segment of the next submission of a group's command buffers, behind
    /// its uploads, waits on the GPU for `semaphore` to reach `value`, which the test signals: the
    /// one at `at`. A device test must not wait for an earlier command buffer's completion while
    /// a later raw batch, such as the one this holds, waits for the test's host: on a driver whose
    /// query read waits for the device's idle (lavapipe, `lvp_query.c:122`), the earlier command
    /// buffer's status and handlers trail that batch.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_next(&self, at: HoldAt, semaphore: vk::Semaphore, value: u64) {
        *lock(&self.held_back) = Some((at, semaphore, value));
    }

    /// For the device tests: no submission waits for a semaphore [`hold_next`](Self::hold_next)
    /// named, but one that took it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_none(&self) {
        lock(&self.held_back).take();
    }

    /// For the device tests: whether the submit thread took in every change made so far: a pass
    /// that began after the last of them ended, or gave the lock up.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn taken_in(&self) -> bool {
        !self.lock().dirty
    }

    /// For the device tests: each command buffer of a group as the group went, its place in the
    /// commit order and the progress value it retires at, in the order given: one value for a
    /// group that goes as one submission, a value of each member's own where it goes member by
    /// member.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn assigned(&self) -> Vec<(u64, u64)> {
        self.lock().assigned.clone()
    }

    /// For the device tests: what the submit side holds, read at once, for a wait that timed
    /// out: across its queues, the command buffers enqueued or committed and not wholly
    /// submitted, those committed, the heads held for an event's value, the groups staged and
    /// not submitted, and the submissions not seen complete, with the progress value of the
    /// last; and the device's first loss as it is recorded (its call, result and fault), with the
    /// last submission's progress value when it came. Its lock is tried for a second: one held
    /// longer is named, not waited for.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stall(&self) -> String {
        use std::sync::TryLockError;
        use std::time::{Duration, Instant};
        let deadline = Instant::now() + Duration::from_secs(1);
        let state = loop {
            match self.state.try_lock() {
                Ok(state) => break state,
                Err(TryLockError::Poisoned(poisoned)) => break poisoned.into_inner(),
                Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(TryLockError::WouldBlock) => {
                    return "the submit side's lock held by another thread for a second".to_owned();
                }
            }
        };
        let fifos = &state.fifos;
        let entries: usize = fifos.iter().map(|fifo| fifo.entries.len()).sum();
        let committed = (fifos.iter().flat_map(|fifo| &fifo.entries))
            .filter(|entry| entry.pending().is_some())
            .count();
        let held = fifos
            .iter()
            .filter(|fifo| fifo.held_since.is_some())
            .count();
        let staged = fifos.iter().filter(|fifo| fifo.group.is_some()).count();
        let in_flight: usize = fifos.iter().map(|fifo| fifo.in_flight.len()).sum();
        let loss = match &state.loss {
            None => "not lost".to_owned(),
            Some(loss) => format!(
                "lost at the last submission's progress {}: {loss:?}",
                state.lost_at
            ),
        };
        format!(
            "the submit side: {} queues, {entries} command buffers not wholly submitted ({committed} \
             committed), {held} heads held for an event's value, {staged} groups staged, \
             {in_flight} submissions not seen complete, the last at progress {}; {loss}",
            fifos.len(),
            state.progress,
        )
    }

    /// Lets the work lock go after a change recorded in `state`, and wakes the submit thread where
    /// it sleeps. The thread marks its sleep under the lock and gives the lock up as it falls asleep
    /// ([`sleep`](Self::sleep)), so a change made under the lock finds the mark, or comes before the
    /// thread's last look at what changed.
    pub(crate) fn wake(&self, state: MutexGuard<'_, WorkState>) {
        let asleep = state.asleep;
        drop(state);
        if asleep {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            self.wakes.fetch_add(1, Ordering::SeqCst);
            self.changed.notify_one();
        }
    }

    /// The submit thread sleeps until a change wakes it ([`wake`](Self::wake)), for `limit` at most:
    /// it alone sleeps on [`changed`](Self::changed), and looks at `state` before each sleep.
    fn sleep<'a>(
        &self,
        mut state: MutexGuard<'a, WorkState>,
        limit: Option<Duration>,
    ) -> MutexGuard<'a, WorkState> {
        state.asleep = true;
        state = match limit {
            None => (self.changed.wait(state)).unwrap_or_else(PoisonError::into_inner),
            Some(limit) => {
                let slept = self.changed.wait_timeout(state, limit);
                slept.unwrap_or_else(PoisonError::into_inner).0
            }
        };
        state.asleep = false;
        state
    }

    /// `state` once no thread is out for a segment's recording ([`hand_over`]), whose command buffer
    /// the caller ends: the thread puts what it recorded there first.
    fn all_in<'a>(&'a self, mut state: MutexGuard<'a, WorkState>) -> MutexGuard<'a, WorkState> {
        while state.out {
            state = self.sleep(state, None);
        }
        state
    }

    /// The host is about to raise an event's value: the uploads of the calls it made so far go
    /// ahead of every command buffer that waits for it, those committed before the calls among
    /// them, as each such call ended before the value rose. The next group to go takes them,
    /// whichever queue's: nothing it holds waits for them, and what the value lets go, itself or
    /// through another queue's signal, goes in it or after it.
    pub(crate) fn host_raises(&self) {
        let mut state = self.lock();
        let last = state.upload.as_ref().or(state.sealed.back());
        if let Some(number) = last.map(|upload| upload.number) {
            state.raised = number;
        }
    }

    /// A host value rose: held segments may go.
    pub(crate) fn poke(&self) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.pokes.fetch_add(1, Ordering::SeqCst);
        let mut state = self.lock();
        state.dirty = true;
        self.wake(state);
    }

    /// Submissions completed through `reached`: where a queue holds a group or a command buffer for
    /// room, it may go. A completion short of the submission whose end leaves room, as a member of
    /// a group sent member by member before its last, wakes nothing.
    pub(crate) fn completed(&self, reached: u64) {
        let at = self.wake_at.load(Ordering::SeqCst);
        if at != u64::MAX && reached >= at {
            self.poke();
        }
    }

    /// Whether a queue holds a group or a command buffer that may wait for room, as the last pass
    /// left them: a completion wakes the submit thread for it ([`completed`](Self::completed)).
    fn holds_for_room(&self) -> bool {
        self.wake_at.load(Ordering::SeqCst) != u64::MAX
    }

    /// [`ROOM_LIMIT`], or what a device test set in its place.
    fn room_limit(&self) -> Duration {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let set @ 1.. = self.room_limit.load(Ordering::Relaxed) {
            return Duration::from_millis(set);
        }
        ROOM_LIMIT
    }

    /// The host is to wait for `cb`: where it is committed and not yet submitted, the group it is
    /// in goes at once, or, where it is not yet staged, the group held ahead of it and the one it
    /// joins. Nothing for a command buffer submitted, ended or not committed. It takes the lock
    /// briefly and waits for no GPU work.
    pub(crate) fn send(&self, cb: &Arc<CbInner>) {
        let mut state = self.lock();
        let Some(fifo) = (state.fifos.iter_mut()).find(|fifo| fifo.queue.is(&cb.queue)) else {
            return;
        };
        let held = (fifo.group.as_ref()).and_then(|group| {
            (group.finished.iter())
                .any(|(joined, pending)| pending.error.is_none() && Arc::ptr_eq(joined, cb))
                .then_some(group.first)
        });
        let place = held.or_else(|| {
            (fifo.entries.iter())
                .find(|entry| {
                    let committed = entry.committed.as_ref();
                    committed
                        .is_some_and(|(of, pending)| pending.error.is_none() && Arc::ptr_eq(of, cb))
                })
                .map(|entry| entry.place)
        });
        let Some(place) = place.filter(|&place| place > fifo.send_through) else {
            return;
        };
        fifo.send_through = place;
        state.dirty = true;
        self.wake(state);
    }

    /// Records into the upload of the next commit ([`WorkState::current`]) with `record`, which is
    /// given the device and the upload's command buffer, recording, under the work lock:
    /// commands that go ahead of every later commit, on every queue, in the first submission
    /// with a command buffer committed after the call. The upload keeps each of `held`
    /// until it retires, and `stage`, the staging of a copy [`stage`](Self::stage) gave, its span
    /// of a region until the submission completes. A texture of `held` not yet in its home
    /// layout is moved there first, in the upload that goes ahead of every command buffer
    /// committed since it was made ([`WorkState::current_holding`]).
    ///
    /// Where the uploads not yet submitted are full ([`UPLOAD_ENTRIES`], [`UPLOAD_BYTES`]),
    /// they are submitted and the call waits for them to complete first, without the lock. Where
    /// their spans of the staging regions reach half a region, they are submitted, and the call
    /// does not wait. Where the call fails, `stage`'s span is given up.
    ///
    /// Err: [`Error::Quiesced`]; [`Error::Vulkan`] where a command pool or buffer cannot be made,
    /// and with `VK_ERROR_DEVICE_LOST` where the device is lost while the call waits.
    pub(crate) fn upload<const N: usize>(
        &self,
        core: &Core,
        stage: Option<&Stage>,
        held: [Held; N],
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), Error> {
        self.record_upload(core, stage, held, |device, upload| {
            record(device, upload.command(core))
        })
    }

    /// [`upload`](Self::upload) of a copy from `stage` into `image`, which the upload keeps with
    /// those of the calls beside it, all between two barriers (`crate::replaces`).
    ///
    /// Err: as [`upload`](Self::upload).
    pub(crate) fn replace(
        &self,
        core: &Core,
        stage: &Stage,
        image: Arc<Image>,
        replace: Replace,
    ) -> Result<(), Error> {
        self.record_upload(core, Some(stage), [Held::Texture(image)], |_, upload| {
            upload.replace(core, replace)
        })
    }

    /// [`upload`](Self::upload) of copies from `stage` into the blocks `into` of the texture whose
    /// image `image` is, which `record` records and notes the unpacks of
    /// (`crate::texture::blocks`): those wait for the upload's end, behind every such call's
    /// copies, unless one of `into` is met by an unpack that waits already, or as many wait as may,
    /// which are recorded first. No barrier goes ahead of the copies (`crate::texture::blocks` says
    /// what orders them behind the blocks' earlier uses). The unpacks go through `through`, memory
    /// taken for `into`, or through longer memory another call gave.
    ///
    /// Of a heap's texture, placed as `place`, the copies are a host write of the placement
    /// ([`alias::host_write`]), behind a barrier, as another resource's use of its bytes may have
    /// none behind it; and the unpacks are recorded with them, as the upload's next call may write
    /// the bytes by way of the other resource.
    ///
    /// Err: as [`upload`](Self::upload).
    pub(crate) fn blocks(
        &self,
        core: &Core,
        stage: &Stage,
        (image, through): (Arc<Image>, Arc<Block>),
        (into, place): (&[Boxed], Option<&alias::Placement>),
        record: impl FnOnce(vk::CommandBuffer, &mut Unpacks),
    ) -> Result<(), Error> {
        let held = [
            Held::Texture(Arc::clone(&image)),
            Held::Block(Arc::clone(&through)),
        ];
        self.record_upload(core, Some(stage), held, |device, upload| {
            let kept = &upload.unpacks;
            let full = !kept.is_empty() && kept.len() + into.len() > blocks::MOST;
            if full || into.iter().any(|boxed| kept.meets(&image, boxed)) {
                upload.unpack(core);
            }
            let command = upload.command(core);
            upload.unpacks.pass_through(through);
            if let Some(place) = place {
                // SAFETY: the upload's command buffer, recording outside a rendering under the work
                // lock, and the upload keeps the texture until it retires.
                unsafe { alias::host_write(core, command, place) };
                record::barrier(device, command, Reach::Commands);
                core.counters.count(Metric::UploadBarriers);
            }
            record(command, &mut upload.unpacks);
            if place.is_some() {
                upload.unpack(core);
            }
        })
    }

    /// The work lock, once the uploads not yet submitted have room for a call: where they are full
    /// ([`WorkState::full`]), they are submitted and the call waits for them to complete, without
    /// the lock.
    ///
    /// Err: [`Error::Quiesced`]; [`Error::Vulkan`] with `VK_ERROR_DEVICE_LOST` where the device is
    /// lost while the call waits; [`Refusal::WaitOnOwnThread`] on the submit thread, for the wait.
    fn room(&self, core: &Core) -> Result<MutexGuard<'_, WorkState>, Error> {
        let mut state = self.lock();
        loop {
            if state.closed {
                return Err(Error::Quiesced);
            }
            let released = self.released.load(Ordering::Relaxed);
            if !state.full(released) {
                return Ok(state);
            }
            let value = state.flush_awaited();
            self.wake(state);
            core.counters.count(Metric::UploadWaits);
            core.done.wait(core, value)?;
            state = self.lock();
        }
    }

    /// `didModifyRange:` of a Managed buffer with a device copy: the consumer's bytes
    /// `start..end` of `buffer` changed, `whole` where the copy-in may take all of it in their
    /// place ([`crate::ModifiedRange`]). The range is only named, merged with the buffer's others
    /// where they overlap or touch, holding the buffer weakly; the first commit whose encoders name
    /// the buffer copies it in ([`capture`](Self::capture)) where the buffer still lives. It
    /// allocates nothing.
    ///
    /// Err: [`Error::Quiesced`].
    pub(crate) fn modify(
        &self,
        buffer: &Arc<BufferInner>,
        start: u64,
        end: u64,
        whole: bool,
    ) -> Result<(), Error> {
        let mut state = self.lock();
        if state.closed {
            return Err(Error::Quiesced);
        }
        state.changes.add(buffer, start, end, whole);
        Ok(())
    }

    /// A Managed buffer with a device copy made with its first `end` bytes the consumer's: the
    /// first commit that names it copies them in ([`capture`](Self::capture)), where the buffer
    /// still lives, and the next that may reach it by its address does so early
    /// ([`capture::Changes::made`]). It allocates nothing past the entries.
    ///
    /// Err: [`Error::Quiesced`].
    pub(crate) fn made(&self, buffer: &Arc<BufferInner>, end: u64) -> Result<(), Error> {
        let mut state = self.lock();
        if state.closed {
            return Err(Error::Quiesced);
        }
        state.changes.made(buffer, end);
        Ok(())
    }

    /// At every commit, with commands or none, on the committing thread, under the work lock
    /// `state`, which it keeps: takes the ranges named and not yet taken of each Managed buffer
    /// the committing command buffer's encoders name (`names`, `crate::capture`), with the first
    /// bytes of a new one ([`made`](Self::made)), and, where it may reach a buffer `by_address`,
    /// the first bytes of every one made since the last such commit, into one copy-in, GPU copies
    /// from the consumers' blocks into the device copies, recorded into a command
    /// buffer of its own, or cut into one for each [`COPY_RUN`] bytes ([`capture::copy_in`]); none
    /// where there are none. Every other buffer's
    /// ranges stay named. It waits at the committing command buffer's number, the next in the
    /// commit order ([`WorkState::seq`]), for the first command buffer submitted that is numbered
    /// at or after it ([`capture::Captured`]). A commit that fails after its capture leaves it
    /// there, for the next.
    ///
    /// Err: [`Error::Quiesced`]; what making the copy-in's command buffer returns. The ranges are
    /// then named again, for the next commit that names their buffers.
    pub(crate) fn capture<'a>(
        &'a self,
        core: &Core,
        mut state: MutexGuard<'a, WorkState>,
        names: &capture::Names<'_>,
        by_address: capture::ByAddress,
    ) -> Result<MutexGuard<'a, WorkState>, Error> {
        let named = state.changes.take(names, by_address);
        if named.is_empty() {
            return Ok(state);
        }
        if state.closed {
            return Err(self.unwind(state, &named, Error::Quiesced));
        }
        let number = state.next_seq + 1;
        if let Err(failed) = capture::copy_in(core, named, number, &mut state.changes.captured) {
            let (error, named) = *failed;
            return Err(self.unwind(state, &named, error));
        }
        Ok(state)
    }

    /// A capture that cannot finish: its ranges `named` are named again, for the next commit that
    /// names their buffers (none once the device is closed: its submit thread forgot the ranges at
    /// its end), and `error` is the commit's.
    fn unwind(
        &self,
        mut state: MutexGuard<'_, WorkState>,
        named: &[Modified],
        error: Error,
    ) -> Error {
        let again = if state.closed { &[] } else { named };
        state.changes.give_up(again);
        error
    }

    /// [`upload`](Self::upload), `record` given the upload itself.
    fn record_upload<const N: usize>(
        &self,
        core: &Core,
        stage: Option<&Stage>,
        held: [Held; N],
        record: impl FnOnce(&ash::Device, &mut Upload),
    ) -> Result<(), Error> {
        let recorded = self.record_held(core, stage, held, record);
        if let (true, Some(stage)) = (recorded.is_err(), stage) {
            self.give_up(stage);
        }
        recorded
    }

    /// [`record_upload`](Self::record_upload) up to the span's give-up on a failure.
    fn record_held<const N: usize>(
        &self,
        core: &Core,
        stage: Option<&Stage>,
        held: [Held; N],
        record: impl FnOnce(&ash::Device, &mut Upload),
    ) -> Result<(), Error> {
        let mut state = self.room(core)?;
        let device = &core.device;
        let (upload, homes) = state.current_holding(core, &held)?;
        upload.home(core, &homes);
        record(device, upload);
        upload.entries += 1;
        for item in held {
            if upload.held.position(&item).is_none() {
                upload.held.push(item);
            }
        }
        state.uploads += 1;
        let mut half = false;
        if let Some(stage) = stage {
            let upload = state.upload.as_mut().expect("the upload recorded into");
            upload.spans.push((stage.region, stage.number));
            upload.span_bytes += stage.len;
            let mut staging = self.staging();
            if let Some(region) = staging.region(stage.region) {
                region.ring.set(stage.number, At::Recorded);
            }
            self.release_spans(&staging);
            drop(staging);
            let spans: u64 = state.unsent().map(|upload| upload.span_bytes).sum();
            half = spans >= REGION_LEN / 2;
        }
        if half {
            state.flush();
            self.wake(state);
        }
        Ok(())
    }

    /// Staging for a copy, or a band of one, of `len` bytes, at most [`BAND_LEN`]: a span of one
    /// of the device's staging regions, the first in slot order with room. The first copy makes
    /// the first region ([`make_region`](Self::make_region)), and the first after the device was
    /// quiet with no block of the pool held too ([`idle_region`](Self::idle_region)); a call that
    /// finds no room in the regions made makes a further one, while fewer than [`REGIONS`] are
    /// made, and takes its span there.
    /// The call takes the staging lock ([`Work::staging`]) and no work lock, but where it submits
    /// the uploads. The call is one of the device's events
    /// ([`Pool::event`](crate::memory::Pool::event)). Where every region is made, or the make of a
    /// further one failed, as it does on a device short of memory, and none made has room, the
    /// call waits, without the locks, for what frees a region's oldest span: the earliest
    /// submission that carries one, or, where none is submitted, the uploads not yet submitted,
    /// submitted then, under the work lock. Where other calls hold every
    /// region's oldest span, still writing its bytes or reading them, the call sleeps on
    /// [`spans`](Work::spans) until a call releases one ([`release_spans`](Self::release_spans)),
    /// counted in [`Metrics::staging_sleeps`](crate::Metrics::staging_sleeps). `read` keeps the
    /// span until [`unread`](Self::unread), for a copy the host reads once it completed. The
    /// caller passes the stage to [`upload`](Self::upload).
    ///
    /// Err: [`Error::Quiesced`]; what making the first region can return; [`Error::Vulkan`] with
    /// `VK_ERROR_DEVICE_LOST` where the device is lost while the call waits;
    /// [`Refusal::WaitOnOwnThread`] on the submit thread where the call would wait.
    pub(crate) fn stage(&self, core: &Core, len: u64, read: bool) -> Result<Stage, Error> {
        debug_assert!(len <= BAND_LEN, "a band of {len} bytes");
        // Counted, at the time now, before the staging lock is taken (the lock order,
        // [`Work::staging`]).
        core.pool.event(crate::host_time());
        let mut staging = self.staging();
        // The progress value known complete: what the completion thread has seen, or what this
        // call waited for.
        let mut completed = core.done.completed();
        // Whether this call's make of a further region failed.
        let mut short = false;
        loop {
            if staging.closed {
                return Err(Error::Quiesced);
            }
            let known = completed.max(core.done.completed());
            for (slot, region) in staging.regions.iter_mut().enumerate() {
                let Some(region) = region else {
                    continue;
                };
                region.ring.reclaim(known);
                if let Some((number, offset)) = region.ring.take(len, read) {
                    region.empty_since = None;
                    return Ok(Stage {
                        region: slot,
                        number,
                        len,
                        buffer: region.own.buffer,
                        offset,
                        host: region.host(offset),
                        memory: region.own.memory,
                        size: region.own.bytes,
                    });
                }
            }
            // No room: a region more, in the first free slot, unless this call could make none and
            // one is made, whose spans come free.
            let made = staging.regions.iter().flatten().count();
            if made < REGIONS && !(short && made > 0) {
                staging = match self.make_region(core, staging) {
                    Ok(staging) => staging,
                    Err(_) if made > 0 => {
                        short = true;
                        self.staging()
                    }
                    Err(error) => return Err(error),
                };
                continue;
            }
            // What frees a span soonest: the earliest submission that carries a region's oldest,
            // else the uploads not yet submitted that carry one. A region with no span live has
            // room for any span of at most its length, so each has an oldest span here.
            let (mut submitted, mut pending) = (None, false);
            let oldest =
                (staging.regions.iter().flatten()).filter_map(|region| region.ring.oldest());
            for oldest in oldest {
                match oldest {
                    Oldest::Submitted(value) => {
                        submitted = Some(submitted.map_or(value, |first: u64| first.min(value)));
                    }
                    Oldest::Pending => pending = true,
                    Oldest::Busy => {}
                }
            }
            let value = match (submitted, pending) {
                (Some(value), _) => {
                    drop(staging);
                    value
                }
                // The uploads go under the work lock, taken without the staging lock (the lock
                // order, [`Work::staging`]). Where the submit thread took them meanwhile, the
                // value is that of the submission made last, and the call looks again after it.
                (None, true) => {
                    drop(staging);
                    let mut state = self.lock();
                    let value = state.flush_awaited();
                    self.wake(state);
                    value
                }
                // Other calls finish writing or reading every region's oldest span: a release
                // wakes this one.
                (None, false) => {
                    if crate::device::on_submit_thread(core) {
                        return Err(Error::Refused(Refusal::WaitOnOwnThread));
                    }
                    if staging.lost {
                        return Err(Error::Vulkan {
                            call: "vkWaitSemaphores",
                            result: vk::Result::ERROR_DEVICE_LOST,
                        });
                    }
                    core.counters.count(Metric::StagingSleeps);
                    staging.span_sleepers += 1;
                    staging = (self.spans.wait(staging)).unwrap_or_else(PoisonError::into_inner);
                    staging.span_sleepers -= 1;
                    continue;
                }
            };
            core.counters.count(Metric::UploadWaits);
            core.done.wait(core, value)?;
            completed = completed.max(value);
            staging = self.staging();
        }
    }

    /// The host no longer reads `stage`'s span.
    pub(crate) fn unread(&self, stage: &Stage) {
        let mut staging = self.staging();
        if let Some(region) = staging.region(stage.region) {
            region.ring.unread(stage.number);
        }
        self.release_spans(&staging);
    }

    /// Gives up `stage`'s span, with no copy recorded.
    fn give_up(&self, stage: &Stage) {
        let mut staging = self.staging();
        if let Some(region) = staging.region(stage.region) {
            region.ring.set(stage.number, At::Done);
            region.ring.unread(stage.number);
        }
        self.release_spans(&staging);
    }

    /// Wakes the staging calls asleep for a span another call holds ([`stage`](Self::stage)), where
    /// any sleep: after a change, under the staging lock `staging`, that can release the region's
    /// oldest span, or end the wait. Three changes release a span a call sleeps for: its copy
    /// recorded, its give-up, and its read's end. A span's later moves, to its submission or given
    /// up with an upload not yet submitted, are of recorded spans, for which no call sleeps: one
    /// finding its oldest span recorded submits the uploads and waits for the GPU instead.
    fn release_spans(&self, staging: &Staging) {
        if staging.span_sleepers > 0 {
            self.spans.notify_all();
        }
    }

    /// Makes a staging region in the first free slot, on the thread of the copy that needs it,
    /// counted in
    /// [`Metrics::staging_region_allocations`](crate::Metrics::staging_region_allocations): the
    /// first region where none is made, else a further one, whose making wakes the block-maker
    /// thread to weigh it ([`idle_region`](Self::idle_region)). One make runs at a time
    /// ([`Staging::region_making`]): a call that finds another's in flight waits, without the
    /// lock, for it to end, and makes none, so its caller looks again at the regions made, and
    /// makes one only where they have no room. So two first copies make one region, and no call
    /// allocates one it then frees. Takes the staging lock `staging`, and gives it back.
    ///
    /// Err: what [`Region::new`] returns.
    fn make_region<'a>(
        &'a self,
        core: &Core,
        mut staging: MutexGuard<'a, Staging>,
    ) -> Result<MutexGuard<'a, Staging>, Error> {
        if staging.region_making {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            {
                staging.region_waiters += 1;
            }
            staging = (self.spans.wait(staging)).unwrap_or_else(PoisonError::into_inner);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            {
                staging.region_waiters -= 1;
            }
            return Ok(staging);
        }
        staging.region_making = true;
        drop(staging);
        // A panic of the consumer's unmap in it goes on out of the call, once the calls waiting
        // for this make may make one themselves.
        let made = panic::catch_unwind(AssertUnwindSafe(|| Region::new(core)));
        let mut staging = self.staging();
        staging.region_making = false;
        // The calls waiting for this make look again: at the region, or, where it failed, to
        // make one themselves.
        self.spans.notify_all();
        let made = match made {
            Ok(made) => made?,
            Err(panicked) => {
                drop(staging);
                panic::resume_unwind(panicked)
            }
        };
        // Only a make fills a slot, one at a time, and the caller found one free.
        match (
            staging.closed,
            staging.regions.iter().position(Option::is_none),
        ) {
            (false, Some(slot)) => {
                staging.regions[slot] = Some(made);
                core.counters.rise_by(Gauge::StagingBytes, REGION_LEN);
                if slot > 0 {
                    drop(staging);
                    // The block-maker thread weighs the further region from now on.
                    core.pool.nudge();
                    staging = self.staging();
                }
            }
            _ => {
                drop(staging);
                // SAFETY: the device closed while it was made; nothing used it.
                unsafe { made.own.free(core) };
                staging = self.staging();
            }
        }
        Ok(staging)
    }

    /// For the device tests: the calls waiting now for another call's make of a staging region
    /// to end.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn region_waiters(&self) -> usize {
        self.staging().region_waiters
    }

    /// On the idle rule's pass `pass`: a staging region with no span live, while no make of one
    /// runs, taken out of the work's hands for the pass to free. Once the device is quiet
    /// (`crate::memory::QUIET_NANOS`), any such further region, and the first where `first`: the
    /// device is quiet and holds no block of the pool, so a device that holds one keeps its first
    /// region through a quiet second and the copy that ends the quiet makes none; for a call
    /// short of memory, a further one; else a further one with no span live for the quiet time by
    /// the idle rule's clock, since a pass first found it so (`Region::empty_since`), whether or
    /// not the first region is in use. Else `Err`, the wake at which an empty further region is
    /// due where nothing changes, or `None`. A further region with a span live sets `held`, so a
    /// retirement round wakes the thread to look again (the caller stored `Pool::awaiting`
    /// first). The next copy that finds no room makes a region again
    /// ([`make_region`](Self::make_region)).
    pub(crate) fn idle_region(
        &self,
        core: &Core,
        pass: Pass,
        first: bool,
        held: &mut bool,
    ) -> Option<Result<Loose, Wake>> {
        if pass == Pass::Quiet {
            // The program is done reading: the texels read ahead for it go too.
            *lock(&core.rows_ahead) = None;
        }
        let mut staging = self.staging();
        if staging.region_making || staging.closed {
            return None;
        }
        let completed = core.done.completed();
        let mut wake = None;
        let mut gone = None;
        // The regions made last go first; the first only where `first` lets it go.
        for (slot, region) in staging.regions.iter_mut().enumerate().rev() {
            let Some(region) = region else {
                continue;
            };
            if slot == 0 && !first {
                continue;
            }
            region.ring.reclaim(completed);
            if region.ring.oldest().is_some() {
                region.empty_since = None;
                *held |= slot > 0;
                continue;
            }
            let due = match pass {
                Pass::At(now) => {
                    let due =
                        (region.empty_since.get_or_insert(now.at)).saturating_add(QUIET_NANOS);
                    match now.at < due {
                        true => Due::At(due),
                        false => Due::Now,
                    }
                }
                Pass::Short | Pass::Quiet => Due::Now,
            };
            match due {
                Due::Now => {
                    gone = Some(slot);
                    break;
                }
                due => wake = Some(Wake::of(due).min(wake.unwrap_or_default())),
            }
        }
        let Some(slot) = gone else {
            return wake.map(Err);
        };
        staging.regions[slot]
            .take()
            .map(|region| Ok(region.into_loose()))
    }

    /// At teardown: the staging regions, for the core to free.
    pub(crate) fn take_regions(&mut self) -> Vec<Region> {
        let staging = self
            .staging
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        staging
            .regions
            .iter_mut()
            .filter_map(Option::take)
            .collect()
    }

    /// A new texture's `image`, or a drawable's acquired again: the upload of the next commit
    /// ([`WorkState::current`]) keeps it, and the submission that takes that upload moves it to
    /// its home layout where it still lives, holding it from then; until then nothing holds it.
    /// Where its move home copies from the zero source, the zero source is made first
    /// ([`fill::zeros`]), off the work lock.
    ///
    /// Err: [`Error::Quiesced`]; [`Error::Vulkan`] where a command pool or buffer cannot be made;
    /// what [`fill::zeros`] returns.
    pub(crate) fn home(&self, core: &Core, image: &Arc<Image>) -> Result<(), Error> {
        if image.copies_zeros() {
            fill::zeros(core)?;
        }
        let mut state = self.lock();
        if state.closed {
            return Err(Error::Quiesced);
        }
        let upload = state.current(core)?;
        image.owe_home();
        if upload.homes.len() >= upload.prune_at {
            upload.homes.retain(|home| home.strong_count() > 0);
            upload.prune_at = (upload.homes.len() * 2).max(HOMES_PRUNE);
        }
        upload.homes.push(Arc::downgrade(image));
        Ok(())
    }

    /// A texture whose image an upload holds is released: its `bytes` count against the
    /// [`UPLOAD_BYTES`] of the uploads not yet submitted. An upload already submitted frees it
    /// soon; counting it anyway can only submit the others sooner.
    pub(crate) fn released(&self, bytes: u64) {
        self.released.fetch_add(bytes, Ordering::Relaxed);
    }

    /// A texture over `buffer`'s device copy in an image of its own was released owing its copy
    /// back: the upload that leads the next group to go makes it ([`WorkState::close`]).
    pub(crate) fn owe_back(&self, buffer: &Arc<BufferInner>) {
        let mut owed = lock(&self.owed);
        if !(owed.iter()).any(|held| std::ptr::eq(held.as_ptr(), Arc::as_ptr(buffer))) {
            owed.push(Arc::downgrade(buffer));
        }
    }

    /// A texture over `buffer`'s device copy in an image of its own is made: the device lists the
    /// buffer, once in its life, for [`Work::managed_owing`]. Buffers gone leave the list where it
    /// would grow, so it never exceeds twice the live ones it lists.
    pub(crate) fn list_over(&self, buffer: &Arc<BufferInner>) {
        if buffer.over_entries().listed() {
            return;
        }
        let mut over = lock(&self.over);
        if over.len() == over.capacity() {
            over.retain(|buffer| buffer.strong_count() > 0);
            let live = over.len();
            over.reserve_exact(live.max(capture::SWEEP_FLOOR));
        }
        over.push(Arc::downgrade(buffer));
    }

    /// The Managed buffers whose device copies are behind what a commit that names them would
    /// make them: with ranges named and not taken, or first bytes no commit that names them took, or
    /// captured by a command buffer that never ran and taken by none since (`crate::capture`), or with a copy back owed by a texture over them, live or released
    /// (`crate::over::ManagedOvers`). A buffer may be named more than once.
    pub(crate) fn managed_owing(&self) -> Vec<Arc<BufferInner>> {
        let mut owing: Vec<Arc<BufferInner>> = self.lock().changes.owing().collect();
        let over: Vec<Arc<BufferInner>> =
            lock(&self.over).iter().filter_map(Weak::upgrade).collect();
        owing.extend((over.into_iter()).filter(|buffer| buffer.over_entries().owes_back()));
        owing
    }

    /// The consumer released `block`: where an upload not yet submitted holds it, the release is
    /// a held one ([`release`](Self::release)), and its length counts against their
    /// [`UPLOAD_BYTES`]. An upload holds it for a fill of its own or, where a Managed buffer's
    /// device copy lies in it, for the zeros of that copy; while such a buffer lives, its block
    /// stays whatever goes, so the release sends nothing and its length counts alone.
    pub(crate) fn release_block(&self, core: &Core, block: &Arc<Block>) {
        let len = block.memory.len;
        let held = Held::Block(Arc::clone(block));
        let mut counted = false;
        self.released_at(core, len, |upload| {
            let own = upload.position(&held);
            let copies = upload.copies(block);
            // Under the work lock, before the uploads go: the submission that takes them starts the
            // count again, and bytes added after it would count against the uploads after them.
            if !counted && (own.is_some() || copies.is_some()) {
                counted = true;
                self.released(len);
            }
            let alone = copies.and_then(|(at, alone)| alone.then_some(at));
            own.into_iter().chain(alone).min()
        });
    }

    /// The last holder of `held` outside the uploads let go of it, `bytes` of a texture's image
    /// or of a block: whether an upload not yet submitted holds it. Such a release is counted
    /// ([`Metrics::held_releases`](crate::Metrics::held_releases), with its bytes), as one that
    /// starts a send where no such release came since those uploads came to hold it
    /// ([`Metrics::held_release_starts`](crate::Metrics::held_release_starts)), and every upload
    /// not yet submitted goes at once, alone where no group goes, with no wait
    /// ([`flush`](Self::flush)), so what they hold is freed once they complete, with no later
    /// call.
    pub(crate) fn release(&self, core: &Core, held: &Held, bytes: u64) -> bool {
        self.released_at(core, bytes, |upload| upload.position(held))
    }

    /// [`release`](Self::release) of what `at` finds the first place of among what an upload keeps.
    fn released_at(
        &self,
        core: &Core,
        bytes: u64,
        mut at: impl FnMut(&HeldList) -> Option<usize>,
    ) -> bool {
        let mut state = self.lock();
        let mut holds = false;
        let mut starts = false;
        for upload in state.unsent() {
            if let Some(at) = at(&upload.held) {
                holds = true;
                starts |= at >= upload.met;
            }
        }
        if !holds {
            return false;
        }
        core.counters.held_release(bytes, starts);
        for upload in state.unsent_mut() {
            upload.met = upload.held.len();
        }
        state.flush();
        self.wake(state);
        true
    }

    /// For the device tests: the calls of the uploads not yet submitted, the bytes they alone
    /// keep, and the new textures awaiting their home layout.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn pending(&self) -> (usize, u64, usize) {
        let state = self.lock();
        let released = self.released.load(Ordering::Relaxed);
        let entries = state.unsent_calls();
        let homes = state.unsent().map(|upload| upload.homes.len()).sum();
        (entries, released, homes)
    }

    /// For the device tests: the entries of the Managed buffers' ranges named and of their bytes
    /// made, not yet taken by a commit ([`Changes::entries`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn changes(&self) -> [usize; 3] {
        self.lock().changes.entries()
    }

    /// For the device tests: the staging regions' live spans, region by region in slot order,
    /// each region's oldest first, once each ring has freed what the completion thread has seen
    /// complete (a call frees a region's spans only as it looks for room there); none before a
    /// region is made.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn staging_spans(&self, core: &Core) -> Vec<(u64, u64, crate::staging::At)> {
        let mut staging = self.staging();
        let completed = core.done.completed();
        (staging.regions.iter_mut().flatten())
            .flat_map(|region| {
                region.ring.reclaim(completed);
                region.ring.live()
            })
            .collect()
    }

    /// For the device tests: `queue`'s submissions not seen complete when the submit thread last
    /// looked, and whether it holds a group not yet submitted.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn in_flight(&self, queue: &QueueInner) -> (usize, bool) {
        let state = self.lock();
        (state.fifos.iter().find(|fifo| fifo.queue.is(queue))).map_or((0, false), |fifo| {
            (fifo.in_flight.len(), fifo.group.is_some())
        })
    }

    /// For the device tests: the queues whose head's next segment the submit thread holds for an
    /// event's value ([`WorkState::mark_holds`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn holding(&self) -> usize {
        let state = self.lock();
        (state.fifos.iter())
            .filter(|fifo| {
                (fifo.head()).is_some_and(|pending| {
                    (fifo.held_since).is_some_and(|hold| hold.at == (pending.seq, pending.next))
                })
            })
            .count()
    }

    /// Records the zero fill of `offset..end` of `block` into the upload ([`fill`](Self::fill)).
    ///
    /// Err: as [`fill`](Self::fill).
    pub(crate) fn zero(
        &self,
        core: &Core,
        block: &Arc<Block>,
        offset: u64,
        end: u64,
    ) -> Result<(), Error> {
        let (buffer, base) = block.memory.range(0);
        let held = Held::Block(Arc::clone(block));
        self.fill(core, held, buffer, base + offset, base + end)?;
        if block.memory.host_unwritten() {
            self.private_changed(block.memory.id, (offset, end));
        }
        Ok(())
    }

    /// Records the zero fill of `start..end` of `buffer` into the upload, which keeps `held`, what
    /// holds the buffer, until it retires. The upload's commands are in no order of their own:
    /// a fill that meets bytes an earlier fill of the upload wrote goes after a barrier, so the
    /// two do not write the same bytes at once (a write-after-write hazard). Fills of other bytes
    /// take none. One that meets a fill of an earlier upload of the same submission goes after
    /// a barrier the submission records between them ([`order_fills`]).
    ///
    /// Err: as [`upload`](Self::upload); what [`fill::zeros_for`] returns.
    pub(crate) fn fill(
        &self,
        core: &Core,
        held: Held,
        buffer: vk::Buffer,
        start: u64,
        end: u64,
    ) -> Result<(), Error> {
        let zeros = fill::zeros_for(core, start, end)?;
        self.ordered(
            core,
            None,
            [held],
            (buffer, start, end),
            |device, upload| {
                // SAFETY: the upload's command buffer is recording, under the lock; `held` holds the
                // buffer, which has every usage, `start..end` lies in it, and `zeros` is what
                // `zeros_for` answered for it.
                unsafe { fill::record(device, upload, zeros, buffer, (start, end), 0) }
            },
        )
    }

    /// Records with `record`, given the device and the upload's command buffer, writes of bytes
    /// `start..end` of `block`, a Private block the consumer may have placed other things in, into
    /// the upload, ordered after its earlier writes of those bytes as a fill is
    /// ([`fill`](Self::fill)). The upload keeps each of `held`, `block` among them, until it
    /// retires, and `stage`, where they copy from one, as [`upload`](Self::upload) does.
    ///
    /// Err: as [`upload`](Self::upload).
    pub(crate) fn write<const N: usize>(
        &self,
        core: &Core,
        stage: Option<&Stage>,
        (block, start, end): (&Block, u64, u64),
        held: [Held; N],
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), Error> {
        let (buffer, base) = block.memory.range(0);
        let written = (buffer, base + start, base + end);
        self.ordered(core, stage, held, written, record)?;
        if block.memory.host_unwritten() {
            self.private_changed(block.memory.id, (start, end));
        }
        Ok(())
    }

    /// [`upload`](Self::upload) of commands that write bytes `start..end` of `buffer`, after a
    /// barrier where they meet bytes an earlier such call of the upload wrote.
    fn ordered<const N: usize>(
        &self,
        core: &Core,
        stage: Option<&Stage>,
        held: [Held; N],
        (buffer, start, end): Filled,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), Error> {
        self.record_upload(core, stage, held, |device, upload| {
            let meets = |&(filled, from, to): &Filled| filled == buffer && from < end && start < to;
            if upload.filled.iter().any(meets) {
                record::barrier(device, upload.command(core), Reach::Commands);
                core.counters.count(Metric::UploadBarriers);
                if upload.leading.is_none() {
                    upload.leading = Some(upload.filled.clone());
                }
                upload.filled.clear();
            }
            upload.filled.push((buffer, start, end));
            record(device, upload.command(core));
        })
    }

    /// Has every upload not yet submitted go at once, in the submit thread's next submission:
    /// alone where no group goes, else in a batch of their own ahead of the group's, which
    /// signals a progress value of its own ([`WorkState::close`]), and where they use memory
    /// another API shares, as a part of their own, which acquires that memory and releases, ahead
    /// of that value's signal, what the group's first part does not use, in the same
    /// `vkQueueSubmit2` as that part. The progress value at which everything recorded into uploads
    /// so far has completed and is visible to the host, for
    /// [`Done::wait`](crate::complete::Done::wait), and what they alone use of memory another API
    /// shares is that API's again (what the group's first part also uses is so at that part's
    /// release): a wait for it waits for no command buffer of a group that goes in that
    /// submission.
    pub(crate) fn flush(&self) -> u64 {
        let mut state = self.lock();
        let value = state.flush_awaited();
        self.wake(state);
        value
    }

    /// What the device was given so far ([`Moment`]).
    pub(crate) fn moment(&self) -> Moment {
        self.lock().moment()
    }

    /// [`flush`](Self::flush) behind one call that recorded a copy out of an image: the progress
    /// value to wait for, and the moment whose texels the copy read, where the device was given
    /// nothing else since `before`. The copy then goes in the next submission, in a batch of its
    /// own ahead of a group's ([`WorkState::close`]), so a command buffer that goes with it is
    /// counted after that moment.
    pub(crate) fn flush_copy(&self, before: Moment) -> (u64, Option<Moment>) {
        let mut state = self.lock();
        let uploads = before.uploads + 1;
        let alone = state.moment() == Moment { uploads, ..before };
        let value = state.flush_awaited();
        self.wake(state);
        let progress = value;
        (value, alone.then_some(Moment { progress, uploads }))
    }

    /// For the device tests: the point at which everything recorded into uploads so far has
    /// completed, with no submission of its own: the last upload's not yet submitted, whose
    /// submission sets it, and takes every one before it; where none is, the last submission that
    /// took one. [`ready_value`](Self::ready_value) reads it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn ready_point(&self) -> Arc<AtomicU64> {
        let mut guard = self.lock();
        let state = &mut *guard;
        let uploaded = state.uploaded;
        match state.upload.as_mut().or(state.sealed.back_mut()) {
            Some(upload) => Arc::clone(
                upload
                    .ready
                    .get_or_insert_with(|| Arc::new(AtomicU64::new(0))),
            ),
            None => Arc::new(AtomicU64::new(uploaded)),
        }
    }

    /// `made`, just made in memory rt exports to another API (`crate::handed`), owes its making
    /// to the upload of the next commit ([`WorkState::current`]): the submission that takes that
    /// upload, which goes ahead of every command buffer committed after this call, records at
    /// its head, ahead of any acquire, the release of each that still lives to the other API's
    /// queue family, an image's first move out of the undefined layout in the same barrier
    /// ([`Upload::hand_over`]). Nothing holds them until then. The point returned is set to
    /// that submission's progress value ([`ready_value`](Self::ready_value)): the other API's
    /// first access waits for it.
    ///
    /// Err: [`Error::Quiesced`]; [`Error::Vulkan`] where a command pool or buffer cannot be made.
    pub(crate) fn create(&self, core: &Core, made: &[Handed]) -> Result<Arc<AtomicU64>, Error> {
        let mut state = self.lock();
        if state.closed {
            return Err(Error::Quiesced);
        }
        let upload = state.current(core)?;
        if upload.created.len() >= upload.created_prune_at {
            upload.created.retain(|owed| owed.lives());
            upload.created_prune_at = (upload.created.len() * 2).max(HOMES_PRUNE);
        }
        upload.created.extend(made.iter().map(Handed::owed));
        let ready = (upload.ready).get_or_insert_with(|| Arc::new(AtomicU64::new(0)));
        Ok(Arc::clone(ready))
    }

    /// Waits on the calling thread until `point` ([`create`](Self::create)) is reached, having
    /// its submission go at once where it is not yet made ([`ready_value`](Self::ready_value)):
    /// the nanoseconds waited and the runtime's submissions not yet complete as the wait began,
    /// through that one (`Metrics::surface_wait_submissions`).
    ///
    /// Err: [`Error::Vulkan`] where the device is lost first or the progress semaphore cannot be
    /// read.
    pub(crate) fn wait_ready(&self, core: &Core, point: &AtomicU64) -> Result<(u64, u64), Error> {
        // The progress reached is read before `ready_value` can wake the submit thread: a
        // submission it then makes, the making's among them, cannot have completed by the read,
        // so it is counted.
        let began = times::host_time();
        // SAFETY: the progress semaphore is the device's, live while the core is.
        let reached = unsafe { core.device.get_semaphore_counter_value(core.done.progress) }
            .map_err(Error::vulkan("vkGetSemaphoreCounterValue"))?;
        let value = self.ready_value(point);
        core.done.wait(core, value)?;
        let waited = times::host_time().saturating_sub(began);
        Ok((waited, value.saturating_sub(reached)))
    }

    /// The progress value at which `point` ([`create`](Self::create)) is reached: the
    /// value of the submission that took its upload, or where that upload is not yet submitted,
    /// the next submission's, which this call has take it at once ([`flush`](Self::flush)).
    pub(crate) fn ready_value(&self, point: &AtomicU64) -> u64 {
        let mut state = self.lock();
        // A submission takes the upload under this lock, setting the point as it does.
        match point.load(Ordering::Relaxed) {
            0 => {
                let value = state.flush_awaited();
                self.wake(state);
                value
            }
            value => value,
        }
    }

    /// Ends `queue`'s command buffers not yet scheduled with `NotRun`: one not committed at its
    /// commit, the rest in the queue's order as the submit thread reaches each
    /// (`WorkState::step`), behind those scheduled, in a group held or held for room, which go at
    /// once.
    pub(crate) fn abandon(&self, queue: &QueueInner) {
        let mut state = self.lock();
        let Some(fifo) = state.fifos.iter_mut().find(|fifo| fifo.queue.is(queue)) else {
            return;
        };
        let mut uncommitted = Vec::new();
        fifo.entries.retain_mut(|entry| match &mut entry.committed {
            None => {
                uncommitted.extend(ended_uncommitted(
                    &entry.enqueued,
                    CommandBufferError::NotRun,
                ));
                false
            }
            Some((_, pending)) => {
                if pending.held.is_none() {
                    pending.error.get_or_insert(CommandBufferError::NotRun);
                }
                true
            }
        });
        state.dirty = true;
        self.wake(state);
        drop(uncommitted);
    }

    /// Closes the device to commits and uploads, and tells the submit thread to end.
    pub(crate) fn stop(&self) {
        let mut state = self.lock();
        state.closed = true;
        state.dirty = true;
        let mut staging = self.staging();
        staging.closed = true;
        self.release_spans(&staging);
        drop(staging);
        self.wake(state);
    }

    /// At a loss: the submit thread ends everything it holds. The first loss's cause is kept, and
    /// a later one's dropped.
    pub(crate) fn lose(&self, loss: DeviceLoss) {
        let mut state = self.lock();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if state.loss.is_none() {
            state.lost_at = state.progress;
        }
        state.loss.get_or_insert(loss);
        state.dirty = true;
        let mut staging = self.staging();
        staging.lost = true;
        self.release_spans(&staging);
        drop(staging);
        self.wake(state);
    }

    /// The progress value of the last submission.
    pub(crate) fn progress(&self) -> u64 {
        self.lock().progress
    }
}

impl WorkState {
    pub(crate) fn closed(&self) -> bool {
        self.closed
    }

    pub(crate) fn lost(&self) -> bool {
        self.loss.is_some()
    }

    /// Whether the submit thread has ended its work, at the device's loss or as it stopped: from
    /// then on it makes no `vkQueueSubmit2`, as no other thread does, so the driver holds no batch
    /// of the runtime's but those it was given by then. Not at the loss itself, after which a
    /// submission already on its way may still be made.
    pub(crate) fn submits_no_more(&self) -> bool {
        self.ended
    }

    /// Why no submission will signal progress `value`: the device's loss, once nothing more is
    /// submitted, or a stop that came before one was given it. None while one may, or has.
    pub(crate) fn never_signals(&self, value: u64) -> Option<Unsignalled> {
        match (self.ended, self.lost()) {
            (false, _) => None,
            (true, true) => Some(Unsignalled::Lost),
            (true, false) => (value > self.progress).then_some(Unsignalled::Stopped),
        }
    }

    /// The device's first loss, None while it is not lost.
    pub(crate) fn loss(&self) -> Option<DeviceLoss> {
        self.loss.clone()
    }

    /// A queue is made, of the number `make` takes, the next from 1: kept for the fault report,
    /// and the queues dropped since the last was made let go.
    pub(crate) fn queue_made(
        &mut self,
        make: impl FnOnce(u64) -> Arc<QueueInner>,
    ) -> Arc<QueueInner> {
        self.queues_made += 1;
        let queue = make(self.queues_made);
        self.queues.retain(|queue| queue.strong_count() > 0);
        self.queues.push(Arc::downgrade(&queue));
        queue
    }

    /// The device's live queues, in the order made.
    pub(crate) fn queues(&self) -> impl Iterator<Item = Arc<QueueInner>> + '_ {
        self.queues.iter().filter_map(Weak::upgrade)
    }

    /// What the device was given so far.
    fn moment(&self) -> Moment {
        Moment {
            progress: self.progress,
            uploads: self.uploads,
        }
    }

    /// The progress value of the last submission.
    pub(crate) fn last(&self) -> u64 {
        self.progress
    }

    /// The next place in the commit order.
    pub(crate) fn seq(&mut self) -> u64 {
        self.next_seq += 1;
        self.next_seq
    }

    /// Has every upload not yet submitted go at once, alone where no group goes, else with the
    /// group's command buffers, which no host waits for. The upload recording ends here; a later
    /// call begins the next. The caller wakes the thread.
    fn flush(&mut self) -> u64 {
        self.sealed.extend(self.upload.take());
        if self.sealed.is_empty() {
            // Every upload so far went in a submission already made, or some were dropped, and
            // no submission is made from then on: nothing signals the next value.
            return self.progress + u64::from(self.dropped);
        }
        self.flush = self.sealed.len();
        self.dirty = true;
        // The next submission takes them.
        self.progress + 1
    }

    /// [`flush`](Self::flush), for a caller that waits for the uploads on the host: where a group
    /// goes, they end a batch of their own ahead of the group's ([`Work::flush`]). The progress
    /// value at which everything recorded into uploads so far has completed. The caller wakes
    /// the thread.
    fn flush_awaited(&mut self) -> u64 {
        let value = self.flush();
        // Nothing to send is nothing to wait for.
        self.awaited |= self.flush > 0;
        value
    }

    /// The upload a call made now records into: the one of the next commit, numbered as that
    /// commit will be. Where the upload recording holds calls made before the last commit, the
    /// call ends its recording ([`sealed`](WorkState::sealed)): it goes in the first submission
    /// with a command buffer committed at or after its number, or in the next group
    /// behind the host's raise of an event's value ([`Work::host_raises`]), and the call begins the
    /// next. So what each upload holds follows the program's calls and commits alone, whenever
    /// the submit thread takes it. A commit only takes its number ([`seq`](Self::seq)).
    ///
    /// Err: [`Error::Vulkan`] where a command pool or buffer cannot be made.
    fn current(&mut self, core: &Core) -> Result<&mut Upload, Error> {
        let number = self.next_seq + 1;
        let earlier = self.upload.take_if(|upload| upload.number < number);
        self.sealed.extend(earlier);
        let upload = match self.upload.take() {
            Some(upload) => upload,
            None => Upload::begin(core, number)?,
        };
        Ok(self.upload.insert(upload))
    }

    /// The upload a call made now that holds `held` records into ([`current`](Self::current)), and
    /// the moves home it records ahead of the call: those of the images of `held` made since the
    /// last commit. An image made before it moves in the upload sealed at that commit, which lists
    /// it ([`Upload::homes`]) and goes ahead of the committed command buffers: the move and its
    /// zeroing may discard every byte of the image, those a command buffer committed since writes
    /// among them, so it never waits for a later upload. An upload sealed by a flush alone, with no
    /// commit since, takes none: the move goes with the call, ahead of the next commit still.
    ///
    /// Err: as [`current`](Self::current).
    fn current_holding(
        &mut self,
        core: &Core,
        held: &[Held],
    ) -> Result<(&mut Upload, Vec<Homing>), Error> {
        let number = self.current(core)?.number;
        let mut homes = Vec::new();
        for item in held {
            let Held::Texture(image) = item else {
                continue;
            };
            let Some(homing) = image.homing() else {
                continue;
            };
            let listed = Arc::as_ptr(image);
            // The newest, as a drawable's image is listed once for each acquire. An upload in
            // `sealed` still records: only the submission that takes it from there, under this
            // lock, ends its command buffer (`submit`).
            let sealed = (self.sealed.iter_mut().rev())
                .filter(|upload| upload.number < number)
                .find(|upload| (upload.homes.iter()).any(|home| home.as_ptr() == listed));
            match sealed {
                Some(upload) => {
                    upload.home(core, &[homing]);
                    upload.entries += 1;
                    upload.held.push(Held::Texture(Arc::clone(image)));
                }
                None => homes.push(homing),
            }
        }
        Ok((self.current(core)?, homes))
    }

    /// The uploads not yet submitted, oldest first.
    fn unsent(&self) -> impl Iterator<Item = &Upload> {
        self.sealed.iter().chain(&self.upload)
    }

    /// [`unsent`](Self::unsent), to change.
    fn unsent_mut(&mut self) -> impl Iterator<Item = &mut Upload> {
        self.sealed.iter_mut().chain(&mut self.upload)
    }

    /// The calls the uploads not yet submitted hold.
    fn unsent_calls(&self) -> usize {
        self.unsent().map(|upload| upload.entries).sum()
    }

    /// Whether a call waits for the uploads not yet submitted: they hold a call, and they are at
    /// [`UPLOAD_ENTRIES`], or what they alone keep, `released`, is past [`UPLOAD_BYTES`].
    fn full(&self, released: u64) -> bool {
        let entries = self.unsent_calls();
        entries > 0 && (entries >= UPLOAD_ENTRIES || released > UPLOAD_BYTES)
    }

    /// Takes the uploads the submission of progress `value` carries, oldest first: each whose
    /// calls came before the commit numbered `through`, the highest of its command buffers' (0 for
    /// none), or before the host raised an event's value, and those a flush sends
    /// ([`flush`](Self::flush)). Their spans of the staging regions
    /// are free once `value` completes. The moves to their home layouts of the textures they keep
    /// that still live go to the last, which holds each texture from then, and [`submit`] records
    /// them there, in one barrier, off the work lock. `released` starts again once no upload is
    /// left unsent.
    fn take_uploads(
        &mut self,
        core: &Core,
        released: &AtomicU64,
        value: u64,
        through: u64,
    ) -> Vec<Upload> {
        let within = (self.sealed.iter())
            .take_while(|upload| upload.number <= through)
            .count();
        let count = within.max(self.flush).min(self.sealed.len());
        self.flush = 0;
        self.awaited = false;
        let mut taken: Vec<Upload> = self.sealed.drain(..count).collect();
        if self.sealed.is_empty() {
            taken.extend(self.upload.take_if(|upload| upload.number <= through));
        }
        if taken.is_empty() {
            return taken;
        }
        if self.sealed.is_empty() && self.upload.is_none() {
            released.store(0, Ordering::Relaxed);
        }
        self.uploaded = value;
        let mut homes = Vec::new();
        let mut held = Vec::new();
        // Under the work lock, then the staging lock (the lock order, [`Work::staging`]).
        let mut staging = core.work.staging();
        for upload in &mut taken {
            if let Some(ready) = &upload.ready {
                ready.store(value, Ordering::Relaxed);
            }
            for &(slot, number) in &upload.spans {
                if let Some(region) = staging.region(slot) {
                    region.ring.set(number, At::Submitted(value));
                }
            }
            for image in upload.homes.drain(..).filter_map(|home| home.upgrade()) {
                // One an upload copied to or from was moved before its copy, and is held.
                if let Some(homing) = image.homing() {
                    homes.push(homing);
                    held.push(Held::Texture(image));
                }
            }
        }
        drop(staging);
        if let (false, Some(last)) = (homes.is_empty(), taken.last_mut()) {
            last.homing = homes;
            last.entries += 1;
            last.held.extend(held);
        }
        taken
    }

    /// Takes the uploads not yet submitted where they will never be: their spans of the staging
    /// region are given up, under the staging lock (the lock order, [`Work::staging`]), and the
    /// textures awaiting their home layout need none. Where a call recorded into one, or a making
    /// waits for one, a wait for what the uploads carried fails from here on
    /// ([`flush`](Self::flush)).
    fn drop_uploads(&mut self, core: &Core) -> Vec<Upload> {
        let mut dropped: Vec<Upload> = self.sealed.drain(..).collect();
        dropped.extend(self.upload.take());
        self.dropped |= (dropped.iter()).any(|upload| upload.entries > 0 || upload.ready.is_some());
        self.flush = 0;
        self.awaited = false;
        let mut staging = core.work.staging();
        for &(slot, number) in dropped.iter().flat_map(|upload| &upload.spans) {
            if let Some(region) = staging.region(slot) {
                region.ring.set(number, At::Done);
            }
        }
        dropped
    }

    fn fifo(&mut self, queue: &Arc<QueueInner>) -> &mut Fifo {
        let index = match self.fifos.iter().position(|fifo| fifo.queue.is(queue)) {
            Some(index) => index,
            None => {
                self.fifos.push(Fifo {
                    queue: Arc::clone(queue),
                    entries: VecDeque::new(),
                    group: None,
                    in_flight: VecDeque::new(),
                    send_through: 0,
                    press_through: 0,
                    behind: 0,
                    held_since: None,
                    spent: Spent::default(),
                });
                self.fifos.len() - 1
            }
        };
        &mut self.fifos[index]
    }

    /// Takes the place at `queue`'s end.
    fn push(&mut self, queue: &Arc<QueueInner>, enqueued: Weak<CbInner>) -> &mut Entry {
        self.next_place += 1;
        let place = self.next_place;
        let entries = &mut self.fifo(queue).entries;
        entries.push_back(Entry {
            enqueued,
            committed: None,
            place,
        });
        entries.back_mut().expect("an entry just pushed")
    }

    /// Takes `cb`'s place in its queue's FIFO.
    pub(crate) fn enqueue(&mut self, cb: &Arc<CbInner>) {
        self.push(&cb.queue, Arc::downgrade(cb));
    }

    /// Hands `cb` to the submit thread: at its place where it was enqueued, else at its queue's
    /// end. One with an error (it ended while enqueued, and its place went), at its queue's end,
    /// to retire with that error behind the work held or in flight before it.
    pub(crate) fn commit(&mut self, cb: &Arc<CbInner>, mut pending: Pending) {
        self.dirty = true;
        let thread = self.spent;
        let fifo = self.fifo(&cb.queue);
        pending.since.spent = fifo.spent.with(&thread);
        let mut entries = fifo.entries.iter_mut();
        let enqueued = entries.find(|entry| std::ptr::eq(entry.enqueued.as_ptr(), Arc::as_ptr(cb)));
        let entry = match enqueued {
            Some(entry) => {
                // Those committed behind it have waited for this commit.
                for (_, behind) in entries.filter_map(|entry| entry.committed.as_mut()) {
                    behind.since.behind = pending.committed.saturating_sub(behind.committed);
                }
                entry
            }
            None => self.push(&cb.queue, Weak::new()),
        };
        let uncommitted = pending.uncommitted.clone();
        entry.committed = Some((Arc::clone(cb), pending));
        // One that runs with what is committed runs before all that comes: the commands it reads may
        // change from here on.
        if let Some(uncommitted) = uncommitted {
            uncommitted.commits();
            if !self.held(&uncommitted, uncommitted.waits()) {
                let entries = self.fifo(&cb.queue).entries.iter_mut().rev();
                let mut committed = entries.filter_map(|entry| entry.committed.as_mut());
                if let Some((_, own)) = committed.find(|(own, _)| Arc::ptr_eq(own, cb)) {
                    own.uncommitted = None;
                }
            }
        }
    }

    /// Whether the GPU may still reach the commands of `of`, a committed command buffer's, behind
    /// its first `waits` events' values after what `by`, a command buffer not yet committed, records
    /// now: in one queue, where `by` took its place there first; else where the program's calls so
    /// far do not let `of` run that far ([`held`](Self::held)).
    pub(crate) fn may_follow(&self, of: &Uncommitted, waits: u32, by: &Uncommitted) -> bool {
        if by.queue != of.queue {
            return self.held(of, waits);
        }
        self.place(of).is_some_and(|(queue, at)| {
            let before = self.fifos[queue].entries.iter().take(at);
            before
                .filter(|entry| entry.committed.is_none())
                .any(|entry| entry.enqueued.as_ptr() as usize == by.owner)
        })
    }

    /// Whether the commands of `of`, a committed command buffer's, behind its first `waits` events'
    /// values do not run yet with what is committed and what the host set ([`reached`](Self::reached)).
    ///
    /// The calls alone answer: what the submit thread staged and what the GPU completed since are
    /// steps of the same way.
    pub(crate) fn held(&self, of: &Uncommitted, waits: u32) -> bool {
        use std::cmp::Ordering::{Equal, Greater, Less};
        let Some((queue, at)) = self.place(of) else {
            return false;
        };
        let (entries, segments) = self.reached()[queue];
        match at.cmp(&entries) {
            Less => false,
            Greater => true,
            Equal => (self.fifos[queue].entries[at].pending())
                .is_some_and(|own| command::waits(&own.gpu.segments[..segments]) < waits),
        }
    }

    /// The queue whose list holds `of`'s command buffer, committed and not yet staged whole, and its
    /// place there. Looked for from the list's end, where a commit puts it.
    fn place(&self, of: &Uncommitted) -> Option<(usize, usize)> {
        let number = |fifo: &Fifo| Arc::as_ptr(&fifo.queue) as usize;
        let queue = (self.fifos.iter()).position(|fifo| number(fifo) == of.queue)?;
        let at = (self.fifos[queue].entries.iter()).rposition(|entry| {
            self.walks();
            let own = (entry.pending()).and_then(|pending| pending.uncommitted.as_deref());
            own.is_some_and(|own| std::ptr::eq(own, of))
        })?;
        Some((queue, at))
    }

    /// One more entry or segment looked at, which a test counts (`walked`).
    fn walks(&self) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.walked.set(self.walked.get() + 1);
    }

    /// How far each queue runs with what is committed and what the host set of events, whatever
    /// comes: the command buffers of its list that end, and the segments of the next one that do. A
    /// segment runs once those before it do and each event's value it waits for is the host's, or
    /// that of a signal that runs.
    fn reached(&self) -> Vec<(usize, usize)> {
        let mut signals: Vec<(&Arc<EventInner>, u64)> = Vec::new();
        let first = |fifo: &Fifo| (0, fifo.head().map_or(0, |head| head.next));
        let mut reached: Vec<(usize, usize)> = self.fifos.iter().map(first).collect();
        loop {
            let mut went = false;
            for (fifo, (entry, at)) in self.fifos.iter().zip(&mut reached) {
                while let Some(pending) = fifo.entries.get(*entry).and_then(Entry::pending) {
                    self.walks();
                    // One that ended signals nothing more.
                    let segment = match pending.error {
                        None => pending.gpu.segments.get(*at),
                        Some(_) => None,
                    };
                    match segment {
                        None => (*entry, *at) = (*entry + 1, 0),
                        Some(segment) => {
                            let met = |(event, value): &(Arc<EventInner>, u64)| {
                                let raised = |&(of, to): &(&Arc<EventInner>, u64)| {
                                    Arc::ptr_eq(of, event) && to >= *value
                                };
                                signals.iter().any(raised) || is_met(event, *value)
                            };
                            if !segment.waits.iter().all(met) {
                                break;
                            }
                            signals.extend(segment.signals.iter().map(|(of, to)| (of, *to)));
                            *at += 1;
                        }
                    }
                    went = true;
                }
            }
            if !went {
                return reached;
            }
        }
    }

    /// Notes the command buffers committed and not yet scheduled, each in its queue's list
    /// ([`Gauges::unsubmitted_command_buffers`](crate::Gauges::unsubmitted_command_buffers)), and
    /// the oldest one's time since its commit, with its cause
    /// ([`Metrics::longest_unsubmitted_nanos`](crate::Metrics::longest_unsubmitted_nanos)).
    fn count_unsubmitted(&self, counters: &Counters) {
        let committed = (self.fifos.iter())
            .flat_map(|fifo| fifo.entries.iter().map(move |entry| (fifo, entry)))
            .filter_map(|(fifo, entry)| entry.pending().map(|pending| (fifo, pending)));
        let (count, oldest) = committed.fold((0, None), |(count, oldest), (fifo, pending)| {
            let oldest = (oldest)
                .filter(|(_, first): &(&Fifo, &Pending)| first.committed <= pending.committed)
                .unwrap_or((fifo, pending));
            (count + 1, Some(oldest))
        });
        counters.set(Gauge::UnsubmittedCommandBuffers, count);
        if let Some((fifo, pending)) = oldest {
            let now = crate::host_time();
            counters.unsubmitted_for(pending.committed, now, || self.waits(fifo, pending, now));
        }
    }

    /// What `pending`, committed in `fifo` and not scheduled at `now`, has waited for: what the
    /// totals hold, and what its queue still waits for.
    fn waits(&self, fifo: &Fifo, pending: &Pending, now: u64) -> UnsubmittedCause {
        let wait = now.saturating_sub(pending.committed);
        let mut since = pending.since;
        // An entry not committed ahead of it is met before it is.
        let first = (fifo.entries.iter())
            .find(|entry| (entry.pending()).is_none_or(|own| own.seq == pending.seq));
        if first.is_some_and(|entry| entry.pending().is_none()) {
            since.behind = wait;
        }
        let mut spent = fifo.spent.with(&self.spent);
        let held = (fifo.held_since)
            .zip(fifo.head())
            .filter(|(hold, head)| hold.at == (head.seq, head.next));
        if let Some((hold, head)) = held {
            let (event, value) = &head.gpu.segments[head.next].waits[hold.wait];
            let signals = |pending: &&Pending| {
                (pending.gpu.segments[pending.next..].iter())
                    .flat_map(|segment| &segment.signals)
                    .any(|(signalled, at)| Arc::ptr_eq(signalled, event) && at >= value)
            };
            let signaller = (self.fifos.iter().flat_map(|fifo| &fifo.entries))
                .filter_map(Entry::pending)
                .filter(signals)
                .map(|pending| pending.committed)
                .min();
            spent.hold(hold.since, now, signaller);
        }
        unsubmitted::cause(wait, &since, &spent)
    }

    /// The submit thread reads the host time `now`: what it has been busy with since a time it
    /// read before is counted.
    fn busy_until(&mut self, now: u64) {
        if let Some((from, by)) = self.busy.take() {
            self.spent.add(by, now.saturating_sub(from));
        }
    }

    /// With nothing left to stage at `now`: each queue's head whose next segment waits for an
    /// event's value neither set nor promised by a submitted signal is held from `now`, where it
    /// was not held already ([`Metrics::event_holds`](crate::Metrics::event_holds)).
    fn mark_holds(&mut self, now: u64) {
        for index in 0..self.fifos.len() {
            let wait = match self.awaits(&self.fifos[index]) {
                Awaits::Event(wait) => wait,
                Awaits::Commit
                | Awaits::Part(_)
                | Awaits::Recorded
                | Awaits::Room
                | Awaits::Nothing => continue,
            };
            let fifo = &mut self.fifos[index];
            let at = fifo.head().map(|head| (head.seq, head.next));
            if let Some(at) = at.filter(|&at| fifo.held_since.is_none_or(|hold| hold.at != at)) {
                fifo.held_since = Some(Hold {
                    at,
                    wait,
                    since: now,
                });
            }
        }
    }

    /// How long the submit thread may sleep before what a queue holds for room goes without it:
    /// what is left of `limit` since no submission past `completed` was seen complete, or since
    /// the first look that found a queue holding, where that came later. `None` where none
    /// `holds`.
    fn overdue(&mut self, holds: bool, completed: u64, limit: Duration) -> Option<Duration> {
        if !holds {
            self.stood = None;
            return None;
        }
        let now = Instant::now();
        let since = match self.stood {
            Some((seen, since)) if seen == completed => since,
            _ => now,
        };
        self.stood = Some((completed, since));
        Some(limit.saturating_sub(now.duration_since(since)))
    }

    /// Of what the queues hold for room, the first in the commit order goes at the next pass, as a
    /// host wait for it would send it ([`Work::send`]); the next after the limit again.
    fn send_overdue(&mut self) {
        self.stood = None;
        let first = (self.fifos.iter().enumerate())
            .filter(|(_, fifo)| self.may_go_for_room(fifo))
            .filter_map(|(index, fifo)| {
                let place = match &fifo.group {
                    Some(group) => group.first,
                    None => fifo.entries.front()?.place,
                };
                // Its queue goes through to it already: it waits for something else.
                (self.through(fifo) < place).then_some((place, index))
            })
            .min();
        if let Some((place, index)) = first {
            self.fifos[index].press(place);
        }
        self.dirty = true;
    }

    /// The FIFO whose command buffer goes next, and whether its head waits for room
    /// ([`Awaits::Room`]). First a head scheduled while held for room that
    /// no longer waits, the earliest held: it was scheduled before anything that comes next.
    /// Else, of the committed heads that are ended or whose next segment is ready, and of the
    /// first command buffers not yet scheduled behind heads that wait, ended or with every
    /// segment's waits met, the earliest committed.
    fn next_ready(&self) -> Option<(usize, bool)> {
        let mut held: Option<(u64, usize)> = None;
        let mut best: Option<(usize, bool, u64)> = None;
        for (index, fifo) in self.fifos.iter().enumerate() {
            let (entry, waits) = match self.awaits(fifo) {
                Awaits::Commit | Awaits::Event(_) | Awaits::Part(_) | Awaits::Recorded => continue,
                Awaits::Nothing => (fifo.entries.front(), false),
                Awaits::Room => (
                    fifo.entries.iter().find(|entry| entry.held().is_none()),
                    true,
                ),
            };
            let Some((entry, pending)) = entry.and_then(|entry| Some((entry, entry.pending()?)))
            else {
                continue;
            };
            // Its queue goes through to it already, to a group that goes with room alone.
            let captured = &self.changes.captured;
            if waits && fifo.send_through >= entry.place && unscheduled(captured, pending) {
                continue;
            }
            if let (false, Some(at)) = (waits, pending.held) {
                held = held.filter(|&(first, _)| first < at).or(Some((at, index)));
                continue;
            }
            if best.is_some_and(|(.., seq)| seq < pending.seq) {
                continue;
            }
            // One behind the head is scheduled only with every segment's waits met.
            if !waits || pending.error.is_some() || pending.gpu.segments.iter().all(ready) {
                best = Some((index, waits, pending.seq));
            }
        }
        (held.map(|(_, index)| (index, false))).or(best.map(|(index, waits, _)| (index, waits)))
    }

    /// What the head of `fifo` waits for. For room, it is committed, with commands or a copy-in for
    /// the GPU, its first segment ready and not yet staged, behind a group held that does not go
    /// ([`Fifo::goes`]) nor conflict with it, and that does not take it ([`Batch::takes`]) or would
    /// go at its signal. With no group held, one that signals an event in any segment, which would
    /// send its group at once, waits where its queue has no room for it. The command buffers behind
    /// it wait with it. The queue's expected run, which the completion thread changes at any time,
    /// is read here: a head that waited for room may answer [`Awaits::Nothing`] at the next look.
    fn awaits(&self, fifo: &Fifo) -> Awaits {
        let (Some(head), Some(pending)) = (fifo.entries.front(), fifo.head()) else {
            return Awaits::Commit;
        };
        if pending.error.is_some() {
            return Awaits::Nothing;
        }
        if let Some(part) = fifo.held_part().or_else(|| self.part_updates(pending)) {
            return part;
        }
        let segments = &pending.gpu.segments;
        if let Some(wait) = unmet(&segments[pending.next]) {
            return Awaits::Event(wait);
        }
        if pending.next != 0 || takes_none(&self.changes.captured, pending) {
            return Awaits::Nothing;
        }
        let signals = (segments.iter()).any(|segment| !segment.signals.is_empty());
        let run = expects(&self.changes.captured, fifo, pending);
        let waits = match &fifo.group {
            Some(group) => {
                !group.leans.conflicts(&segments[0].overs)
                    && (signals || !group.takes(run, fifo.queue.retired()))
                    && !fifo.goes(self.closed)
            }
            None => {
                let room = room(&fifo.in_flight, run.unwrap_or(u64::MAX));
                signals && !(self.closed || self.through(fifo) >= head.place || room)
            }
        };
        match waits {
            true => Awaits::Room,
            false => Awaits::Nothing,
        }
    }

    /// What a command buffer waits for ([`Fifo::held_part`]) which was committed before `waiter` and
    /// updates a fence `waiter` waits on: Metal, which holds none for its own part, has the update
    /// submitted.
    fn part_updates(&self, waiter: &Pending) -> Option<Awaits> {
        if !waiter.gpu.fences.waits() {
            return None;
        }
        self.fifos.iter().find_map(|fifo| {
            fifo.head()
                .filter(|head| {
                    head.seq < waiter.seq && head.gpu.fences.updates_for(&waiter.gpu.fences)
                })
                .and_then(|_| fifo.held_part())
        })
    }

    /// The head of the FIFO at `index`, where it is committed.
    fn head_mut(&mut self, index: usize) -> Option<&mut (Arc<CbInner>, Pending)> {
        let head = self.fifos.get_mut(index)?.entries.front_mut()?;
        head.committed.as_mut()
    }

    /// Whether a queue's head waits for its own part before it or for the recording of its next
    /// segment ([`Awaits::Part`], [`Awaits::Recorded`]).
    fn holds_part(&self) -> bool {
        self.out || self.fifos.iter().any(|fifo| fifo.held_part().is_some())
    }

    /// The place to which a host wait to come sends what `fifo` holds for room, its group or, with
    /// none, its head: that of a fence's waiter or [`ROOM_LIMIT`] alone where that takes a piece of
    /// a capture cut ([`Batch::by_room`]).
    fn through(&self, fifo: &Fifo) -> u64 {
        fifo.through(match &fifo.group {
            Some(group) => group.by_room,
            None => (fifo.head()).is_some_and(|head| takes_piece(&self.changes.captured, head)),
        })
    }

    /// Whether `fifo`, as a pass ends, holds a group or a head that goes with room. A head that
    /// waits for nothing now waited for room when the pass looked, its queue's expected run having
    /// fallen since ([`awaits`](Self::awaits)): nothing else leaves one there.
    fn may_go_for_room(&self, fifo: &Fifo) -> bool {
        fifo.group.is_some()
            || match self.awaits(fifo) {
                Awaits::Commit | Awaits::Event(_) | Awaits::Part(_) | Awaits::Recorded => false,
                Awaits::Room | Awaits::Nothing => true,
            }
    }

    /// The completion that wakes the submit thread, as a pass ends ([`Work::completed`]): what a
    /// queue holds goes once its first submission in flight completes, so completions short of that
    /// one, as a group's members before its last, wake nothing. A head that waits for its own part
    /// goes once that completes. `u64::MAX` where none holds any.
    fn wakes_at(&self) -> u64 {
        (self.fifos.iter())
            .filter_map(|fifo| match self.awaits(fifo) {
                Awaits::Part(value) => Some(value),
                _ => (self.may_go_for_room(fifo))
                    .then(|| (fifo.in_flight.front()).map_or(0, |&(value, _)| value)),
            })
            .min()
            .unwrap_or(u64::MAX)
    }

    /// The first command buffer not yet scheduled of the FIFO at `index`, whose head waits for
    /// room, every wait of its met: scheduled now, as it would be in a group held, its scheduled
    /// handlers going to `joined`, and counted. One that presents a drawable (scheduled once
    /// submitted), has nothing for the GPU, or ended ([`unscheduled`]) has the
    /// queue sent through to it instead, as its group would go at once.
    fn hold(&mut self, index: usize, now: u64, counters: &Counters, joined: &mut Vec<Told>) {
        let captured = &self.changes.captured;
        let fifo = &mut self.fifos[index];
        let Some(entry) = (fifo.entries.iter_mut()).find(|entry| entry.held().is_none()) else {
            return;
        };
        let Some((cb, pending)) = &mut entry.committed else {
            return;
        };
        if unscheduled(captured, pending) {
            fifo.send_through = fifo.send_through.max(entry.place);
            return;
        }
        // Before its status reads scheduled, so a host that has seen it scheduled reads the count.
        counters.count(Metric::HeldForRoom);
        let spent = (&fifo.spent, &self.spent);
        joined.extend(schedules(cb, pending, now, spent));
        self.holds += 1;
        pending.held = Some(self.holds);
    }

    /// The FIFO, other than the one at `index`, whose first command buffer not yet scheduled, its
    /// head or the one behind those scheduled for room, updates a fence that the command buffer to
    /// go next at `index`, or to be scheduled next there where its head `waits` for room, waits on,
    /// and could go before it but for room: committed before it, its first segment ready. Its queue
    /// goes through to it, at the place given, and [`next_ready`](Self::next_ready) then takes it,
    /// the earlier of the two, behind those scheduled before it.
    /// [`updater_held`](Self::updater_held) finds the updates scheduled while they wait for room,
    /// which this one is not, as a wait of a later segment of it is not met ([`hold`](Self::hold)).
    /// Room is not asked: the queue's expected run may have changed since. A waiter scheduled
    /// already is not asked for: it would be taken first again.
    fn updater_waiting(&self, index: usize, waits: bool) -> Option<(usize, u64)> {
        let mut entries = self.fifos[index].entries.iter();
        let waiter = match waits {
            true => entries.find(|entry| entry.held().is_none()),
            false => entries.next().filter(|entry| entry.held().is_none()),
        };
        let waiter = waiter?.pending()?;
        if !waiter.gpu.fences.waits() {
            return None;
        }
        let mut others = (self.fifos.iter().enumerate()).filter(|&(other, _)| other != index);
        others.find_map(|(other, fifo)| {
            let entry = fifo.entries.iter().find(|entry| entry.held().is_none())?;
            let updater = entry.runs()?;
            let first = updater.next == 0;
            (first
                && updater.seq < waiter.seq
                && updater.gpu.fences.updates_for(&waiter.gpu.fences)
                && ready(&updater.gpu.segments[0]))
            .then_some((other, entry.place))
        })
    }

    /// The FIFO, other than the one at `index`, holding a command buffer that updates a fence the
    /// head at `index` waits on, and the place its queue goes through to: the last such command
    /// buffer scheduled while held for room before that head was (`crate::fence`), or where none
    /// is, its group held's first, where that group holds one, finished or its queue's head.
    fn updater_held(&self, index: usize) -> Option<(usize, u64)> {
        let head = self.fifos[index].entries.front()?;
        let waiter = &head.pending()?.gpu.fences;
        if !waiter.waits() {
            return None;
        }
        let before = head.held().unwrap_or(u64::MAX);
        let updates = |pending: &Pending| pending.gpu.fences.updates_for(waiter);
        let mut others = (self.fifos.iter().enumerate()).filter(|&(other, _)| other != index);
        others.find_map(|(other, fifo)| {
            let held = (fifo.entries.iter())
                .take_while(|entry| entry.held().is_some_and(|at| at < before))
                .filter(|entry| entry.pending().is_some_and(updates))
                .last()
                .map(|entry| entry.place);
            let grouped = (fifo.group.as_ref()).filter(|group| {
                (group.finished.iter()).any(|(_, pending)| updates(pending))
                    || fifo.begun().is_some_and(updates)
            });
            held.or(grouped.map(|group| group.first))
                .map(|place| (other, place))
        })
    }

    /// Forgets the submissions seen complete by `completed`, and the FIFOs left with nothing.
    fn settle(&mut self, completed: u64) {
        self.fifos.retain_mut(|fifo| {
            while (fifo.in_flight.front()).is_some_and(|&(value, _)| value <= completed) {
                fifo.in_flight.pop_front();
            }
            !(fifo.entries.is_empty() && fifo.group.is_none() && fifo.in_flight.is_empty())
        });
    }

    /// Stages the next ready segment, in commit order, into its queue's group, or ends the next
    /// ended command buffer behind its queue's work. A command buffer whose last segment joins a
    /// group is scheduled at `now`, its scheduled handlers going to `joined`, but one that
    /// presents a drawable, which `submit` schedules once its submission has passed
    /// `vkQueueSubmit2`; one ended with nothing held goes to `ended`. Behind a head that waits
    /// for room, the next command buffer is scheduled instead ([`hold`](Self::hold)).
    fn step(
        &mut self,
        now: u64,
        core: &Core,
        joined: &mut Vec<Told>,
        ended: &mut Vec<Ended>,
    ) -> Step {
        let counters = &core.counters;
        let Some((index, waits)) = self.next_ready() else {
            return Step::Idle;
        };
        if let Some((other, place)) = self.updater_waiting(index, waits) {
            let fifo = &mut self.fifos[other];
            fifo.press(place);
            return Step::Staged;
        }
        if waits {
            self.hold(index, now, counters, joined);
            return Step::Staged;
        }
        let stop = self.closed;
        let fifo = &mut self.fifos[index];
        let Some(head) = fifo.head() else {
            return Step::Idle;
        };
        if head.error.is_some() {
            if let Some((cb, pending)) = fifo.entries.pop_front().and_then(|head| head.committed) {
                // The pieces of a copy-in it was to take, a group of them held among them, go with a
                // later one.
                self.changes.captured.ended(pending.seq);
                fifo.group.take_if(|group| group.pieces);
                fifo.behind_held(cb, pending, ended);
            }
            return Step::Staged;
        }
        if head.gpu.segments[head.next].later.is_some() {
            return Step::Records(index);
        }
        // A command buffer that waits on a fence goes after each command buffer of another queue
        // held in a group or for room that updates it, which Metal would have submitted at its
        // commit (`crate::fence`): that queue goes through to it first, as a host wait for it
        // would send it.
        if let Some((other, place)) = self.updater_held(index) {
            let fifo = &mut self.fifos[other];
            fifo.press(place);
            return Step::Goes(other);
        }
        // One that takes copy-ins of more than a piece has the first of them go ahead of it, a group
        // of their own, behind the group held (`crate::capture`). So does one that uses a texture
        // made over a copy-in's buffer since its capture: the texture's copy in follows them.
        let fifo = &mut self.fifos[index];
        if let Some(head) = fifo.head().filter(|head| head.next == 0) {
            let bytes = copied(&self.changes.captured, fifo, head);
            if bytes > COPY_RUN || owes_past(&self.changes.captured, head) {
                if fifo.group.is_some() {
                    return Step::Goes(index);
                }
                fifo.group = Some(Batch {
                    first: fifo.entries.front().map_or(0, |entry| entry.place),
                    pieces: true,
                    by_room: true,
                    run: copied_run(bytes.min(COPY_RUN)),
                    leads: vec![head.seq],
                    starts: vec![0],
                    ..Batch::default()
                });
                return match fifo.goes(stop) {
                    true => Step::Goes(index),
                    false => Step::Staged,
                };
            }
        }
        let run = (fifo.head()).and_then(|head| expects(&self.changes.captured, fifo, head));
        let by_room = (fifo.head()).is_some_and(|head| takes_piece(&self.changes.captured, head));
        let Some(entry) = fifo.entries.front_mut() else {
            return Step::Idle;
        };
        let Some((cb, pending)) = &mut entry.committed else {
            return Step::Idle;
        };
        // A command buffer with nothing for the GPU takes no submission: it is scheduled now, and
        // completes with its queue's work before it. One that a copy-in waits for goes on below,
        // as one with commands does, so the copy-in is its submission and it completes after it.
        if takes_none(&self.changes.captured, pending) {
            if let Some(Entry {
                committed: Some((cb, mut pending)),
                ..
            }) = fifo.entries.pop_front()
            {
                let spent = (&fifo.spent, &self.spent);
                joined.extend(schedules(&cb, &mut pending, now, spent));
                // Another queue's submission took the pieces that a group was to take ahead of it.
                fifo.group.take_if(|group| group.pieces);
                fifo.behind_held(cb, pending, ended);
            }
            return Step::Staged;
        }
        let segment = &pending.gpu.segments[pending.next];
        // A segment that leans on the leading copy for a buffer an earlier segment of the group
        // wrote leads its group, so its copy follows the write (`crate::over`).
        if (fifo.group.as_ref()).is_some_and(|group| group.leans.conflicts(&segment.overs)) {
            return Step::Goes(index);
        }
        // A command buffer joins the group held only while the group's expected GPU runs, summed,
        // stay within the bound: the group goes first where its own run is not known or would take
        // the sum past it. Without room, the command buffer waits instead (`next_ready`). One
        // that takes a copy-in over a Managed buffer a texture over which a command buffer of the
        // group wrote leads its own group, so the write is submitted, and owes its copy back,
        // before the copy-in goes (`crate::capture`).
        let retired = fifo.queue.retired();
        let leads = pending.next == 0;
        if let (true, Some(group)) = (leads, &fifo.group) {
            let after = group.through();
            if !group.takes(run, retired)
                || (!group.wrote.is_empty()
                    && (self.changes.captured).names_written(
                        after,
                        pending.seq,
                        names(pending),
                        group.wrote.iter().map(|(texture, ..)| texture),
                    ))
            {
                return Step::Goes(index);
            }
        }
        let place = entry.place;
        let group = fifo.group.get_or_insert_with(|| Batch {
            first: place,
            ..Batch::default()
        });
        if leads {
            group.run = group.run.saturating_add(run.unwrap_or(u64::MAX));
            group.starts.push(group.segments.len());
            group.leads.push(pending.seq);
            group.by_room |= by_room;
            if group.seen != retired {
                group.seen = retired;
                group.unseen = 0;
            }
            group.unseen += 1;
        }
        group.leans.join(&segment.overs);
        for reach in pending.gpu.reaches() {
            let flushes = group.flushes.get_or_insert_with(Box::default);
            if !(flushes.reached.iter()).any(|held| Arc::ptr_eq(held, reach)) {
                flushes.reached.push(Arc::clone(reach));
            }
        }
        let seq = pending.seq;
        // What the segments of the group before it owe it of Managed buffers' device copies and the
        // textures over them, before its own writes are the group's.
        let sides = group.owed(segment, seq);
        for (buffer, _) in segment
            .managed_reached
            .iter()
            .filter(|(_, written)| *written)
        {
            if !(group.written.iter()).any(|(kept, by)| kept.id() == buffer.id() && *by == seq) {
                group.written.push((buffer.clone(), seq));
            }
        }
        // In the order of the segment's end: its writes leave the images that held the bytes
        // behind, but for those that hold them again.
        group.current.retain(|(kept, _)| {
            !(segment.managed_reached.iter())
                .any(|(buffer, written)| *written && buffer.id() == kept.buffer)
                && !(segment.managed_wrote.iter()).any(|(texture, _)| {
                    texture.id() != kept.texture && lies_over(texture, kept.buffer, kept.range)
                })
        });
        (group.current).extend((segment.managed_current.iter()).map(|kept| (*kept, seq)));
        (group.wrote)
            .extend((segment.managed_wrote.iter()).map(|(t, owes)| (t.clone(), *owes, seq)));
        for (buffer, _) in &segment.managed_reached {
            if !group.reached.iter().any(|kept| kept.id() == buffer.id()) {
                group.reached.push(buffer.clone());
            }
        }
        // None into an image an earlier segment writes whole first: the image holds that segment's
        // texels, which the leading copy would go ahead of.
        let leaning = segment.overs.leaning();
        for copy in leaning.filter(|copy| !group.leans.writes_first(copy.image)) {
            if !(group.overs.iter()).any(|kept| kept.image == copy.image) {
                group.overs.push(copy);
            }
        }
        if !segment.handed.is_empty() {
            let part = group.starts.len();
            if group.handed.len() <= part {
                group.handed.resize_with(part + 1, Vec::new);
            }
            for item in &segment.handed {
                item.keep(&mut group.handed[part]);
            }
        }
        // The fills its tiled textures owe lead it, in its submit info, of those no submission took
        // first: taken now, after every wait its commands follow, as a segment is staged only once
        // each is met ([`ready`]), and ahead of its commands (`crate::tiled`).
        if !segment.fills.is_empty() {
            group.lead(tiled::stage(
                core,
                &mut pending.gpu.recorder,
                &mut pending.gpu.kept.buffers,
                &segment.fills,
            ));
        }
        // So do the moves its checks find owed (`crate::alias`), behind the fills: a move from
        // undefined may write a heap texture's bytes, and a fill reads a buffer that may share them.
        if let Some(part) = &segment.aliased {
            group.lead(alias::stage(core, &mut pending.gpu.recorder, part));
        }
        // And those copies, the segment's: withdrawn, it takes them with it.
        if !sides.is_empty() {
            match sides.stage(core, &mut pending.gpu.recorder) {
                Ok(command) => group.segments.push(Staged {
                    segment: Some((seq, pending.next)),
                    ..Staged::of(command)
                }),
                Err(loss) => {
                    group.lost.get_or_insert(loss);
                }
            }
            (pending.gpu.images).extend(sides.backs.into_iter().map(|(_, _, image)| image));
        }
        // Each call recorded with two pipelines is left the one to run, as late as this for a
        // texture made while the segment waited (`crate::either`).
        either::settle(counters, &cb.queue.program, &segment.either);
        let mut staged = stage(
            segment,
            ((seq, pending.next), pending.committed),
            &mut group.watch,
        );
        if !segment.binary_waits.is_empty() {
            let waits = segment.binary_waits.iter().map(|&(wait, _)| wait).collect();
            staged.binary_waits = Some((Arc::clone(cb), waits));
        }
        let at = (pending.seq, pending.next);
        if let Some(hold) = (fifo.held_since).take_if(|hold| hold.at == at) {
            counters.event_hold(now.saturating_sub(hold.since));
            // A signal staged met the wait, or the host's value did, set by no command buffer.
            let (event, value) = &segment.waits[hold.wait];
            let signaller = {
                let state = lock(&event.state);
                (state.submitted >= *value).then_some(state.signaller)
            };
            fifo.spent.hold(hold.since, now, signaller);
        }
        // An event's signal goes at once, staged only with room: nothing waits on it behind a held
        // group, as a waiter takes a signal staged as submitted. So does a
        // presenting command buffer's signal of the consumer's semaphore, which its present waits on
        // once the command buffer is scheduled.
        let signals = !(staged.counted.is_empty() && staged.signals.is_empty());
        group.segments.push(staged);
        pending.next += 1;
        if let Some(next) = pending.gpu.segments.get(pending.next) {
            // What waits for this part to complete has it go.
            return match signals || waits_part(next) {
                true => Step::Goes(index),
                false => Step::Staged,
            };
        }
        let Some(Entry {
            committed: Some((cb, mut pending)),
            ..
        }) = fifo.entries.pop_front()
        else {
            return Step::Staged;
        };
        pending.uncommitted = None;
        if pending.held.is_none() && !pending.gpu.presents() {
            let spent = (&fifo.spent, &self.spent);
            joined.extend(schedules(&cb, &mut pending, now, spent));
        }
        group.finished.push((cb, pending));
        group.parts_of.push(group.starts.len());
        group.count += 1;
        // A command buffer held for room behind it joins it or, not taken, sends it first: with
        // room the two would have been staged together.
        let held_behind = (fifo.entries.front()).is_some_and(|entry| entry.held().is_some());
        if signals {
            return Step::Goes(index);
        }
        if held_behind || !fifo.goes(stop) {
            return Step::Staged;
        }
        // One that goes for room, no host wait to come for it, takes first the command buffers of
        // its queue already committed and ready behind it, each the next staged.
        let for_room = !stop && (fifo.group.as_ref()).is_some_and(|g| fifo.send_through < g.first);
        match for_room && self.takes_next(index) {
            true => Step::Staged,
            false => Step::Goes(index),
        }
    }

    /// Whether the group of the FIFO at `index`, which would go for room, takes its queue's next
    /// command buffer before it goes: one committed and not ended, not yet staged, with every
    /// segment's waits met ([`ready`]), the next to be staged in commit order over every queue
    /// ([`next_ready`](Self::next_ready)), and one the group takes ([`Batch::takes`]). Its
    /// staging, the next step, then decides as any join does, and the group goes once it holds
    /// no such command buffer behind it: it never waits for a commit that has not come.
    fn takes_next(&self, index: usize) -> bool {
        let fifo = &self.fifos[index];
        let (Some(group), Some(head)) = (&fifo.group, fifo.entries.front()) else {
            return false;
        };
        let Some(pending) = head.runs() else {
            return false;
        };
        pending.next == 0
            && pending.gpu.segments.iter().all(ready)
            && group.takes(
                expects(&self.changes.captured, fifo, pending),
                fifo.queue.retired(),
            )
            && self.next_ready() == Some((index, false))
    }

    /// The FIFO at `index`'s group, given the next progress value and the uploads of the commits
    /// up to the highest number of its command buffers' ([`take_uploads`](Self::take_uploads)): the
    /// submission it makes, with the progress value its uploads signal ahead of the group where
    /// the host waits for a flush of them ([`Work::flush`]).
    fn close(
        &mut self,
        index: usize,
        core: &Core,
        released: &AtomicU64,
    ) -> Option<(u64, Option<u64>, Vec<Upload>, Batch)> {
        let fifo = &mut self.fifos[index];
        let mut batch = fifo.group.take()?;
        // Another queue's submission took the pieces it was to go with: none goes.
        if batch.pieces {
            let head = fifo.head()?;
            if !(self.changes.captured).waits_for(head.seq, names(head)) {
                return None;
            }
        }
        // The bound again, with the expected run as it now stands: a completion since a join may
        // have raised it.
        batch.apart = apart(batch.starts.len() as u64, fifo.queue.expected_run());
        // A group held that goes with room goes as a completion left it, whatever else would have
        // sent it now.
        batch.held &= room(&fifo.in_flight, batch.run);
        if batch.held {
            core.counters.count(Metric::HeldStarts);
        }
        // Each texture over a Managed buffer's device copy whose image a command buffer of it with
        // commands uses (`Gpu::managed_imaged`) and an event owes its copy in takes it now, as
        // the group goes, not as it joined: the first submission on the device's one `VkQueue` that reads the texture, of
        // whichever queue, makes the copy (`crate::over::ManagedOvers`).
        // One the command buffer first writes whole takes none, its own copy back to come, where
        // the batch holds the command buffer whole. Where another submission carries a segment of
        // it, it still takes it: the write may be in a later one, behind another queue's read, or
        // was in an earlier one, and what another queue wrote into the buffer since is owed. So
        // does one that ended after its first segments joined the group (`Work::abandon`): they go
        // in it, and its later ones, a whole write among them, never do.
        let readers = (batch.finished.iter())
            .filter(|(_, pending)| pending.ran())
            .map(|(_, pending)| (pending, pending.error.is_none()))
            .chain(fifo.begun().map(|pending| (pending, false)))
            .filter(|(pending, _)| {
                !pending.gpu.managed_imaged.is_empty() && !pending.gpu.is_empty()
            });
        for (pending, last) in readers {
            for (texture, whole) in &pending.gpu.managed_imaged {
                let Some(buffer) = texture.managed_over() else {
                    continue;
                };
                let taken =
                    (buffer.over_entries()).take_into(texture.id(), pending.seq, &mut batch.backs);
                let spared = last && *whole && batch.leads.contains(&pending.seq);
                batch.overs.extend(taken.filter(|_| !spared));
            }
        }
        // Over a block no host write reaches, a texture takes its copy in only where an event
        // changed its bytes, and the batch's writes change those they meet
        // (`crate::over::PrivateOvers`).
        let through = batch.through();
        let private = &mut self.private_overs;
        (batch.overs).retain(|copy| !copy.on_events || private.takes(copy, through));
        let first = batch.leads.first().copied().unwrap_or(0);
        self.private_overs.wrote(&batch.leans, first);
        // The copy-ins captured at or before the number of a command buffer that goes first in
        // it, each ahead of the first such one, and the copies back owed to the textures over
        // their ranges by writes submitted before, which its upload makes first
        // (`crate::capture`).
        let most = if batch.pieces { COPY_RUN } else { u64::MAX };
        let taken = (self.changes.captured).take(&batch.leads, most, |lead, copy_in| {
            (batch.finished.iter().map(|(_, pending)| pending))
                .chain(fifo.head())
                .find(|pending| pending.seq == lead)
                .is_some_and(|pending| names(pending)(copy_in))
        });
        for (lead, copy_in) in &taken {
            // Where no segment of the batch goes ahead of it, nothing reads the device copy between
            // the upload and its copies.
            copy_in.backs(batch.starts[*lead] == 0, &mut batch.backs);
            if let Some(coherence) = &core.coherence {
                let flushes = batch.flushes.get_or_insert_with(Box::default);
                flushes.copied.extend(copy_in.shared_ranges(coherence.atom));
            }
            // A taker with nothing for the GPU has the copy-in as its submission
            // (`Gpu::copy_in_only`). It has one segment, so its group finished it.
            let seq = batch.leads[*lead];
            if let Some((_, pending)) = (batch.finished.iter_mut())
                .find(|(_, pending)| pending.seq == seq && pending.gpu.is_empty())
            {
                pending.gpu.copy_in_only = true;
            }
        }
        // The copies back owed by writes submitted before it to the Managed buffers its segments
        // reach, which its upload makes first: as it goes, the order of each write and its
        // readers on the device's one `VkQueue` is known (`crate::over::ManagedOvers`).
        for buffer in &batch.reached {
            buffer.over_entries().backs(None, &mut batch.backs);
        }
        // The copies back owed by released textures over a Managed buffer's device copy, for
        // writes submitted before, whatever the batch reaches: its upload makes them and keeps
        // the device copies they write, and the entries go (`crate::over::ManagedOvers`).
        let owed: Vec<Weak<BufferInner>> = lock(&core.work.owed).drain(..).collect();
        for buffer in owed.iter().filter_map(Weak::upgrade) {
            let before = batch.backs.len();
            if buffer.over_entries().released_backs(&mut batch.backs) {
                self.agreed
                    .used(std::iter::once(Arc::as_ptr(&buffer) as usize));
                batch.released.push(buffer);
            }
            let taken = (batch.backs.len() - before) as u64;
            core.counters
                .count_by(Metric::ManagedOverReleaseCopies, taken);
        }
        // Each command buffer's writes of Managed buffers' device copies, behind those of the
        // copy-ins ahead of it, and the synchronizes it ends in, in the order they run: what ends its
        // Vulkan command buffer (`crate::agreed`).
        // Nothing to do, but for a look at each, where no synchronize waits for its end and none that
        // went is remembered: always so where no Managed buffer has a device copy.
        let late = |(_, pending): &Finished| pending.gpu.late.is_some();
        if !self.agreed.is_empty() || batch.finished.iter().any(late) {
            let leads = &batch.leads;
            let copied_in = |by: Option<u64>| {
                (taken.iter())
                    .filter(move |(lead, _)| by.is_none_or(|seq| leads[*lead] == seq))
                    .flat_map(|(_, copy_in)| copy_in.captured())
                    .map(|modified| Weak::as_ptr(&modified.buffer) as usize)
            };
            self.agreed.used(copied_in(None));
            for (_, pending) in (batch.finished.iter_mut()).filter(|(_, pending)| pending.ran()) {
                self.agreed.used(copied_in(Some(pending.seq)));
                let late = pending.gpu.late.take_if(|_| pending.error.is_none());
                if let Err(loss) = self.agreed.goes(core, &pending.gpu, late) {
                    batch.lost.get_or_insert(loss);
                }
            }
            if let Some(begun) = fifo.begun() {
                if let Err(loss) = self.agreed.goes(core, &begun.gpu, None) {
                    batch.lost.get_or_insert(loss);
                }
            }
        }
        batch.take(taken);
        // One progress value, or, where it goes member by member, one for each part, the last
        // part's the highest (`submit`): each command buffer retires at its own part's, so one
        // ahead of a long one is seen complete at its own end. The queue counts it one submission
        // in flight, at its last value. Where the host waits for a flush of the uploads not yet
        // submitted, they take the value below the group's first, which the flush gave: they
        // signal it at their own end, in a batch ahead of the group's in the same
        // `vkQueueSubmit2` (`submit`), so that wait waits for none of the group's command
        // buffers.
        let parts = match batch.apart {
            true => batch.starts.len() as u64 + 1,
            false => 1,
        };
        let alone = self.awaited;
        self.progress += parts + u64::from(alone);
        let value = self.progress;
        let first = value + 1 - parts;
        let uploaded = match alone {
            true => first - 1,
            false => value,
        };
        fifo.in_flight.push_back((value, batch.run));
        // The events it signals are at their values once it completes (`crate::event`).
        for (event, _) in batch.segments.iter().flat_map(|staged| &staged.counted) {
            event.submitted_at(value);
        }
        let head = (fifo.entries.front_mut()).and_then(|head| head.committed.as_mut());
        if let Some((_, pending)) = head.filter(|(_, pending)| pending.next > 0) {
            pending.value = value;
            pending.gpu.fences.submitted(value);
        }
        for ((_, pending), &part) in (batch.finished.iter_mut()).zip(&batch.parts_of) {
            pending.value = (first + part as u64).min(value);
            if pending.ran() {
                pending.gpu.fences.submitted(pending.value);
            }
        }
        // Record each submitted segment's progress value before `vkQueueSubmit2` runs, so
        // `Coherence::signal_seen` settles only segments confirmed complete and skips work not yet
        // finished or already settled (`crate::coherence`).
        if let Some(coherence) = &core.coherence {
            let mut submitted = Vec::new();
            let flushed = batch
                .flushes
                .as_ref()
                .map_or(&[][..], |flushes| flushes.reached.as_slice());
            let head = (fifo.entries.front()).and_then(|head| head.committed.as_ref());
            if let Some((_, pending)) = head.filter(|(_, pending)| pending.next > 0) {
                for reach in pending.gpu.reaches() {
                    if !reach.written.is_empty()
                        && flushed.iter().any(|kept| Arc::ptr_eq(kept, reach))
                    {
                        submitted.push((reach, value, false));
                    }
                }
            }
            for (_, pending) in &batch.finished {
                if pending.ran() {
                    for reach in pending.gpu.reaches() {
                        if !reach.written.is_empty() {
                            submitted.push((reach, pending.value, true));
                        }
                    }
                }
            }
            coherence.submitted(&submitted);
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (self.assigned)
            .extend((batch.finished.iter()).map(|(_, pending)| (pending.seq, pending.value)));
        let through = through.max(self.raised);
        let uploads = self.take_uploads(core, released, uploaded, through);
        Some((value, alone.then_some(uploaded), uploads, batch))
    }

    /// After a submission that withdrew `withdrawn` ([`withdraw`]): a queue's head among them,
    /// whose earlier segments the submission held and whose later ones are not yet staged, ends
    /// `OutOfMemory`, counted, so none of it runs; its staging ends it behind its queue's work
    /// ([`Fifo::behind_held`]). The others ended in the submission. A texture over a block no host write
    /// reaches whose copy back the group, which wrote `leans`, was to make owes its copy in again:
    /// that copy back settled it ([`PrivateOvers::wrote`]), and one withdrawn never ran. One that
    /// did run left the block's bytes the image's, so a copy in is one too many there and changes
    /// nothing.
    fn withdrawn(&mut self, core: &Core, withdrawn: &[Withdrawn], leans: &Leans) {
        if withdrawn.is_empty() {
            return;
        }
        self.agreed.forget();
        for span in leans.backs() {
            (self.private_overs).owe(span.block, (span.start, span.end), 0);
        }
        for fifo in &mut self.fifos {
            let Some(entry) = fifo.entries.front_mut() else {
                continue;
            };
            let Some((_, pending)) = &mut entry.committed else {
                continue;
            };
            if let Some(first) = first_withdrawn(withdrawn, pending.seq) {
                pending.out_of_memory(first, &core.counters);
            }
        }
    }

    /// The first FIFO whose group goes at the end of a pass ([`Fifo::goes`]).
    fn unheld(&self) -> Option<usize> {
        (self.fifos.iter()).position(|fifo| fifo.goes(self.closed))
    }

    /// The FIFO, other than the one at `index`, whose group goes now ([`Fifo::goes`]) and whose
    /// first command buffer was committed first, before every command buffer the group at `index`
    /// holds ([`Fifo::first_committed`]): it goes before that group. So a group that goes at a
    /// signal, as a host wait sends it, or at the end of a pass goes no sooner than another
    /// queue's group that goes now and was committed before it, the part of a command buffer
    /// before its event wait included: Metal submits a command buffer committed to a queue with
    /// nothing ahead of it at its commit, and its hazard tracking orders after that part a command
    /// buffer of another queue, committed later, that shares a tracked resource with it
    /// (docs/runtime/QUEUES.md, and the conformance case event-signaller-of-a-wait). Both go now
    /// either way: neither waits for anything more.
    fn goes_before(&self, index: usize) -> Option<usize> {
        let before = self.fifos[index].first_committed();
        (0..self.fifos.len())
            .filter(|&other| other != index && self.fifos[other].goes(self.closed))
            .map(|other| (other, self.fifos[other].first_committed()))
            .filter(|&(_, first)| first < before)
            .min_by_key(|&(_, first)| first)
            .map(|(other, _)| other)
    }
}

impl Batch {
    /// Whether a command buffer of its queue that leads joins it, the queue's expected run being
    /// `run` and `retired` of its command buffers retired: while it holds fewer than [`GROUP`],
    /// as [`joins`] answers.
    fn takes(&self, run: Option<u64>, retired: u64) -> bool {
        let unseen = if self.seen == retired { self.unseen } else { 0 };
        !self.pieces && self.count < GROUP && joins(self.run, unseen, run)
    }

    /// The commit number up to which what waits for a command buffer goes with it: the highest of
    /// those that lead in it, 0 for none. The last of them may have a lower one: a queue runs its
    /// command buffers in the order they were enqueued, and a program may commit them in another.
    fn through(&self) -> u64 {
        self.leads.iter().copied().max().unwrap_or(0)
    }

    /// The copies between Managed buffers' device copies and the textures over them that go ahead
    /// of `segment`, of the command buffer committed as number `seq`, for what the segments the
    /// batch holds wrote: the copies back of the textures they wrote over a buffer it reaches or
    /// under a texture it uses, and the copy in of each texture it uses that lacks bytes they
    /// wrote, but one it writes whole first (`crate::over::ManagedOvers`).
    fn owed(&mut self, segment: &Segment, seq: u64) -> Sides {
        let mut sides = Sides::default();
        if self.written.is_empty() && self.wrote.is_empty() {
            return sides;
        }
        for (buffer, _) in &segment.managed_reached {
            self.back(buffer, seq, |_| true, &mut sides);
        }
        for (texture, whole) in &segment.managed_leans {
            let (Some(over), Some((_, copy))) = (texture.managed_over(), texture.copied_over())
            else {
                continue;
            };
            let id = texture.id();
            if (self.current.iter()).any(|(kept, _)| kept.texture == id) {
                continue;
            }
            let under = |other: &Arc<TextureInner>| {
                other.id() != id && lies_over(other, over.id(), copy.range)
            };
            self.back(over, seq, under, &mut sides);
            let lacks = (self.written.iter()).any(|(buffer, _)| buffer.id() == over.id())
                || (self.wrote.iter()).any(|(other, ..)| under(other));
            if lacks && !whole {
                sides.into.push(copy);
                let (texture, buffer, range) = (id, over.id(), copy.range);
                (self.current).push((
                    over::Current {
                        texture,
                        buffer,
                        range,
                    },
                    seq,
                ));
            }
        }
        sides
    }

    /// Takes into `sides` the copies back over `buffer` that textures its segments wrote owe, of
    /// those `of` takes, for the command buffer committed as number `seq` to make.
    fn back(
        &mut self,
        buffer: &Arc<BufferInner>,
        seq: u64,
        of: impl Fn(&Arc<TextureInner>) -> bool,
        sides: &mut Sides,
    ) {
        let mut own = Vec::new();
        for (texture, owes, _) in &mut self.wrote {
            let over = (texture.managed_over()).is_some_and(|over| over.id() == buffer.id());
            if *owes && over && of(texture) {
                *owes = false;
                own.push(texture.id());
            }
        }
        if !own.is_empty() {
            buffer.over_entries().own_backs(&own, &mut sides.backs);
            self.backed
                .extend(own.into_iter().map(|texture| (texture, seq)));
        }
    }
}

/// Whether `texture` lies over bytes of buffer `buffer` that meet `range`, in an image of its own
/// over a Managed buffer's device copy.
fn lies_over(texture: &Arc<TextureInner>, buffer: u32, range: (u64, u64)) -> bool {
    (texture.managed_over()).is_some_and(|over| over.id() == buffer)
        && (texture.copied_over()).is_some_and(|(_, copy)| over::meets(copy.range, range))
}

impl Fifo {
    /// Its head's pending part, where its head is committed.
    fn head(&self) -> Option<&Pending> {
        self.entries.front().and_then(Entry::pending)
    }

    /// Its head, where a segment of it is staged and its last is not. The group held, or the one
    /// just closed, then holds segments of it: a head's staging alone makes a group, and a head
    /// leaves the list with its last segment or as it ends.
    fn begun(&self) -> Option<&Pending> {
        self.head().filter(|head| head.next > 0)
    }

    /// What its head's next segment waits for of the head's own: the progress value of the part before
    /// it, where that is not seen complete ([`Later::waits`](crate::later::Later::waits)), or its
    /// recording, which a thread is out for.
    fn held_part(&self) -> Option<Awaits> {
        let head = self.head().filter(|head| head.error.is_none())?;
        if head.out {
            return Some(Awaits::Recorded);
        }
        let runs = (self.in_flight.front()).is_some_and(|&(value, _)| value <= head.value);
        let begun = head.next > 0;
        (begun && runs && waits_part(&head.gpu.segments[head.next]))
            .then_some(Awaits::Part(head.value))
    }

    /// Whether it holds a group that goes now: at teardown (`stop`), where a host wait is to come
    /// for one of its command buffers or one behind it, or with room ([`room`]). A round of the
    /// completion thread sends none: it holds what it saw complete when it began, so held work
    /// waits for the round to end.
    fn goes(&self, stop: bool) -> bool {
        self.group.as_ref().is_some_and(|group| {
            let through = self.through(group.by_room);
            stop || through >= group.first || room(&self.in_flight, group.run)
        })
    }

    /// The place it goes through to without room, for what goes `by_room` alone at a host wait
    /// ([`Batch::by_room`]) or not.
    fn through(&self, by_room: bool) -> u64 {
        match by_room {
            true => self.press_through,
            false => self.send_through,
        }
    }

    /// The queue goes through to the command buffer at `place`, and the pieces of a copy-in ahead
    /// of it too, without room: what waits for it may be all that would leave room.
    fn press(&mut self, place: u64) {
        self.send_through = self.send_through.max(place);
        self.press_through = self.press_through.max(place);
    }

    /// The place in the commit order of the first command buffer its group holds: the first that
    /// finished in it, else its head, whose segments it holds; `u64::MAX` with no group.
    fn first_committed(&self) -> u64 {
        let Some(group) = &self.group else {
            return u64::MAX;
        };
        let first = (group.finished.first()).map(|(_, pending)| pending);
        first.or(self.begun()).map_or(u64::MAX, |first| first.seq)
    }

    /// Ends all it holds, as the submit thread stops or at a loss, in its order: the command
    /// buffers of the group held, which never goes, then its entries, a committed one now and one
    /// not yet committed at its commit, which goes to `uncommitted` ([`ended_uncommitted`]).
    /// `error` answers for each without its own, with its pending part where it is committed.
    fn end_all(
        mut self,
        error: impl Fn(Option<&Pending>) -> CommandBufferError,
        ended: &mut Vec<Ended>,
        uncommitted: &mut Vec<Arc<CbInner>>,
    ) {
        if let Some(group) = self.group.take() {
            for finished in group.finished {
                self.end(finished, &error, ended);
            }
        }
        while let Some(entry) = self.entries.pop_front() {
            match entry.committed {
                Some(committed) => self.end(committed, &error, ended),
                None => uncommitted.extend(ended_uncommitted(&entry.enqueued, error(None))),
            }
        }
    }

    /// Ends a command buffer with its own error, else the one `error` answers for its pending part
    /// as the queue's work left it ([`behind_held`](Self::behind_held)).
    fn end(
        &mut self,
        (cb, mut pending): Ended,
        error: impl Fn(Option<&Pending>) -> CommandBufferError,
        ended: &mut Vec<Ended>,
    ) {
        if pending.error.is_none() {
            pending.error = Some(error(Some(&pending)));
        }
        self.behind_held(cb, pending, ended);
    }

    /// Retires a committed command buffer with no submission of its own, or no more of one, with
    /// the error it has, none where it had nothing to submit: behind the group held,
    /// which it joins to retire with and which goes at once; else once the queue's submissions in
    /// flight and the command buffers it ended before complete, at once where none is.
    fn behind_held(&mut self, cb: Arc<CbInner>, mut pending: Pending, ended: &mut Vec<Ended>) {
        match &mut self.group {
            Some(group) => {
                // Sent as a host wait for it would send it (`Work::send`): its completion then
                // waits only on submitted work.
                self.send_through = self.send_through.max(group.first);
                group.finished.push((cb, pending));
                group.parts_of.push(group.starts.len());
            }
            None => {
                // Behind its queue's work, and, where it waits on a fence, behind the last
                // submission that updates it, as Metal's fence wait holds a command buffer with no
                // work too (`crate::fence`).
                let in_flight = self.in_flight.back().map_or(0, |&(value, _)| value);
                let waited = pending.gpu.fences.waited_through();
                pending.value = pending.value.max(in_flight).max(self.behind).max(waited);
                self.behind = pending.value;
                ended.push((cb, pending));
            }
        }
    }
}

/// What a queue's head waits for as a pass looks at it ([`WorkState::awaits`]), and so what ends the
/// wait. Each reader names every one of them.
#[derive(Clone, Copy)]
enum Awaits {
    /// Its commit, or, with nothing in the list, any.
    Commit,
    /// The event of this wait of its next segment, the first not met: a host value
    /// ([`Work::poke`]) or a signal staged in a pass meets it.
    Event(usize),
    /// The submission of its own part before its next segment, or of that of a command buffer that
    /// updates a fence it waits on, to be seen complete, at this progress value (`crate::later`): the
    /// completion wakes the thread ([`WorkState::wakes_at`]).
    Part(u64),
    /// The thread that records its next segment, or that of a command buffer that updates a fence it
    /// waits on, having given up its place as the submit thread for a pipeline ([`hand_over`]): it
    /// wakes the one that took the place.
    Recorded,
    /// Room ([`room`]), no segment of it staged: a completion leaves it ([`WorkState::wakes_at`]),
    /// or the queue goes through to it (a host wait, a fence's waiter, [`ROOM_LIMIT`]) or stops.
    Room,
    /// Nothing: it goes on in this pass.
    Nothing,
}

/// Whether every wait of `segment` is met by the host's value or by a submitted signal, and by what
/// its own command buffer holds.
fn ready(segment: &Segment) -> bool {
    unmet(segment).is_none() && !waits_part(segment)
}

/// Whether `segment` waits for its command buffer's part before it (`crate::later`).
fn waits_part(segment: &Segment) -> bool {
    segment.later.as_ref().is_some_and(|later| later.waits)
}

/// Whether `pending` takes no submission: nothing for the GPU, and no copy-in waits for it.
fn takes_none(captured: &Captured, pending: &Pending) -> bool {
    pending.gpu.is_empty() && !captured.waits_for(pending.seq, names(pending))
}

/// Whether `pending` is never scheduled while it waits for room ([`WorkState::hold`]): it ended,
/// presents, or takes no submission.
fn unscheduled(captured: &Captured, pending: &Pending) -> bool {
    pending.error.is_some() || pending.gpu.presents() || takes_none(captured, pending)
}

/// Whether the encoders of `pending` named a buffer of a copy-in's capture, by the test its commit
/// took ranges by ([`capture::Names`]).
fn names(pending: &Pending) -> impl Fn(&CopyIn) -> bool + '_ {
    |copy_in| capture::Names::of(&pending.gpu.kept).any_of(copy_in.captured())
}

/// Whether `pending` takes a piece of a capture cut ([`Captured::takes_piece`]).
fn takes_piece(captured: &Captured, pending: &Pending) -> bool {
    !captured.is_empty() && captured.takes_piece(pending.seq, names(pending))
}

/// Whether a texture over a Managed buffer that `pending` uses was made since the capture of a
/// copy-in it takes ([`Captured::owes_past`]).
fn owes_past(captured: &Captured, pending: &Pending) -> bool {
    let used = &pending.gpu.managed_imaged;
    !used.is_empty()
        && captured.owes_past(
            pending.seq,
            names(pending),
            used.iter().map(|(texture, _)| texture),
        )
}

/// The bytes of the copy-ins that `pending`, at the head of `fifo`, takes ahead of it.
fn copied(captured: &Captured, fifo: &Fifo, pending: &Pending) -> u64 {
    if captured.is_empty() {
        return 0;
    }
    let after = fifo.group.as_ref().map_or(0, Batch::through);
    captured.bytes(after, pending.seq, names(pending))
}

/// The expected GPU run of `pending`, at the head of `fifo`: its queue's
/// (`QueueInner::expected_run`), and that of the copies it takes ahead of it, which are in no
/// command buffer's GPU times ([`copied_run`]); None where its queue's is not known.
fn expects(captured: &Captured, fifo: &Fifo, pending: &Pending) -> Option<u64> {
    let copied = copied_run(copied(captured, fifo, pending));
    Some((fifo.queue.expected_run()?).saturating_add(copied))
}

/// The first wait of `segment` met by neither the host's value nor a submitted signal.
fn unmet(segment: &Segment) -> Option<usize> {
    (segment.waits.iter()).position(|(event, value)| !is_met(event, *value))
}

/// Whether the host set `event`'s value to `value` or above, or a submitted signal does.
fn is_met(event: &EventInner, value: u64) -> bool {
    let state = lock(&event.state);
    state.floor >= value || state.submitted >= value
}

/// A ready segment's submit info. Its waits for events' values submit nothing: a ready segment's
/// every wait is met by the host's value or by a signal already submitted on the device's one
/// `VkQueue`, earlier in its submission order, and the barrier ending each segment with commands
/// (`record::end`) orders every later command after the signaller's, as a semaphore wait would.
/// Any consumer binary acquire semaphores (`CommandBuffer::acquire_drawable`) go into `waits` with
/// their stage masks. A
/// signal not above the highest value submitted or set is left out; each other is the submission's
/// that carries it, whose progress value tells it (`crate::event`), and names no semaphore.
/// The consumer's binary semaphores of a presenting command buffer's last segment are signalled
/// with it. It names where it lies, `at` (its command buffer's commit number and its index there),
/// each event whose signal it counted, its command buffer committed at the host time `committed`,
/// with the value that event had submitted before, and its moves in place (`crate::alias`), for a
/// withdrawal ([`withdraw`]).
pub(crate) fn stage(
    segment: &Segment,
    (at, committed): ((u64, usize), u64),
    watch: &mut Vec<Arc<EventInner>>,
) -> Staged {
    let info = |command| vk::CommandBufferSubmitInfo::default().command_buffer(command);
    let mut staged = Staged {
        command: segment.command.map(info),
        before: segment.before.iter().copied().map(info).collect(),
        ahead: segment.ahead.map(info),
        segment: Some(at),
        ..Staged::default()
    };
    staged
        .waits
        .extend(segment.binary_waits.iter().map(|&(semaphore, stage)| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .stage_mask(stage)
        }));
    if let Some(part) = &segment.aliased {
        staged.moves.clone_from(&part.moves);
    }
    for (event, value) in &segment.signals {
        let mut state = lock(&event.state);
        if *value <= state.submitted.max(state.floor) {
            continue;
        }
        staged.counted.push((Arc::clone(event), state.submitted));
        state.staged(*value, committed);
        if !state.watched {
            state.watched = true;
            watch.push(Arc::clone(event));
        }
    }
    for &ready in &segment.binary {
        staged.signals.push(at_all(ready, 0));
    }
    staged
}

/// Ends all the submit thread holds, as it stops or at a loss, each queue's in its order
/// ([`Fifo::end_all`]) with the error `error` answers: nothing more is submitted, so the uploads not
/// submitted never are, and the textures awaiting their home layout need none. Lets the work lock
/// go.
fn end_held(
    core: &Core,
    mut state: MutexGuard<'_, WorkState>,
    error: impl Fn(Option<&Pending>) -> CommandBufferError,
) {
    let (mut ended, mut uncommitted) = (Vec::new(), Vec::new());
    for fifo in state.fifos.drain(..) {
        fifo.end_all(&error, &mut ended, &mut uncommitted);
    }
    state.count_unsubmitted(&core.counters);
    let uploads = state.drop_uploads(core);
    state.ended = true;
    drop(state);
    drop(uncommitted);
    for upload in uploads {
        upload.retire(core);
    }
    core.done.end_all(core, ended);
}

/// Has an enqueued command buffer's commit end it with `error`, where the program still has it.
/// The reference answered may be its last by then, and what it holds may take any lock as it goes,
/// the program's handlers among it: the caller drops it once the work lock is free.
fn ended_uncommitted(cb: &Weak<CbInner>, error: CommandBufferError) -> Option<Arc<CbInner>> {
    let cb = cb.upgrade()?;
    cb.end_uncommitted(error);
    Some(cb)
}

/// The submit thread, until it is stopped.
pub(crate) fn run(core: Arc<Core>) {
    // Used here for the first time, so that its destructor's registration, which waits on Linux for
    // a library another thread loads (`crate::device::start`), is not left to `record_later`, where
    // every queue would wait with it.
    RECORDS.set(None);
    let work = &core.work;
    let mut state = work.lock();
    loop {
        // Read before the pass: only a pass that began with the stop set sends every group a queue
        // holds. One that comes while a pass has given the lock up (for scheduled handlers, or
        // around a submission) is the next round's, and so are the uploads a flush asks for then,
        // for a call that waits for them: each sets `dirty`, so that round follows at once.
        let stop = state.closed;
        if state.lost() {
            let submitted = state.progress;
            let error = |pending: Option<&Pending>| CommandBufferError::DeviceLost {
                in_flight: pending.is_some_and(|pending| (1..=submitted).contains(&pending.value)),
            };
            // A group held never reached the GPU: its command buffers end as in flight only where
            // an earlier segment of theirs did.
            end_held(&core, work.all_in(state), error);
            state = work.lock();
        } else {
            let records;
            (state, records) = pass(&core, state);
            // A pass that met the loss left the groups its queues hold: the next round, begun with
            // the device lost, ends them with the rest, before a stop's end below, which looks
            // for none.
            if state.lost() {
                continue;
            }
            if let Some(index) = records {
                let Some(held) = record_later(&core, state, index) else {
                    // Another has this thread's place.
                    return;
                };
                state = held;
                continue;
            }
        }
        // What a part still running holds back is submitted once that completes, as what it runs is.
        if stop && state.flush == 0 && !state.holds_part() {
            // The copy-ins not taken hold device copies, which hold the core.
            let captured = state.changes.clear();
            end_held(&core, state, |_| CommandBufferError::NotRun);
            for copy_in in captured {
                copy_in.retire(&core);
            }
            // The last command buffers this thread ends went to the completion thread first, so
            // it retires them before it ends.
            core.done.stop();
            return;
        }
        // Asleep, the thread is busy with nothing.
        if !state.dirty {
            state.busy = None;
            if core.submit_calls.rests() {
                core.pool.nudge();
            }
        }
        while !state.dirty {
            let limit = work.room_limit();
            state = match state.overdue(work.holds_for_room(), core.done.completed(), limit) {
                None => work.sleep(state, None),
                Some(left) if left.is_zero() => {
                    state.send_overdue();
                    state
                }
                left => work.sleep(state, left),
            };
        }
        state.dirty = false;
        core.submit_calls.looks();
        // For the device tests: a pause holds the thread here, between passes (`Work::pause`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            while state.paused && !state.closed {
                state.parked = true;
                state = work.sleep(state, None);
            }
            state.parked = false;
        }
    }
}

/// What the submit thread records behind a commit (`crate::later`), while it does.
struct Recording {
    core: Arc<Core>,
    /// The command buffer's place in the commit order.
    seq: u64,
    /// Another thread has this one's place.
    handed: bool,
}

thread_local! {
    static RECORDS: RefCell<Option<Recording>> = const { RefCell::new(None) };
}

/// The calling thread is about to make a pipeline, or to wait for one another thread makes. Where it
/// is the submit thread, recording what a command buffer left for the GPU's answer (`crate::later`),
/// another takes its place first, as neither the make nor the wait may hold up what other queues
/// committed: the command buffer's own queue waits ([`Awaits::Recorded`]), and this thread ends once
/// what it recorded is in the list. One is out so at a time: where one is, or the system starts no
/// thread, this one makes the pipeline in its place. Any other thread goes on at once.
pub(crate) fn hand_over() {
    RECORDS.with_borrow_mut(|records| {
        let Some(recording) = records.as_mut().filter(|recording| !recording.handed) else {
            return;
        };
        let core = &recording.core;
        if !core.work.lock().goes_out(recording.seq) {
            return;
        }
        recording.handed = crate::device::take_over(core);
        if !recording.handed {
            core.work.lock().comes_in(recording.seq);
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if recording.handed {
            (core.pool).meet(|at| matches!(at, crate::memory::GateAt::HandedOver));
        }
    });
}

impl WorkState {
    /// A thread goes out for the next segment of the command buffer numbered `seq`: false where one
    /// is out already.
    fn goes_out(&mut self, seq: u64) -> bool {
        if self.out {
            return false;
        }
        if let Some((_, pending)) = self.numbered(seq) {
            pending.out = true;
            self.out = true;
        }
        self.out
    }

    /// The thread out for the command buffer numbered `seq` is back: that command buffer, where the
    /// list holds it.
    fn comes_in(&mut self, seq: u64) -> Option<&mut (Arc<CbInner>, Pending)> {
        self.out = false;
        let head = self.numbered(seq)?;
        head.1.out = false;
        Some(head)
    }

    /// The queue's head numbered `seq` in the commit order.
    fn numbered(&mut self, seq: u64) -> Option<&mut (Arc<CbInner>, Pending)> {
        (self.fifos.iter_mut())
            .filter_map(|fifo| fifo.entries.front_mut()?.committed.as_mut())
            .find(|(_, pending)| pending.seq == seq)
    }
}

/// Records the next segment of the head of the FIFO at `index` (`crate::later`), with the work lock let
/// go: only the submit thread takes a committed command buffer out of a FIFO, or a FIFO out of the
/// list. `None` where another took this thread's place meanwhile ([`hand_over`]): it wakes that one.
fn record_later<'a>(
    core: &'a Arc<Core>,
    mut state: MutexGuard<'a, WorkState>,
    index: usize,
) -> Option<MutexGuard<'a, WorkState>> {
    let left = state.head_mut(index).and_then(|(_, pending)| {
        let segment = pending.gpu.segments.get_mut(pending.next)?;
        Some((pending.seq, segment.later.take()?))
    });
    let Some((seq, left)) = left else {
        return Some(state);
    };
    let now = times::host_time();
    drop(state);
    RECORDS.set(Some(Recording {
        core: Arc::clone(core),
        seq,
        handed: false,
    }));
    let ran = (left.command_types(), left.run(core, seq));
    let handed = RECORDS.take().is_some_and(|recording| recording.handed);
    let mut state = core.work.lock();
    let head = match handed {
        true => state.comes_in(seq),
        false => state.head_mut(index),
    };
    if let Some((cb, pending)) = head {
        later::put(core, cb, pending, ran);
    }
    if !handed {
        state.busy = Some((now, By::Submission));
        return Some(state);
    }
    state.dirty = true;
    core.work.wake(state);
    None
}

/// One pass of the submit thread: stages what is ready in commit order, submits each group that
/// goes as it closes, then each group its queue no longer holds, then an upload to flush alone.
/// Answers the FIFO whose head's next segment is to be recorded next ([`record_later`]), where the
/// pass ended there.
fn pass<'a>(
    core: &'a Core,
    mut state: MutexGuard<'a, WorkState>,
) -> (MutexGuard<'a, WorkState>, Option<usize>) {
    let work = &core.work;
    // Marked before the completed value is read: a completion the read misses sees the mark and
    // wakes the thread.
    work.wake_at.store(0, Ordering::SeqCst);
    state.settle(core.done.completed());
    let mut joined: Vec<Told> = Vec::new();
    let mut ended: Vec<Ended> = Vec::new();
    let mut sent = false;
    // The group that goes once the groups committed before it that go now have gone
    // (`WorkState::goes_before`), before anything more is staged: nothing staged after it
    // passes it, so no waiter goes ahead of a signal it staged.
    let mut then: Option<usize> = None;
    let mut records = None;
    let last = loop {
        // At a loss, a submission of this pass's or one any other thread met, the pass ends: each
        // is set under this lock (`Work::lose`), as each commit is taken under it, so what is
        // committed after a loss is given to no submission, and `run` ends it as never in flight.
        if state.lost() {
            break times::host_time();
        }
        let now = times::host_time();
        state.busy_until(now);
        let step = match then.take() {
            Some(index) => Step::Goes(index),
            None => state.step(now, core, &mut joined, &mut ended),
        };
        let index = match step {
            Step::Idle => match state.unheld() {
                Some(index) => index,
                None => {
                    state.mark_holds(now);
                    // Each group open now waits for its queue's submissions in flight (`unheld`).
                    for group in (state.fifos.iter_mut()).filter_map(|fifo| fifo.group.as_mut()) {
                        group.held = true;
                    }
                    break now;
                }
            },
            Step::Staged => continue,
            Step::Goes(index) => index,
            Step::Records(index) => {
                records = Some(index);
                break now;
            }
        };
        let index = match state.goes_before(index) {
            Some(before) => {
                then = Some(index);
                before
            }
            None => index,
        };
        let earlier = state.progress;
        let spent = state.fifos[index].spent.with(&state.spent);
        let Some((value, alone, uploads, mut batch)) = state.close(index, core, &work.released)
        else {
            continue;
        };
        (batch.spent, batch.began) = (spent, Some(now));
        drop(state);
        // Before the submission is handed over, so its completed handlers come behind these.
        core.done.tell(&mut joined);
        run_submitted(&mut ended);
        core.done.end_all(core, std::mem::take(&mut ended));
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (core.pool).meet(|at| matches!(at, crate::memory::GateAt::Submitting));
        let gone = submit(core, (earlier, value), alone, uploads, batch);
        sent = true;
        state = work.lock();
        state.busy = Some((now, By::Submission));
        state.busy_until(gone.called);
        state.busy = Some((gone.called, gone.met));
        state.withdrawn(core, &gone.withdrawn, &gone.leans);
    };
    if state.flush > 0 && !sent && !state.lost() {
        let (earlier, value) = (state.progress, state.progress + 1);
        let uploads = state.take_uploads(core, &work.released, value, 0);
        if !uploads.is_empty() {
            state.progress = value;
            drop(state);
            let gone = submit(core, (earlier, value), None, uploads, Batch::default());
            state = work.lock();
            state.busy = Some((last, gone.met));
        }
    }
    // A completion during the pass saw the mark of 0 and wakes the thread again.
    work.wake_at.store(state.wakes_at(), Ordering::SeqCst);
    state.count_unsubmitted(&core.counters);
    if !joined.is_empty() || !ended.is_empty() {
        drop(state);
        core.done.tell(&mut joined);
        run_submitted(&mut ended);
        core.done.end_all(core, ended);
        state = work.lock();
    }
    (state, records)
}

impl Batch {
    /// Puts `lead`, a command buffer of the runtime's that a segment's commands need first, behind
    /// what the batch holds: nothing where none was needed. A loss met making it is the batch's.
    fn lead(&mut self, lead: Result<Option<vk::CommandBuffer>, DeviceLoss>) {
        match lead {
            Ok(lead) => self.segments.extend(lead.map(Staged::of)),
            Err(loss) => {
                self.lost.get_or_insert(loss);
            }
        }
    }

    /// Puts each copy-in of `taken` ahead of the command buffer that takes it (its index in
    /// `leads`), as a part of its own with no waits ([`put_ahead`]). The batch keeps them until it
    /// retires.
    fn take(&mut self, taken: Vec<(usize, CopyIn)>) {
        let part = |copy_in: &CopyIn| Staged::of(copy_in.command);
        let kept = put_ahead(&mut self.segments, &mut self.starts, taken, part);
        self.copy_ins.extend(kept);
    }
}

/// Puts each of `taken`, with the index in `starts` of the command buffer of a group that takes it,
/// where that command buffer begins among the group's `segments`, as the segment `part` makes of
/// it, after those taken before it: behind every segment of the command buffers before it in the
/// group, and ahead of the taker's first, which then begins with them. Returns the taken, in their
/// order.
pub(crate) fn put_ahead<S, C>(
    segments: &mut Vec<S>,
    starts: &mut [usize],
    taken: Vec<(usize, C)>,
    part: impl Fn(&C) -> S,
) -> Vec<C> {
    let mut kept = Vec::with_capacity(taken.len());
    for (lead, item) in taken.into_iter().rev() {
        segments.insert(starts[lead], part(&item));
        for start in &mut starts[lead + 1..] {
            *start += 1;
        }
        kept.push(item);
    }
    kept.reverse();
    kept
}

/// Which segment with commands of a group's a device test holds ([`Work::hold_next`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) enum HoldAt {
    First,
    /// Of a group that goes member by member, in the last member's own submission.
    Last,
}

/// One part of a submission: what goes between one acquire and one release of memory another API
/// shares, the end of which signals `value` of the progress semaphore. A group goes as one part,
/// or, member by member, as one for each command buffer that leads in it, behind the one ahead of
/// the first lead's ([`cut`]); its uploads go in its first part, or as a part of their own ahead of
/// it (`submit`).
pub(crate) struct Part<P> {
    pub(crate) value: u64,
    pub(crate) segments: Vec<Staged>,
    /// What it acquires of such memory at its head, and what it releases at its end: both what it
    /// uses, but where the uploads go as a part of their own.
    pub(crate) acquires: Vec<P>,
    pub(crate) releases: Vec<P>,
    /// It goes in the `vkQueueSubmit2` of the part after it.
    pub(crate) joins: bool,
}

/// A group's parts, in order: its `segments` cut where each of `starts` begins, the last part's
/// value `value` and each other's one below the next's, each part acquiring and releasing what
/// `handed` holds for it.
pub(crate) fn cut<P: Clone>(
    mut segments: Vec<Staged>,
    starts: &[usize],
    value: u64,
    handed: Vec<Vec<P>>,
) -> Vec<Part<P>> {
    let mut pieces: Vec<Vec<Staged>> = Vec::with_capacity(starts.len() + 1);
    pieces.extend((starts.iter().rev()).map(|&start| segments.split_off(start)));
    pieces.push(segments);
    let mut handed = handed.into_iter();
    (value - starts.len() as u64..)
        .zip(pieces.into_iter().rev())
        .map(|(value, segments)| {
            let used = handed.next().unwrap_or_default();
            Part {
                value,
                segments,
                acquires: used.clone(),
                releases: used,
                joins: false,
            }
        })
        .collect()
}

/// The `vkQueueSubmit2` calls of a submission's `parts`, in order, each with the progress value it
/// signals last: one a part, but for the parts that join the next's ([`Part::joins`]). A segment
/// with no commands, waits or signals is left out, and so is a part of nothing: the last one left
/// signals the last part's value, which covers those.
///
/// `hand` gives the command buffer that acquires (`true`) or releases (`false`) a list
/// ([`Upload::hand_over`]), None where its make failed: each part acquires its list at its head,
/// ahead of its uploads where it has them, and releases its list at its end, the release taking
/// that part's last signals, its progress value among them, so it adds no submit info
/// ([`infos`]) and the part's command buffers are seen complete only after it. An empty list
/// takes no command buffer.
pub(crate) fn in_calls<P>(
    mut parts: Vec<Part<P>>,
    progress: vk::Semaphore,
    mut hand: impl FnMut(&[P], bool) -> Option<vk::CommandBuffer>,
) -> Vec<(u64, Vec<Staged>)> {
    let value = parts.last().map_or(0, |last| last.value);
    parts.retain_mut(|part| {
        part.segments.retain(|staged| !staged.is_empty());
        !(part.segments.is_empty() && part.acquires.is_empty() && part.releases.is_empty())
    });
    match parts.last_mut() {
        Some(last) => last.value = value,
        None => parts.push(Part {
            value,
            segments: Vec::new(),
            acquires: Vec::new(),
            releases: Vec::new(),
            joins: false,
        }),
    }
    let mut hand = |list: &[P], acquire| match list.is_empty() {
        true => None,
        false => hand(list, acquire),
    };
    let mut calls: Vec<(u64, Vec<Staged>)> = Vec::with_capacity(parts.len());
    let mut open = false;
    for part in parts {
        let (head, tail) = (hand(&part.acquires, true), hand(&part.releases, false));
        let mut segments = part.segments;
        if let Some(head) = head {
            segments.insert(0, Staged::of(head));
        }
        let mut last = segments.pop().unwrap_or_default();
        // The release goes after every segment of the part and takes its last signals.
        if let Some(tail) = tail {
            let release = Staged {
                signals: last.signals,
                ..Staged::of(tail)
            };
            segments.push(Staged {
                signals: Vec::new(),
                ..last
            });
            last = release;
        }
        // A batch signals a timeline semaphore once (Vulkan 1.4, section 7.2): where the
        // uploads' own value ends the part, nothing follows them, and the part's value takes its
        // place, above it.
        let signal = at_all(progress, part.value);
        match (last.signals.iter_mut()).find(|own| own.semaphore == progress) {
            Some(own) => *own = signal,
            None => last.signals.push(signal),
        }
        segments.push(last);
        match calls.last_mut().filter(|_| open) {
            Some((value, call)) => {
                *value = part.value;
                call.extend(segments);
            }
            None => calls.push((part.value, segments)),
        }
        open = part.joins;
    }
    calls
}

/// Orders the zero fills of the uploads one submission carries, and the other writes of blocks the
/// consumer places things in ([`Work::write`]), oldest first: where a fill an upload records before
/// any barrier of its own meets bytes a fill of an earlier one wrote since the last barrier, a
/// barrier ends the upload before it, so the two do not write the same bytes at once
/// ([`Work::fill`]), counted in `core`'s counters.
fn order_fills(core: &Core, uploads: &[Upload]) {
    if uploads.len() < 2 {
        return;
    }
    let mut open: Vec<Filled> = Vec::new();
    for (index, upload) in uploads.iter().enumerate() {
        let first = upload.leading.as_ref().unwrap_or(&upload.filled);
        let meets = |&(buffer, start, end): &Filled| {
            (open.iter()).any(|&(other, from, to)| other == buffer && from < end && start < to)
        };
        if let (Some(before), true) = (index.checked_sub(1), first.iter().any(meets)) {
            record::barrier(&core.device, uploads[before].command, Reach::Commands);
            core.counters.count(Metric::UploadBarriers);
            core.counters.count(Metric::SubmitBarriers);
            open.clear();
        }
        if upload.leading.is_some() {
            open.clear();
        }
        open.extend_from_slice(&upload.filled);
    }
}

/// Submits a group: its uploads first, oldest first, then each segment in order, the last
/// signalling the progress `value`, and where it goes member by member each part before it its
/// own lower value. Where the host waits for a flush of the uploads, they end their own batch
/// signalling `alone`, the value the flush gave, ahead of the group's batch in the same
/// `vkQueueSubmit2` (`WorkState::close`); where they use memory another API shares, that batch
/// is a part of their own after its acquire of that memory, which releases what the group's first
/// part does not use ahead of its signal of `alone`, in the call of that part. Whatever was passed
/// to `vkQueueSubmit2` goes to the completion thread as in flight.
///
/// A call of a part that answers out of host or device memory leaves everything it names as it
/// was (Vulkan 1.4, `vkQueueSubmit2`): the queue's lock dropped, the host waits for the work
/// submitted before that part, `earlier` being the progress value of the submission before this
/// one, polled for a loss as the completion thread's waits are, this thread frees every idle
/// allocation (`crate::memory::free_ahead_of_retry`), and the call is made once more for that part
/// and each after it
/// (`Metrics::submit_retries`). Where a call of the retry answers so too, that part and each
/// after it go with the runtime's work alone ([`withdraw`]), and the command buffers of the
/// guest's in them end `OutOfMemory`. Any other failed call, a failure of that last call or of
/// recording what goes in it, is taken as a loss. A recording of the runtime's own here whose
/// call fails for want of memory is made again once, from a new begin ([`record::retried`]): an
/// upload begun for the copies, a hand-over, the moves of a withdrawn command buffer; an upload's
/// end is not, as earlier calls recorded its commands. Returns the command
/// buffers withdrawn, and what the group wrote ([`WorkState::withdrawn`]), with what the thread
/// was busy with ([`Gone`]).
fn submit(
    core: &Core,
    (earlier, value): (u64, u64),
    alone: Option<u64>,
    mut uploads: Vec<Upload>,
    batch: Batch,
) -> Gone {
    let Batch {
        leans,
        mut spent,
        began,
        segments,
        mut finished,
        watch,
        overs,
        backs,
        released: owed,
        written,
        wrote,
        current,
        backed,
        starts,
        apart,
        held,
        copy_ins,
        mut handed,
        flushes,
        lost,
        ..
    } = batch;
    let device = &core.device;
    // What the uploads owe their makings to that still lives (`Work::create`), whatever else they
    // record.
    let making: Vec<Handed> = (uploads.iter_mut())
        .flat_map(|upload| upload.created.drain(..))
        .filter_map(|owed| owed.upgrade())
        .collect();
    // An upload begun for textures gone before their move records nothing; one is kept, or begun,
    // for the copies into textures over a buffer in an image of their own.
    let sides = !overs.is_empty() || !backs.is_empty();
    // The first failed call, which loses the device, and, where it is a `vkQueueSubmit2`, its own
    // time and whether a free ran beside it, for the loss's timing (`LossTiming::call_nanos`).
    let mut ok: Result<(), DeviceLoss> = lost.map_or(Ok(()), Err);
    let mut timed: Option<Timed> = None;
    let mut empty = None;
    let mut kept = Vec::with_capacity(uploads.len());
    for upload in uploads {
        match upload.entries {
            0 => {
                if let Some(earlier) = empty.replace(upload) {
                    earlier.retire(core);
                }
            }
            _ => kept.push(upload),
        }
    }
    match (sides && kept.is_empty(), empty) {
        (true, Some(upload)) => kept.push(upload),
        (true, None) => match record::retried(core, || Upload::begin(core, 0)) {
            Ok(upload) => kept.push(upload),
            Err(loss) => ok = ok.and(Err(loss)),
        },
        (false, Some(upload)) => {
            upload.retire(core);
        }
        (false, None) => {}
    }
    let mut uploads = kept;
    // The copies each has yet to record, between two barriers (`Upload::replace`).
    for upload in uploads
        .iter_mut()
        .filter(|upload| !upload.replaces.is_empty())
    {
        upload.command(core);
        core.counters.count_by(Metric::SubmitBarriers, 2);
    }
    // And the unpacks each has yet to record, behind its copies.
    for upload in uploads
        .iter_mut()
        .filter(|upload| !upload.unpacks.is_empty())
    {
        let barriers = upload.unpack(core);
        core.counters.count_by(Metric::SubmitBarriers, barriers);
    }
    order_fills(core, &uploads);
    // The command buffers withdrawn from the submission ([`withdraw`]).
    let mut withdrawn: Vec<Withdrawn> = Vec::new();
    // What the uploads wrote is visible to every command after them, and to the host once the
    // submission completes: one barrier, at the end of the last.
    if let Some((last, earlier)) = uploads.split_last_mut() {
        // The moves home its taking left it (`WorkState::take_uploads`), recorded here, off the
        // work lock, after its calls' commands.
        let homes = std::mem::take(&mut last.homing);
        let recorded = last.home(core, &homes);
        core.counters.count_by(Metric::SubmitBarriers, recorded);
        for upload in earlier {
            // The upload's command buffer was recording under the work lock, which `close` took
            // it out under.
            let ended = upload.end(core);
            ok = ok.and(ended.map_err(DeviceLoss::of("vkEndCommandBuffer")));
        }
        // Each texture over a buffer in an image of its own that a segment leans on takes the
        // bytes shaders reach (`crate::over`).
        // SAFETY: the upload's command buffer is recording, and only this thread has it; the
        // command buffers of the submission hold each texture, which holds its buffer, until it
        // retires, and each image is in its home layout, any move there recorded before.
        unsafe {
            let copies: Vec<OverCopy> = backs.iter().map(|(_, copy, _)| *copy).collect();
            let (cause, counters) = (Metric::UploadBarriers, &core.counters);
            let sides = over::record_side(device, last.command, &copies, false, cause, counters)
                + over::record_side(device, last.command, &overs, true, cause, counters);
            counters.count_by(Metric::SubmitBarriers, sides);
        }
        (last.held).extend(backs.into_iter().map(|(_, _, image)| Held::Texture(image)));
        let copies = owed.iter().filter_map(|buffer| buffer.held().1.cloned());
        (last.held).extend(copies.map(Held::Copy));
        record::barrier(device, last.command, Reach::Host);
        core.counters.count(Metric::UploadBarriers);
        core.counters.count(Metric::SubmitBarriers);
        let ended = last.end(core);
        ok = ok.and(ended.map_err(DeviceLoss::of("vkEndCommandBuffer")));
    }
    // Everything a part's command buffers or uploads use of memory another API shares is the
    // runtime's from that part's start to its end: acquired from the other API's queue family in
    // a command buffer of its own ahead of everything in the part, and released to it in another
    // after everything, which holds it (`crate::handed`). The uploads' go with the first part,
    // unless the host waits for them (below), and where the group goes as one part, every
    // segment's go with it.
    if !apart && handed.len() > 1 {
        let mut one = Vec::new();
        for item in handed.iter().flatten() {
            item.keep(&mut one);
        }
        handed = vec![one];
    }
    // What the uploads use of memory another API shares: the blocks another API shares that
    // their copies into textures over a buffer in one read, and what they write or hold.
    let mut used = Vec::new();
    for item in handed.iter().flatten() {
        let read = match item {
            Handed::Block(block) => (overs.iter()).any(|copy| copy.memory.block == block.memory.id),
            Handed::Image(_) => false,
        };
        if read {
            item.keep(&mut used);
        }
    }
    for upload in &uploads {
        for held in upload.held.iter() {
            let item = match held {
                Held::Texture(image) if image.shared() => Handed::Image(Arc::clone(image)),
                Held::Block(block) if block.memory.handed_family().is_some() => {
                    Handed::Block(Arc::clone(block))
                }
                _ => continue,
            };
            item.keep(&mut used);
        }
    }
    // The recorder of the submission's hand-overs, taken at the first ([`Upload::hand_over`]).
    let mut recorder = None;
    // The makings are recorded once, in a command buffer of their own at the submission's head,
    // ahead of the first part's acquire (`crate::handed`).
    let made = match making.is_empty() {
        true => None,
        false => match Upload::hand_over(core, &making, Hand::Make, &mut recorder) {
            Ok(upload) => Some(upload),
            Err(loss) => {
                ok = ok.and(Err(loss));
                None
            }
        },
    };
    let mut parts = cut(segments, if apart { &starts } else { &[] }, value, handed);
    // For the device tests: a segment of the group waits for the test's semaphore
    // (`Work::hold_next`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if (parts.iter().flat_map(|part| &part.segments)).any(|staged| staged.command.is_some()) {
        if let Some((at, semaphore, value)) = lock(&core.work.held_back).take() {
            let mut held = (parts.iter_mut().flat_map(|part| &mut part.segments))
                .filter(|staged| staged.command.is_some());
            let held = match at {
                HoldAt::First => held.next(),
                HoldAt::Last => held.next_back(),
            };
            (held.expect("one with commands").waits).push(at_all(semaphore, value));
        }
    }
    let mut front: Vec<Staged> = (uploads.iter())
        .map(|upload| Staged::of(upload.command))
        .collect();
    // Such memory is that API's again only at the release that ends the part the uploads go in.
    // Uploads the host waits for that use any go as a part of their own, ahead of the group's
    // first part in the same `vkQueueSubmit2`, so that wait waits for none of the group's command
    // buffers: their part acquires what they use at its head and releases at its end, ahead of
    // their value's signal, what that next part does not use, which acquires only what they did
    // not. What both use stays the runtime's between the two parts, the next part's release
    // handing it back, as at a submission of both; what the uploads alone use is the other API's
    // again once the wait returns, as at a submission of theirs alone. A restore among them counts
    // so (`Metrics::restoring_makes_shared`), told before the call. Others go with the first part,
    // which hands their memory over with its own.
    let first = &mut parts[0];
    match alone.filter(|_| !used.is_empty()) {
        Some(alone) => {
            for shared in uploads.iter().flat_map(|upload| &upload.restores) {
                shared.store(true, Ordering::Release);
            }
            let releases = handed::without(&used, &first.releases);
            first.acquires = handed::without(&first.acquires, &used);
            let own = Part {
                value: alone,
                segments: front,
                acquires: used,
                releases,
                joins: true,
            };
            parts.insert(0, own);
        }
        None => {
            // Those the host waits for signal their own value at their end, which ends their batch
            // ([`infos`]): a segment of no command where none recorded anything.
            if let Some(alone) = alone {
                let signal = at_all(core.done.progress, alone);
                match front.last_mut() {
                    Some(last) => last.signals.push(signal),
                    None => front.push(Staged {
                        signals: vec![signal],
                        ..Staged::default()
                    }),
                }
            }
            front.append(&mut first.segments);
            first.segments = front;
            for item in &used {
                item.keep(&mut first.acquires);
                item.keep(&mut first.releases);
            }
        }
    }
    let mut hands = Vec::new();
    // The acquires of a Direct3D 11 plane, counted for each call they go in.
    let mut planes = Vec::new();
    let mut submits = in_calls(parts, core.done.progress, |handed, acquire| {
        let hand = match acquire {
            true => Hand::Acquire,
            false => Hand::Release,
        };
        let upload = match Upload::hand_over(core, handed, hand, &mut recorder) {
            Ok(upload) => upload,
            Err(loss) => {
                if ok.is_ok() {
                    ok = Err(loss);
                }
                return None;
            }
        };
        let command = upload.command;
        if acquire && handed.iter().any(Handed::d3d11) {
            planes.push(command);
        }
        hands.push(upload);
        Some(command)
    });
    for (_, call) in &submits {
        let acquires = |staged: &Staged| {
            (staged.command).is_some_and(|info| planes.contains(&info.command_buffer))
        };
        if call.iter().any(acquires) {
            core.counters.count(Metric::D3d11PlaneSubmissions);
            if apart {
                core.counters.count(Metric::D3d11PlaneParts);
            }
        }
    }
    // The making's releases lead the submission, ahead of its first part's acquire.
    if let (Some(upload), Some((_, first))) = (&made, submits.first_mut()) {
        first.insert(0, Staged::of(upload.command));
    }
    uploads.extend(hands);
    uploads.extend(made);
    // The hand-overs' recorder goes back as the last upload retires, which is a hand-over where
    // any recorded; the submission's uploads retire together, once it completes. Where every
    // hand-over failed, it goes back now: none of its command buffers was submitted.
    if let Some(recorder) = recorder {
        match uploads
            .last_mut()
            .filter(|upload| upload.recorder.is_none())
        {
            Some(last) => last.recorder = Some(recorder),
            None => core.recorders.give_back(core, recorder),
        }
    }
    // The host time just before the submission's calls, where a failure left none to make the one
    // it began at: the kernel end of a command buffer that presents, below.
    let mut called = began.unwrap_or(0);
    // What the thread is busy with from there: memory, where a call met it.
    let mut met = By::Submission;
    if ok.is_ok() {
        // The host's writes to the Shared memory its command buffers and copy-ins reach are the
        // GPU's before it runs, where the Shared type is not host-coherent (`crate::coherence`).
        // One command buffer and no copy-in flushes its own ranges, merged at its commit.
        if let Some(flushes) = flushes {
            let Flushes { reached, copied } = *flushes;
            if let Some(coherence) = &core.coherence {
                match (copied.is_empty(), &reached[..]) {
                    (true, [one]) => coherence.flush(core, Point::Reach, &one.reached),
                    _ => {
                        let mut flushed = copied;
                        flushed.extend(
                            (reached.iter()).flat_map(|ranges| ranges.reached.iter().copied()),
                        );
                        coherence::merge(&mut flushed);
                        coherence.flush(core, Point::Reach, &flushed);
                    }
                }
            }
        }
        let asked = times::host_time();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        (core.work.asking).store(true, Ordering::SeqCst);
        let mut queue = lock(&core.queue);
        called = times::host_time();
        (core.counters).queue_lock_wait(called.saturating_sub(asked));
        // A bind of an import over several dma-bufs since the last submission: this one waits for
        // it, and every later command, in this submission and after it, is ordered after that
        // wait (`crate::import::Sparse`).
        #[cfg(unix)]
        let owed = (core.imports.sparse.as_ref()).and_then(|s| s.owed());
        // No such import on any other host.
        #[cfg(not(unix))]
        let owed: Option<(vk::Semaphore, u64)> = None;
        if let Some((timeline, value)) = owed {
            if let Some(first) = submits.first_mut().and_then(|(_, call)| call.first_mut()) {
                first.waits.push(at_all(timeline, value));
            }
        }
        // The runtime's own command buffers of the submission, the uploads ahead of its command
        // buffers and each copy-in ahead of the one that takes it: counted before the calls, as
        // each call is.
        let own = uploads.len() + copy_ins.len();
        (core.counters).count_by(Metric::RuntimeCommandBuffers, own as u64);
        core.done.submitting(value);
        let mut lost = |result, timing| {
            timed = Some(timing);
            DeviceLoss::of("vkQueueSubmit2")(result)
        };
        match calls(core, &queue, &submits, 0) {
            Ok(false) => {}
            Ok(true) => met = By::Memory,
            Err((_, result, timing)) if !short_of_memory(result) => ok = Err(lost(result, timing)),
            Err((from, _, _)) => {
                core.counters.count(Metric::SubmitRetries);
                met = By::Memory;
                drop(queue);
                // The work before the call: up to the value of the call before it, else of the
                // submission before this one. A wait the driver's answer of a loss ends goes on to
                // the retry, which answers for it. Not `Done::wait`, whose end at such a loss waits
                // for this thread's own.
                let before = from.checked_sub(1).map_or(earlier, |at| submits[at].0);
                complete::wait_through(core, || {
                    core.done.wait_or_loss(core, before, || {}).map(drop)
                });
                // A loss another thread learned of ends the wait too, and there is no retry: nothing
                // more is submitted, and the completion side may hold the queue in its idle wait.
                let known = core.work.lock().loss();
                if let Some(loss) = known {
                    ok = Err(loss);
                } else {
                    crate::memory::free_ahead_of_retry(core);
                    queue = lock(&core.queue);
                    match calls(core, &queue, &submits, from) {
                        Ok(_) => {}
                        Err((_, result, timing)) if !short_of_memory(result) => {
                            ok = Err(lost(result, timing))
                        }
                        Err((from, _, _)) => {
                            drop(queue);
                            let mut settles = Vec::new();
                            match withdraw(core, &mut submits[from..], &mut settles) {
                                Ok(took) => withdrawn = took,
                                Err(loss) => ok = Err(loss),
                            }
                            (core.counters)
                                .count_by(Metric::RuntimeCommandBuffers, settles.len() as u64);
                            uploads.extend(settles);
                            queue = lock(&core.queue);
                            if ok.is_ok() {
                                if let Err((_, result, timing)) =
                                    calls(core, &queue, &submits, from)
                                {
                                    ok = Err(lost(result, timing));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // A command buffer withdrawn from the submission sent none of the segments it held, so their
    // timestamps wrote no query (`Pending::stamps_written`), at a loss too.
    for (_, pending) in &mut finished {
        pending.withdrawn = first_withdrawn(&withdrawn, pending.seq);
    }
    // Whether the calls returned `VK_SUCCESS`.
    let mut went = true;
    match ok {
        Ok(()) => {
            // A command buffer that presents a drawable is scheduled now that the submission that
            // signals the consumer's semaphores has passed `vkQueueSubmit2`: a present made from
            // here on, its own scheduled handlers' included, waits on a submitted signal. They are
            // told before the submission is handed over below, so its completed handlers come
            // behind them.
            // One whose submission failed, or that was withdrawn from it, is not scheduled; its
            // scheduled handlers run as it retires. Its kernel end is the host time before the
            // calls, not after them, as the GPU may have run it by their return: no command
            // buffer an Apple M3 Max ran ended on the GPU before its kernel end (probe
            // `command_buffer_time_order.m` in the conformance crate).
            if let Some(from) = began {
                spent.add(By::Submission, called.saturating_sub(from));
            }
            let mut told = Vec::new();
            for (cb, pending) in &mut finished {
                if let Some(first) = pending.withdrawn {
                    pending.out_of_memory(first, &core.counters);
                }
                if pending.error.is_none() && pending.gpu.presents() {
                    let (committed, since) = (pending.committed, pending.since);
                    told.extend(scheduled(cb, pending, called, || {
                        unsubmitted::cause(called.saturating_sub(committed), &since, &spent)
                    }));
                }
            }
            core.done.tell(&mut told);
        }
        // A loss ends every command buffer of the submission, the withdrawn ones too, as lost.
        Err(loss) => {
            withdrawn.clear();
            went = false;
            complete::lose(core, LossMetBy::SubmitThread, timed, || {
                fault::report(core, loss)
            });
        }
    }
    // Device work of the submission wrote these Managed buffers: their textures over their device
    // copies owe their copies in from the next submission (`crate::over::ManagedOvers`), but those
    // whose images hold the bytes. A command buffer withdrawn wrote nothing.
    let current = |texture: u32| {
        (current.iter()).any(|&(kept, seq)| {
            kept.texture == texture && first_withdrawn(&withdrawn, seq).is_none()
        })
    };
    for (buffer, seq) in written {
        if first_withdrawn(&withdrawn, seq).is_none() {
            buffer.over_entries().written(current);
        }
    }
    // Its writes of textures over a Managed buffer's device copy are submitted: the upload that
    // leads a later submission may take their copies back. A withdrawn command buffer's owe
    // nothing. Settled before the completion thread learns of the submission, so what an idle
    // device owes is noted once `Device::wait_idle` says it is idle
    // (`Device::settle_managed_copies`).
    for (texture, owes, seq) in wrote {
        if first_withdrawn(&withdrawn, seq).is_some() {
            continue;
        }
        if let Some(buffer) = texture.managed_over() {
            let owes = owes
                || (backed.iter()).any(|&(backed, by)| {
                    backed == texture.id() && first_withdrawn(&withdrawn, by).is_some()
                });
            buffer.over_entries().settle(texture.id(), owes, current);
        }
    }
    // A withdrawn command buffer that was to write such a texture whole spared it the copy in it
    // owed (`WorkState::close`), which it owes again.
    let wholes = (finished.iter())
        .filter(|(_, pending)| first_withdrawn(&withdrawn, pending.seq).is_some())
        .flat_map(|(_, pending)| &pending.gpu.managed_imaged)
        .filter(|(_, whole)| *whole);
    for (texture, _) in wholes {
        if let Some(buffer) = texture.managed_over() {
            buffer.over_entries().owe_into(texture.id());
        }
    }
    // Here, with no lock held: behind the calls, and ahead of the hand-over below, so of its
    // completed handlers. What the submission leaves its textures and buffers is settled, so a
    // command buffer a handler commits finds it.
    if went {
        let ran = (finished.iter()).filter(|(_, pending)| pending.withdrawn.is_none());
        for image in ran.flat_map(|(_, pending)| &pending.gpu.depths_cleared) {
            image.depth_cleared();
        }
        run_submitted(&mut finished);
    }
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    (core.pool).meet(|at| matches!(at, crate::memory::GateAt::HandOver));
    core.done.submitted(
        core,
        complete::Sent { value, held },
        uploads,
        copy_ins,
        finished,
        watch,
    );
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    crate::encoded::at(&core.work.handed_over);
    Gone {
        withdrawn,
        leans,
        called,
        met,
    }
}

/// Runs the submitted handlers of `commands`, whose last segment passed `vkQueueSubmit2` or that
/// had none, on this thread with no lock held (`command::run_handlers`). One that ended, or was
/// withdrawn, keeps its own, dropped uncalled as it retires.
fn run_submitted(commands: &mut [Finished]) {
    for (cb, pending) in commands {
        if pending.error.is_none() && !pending.handlers.submitted.is_empty() {
            crate::command::run_handlers(Arc::clone(cb), pending.handlers.submitted.drain(..));
        }
    }
}

/// A command buffer withdrawn from a submission ([`withdraw`]): its commit number, and the first of
/// its segments the submission held, which with each after it never ran.
struct Withdrawn {
    seq: u64,
    first: usize,
}

/// The first segment `withdrawn` took of the command buffer numbered `seq`; None where it took none.
fn first_withdrawn(withdrawn: &[Withdrawn], seq: u64) -> Option<usize> {
    let took = withdrawn.iter().find(|took| took.seq == seq);
    took.map(|took| took.first)
}

/// What a submission that went leaves its pass ([`submit`]).
struct Gone {
    /// The command buffers withdrawn from it.
    withdrawn: Vec<Withdrawn>,
    /// What its group wrote.
    leans: Leans,
    /// The host time just before its calls, and what the thread was busy with from there.
    called: u64,
    met: By,
}

/// The calls `submits` ([`in_calls`]) from the one at `from`, in order ([`call`]), until one fails:
/// that one's index, result and timing. Whether one met a memory call of the runtime's.
fn calls(
    core: &Core,
    queue: &vk::Queue,
    submits: &[(u64, Vec<Staged>)],
    from: usize,
) -> Result<bool, (usize, vk::Result, Timed)> {
    let mut met_free = false;
    for (at, (_, staged)) in submits.iter().enumerate().skip(from) {
        met_free |= call(core, queue, staged).map_err(|(result, timed)| (at, result, timed))?;
    }
    Ok(met_free)
}

/// Whether a failed Vulkan call answered out of host or device memory: a `vkQueueSubmit2` that so
/// answers leaves everything it names as it was (Vulkan 1.4, `vkQueueSubmit2`), and a recording
/// so failed is made again ([`record::retried`]).
pub(crate) fn short_of_memory(result: vk::Result) -> bool {
    matches!(
        result,
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
    )
}

/// One `vkQueueSubmit2` of `part`'s submit infos ([`infos`]) on `queue`, the runtime's, held,
/// counted before the call ([`Metric::Submissions`]): the work can complete, and a thread waiting
/// on it go on to read the metrics, before the call returns. Inside the driver from the call
/// until it returns, for the block-maker thread's wait after its memory calls
/// (`crate::submit_calls`); one made during a free is counted before the call too, one a free
/// began beside as it returns. A failed call answers its result with its own time in the driver
/// and whether it met a free, for a loss's timing (`LossTiming::call_nanos`), from the reads
/// already made for the counts. One that went answers whether it met a free.
fn call(core: &Core, queue: &vk::Queue, part: &[Staged]) -> Result<bool, (vk::Result, Timed)> {
    let infos = infos(part);
    core.counters.count(Metric::Submissions);
    core.counters
        .count_by(Metric::SubmitInfos, infos.len() as u64);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    for info in infos.iter().filter(|info| !info.waits.is_empty()) {
        let waits = (info.waits.iter())
            .map(|wait| (wait.semaphore, wait.stage_mask))
            .collect();
        let first = info.commands.first().map(|command| command.command_buffer);
        lock(&core.work.waiting_infos).push((first, waits));
    }
    // Read before the call begins: the makings of imports it follows (`crate::settle`).
    let makings = core.settle.makings();
    let call = core.submit_calls.enter();
    if call.entered_in_free() {
        core.counters.count(Metric::SubmissionsDuringFrees);
    }
    let began = times::host_time();
    // SAFETY: every command buffer is executable and in no other pending submission; each wait is
    // a sparse bind's, on a signal submitted earlier, or a consumer drawable acquire binary
    // semaphore (`CommandBuffer::acquire_drawable`), and every signal raises its semaphore; the
    // queue is held.
    let result = unsafe { queue_submit2(core, *queue, &infos) };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    std::thread::sleep(std::time::Duration::from_millis(
        core.stands.late_submits.load(Ordering::Relaxed),
    ));
    let nanos = times::host_time().saturating_sub(began);
    core.counters.submit_call(nanos);
    let met_free = call.met_free();
    if met_free {
        if !call.entered_in_free() {
            core.counters.count(Metric::SubmissionsDuringFrees);
        }
        core.counters
            .count_by(Metric::SubmitCallNanosDuringFrees, nanos);
        (core.counters).most(Metric::SubmitCallDuringFreesMaxNanos, nanos);
    }
    result
        .map(|()| {
            (core.settle).submitted(core, makings, || last_work(core, &infos));
            for (cb, waits) in part
                .iter()
                .filter_map(|staged| staged.binary_waits.as_ref())
            {
                cb.record_submitted_binary_waits(waits);
            }
            met_free
        })
        .map_err(|result| {
            let met_free = Some(met_free);
            (result, Timed { nanos, met_free })
        })
}

/// `vkQueueSubmit2` of `infos` with no fence, the one call of it the runtime makes: each info waits
/// for the one before it where a driver-bug row says so ([`crate::turns`]). For the device tests,
/// the call fails as out of device memory, before the driver is called, once the calls to pass have
/// gone (`Stands::fail_submits`, `Stands::pass_submits`).
///
/// # Safety
///
/// As `vkQueueSubmit2`'s; `queue` is the device's, held for the call.
pub(crate) unsafe fn queue_submit2(
    core: &Core,
    queue: vk::Queue,
    infos: &[Info<'_>],
) -> Result<(), vk::Result> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    {
        let (ordering, less) = (Ordering::Relaxed, |left: u32| left.checked_sub(1));
        if (core
            .stands
            .pass_submits
            .try_update(ordering, ordering, less))
        .is_err()
            && (core
                .stands
                .fail_submits
                .try_update(ordering, ordering, less))
            .is_ok()
        {
            return Err(match core.stands.submit_result.load(ordering) {
                0 => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                result => vk::Result::from_raw(result),
            });
        }
    }
    let go = |infos: &[vk::SubmitInfo2<'_>]| {
        // SAFETY: the caller's; the turns' semaphore, where an info names it, is the device's.
        let went = unsafe { core.device.queue_submit2(queue, infos, vk::Fence::null()) };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let (Ok(()), Some(gone)) = (went, lock(&core.work.gone_infos).as_mut()) {
            gone.extend(infos.iter().map(GoneInfo::of));
        }
        went
    };
    if core.has_bug(DriverBug::WrongPages) {
        return core.turns.submit(core, infos, go);
    }
    go(&infos.iter().map(Info::submit).collect::<Vec<_>>())
}

/// The progress value that completes after a command buffer of `infos`: the last one signalled,
/// where a command buffer lies at or before its signal.
fn last_work(core: &Core, infos: &[Info<'_>]) -> Option<u64> {
    let (last, value) = (infos.iter().enumerate().rev()).find_map(|(index, info)| {
        (info.signals.iter())
            .find(|signal| signal.semaphore == core.done.progress)
            .map(|signal| (index, signal.value))
    })?;
    (infos[..=last].iter())
        .any(|info| !info.commands.is_empty())
        .then_some(value)
}

/// Withdraws the command buffers of the guest's from `submits`, the calls of a submission from the
/// one that answered out of memory twice ([`submit`]), so each goes with the runtime's work
/// alone: each segment of one loses its commands, its event signals and the consumer's binary
/// semaphores it signals, and keeps its progress signal, as every segment of the runtime's keeps
/// its commands (uploads, copy-ins, makings, hand-overs, the moves the checks found owed,
/// `crate::alias::stage`) and its progress signal. Withdrawn segments keep `staged.waits` intact
/// (both runtime waits and `CommandBuffer::acquire_drawable` binary waits, so the retry submission
/// still unsignals them). Where a withdrawn segment's
/// commands moved heap textures from undefined in place, a command buffer of the runtime's,
/// recorded here into `settles`, takes its place and makes those moves: its staging marked those
/// textures moved (`crate::alias`). Each event signal withdrawn is undone, the last first: its
/// pending entry goes, and its event's submitted value is the one before. That is sound
/// because a signal ends its group ([`WorkState::step`]), which goes before anything more is
/// staged, so no signal of the event was staged after it. Returns the command buffers withdrawn.
///
/// Err: the Vulkan call that failed recording a command buffer of moves, twice for want of memory
/// ([`record::retried`]) or once otherwise, which loses the device.
fn withdraw(
    core: &Core,
    submits: &mut [(u64, Vec<Staged>)],
    settles: &mut Vec<Upload>,
) -> Result<Vec<Withdrawn>, DeviceLoss> {
    let device = &core.device;
    let mut withdrawn: Vec<Withdrawn> = Vec::new();
    let mut counted = Vec::new();
    let mut ok = Ok(());
    for staged in submits.iter_mut().flat_map(|(_, call)| call) {
        staged
            .signals
            .retain(|signal| signal.semaphore == core.done.progress);
        let Some((seq, first)) = staged.segment else {
            continue;
        };
        // Its segments lie in the calls in their order.
        if first_withdrawn(&withdrawn, seq).is_none() {
            withdrawn.push(Withdrawn { seq, first });
        }
        counted.append(&mut staged.counted);
        (staged.command, staged.ahead) = (None, None);
        staged.before.clear();
        if staged.moves.is_empty() || ok.is_err() {
            continue;
        }
        let moves = &staged.moves;
        // Its moves recorded, the upload ended, and only then counted (`record::retried`).
        let recorded = record::retried(core, || {
            let upload = Upload::begin(core, 0)?;
            let mut counts = Vec::new();
            // SAFETY: the upload's command buffer is recording, and only the submit thread has
            // it; the command buffer withdrawn keeps each texture its commands name and the image
            // of each a `useHeap:` found (`Building::reads_unmoved`) until it retires, at its
            // part's value or later, after this upload in that part; a move from undefined names
            // no layout the image must be in.
            unsafe {
                alias::record(
                    device,
                    upload.command,
                    moves,
                    Metric::UploadBarriers,
                    &mut |metric| counts.push(metric),
                );
            }
            upload.ended(core).map(|upload| (upload, counts))
        });
        let (upload, counts) = match recorded {
            Ok(recorded) => recorded,
            Err(loss) => {
                ok = Err(loss);
                continue;
            }
        };
        for metric in counts {
            core.counters.count(metric);
            if matches!(metric, Metric::UploadBarriers) {
                core.counters.count(Metric::SubmitBarriers);
            }
        }
        staged.command =
            Some(vk::CommandBufferSubmitInfo::default().command_buffer(upload.command));
        settles.push(upload);
    }
    for (_, call) in submits.iter_mut() {
        call.retain(|staged| !staged.is_empty());
    }
    for (event, before) in counted.into_iter().rev() {
        let mut state = lock(&event.state);
        state.pending.pop_back();
        state.submitted = before;
    }
    ok.map(|()| withdrawn)
}

impl Upload {
    /// Recycles the upload's recorder and gives up what it holds: where it never went.
    pub(crate) fn retire(self, core: &Core) {
        self.answer().run(core);
    }

    /// Gives up what the upload holds, once its submission completed, or ended at a loss. Answers
    /// its recorder, which goes back once the completion thread's round ran its handlers
    /// ([`Recycle`](crate::complete::Recycle)).
    pub(crate) fn answer(self) -> crate::complete::Recycle {
        crate::complete::Recycle {
            recorder: self.recorder,
        }
    }
}

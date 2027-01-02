//! Command queues: Metal's bound on a queue's uncompleted command buffers, and abandoning a queue.

use crate::command::{CommandBuffer, Gpu};
use crate::counters::{Counters, Gauge};
use crate::device::{lock, Core, Device};
use crate::error::{Error, Refusal};
use crate::fault::Recent;
use crate::program::Program;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};

/// `MTLCommandQueue`: one FIFO on the submit thread. Every queue submits to the device's one
/// `VkQueue`.
///
/// A cheap handle: clones share one queue. It holds the device.
#[derive(Clone)]
pub struct CommandQueue {
    inner: Arc<QueueInner>,
    device: Device,
}

/// The queue itself: what its command buffers and the submit thread hold.
pub(crate) struct QueueInner {
    max: u32,
    /// The command buffers made and not yet retired, and the lists retired ones left.
    live: Mutex<Live>,
    /// Signalled when one retires.
    room: Condvar,
    /// The latest GPU end time of its command buffers retired, in host nanoseconds: where a
    /// command buffer with nothing for the GPU places its times.
    pub(crate) last_end: AtomicU64,
    /// The latest kernel end time of its command buffers scheduled, in host nanoseconds: where
    /// the next one's kernel start is placed at the latest, as Metal schedules a queue's command
    /// buffers in order.
    pub(crate) last_scheduled: AtomicU64,
    /// The GPU run, in nanoseconds, its next command buffer is expected to take
    /// ([`expected_run`](Self::expected_run)); `u64::MAX` before one of its command buffers
    /// retired with its GPU times or was committed untimed.
    run: AtomicU64,
    /// Its command buffers retired with their GPU times ([`retired`](Self::retired)).
    retired: AtomicU64,
    pub(crate) counters: Counters,
    /// The device, without keeping it: a command buffer handle that outlives the device's
    /// handles holds its queue, and neither keeps the device from its teardown.
    core: Weak<Core>,
    /// The program of the handle it was made through: what its command buffers' draws and dispatches
    /// may reach through a handle (`crate::program`).
    pub(crate) program: Arc<Program>,
    /// Its number on the device: the device's queues are numbered from 1 in the order made.
    pub(crate) number: u64,
    /// Its last command buffers committed, for a lost device's fault report.
    pub(crate) recent: Recent,
    /// One of its scheduled handlers was handed to the completion side, or one of its handlers runs
    /// (`crate::complete`'s lines): a command buffer scheduled meanwhile stays `Committed` until its
    /// place in the line, as Metal's does.
    pub(crate) in_line: AtomicBool,
}

/// The most records of retired command buffers a queue keeps for its next ones, whatever its
/// maximum: as many as `newCommandQueue` lets live at once, so such a queue makes one a place.
const RECORDS_KEPT: usize = 64;

/// A queue's live command buffers: those made and not yet retired, and the records of retired
/// ones, emptied with their lists' room, each in the allocation it came in ([`Gpu`]): at most
/// [`RECORDS_KEPT`], and with the live ones at most the queue's maximum, since a command buffer
/// made takes one where there is one.
struct Live {
    count: u32,
    records: Vec<Emptied>,
    /// The threads waiting for a place ([`QueueInner::room`]).
    waiting: u32,
    /// For the device tests: the wakes of those threads.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    wakes: u32,
}

/// A retired command buffer's record, emptied ([`Gpu`]).
struct Emptied(Box<Gpu>);

impl Device {
    /// `newCommandQueueWithMaxCommandBufferCount:`; `newCommandQueue` is this call with 64.
    ///
    /// The queue makes no Vulkan object: its command buffers take their pairs of timestamp
    /// queries from the device's pools
    /// ([`Gauges::timestamp_pools`](crate::Gauges::timestamp_pools)). It keeps its last 8 command
    /// buffers committed for a lost device's fault report
    /// ([`DeviceFault::recent`](crate::DeviceFault::recent)), in fixed memory of its own.
    ///
    /// Err: [`Refusal::NoCommandBuffers`] for a count of 0.
    pub fn new_command_queue(&self, max_command_buffer_count: u32) -> Result<CommandQueue, Error> {
        if max_command_buffer_count == 0 {
            return Err(Error::Refused(Refusal::NoCommandBuffers));
        }
        let core = self.core();
        let inner = core.work.lock().queue_made(|number| {
            Arc::new(QueueInner {
                max: max_command_buffer_count,
                live: Mutex::new(Live {
                    count: 0,
                    records: Vec::new(),
                    waiting: 0,
                    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                    wakes: 0,
                }),
                room: Condvar::new(),
                last_end: AtomicU64::new(0),
                last_scheduled: AtomicU64::new(0),
                run: AtomicU64::new(u64::MAX),
                retired: AtomicU64::new(0),
                counters: core.counters.clone(),
                core: Arc::downgrade(core),
                program: Arc::clone(self.program()),
                number,
                recent: Recent::default(),
                in_line: AtomicBool::new(false),
            })
        });
        Ok(CommandQueue {
            inner,
            device: self.clone(),
        })
    }
}

impl CommandQueue {
    /// `commandBuffer`: waits, as Metal does, while the queue's maximum count of its command
    /// buffers are made and not yet completed, or until [`Device::quiesce`], which ends the wait.
    /// `commandBufferWithUnretainedReferences` is the same call: what a command buffer keeps is one
    /// reference per object it uses. A completed command buffer's place comes free as it retires,
    /// behind the completed handlers and listeners of any queue that run before it.
    ///
    /// Err: [`Error::Quiesced`]; [`Refusal::WaitOnOwnThread`] in a handler or a listener of its
    /// device where the queue's maximum count are made and not yet completed.
    pub fn command_buffer(&self) -> Result<CommandBuffer, Error> {
        self.make(true)
    }

    /// [`command_buffer`](Self::command_buffer), made without its two GPU timestamps, for a
    /// caller that reads no GPU time of it. No Metal counterpart: Metal reports the GPU times of
    /// every command buffer, and has no way to ask for one without.
    ///
    /// It takes no timestamp queries and records none. Its
    /// [`gpu_start_time`](CommandBuffer::gpu_start_time) and
    /// [`gpu_end_time`](CommandBuffer::gpu_end_time) read 0, as those of a command buffer the
    /// device has no queries left for, and
    /// [`Metrics::untimed_command_buffers`](crate::Metrics::untimed_command_buffers) counts it; one
    /// with nothing for the GPU has the times of any other such command buffer. All else is as
    /// for any command buffer, but for what the runtime itself reads from the times: how long its
    /// queue's command buffers run, by which it joins short ones into one submission. These count
    /// at the run the queue last learned from timed ones, or at 4 ms each where it has learned
    /// none, and at most four join a submission while no timed one of the queue retires, where
    /// up to sixteen short timed ones do. And, on a device lost without a failed call, that the work
    /// never ran ("Known gaps" in docs/runtime/QUEUES.md).
    ///
    /// Err: as [`command_buffer`](Self::command_buffer).
    pub fn untimed_command_buffer(&self) -> Result<CommandBuffer, Error> {
        self.make(false)
    }

    /// A command buffer, `timed` or without its GPU timestamps.
    fn make(&self, timed: bool) -> Result<CommandBuffer, Error> {
        let core = self.device.core();
        let mut waits = false;
        let mut live = lock(&self.inner.live);
        loop {
            if core.closed() {
                return Err(Error::Quiesced);
            }
            if live.count < self.inner.max {
                break;
            }
            if crate::complete::inside_one_of(&self.inner) || crate::device::on_submit_thread(core)
            {
                return Err(Error::Refused(Refusal::WaitOnOwnThread));
            }
            if !std::mem::replace(&mut waits, true) {
                drop(live);
                crate::complete::waits_inside();
                live = lock(&self.inner.live);
                continue;
            }
            live.waiting += 1;
            live = self
                .inner
                .room
                .wait(live)
                .unwrap_or_else(PoisonError::into_inner);
            live.waiting -= 1;
        }
        live.count += 1;
        let record = (live.records.pop()).map_or_else(Box::default, |record| record.0);
        drop(live);
        core.counters.rise(Gauge::CommandBuffers);
        Ok(CommandBuffer::new(
            Arc::clone(&self.inner),
            self.device.clone(),
            record,
            timed,
        ))
    }

    /// No Metal counterpart: ends every command buffer of the queue the submit thread holds at an
    /// event wait or has not yet scheduled with
    /// [`CommandBufferError::NotRun`](crate::CommandBufferError::NotRun), and runs their handlers,
    /// as a Mac drops a dead process's held command buffers. One enqueued and not yet committed
    /// ends so at its commit. Segments already submitted still complete, and so do the scheduled
    /// command buffers the queue holds while it has no room for them on the device's `VkQueue`,
    /// which go at once. Each ended command buffer retires in the queue's order, behind its work
    /// held or in flight. The queue stays usable.
    pub fn abandon(&self) {
        self.device.core().work.abandon(&self.inner);
    }

    /// No Metal counterpart: the wait hint. Where `command_buffer`, of this queue, is committed and
    /// not yet submitted, it goes now, with the queue's command buffers before it, as a host wait
    /// for it sends it ([`CommandBuffer::wait_until_completed`]): held, scheduled, while the queue
    /// has no room for them on the device's `VkQueue` (docs/runtime/QUEUES.md), or at an event wait
    /// (then its group goes as it is staged). For a consumer that learns of a wait the runtime does
    /// not see.
    ///
    /// Callable from any thread: it takes the submit side's lock briefly and waits for no GPU
    /// work. A no-op for a command buffer already submitted, completed or ended, not yet
    /// committed, or of another queue: it makes no submission.
    pub fn send_now(&self, command_buffer: &CommandBuffer) {
        if command_buffer.is_of(&self.inner) {
            command_buffer.send();
        }
    }

    /// For the device tests: its command buffers made and not yet retired, and the emptied records
    /// it keeps for its next ones.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn live_for_test(&self) -> (u32, usize) {
        let live = lock(&self.inner.live);
        (live.count, live.records.len())
    }

    /// For the device tests: how many command buffers that retired woke a thread waiting for a
    /// place.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn wakes_for_test(&self) -> u32 {
        lock(&self.inner.live).wakes
    }

    /// For the device tests: the threads waiting in [`command_buffer`](Self::command_buffer) for a
    /// place.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn waiting_for_test(&self) -> u32 {
        lock(&self.inner.live).waiting
    }

    /// No Metal counterpart: the device the queue was made on.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl QueueInner {
    /// The GPU run, in nanoseconds, its next command buffer is expected to take: its command
    /// buffers' own, by their timestamps, as each retires ([`ran`](Self::ran)); None before one
    /// retired with its GPU times or was committed untimed ([`unmeasured`](Self::unmeasured)).
    pub(crate) fn expected_run(&self) -> Option<u64> {
        Some(self.run.load(Ordering::Relaxed)).filter(|&run| run != u64::MAX)
    }

    /// For the device tests: sets the expected run to `nanos` exactly, the test's own input in
    /// place of what its command buffers' GPU times measured.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_run_for_test(&self, nanos: u64) {
        self.run.store(nanos, Ordering::Relaxed);
    }

    /// One of its command buffers ran `nanos` on the GPU: the expected run rises to a longer one
    /// at once and halves toward a shorter one ([`next_run`]).
    pub(crate) fn ran(&self, nanos: u64) {
        let _ = (self.run).try_update(Ordering::Relaxed, Ordering::Relaxed, |run| {
            Some(next_run((run != u64::MAX).then_some(run), nanos))
        });
        self.retired.fetch_add(1, Ordering::Relaxed);
    }

    /// One of its command buffers is committed untimed, so its retirement tells no run: where none
    /// is known, the queue expects [`UNMEASURED_RUN`](crate::submit::UNMEASURED_RUN) until one
    /// is, so its untimed command buffers join groups too.
    pub(crate) fn unmeasured(&self) {
        let (none, run) = (u64::MAX, crate::submit::UNMEASURED_RUN);
        let _ = (self.run).compare_exchange(none, run, Ordering::Relaxed, Ordering::Relaxed);
    }

    /// How many of its command buffers retired with their GPU times: a group counts its joins
    /// since the last ([`UNSEEN_JOINS`](crate::submit::UNSEEN_JOINS)).
    pub(crate) fn retired(&self) -> u64 {
        self.retired.load(Ordering::Relaxed)
    }

    /// Whether `queue` is this queue.
    pub(crate) fn is(&self, queue: &QueueInner) -> bool {
        std::ptr::eq(self, queue)
    }

    /// The device, while it lives.
    pub(crate) fn core(&self) -> Option<Arc<Core>> {
        self.core.upgrade()
    }

    /// The device closed: every thread waiting in [`CommandQueue::command_buffer`] for a place
    /// looks again, and finds it so. The lock is taken once, so one that read the device open is
    /// asleep by the wake.
    pub(crate) fn wake_waiters(&self) {
        drop(lock(&self.live));
        self.room.notify_all();
    }

    /// A command buffer the program never sees, for what the runtime records of one of the queue's
    /// behind its commit (`crate::later`), with no timestamps of its own. It takes a place of the
    /// queue's without waiting for one, and gives it back as any does.
    pub(crate) fn aside(self: &Arc<Self>, core: &Arc<Core>) -> CommandBuffer {
        let mut live = lock(&self.live);
        live.count += 1;
        let record = (live.records.pop()).map_or_else(Box::default, |record| record.0);
        drop(live);
        self.counters.rise(Gauge::CommandBuffers);
        CommandBuffer::aside(Arc::clone(self), Device::aside(core, &self.program), record)
    }

    /// A command buffer of the queue retired, or was dropped uncommitted: its place goes back,
    /// and `record`, emptied, for the next command buffer made, or is freed, outside the lock, where
    /// the queue keeps [`RECORDS_KEPT`] already. Its gauge falls first, so a command
    /// buffer made in the freed place never reads one more live than the queue holds.
    pub(crate) fn release(&self, record: Box<Gpu>) {
        self.counters.fall(Gauge::CommandBuffers);
        let mut live = lock(&self.live);
        live.count -= 1;
        let spare = match live.records.len() < RECORDS_KEPT {
            true => {
                live.records.push(Emptied(record));
                None
            }
            false => Some(record),
        };
        // Counted under the lock they sleep on, so one that found no place is seen here.
        let waits = live.waiting > 0;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            live.wakes += u32::from(waits);
        }
        drop(live);
        if waits {
            self.room.notify_one();
        }
        drop(spare);
    }
}

/// The expected run after a command buffer that ran `nanos`, from the one before (`None` for
/// none): a longer run raises it at once, so a queue whose work grows stops grouping at its first
/// long command buffer; a shorter one halves the way toward it, so one short command buffer among
/// long ones does not start grouping them again.
pub(crate) fn next_run(expected: Option<u64>, nanos: u64) -> u64 {
    match expected {
        Some(expected) if nanos < expected => expected - (expected - nanos) / 2,
        _ => nanos.min(u64::MAX - 1),
    }
}

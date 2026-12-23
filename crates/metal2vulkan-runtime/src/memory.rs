//! Memory: the blocks the consumer takes and releases, each a range of one of the device's
//! allocations; the pool that hands them out from the allocations' free ranges and frees idle
//! allocations; the allocations its own thread makes ahead of need, while a class holds no wholly
//! free unit, and the runtime's fixed-size internals it makes for the rest of the device
//! ([`Internal`]); and how memory is made and freed. A block's bytes are undefined: the runtime
//! zeroes nothing ahead of need. A buffer reads zero where
//! [`Device::new_buffer`](crate::Device::new_buffer) zeroes its range.

use crate::counters::{Counters, Gauge, Metric, Part, Site};
use crate::device::{lock, Core};
use crate::error::{Error, Limit, Refusal, Unreplayable};
use crate::fault::RangeKind;
use crate::floor;
use crate::places::Ranges;
use crate::reaper::{Free, Job};
use crate::submit_calls::SubmitCalls;
use ash::vk;
use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The length of each allocation the block-maker thread makes, and of an allocation a take makes
/// where no free range fits it, unless the take is longer: 16 MiB of either class, the unit.
///
/// A driver may hold the device's other calls (pipeline creation, submissions, other allocations)
/// for the whole of an allocation's `vkAllocateMemory` and `vkFreeMemory`, and the hold grows with
/// the bytes. reims measured it on an RTX 3090 and an RTX 2080 (NVIDIA's Linux driver 620.70.06):
/// one thread allocating memory with a device address while another times empty
/// `vkQueueSubmit`s in a loop, the longest of which takes 1.76 ms on the 3090 and 2.08 ms on the
/// 2080 with no allocation beside it. A 16 MiB Private allocation holds no submission past that,
/// and one of 256 MiB holds one for 6.6 to 8 ms. A 16 MiB Shared allocation (host-visible,
/// host-coherent and host-cached) holds one for 3.3 ms at the median and 4.5 ms at most, and one
/// of 256 MiB for 51 ms on the 3090 and 58 ms on the 2080. Freeing 16 MiB of Private memory holds
/// none past the baseline, and 256 MiB about 5 ms; freeing 16 MiB of Shared memory holds one for
/// 4.1 ms at the median and up to 19 ms, and 256 MiB for 93 ms at the median and up to 242 ms. So
/// allocations are short, and a take longer than one pays its own length
/// once: the allocation it makes, a long allocation, serves later takes of that length.
pub(crate) const ALLOCATION_LEN: u64 = 16 << 20;

/// A block's length, and its first byte's offset in its allocation, are multiples of this, or of
/// the device's `bufferImageGranularity` where that is larger: no block shares a page of that
/// granularity with another, so a block of buffers lies beside a block of optimal images.
pub(crate) const GRANULE: u64 = 64 << 10;

/// The least alignment of an allocation's device address, which its blocks' buffers take as their
/// base: Metal's offset rule for a device buffer aligns the offset to the data type's size, at
/// most 16 bytes, from a base at a multiple of 16 ([`Limit::AllocationAddress`]).
pub(crate) const BASE_ADDRESS: u64 = 16;

/// A block's first byte lies at a multiple of its length rounded up to a power of two, up to this
/// much, in its allocation: an image placed in a block at an offset its alignment allows from the
/// block's first byte is placed at one from the allocation's.
const BASE_ALIGN: u64 = 2 << 20;

/// The idle age, in nanoseconds of [`host_time`](crate::host_time): 250 ms, one value for every
/// device, the least time what the device keeps idle stays before the idle rule weighs it
/// ([`idle_due`]). An allocation is idle once it holds no live block: its idle time starts when
/// its last live block comes back, and only a take that lands in it again ends it. The free waits
/// only for the work committed before the allocation went idle ([`Wait`]). The block-maker thread
/// frees an allocation that is due, after the consumer's unmap of it, one at a time and between
/// the allocations it makes, so a free never runs beside its own `vkAllocateMemory`; a class's
/// reserve ([`State::whole`]) is not freed while the device is in use. A driver may hold a
/// submission made during a free for the rest of it:
/// [`Metrics::submissions_during_frees`](crate::Metrics::submissions_during_frees) counts them.
pub(crate) const IDLE_AGE_NANOS: u64 = 250_000_000;

/// The idle events: what the device keeps idle is passed over, and due, once this many of the
/// device's events ([`Pool::event`]) have come since it went idle, as well as the idle age. The
/// events are the program's own calls that take memory or commit work: each take of a block of
/// the pool, each span of a staging region a copy takes, and each command buffer committed
/// (Metal's `commit`, one each, not the runtime's submissions, which may carry several). So the
/// rule follows the program's pace, not the device's: a program that takes a length again within
/// these events keeps its allocation however slowly the device runs each frame, where a rule of
/// time alone frees on a slow device what its next frame takes.
///
/// 1,024: a guest workload on a Radeon 780M committed about 76 command buffers and took about 25
/// blocks a frame, about 100 events, so these cover about 10 frames, against its reuse of a
/// length about two frames after it gave the length back. Both bounds must pass, so every free of
/// this rule is one that the idle age alone also makes: a device fast enough to run more than
/// these events within the idle age frees nothing sooner than the idle age frees it.
pub(crate) const IDLE_EVENTS: u64 = 1024;

/// The quiet time, in nanoseconds of [`host_time`](crate::host_time): a second. Once the device
/// has had no command buffer in flight and no event ([`IDLE_EVENTS`]) for this long, it is quiet:
/// the block-maker thread frees everything it keeps idle, the further staging regions and the
/// parameter ring's blocks past the first included, cuts the idle recorders to 32 command buffers
/// past their first ones (`crate::record::QUIET_SPARE`), and makes nothing ahead of need until the
/// device's next event. A class that holds a block keeps its reserve, one unit of 16 MiB, and the
/// device keeps its first staging region, 16 MiB, while it holds a block of the pool: at most
/// 48 MiB a device kept through a quiet second, so the take that ends the quiet and the copy that
/// ends it make nothing on their threads. A class's reserve goes once the device is quiet and
/// the class holds no block, and the first region once the device holds none. So a program that
/// stops and gives its blocks back gives back what it held within a second of its last call; the
/// clock runs only while nothing is in flight, so no device's frame time starts it. The price:
/// the first take of a class that held no block, after a quiet second, and the first copy after
/// one with no block held, make their memory on their own thread. A further staging region goes
/// once no span of it has been live for this long, whether or not the device is in use
/// ([`crate::submit::Work::idle_region`]).
pub(crate) const QUIET_NANOS: u64 = 1_000_000_000;

/// The long bound: the bytes a class's idle long allocations, each made for a take longer than
/// [`ALLOCATION_LEN`], hold at most while the device is in use. Past it the idle rule frees the
/// oldest of them but the newest, whatever its age, once the work committed before it went idle
/// retired ([`Cause::OverBound`]), one a pass; the newest goes only as the rule frees any, so a
/// program that takes one long length again each frame keeps it whatever its length. 256 MiB,
/// sixteen units.
pub(crate) const IDLE_LONG_BYTES: u64 = 256 << 20;

/// How soon the block-maker thread reads again a sparse bind that an imported block given back
/// waits for ([`bound`]), or the submission that settles an import of host memory given back
/// ([`crate::settle`]): either completes with no retirement round to wake the thread where no
/// submission of the device's work waited for it, so the thread looks again this often, and only
/// while such a block is the oldest owned one given back.
const BIND_POLL_NANOS: u64 = 1_000_000;

/// How soon after a free of its class and length, in nanoseconds of
/// [`host_time`](crate::host_time), an allocation of the pool is counted as one remade
/// ([`Metrics::shared_remade_after_frees`](crate::Metrics::shared_remade_after_frees)): a second.
/// A preprocess region is counted so after one freed past the bound
/// ([`Metrics::preprocess_regions_remade`](crate::Metrics::preprocess_regions_remade)).
const REMADE_WITHIN_NANOS: u64 = 1_000_000_000;

/// Whether what is made at `now` is made within [`REMADE_WITHIN_NANOS`] of a free at `freed`.
pub(crate) fn remade(freed: u64, now: u64) -> bool {
    now.saturating_sub(freed) < REMADE_WITHIN_NANOS
}

/// How many of a class's last frees the pool notes to count what it makes again
/// ([`Freed`]): past them the oldest note goes, and an allocation of its length counts as new.
const FREES_NOTED: usize = 64;

/// A class's idle allocations freed within the last [`REMADE_WITHIN_NANOS`], each as its length
/// and when its free ended, oldest first: at most [`FREES_NOTED`].
#[derive(Default)]
struct Freed(VecDeque<(u64, u64)>);

impl Freed {
    /// An idle allocation of `len` bytes whose free ended at `at`.
    fn note(&mut self, len: u64, at: u64) {
        while (self.0.front()).is_some_and(|&(_, freed)| !remade(freed, at))
            || self.0.len() >= FREES_NOTED
        {
            self.0.pop_front();
        }
        self.0.push_back((len, at));
    }

    /// Whether an allocation of `len` bytes made at `now` is one made again: one of that length,
    /// which would have served its takes, was freed within the time. That free's note goes, so
    /// each free counts one make at most.
    fn remade(&mut self, len: u64, now: u64) -> bool {
        let at = (self.0.iter()).rposition(|&(freed_len, at)| freed_len == len && remade(at, now));
        at.and_then(|at| self.0.remove(at)).is_some()
    }
}

/// A texture block or an allocation is sparse while it holds something and what it holds is less
/// than its length over this: one sixteenth
/// ([`Gauges::texture_block_sparse_bytes`](crate::Gauges::texture_block_sparse_bytes),
/// [`Gauges::private_take_sparse_bytes`](crate::Gauges::private_take_sparse_bytes)).
pub(crate) const SPARSE: u64 = 16;

/// What a release waits for before its memory, object or index goes: the command buffers
/// committed before it that may reach a resource past what they keep (`crate::command::Unbound`),
/// which may reach it with no handle of it, by address (a heap's buffers through an argument
/// buffer, a `gpuAddress` stored in memory) or through set 1 (a heap's textures and sampler states
/// by their resource IDs). Which of those resources such a command buffer reaches nothing names,
/// so every release waits for each one committed before it, as on a device-wide mark. A command
/// buffer that reaches only what it keeps is waited for by no release: what it keeps is not
/// released before it retires. A reader past what it keeps may read another block's bytes by
/// then, as on a Mac, but never memory or an object the device freed. Nothing is kept past the
/// work in flight, and no command buffer committed after the release is waited for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Wait {
    /// Every command buffer that reaches past what it keeps, committed up to this place in the
    /// commit order, is to be submitted.
    Commits(u64),
    /// Then the submission of this progress value is to complete: the last that carried one of
    /// them, or none (0).
    Progress(u64),
}

impl Wait {
    /// Whether the work it waits for completed, on the block-maker thread without the pool's
    /// lock: a wait for commits moves on, once each of them is submitted, to the progress value
    /// of the last submission that carried one of them (`Work::settled`).
    fn over(&mut self, core: &Core) -> bool {
        if let Wait::Commits(commits) = *self {
            match core.work.settled(commits) {
                Some(progress) => *self = Wait::Progress(progress),
                None => return false,
            }
        }
        matches!(*self, Wait::Progress(progress) if core.done.completed() >= progress)
    }

    /// The progress value of the submission it waits for: None where it waits for none, or has
    /// not learned it yet.
    fn progress(self) -> Option<u64> {
        match self {
            Wait::Progress(0) | Wait::Commits(_) => None,
            Wait::Progress(progress) => Some(progress),
        }
    }
}

/// A release's mark: what it waits for, and the place in the commit order it was noted at (the
/// last command buffer's committed by then that may reach past what it keeps), by which the
/// releases waiting are ordered ([`Pool::release_marked`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mark {
    wait: Wait,
    commits: u64,
}

impl Mark {
    /// The later of two marks: the one noted at the later place, `self` where they are level.
    pub(crate) fn later(self, other: Mark) -> Mark {
        match other.commits > self.commits {
            true => other,
            false => self,
        }
    }
}

/// When something became idle, or now: the host time ([`Pool::clock`]) and the device's events
/// counted by then ([`Pool::event`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stamp {
    /// The host time, in nanoseconds of [`host_time`](crate::host_time).
    pub(crate) at: u64,
    /// The device's events counted.
    pub(crate) events: u64,
}

/// When what became idle is due ([`idle_due`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Due {
    /// Now.
    Now,
    /// Not before this host time.
    At(u64),
    /// Its idle age has passed; once the device's events reach this count.
    After(u64),
}

/// The idle rule's clock, the one clock for everything the runtime keeps idle: what became idle
/// at `since` and stayed idle is due at `now` once both [`IDLE_AGE_NANOS`] of host time and
/// [`IDLE_EVENTS`] of the device's events have passed since.
pub(crate) fn idle_due(since: Stamp, now: Stamp) -> Due {
    let at = since.at.saturating_add(IDLE_AGE_NANOS);
    let events = since.events.saturating_add(IDLE_EVENTS);
    if now.at < at {
        Due::At(at)
    } else if now.events < events {
        Due::After(events)
    } else {
        Due::Now
    }
}

/// What a pass of the idle rule weighs ([`idle_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pass {
    /// What is due at this stamp ([`idle_due`]).
    At(Stamp),
    /// Every idle allocation the rule weighs and each idle preprocess region and ring block the
    /// rules of their own weigh, whatever their age, for a call short of memory
    /// ([`Pool::free_idle_now`], [`free_idle_inline`]); each class's reserve stays.
    Short,
    /// Everything idle, the further staging regions and every idle ring block past the first
    /// included, and the reserve of a class that holds no block and the first staging region
    /// where the device holds no block of the pool, and the idle recorders' command buffers over
    /// [`QUIET_SPARE`](crate::record::QUIET_SPARE): the device is quiet ([`QUIET_NANOS`]).
    Quiet,
}

/// When the block-maker thread next has idle work to weigh, where nothing changes: at a host time,
/// once the device's events reach a count, or both, whichever comes first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wake {
    /// The host time.
    pub(crate) at: Option<u64>,
    /// The count of the device's events.
    pub(crate) events: Option<u64>,
}

impl Wake {
    /// The earlier of the two wakes, each part apart.
    pub(crate) fn min(self, other: Wake) -> Wake {
        let least = |a: Option<u64>, b: Option<u64>| match (a, b) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        Wake {
            at: least(self.at, other.at),
            events: least(self.events, other.events),
        }
    }

    /// The wake of what is due as `due` says: none where it is due now.
    pub(crate) fn of(due: Due) -> Wake {
        match due {
            Due::Now => Wake::default(),
            Due::At(at) => Wake {
                at: Some(at),
                events: None,
            },
            Due::After(events) => Wake {
                at: None,
                events: Some(events),
            },
        }
    }
}

/// `MTLStorageMode` of a block, as the buffers in it see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryClass {
    /// `MTLStorageModePrivate`: device-local memory with no host mapping.
    Private,
    /// `MTLStorageModeShared`: host-visible and host-cached memory, host-coherent too where the
    /// device has such a type ([`floor::MemoryTypes::shared`]), mapped for the block's life. On a
    /// discrete GPU it is system memory the GPU reads across its bus, as on a Mac with a discrete
    /// GPU. Where that type is not host-coherent, the runtime flushes what commands reach of it
    /// before each submission, and flushes and invalidates what they may write before the host
    /// sees their progress (the crate's README, "Shared memory's coherence"): a range the commands
    /// reach only through an address, with no binding or declaration naming it, is neither, nor
    /// are the consumer's own host reads and writes outside those points.
    Shared,
}

impl MemoryClass {
    const ALL: [MemoryClass; 2] = [MemoryClass::Private, MemoryClass::Shared];

    /// No Metal counterpart: the length of the allocations the device makes for the class ahead
    /// of need, 16 MiB of either class.
    ///
    /// A [`Device::take_block`](crate::Device::take_block) is a range of one of the class's
    /// allocations, the first with room; the block-maker thread makes another while none of the
    /// class's allocations of this length is wholly free. A take that no free range fits makes an
    /// allocation of this length, which later takes share, or of its own where it is longer, which
    /// only later takes of that length share.
    pub const fn block_len(self) -> u64 {
        ALLOCATION_LEN
    }

    /// The gauge of the bytes of the class's live allocations.
    fn allocation_gauge(self) -> Gauge {
        match self {
            MemoryClass::Private => Gauge::PrivateAllocationBytes,
            MemoryClass::Shared => Gauge::SharedAllocationBytes,
        }
    }

    /// The gauge of the class's idle bytes.
    fn idle_gauge(self) -> Gauge {
        match self {
            MemoryClass::Private => Gauge::PrivateIdleBytes,
            MemoryClass::Shared => Gauge::SharedIdleBytes,
        }
    }

    /// The gauge of the class's blocks taken and not given back.
    fn placed_gauge(self) -> Gauge {
        match self {
            MemoryClass::Private => Gauge::PrivatePlacedBytes,
            MemoryClass::Shared => Gauge::SharedPlacedBytes,
        }
    }

    /// The gauge of the class's live buffers' bytes.
    pub(crate) fn buffer_gauge(self) -> Gauge {
        match self {
            MemoryClass::Private => Gauge::PrivateBufferBytes,
            MemoryClass::Shared => Gauge::SharedBufferBytes,
        }
    }

    fn index(self) -> usize {
        match self {
            MemoryClass::Private => 0,
            MemoryClass::Shared => 1,
        }
    }
}

/// No Metal counterpart: a block's number. Numbers start at 1 and are never reused during the
/// device's life: each take is a new number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub(crate) u64);

impl BlockId {
    /// The number.
    pub fn get(self) -> u64 {
        self.0
    }
}

/// No Metal counterpart: an allocation's number, the `VkDeviceMemory` blocks are ranges of.
/// Numbers start at 1 and are never reused during the device's life.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AllocationId(u64);

impl AllocationId {
    /// The number.
    pub fn get(self) -> u64 {
        self.0
    }
}

/// No Metal counterpart: what [`Device::take_block_replayed`](crate::Device::take_block_replayed)
/// needs to take a block of the pool again at its device address on a later device, and
/// `Device::import_dma_bufs_replayed` (on Unix) to import dma-bufs again at an import's, read from
/// a block by [`Block::capture_info`](crate::Block::capture_info) on a device whose
/// [`Device::buffer_device_address_capture_replay`](crate::Device::buffer_device_address_capture_replay)
/// is true: Vulkan's capture of the block's allocation (`vkGetBufferOpaqueCaptureAddress` and
/// `vkGetDeviceMemoryOpaqueCaptureAddress`), and where the block lies in it. Metal has no way to
/// ask for a buffer's `gpuAddress` again in a later process.
///
/// Plain data, which the consumer keeps as it likes (across a process's end included) and builds
/// again field by field. The opaque addresses mean something only to a device of the same
/// physical device and driver as the one that captured them (Vulkan's
/// `bufferDeviceAddressCaptureReplay`); the crate's README, "Replaying a block's address", states
/// what a replay keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockCaptureInfo {
    /// The block's storage mode.
    pub class: MemoryClass,
    /// The length of the allocation the block is a range of; of an import of dma-bufs, their bytes
    /// together.
    pub alloc_len: u64,
    /// The offset of the block's first byte in that allocation
    /// ([`BlockInfo::offset`](crate::BlockInfo::offset)).
    pub offset: u64,
    /// The block's length ([`BlockInfo::len`](crate::BlockInfo::len)).
    pub len: u64,
    /// The device address of the block's first byte
    /// ([`BlockInfo::gpu_address`](crate::BlockInfo::gpu_address)), which the replayed block
    /// keeps.
    pub gpu_address: u64,
    /// `vkGetBufferOpaqueCaptureAddress` of the allocation's `VkBuffer`.
    pub opaque_buffer_address: u64,
    /// `vkGetDeviceMemoryOpaqueCaptureAddress` of the allocation's `VkDeviceMemory`; 0 for an
    /// import, whose memory has none (`VUID-VkMemoryAllocateInfo-opaqueCaptureAddress-03333`).
    pub opaque_memory_address: u64,
    /// The block is an import of dma-bufs, which `Device::import_dma_bufs_replayed` (on Unix)
    /// takes again; false for a block of the pool, which
    /// [`Device::take_block_replayed`](crate::Device::take_block_replayed) does.
    pub imported: bool,
}

/// Nearest Metal counterpart: the memory of a placement `MTLHeap`, which the consumer places
/// buffers in ([`Device::new_buffer`](crate::Device::new_buffer)); for an imported block
/// (`Device::import_dma_buf` on Unix,
/// [`Device::import_host_memory`](crate::Device::import_host_memory)), the memory of a no-copy
/// buffer (`newBufferWithBytesNoCopy:length:options:deallocator:`); for an exported block
/// ([`Device::new_exported_block`](crate::Device::new_exported_block)), none.
///
/// Plain data, which the block's handle ([`Block`](crate::Block)) derefs to: the block lives
/// until its last handle and its last buffer, command buffer or upload are gone, or until the
/// device is torn down. It is a range of one allocation, whose one `VkBuffer`, with every buffer
/// usage and a device address, spans it; an imported or exported block is the whole of an
/// allocation of its own. Only an exported block is exportable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct BlockInfo {
    /// The block's number.
    pub id: BlockId,
    /// Its storage mode.
    pub class: MemoryClass,
    /// The length asked for, rounded up to 64 KiB (to the device's `bufferImageGranularity`
    /// where that is larger); an imported block's, the length it was
    /// imported as.
    pub len: u64,
    /// The allocation it is a range of, which [`BlockMappings::map`] was told of before this
    /// block went out; an imported or exported block's own, of which no hook is told.
    pub allocation: AllocationId,
    /// The offset of its first byte in that allocation.
    pub offset: u64,
    /// `gpuAddress` of the block's first byte: its allocation's device address plus
    /// [`offset`](Self::offset); `None` for an exported block, an address of whose memory goes
    /// out only as [`Buffer::gpu_address`](crate::Buffer::gpu_address) of a buffer in it.
    pub gpu_address: Option<u64>,
    /// `contents` of the block's first byte: the host mapping of a Shared block, `None` for a
    /// Private one; for an imported block, the host memory imported, or `None` for a dma-buf,
    /// whose pages the consumer reaches through its own mappings.
    pub contents: Option<NonNull<u8>>,
    /// Whether its memory type is device-local. A Private block is, unless the device-local type
    /// was out of memory when its allocation was made and it went to the next type its buffer
    /// takes (counted in [`Gauges::spilled_bytes`](crate::Gauges::spilled_bytes)); a Shared
    /// block is where the device's Shared type is, and an imported one where the type imported
    /// into is.
    pub device_local: bool,
}

// SAFETY: plain data. `contents` is an address; reading or writing through it is the consumer's
// own unsafe code, under the contract of `BlockMappings`.
unsafe impl Send for BlockInfo {}
// SAFETY: as above.
unsafe impl Sync for BlockInfo {}

/// No Metal counterpart: an allocation of the pool, as [`BlockMappings::map`] is told of it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct AllocationInfo {
    /// The allocation's number, which the blocks of it carry
    /// ([`BlockInfo::allocation`](crate::BlockInfo::allocation)).
    pub id: AllocationId,
    /// The storage mode of its blocks.
    pub class: MemoryClass,
    /// Its length: 16 MiB ([`MemoryClass::block_len`]), or a take's own length where that is
    /// longer.
    pub len: u64,
    /// The device address of its first byte.
    pub gpu_address: u64,
    /// The host mapping of its first byte, which lives as long as the allocation, for a Shared
    /// allocation; `None` for a Private one, which has no host mapping.
    pub contents: Option<NonNull<u8>>,
    /// The host time its make began ([`host_time`](crate::host_time)).
    pub make_start: u64,
    /// The make's length in nanoseconds, from [`make_start`](Self::make_start) until the
    /// allocation was made, before [`BlockMappings::map`] is called.
    pub make_nanos: u64,
}

// SAFETY: plain data, as `BlockInfo`.
unsafe impl Send for AllocationInfo {}
// SAFETY: as above.
unsafe impl Sync for AllocationInfo {}

/// No Metal counterpart: the consumer's hooks around each allocation of the pool, for a consumer
/// that maps the allocations into a guest's address range itself.
///
/// The runtime calls [`map`](BlockMappings::map) once for every allocation of the pool it makes,
/// before any block of it goes out, and [`unmap`](BlockMappings::unmap) once for every allocation
/// `map` accepted, before the allocation is freed. The guest's range holds whole allocations,
/// their free ranges and the runtime's own staging blocks included; the consumer hands the guest
/// blocks alone. A block given back stays mapped with its allocation: a guest kernel that writes
/// a free range damages only its own later blocks' bytes. Imported and exported blocks are not
/// the pool's, and neither hook runs for them.
pub trait BlockMappings: Send + Sync {
    /// The allocation `allocation` describes was made. True once the consumer has mapped it; false
    /// where it has no place for it (no guest address): the runtime then frees the allocation and
    /// hands out none of its blocks, and a take that made it returns
    /// [`Limit::AllocationNotMapped`], counted in
    /// [`Metrics::allocation_map_refusals`](crate::Metrics::allocation_map_refusals).
    ///
    /// It runs where the allocation is made: on the block-maker thread for the allocations made
    /// ahead of need, on the thread in [`Device::new`](crate::Device::new) for each class's first,
    /// and on the consumer's thread inside a call whose take no free range fits:
    /// [`Device::take_block`](crate::Device::take_block), the calls that take a block of their
    /// own (a texture's place, a visible function table, an indirect command buffer, a dispatch
    /// whose kernel's private memory takes a new block of the device's arena), and
    /// [`Device::take_block_replayed`](crate::Device::take_block_replayed) where no allocation of
    /// the device holds the capture's address. Never under the
    /// pool's or the arena's lock. It makes no call into the runtime and drops no runtime handle,
    /// and it never waits for a lock that a thread inside a runtime call holds: that call may be
    /// waiting for the hook (a call that waits for a make of the block-maker thread, which runs the
    /// hooks between its makes, or the device's last drop), so such a wait never ends.
    /// `allocation` states when the make began and how long it took
    /// ([`AllocationInfo::make_start`], [`AllocationInfo::make_nanos`]).
    ///
    /// Where it panics, the runtime frees the allocation and the panic goes on: out of the
    /// consumer's call on a take's thread, or to the end of the block-maker thread, which then
    /// makes and frees nothing more. That end stops the pool as
    /// [`Device::quiesce`](crate::Device::quiesce) does: a take of the pool's memory is
    /// [`Error::Quiesced`] from then on, and no call waits for the ended thread.
    fn map(&self, allocation: &AllocationInfo) -> bool;

    /// Returns only once every mapping of `allocation` the consumer made is gone and none of its
    /// threads touches the allocation's memory. The memory stays mapped and valid until it
    /// returns, and is freed after.
    ///
    /// It runs once per allocation `map` accepted: before an idle allocation's free, on the
    /// block-maker thread, or on the consumer's thread inside a call that makes an allocation
    /// (the calls [`map`](Self::map) names) whose first `vkAllocateMemory` failed for want of
    /// memory, which frees the idle allocations itself ahead of its second, or inside
    /// [`Device::take_block_replayed`](crate::Device::take_block_replayed), which frees the idle
    /// allocations whose device addresses its own takes; in
    /// [`Device::quiesce`](crate::Device::quiesce), on the thread that calls it, for every
    /// allocation still mapped; or at teardown, on the thread that ends it, once the runtime's
    /// other threads are joined. Never under the pool's or the arena's lock. It makes no call into
    /// the runtime and drops no runtime handle, and, as [`map`](Self::map), it never waits for a
    /// lock that a thread inside a runtime call holds.
    ///
    /// Where it panics before an idle allocation's free, the runtime keeps the allocation, whose
    /// mappings may stand, and frees it at teardown with no second unmap, and the pool stops as a
    /// panic of [`map`](Self::map) on the block-maker thread stops it; the panic goes on, to the
    /// end of the block-maker thread, or out of the consumer's call on its thread.
    fn unmap(&self, allocation: AllocationId);
}

/// A block: a range of an allocation, its allocation's `VkBuffer`, and its mapping.
#[derive(Clone, Copy)]
pub(crate) struct Memory {
    pub(crate) id: BlockId,
    pub(crate) class: MemoryClass,
    pub(crate) len: u64,
    /// Its allocation, and its first byte's offset there.
    allocation: AllocationId,
    memory: vk::DeviceMemory,
    base: u64,
    /// The allocation's `VkBuffer`, which spans the allocation ([`range`](Self::range)).
    buffer: vk::Buffer,
    /// The device address of the block's first byte.
    pub(crate) address: u64,
    pub(crate) mapping: Option<Mapping>,
    /// Its memory type is device-local.
    device_local: bool,
    /// A Private block in another memory type than the Private one, which was out of memory.
    spilled: bool,
    /// An import's block ([`import`]) or an export's ([`export`]): an allocation of its own,
    /// which no pool holds and which is freed once the block is given back.
    pub(crate) own: Option<Own>,
}

/// What a block that is an allocation of its own is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Own {
    /// An import of memory the consumer brought ([`import`]): of `handle`, into the memory type
    /// `memory_type`, of `bytes`, its allocation size, which the block's length may be below
    /// (`crate::Device::import_dma_buf`, on Unix).
    Import {
        handle: crate::ImportHandle,
        memory_type: u32,
        bytes: u64,
        /// Of a dma-buf's import whose buffer is a sparse one, which its memory is bound into
        /// ([`bound_block`]), that buffer's; else why its address is not taken again.
        #[cfg(unix)]
        bound: Result<Bound, Unreplayable>,
    },
    /// A dedicated allocation the consumer shares by a handle of `handle`'s kind ([`export`],
    /// [`export_surface`]), of `bytes`, its allocation size.
    Export {
        handle: crate::ExportHandle,
        bytes: u64,
    },
    /// An exported surface's buffer ([`crate::Surface::buffer`]): on one more import of its
    /// dma-buf, an allocation of its own (`import`), or on the opaque handle's one allocation,
    /// which the block under it holds and frees ([`surface_view`]).
    Surface {
        /// Its memory is an import of its own, freed with it.
        import: bool,
        /// The other API's queue family, which its hand-overs name (`crate::handed`).
        family: u32,
    },
    /// An import over several dma-bufs ([`crate::Device::import_dma_bufs`]), of `bytes` together:
    /// its sparse buffer, which its chunks' imports are bound into. Its memory is its chunks', each
    /// a block of its own given back after it ([`sparse_block`]).
    #[cfg(unix)]
    Sparse { bytes: u64, bound: Bound },
    /// One dma-buf's import under such a buffer: memory and no buffer.
    #[cfg(unix)]
    Chunk,
}

/// A sparse buffer that dma-bufs' imports are bound into ([`crate::import::Sparse`]).
#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Bound {
    /// The value its bind signals on the binds' timeline.
    pub(crate) bind: u64,
    /// The bytes of the sparse address space its memory requirements name.
    pub(crate) space: u64,
    /// Its opaque capture address, where it was made for capture and replay.
    pub(crate) opaque: Option<u64>,
}

impl Memory {
    /// The allocation the block is a range of; an image bound in the block binds at
    /// [`base`](Self::base) plus its offset in the block.
    pub(crate) fn device_memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// The offset of the block's first byte in its allocation.
    pub(crate) fn base(&self) -> u64 {
        self.base
    }

    /// The `VkBuffer` that commands reach the block's byte `offset` through, and that byte's offset
    /// in it: the allocation's buffer, which spans the allocation, at the block's base plus
    /// `offset`.
    pub(crate) fn range(&self, offset: u64) -> (vk::Buffer, u64) {
        (self.buffer, self.base + offset)
    }

    /// Whether its memory type is device-local.
    pub(crate) fn device_local(&self) -> bool {
        self.device_local
    }

    /// Whether it is a Private block in another memory type than the Private one.
    pub(crate) fn spilled(&self) -> bool {
        self.spilled
    }

    /// Whether it is memory the consumer brought: one import, or several behind one buffer.
    pub(crate) fn imported(&self) -> bool {
        match self.own {
            Some(Own::Import { .. }) => true,
            #[cfg(unix)]
            Some(Own::Sparse { .. }) => true,
            _ => false,
        }
    }

    /// Whether it is a block of the pool, not an allocation of its own (an import, an export).
    pub(crate) fn pooled(&self) -> bool {
        self.own.is_none()
    }

    /// Whether it is a dedicated allocation the consumer shares with another API ([`export`],
    /// [`export_surface`]), Private and never mapped.
    pub(crate) fn exported(&self) -> bool {
        matches!(self.own, Some(Own::Export { .. }))
    }

    /// The bytes of its memory: an import's allocation size, which its length may be below, and
    /// every other block's length.
    pub(crate) fn bytes(&self) -> u64 {
        match self.own {
            Some(Own::Import { bytes, .. }) => bytes,
            #[cfg(unix)]
            Some(Own::Sparse { bytes, .. }) => bytes,
            _ => self.len,
        }
    }

    /// The sparse buffer it reaches its dma-bufs through, where it is such an import.
    #[cfg(unix)]
    fn sparse(&self) -> Option<Bound> {
        match self.own {
            Some(Own::Import { bound, .. }) => bound.ok(),
            Some(Own::Sparse { bound, .. }) => Some(bound),
            _ => None,
        }
    }

    /// The opaque capture address of an import's buffer, by which a later device imports at its
    /// device address (`crate::Device::import_dma_bufs_replayed`, on Unix); `None` for a block of
    /// the pool, whose allocation holds its own ([`Pool::take_replayed`]).
    ///
    /// Err: why the block's device address cannot be taken again.
    fn replayed_by(&self) -> Result<Option<u64>, Unreplayable> {
        match self.own {
            None => Ok(None),
            #[cfg(unix)]
            Some(Own::Import { bound, .. }) => {
                (bound?.opaque.map(Some)).ok_or(Unreplayable::Imported)
            }
            #[cfg(unix)]
            Some(Own::Sparse { bound, .. }) => {
                (bound.opaque.map(Some)).ok_or(Unreplayable::Imported)
            }
            #[cfg(not(unix))]
            Some(Own::Import { .. }) => Err(Unreplayable::Imported),
            Some(_) => Err(Unreplayable::Exported),
        }
    }

    /// Whether no host write reaches its bytes: a Private block of the pool, whose allocation
    /// the runtime never maps (it maps the Shared allocations alone) and whose memory no public
    /// call names ([`BlockInfo::contents`] and [`AllocationInfo::contents`] are `None` for it, as
    /// `Buffer::contents` is for a buffer in it, and [`crate::RawDevice`] holds no memory), or an
    /// exported block, Private and never mapped, whose other API's writes the consumer marks
    /// (`crate::Block::external_writes_done`). Not an import, whose memory the consumer brought
    /// and writes, nor a surface's buffer in place, whose other API's writes no call marks.
    pub(crate) fn host_unwritten(&self) -> bool {
        self.class == MemoryClass::Private && (self.own.is_none() || self.exported())
    }

    /// The other API's queue family, where another API shares the memory and each submission
    /// part that uses it hands it over (`crate::handed`): an exported block's, an exported
    /// surface's buffer's (a dma-buf's on its own import of the surface's dma-buf). `None` for
    /// every other block, an import of another API's memory among them.
    pub(crate) fn handed_family(&self) -> Option<u32> {
        match self.own {
            Some(Own::Export { handle, .. }) => Some(handle.family()),
            Some(Own::Surface { family, .. }) => Some(family),
            _ => None,
        }
    }

    pub(crate) fn info(&self) -> BlockInfo {
        BlockInfo {
            id: self.id,
            class: self.class,
            len: self.len,
            allocation: self.allocation,
            offset: self.base,
            gpu_address: (!self.exported()).then_some(self.address),
            contents: self.mapping.map(Mapping::get),
            device_local: self.device_local,
        }
    }
}

/// A host address in a Shared allocation's mapping, which lives as long as the allocation: its
/// first byte, a block's or a buffer's.
#[derive(Clone, Copy)]
pub(crate) struct Mapping(NonNull<u8>);

// SAFETY: an address. The runtime writes through it only while it owns the bytes: `new_buffer`
// zeroing the range of the buffer it makes.
unsafe impl Send for Mapping {}
// SAFETY: as above.
unsafe impl Sync for Mapping {}

impl Mapping {
    pub(crate) fn new(address: NonNull<u8>) -> Mapping {
        Mapping(address)
    }

    pub(crate) fn get(self) -> NonNull<u8> {
        self.0
    }

    /// The address `offset` bytes on.
    ///
    /// # Safety
    ///
    /// `self` is an allocation's or a block's first byte and `offset` is at most its length.
    pub(crate) unsafe fn at(self, offset: u64) -> NonNull<u8> {
        // SAFETY: the mapping spans the memory, and `offset` is inside it or one past its end;
        // memory that was mapped has a length that fits the address space.
        unsafe { self.0.add(offset as usize) }
    }
}

/// The consumer's release of an imported block's memory: Metal's deallocator, run once the
/// memory is freed.
pub(crate) type Release = Box<dyn FnOnce() + Send>;

/// A block that has been handed out. The consumer's hold on it, each buffer of it, and each
/// command buffer and upload that uses it until it retires are one reference each; the last one
/// dropped gives it back to the pool, or, for an import, to the block-maker thread to free.
pub(crate) struct Block {
    pub(crate) memory: Memory,
    core: Arc<Core>,
    /// An import's release, which runs once its memory is freed: behind a lock, as the block is
    /// shared between threads and the release is only `Send`.
    release: Mutex<Option<Release>>,
    /// Of host memory's import, the number of its making, by which its pages wait to go back
    /// ([`crate::settle::Settle`]); 0 for any other block, which waits for nothing.
    made: u64,
    /// The block whose allocation this block's buffer is bound in ([`surface_view`]): given back
    /// after this one, so the block-maker thread destroys the buffer before it frees the memory.
    _under: Option<Arc<Block>>,
    /// An import over several dma-bufs' chunks, in order (`sparse_block`, on Unix): given back
    /// after this one, so the block-maker thread destroys the sparse buffer before it frees any
    /// of their memory, the last of them holding the release.
    _chunks: Vec<Block>,
    /// Of an exported block: set once a public call hands out a device address of its memory
    /// ([`address_out`](Self::address_out)), which the textures over it read at each submission
    /// (`crate::over::PrivateOvers`). `None` for every other block, a block of the pool among
    /// them, whose handle states its address from the take ([`BlockInfo::gpu_address`]).
    pub(crate) addressed: Option<Arc<AtomicBool>>,
    /// A heap texture's image or a Managed buffer's device copy was placed in it: their writes
    /// change its bytes unseen by the copies over buffers, which track a write by the bytes of
    /// the buffer named (a heap texture's texels lie as the device lays them, and a write of a
    /// Managed buffer names its own block, not its device copy's). Never cleared. The textures
    /// over its buffers in images of their own take the Shared rules from then on
    /// (`crate::over::PrivateOvers`).
    pub(crate) unseen_writers: AtomicBool,
    /// Of an exported surface's buffer in place ([`crate::Surface::buffer`]): the surface's
    /// memory, which its planes alias and which a part hands over whole
    /// (`crate::handed::Aliases`). `None` for every other block.
    pub(crate) aliases: Option<Arc<crate::handed::Aliases>>,
    /// Of a dma-buf's one import (`crate::Device::import_dma_buf`) on a device that may lay a
    /// texture over it as an explicit `DRM_FORMAT_MOD_LINEAR` image (the foreign queue family and
    /// the modifier extension): a duplicate of the dma-buf's fd, the block's own, from which each
    /// such texture's own import of the dma-buf is made (`crate::texture`'s `Bind::InPlace`).
    /// Closed with the block, once the consumer's hold, its buffers and the textures over them
    /// are gone. `None` for every other block.
    #[cfg(unix)]
    pub(crate) dma_buf: Option<std::os::fd::OwnedFd>,
}

impl Block {
    pub(crate) fn new(memory: Memory, core: Arc<Core>) -> Block {
        note(&core, &memory);
        Block {
            addressed: memory.exported().then(Arc::default),
            unseen_writers: AtomicBool::new(false),
            memory,
            core,
            release: Mutex::new(None),
            made: 0,
            _under: None,
            _chunks: Vec::new(),
            aliases: None,
            #[cfg(unix)]
            dma_buf: None,
        }
    }

    /// A public call handed out a device address of the block's memory, where a shader may write
    /// through it outside every bound slot: an exported block is marked, and counted at the first
    /// (`Metrics::exported_blocks_addressed`).
    pub(crate) fn address_out(&self) {
        let marked =
            (self.addressed.as_ref()).is_some_and(|flag| !flag.swap(true, Ordering::Relaxed));
        if marked {
            self.core.counters.count(Metric::ExportedBlocksAddressed);
        }
    }

    /// An import's block ([`import`]), whose `release` runs once its memory is freed.
    pub(crate) fn imported(memory: Memory, core: Arc<Core>, release: Option<Release>) -> Block {
        note(&core, &memory);
        let made = match memory.own {
            Some(Own::Import {
                handle: crate::ImportHandle::HostMemory,
                ..
            }) => core.settle.made(),
            _ => 0,
        };
        Block {
            memory,
            core,
            release: Mutex::new(release),
            made,
            _under: None,
            _chunks: Vec::new(),
            addressed: None,
            unseen_writers: AtomicBool::new(false),
            aliases: None,
            #[cfg(unix)]
            dma_buf: None,
        }
    }

    /// This dma-buf import's block, holding `fd`, a duplicate of the dma-buf's fd
    /// ([`dma_buf`](Self::dma_buf)).
    #[cfg(unix)]
    pub(crate) fn holding_dma_buf(mut self, fd: Option<std::os::fd::OwnedFd>) -> Block {
        self.dma_buf = fd;
        self
    }

    /// A surface's buffer on the allocation `under` holds ([`surface_view`]).
    fn over(memory: Memory, core: Arc<Core>, under: Arc<Block>) -> Block {
        note(&core, &memory);
        Block {
            memory,
            core,
            release: Mutex::new(None),
            made: 0,
            _under: Some(under),
            _chunks: Vec::new(),
            addressed: None,
            unseen_writers: AtomicBool::new(false),
            aliases: None,
            #[cfg(unix)]
            dma_buf: None,
        }
    }
}

/// Notes an imported or exported block's allocation of its own, or an exported surface's buffer,
/// among the device's ranges a shader reaches by device address (`crate::fault::Spans`), until
/// [`free_own`] frees it. A block of the pool, whose allocation is noted, and a chunk under an
/// import over several dma-bufs, which has no buffer, are not.
fn note(core: &Core, memory: &Memory) {
    let kind = match memory.own {
        None => return,
        Some(Own::Import { .. }) => RangeKind::Import,
        Some(Own::Export { .. }) => RangeKind::Export(memory.id),
        Some(Own::Surface { .. }) => RangeKind::Surface,
        #[cfg(unix)]
        Some(Own::Sparse { .. }) => RangeKind::Sparse,
        #[cfg(unix)]
        Some(Own::Chunk) => return,
    };
    (core.spans).made(memory.buffer, memory.address, memory.len, kind);
}

/// An imported or exported block given back, for the block-maker thread to free.
struct Given {
    memory: Memory,
    /// An import's, which runs once the memory is freed.
    release: Option<Release>,
    /// The number of the making it waits to see settled ([`crate::settle::Settle`]), else 0.
    made: u64,
}

impl Drop for Block {
    fn drop(&mut self) {
        if self.memory.own.is_some() {
            let release = (self.release.get_mut())
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            let (settle, len) = (&self.core.settle, self.memory.len);
            // Settled already, it waits for nothing.
            let held = self.made != 0 && settle.hold(&self.core, self.made, len);
            self.core.pool.give_back_own(Given {
                memory: self.memory,
                release,
                made: if held { self.made } else { 0 },
            });
        } else {
            self.core.pool.give_back(self.memory);
        }
    }
}

/// The opaque capture addresses of an allocation: `vkGetBufferOpaqueCaptureAddress` of its buffer
/// and `vkGetDeviceMemoryOpaqueCaptureAddress` of its memory.
#[derive(Clone, Copy, Default)]
struct Opaque {
    buffer: u64,
    memory: u64,
}

/// One `VkDeviceMemory` of a class, the `VkBuffer` that spans it, and the ranges of it no block
/// holds.
struct Allocation {
    id: AllocationId,
    class: MemoryClass,
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    /// The device address of its first byte.
    address: u64,
    /// Its opaque capture addresses, on a device with capture and replay
    /// ([`Core::capture_replay`]); zeros on any other.
    opaque: Opaque,
    len: u64,
    mapping: Option<Mapping>,
    device_local: bool,
    spilled: bool,
    /// Bytes no block holds.
    free: Ranges,
    /// Its blocks handed out and not yet given back to the pool.
    live: usize,
    /// Their bytes.
    placed: u64,
    /// Its block out is a texture block ([`crate::places`]), which fills its allocation: a whole
    /// unit, or a long allocation of its own length. False once it is idle.
    texture: bool,
    /// When it became idle ([`Pool::stamp`]): when it was made, or when its last live block came
    /// back. The oldest idle allocation is freed first.
    idle_since: Stamp,
    /// What its free waits for, noted when it became idle.
    wait: Wait,
    /// The host time its make began and the make's length in nanoseconds
    /// ([`AllocationInfo::make_start`]).
    made: (u64, u64),
    /// A spilled allocation whose last block came back: no take lands in it, its bytes are not
    /// the class's free bytes, and the idle rule frees it next, so the next allocation tries
    /// device-local memory again.
    retiring: bool,
    /// A long allocation, longer than [`ALLOCATION_LEN`], that holds a block of a take after the
    /// one it was made for, until it is idle again
    /// ([`Gauges::shared_long_reused_bytes`](crate::Gauges::shared_long_reused_bytes)).
    reused: bool,
    /// Made by the block-maker thread while its class held no wholly free unit ([`run`]), and no
    /// take has landed in it yet: the first take that does is counted at its site
    /// ([`SiteAllocations::takes_ahead`](crate::SiteAllocations::takes_ahead)).
    ahead: bool,
}

impl Allocation {
    /// Whether it is a unit allocation, of [`ALLOCATION_LEN`], which any take that fits shares,
    /// where a long one, made for a take longer than the unit, serves only a take of its own
    /// length.
    fn unit(&self) -> bool {
        self.len <= ALLOCATION_LEN
    }

    /// Whether a take of `len` bytes may land in it: a unit allocation for any take, a long one
    /// for a take of exactly its length.
    fn serves(&self, len: u64) -> bool {
        !self.retiring && (self.unit() || self.len == len)
    }
}

/// What one allocation adds to its class's gauges ([`Pool::settle`]): its bytes where it is idle;
/// one where it holds a block; its bytes where it is a long allocation a later take reused; where
/// it holds a block and no texture block, its bytes, its blocks' bytes, and its bytes and one
/// where those blocks fill less than a sixteenth of it ([`SPARSE`]); and where it is a unit that
/// holds a block, one, and its blocks' bytes but a texture block's. Each change to an allocation
/// moves its class's sum by the difference ([`State::shares`]), so a gauge is set with no walk of
/// the allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Share {
    idle: u64,
    in_use: u64,
    reused: u64,
    held: u64,
    placed: u64,
    sparse_bytes: u64,
    sparse: u64,
    units: u64,
    unit_bytes: u64,
}

impl Share {
    /// What `allocation` adds.
    fn of(allocation: &Allocation) -> Share {
        let live = allocation.live > 0;
        let consumer = live && !allocation.texture;
        let sparse = consumer && allocation.placed < allocation.len / SPARSE;
        let unit = live && allocation.unit();
        let bytes = |counted: bool, bytes: u64| if counted { bytes } else { 0 };
        Share {
            idle: bytes(!live, allocation.len),
            in_use: u64::from(live),
            reused: bytes(allocation.reused, allocation.len),
            held: bytes(consumer, allocation.len),
            placed: bytes(consumer, allocation.placed),
            sparse_bytes: bytes(sparse, allocation.len),
            sparse: u64::from(sparse),
            units: u64::from(unit),
            unit_bytes: bytes(unit && !allocation.texture, allocation.placed),
        }
    }

    /// The sum `self` with `out` taken out of it and `in_` put in.
    fn moved(self, out: Share, in_: Share) -> Share {
        let field = |sum: u64, out: u64, in_: u64| sum - out + in_;
        Share {
            idle: field(self.idle, out.idle, in_.idle),
            in_use: field(self.in_use, out.in_use, in_.in_use),
            reused: field(self.reused, out.reused, in_.reused),
            held: field(self.held, out.held, in_.held),
            placed: field(self.placed, out.placed, in_.placed),
            sparse_bytes: field(self.sparse_bytes, out.sparse_bytes, in_.sparse_bytes),
            sparse: field(self.sparse, out.sparse, in_.sparse),
            units: field(self.units, out.units, in_.units),
            unit_bytes: field(self.unit_bytes, out.unit_bytes, in_.unit_bytes),
        }
    }
}

/// The pool: every allocation of each class, and the ranges of each that no block holds.
///
/// A take is the first free range of the class's allocations that fits it, in the order the
/// allocations were made; a long allocation serves only takes of its own length. Where none fits,
/// the take makes an allocation itself, of [`ALLOCATION_LEN`] or of its own length where that is
/// longer. A block given back is a free range of its allocation at once. The block-maker thread
/// ([`run`]) makes an allocation of a class while the class holds no wholly free unit
/// ([`State::whole`]); a take never waits for it.
///
/// While the device is in use, the idle rule never frees the class's reserve, its last idle unit
/// allocation in the order they were made, so it does not free what the block-maker thread would
/// make again. A long allocation is never kept so.
///
/// The idle rule runs on the block-maker thread as a block is taken or given back, when the oldest
/// idle allocation reaches [`IDLE_AGE_NANOS`], and when the device's events reach
/// [`IDLE_EVENTS`] past it: it frees each idle allocation that both have passed ([`idle_due`]),
/// one at a time, once the work committed before it went idle completed ([`Wait`]); so wait the
/// frees of imported and exported blocks, and the objects released under work in flight
/// ([`Pool::release`]). Once the device is quiet ([`QUIET_NANOS`]) it frees every idle allocation
/// but the reserve of a class that holds a block, and makes none ahead until the next event. An
/// allocation that failed for want of memory, a take's on the consumer's thread or the thread's
/// own, frees every idle allocation it weighs at once, whatever its age, on its own thread ahead of
/// its retry ([`allocate_spilling`]); a submission or a recording that failed so asks the
/// thread to ([`Pool::free_idle_now`]).
pub(crate) struct Pool {
    state: Mutex<State>,
    /// Signalled whenever the state changes, for the block-maker thread and for takers waiting
    /// on it.
    changed: Condvar,
    /// The command buffers committed and not yet retired.
    in_flight: AtomicU64,
    /// The device's events counted so far ([`event`](Self::event)): the idle rule's count
    /// ([`IDLE_EVENTS`]).
    events: AtomicU64,
    /// The count of events at which the block-maker thread, asleep, has idle work due
    /// ([`Wake::events`]): the event that reaches it wakes the thread. `u64::MAX` for none.
    due_events: AtomicU64,
    /// The block-maker thread found the device quiet and gave back what it kept ([`QUIET_NANOS`]):
    /// it makes nothing ahead of need until the next event, which clears this and wakes it.
    quiet: AtomicBool,
    /// When the last command buffer in flight ended ([`ended`](Self::ended)), on the idle rule's
    /// clock ([`clock`](Self::clock)): the quiet time runs from it, or from the last event, the
    /// later.
    last_end: AtomicU64,
    /// The latest time of the device's events ([`event`](Self::event)), each the time its caller
    /// read, on the idle rule's clock ([`clock`](Self::clock)): the quiet time runs from it, or
    /// from the last command buffer's end, the later, however late the block-maker thread first
    /// looks. Each event raises it before it adds to the count, so a pass that reads a count reads
    /// a time no older than its events'.
    last_event: AtomicU64,
    /// The place in the commit order of the last command buffer committed that may reach past
    /// what it keeps (`crate::command::Unbound`), which memory given back notes, and those not yet
    /// retired.
    unbound_commits: AtomicU64,
    unbound_in_flight: AtomicU64,
    /// The frees of the pool's ended so far, on any thread, whose `vkFreeMemory` returned
    /// ([`Freeing`]), counted under the pool's lock as each ends: an allocation reads it before its
    /// first call, and makes its second where it rose ([`allocate_spilling`]).
    frees_done: AtomicU64,
    /// For the device tests: the completion thread's rounds of retirements
    /// ([`retired`](Self::retired)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    rounds: AtomicU64,
    /// Whether the block-maker thread waits for a round of retirements to free
    /// ([`retired`](Self::retired)).
    awaiting: AtomicBool,
    mappings: Option<Arc<dyn BlockMappings>>,
    /// The device's counters: the idle bytes, the allocations made and the long reuses.
    counters: Counters,
    /// A block's length and its first byte's offset are multiples of this: [`GRANULE`], or the
    /// device's `bufferImageGranularity` where that is larger.
    granule: u64,
    /// The alignment of a buffer of the pool's usage, which Vulkan holds the same for every such
    /// buffer.
    alignment: u64,
    /// For the device tests: each idle allocation the block-maker thread freed, as when it became
    /// idle, when its free began and when it ended, in nanoseconds of
    /// [`host_time`](crate::host_time).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    frees: Mutex<Vec<(u64, u64, u64)>>,
    /// For the device tests: where nonzero, the host time the idle clock is held at
    /// ([`hold_idle_clock`](Self::hold_idle_clock)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    held_clock: AtomicU64,
    /// For the device tests: whether that hold is the one from the pool's making
    /// ([`hold_idle_clock_from_making`](Self::hold_idle_clock_from_making)), which the test's own
    /// takes over.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    held_from_making: AtomicBool,
    /// For the device tests: the gate a step of the idle rule meets once with the pool's lock
    /// dropped ([`gate_window`](Self::gate_window)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    window: Mutex<Option<WindowGate>>,
    /// Gate between a take’s first miss and its allocation reservation.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    miss: Mutex<Option<WindowGate>>,
    /// For the device tests: the gate an allocation whose first call failed for want of memory
    /// meets once before its own pass ([`gate_failed`](Self::gate_failed)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    failed: Mutex<Option<WindowGate>>,
    /// For the device tests: the gate the give-back of one block meets once, before it takes the
    /// pool's lock ([`gate_give_back`](Self::gate_give_back)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    give_back_gate: Mutex<Option<(BlockId, WindowGate)>>,
    /// For the device tests: the gate a release's mark meets once between its two reads
    /// ([`gate_mark`](Self::gate_mark)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    mark_gate: Mutex<Option<WindowGate>>,
    /// For the device tests: the gate the block-maker thread meets once with the oldest release
    /// waiting taken out and the pool's lock dropped ([`gate_held`](Self::gate_held)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    held_gate: Mutex<Option<WindowGate>>,
    /// For the device tests: the gates a release of each kind meets once as it begins
    /// ([`gate_release`](Self::gate_release)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    release_gates: Mutex<Vec<ReleaseGate>>,
}

/// For the device tests: a gate in a window of the pool's, where a step of the idle rule
/// ([`idle_step`]) has dropped the pool's lock to learn whether an allocation's wait is over,
/// where an allocation's first call failed ([`allocate_spilling`]), where a block's give-back
/// has not yet taken the pool's lock ([`Pool::give_back`]), between a mark's two reads
/// ([`Pool::mark`]), where the block-maker thread has the oldest release waiting out of its queue
/// ([`ripe`]), or where a release begins ([`Pool::release_marked`]): the thread there sends on the
/// first as it arrives, then waits on the second until the test sends or drops its end.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) type WindowGate = (std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>);

/// For the device tests: a gate a release meets as it begins, for the objects the function holds
/// true for ([`Pool::gate_release`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
type ReleaseGate = (fn(&Free) -> bool, WindowGate);

/// For the device tests: meets the gate in `slot`, where one is set, and takes it away.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
fn meet(slot: &Mutex<Option<WindowGate>>) {
    let gate = lock(slot).take();
    if let Some((arrived, go)) = gate {
        let _ = arrived.send(());
        let _ = go.recv();
    }
}

/// For the device tests: the idle clock held ([`Pool::hold_idle_clock`]) until this drops, which
/// lets it go on with the host's, the quiet time starting again from then, and wakes the
/// block-maker thread to weigh what reached the idle age meanwhile.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) struct IdleClockHold<'a>(&'a Pool);

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl IdleClockHold<'_> {
    /// The time the idle clock is held at.
    pub(crate) fn at(&self) -> u64 {
        self.0.held_clock.load(Ordering::SeqCst)
    }

    /// Moves the held clock on by `nanos`, then has the block-maker thread finish a pass at the
    /// time it is held at then ([`Pool::await_pass`]).
    pub(crate) fn advance(&self, nanos: u64) {
        self.0.held_clock.fetch_add(nanos, Ordering::SeqCst);
        self.0.await_pass();
    }
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl Drop for IdleClockHold<'_> {
    fn drop(&mut self) {
        // The quiet time runs from now on the host's clock, not from the held time: set under
        // the pool's lock before the clock goes on, so no pass reads the one without the other.
        let state = self.0.lock();
        (self.0.last_event).store(crate::host_time(), Ordering::SeqCst);
        self.0.held_clock.store(0, Ordering::SeqCst);
        drop(state);
        self.0.nudge();
    }
}

/// For the device tests: the block-maker thread's makes ahead of need held
/// ([`Pool::hold_ahead`]) until this drops, which lets them go on and wakes the thread to make
/// what a class wanted meanwhile.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) struct AheadHold<'a>(&'a Pool);

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl Drop for AheadHold<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.ahead_held = false;
        self.0.wake(&mut state);
    }
}

/// What the block-maker thread makes for the device's other parts besides the pool's
/// allocations: the runtime's fixed-size internals, off every caller's thread. The device's making
/// asks it for the zero source and the parameter ring's first block, its first work once it
/// starts, and the ring asks it for each later block ([`crate::ring`]). A call that needs one
/// while it is asked waits for its make ([`Pool::await_made`]), counted in
/// [`Metrics::maker_waits`](crate::Metrics::maker_waits); where the make failed, or the thread had
/// stopped, the call makes it on its own thread with the same function, counted at its [`Site`].
/// The staging regions are made by the copies that need them ([`crate::staging`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Internal {
    /// The zero source of the fills' and new textures' copies ([`crate::fill::Filler`]).
    ZeroSource,
    /// The parameter ring's next block ([`crate::ring`]).
    RingBlock,
}

/// The number of [`Internal`]s.
const INTERNALS: usize = 2;

impl Internal {
    /// Every internal, in the order the block-maker thread makes those asked.
    const ALL: [Internal; INTERNALS] = [Internal::ZeroSource, Internal::RingBlock];

    fn index(self) -> usize {
        self as usize
    }
}

/// For the device tests: what the block-maker thread does with the internals asked of it
/// ([`DeviceOptions::maker`](crate::DeviceOptions)).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[derive(Clone, Default)]
pub(crate) enum MakerTest {
    /// Makes them.
    #[default]
    Make,
    /// Meets the test at the barrier twice before its first work, once parked and once released;
    /// then makes them.
    Park(Arc<std::sync::Barrier>),
    /// Every make of an internal fails, before the driver is called, so the calls that need them
    /// make them.
    Fail,
}

/// What the idle rule asks of a class.
enum Rule {
    /// No idle allocation that the rule weighs.
    Keep,
    /// Idle allocations none of which is due: the oldest is due at this wake ([`idle_due`]).
    KeepUntil(Wake),
    /// The allocation to free next, and why: a retiring one, else the oldest idle one that is due.
    Free(vk::DeviceMemory, Cause),
}

/// Why an idle allocation was freed
/// ([`Metrics::idle_frees_by_cause`](crate::Metrics::idle_frees_by_cause)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cause {
    /// Passed over: both the idle age and the idle events passed ([`idle_due`]).
    PassedOver,
    /// The device was quiet ([`QUIET_NANOS`]).
    Quiet,
    /// A call short of memory ([`Pass::Short`]), or a replay short of the device addresses the
    /// allocation held ([`Pool::take_replayed`]).
    Short,
    /// A spilled allocation emptied, freed at once so the next allocation tries device-local
    /// memory again.
    Spilled,
    /// The class's idle long allocations held more than [`IDLE_LONG_BYTES`]: the oldest of them
    /// but the newest, whatever its age.
    OverBound,
}

/// Memory of its own that an object of another thread held, given back for the block-maker thread
/// to free in the form of every free it makes ([`free`]), its gauges falling after the free.
pub(crate) enum Loose {
    /// A texture's or a shadow's image-dedicated allocation (`crate::texture::Backing::Own`) of
    /// `bytes`, `spilled` of them in a spill type.
    Texture {
        memory: vk::DeviceMemory,
        bytes: u64,
        spilled: u64,
    },
    /// A surface plane's import (`crate::texture::Backing::Import`) of `bytes`.
    SurfaceImport {
        memory: vk::DeviceMemory,
        bytes: u64,
    },
    /// A texture's own import of the dma-buf its buffer lies in
    /// (`crate::texture::Backing::OverImport`), whose pages the dma-buf's import counts.
    OverImport { memory: vk::DeviceMemory },
    /// An idle preprocess region of `bytes`, its buffer and memory (`crate::indirect::Region`).
    Preprocess {
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        bytes: u64,
    },
    /// A parameter ring block of `bytes`, its buffer and memory: an idle one of the ring
    /// (`crate::ring::Ring::due`), or a long write's own after its command buffer
    /// (`crate::ring::Writes`).
    RingBlock {
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        bytes: u64,
    },
}

impl Loose {
    /// Its memory's bytes, which count in
    /// [`Gauges::unfreed_bytes`](crate::Gauges::unfreed_bytes) from its give-back to its free.
    fn bytes(&self) -> u64 {
        match self {
            Loose::Texture { bytes, .. }
            | Loose::SurfaceImport { bytes, .. }
            | Loose::Preprocess { bytes, .. }
            | Loose::RingBlock { bytes, .. } => *bytes,
            // Its pages are the dma-buf import's, counted there.
            Loose::OverImport { .. } => 0,
        }
    }
}

/// What the block-maker thread is doing ([`run`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Maker {
    /// Not in its first pass yet, or ended: it makes nothing a take can wait for.
    Away,
    /// A pass over its work, the lock let go of for its looks at what waits, or for a free
    /// ([`State::freeing`]) or an internal's make ([`State::making`]).
    Passing,
    /// A unit of the class ahead of need ([`ahead`]), off the lock.
    Making(MemoryClass),
    /// Its sleep, begun at this count of [`State::wakes`]: a higher count is a wake it has not
    /// looked at yet.
    Asleep(u64),
}

struct State {
    /// Per class, its allocations in the order they were made.
    allocations: [Vec<Allocation>; 2],
    /// Imported and exported blocks given back, with the imports' releases, for the block-maker
    /// thread to free, each with its [`Wait`].
    owned: VecDeque<(Given, Wait)>,
    /// Memory of its own other threads' objects held, given back for the block-maker thread to
    /// free.
    loose: VecDeque<Loose>,
    /// Objects and indices released while work was in flight, each with its [`Wait`] and the
    /// place in the commit order its mark was noted at ([`Mark`]), in the order of those, for the
    /// block-maker thread to hand to the reaper ([`Pool::release`]).
    held: VecDeque<((Free, u64), Wait)>,
    /// The block-maker has the last entry of [`held`](Self::held) out of the queue. Until it
    /// restores the entry or hands it on, a later release must still queue behind it.
    handing_off_release: bool,
    /// Per class, the block-maker thread could not make the last allocation it tried. It tries
    /// again after the class's next take or give-back.
    failed: [bool; 2],
    /// Per class, the host charge ([`Gauges::host_bytes`](crate::Gauges::host_bytes)) at which
    /// the consumer's limit refused the last allocation the block-maker thread tried
    /// ([`Limit::HostMemory`]). It tries again once the charge is below it, or after the class's
    /// next take or give-back. The class is not marked failed for it.
    limited: [Option<u64>; 2],
    /// Per class, the idle allocations of it freed last ([`Freed`]).
    freed: [Freed; 2],
    /// The frees of the pool's in flight, on any thread ([`Freeing`]), by number, and the next
    /// number: an allocation that failed for want of memory waits for those in flight before its
    /// retry ([`Pool::await_frees`]). At most one a thread.
    freeing: Vec<u64>,
    free_next: u64,
    /// The asks to free every idle allocation now ([`Pool::free_idle_now`]), and those the
    /// block-maker thread answered: a pass of it that began after the ask freed what the idle
    /// rule weighs and each idle preprocess region and ring block, whatever its age.
    free_asked: u64,
    free_answered: u64,
    /// The internals asked of the block-maker thread and not yet taken up, by [`Internal::index`]:
    /// the zero source and the ring's first block from the device's making, and each later ring
    /// block a take asks for.
    asked: [bool; INTERNALS],
    /// The internal the block-maker thread took up and is making ([`run`]).
    making: Option<Internal>,
    /// The replays ([`Pool::take_replayed`]) past their first look for their allocation: the
    /// block-maker thread makes no allocation ahead of need while one runs ([`Replaying`]).
    replays: usize,
    /// The device's events counted ([`Pool::event`]) as the last replay began: while no event
    /// follows, more replays may, so the block-maker thread makes nothing with a device address
    /// ([`replaying`](Self::replaying)).
    replayed_at: Option<u64>,
    /// What the block-maker thread is doing, for a take that no free range fits
    /// ([`Pool::await_unit`]) and for a replay, which waits for a make ahead of need to end.
    maker: Maker,
    /// Per class, the takes waiting for the block-maker thread's unit ([`Pool::await_unit`]),
    /// which it makes before its other work.
    awaited: [usize; 2],
    stop: bool,
    /// The wakes given the block-maker thread, each counted under the lock as it is given
    /// ([`Pool::wake`]): a pass reads the count as it begins, and one that finds it moved as it
    /// would sleep passes again, for a wake given while the pass had the lock dropped met no
    /// thread waiting.
    wakes: u64,
    next_id: u64,
    next_allocation: u64,
    /// The allocations [`BlockMappings::map`] accepted whose unmap has not run.
    mapped: HashSet<AllocationId>,
    /// The unmap hook has run for every allocation mapped ([`Pool::unmap_all`]); no hook runs
    /// again.
    unmapped: bool,
    /// Per class, the sum of its allocations' shares ([`Share`]), moved by each change to one
    /// ([`push`](Self::push), [`fit`](Self::fit), [`take_out`](Self::take_out),
    /// [`Pool::give_back`]).
    shares: [Share; 2],
    /// Per class, the idle allocations' bytes the class's gauge shows.
    idle_bytes: [u64; 2],
    /// Of [`held`](Self::held) and [`owned`](Self::owned), in that order, the entries waiting
    /// behind a command buffer committed and not yet submitted as the block-maker thread last
    /// looked ([`ripe`]), which
    /// [`Gauges::releases_behind_unsubmitted`](crate::Gauges::releases_behind_unsubmitted) sums.
    behind: [u64; 2],
    /// The bytes of the consumer's blocks in the Private units, the pool's share of
    /// [`Gauges::private_unit_used_bytes`](crate::Gauges::private_unit_used_bytes).
    unit_take_bytes: u64,
    /// For the device tests: the blocks given back.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    returned: HashSet<BlockId>,
    /// For the device tests: the calls in [`Pool::await_made`] waiting for an internal.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    waiting: usize,
    /// For the device tests: the makes ahead of need are held ([`Pool::hold_ahead`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    ahead_held: bool,
    /// For the device tests: the calls in [`Pool::await_frees`] waiting for a free in flight to
    /// end ([`Pool::free_waiters`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    free_waiters: usize,
    /// For the device tests: the passes of the block-maker thread asked ([`Pool::await_pass`]),
    /// and those it answered, each once a pass begun after its ask found nothing more to do.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    passes_asked: u64,
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    passes_answered: u64,
    /// For the device tests: the passes the block-maker thread began ([`Pool::passes_begun`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    passes_begun: u64,
}

thread_local! {
    /// Where this thread makes memory ahead of need, its device's submit calls: on the block-maker
    /// thread ([`run`]), its internals among what it makes, and in the device's making while it
    /// makes the first allocations ([`stock`]); and on any thread for the frees of an allocation's
    /// own pass ([`free_idle_inline`], [`Paced`]). Each of its allocations and frees waits out the
    /// submit calls its previous one met ([`maker_call`]), and its allocations' times count apart
    /// from the consumer's.
    static MAKER: RefCell<Option<Arc<SubmitCalls>>> = const { RefCell::new(None) };
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
thread_local! {
    /// For the device tests: this thread is a device's block-maker thread ([`run`]).
    static BLOCK_MAKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// For the device tests: whether this thread is a device's block-maker thread ([`run`]), whose
/// frees `SubmitCalls::hold_frees` holds.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn on_block_maker() -> bool {
    BLOCK_MAKER.get()
}

/// The frees of an allocation's own pass ([`free_idle_inline`]) on a thread that does not make
/// memory ahead of need, made as the block-maker thread makes its own until this drops: each
/// `vkFreeMemory` starts once the submit calls inside the driver as the previous such memory call
/// returned have returned ([`free`], `SubmitCalls::free`). On a thread that makes memory ahead
/// of need it changes nothing.
struct Paced(bool);

impl Paced {
    fn here(core: &Core) -> Paced {
        let set = !on_maker();
        if set {
            make_ahead_here(Some(Arc::clone(&core.submit_calls)));
        }
        Paced(set)
    }
}

impl Drop for Paced {
    fn drop(&mut self) {
        if self.0 {
            make_ahead_here(None);
        }
    }
}

/// Makes this thread one that makes memory ahead of need for the device whose submit calls are
/// `calls` ([`MAKER`]); `None` makes it one that does not.
pub(crate) fn make_ahead_here(calls: Option<Arc<SubmitCalls>>) {
    MAKER.set(calls);
}

/// Whether this thread makes memory ahead of need ([`MAKER`]).
fn on_maker() -> bool {
    MAKER.with_borrow(Option::is_some)
}

/// `call`, one `vkAllocateMemory`: on a thread that makes memory ahead of need, it starts once
/// every submit call of its device that was inside the driver as the thread's previous memory call
/// returned has returned, and the submit calls inside the driver as it returns are the ones the
/// thread's next memory call waits out ([`SubmitCalls::call`]). So a driver that holds a submit
/// through memory calls made back to back holds it through one of them alone. On every other
/// thread it is the call alone.
pub(crate) fn maker_call<R>(call: impl FnOnce() -> R) -> R {
    MAKER.with_borrow(|maker| match maker {
        Some(calls) => calls.call(call),
        None => call(),
    })
}

/// `vkFreeMemory` of `memory`, the form of every free the block-maker thread makes: there, as
/// [`maker_call`], and marked for the submissions made during it ([`SubmitCalls::freeing`]).
///
/// # Safety
///
/// As `vkFreeMemory`: `memory` is `device`'s, and nothing uses it.
pub(crate) unsafe fn free(device: &ash::Device, memory: vk::DeviceMemory) {
    MAKER.with_borrow(|maker| match maker {
        // SAFETY: the caller's.
        Some(calls) => calls.free(|| unsafe { device.free_memory(memory, None) }),
        // SAFETY: the caller's.
        None => unsafe { device.free_memory(memory, None) },
    });
}

/// A free range a take reserved ([`State::fit`]): the range, when its allocation became idle where
/// it was, whether that is a long allocation, and whether the take is the first to land in a unit
/// made ahead of need.
type Fit = (Carve, Option<Stamp>, bool, bool);

/// Reserved under the pool lock, immediately before a foreground make.
struct Make {
    block: BlockId,
    allocation: AllocationId,
    started: u64,
}

/// What a block is: a range of an allocation.
#[derive(Clone, Copy)]
struct Carve {
    allocation: AllocationId,
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    /// The device address of the range's first byte.
    address: u64,
    base: u64,
    mapping: Option<Mapping>,
    device_local: bool,
    spilled: bool,
}

impl Carve {
    /// Block `id` of `class` and `len` bytes, the range.
    fn block(self, id: BlockId, class: MemoryClass, len: u64) -> Memory {
        Memory {
            id,
            class,
            len,
            allocation: self.allocation,
            memory: self.memory,
            base: self.base,
            buffer: self.buffer,
            address: self.address,
            mapping: self.mapping,
            device_local: self.device_local,
            spilled: self.spilled,
            own: None,
        }
    }
}

impl Pool {
    /// The alignment of a buffer of the pool's usage, which Vulkan's memory requirements gave at
    /// the device's making ([`buffer_alignment`]).
    pub(crate) fn alignment(&self) -> u64 {
        self.alignment
    }

    /// The pool of a device whose `bufferImageGranularity` is `granularity`, and whose buffers of
    /// the pool's usage have the alignment `alignment`.
    pub(crate) fn new(
        mappings: Option<Arc<dyn BlockMappings>>,
        counters: Counters,
        granularity: u64,
        alignment: u64,
    ) -> Pool {
        Pool {
            state: Mutex::new(State {
                allocations: [Vec::new(), Vec::new()],
                owned: VecDeque::new(),
                loose: VecDeque::new(),
                held: VecDeque::new(),
                handing_off_release: false,
                failed: [false, false],
                limited: [None, None],
                freed: Default::default(),
                freeing: Vec::new(),
                free_next: 0,
                free_asked: 0,
                free_answered: 0,
                // The device's fixed-size internals: the block-maker thread's first work.
                asked: [true; INTERNALS],
                making: None,
                replays: 0,
                replayed_at: None,
                maker: Maker::Away,
                awaited: [0, 0],
                stop: false,
                wakes: 0,
                next_id: 1,
                next_allocation: 1,
                mapped: HashSet::new(),
                unmapped: false,
                shares: [Share::default(); 2],
                idle_bytes: [0, 0],
                behind: [0, 0],
                unit_take_bytes: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                returned: HashSet::new(),
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                waiting: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                ahead_held: false,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                free_waiters: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                passes_asked: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                passes_answered: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                passes_begun: 0,
            }),
            changed: Condvar::new(),
            in_flight: AtomicU64::new(0),
            events: AtomicU64::new(0),
            due_events: AtomicU64::new(u64::MAX),
            quiet: AtomicBool::new(false),
            last_end: AtomicU64::new(0),
            // The quiet time runs from the device's making.
            last_event: AtomicU64::new(crate::host_time()),
            unbound_commits: AtomicU64::new(0),
            unbound_in_flight: AtomicU64::new(0),
            frees_done: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            rounds: AtomicU64::new(0),
            awaiting: AtomicBool::new(false),
            mappings,
            counters,
            granule: GRANULE.max(granularity.next_power_of_two()),
            alignment,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            frees: Mutex::new(Vec::new()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            window: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            miss: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            failed: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            give_back_gate: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            mark_gate: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            held_gate: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            release_gates: Mutex::new(Vec::new()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            held_clock: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            held_from_making: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// A command buffer took place `seq` in the commit order, at host time `at`
    /// ([`host_time`](crate::host_time)); `unbound` where it may reach past what it keeps, which
    /// the releases from now wait for ([`Wait`]). It is one of the device's events
    /// ([`event`](Self::event)).
    pub(crate) fn committed(&self, seq: u64, unbound: bool, at: u64) {
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        if unbound {
            self.unbound_in_flight.fetch_add(1, Ordering::SeqCst);
            self.unbound_commits.fetch_max(seq, Ordering::SeqCst);
        }
        self.event(at);
    }

    /// One more of the device's events ([`IDLE_EVENTS`]), at host time `at`
    /// ([`host_time`](crate::host_time)), which its caller read: a take of a block of the pool
    /// (which [`take`](Self::take) counts itself), a span of a staging region a copy takes, or
    /// a command buffer committed. The quiet time runs from the latest such time
    /// ([`last_event`](Self::last_event)), raised before the count. It wakes the block-maker
    /// thread only where that thread waits for this count ([`due_events`](Self::due_events)) or
    /// gave back what it kept as the device went quiet: one max and one add, and two loads,
    /// otherwise.
    pub(crate) fn event(&self, at: u64) {
        (self.last_event).fetch_max(self.clock_at(at), Ordering::SeqCst);
        let events = self.events.fetch_add(1, Ordering::SeqCst) + 1;
        let due = events >= self.due_events.load(Ordering::SeqCst);
        if due || self.quiet.load(Ordering::SeqCst) {
            let mut state = self.lock();
            self.quiet.store(false, Ordering::SeqCst);
            self.wake(&mut state);
        }
    }

    /// Now, as the idle rule stamps what becomes idle: the idle rule's clock
    /// ([`clock`](Self::clock)) and the device's events counted.
    pub(crate) fn stamp(&self) -> Stamp {
        Stamp {
            at: self.clock(),
            events: self.events.load(Ordering::SeqCst),
        }
    }

    /// The idle rule's clock: [`host_time`](crate::host_time), or, in the device tests, the time
    /// they hold it at (`hold_idle_clock`, built only in the device tests).
    pub(crate) fn clock(&self) -> u64 {
        self.clock_at(crate::host_time())
    }

    /// The idle rule's clock at host time `now` ([`host_time`](crate::host_time)), which the
    /// caller read: `now`, or, in the device tests, the time they hold the clock at.
    fn clock_at(&self, now: u64) -> u64 {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let held = self.held_clock.load(Ordering::SeqCst);
            if held != 0 {
                return held;
            }
        }
        now
    }

    /// A recorder went idle ([`crate::record::Recorders::give_back`]): on a device already quiet it
    /// wakes the block-maker thread, whose pass of the quiet it may have missed; one load
    /// otherwise. The thread stores that the device is quiet before its pass looks at the idle
    /// recorders, under their lock, so a recorder that look missed finds it stored here.
    pub(crate) fn idled(&self) {
        if self.quiet.load(Ordering::SeqCst) {
            self.nudge();
        }
    }

    /// The command buffers committed and not yet retired.
    pub(crate) fn in_flight(&self) -> u64 {
        self.in_flight.load(Ordering::SeqCst)
    }

    /// A command buffer committed retired, completed or ended; `unbound` as it was committed
    /// ([`committed`](Self::committed)). Each notes when it ended, before it leaves the count, so
    /// a thread that reads none in flight reads the last one's end too; the last one in flight
    /// wakes the calls waiting for none to be ([`await_retired`](Self::await_retired)) and the
    /// block-maker thread, whose quiet time may start from then ([`QUIET_NANOS`]).
    pub(crate) fn ended(&self, unbound: bool) {
        if unbound {
            self.unbound_in_flight.fetch_sub(1, Ordering::SeqCst);
        }
        self.last_end.fetch_max(self.clock(), Ordering::SeqCst);
        let last = self.in_flight.fetch_sub(1, Ordering::SeqCst) == 1;
        if last {
            let mut state = self.lock();
            self.wake(&mut state);
        }
    }

    /// Waits, up to `deadline`, until no command buffer committed is in flight
    /// ([`in_flight`](Self::in_flight)): true once none is, false at the deadline. Woken by the
    /// last one's end ([`ended`](Self::ended)), which takes the pool's lock to wake it.
    pub(crate) fn await_retired(&self, deadline: Option<Instant>) -> bool {
        let mut state = self.lock();
        let retired = loop {
            if self.in_flight() == 0 {
                break true;
            }
            state = match deadline {
                None => self.wait(state),
                Some(deadline) => match deadline.checked_duration_since(Instant::now()) {
                    Some(left) if !left.is_zero() => self.wait_for(state, left),
                    _ => break false,
                },
            };
        };
        drop(state);
        retired
    }

    /// Has the block-maker thread free, now, every idle allocation the idle rule weighs, and each
    /// idle preprocess region and ring block, whatever their age ([`Pass::Short`]; the reserves
    /// stay, as the rule keeps them while the device is in use), and waits for its answer up to `deadline`: true once a pass of the thread that
    /// began after the ask has found nothing more to free, false at the deadline or where the
    /// thread is stopped. An allocation whose work is not yet complete stays. For a submission or
    /// a recording that failed for want of memory, ahead of its retry (`crate::submit`,
    /// `crate::record`); an allocation that did frees them on its own thread
    /// ([`allocate_spilling`]). The caller
    /// must not hold the work lock: the pass that answers takes it to learn what memory given back
    /// waits for (`Wait::over`, through `Work::settled`), so under it the pass cannot answer: the
    /// ask waits out `deadline` and answers false.
    pub(crate) fn free_idle_now(&self, deadline: Instant) -> bool {
        let mut state = self.lock();
        state.free_asked += 1;
        let asked = state.free_asked;
        self.wake(&mut state);
        loop {
            if state.free_answered >= asked {
                return true;
            }
            if state.stop {
                return false;
            }
            state = match deadline.checked_duration_since(Instant::now()) {
                Some(left) if !left.is_zero() => self.wait_for(state, left),
                _ => return false,
            };
        }
    }

    /// The frees of the pool's ended so far whose `vkFreeMemory` returned ([`Freeing`]), one
    /// relaxed load: an allocation's reading before its first call ([`allocate_retried`]).
    fn frees_done(&self) -> u64 {
        self.frees_done.load(Ordering::Relaxed)
    }

    /// Waits until every free of the pool's in flight now, on any thread, has ended
    /// ([`Freeing`]): true where the frees done have risen past `since`, a reading of
    /// [`frees_done`](Self::frees_done), so a free ended since then, in flight now or not. For an
    /// allocation that failed for want of memory, after its own pass ([`allocate_retried`]), so
    /// its retry meets the memory that a free begun before it gives back: of an idle allocation,
    /// preprocess region or ring block, or of the memory given back to the block-maker thread. No
    /// deadline: a free in flight is finite, and the thread making it holds none of the locks such
    /// a call holds. It has dropped the pool's lock; on the block-maker thread it waits only for
    /// the submit calls inside the driver (`SubmitCalls::free`), which never wait for it; and an
    /// idle allocation's free runs the consumer's [`BlockMappings::unmap`] first, which never
    /// waits for a lock that a thread inside a runtime call holds.
    fn await_frees(&self, since: u64) -> bool {
        let mut state = self.lock();
        let next = state.free_next;
        let in_flight = |state: &State| (state.freeing.iter()).any(|&id| id < next);
        if in_flight(&state) {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            {
                state.free_waiters += 1;
            }
            while in_flight(&state) {
                state = self.wait(state);
            }
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            {
                state.free_waiters -= 1;
            }
        }
        // Read under the lock, which each end's count was made under.
        self.frees_done() > since
    }

    /// What memory given back now waits for: every command buffer committed so far that may reach
    /// past what it keeps, nothing where none is in flight.
    fn noted(&self) -> Wait {
        match self.unbound_in_flight.load(Ordering::SeqCst) {
            0 => Wait::Progress(0),
            _ => Wait::Commits(self.unbound_commits.load(Ordering::SeqCst)),
        }
    }

    /// What a release noted now waits for, with the place in the commit order it is noted at
    /// ([`Mark`]): the last command buffer's that may reach past what it keeps. The place is read
    /// first, and the mark waits for the command buffers up to it, or for nothing where none is in
    /// flight after: each command buffer the place counts was counted in flight before it
    /// ([`committed`](Self::committed)), so a mark never waits for nothing at a place that counts
    /// a command buffer still in flight, and the later of two marks ([`Mark::later`]) waits for
    /// every command buffer either does.
    pub(crate) fn mark(&self) -> Mark {
        let commits = self.unbound_commits.load(Ordering::SeqCst);
        // The device tests' gate between the two reads, where they set one.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        meet(&self.mark_gate);
        let wait = match self.unbound_in_flight.load(Ordering::SeqCst) {
            0 => Wait::Progress(0),
            _ => Wait::Commits(commits),
        };
        Mark { wait, commits }
    }

    /// The program let go of `object` (a texture's or a sampler state's index, views, image or
    /// sampler), which work committed before now may reach with no handle of it, through set 1:
    /// it goes once that work retired ([`Wait`]): an index on the block-maker thread, an object
    /// on the reaper thread. Where none is in flight, an index goes on this thread before the
    /// release returns. An object follows any earlier releases, including an index the
    /// block-maker has taken out of the queue to vacate.
    pub(crate) fn release(&self, core: &Core, object: Free) {
        self.release_marked(core, object, None);
    }

    /// As [`release`](Self::release), for `object` the program let go of at `marked` where that
    /// is Some, noted then ([`mark`](Self::mark)): an image whose last holder, which kept it for
    /// its own work (an upload, a command buffer), let it go once that work retired. It waits for
    /// the work committed before the program let go, not for later commits, which cannot reach
    /// it, and goes among the releases waiting in the order of their marks' commits, after those
    /// noted at as many.
    pub(crate) fn release_marked(&self, core: &Core, object: Free, marked: Option<Mark>) {
        // The device tests' gate for a release of this kind, where they set one.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.meet_release(&object);
        let wait = marked.map_or_else(|| self.noted(), |mark| mark.wait);
        let now = matches!(wait, Wait::Progress(0));
        if now
            && matches!(
                object,
                Free::TextureIndex(..)
                    | Free::TexelIndex(..)
                    | Free::SamplerIndex(..)
                    | Free::LevelElements(_)
            )
        {
            return crate::reaper::free(core, object);
        }
        let mut state = self.lock();
        // A view must follow its index even if the last reader retired between their releases.
        if now && state.held.is_empty() && !state.handing_off_release {
            drop(state);
            return core.reaper.give(Job::Free(object));
        }
        // Noted under the lock, or placed by the commits it was noted at, the marks rise along
        // the queue, and a later mark waits for no less: the entries whose waits are over are its
        // first, which the block-maker thread hands on in one round.
        let mark = marked.unwrap_or_else(|| self.mark());
        let at = (state.held).partition_point(|&((_, commits), _)| commits <= mark.commits);
        state.held.insert(at, ((object, mark.commits), mark.wait));
        self.counters.rise(Gauge::ReleasesWaiting);
        self.wake(&mut state);
    }

    /// The completion thread ran a round of retirements: it wakes the block-maker thread where a
    /// free waits for work to complete.
    pub(crate) fn retired(&self) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.rounds.fetch_add(1, Ordering::SeqCst);
        if self.awaiting.load(Ordering::SeqCst) {
            let mut state = self.lock();
            self.wake(&mut state);
        }
    }

    /// For the device tests: the completion thread's rounds of retirements so far
    /// ([`retired`](Self::retired)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn rounds(&self) -> u64 {
        self.rounds.load(Ordering::SeqCst)
    }

    /// Wakes the block-maker thread, under the pool's lock `state`: counts the wake
    /// ([`State::wakes`]), then signals. Every call that gives the thread work, asks something of
    /// it, ends what it waits for or stops it wakes it so, and a wake given while a pass has the
    /// lock dropped, which no thread waits for, is seen by that pass before it sleeps.
    fn wake(&self, state: &mut State) {
        state.wakes += 1;
        self.changed.notify_all();
    }

    /// Tells the takes that wait for the block-maker thread's unit ([`await_unit`](Self::await_unit)),
    /// where any does, that the thread goes on to something else, under the pool's lock `state`.
    fn tell(&self, state: &State) {
        if state.awaited != [0, 0] {
            self.changed.notify_all();
        }
    }

    /// For the device tests: the passes the block-maker thread has begun ([`run`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn passes_begun(&self) -> u64 {
        self.lock().passes_begun
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed
            .wait(state)
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_for<'a>(
        &self,
        state: MutexGuard<'a, State>,
        timeout: Duration,
    ) -> MutexGuard<'a, State> {
        match self.changed.wait_timeout(state, timeout) {
            Ok((state, _)) => state,
            Err(poisoned) => poisoned.into_inner().0,
        }
    }

    /// For the device tests: the command buffers committed and not yet retired that may reach
    /// past what they keep (`crate::command::Unbound`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn unbound_in_flight(&self) -> u64 {
        self.unbound_in_flight.load(Ordering::SeqCst)
    }

    /// For the device tests: the place in the commit order of the last command buffer committed
    /// that may reach past what it keeps, which a release made now notes while one is in flight.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn unbound_commits(&self) -> u64 {
        self.unbound_commits.load(Ordering::SeqCst)
    }

    /// For the device tests: whether the class holds a wholly free unit ([`State::whole`]), so
    /// the block-maker thread makes nothing for it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stocked(&self, class: MemoryClass) -> bool {
        self.lock().whole(class)
    }

    /// For the device tests: whether the block-maker thread marked the class failed
    /// ([`State::failed`]), so it makes nothing ahead of need for it until the class's next take
    /// or give-back.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn failed(&self, class: MemoryClass) -> bool {
        self.lock().failed[class.index()]
    }

    /// For the device tests: has the block-maker thread try again the makes ahead of need that
    /// failed ([`State::failed`]), as each class's next take or give-back has it do.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn retry_failed(&self) {
        let mut state = self.lock();
        state.failed = [false; 2];
        self.wake(&mut state);
    }

    /// For the device tests: the allocations of both classes with a block in use, counted where
    /// the pool keeps them. An allocation the block-maker thread is making or freeing is not
    /// among them, where the `Blocks` gauge counts it: the gauge rises before the allocation joins
    /// the pool and falls after it left.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn in_use(&self) -> usize {
        let state = self.lock();
        (state.allocations.iter().flatten())
            .filter(|allocation| allocation.live > 0)
            .count()
    }

    /// For the device tests: the next block number and the next allocation number drawn are
    /// `start`, and each after it one more.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn number_from(&self, start: u32) {
        let mut state = self.lock();
        state.next_id = start.into();
        state.next_allocation = start.into();
    }

    /// For the device tests: the class's allocations, as each one's number, length, live blocks
    /// and free bytes, in the order they were made.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn allocations(&self, class: MemoryClass) -> Vec<(AllocationId, u64, usize, u64)> {
        let state = self.lock();
        (state.allocations[class.index()].iter())
            .map(|a| {
                let free = a.free.free().iter().map(|&(start, end)| end - start).sum();
                (a.id, a.len, a.live, free)
            })
            .collect()
    }

    /// For the device tests: the class's idle allocations, as each one's number and the device
    /// addresses it spans, in the order they were made.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn idle_ranges(&self, class: MemoryClass) -> Vec<(AllocationId, Range<u64>)> {
        let state = self.lock();
        (state.allocations[class.index()].iter())
            .filter(|a| a.live == 0)
            .map(|a| (a.id, a.address..a.address + a.len))
            .collect()
    }

    /// For the device tests: each idle allocation the block-maker thread freed so far, as when
    /// it became idle, when its free began and when it ended ([`host_time`](crate::host_time)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn frees(&self) -> Vec<(u64, u64, u64)> {
        lock(&self.frees).clone()
    }

    /// For the device tests: whether the pool has the block back.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn holds(&self, block: BlockId) -> bool {
        self.lock().returned.contains(&block)
    }

    /// For the device tests: holds the idle clock ([`clock`](Self::clock)) at the host time now
    /// until the hold drops, or moves it on ([`IdleClockHold::advance`]). The idle rule on the
    /// block-maker thread ([`run`]), its stamps of what becomes idle and of the quiet time, and
    /// the count of a preprocess region made again ([`remade`]), read that time: what becomes
    /// idle while it is held never reaches the idle age and the device is never quiet, however
    /// late the test's thread runs, so it stays until a take lands in it, the device's events and
    /// the clock moved on pass it, or a call that failed for want of memory has it freed
    /// ([`free_idle_now`](Self::free_idle_now), [`free_idle_inline`]), which no hold delays.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_idle_clock(&self) -> IdleClockHold<'_> {
        // The quiet time runs from the held time, set under the pool's lock with the hold, so no
        // pass reads the one without the other.
        let state = self.lock();
        let held = self.held_clock.load(Ordering::SeqCst);
        let at = match self.held_from_making.swap(false, Ordering::SeqCst) {
            true => held,
            false => {
                assert_eq!(held, 0, "the idle clock is held already");
                crate::host_time().max(1)
            }
        };
        self.held_clock.store(at, Ordering::SeqCst);
        self.last_event.store(at, Ordering::SeqCst);
        drop(state);
        IdleClockHold(self)
    }

    /// For the device tests: holds the idle clock at the host time now, before the block-maker
    /// thread starts (`DeviceOptions::idle_clock_held`). [`hold_idle_clock`](Self::hold_idle_clock)
    /// takes the hold over, at the time it is held at; without one it lasts as long as the device.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_idle_clock_from_making(&self) {
        let at = crate::host_time().max(1);
        self.held_clock.store(at, Ordering::SeqCst);
        self.last_event.store(at, Ordering::SeqCst);
        self.held_from_making.store(true, Ordering::SeqCst);
    }

    /// For the device tests: has the block-maker thread finish a pass begun after this call,
    /// one that found nothing more to do, within the tests' patience: what is due at the idle
    /// clock now is freed, and what is not stays.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn await_pass(&self) {
        let patience = crate::tests::command::on_device::PATIENCE;
        let deadline = Instant::now() + patience;
        let mut state = self.lock();
        state.passes_asked += 1;
        let asked = state.passes_asked;
        self.wake(&mut state);
        while state.passes_answered < asked {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(
                !left.is_zero() && !state.stop,
                "timed out waiting for a pass of the block-maker thread"
            );
            state = self.wait_for(state, left);
        }
    }

    /// For the device tests: the device's events counted so far ([`event`](Self::event)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn events(&self) -> u64 {
        self.events.load(Ordering::SeqCst)
    }

    /// For the device tests: whether the block-maker thread found the device quiet and gave back
    /// what it kept, with no event since ([`QUIET_NANOS`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn is_quiet(&self) -> bool {
        self.quiet.load(Ordering::SeqCst)
    }

    /// For the device tests: holds the block-maker thread's makes ahead of need until the hold
    /// drops, once a make it began before the hold has joined the pool, within the tests'
    /// patience. A class that holds no wholly free unit meanwhile ([`State::whole`]) gets none:
    /// the allocation gauges move only with the takes, give-backs and frees made under the hold.
    /// The thread's other work goes on: its internals, the frees of what is given back and of idle
    /// allocations, and its answers to [`free_idle_now`](Self::free_idle_now).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_ahead(&self) -> AheadHold<'_> {
        let patience = crate::tests::command::on_device::PATIENCE;
        let deadline = Instant::now() + patience;
        let mut state = self.lock();
        assert!(
            !state.ahead_held,
            "the makes ahead of need are held already"
        );
        state.ahead_held = true;
        drop(state);
        // Made before the wait, so a panic in it lets the makes go on.
        let hold = AheadHold(self);
        let mut state = self.lock();
        while matches!(state.maker, Maker::Making(_)) {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(
                !left.is_zero(),
                "timed out waiting for the block-maker thread's make ahead of need"
            );
            state = self.wait_for(state, left);
        }
        drop(state);
        hold
    }

    /// For the device tests: the calls waiting now for a free in flight to end, ahead of their
    /// retry ([`await_frees`](Self::await_frees)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn free_waiters(&self) -> usize {
        self.lock().free_waiters
    }

    /// For the device tests: the asks to free every idle allocation now made so far
    /// ([`free_idle_now`](Self::free_idle_now)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn asks(&self) -> u64 {
        self.lock().free_asked
    }

    /// For the device tests: the next step of the idle rule that drops the pool's lock to learn
    /// whether an allocation's wait is over ([`idle_step`]) meets `gate` there, once: it sends on
    /// the gate's sender as it arrives, then waits until the test sends on the gate's receiver's
    /// other end or drops it, so a test that ends in a panic never holds the step.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate_window(&self, gate: WindowGate) {
        *lock(&self.window) = Some(gate);
    }

    /// A foreground take with no fit meets this gate once before reserving a make.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate_miss(&self, gate: WindowGate) {
        *lock(&self.miss) = Some(gate);
    }

    /// For the device tests: meets the gate of [`gate_window`](Self::gate_window), where one is
    /// set, and takes it away.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn meet_window(&self) {
        meet(&self.window);
    }

    /// For the device tests: the next allocation whose first call fails for want of memory
    /// ([`allocate_spilling`]) meets `gate` once, after that failure and before its own pass, as
    /// [`gate_window`](Self::gate_window)'s step meets its gate.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate_failed(&self, gate: WindowGate) {
        *lock(&self.failed) = Some(gate);
    }

    /// For the device tests: the give-back of `block` ([`give_back`](Self::give_back)) meets
    /// `gate` once, before it takes the pool's lock, as [`gate_window`](Self::gate_window)'s step
    /// meets its gate; the give-back of any other block passes.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate_give_back(&self, block: BlockId, gate: WindowGate) {
        *lock(&self.give_back_gate) = Some((block, gate));
    }

    /// For the device tests: meets the gate of [`gate_give_back`](Self::gate_give_back), where
    /// one is set for `block`, and takes it away.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn meet_give_back(&self, block: BlockId) {
        let gate = lock(&self.give_back_gate).take_if(|(at, _)| *at == block);
        if let Some((_, (arrived, go))) = gate {
            let _ = arrived.send(());
            let _ = go.recv();
        }
    }

    /// For the device tests: the next release's mark ([`mark`](Self::mark)) meets `gate` once,
    /// between its two reads, as [`gate_window`](Self::gate_window)'s step meets its gate.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate_mark(&self, gate: WindowGate) {
        *lock(&self.mark_gate) = Some(gate);
    }

    /// For the device tests: the block-maker thread meets `gate` once, the next time it takes the
    /// oldest release waiting out of its queue to learn whether its wait is over, with the pool's
    /// lock dropped ([`ripe`]), as [`gate_window`](Self::gate_window)'s step meets its gate.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate_held(&self, gate: WindowGate) {
        *lock(&self.held_gate) = Some(gate);
    }

    /// For the device tests: the next release of an object that `of` holds true for
    /// ([`release_marked`](Self::release_marked)) meets `gate` once, as it begins, as
    /// [`gate_window`](Self::gate_window)'s step meets its gate.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate_release(&self, of: fn(&Free) -> bool, gate: WindowGate) {
        lock(&self.release_gates).push((of, gate));
    }

    /// For the device tests: meets the first gate of [`gate_release`](Self::gate_release) set
    /// for `object`, where one is, and takes it away.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn meet_release(&self, object: &Free) {
        let gate = {
            let mut gates = lock(&self.release_gates);
            (gates.iter().position(|(of, _)| of(object))).map(|at| gates.remove(at))
        };
        if let Some((_, (arrived, go))) = gate {
            let _ = arrived.send(());
            let _ = go.recv();
        }
    }

    /// For the device tests: the releases waiting in the pool's queue for the work committed
    /// before them, the one the block-maker thread has out of it to weigh not counted.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn releases_queued(&self) -> usize {
        self.lock().held.len()
    }

    /// The length and alignment of a block for a take of `len` bytes: `len` rounded up to the
    /// granule, at a multiple of that rounded up to a power of two (at most [`BASE_ALIGN`]), of
    /// the alignment of the pool's buffers and of the granule. No Vulkan call.
    ///
    /// Err: [`Limit::BlockLen`] past `max`, the device's longest allocation and buffer.
    fn shape(&self, len: u64, max: u64) -> Result<(u64, u64), Error> {
        let len = round(len, self.granule, max)?;
        Ok((len, base_align(len, self.alignment, self.granule)))
    }

    /// Takes a block of `class` of at least `len` bytes for `core`: the first free range that
    /// fits, in the order the allocations were made, a long allocation only for a take of its own
    /// length; with no Vulkan call. Where none fits, a range of the unit the block-maker thread
    /// is making ([`await_unit`](Self::await_unit)); else a range of an allocation made here, of
    /// [`ALLOCATION_LEN`] or the block's length where that is longer, which the consumer's
    /// [`BlockMappings::map`] maps first, counted at `site`. A block's bytes are undefined.
    ///
    /// Err: [`Limit::BlockLen`] past the device's longest allocation or buffer;
    /// what [`make_allocation`] returns, [`Limit::AllocationAddress`] among
    /// it; [`Limit::AllocationNotMapped`] where the consumer did not map the allocation the take
    /// made; [`Error::Quiesced`] once the pool is stopped.
    pub(crate) fn take(
        &self,
        core: &Core,
        class: MemoryClass,
        len: u64,
        max: u64,
        site: Site,
    ) -> Result<Memory, Error> {
        let started = crate::host_time();
        let (len, align) = self.shape(len, max)?;
        let make = match self.land(class, len, align, site, started)? {
            Ok(memory) => return Ok(memory),
            Err(make) => make,
        };
        if let Some(memory) = self.await_unit(core, class, (len, align), &make, site, started)? {
            return Ok(memory);
        }
        let memory = self.own(core, class, len, align, make, site)?;
        let mut state = self.lock();
        self.settle(&mut state, class);
        self.wake(&mut state);
        Ok(self.took(class, memory, started, true))
    }

    /// A take's block counted: its bytes placed, and its time from `started`, `made` where the
    /// take made its allocation.
    fn took(&self, class: MemoryClass, memory: Memory, started: u64, made: bool) -> Memory {
        self.counters.rise_by(class.placed_gauge(), memory.len);
        let nanos = crate::host_time() - started;
        (self.counters).timed(Part::Take, memory.len, nanos, made);
        memory
    }

    /// The part of [`take`](Self::take) that needs no device: a block of `len` bytes at a multiple
    /// of `align`, shaped, landed in the first free range that fits; else, where none does, the
    /// block and allocation numbers, for the caller to make an allocation of its own.
    ///
    /// Err: [`Error::Quiesced`] once the pool is stopped.
    fn land(
        &self,
        class: MemoryClass,
        len: u64,
        align: u64,
        site: Site,
        started: u64,
    ) -> Result<Result<Memory, Make>, Error> {
        let index = class.index();
        let mut state = self.lock();
        let locked = crate::host_time();
        self.counters
            .timed(Part::TakeLock, 0, locked.saturating_sub(started), false);
        // A take is a pool event: the block-maker thread tries a failed allocation again.
        let cleared = state.failed[index] || state.limited[index].is_some();
        state.failed[index] = false;
        state.limited[index] = None;
        let id = number(&mut state);
        if state.stop {
            return Err(Error::Quiesced);
        }
        // One of the device's events ([`Pool::event`]), at the time the take began, counted under
        // the lock: the block-maker thread, which this take wakes where it is owed below, weighs
        // it, and makes ahead again if it was quiet.
        (self.last_event).fetch_max(self.clock_at(started), Ordering::SeqCst);
        let events = self.events.fetch_add(1, Ordering::SeqCst) + 1;
        let due = events >= self.due_events.load(Ordering::SeqCst);
        let quiet = self.quiet.swap(false, Ordering::SeqCst);
        let texture = matches!(site, Site::TextureBlock);
        let mut fit = state.fit(class, len, align, texture);
        let mut make_started = started;
        if fit.is_none() {
            let wakes = state.wakes;
            drop(state);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            meet(&self.miss);
            make_started = crate::host_time();
            // Reserve the allocation number under this second lock. A give-back that
            // emptied an allocation woke the maker. A new unit can also have joined the
            // pool without a wake. In either case a texture can use the returned memory.
            state = self.lock();
            if state.stop {
                return Err(Error::Quiesced);
            }
            if texture
                && !state.unmapped
                && state.shares[index].idle >= len
                && (len <= ALLOCATION_LEN || state.wakes != wakes)
            {
                fit = state.fit(class, len, align, texture);
            }
        }
        if let Some(fit) = fit {
            // The block-maker thread looks where a failed class tries again, the events reached
            // the count the thread waits for, or the device was quiet.
            let owed = cleared || due || quiet;
            let block = self.landed(state, class, fit, (id, len), site, owed);
            return Ok(Ok(self.took(class, block, started, false)));
        }
        Ok(Err(Make {
            block: id,
            allocation: allocation_number(&mut state),
            started: make_started,
        }))
    }

    /// The block `id` of `len` bytes at `fit`, the free range of the class a take at `site` lands
    /// in: counted, and the block-maker thread woken where the take is owed a look, as it landed
    /// in an idle allocation (the class's last wholly free unit among them, which the thread
    /// makes again) or as `owed` says.
    fn landed(
        &self,
        mut state: MutexGuard<'_, State>,
        class: MemoryClass,
        (carve, idle_since, long, ahead): Fit,
        (id, len): (BlockId, u64),
        site: Site,
        owed: bool,
    ) -> Memory {
        if ahead {
            self.counters.site_take_ahead(site, len);
        }
        if let Some(since) = idle_since {
            (self.counters).reused_idle(self.clock().saturating_sub(since.at));
        }
        if long {
            (self.counters).long_reuse(class == MemoryClass::Shared);
        }
        self.counters.carved();
        self.settle(&mut state, class);
        if idle_since.is_some() || owed {
            self.wake(&mut state);
        }
        drop(state);
        carve.block(id, class, len)
    }

    /// The part of [`take`](Self::take) after no free range fit, for a take of up to a unit: the
    /// block `make` numbered, in the unit of its class the block-maker thread is making or makes
    /// next ([`State::makes`]). The take waits for the rest of that
    /// make, where an allocation of its own would be a second one beside it, and is counted in
    /// [`Metrics::take_unit_waits`](crate::Metrics::take_unit_waits). While it waits the thread
    /// makes the unit before its other work, and holds the make for no submit call
    /// ([`SubmitCalls::hurry`]). A range that fits by now, as the unit joined the pool since the
    /// take's first look, it lands in at once. `None`, for the take to allocate at once, where the
    /// thread is inside a free, an internal's make or the other class's, where the make failed, and
    /// on that thread. The thread tells the takes that wait as it goes on to any of those, or to
    /// sleep.
    ///
    /// Err: [`Error::Quiesced`] once the pool is stopped.
    fn await_unit(
        &self,
        core: &Core,
        class: MemoryClass,
        (len, align): (u64, u64),
        make: &Make,
        site: Site,
        started: u64,
    ) -> Result<Option<Memory>, Error> {
        if len > ALLOCATION_LEN || on_maker() {
            return Ok(None);
        }
        let texture = matches!(site, Site::TextureBlock);
        let mut state = self.lock();
        // The unit may have joined the pool since the take found no range ([`land`](Self::land)),
        // with the thread asleep again.
        if !state.stop {
            if let Some(fit) = state.fit(class, len, align, texture) {
                let block = self.landed(state, class, fit, (make.block, len), site, false);
                return Ok(Some(self.took(class, block, started, false)));
            }
        }
        if !state.makes(class) {
            return Ok(None);
        }
        let since = crate::host_time();
        state.awaited[class.index()] += 1;
        // In a pass that is past its look for such a take, the thread makes another for the wake.
        if state.maker == Maker::Passing {
            self.wake(&mut state);
        }
        let hurry = core.submit_calls.hurry();
        let fit = loop {
            if state.stop {
                break Err(Error::Quiesced);
            }
            if let Some(fit) = state.fit(class, len, align, texture) {
                break Ok(Some(fit));
            }
            if !state.makes(class) {
                break Ok(None);
            }
            state = self.wait(state);
        };
        drop(hurry);
        state.awaited[class.index()] -= 1;
        let waited = crate::host_time().saturating_sub(since);
        (self.counters).timed(Part::TakeWait, len, waited, false);
        let Some(fit) = fit? else {
            return Ok(None);
        };
        let block = self.landed(state, class, fit, (make.block, len), site, false);
        Ok(Some(self.took(class, block, started, false)))
    }

    /// For the instruction budget's tests: a take of `len` bytes of `class` that lands in the
    /// allocations the pool holds ([`land`](Self::land)), with no device; `None` where none fits.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn land_for_test(&self, class: MemoryClass, len: u64) -> Option<Memory> {
        let (len, align) = self.shape(len, u64::MAX).ok()?;
        let site = match class {
            MemoryClass::Shared => Site::SharedTake,
            MemoryClass::Private => Site::PrivateTake,
        };
        self.land(class, len, align, site, crate::host_time())
            .ok()?
            .ok()
    }

    /// For the instruction budget's tests: `count` idle unit allocations of `class`, of
    /// [`ALLOCATION_LEN`] each, made up of handles no Vulkan call is given: a pool that holds them
    /// is never given a device, and its takes land in them ([`land_for_test`](Self::land_for_test)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stock_for_test(&self, class: MemoryClass, count: u64) {
        use ash::vk::Handle;
        let mut state = self.lock();
        for _ in 0..count {
            let id = allocation_number(&mut state);
            state.push(Allocation {
                id,
                class,
                memory: vk::DeviceMemory::from_raw(id.0),
                buffer: vk::Buffer::from_raw(id.0),
                address: id.0 * ALLOCATION_LEN,
                opaque: Opaque::default(),
                len: ALLOCATION_LEN,
                mapping: None,
                device_local: true,
                spilled: false,
                free: Ranges::new(ALLOCATION_LEN),
                live: 0,
                placed: 0,
                texture: false,
                idle_since: self.stamp(),
                wait: Wait::Progress(0),
                made: (0, 0),
                retiring: false,
                reused: false,
                ahead: false,
            });
        }
        self.settle(&mut state, class);
    }

    /// Makes a block of `len` bytes at a multiple of `align` at the start of an allocation of
    /// its own, of [`ALLOCATION_LEN`] or `len` where that is longer, whose rest later takes share,
    /// counted at `site`; the consumer maps the allocation first.
    fn own(
        &self,
        core: &Core,
        class: MemoryClass,
        len: u64,
        align: u64,
        make: Make,
        site: Site,
    ) -> Result<Memory, Error> {
        let started = make.started;
        let length = len.max(ALLOCATION_LEN);
        let mut allocation =
            make_allocation(core, class, length, Some(site), make.allocation, None)?;
        let made = crate::host_time();
        allocation.made = (started, made.saturating_sub(started));
        let bytes = allocation.len;
        (self.counters).timed(Part::TakeMake, bytes, made.saturating_sub(started), true);
        let (mut allocation, mapped) = self.map_made(core, allocation, class, true);
        if self.mappings.is_some() {
            (self.counters).timed(Part::TakeMap, bytes, crate::host_time() - made, false);
        }
        if !mapped {
            free_allocation(core, allocation);
            return Err(Error::Limit(Limit::AllocationNotMapped { class, len }));
        }
        let base = allocation.free.take(len, align).unwrap_or(0);
        let memory = allocation.carve(base).block(make.block, class, len);
        allocation.live = 1;
        allocation.placed = len;
        allocation.texture = matches!(site, Site::TextureBlock);
        self.lock().push(allocation);
        Ok(memory)
    }

    /// [`Pool::map`] of `allocation`, just made: the allocation, and whether the consumer mapped
    /// it. Where the hook panics, the allocation is freed and the panic goes on: the thread that
    /// ran the hook ends with it (the block-maker thread as [`Ends`] says), and no allocation is
    /// left that no block or free range holds.
    fn map_made(
        &self,
        core: &Core,
        allocation: Allocation,
        class: MemoryClass,
        on_take: bool,
    ) -> (Allocation, bool) {
        match panic::catch_unwind(AssertUnwindSafe(|| self.map(&allocation, class, on_take))) {
            Ok(mapped) => (allocation, mapped),
            Err(panicked) => {
                free_allocation(core, allocation);
                panic::resume_unwind(panicked)
            }
        }
    }

    /// The consumer's [`BlockMappings::map`] of `allocation`, made on a take's thread where
    /// `on_take`, off the pool's lock: true where it mapped the allocation or has no hook. An
    /// allocation mapped while a quiesce ran the unmaps has its own unmap at once.
    fn map(&self, allocation: &Allocation, class: MemoryClass, on_take: bool) -> bool {
        let Some(mappings) = &self.mappings else {
            return true;
        };
        if self.lock().unmapped {
            return true;
        }
        let info = allocation.info(class);
        if !mappings.map(&info) {
            self.counters.map_refused();
            return false;
        }
        self.counters.mapped(on_take);
        let mut state = self.lock();
        if state.unmapped {
            drop(state);
            mappings.unmap(info.id);
        } else {
            state.mapped.insert(info.id);
        }
        true
    }

    /// Runs the consumer's unmap of `allocation` where it was mapped and its unmap has not run,
    /// off the pool's lock.
    fn unmap(&self, allocation: AllocationId) {
        let mapped = self.lock().mapped.remove(&allocation);
        if let Some(mappings) = self.mappings.as_ref().filter(|_| mapped) {
            mappings.unmap(allocation);
        }
    }

    /// In [`Device::quiesce`](crate::Device::quiesce) and at teardown, once the runtime's other
    /// threads are stopped: calls the unmap hook for every allocation mapped whose unmap has not
    /// run, on this thread. No hook runs again: an allocation freed later is freed without it.
    pub(crate) fn unmap_all(&self) {
        let mut mapped: Vec<AllocationId> = {
            let mut state = self.lock();
            state.unmapped = true;
            state.mapped.drain().collect()
        };
        mapped.sort_unstable();
        if let Some(mappings) = &self.mappings {
            for allocation in mapped {
                mappings.unmap(allocation);
            }
        }
    }

    /// Sets the class's gauges from the sum of its allocations' shares ([`State::shares`]), with
    /// no walk of them: its idle allocations' bytes and the bytes of its long allocations that
    /// hold a block of a later take; the allocations that hold a block in use, with the other
    /// class's; and the Private class's blocks the consumer took. The idle rule's own gauges, its
    /// oldest idle time and its reserve, are the block-maker thread's ([`age`](Self::age)).
    fn settle(&self, state: &mut State, class: MemoryClass) {
        let index = class.index();
        let share = state.shares[index];
        let was = state.idle_bytes[index];
        if share.idle > was {
            self.counters.rise_by(class.idle_gauge(), share.idle - was);
        } else {
            self.counters.fall_by(class.idle_gauge(), was - share.idle);
        }
        state.idle_bytes[index] = share.idle;
        let in_use = state.shares.iter().map(|share| share.in_use).sum();
        (self.counters).set(Gauge::AllocationsInUse, in_use);
        let shared = class == MemoryClass::Shared;
        (self.counters).long_reused_bytes(shared, share.reused);
        // The consumer's Private allocations: those holding a block it took, which no texture
        // block shares; and the units that hold a block, and the consumer's bytes in them: a
        // texture block's places count in `crate::places`, as its block fills its unit.
        if class == MemoryClass::Private {
            let counters = &self.counters;
            counters.set(Gauge::PrivateTakeHeldBytes, share.held);
            counters.set(Gauge::PrivateTakeBytes, share.placed);
            counters.set(Gauge::PrivateTakeSparseBytes, share.sparse_bytes);
            counters.set(Gauge::PrivateTakeSparseAllocations, share.sparse);
            counters.set(Gauge::PrivateUnits, share.units);
            let was = state.unit_take_bytes;
            if share.unit_bytes > was {
                counters.rise_by(Gauge::PrivateUnitUsedBytes, share.unit_bytes - was);
            } else {
                counters.fall_by(Gauge::PrivateUnitUsedBytes, was - share.unit_bytes);
            }
            state.unit_take_bytes = share.unit_bytes;
        }
    }

    /// Sets the idle rule's gauges of each class: when the oldest idle allocation the rule weighs
    /// became idle, and its reserve's bytes ([`State::aging`]). The block-maker thread sets them at
    /// the start of each pass, which follows each change that moves them (an allocation gone idle,
    /// or taken again, wakes it), and the device's making as it stocks the pool.
    fn age(&self, state: &State) {
        for class in MemoryClass::ALL {
            let (weighed, reserve) = state.aging(class, Pass::At(Stamp::default()));
            let oldest = weighed.map_or(0, |(since, _)| since.at);
            let shared = class == MemoryClass::Shared;
            (self.counters).idle_since(shared, oldest);
            (self.counters).reserve_bytes(shared, reserve);
        }
    }

    /// The idle rule for `class` in `pass`: its next allocation to free is a retiring one, a
    /// spilled one that emptied, so the next allocation tries device-local memory again; else,
    /// while the device is in use, the oldest idle long allocation but the newest where the
    /// class's idle long allocations hold more than [`IDLE_LONG_BYTES`] ([`State::over_bound`]),
    /// whatever its age; else the oldest idle one it weighs ([`State::aging`]), once it is due
    /// ([`idle_due`]), whatever its age for a call short of memory, and with the class's reserve
    /// weighed too once the device is quiet and the class holds no block.
    fn rule(&self, state: &State, class: MemoryClass, pass: Pass) -> Rule {
        let allocations = &state.allocations[class.index()];
        if let Some(retiring) = (allocations.iter()).find(|allocation| allocation.retiring) {
            return Rule::Free(retiring.memory, Cause::Spilled);
        }
        let Some((since, memory)) = state.aging(class, pass).0 else {
            return Rule::Keep;
        };
        match pass {
            Pass::Short => Rule::Free(memory, Cause::Short),
            Pass::Quiet => Rule::Free(memory, Cause::Quiet),
            Pass::At(now) => match (state.over_bound(class), idle_due(since, now)) {
                (Some(long), _) => Rule::Free(long, Cause::OverBound),
                (None, Due::Now) => Rule::Free(memory, Cause::PassedOver),
                (None, due) => Rule::KeepUntil(Wake::of(due)),
            },
        }
    }

    /// The bytes of a block taken for `len` bytes, whatever the device's longest: `len` rounded up
    /// to the pool's granule.
    pub(crate) fn block_len(&self, len: u64) -> u64 {
        len.next_multiple_of(self.granule)
    }

    /// What a replay of block `memory` needs ([`BlockCaptureInfo`]).
    ///
    /// Err: [`Refusal::Unreplayable`] for an exported block, and for an import whose buffer was not
    /// made for capture and replay; [`Error::Quiesced`] once the teardown took the pool's
    /// allocations.
    pub(crate) fn capture_info(&self, memory: &Memory) -> Result<BlockCaptureInfo, Error> {
        let opaque = (memory.replayed_by())
            .map_err(|cause| Error::Refused(Refusal::Unreplayable { cause }))?;
        if let Some(opaque) = opaque {
            return Ok(BlockCaptureInfo {
                class: memory.class,
                alloc_len: memory.bytes(),
                offset: memory.base,
                len: memory.len,
                gpu_address: memory.address,
                opaque_buffer_address: opaque,
                opaque_memory_address: 0,
                imported: true,
            });
        }
        let mut state = self.lock();
        let allocation = (state.find(memory.class, memory.memory)).ok_or(Error::Quiesced)?;
        Ok(BlockCaptureInfo {
            class: memory.class,
            alloc_len: allocation.len,
            offset: memory.base,
            len: memory.len,
            gpu_address: memory.address,
            opaque_buffer_address: allocation.opaque.buffer,
            opaque_memory_address: allocation.opaque.memory,
            imported: false,
        })
    }

    /// Before an import's buffer is made again at the device address `wanted`, `len` bytes long
    /// (`crate::Device::import_dma_bufs_replayed`, on Unix): what the runtime holds there and
    /// nothing uses is freed ([`clear`](Self::clear)), and the block-maker thread makes nothing
    /// with a device address until what this answers drops and the device's next event
    /// ([`State::replaying`]).
    ///
    /// Err: [`Error::Quiesced`].
    #[cfg(unix)]
    pub(crate) fn clear_for_replay(
        &self,
        core: &Core,
        wanted: u64,
        len: u64,
    ) -> Result<Replaying<'_>, Error> {
        {
            let mut state = self.lock();
            if state.stop {
                return Err(Error::Quiesced);
            }
            self.replay_begins(&mut state);
            state.replays += 1;
        }
        let replaying = Replaying(self);
        self.await_maker();
        let met = self.idle_at(&self.lock(), wanted, len);
        self.clear(core, met, wanted, len);
        Ok(replaying)
    }

    /// A replay begins, under `state`: until the device's next event the block-maker thread makes
    /// nothing with a device address ([`State::replaying`]), as the consumer's next call may be
    /// another replay, at an address the make could take.
    fn replay_begins(&self, state: &mut State) {
        state.replayed_at = Some(self.events.load(Ordering::SeqCst));
    }

    /// Waits out what the block-maker thread began before the calling replay ([`Replaying`]): a
    /// make ahead of need, or of a parameter ring block, may have landed at the capture's address,
    /// and a free still holds its range until it ends. A ring block asked and not taken up waits
    /// for the replays' end instead ([`State::replaying`]).
    fn await_maker(&self) {
        let mut state = self.lock();
        while matches!(state.maker, Maker::Making(_)) || state.making == Some(Internal::RingBlock) {
            state = self.wait(state);
        }
        drop(state);
        self.await_frees(0);
    }

    /// The idle allocations whose device addresses are among the `len` bytes at `wanted`; one
    /// address space serves both classes.
    fn idle_at(&self, state: &State, wanted: u64, len: u64) -> Vec<Met> {
        let end = wanted.saturating_add(len);
        (state.allocations.iter().flatten())
            .filter(|a| a.live == 0 && a.address < end && wanted < a.address + a.len)
            .map(|a| (a.class, a.memory, a.idle_since, a.wait))
            .collect()
    }

    /// Frees the idle allocations `met` ([`idle_at`](Self::idle_at)) on this thread, each after the
    /// consumer's unmap of it and once the work committed before it went idle has completed, as
    /// the idle rule frees one ([`idle_step`]): one still reachable by that work stays, as does one
    /// a take landed in since. And the parameter ring's blocks among the `len` bytes at `wanted`
    /// with every chunk free ([`Ring::clear`](crate::ring::Ring::clear)), the first included, which
    /// the block-maker thread makes again after the replays.
    fn clear(&self, core: &Core, met: Vec<Met>, wanted: u64, len: u64) {
        {
            let _paced = Paced::here(core);
            for block in core.ring.clear(core, wanted, len) {
                let free = Freeing::begin(self, &mut self.lock());
                // SAFETY: every chunk of the block is free, so no pending work reads it.
                unsafe { free_loose(core, block) };
                free.ended();
            }
            for (class, memory, since, mut wait) in met {
                // Off the lock, as the idle rule learns it: the work lock is taken under it.
                if !wait.over(core) {
                    continue;
                }
                let mut state = self.lock();
                // Still in the idle time whose wait was read: no take landed in it since.
                let idle = (state.find(class, memory))
                    .is_some_and(|a| a.live == 0 && a.idle_since == since);
                let Some(allocation) = idle.then(|| state.take_out(class, memory)).flatten() else {
                    continue;
                };
                self.settle(&mut state, class);
                let free = Freeing::begin(self, &mut state);
                drop(state);
                let len = allocation.len;
                free_idle(core, allocation, Cause::Short);
                free.ended();
                self.lock().freed[class.index()].note(len, crate::host_time());
            }
        }
        // And what it began to free since, which it does while a replay runs.
        self.await_frees(0);
    }

    /// Takes block `capture` of the pool again at its device address: a free range of the
    /// allocation of its class and length that this device holds at that address, where there is
    /// one; else of an allocation made with its opaque capture addresses, counted at `site`. The
    /// block-maker thread makes nothing with a device address until the replay ends, however it
    /// ends ([`Replaying`]), and then until the device's next event, which no replay is
    /// ([`State::replaying`]).
    ///
    /// Before the make, what the runtime holds at the device addresses the new allocation takes and
    /// nothing uses is freed, on this thread: the parameter ring's blocks with every chunk free
    /// ([`clear`](Self::clear)), and the idle allocations, each after the consumer's unmap of it
    /// and once the work committed before it went idle has completed, as the idle rule frees one
    /// ([`idle_step`]): an allocation still reachable by that work stays, and the replay meets it
    /// as the device's refusal. Vulkan leaves the capture's addresses opaque, so the ranges
    /// compared are the device addresses alone: where a device's own rule for its capture-replay
    /// addresses collides with an allocation they do not show, the make fails with that device's
    /// `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, and nothing wider is freed.
    ///
    /// Err: [`Refusal::ReplayRange`] where `capture` is no block the pool makes;
    /// [`Limit::BlockLen`] where its allocation is longer than `max`, the device's longest;
    /// [`Limit::ReplayAddress`] where the device made the allocation at another address, which is
    /// freed; what [`make_allocation`] returns; [`Limit::AllocationNotMapped`];
    /// [`Error::Quiesced`].
    pub(crate) fn take_replayed(
        &self,
        core: &Core,
        capture: BlockCaptureInfo,
        max: u64,
        site: Site,
    ) -> Result<Memory, Error> {
        let started = crate::host_time();
        let BlockCaptureInfo {
            class,
            alloc_len,
            offset,
            len,
            ..
        } = capture;
        let index = class.index();
        // The blocks the pool makes: some bytes at a multiple of the granule, inside a unit
        // allocation, or the whole of a long one ([`own`](Self::own)).
        let inside = match alloc_len > ALLOCATION_LEN {
            true => offset == 0 && len == alloc_len,
            false => {
                alloc_len == ALLOCATION_LEN
                    && offset.checked_add(len).is_some_and(|end| end <= alloc_len)
            }
        };
        let granular = [offset, len, alloc_len].map(|bytes| bytes.is_multiple_of(self.granule));
        let Some(wanted) = (capture.gpu_address.checked_sub(offset))
            .filter(|_| len > 0 && inside && granular == [true; 3])
        else {
            return Err(Error::Refused(Refusal::ReplayRange {
                offset,
                len,
                alloc_len,
            }));
        };
        round(alloc_len, self.granule, max)?;
        let id = {
            let mut state = self.lock();
            if state.stop {
                return Err(Error::Quiesced);
            }
            self.replay_begins(&mut state);
            // A take is a pool event: the block-maker thread tries a failed allocation again.
            state.failed[index] = false;
            state.limited[index] = None;
            let id = number(&mut state);
            if let Some(carve) = state.take_at(class, wanted, alloc_len, offset, len) {
                self.settle(&mut state, class);
                self.wake(&mut state);
                drop(state);
                return Ok(self.took(class, carve.block(id, class, len), started, false));
            }
            state.replays += 1;
            id
        };
        let _replaying = Replaying(self);
        self.await_maker();
        let met = {
            let mut state = self.lock();
            if let Some(carve) = state.take_at(class, wanted, alloc_len, offset, len) {
                self.settle(&mut state, class);
                drop(state);
                return Ok(self.took(class, carve.block(id, class, len), started, false));
            }
            self.idle_at(&state, wanted, alloc_len)
        };
        self.clear(core, met, wanted, alloc_len);
        let number = allocation_number(&mut self.lock());
        let opaque = Opaque {
            buffer: capture.opaque_buffer_address,
            memory: capture.opaque_memory_address,
        };
        let making = crate::host_time();
        let mut allocation =
            make_allocation(core, class, alloc_len, Some(site), number, Some(opaque))?;
        allocation.made = (making, crate::host_time().saturating_sub(making));
        // A device that takes the capture's addresses gives the allocation the capture's device
        // address; one that made it elsewhere gave the guest's addresses nothing.
        if allocation.address != wanted {
            let address = allocation.address;
            free_allocation(core, allocation);
            return Err(Error::Limit(Limit::ReplayAddress { wanted, address }));
        }
        let (mut allocation, mapped) = self.map_made(core, allocation, class, true);
        if !mapped {
            free_allocation(core, allocation);
            return Err(Error::Limit(Limit::AllocationNotMapped {
                class,
                len: alloc_len,
            }));
        }
        let taken = allocation.free.take_at(offset, len);
        debug_assert!(
            taken,
            "a block inside an allocation whose bytes are all free"
        );
        let memory = allocation.carve(offset).block(id, class, len);
        allocation.live = 1;
        allocation.placed = len;
        let mut state = self.lock();
        state.push(allocation);
        self.settle(&mut state, class);
        drop(state);
        Ok(self.took(class, memory, started, true))
    }

    /// Takes back a block taken with [`take`](Self::take): its bytes are a free range of its
    /// allocation at once.
    pub(crate) fn give_back(&self, memory: Memory) {
        let class = memory.class;
        // The device tests' gate before the pool's lock, where they set one for this block.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.meet_give_back(memory.id);
        self.counters.fall_by(class.placed_gauge(), memory.len);
        let mut state = self.lock();
        let index = class.index();
        // A failed or limited class tries again.
        let cleared = state.failed[index] || state.limited[index].is_some();
        state.failed[index] = false;
        state.limited[index] = None;
        let moved = (state.find(class, memory.memory)).map(|allocation| {
            let out = Share::of(allocation);
            allocation.free.give(memory.base, memory.len);
            allocation.live -= 1;
            allocation.placed -= memory.len;
            if allocation.live == 0 {
                allocation.texture = false;
                // Its idle time starts now, however long ago the block was released.
                allocation.idle_since = self.stamp();
                // Noted under the lock, by the give-back that makes it idle: each earlier
                // give-back of its blocks held the lock before this one, so the work committed
                // before any of them was committed before this read, which waits for it.
                allocation.wait = self.noted();
                allocation.retiring = allocation.spilled;
                allocation.reused = false;
            }
            (out, Share::of(allocation), allocation.live == 0)
        });
        let mut idle = false;
        if let Some((out, in_, went_idle)) = moved {
            state.shares[index] = state.shares[index].moved(out, in_);
            idle = went_idle;
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        state.returned.insert(memory.id);
        self.settle(&mut state, class);
        // The block-maker thread runs the idle rule where an allocation went idle, and makes again
        // what its class failed to make.
        if idle || cleared {
            self.wake(&mut state);
        }
    }

    /// Takes back an imported or exported block, for the block-maker thread to free, and then to
    /// run an import's release. It counts as a release waiting until it is freed.
    fn give_back_own(&self, given: Given) {
        // Noted under the lock, as a release's ([`release`](Self::release)).
        let mut state = self.lock();
        let wait = self.noted();
        // Counted under the lock, before the block-maker thread can take it.
        self.counters.rise(Gauge::ReleasesWaiting);
        self.counters.given_back(given.memory.len);
        state.owned.push_back((given, wait));
        self.wake(&mut state);
    }

    /// Takes back memory of its own that another thread's object held, for the block-maker
    /// thread to free ([`Loose`]). It counts as a release waiting until it is freed.
    ///
    /// # Safety
    ///
    /// Nothing uses the memory or the buffer, and nothing will: no GPU work that used them is
    /// pending, and what was bound to the memory but the buffer is destroyed.
    pub(crate) unsafe fn give_back_loose(&self, loose: Loose) {
        // Counted before the block-maker thread can take it, so the gauges never fall first.
        self.counters.rise(Gauge::ReleasesWaiting);
        self.counters.given_back(loose.bytes());
        let mut state = self.lock();
        state.loose.push_back(loose);
        self.wake(&mut state);
    }

    /// Wakes the block-maker thread to weigh what another part of the device made idle: a
    /// preprocess region ([`crate::indirect`]), or a parameter ring block ([`crate::ring`]).
    pub(crate) fn nudge(&self) {
        let mut state = self.lock();
        self.wake(&mut state);
    }

    /// An import's or an export's numbers: its block's, and its allocation's.
    pub(crate) fn own_numbers(&self) -> (BlockId, AllocationId) {
        let mut state = self.lock();
        (number(&mut state), allocation_number(&mut state))
    }

    /// Stops the block-maker thread once it finishes what it is doing.
    pub(crate) fn stop(&self) {
        let mut state = self.lock();
        state.stop = true;
        self.wake(&mut state);
    }

    /// Asks the block-maker thread to make `internal`, which it makes before its other work. False
    /// where the thread has stopped: the call that needs it makes it.
    pub(crate) fn ask(&self, internal: Internal) -> bool {
        let mut state = self.lock();
        if state.stop {
            return false;
        }
        state.asked[internal.index()] = true;
        self.wake(&mut state);
        true
    }

    /// A take of `internal` that finds the block-maker thread has not taken up its ask (busy with
    /// a free, or with another make): true where the ask is still there, which it withdraws, for
    /// the caller to make `internal` on its own thread; false where the thread took it up, made it
    /// or stopped, for the caller to wait as before.
    pub(crate) fn claim(&self, internal: Internal) -> bool {
        let mut state = self.lock();
        let asked = state.asked[internal.index()];
        if asked {
            state.asked[internal.index()] = false;
            // A wait for the internals ([`await_made`](Self::await_made)) looks again.
            self.changed.notify_all();
        }
        asked
    }

    /// Waits while `internal` is asked of the block-maker thread or being made there: until it has
    /// made it, its make failed, or it stopped. A wait is counted in [`Metrics::maker_waits`] and
    /// its time in [`Metrics::maker_wait_max_nanos`]; where it is neither, the call returns at
    /// once.
    ///
    /// [`Metrics::maker_waits`]: crate::Metrics::maker_waits
    /// [`Metrics::maker_wait_max_nanos`]: crate::Metrics::maker_wait_max_nanos
    pub(crate) fn await_made(&self, internal: Internal) {
        let mut state = self.lock();
        if !state.pending(internal) {
            return;
        }
        let since = crate::host_time();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            state.waiting += 1;
        }
        while state.pending(internal) {
            state = self.wait(state);
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            state.waiting -= 1;
        }
        drop(state);
        (self.counters).maker_wait(crate::host_time().saturating_sub(since));
    }

    /// For the device tests: the takes waiting in [`Pool::await_unit`].
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn takes_waiting(&self) -> usize {
        self.lock().awaited.iter().sum()
    }

    /// For the device tests: the calls waiting in [`Pool::await_made`], each counted from the
    /// moment its wait's time starts until it ends.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn waiting(&self) -> usize {
        self.lock().waiting
    }

    /// For the device tests: whether the block-maker thread is told to stop.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stopped(&self) -> bool {
        self.lock().stop
    }

    /// For the device tests: waits until the block-maker thread has made, or failed to make,
    /// every internal asked of it; fails where it has not within the tests' patience.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn await_internals(&self) {
        let patience = crate::tests::command::on_device::PATIENCE;
        let deadline = std::time::Instant::now() + patience;
        let mut state = self.lock();
        while state.asked.contains(&true) || state.making.is_some() {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(
                !left.is_zero(),
                "timed out waiting for the block-maker thread's internals"
            );
            state = self.wait_for(state, left);
        }
    }
}

impl State {
    /// Notes `behind` entries of the queue at `slot` ([`HELD`], [`OWNED`]) waiting behind a
    /// command buffer committed and not yet submitted, moving the gauge by the difference.
    fn set_behind(&mut self, counters: &Counters, slot: usize, behind: u64) {
        let was = self.behind[slot];
        self.behind[slot] = behind;
        match behind > was {
            true => counters.rise_by(Gauge::ReleasesBehindUnsubmitted, behind - was),
            false => counters.fall_by(Gauge::ReleasesBehindUnsubmitted, was - behind),
        }
    }

    /// One more free in flight ([`Freeing`]), counted in `Gauges::frees_in_flight`: its number.
    fn free_begin(&mut self, counters: &Counters) -> u64 {
        let id = self.free_next;
        self.free_next += 1;
        self.freeing.push(id);
        counters.set(Gauge::FreesInFlight, self.freeing.len() as u64);
        id
    }

    /// The free in flight that `id` numbers ended, and leaves `Gauges::frees_in_flight`. The
    /// caller counts it in [`Pool::frees_done`] where its `vkFreeMemory` returned, and wakes the
    /// calls that wait for it.
    fn free_end(&mut self, counters: &Counters, id: u64) {
        if let Some(at) = (self.freeing.iter()).position(|&each| each == id) {
            self.freeing.swap_remove(at);
        }
        counters.set(Gauge::FreesInFlight, self.freeing.len() as u64);
    }

    /// Whether `internal` is asked of the block-maker thread or being made there.
    fn pending(&self, internal: Internal) -> bool {
        self.asked[internal.index()] || self.making == Some(internal)
    }

    /// Whether a replay runs, or began last with none of the device's events since, `events`
    /// counted now ([`Pool::event`]): a consumer replays its captures before anything else, so the
    /// next may ask for any address, and the block-maker thread makes nothing that has one, neither
    /// an allocation ahead of need nor a parameter ring block. The next take that is no replay,
    /// copy through staging or commit ends it, or a chunk asked of a ring a replay left no block.
    fn replaying(&self, events: u64) -> bool {
        self.replays > 0 || self.replayed_at == Some(events)
    }

    /// The block-maker thread's make ahead of need of `class` was not made ([`ahead`]): where the
    /// consumer's host-memory limit refused it at a charge of `limited`, the thread makes it again
    /// once the charge is below that ([`limited`](Self::limited)); else the class is failed until
    /// its next take or give-back ([`failed`](Self::failed)).
    fn unmade(&mut self, class: MemoryClass, limited: Option<u64>) {
        match limited {
            Some(held) => self.limited[class.index()] = Some(held),
            None => self.failed[class.index()] = true,
        }
    }

    /// Whether the class holds a wholly free unit: a unit allocation of [`ALLOCATION_LEN`], not
    /// retiring, that no block holds, so a take of up to a whole unit has a free range with no
    /// Vulkan call. The block-maker thread makes the class's next allocation while it holds none
    /// ([`run`]), and the idle rule keeps the last such unit in the order made, the reserve
    /// ([`aging`](Self::aging)): once the class's other idle allocations are due ([`idle_due`]),
    /// it holds that one wholly free unit and no other, and so it does through a quiet second
    /// ([`QUIET_NANOS`]) while it holds a block; a class that holds no block holds none once the
    /// device is quiet, until the device's next event. The trade: a small take that breaks the
    /// class's last whole unit sets off an allocation beside the consumer's next calls, where a
    /// rule on the class's free bytes would wait until they ran low; in return a take of up to a
    /// unit, the 16 MiB ones among them, lands in memory made ahead once the block-maker thread
    /// has made it, the take that ends a quiet second among them.
    fn whole(&self, class: MemoryClass) -> bool {
        (self.allocations[class.index()].iter())
            .any(|allocation| allocation.unit() && !allocation.retiring && allocation.live == 0)
    }

    /// Whether the block-maker thread is making a unit of `class`, or is about to begin a pass,
    /// which makes the unit a take waits for before its other work ([`run`]): it sleeps with a
    /// wake it has not looked at yet, or is in a pass that is inside no free and no internal's
    /// make. A free of another thread's counts as its own.
    fn makes(&self, class: MemoryClass) -> bool {
        match self.maker {
            Maker::Making(making) => making == class,
            Maker::Asleep(wakes) => self.wakes != wakes,
            Maker::Away => false,
            Maker::Passing => self.making.is_none() && self.freeing.is_empty(),
        }
    }

    /// Whether the block-maker thread owes `class` a unit it can make: the class holds no wholly
    /// free one ([`whole`](Self::whole)), its last make did not fail ([`failed`](Self::failed)),
    /// and where the consumer's host-memory limit refused it, `charge` is below what that make met
    /// ([`limited`](Self::limited)).
    fn owes(&self, class: MemoryClass, charge: u64) -> bool {
        // The device tests' hold of the makes ahead of need, where they hold it.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if self.ahead_held {
            return false;
        }
        let index = class.index();
        !self.failed[index]
            && self.limited[index].is_none_or(|held| charge < held)
            && !self.whole(class)
    }

    /// The allocation of `class` whose memory is `memory`.
    fn find(&mut self, class: MemoryClass, memory: vk::DeviceMemory) -> Option<&mut Allocation> {
        (self.allocations[class.index()].iter_mut()).find(|allocation| allocation.memory == memory)
    }

    /// Reserves `len` bytes at a multiple of `align` in the class's allocations that serve a take
    /// of `len` ([`Allocation::serves`]), counting a block live there, a texture block where
    /// `texture`: the first such free range, in the order the allocations were made. With the
    /// range, when the allocation became idle where it was, whether it is a long allocation, and
    /// whether it is the first take to land in a unit the block-maker thread made ahead
    /// ([`Allocation::ahead`]).
    fn fit(&mut self, class: MemoryClass, len: u64, align: u64, texture: bool) -> Option<Fit> {
        let index = class.index();
        let (allocation, base) = (self.allocations[index].iter_mut())
            .filter(|allocation| allocation.serves(len))
            .find_map(|allocation| {
                let base = allocation.free.take(len, align)?;
                Some((allocation, base))
            })?;
        let out = Share::of(allocation);
        let idle_since = (allocation.live == 0).then_some(allocation.idle_since);
        allocation.live += 1;
        allocation.placed += len;
        allocation.texture |= texture;
        let long = !allocation.unit();
        if long {
            allocation.reused = true;
        }
        let ahead = allocation.ahead;
        allocation.ahead = false;
        self.shares[index] = self.shares[index].moved(out, Share::of(allocation));
        Some((allocation.carve(base), idle_since, long, ahead))
    }

    /// Reserves the range `offset..offset + len` of the class's allocation of `alloc_len` bytes at
    /// device address `address`, counting a block live there; `None`, changing nothing, where the
    /// class holds no such allocation or the range is not free in it. A retiring allocation serves
    /// no take.
    fn take_at(
        &mut self,
        class: MemoryClass,
        address: u64,
        alloc_len: u64,
        offset: u64,
        len: u64,
    ) -> Option<Carve> {
        let index = class.index();
        let allocation = (self.allocations[index].iter_mut())
            .find(|a| a.address == address && a.len == alloc_len && !a.retiring)?;
        if !allocation.free.take_at(offset, len) {
            return None;
        }
        let out = Share::of(allocation);
        allocation.live += 1;
        allocation.placed += len;
        // A long allocation holds one block, so a free one held another before.
        allocation.reused |= !allocation.unit();
        allocation.ahead = false;
        self.shares[index] = self.shares[index].moved(out, Share::of(allocation));
        Some(allocation.carve(offset))
    }

    /// The oldest idle allocation the idle rule weighs, as when it became idle and its memory,
    /// and the bytes of the class's reserve. The last idle unit allocation, of
    /// [`ALLOCATION_LEN`], in the order the allocations were made is the reserve, the class's
    /// wholly free unit ([`whole`](Self::whole)): while the device is in use the rule neither
    /// weighs nor frees it. Takes land in the first allocation with room, so the last is the one
    /// they reach last, and a class whose takes come and go within a unit's bytes keeps its reserve
    /// with no allocation made or freed. A long allocation, which a take longer than the unit made
    /// for itself, is never the reserve: the rule frees it once it is due, so it is not held for
    /// the device's life. Nor is a spilled unit, made ahead of need while the device was full and
    /// holding no block since, while another unit is idle: the rule weighs it as any other, so the
    /// class's takes go back to device-local memory; but a `pass` for a call short of memory
    /// ([`Pass::Short`]) frees the device-local unit and keeps that one, as device memory is what
    /// the call wants. In a quiet `pass` ([`Pass::Quiet`]) a class that holds a block keeps its
    /// reserve, so the take that ends the quiet lands in memory made ahead, and a class that holds
    /// none has no reserve, and the rule weighs every idle allocation of it.
    fn aging(&self, class: MemoryClass, pass: Pass) -> (Option<(Stamp, vk::DeviceMemory)>, u64) {
        let index = class.index();
        let idle = (self.allocations[index].iter())
            .filter(|allocation| allocation.live == 0 && !allocation.retiring);
        let in_use = self.shares[index].in_use > 0;
        let mut units = idle.clone().filter(|allocation| allocation.unit());
        let own = (units.clone()).rfind(|allocation| !allocation.spilled || pass == Pass::Short);
        let reserve = (own.or_else(|| units.next_back())).filter(|_| pass != Pass::Quiet || in_use);
        let oldest = idle
            .filter(|allocation| reserve.is_none_or(|reserve| reserve.memory != allocation.memory))
            .map(|allocation| (allocation.idle_since, allocation.memory))
            .min_by_key(|&(since, _)| (since.at, since.events));
        (oldest, reserve.map_or(0, |reserve| reserve.len))
    }

    /// Whether an allocation of the pool holds a block: the device holds a block of the pool (a
    /// block the consumer took, a texture block, or one of the runtime's own), which keeps the
    /// first staging region through a quiet second
    /// ([`Work::idle_region`](crate::submit::Work::idle_region)).
    fn holds_blocks(&self) -> bool {
        self.shares.iter().any(|share| share.in_use > 0)
    }

    /// Where the idle long allocations of `class`, each longer than [`ALLOCATION_LEN`], hold more
    /// than [`IDLE_LONG_BYTES`]: the oldest of them, never the newest.
    fn over_bound(&self, class: MemoryClass) -> Option<vk::DeviceMemory> {
        let idle_long = (self.allocations[class.index()].iter()).filter(|allocation| {
            allocation.live == 0 && !allocation.retiring && !allocation.unit()
        });
        let bytes: u64 = idle_long.clone().map(|allocation| allocation.len).sum();
        if bytes <= IDLE_LONG_BYTES {
            return None;
        }
        let age =
            |allocation: &&Allocation| (allocation.idle_since.at, allocation.idle_since.events);
        let oldest = idle_long.clone().min_by_key(age)?;
        let newest = idle_long.max_by_key(age)?;
        (oldest.memory != newest.memory).then_some(oldest.memory)
    }

    /// Takes the allocation of `class` whose memory is `memory` out of the pool, for the caller to
    /// free.
    fn take_out(&mut self, class: MemoryClass, memory: vk::DeviceMemory) -> Option<Allocation> {
        let index = class.index();
        let at =
            (self.allocations[index].iter()).position(|allocation| allocation.memory == memory)?;
        let allocation = self.allocations[index].remove(at);
        self.shares[index] = self.shares[index].moved(Share::of(&allocation), Share::default());
        Some(allocation)
    }

    /// Puts `allocation` in its class's allocations, the last made, its share in the class's sum.
    fn push(&mut self, allocation: Allocation) {
        let index = allocation.class.index();
        self.shares[index] = self.shares[index].moved(Share::default(), Share::of(&allocation));
        self.allocations[index].push(allocation);
    }
}

impl Allocation {
    /// What a block at `base`, a range taken from the free bytes, is.
    fn carve(&self, base: u64) -> Carve {
        Carve {
            allocation: self.id,
            memory: self.memory,
            buffer: self.buffer,
            address: self.address + base,
            base,
            // SAFETY: `base` is inside the allocation, which the mapping spans.
            mapping: self
                .mapping
                .map(|mapping| Mapping(unsafe { mapping.at(base) })),
            device_local: self.device_local,
            spilled: self.spilled,
        }
    }

    /// The allocation as the consumer's hooks are told of it.
    fn info(&self, class: MemoryClass) -> AllocationInfo {
        AllocationInfo {
            id: self.id,
            class,
            len: self.len,
            gpu_address: self.address,
            contents: self.mapping.map(Mapping::get),
            make_start: self.made.0,
            make_nanos: self.made.1,
        }
    }
}

/// A block's length for `len` bytes: `len` (at least 1) rounded up to `granule`, a power of two.
///
/// Err: [`Limit::BlockLen`] past `max`, the device's longest allocation and buffer.
pub(crate) fn round(len: u64, granule: u64, max: u64) -> Result<u64, Error> {
    match len.max(1).checked_next_multiple_of(granule) {
        Some(rounded) if rounded <= max => Ok(rounded),
        rounded => Err(Error::Limit(Limit::BlockLen {
            len: rounded.unwrap_or(u64::MAX),
            max,
        })),
    }
}

/// The alignment of the first byte of a block of `len` bytes in its allocation: `len` rounded up
/// to a power of two, at most [`BASE_ALIGN`], and at least its buffer's `alignment` and the
/// `granule`.
pub(crate) fn base_align(len: u64, alignment: u64, granule: u64) -> u64 {
    (len.checked_next_power_of_two().unwrap_or(BASE_ALIGN))
        .min(BASE_ALIGN)
        .max(alignment)
        .max(granule)
}

/// The next block number. A 64-bit count drawn once per take does not run out in a device's
/// life: at a billion takes a second it lasts more than 500 years.
fn number(state: &mut State) -> BlockId {
    let id = state.next_id;
    state.next_id += 1;
    BlockId(id)
}

/// The next allocation number, which lasts as [`number`]'s does.
fn allocation_number(state: &mut State) -> AllocationId {
    let id = state.next_allocation;
    state.next_allocation += 1;
    AllocationId(id)
}

/// The alignment of a buffer of the pool's usage on `device`, the same for every such buffer.
pub(crate) fn buffer_alignment(device: &ash::Device) -> u64 {
    let buffer = vk::BufferCreateInfo::default()
        .size(GRANULE)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let of = vk::DeviceBufferMemoryRequirements::default().create_info(&buffer);
    let mut needs = vk::MemoryRequirements2::default();
    // SAFETY: the device is live, and the create info valid.
    unsafe { device.get_device_buffer_memory_requirements(&of, &mut needs) };
    needs.memory_requirements.alignment
}

/// Makes an allocation ahead of need of `class`, and has the consumer map it: the allocation, or
/// `Err` where it was not made or not mapped, with the host charge it met where the consumer's
/// limit refused it ([`Limit::HostMemory`]).
fn ahead(core: &Core, class: MemoryClass) -> Result<Allocation, Option<u64>> {
    let started = crate::host_time();
    let id = allocation_number(&mut core.pool.lock());
    let mut allocation = match make_allocation(core, class, ALLOCATION_LEN, None, id, None) {
        Ok(allocation) => allocation,
        Err(Error::Limit(Limit::HostMemory { held, .. })) => return Err(Some(held)),
        Err(_) => return Err(None),
    };
    allocation.made = (started, crate::host_time() - started);
    (core.counters).timed(Part::MakerMake, allocation.len, allocation.made.1, true);
    let (allocation, mapped) = core.pool.map_made(core, allocation, class, false);
    if !mapped {
        free_allocation(core, allocation);
        return Err(None);
    }
    Ok(allocation)
}

/// In the device's making, before the block-maker thread starts: makes each class's first
/// allocation, and has the consumer map each, so the consumer's first
/// blocks of each class are ranges of it as the device is ready, and nothing is allocated beside
/// the consumer's first calls. Where one is not made, the block-maker thread tries again after
/// the class's next take or give-back, or, where the consumer's host-memory limit refused it, once
/// the host charge falls below what it met ([`State::unmade`]).
pub(crate) fn stock(core: &Core) {
    // Made ahead of need, as the block-maker thread's are: counted with them.
    make_ahead_here(Some(Arc::clone(&core.submit_calls)));
    for class in MemoryClass::ALL {
        let made = ahead(core, class);
        let mut state = core.pool.lock();
        match made {
            Ok(allocation) => state.push(allocation),
            Err(limited) => state.unmade(class, limited),
        }
        core.pool.settle(&mut state, class);
        core.pool.age(&state);
    }
    make_ahead_here(None);
}

/// The block-maker thread, until the device's teardown or a quiesce stops it. Off every caller's
/// path, in order: it makes the unit a take waits for ([`Pool::await_unit`]); it takes up each
/// internal asked of it and makes it ([`Internal`]), the device's fixed-size ones ahead of the
/// frees and the makes ahead of need, so an ask made during a make is made after it; it frees one
/// thing given back whose wait is over, an imported or exported block (then it runs an import's
/// release), other memory of the device's own, or an object held for work; it makes an allocation
/// of a class that holds no wholly free unit ([`State::whole`]), having the consumer map it before
/// it joins the pool; and it frees an idle allocation that is due ([`idle_due`]), after the
/// consumer's unmap of it, or a preprocess region or parameter ring block the idle rules of their
/// own give it ([`crate::indirect::Indirect::due`], [`crate::ring::Ring::due`]), or a further
/// staging region that is due ([`crate::submit::Work::idle_region`]). Each pass frees at most one
/// thing given back and then weighs the idle rule, so what is idle goes while releases keep coming,
/// one free a pass of each. Once the device is quiet ([`QUIET_NANOS`]) it frees everything idle,
/// the further staging regions and the ring's idle blocks past the first included, but the reserve
/// of a class that holds a block, and the first staging region while the device holds a block of
/// the pool, and the idle recorders' command buffers over their bound
/// ([`crate::record::Recorders::cut_idle`]), and makes nothing ahead of need until the device's
/// next event. Each of its allocations and frees starts once the submit calls inside the driver as
/// its previous one returned have returned ([`maker_call`]), and what it made is handed on as its
/// call returns. It sleeps until the next change, until what is idle is due by the clock, until the
/// device's events reach the count at which it is due ([`Pool::event`]), or until the device would
/// be quiet. Stopped, it makes nothing more: what is asked of it and not made, the calls that need
/// it make. It ends as a stop however it ends, a panic of what it runs (one of the consumer's
/// [`BlockMappings`] hooks) too ([`Ends`]).
pub(crate) fn run(core: Arc<Core>) {
    let _ends = Ends(&core);
    make_ahead_here(Some(Arc::clone(&core.submit_calls)));
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    BLOCK_MAKER.set(true);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if let MakerTest::Park(park) = &core.maker_test {
        park.wait();
        park.wait();
    }
    let pool = &core.pool;
    let mut state = pool.lock();
    state.maker = Maker::Passing;
    // Since when the oldest imported block given back has waited for its sparse bind ([`bound`]),
    // in nanoseconds of [`host_time`](crate::host_time), where it has: recorded in
    // [`Metrics::sparse_bind_pending_max_nanos`](crate::Metrics::sparse_bind_pending_max_nanos)
    // as it is freed.
    let mut bind_since = None;
    loop {
        // A free whose wait is not over holds, and a retirement round wakes it then.
        let mut held = false;
        if state.stop {
            return;
        }
        // The wakes given before this pass, which it answers; one given later is a reason to look
        // again before sleeping.
        let wakes = state.wakes;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            state.passes_begun += 1;
        }
        pool.age(&state);
        // An ask to free every idle allocation now ([`Pool::free_idle_now`]) made before this
        // pass, which the pass answers where it finds nothing to do.
        let asked = state.free_asked;
        // The device tests' asks for a pass ([`Pool::await_pass`]), answered as `asked` is.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let passes = state.passes_asked;
        // Awake, the thread weighs every event as it looks: none needs to wake it.
        pool.due_events.store(u64::MAX, Ordering::SeqCst);
        // The device's events counted, and whether the device is quiet: no command buffer in
        // flight, and no event for the quiet time since the later of the last event's time and
        // the last command buffer's end. The time is read after the count, so it is no older than
        // the events counted there, however late this pass looks at them.
        let clock = pool.clock();
        let events = pool.events.load(Ordering::SeqCst);
        let calm =
            (pool.last_event.load(Ordering::SeqCst)).max(pool.last_end.load(Ordering::SeqCst));
        let quiet_at = (pool.in_flight() == 0).then(|| calm.saturating_add(QUIET_NANOS));
        let quiet = quiet_at.is_some_and(|at| clock >= at);
        // Between a consumer's replays the thread makes nothing with a device address, and the
        // next event ends that as it ends a quiet time: it wakes the thread.
        let replaying = state.replaying(events);
        let still = quiet || replaying;
        if still != pool.quiet.load(Ordering::SeqCst) {
            pool.quiet.store(still, Ordering::SeqCst);
            // An event counted before the store read the device in use and woke no one: this
            // thread reads it here, and looks again.
            if still && pool.events.load(Ordering::SeqCst) != events {
                pool.quiet.store(false, Ordering::SeqCst);
                continue;
            }
        }
        // A unit a take waits for ([`Pool::await_unit`]) comes before all else, also in the moment
        // the device would be quiet; none while a replay runs. Where the thread cannot make it the
        // take is told, and allocates itself.
        if state.awaited != [0, 0] {
            let charge = core.counters.live(Gauge::HostBytes);
            let awaited = (MemoryClass::ALL.into_iter()).find(|&class| {
                state.awaited[class.index()] > 0 && state.replays == 0 && state.owes(class, charge)
            });
            if let Some(class) = awaited {
                state = make_unit(&core, state, class);
                continue;
            }
            pool.tell(&state);
        }
        if let Some(internal) = (Internal::ALL.into_iter())
            .find(|&i| state.asked[i.index()] && !(replaying && i == Internal::RingBlock))
        {
            // Taken up before the make: an ask made while it runs (the ring asks again once it has
            // this make's block) is a new one, made next.
            state.asked[internal.index()] = false;
            state.making = Some(internal);
            drop(state);
            make_internal(&core, internal);
            state = pool.lock();
            state.making = None;
            pool.changed.notify_all();
            continue;
        }
        // Whether the oldest imported block given back waits for its sparse bind ([`bound`]), or
        // for the submission that settles it ([`crate::settle`]), which no retirement round may
        // follow: the thread looks again within [`BIND_POLL_NANOS`].
        let mut binding = false;
        let mut settling = false;
        // One thing given back a pass, at most: the objects held for work first, which go to the
        // reaper with no free here, so no free of memory holds them; then the owned blocks, then
        // the loose memory. The idle rule takes its turn in the same pass, so idle memory goes
        // while releases keep coming.
        let gave = 'given: {
            let object;
            (state, object) = ripe(
                &core,
                state,
                |state| &mut state.held,
                HELD,
                &mut held,
                |a, b| a.1 < b.1,
                |_| true,
            );
            if let Some(((object, _), _)) = object {
                drop(state);
                // An index goes here, before the gauge falls, so every released index is vacated
                // once nothing waits; an object goes to the reaper.
                match object {
                    Free::TextureIndex(..)
                    | Free::TexelIndex(..)
                    | Free::SamplerIndex(..)
                    | Free::LevelElements(_) => crate::reaper::free(&core, object),
                    _ => core.reaper.give(Job::Free(object)),
                }
                core.counters.fall(Gauge::ReleasesWaiting);
                state = pool.lock();
                state.handing_off_release = false;
                break 'given true;
            }
            let own;
            (state, own) = ripe(
                &core,
                state,
                |state| &mut state.owned,
                OWNED,
                &mut held,
                |_, _| false,
                |given| {
                    binding = !bound(&core, &given.memory);
                    settling = !binding && !core.settle.over(&core, given.made);
                    !binding && !settling
                },
            );
            if binding {
                core.counters.count(Metric::SparseBindReads);
                bind_since.get_or_insert_with(crate::host_time);
            }
            if let Some((given, free)) = own {
                drop(state);
                if let Some(since) = bind_since.take() {
                    (core.counters).bind_pending(crate::host_time().saturating_sub(since));
                }
                let len = given.memory.len;
                free_own(&core, given);
                if let Some(free) = free {
                    free.ended();
                }
                core.counters.fall(Gauge::ReleasesWaiting);
                core.counters.fall_by(Gauge::UnfreedBytes, len);
                state = pool.lock();
                break 'given true;
            }
            if let Some(loose) = state.loose.pop_front() {
                let free = Freeing::begin(pool, &mut state);
                drop(state);
                let bytes = loose.bytes();
                // SAFETY: as given back.
                unsafe { free_loose(&core, loose) };
                free.ended();
                core.counters.fall(Gauge::ReleasesWaiting);
                core.counters.fall_by(Gauge::UnfreedBytes, bytes);
                state = pool.lock();
                break 'given true;
            }
            false
        };
        // Quiet, the device keeps nothing ahead of need until its next event; and while its
        // consumer replays it makes nothing, which could land at the addresses a replay asks for. A
        // class whose last make the consumer's host-memory limit refused waits for the charge to
        // fall below what that make met.
        let charge = core.counters.live(Gauge::HostBytes);
        let wanted =
            (MemoryClass::ALL.into_iter()).find(|&class| !still && state.owes(class, charge));
        if let Some(class) = wanted {
            state = make_unit(&core, state, class);
            continue;
        }
        // The idle rule. Quiet, everything idle is due but the reserve of a class that holds a
        // block; asked to free them now, every idle one but the reserves.
        let pass = match (quiet, asked > state.free_answered) {
            (true, _) => Pass::Quiet,
            (false, true) => Pass::Short,
            (false, false) => Pass::At(Stamp { at: clock, events }),
        };
        let step;
        (state, step) = idle_step(&core, state, pass, &mut held);
        let mut wake = match step {
            Idle::Freed | Idle::Recheck => continue,
            Idle::Wake(wake) => wake,
        };
        if binding || settling {
            wake = wake.min(Wake {
                at: Some(clock.saturating_add(BIND_POLL_NANOS)),
                events: None,
            });
        }
        // A pass that freed memory given back did something: the next looks again, and no ask is
        // answered before a pass that finds nothing to do.
        if gave {
            continue;
        }
        if asked > state.free_answered {
            state.free_answered = asked;
            pool.changed.notify_all();
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if passes > state.passes_answered {
            state.passes_answered = passes;
            pool.changed.notify_all();
        }
        // In use, the device is quiet at `quiet_at` where nothing changes; quiet, the next event
        // wakes the thread ([`Pool::event`]).
        if let Some(at) = quiet_at.filter(|_| !quiet) {
            wake = wake.min(Wake {
                at: Some(at),
                events: None,
            });
        }
        // The event that reaches the count wakes the thread; one counted before the store, which
        // read no count, is read here.
        if let Some(due) = wake.events {
            pool.due_events.store(due, Ordering::SeqCst);
            if pool.events.load(Ordering::SeqCst) >= due {
                continue;
            }
        }
        // A wake given since the pass began, while it had the lock dropped (`ripe`, `idle_step`,
        // a free or a make), met no thread waiting: the next pass answers it. Held from here to the
        // wait, the lock lets no later wake in before the thread waits for it.
        if state.wakes != wakes {
            continue;
        }
        // A pass that holds a free sleeps through no retirement round it has not seen: `held` is
        // set only after `ripe` or `idle_step` stored `awaiting` true and before their `Wait::over`
        // read, so a round before that store is seen by that read, and a round after it takes the
        // lock in `Pool::retired` and wakes the thread, counted.
        pool.awaiting.store(held, Ordering::SeqCst);
        state.maker = Maker::Asleep(state.wakes);
        pool.tell(&state);
        state = match wake.at {
            Some(at) => {
                let timeout = Duration::from_nanos(at.saturating_sub(pool.clock()));
                pool.wait_for(state, timeout)
            }
            None => pool.wait(state),
        };
        state.maker = Maker::Passing;
    }
}

/// On the block-maker thread: makes a unit of `class` ahead of need ([`ahead`]), off the lock
/// `state` holds, puts it in the pool, or notes that it was not made, and tells the takes that
/// wait for it ([`Pool::await_unit`]).
fn make_unit<'a>(
    core: &'a Core,
    mut state: MutexGuard<'a, State>,
    class: MemoryClass,
) -> MutexGuard<'a, State> {
    let pool = &core.pool;
    state.maker = Maker::Making(class);
    drop(state);
    let made = ahead(core, class);
    state = pool.lock();
    state.maker = Maker::Passing;
    match made {
        // Idle from now: the reserve, which the idle rule does not weigh.
        Ok(mut allocation) => {
            allocation.ahead = true;
            state.push(allocation);
            state.limited[class.index()] = None;
        }
        Err(limited) => state.unmade(class, limited),
    }
    pool.settle(&mut state, class);
    pool.changed.notify_all();
    state
}

/// A replay past its first look for its allocation ([`Pool::take_replayed`]), counted in
/// [`State::replays`] as it began: its drop, at every exit of the replay, a `?` or a panic
/// among them, takes it out again and wakes the block-maker thread, which makes ahead of need
/// again once no replay runs and the device's next event came ([`State::replaying`]).
pub(crate) struct Replaying<'a>(&'a Pool);

/// An idle allocation a replay frees ([`Pool::clear`]): its class, its memory, when it went idle,
/// and the wait noted then.
type Met = (MemoryClass, vk::DeviceMemory, Stamp, Wait);

impl Drop for Replaying<'_> {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.replays -= 1;
        self.0.wake(&mut state);
    }
}

/// The block-maker thread's end, however it comes: a stop, or a panic of what it runs, such as one
/// of the consumer's [`BlockMappings`] hooks. The pool is stopped, as a quiesce stops it, so a take
/// is [`Error::Quiesced`]; and nothing asked of the thread waits for it: an internal asked or being
/// made is the asking call's to make ([`Pool::ask`], [`Pool::await_made`]), and the ring's next
/// block the next take's ([`crate::ring::Ring::unasked`]).
struct Ends<'a>(&'a Core);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        let pool = &self.0.pool;
        let mut state = pool.lock();
        state.stop = true;
        state.asked = [false; INTERNALS];
        state.making = None;
        state.maker = Maker::Away;
        pool.changed.notify_all();
        drop(state);
        self.0.ring.unasked();
    }
}

/// [`State::behind`]'s place of the releases held for work in flight.
const HELD: usize = 0;

/// [`State::behind`]'s place of the imported and exported blocks given back.
const OWNED: usize = 1;

/// The oldest entry of a queue of memory given back, taken out where its [`Wait`] is over and
/// `ready` holds for it. If an earlier release arrived while the pool's lock was dropped for
/// the checks, restore the entry in order and let the next pass check the new head. Otherwise
/// an entry still waiting stays first and sets `held`. Only releases can come before it
/// (`earlier`): blocks join at the back. The waits rise by their marks' commits for releases
/// ([`Mark`]), and a later one waits for no less, so no entry behind one that holds is over: the
/// thread, taking one after another, hands on each that is in one round. Where the oldest still
/// waits for a command buffer to be submitted ([`Wait::Commits`]), every entry of the queue waits
/// behind it: their count goes to [`State::behind`] at `slot`, and 0 where the queue is empty or
/// its oldest waits for no submission. For the queue of memory to free ([`OWNED`]), the
/// oldest is a free in flight from the hold of the pool's lock that took it out ([`Freeing`]),
/// which the entry taken out carries; one that goes back ends it with no free.
fn ripe<'a, T>(
    core: &'a Core,
    mut state: MutexGuard<'a, State>,
    queue: fn(&mut State) -> &mut VecDeque<(T, Wait)>,
    slot: usize,
    held: &mut bool,
    earlier: impl Fn(&T, &T) -> bool,
    ready: impl FnOnce(&T) -> bool,
) -> (MutexGuard<'a, State>, Option<(T, Option<Freeing<'a>>)>) {
    let Some((item, mut wait)) = queue(&mut state).pop_front() else {
        state.set_behind(&core.counters, slot, 0);
        return (state, None);
    };
    if slot == HELD {
        state.handing_off_release = state.held.is_empty();
    }
    let free = (slot == OWNED).then(|| state.free_begin(&core.pool.counters));
    core.pool.tell(&state);
    core.pool.awaiting.store(true, Ordering::SeqCst);
    drop(state);
    // The device tests' gate for the releases' queue, where they set one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if slot == HELD {
        meet(&core.pool.held_gate);
    }
    let over = wait.over(core) && ready(&item);
    let mut state = core.pool.lock();
    // A last image holder may have queued an older mark while the lock was dropped.
    // Put the checked release after those marks but before all equal ones, keeping any
    // progress it learned. The insertion advanced state.wakes, so the maker checks
    // the new head before sleeping, even if the checked release was ready too.
    let items = queue(&mut state);
    let before = |(other, _): &(T, Wait)| earlier(other, &item);
    if slot == HELD && items.front().is_some_and(before) {
        let at = items.partition_point(before);
        items.insert(at, (item, wait));
        state.handing_off_release = false;
        return (state, None);
    }
    if over {
        return (
            state,
            Some((item, free.map(|id| Freeing::of(&core.pool, id)))),
        );
    }
    if let Some(id) = free {
        state.free_end(&core.pool.counters, id);
        core.pool.changed.notify_all();
    }
    if slot == HELD {
        state.handing_off_release = false;
    }
    let unsubmitted = matches!(wait, Wait::Commits(_));
    queue(&mut state).push_front((item, wait));
    let behind = match unsubmitted {
        true => queue(&mut state).len() as u64,
        false => 0,
    };
    state.set_behind(&core.counters, slot, behind);
    *held = true;
    (state, None)
}

/// What a step of the idle rule did ([`idle_step`]).
enum Idle {
    /// It freed one thing: command buffers of an idle recorder, a preprocess region,
    /// a parameter ring block, an idle allocation or a staging region.
    Freed,
    /// The selection changed during the wait. The next pass checks its own candidate before
    /// answering a request to free idle memory.
    Recheck,
    /// It freed nothing: the next is due at this wake, or nothing it weighs is idle (no part).
    Wake(Wake),
}

/// One step of the idle rule, both classes, in `pass`: once the device is quiet, it cuts an idle
/// recorder where those hold more command buffers than their bound
/// ([`crate::record::Recorders::cut_idle`]); else it frees a preprocess region that is due
/// ([`crate::indirect::Indirect::due`]); else a parameter ring block past the first that is due
/// ([`crate::ring::Ring::due`]); else the next allocation the rule gives ([`Pool::rule`]) whose
/// wait is over, a class whose next one waits for work moving on to the other and setting `held`;
/// else a staging region that is due ([`crate::submit::Work::idle_region`]): a further one that
/// has had no span live for the quiet time, or at once for a call short of memory, and, once the
/// device is quiet and holds no block of the pool, the first too. The pool's lock is dropped for
/// each free, and to learn whether an allocation's wait is over (`Wait::over`): the allocation goes
/// only where it is still in the idle time whose wait was checked, by its stamp, and the rule
/// still selects it. A change of candidate starts a new pass with that candidate's wait, even
/// where the previous wait has not finished. In the block-maker thread's
/// pass ([`run`]), and in the pass of an allocation that failed for want of memory, on its own
/// thread ([`free_idle_inline`]).
fn idle_step<'a>(
    core: &'a Core,
    mut state: MutexGuard<'a, State>,
    pass: Pass,
    held: &mut bool,
) -> (MutexGuard<'a, State>, Idle) {
    let pool = &core.pool;
    if pass == Pass::Quiet {
        drop(state);
        let cut = core.recorders.cut_idle(core);
        state = pool.lock();
        if cut {
            return (state, Idle::Freed);
        }
    }
    let mut wake = Wake::default();
    match (core.indirect.as_ref()).and_then(|indirect| indirect.due(pass)) {
        Some(Ok(region)) => {
            let free = Freeing::begin(pool, &mut state);
            drop(state);
            // SAFETY: an idle region is in no pending work.
            unsafe { free_loose(core, region.into_loose()) };
            free.ended();
            return (pool.lock(), Idle::Freed);
        }
        Some(Err(due)) => wake = wake.min(due),
        None => {}
    }
    match core.ring.due(pass) {
        Some(Ok(block)) => {
            // Out of the ring: its gauge falls with the ring's blocks, before the free.
            core.counters.fall(Gauge::RingBlocks);
            let free = Freeing::begin(pool, &mut state);
            drop(state);
            // SAFETY: every chunk of the block is free, so no pending work reads it.
            unsafe { free_loose(core, block) };
            free.ended();
            return (pool.lock(), Idle::Freed);
        }
        Some(Err(due)) => wake = wake.min(due),
        None => {}
    }
    let mut gone = None;
    for class in MemoryClass::ALL {
        let due = match pool.rule(&state, class, pass) {
            Rule::Free(memory, _) => {
                let Some((id, since, mut wait)) =
                    (state.find(class, memory)).map(|a| (a.id, a.idle_since, a.wait))
                else {
                    continue;
                };
                pool.awaiting.store(true, Ordering::SeqCst);
                drop(state);
                // The device tests' gate in this window, where they set one.
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                pool.meet_window();
                let over = wait.over(core);
                state = pool.lock();
                // Its idle time is the one the wait was read in while its stamp is the same: a
                // take counts one of the device's events under the lock, so the give-back that
                // makes it idle again stamps a later idle time, with the wait it noted.
                let Some(allocation) = state.find(class, memory) else {
                    return (state, Idle::Recheck);
                };
                if allocation.id != id || allocation.idle_since != since || allocation.live != 0 {
                    return (state, Idle::Recheck);
                }
                allocation.wait = wait;
                // A take elsewhere can make this the reserve or bring the idle bytes below
                // the bound. A returned spill takes priority even over an unfinished wait.
                let Rule::Free(current, cause) = pool.rule(&state, class, pass) else {
                    return (state, Idle::Recheck);
                };
                if current != memory {
                    return (state, Idle::Recheck);
                }
                if !over {
                    *held = true;
                    continue;
                }
                gone = (state.take_out(class, memory)).map(|allocation| (allocation, cause));
                pool.settle(&mut state, class);
                break;
            }
            Rule::KeepUntil(due) => due,
            Rule::Keep => continue,
        };
        wake = wake.min(due);
    }
    let Some((allocation, cause)) = gone else {
        // The first staging region goes only once the device is quiet and holds no block of the
        // pool, read under the pool's lock.
        let first = pass == Pass::Quiet && !state.holds_blocks();
        // Without the pool's lock, which the staging lock is never taken under. A further region's
        // spans retire in a retirement round, which wakes the thread where `held` is set: stored
        // before the region's look at the completed work, as `ripe` stores it.
        drop(state);
        pool.awaiting.store(true, Ordering::SeqCst);
        let region = match core.work.idle_region(core, pass, first, held) {
            Some(Ok(region)) => region,
            Some(Err(due)) => return (pool.lock(), Idle::Wake(wake.min(due))),
            None => return (pool.lock(), Idle::Wake(wake)),
        };
        let mut state = pool.lock();
        let free = Freeing::begin(pool, &mut state);
        drop(state);
        // SAFETY: no copy uses the region, and none can reach it: it is out of the work's hands.
        unsafe { region.free(core) };
        free.ended();
        return (pool.lock(), Idle::Freed);
    };
    let free = Freeing::begin(pool, &mut state);
    pool.changed.notify_all();
    drop(state);
    let (class, len) = (allocation.class, allocation.len);
    free_idle(core, allocation, cause);
    free.ended();
    let mut state = pool.lock();
    state.freed[class.index()].note(len, crate::host_time());
    (state, Idle::Freed)
}

/// A free of the pool's in flight: from the hold of the pool's lock in which what it frees left
/// the pool to the free's end. What it frees: an idle allocation, preprocess region or parameter
/// ring block of the idle rule's ([`idle_step`]), on any thread, or memory given back to the
/// block-maker thread, an imported or exported block or [`Loose`] memory ([`run`]). It ends as it
/// drops, off the pool's lock, counted as memory given back where its `vkFreeMemory` returned
/// ([`ended`](Self::ended)), not where its unmap panicked, and wakes the calls that wait for it
/// ([`Pool::await_frees`]).
struct Freeing<'a> {
    pool: &'a Pool,
    id: u64,
    freed: bool,
}

impl<'a> Freeing<'a> {
    /// One more in flight, under `state`, `pool`'s lock.
    fn begin(pool: &'a Pool, state: &mut State) -> Freeing<'a> {
        let id = state.free_begin(&pool.counters);
        pool.tell(state);
        Freeing::of(pool, id)
    }

    /// The free in flight that `id` numbers ([`State::free_begin`]).
    fn of(pool: &'a Pool, id: u64) -> Freeing<'a> {
        Freeing {
            pool,
            id,
            freed: false,
        }
    }

    /// Its `vkFreeMemory` returned: it ends, counted as memory given back.
    fn ended(mut self) {
        self.freed = true;
    }
}

impl Drop for Freeing<'_> {
    fn drop(&mut self) {
        let mut state = self.pool.lock();
        state.free_end(&self.pool.counters, self.id);
        if self.freed {
            self.pool.frees_done.fetch_add(1, Ordering::Relaxed);
        }
        self.pool.changed.notify_all();
    }
}

/// The pass of an allocation that failed for want of memory ([`allocate_retried`]), on its own
/// thread: a take's or an execution's preprocess region's on the consumer's thread, the block-maker thread's for its makes and each
/// class's first allocation in the device's making. It frees here, at once, what a pass of the
/// block-maker thread that answers an ask frees ([`Pool::free_idle_now`], [`Pass::Short`]), each
/// idle preprocess region and parameter ring block and each idle allocation the idle rule weighs
/// whose wait is over, whatever their age; the reserves stay, and no work is waited for. Each of its frees
/// waits out the submit calls inside the driver as the previous memory call returned, as the
/// block-maker thread's do ([`Paced`]), and counts in [`Pool::frees_done`] as it ends. The caller
/// holds neither the pool's lock nor the work lock, which a step takes to learn what an allocation
/// given back under work waits for (`Wait::over`); each free, and its wait for the submit calls,
/// runs with the pool's lock dropped ([`idle_step`]).
fn free_idle_inline(core: &Core) {
    let _paced = Paced::here(core);
    let mut state = core.pool.lock();
    let mut held = false;
    loop {
        let step;
        (state, step) = idle_step(core, state, Pass::Short, &mut held);
        if let Idle::Wake(_) = step {
            return;
        }
    }
}

/// On the block-maker thread: makes `internal` with the function a call that needs it makes it
/// with, into the part of the device that holds it. A make that fails leaves it unmade: the call
/// that needs it makes it on its own thread, where the allocation may succeed then.
fn make_internal(core: &Arc<Core>, internal: Internal) {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if let MakerTest::Fail = core.maker_test {
        if internal == Internal::RingBlock {
            core.ring.unasked();
            core.ring.meet_park();
        }
        return;
    }
    let _ = match internal {
        Internal::ZeroSource => crate::fill::make(core),
        Internal::RingBlock => core.ring.make_ahead(core),
    };
}

/// Whether the first call of an allocation of `class` failed for want of what a free of the pool's
/// idle allocations gives back: device memory; for a Shared allocation host memory too, its memory
/// being the host's; room under the device's count of allocations
/// ([`Limit::MemoryAllocations`]), which an idle allocation counts against; or room under the
/// consumer's host-memory limit ([`Limit::HostMemory`]), which an idle Shared allocation's bytes
/// count against.
fn short(class: MemoryClass, error: &Error) -> bool {
    match error {
        Error::Vulkan { result, .. } => {
            *result == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                || (class == MemoryClass::Shared && *result == vk::Result::ERROR_OUT_OF_HOST_MEMORY)
        }
        Error::Limit(limit) => matches!(
            limit,
            Limit::MemoryAllocations { .. } | Limit::HostMemory { .. }
        ),
        _ => false,
    }
}

/// Takes `bytes` more of the host charge ([`Gauges::host_bytes`](crate::Gauges::host_bytes)) where
/// it stays within the consumer's limit
/// ([`DeviceOptions::host_memory_limit`](crate::DeviceOptions::host_memory_limit)), in one atomic
/// step, so two allocations made at once never both pass it. The caller gives the bytes back where
/// its allocation fails, and the allocation's free gives them back once it is made.
///
/// Err: [`Limit::HostMemory`], with the charge it met, the charge unchanged.
fn charge_host(core: &Core, bytes: u64) -> Result<(), Error> {
    let limit = core.host_memory_limit;
    (core.counters)
        .rise_by_within(Gauge::HostBytes, bytes, limit)
        .map_err(|held| {
            Error::Limit(Limit::HostMemory {
                limit,
                held,
                len: bytes,
            })
        })
}

/// `call`, one `vkAllocateMemory` of memory that `class` says is the device's or the host's, made
/// once more where it fails for want of memory (out of device memory, a Shared allocation's out
/// of host memory too, the device's count of allocations reached, or a Shared allocation's
/// refused by the consumer's host-memory limit) and a free of the pool's gives some back. The
/// pool's idle allocations whose work completed are freed first, at once, on this thread
/// ([`free_idle_inline`]): each class's reserve stays, and no work is waited for, so memory that
/// work in flight holds is not given back. Then the frees of the pool's that another thread has in
/// flight are waited for ([`Pool::await_frees`]): of idle memory, or of memory given back to the
/// block-maker thread. Where any free of the pool's ended after the first call began
/// ([`Pool::frees_done`], read before it), its own pass's, one in flight as it failed, or one that
/// ended between, the call is made once more
/// ([`Metrics::allocation_retries`](crate::Metrics::allocation_retries)), and its result is the
/// answer. Where none did, no second call is made. The caller holds neither the pool's lock nor
/// the work lock, nor the lock of the idle preprocess regions or the parameter ring, which that
/// free takes.
pub(crate) fn allocate_retried(
    core: &Core,
    class: MemoryClass,
    mut call: impl FnMut() -> Result<vk::DeviceMemory, Error>,
) -> Result<vk::DeviceMemory, Error> {
    // The frees done before the first call: one that ends after it gives this call its second.
    let done = core.pool.frees_done();
    let result = call();
    if !result.as_ref().is_err_and(|error| short(class, error)) {
        return result;
    }
    // The device tests' gate between the failure and the pass, where they set one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    meet(&core.pool.failed);
    free_idle_inline(core);
    if !core.pool.await_frees(done) {
        return result;
    }
    core.counters.count(Metric::AllocationRetries);
    let result = call();
    if result.is_ok() {
        core.counters.count(Metric::AllocationRetriesMade);
    }
    result
}

/// [`allocate`] of `info` in its own type, the first, and for Private memory, where that type is
/// out of device memory, of each other type `bits` allows in the device's order until one is not:
/// the spill the plan decided, on the allocation's own error and never a budget poll. Returns the
/// memory and whether it spilled. Each call is counted at `site`, where it names one.
///
/// A call of a Shared allocation, and a spill's call, holds host memory: each such call takes
/// `bytes`, the allocation's bytes in its gauges, more of the host charge before the driver is
/// called, where the charge stays within the consumer's limit ([`charge_host`]), and gives them
/// back where it fails; the allocation's free gives them back once it is made. A Private
/// allocation in its own type takes none. A spill's call the limit refuses ends the walk, as the
/// call of every type after it would take the same bytes, and its refusal
/// ([`Limit::HostMemory`]) is the allocation's answer.
///
/// Where the first call fails for want of memory it is made once more after a free of the pool's
/// ([`allocate_retried`]), and only where that fails too does the allocation spill or fail. The
/// caller holds neither the pool's lock nor the work lock.
///
/// # Safety
///
/// As [`allocate`], for every type `bits` allows.
pub(crate) unsafe fn allocate_spilling(
    core: &Core,
    class: MemoryClass,
    bits: u32,
    info: &vk::MemoryAllocateInfo<'_>,
    bytes: u64,
    site: Option<Site>,
) -> Result<(vk::DeviceMemory, bool), Error> {
    let out = |result: &Result<vk::DeviceMemory, Error>| {
        result.as_ref().is_err_and(Error::is_out_of_device_memory)
    };
    let first = info.memory_type_index;
    #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
    let max = core.max_allocations;
    // The device tests' device at its count: their lower cap, where they set one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let max = core.spill_max_allocations();
    // A call of `info`, a spill's or one in the first type: its host charge taken first, and
    // given back where the allocation fails.
    let call = |info: &vk::MemoryAllocateInfo<'_>, spill: bool| {
        let charge = match class == MemoryClass::Shared || spill {
            true => bytes,
            false => 0,
        };
        charge_host(core, charge)?;
        // The device tests' full device fails the first type before the driver is called.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let failed = (!spill).then(|| core.fails_first(class)).flatten();
        #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
        let failed = None;
        let made = match failed {
            Some(error) => Err(error),
            // SAFETY: the caller's, for every type `bits` allows.
            None => unsafe { allocate(&core.device, &core.counters, max, info, site) },
        };
        if made.is_err() {
            core.counters.fall_by(Gauge::HostBytes, charge);
        }
        made
    };
    let mut result = allocate_retried(core, class, || call(info, false));
    if class == MemoryClass::Shared {
        return result.map(|memory| (memory, false));
    }
    for index in (0..u32::BITS).filter(|&index| index != first && bits & (1 << index) != 0) {
        if !out(&result) {
            break;
        }
        let mut next = *info;
        next.memory_type_index = index;
        result = call(&next, true);
        if let Ok(memory) = result {
            return Ok((memory, true));
        }
    }
    result.map(|memory| (memory, false))
}

/// `vkAllocateMemory`, every allocation the runtime makes: one more live allocation in
/// `counters`' blocks gauge, refused with [`Limit::MemoryAllocations`] before the driver is called
/// where `max`, the device's `maxMemoryAllocationCount`, are live. Each free falls the gauge. The
/// call's time is counted on the block-maker thread or on the consumer's, and on the consumer's
/// at `site` too, where the call names one. On the block-maker thread it is a [`maker_call`].
///
/// # Safety
///
/// `info` is valid for `device`.
pub(crate) unsafe fn allocate(
    device: &ash::Device,
    counters: &Counters,
    max: u32,
    info: &vk::MemoryAllocateInfo<'_>,
    site: Option<Site>,
) -> Result<vk::DeviceMemory, Error> {
    if !counters.rise_below(Gauge::Blocks, u64::from(max)) {
        return Err(Error::Limit(Limit::MemoryAllocations { max }));
    }
    let (allocated, nanos) = maker_call(|| {
        let start = crate::host_time();
        // SAFETY: the caller's.
        let allocated = unsafe { device.allocate_memory(info, None) };
        (allocated, crate::host_time().saturating_sub(start))
    });
    let maker = on_maker();
    counters.allocation_time(nanos, maker);
    if let (false, Some(site)) = (maker, site) {
        counters.site_allocation(site, info.allocation_size, nanos);
    }
    allocated.map_err(|result| {
        counters.fall(Gauge::Blocks);
        Error::Vulkan {
            call: "vkAllocateMemory",
            result,
        }
    })
}

/// Makes an allocation of `len` bytes of `class` with device addresses, its number, the
/// `VkBuffer` with every buffer usage that spans it and that buffer's address, mapped whole if
/// Shared, its free ranges all of it. Nothing of the runtime writes its bytes, and a Shared
/// allocation's pages become resident as they are first written. Its bytes are undefined. Counted
/// at `site`, where it names one.
///
/// On a device with capture and replay ([`Core::capture_replay`]) the memory and the buffer are
/// made with the capture-replay flags, and the allocation keeps their opaque capture addresses;
/// `replay` asks for those of an earlier one ([`Pool::take_replayed`]), and is `None` on any other
/// device.
///
/// Err: what the allocation, the bind or the map returns; [`Limit::AllocationAddress`] where the
/// device placed the buffer's address off a multiple of [`BASE_ADDRESS`], the allocation freed.
fn make_allocation(
    core: &Core,
    class: MemoryClass,
    len: u64,
    site: Option<Site>,
    id: AllocationId,
    replay: Option<Opaque>,
) -> Result<Allocation, Error> {
    let device = &core.device;
    let asked = replay.unwrap_or_default();
    let mut buffer_at =
        vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(asked.buffer);
    let mut memory_at =
        vk::MemoryOpaqueCaptureAddressAllocateInfo::default().opaque_capture_address(asked.memory);
    let (create, allocate) = match core.capture_replay.is_ok() {
        true => (crate::replay::POOL_BUFFER, crate::replay::POOL_MEMORY),
        false => Default::default(),
    };
    let mut info = vk::BufferCreateInfo::default()
        .flags(create)
        .size(len)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    if replay.is_some() {
        info = info.push_next(&mut buffer_at);
    }
    // SAFETY: the device is live, and the create info valid: `len` is at most its
    // `maxBufferSize`.
    let buffer =
        unsafe { device.create_buffer(&info, None) }.map_err(Error::vulkan("vkCreateBuffer"))?;
    // SAFETY: the buffer is the device's.
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut flags = vk::MemoryAllocateFlagsInfo::default()
        .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS | allocate);
    let mut allocate_info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size.max(len))
        .memory_type_index(core.memory_type(class))
        .push_next(&mut flags);
    if replay.is_some() {
        allocate_info = allocate_info.push_next(&mut memory_at);
    }
    let bits = requirements.memory_type_bits;
    // SAFETY: the floor chose the memory type for buffers of this usage on this device, and
    // `bufferDeviceAddress` is enabled; a spill takes a type the buffer's requirements allow.
    let (memory, spilled) =
        match unsafe { allocate_spilling(core, class, bits, &allocate_info, len, site) } {
            Ok(made) => made,
            Err(error) => {
                // SAFETY: the buffer is unused.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        };
    let mut allocation = Allocation {
        id,
        class,
        memory,
        buffer,
        address: 0,
        opaque: Opaque::default(),
        len,
        mapping: None,
        device_local: !spilled && core.device_local & (1 << core.memory_type(class)) != 0,
        spilled,
        free: Ranges::new(len),
        live: 0,
        placed: 0,
        texture: false,
        idle_since: core.pool.stamp(),
        made: (0, 0),
        wait: Wait::Progress(0),
        retiring: false,
        reused: false,
        ahead: false,
    };
    core.counters.count(Metric::BlocksMade);
    core.counters.allocated(len);
    if class == MemoryClass::Private {
        core.counters.made_private(len);
    }
    if core.pool.lock().freed[class.index()].remade(len, crate::host_time()) {
        (core.counters).remade_after_free(class == MemoryClass::Shared);
    }
    core.counters.rise_by(class.allocation_gauge(), len);
    if spilled {
        core.counters.rise_by(Gauge::SpilledBytes, len);
    }
    // SAFETY: the memory is of a type the buffer's requirements allow, at least their size, and
    // nothing else is bound to the buffer.
    if let Err(result) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        free_allocation(core, allocation);
        return Err(Error::Vulkan {
            call: "vkBindBufferMemory",
            result,
        });
    }
    let of = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the buffer has device-address usage and is bound.
    allocation.address = unsafe { device.get_buffer_device_address(&of) };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    {
        allocation.address += core.placed_past;
    }
    if core.capture_replay.is_ok() {
        let from = vk::DeviceMemoryOpaqueCaptureAddressInfo::default().memory(memory);
        // SAFETY: `bufferDeviceAddress` (the floor's) and `bufferDeviceAddressCaptureReplay`
        // (`Core::capture_replay`) are enabled, the device has one physical device, the buffer is
        // bound and was made with its capture-replay flag, and the memory with
        // `DEVICE_ADDRESS` and its own (`VUID-vkGetBufferOpaqueCaptureAddress-None-03326`,
        // `-pInfo-10725`, `-device-03327`, `VUID-VkBufferDeviceAddressInfo-buffer-02601`;
        // `VUID-vkGetDeviceMemoryOpaqueCaptureAddress-None-03334`, `-pInfo-10727`,
        // `VUID-VkDeviceMemoryOpaqueCaptureAddressInfo-memory-03336`).
        allocation.opaque = unsafe {
            Opaque {
                buffer: device.get_buffer_opaque_capture_address(&of),
                memory: device.get_device_memory_opaque_capture_address(&from),
            }
        };
    }
    (core.spans).made(
        buffer,
        allocation.address,
        len,
        RangeKind::Allocation(id, class),
    );
    if !allocation.address.is_multiple_of(BASE_ADDRESS) {
        let address = allocation.address;
        free_allocation(core, allocation);
        return Err(Error::Limit(Limit::AllocationAddress { class, address }));
    }
    if class == MemoryClass::Shared {
        // SAFETY: the memory type is host-visible, and the memory is not mapped.
        let mapped = unsafe {
            device.map_memory(
                allocation.memory,
                0,
                vk::WHOLE_SIZE,
                vk::MemoryMapFlags::empty(),
            )
        };
        match mapped {
            Ok(pointer) => allocation.mapping = NonNull::new(pointer.cast::<u8>()).map(Mapping),
            Err(result) => {
                free_allocation(core, allocation);
                return Err(Error::Vulkan {
                    call: "vkMapMemory",
                    result,
                });
            }
        }
    }
    Ok(allocation)
}

/// The memory requirements of an import's buffer of `len` bytes for `handle`.
pub(crate) fn import_requirements(
    core: &Core,
    len: u64,
    handle: vk::ExternalMemoryHandleTypeFlags,
) -> vk::MemoryRequirements {
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
    let buffer = vk::BufferCreateInfo::default()
        .size(len)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external);
    let of = vk::DeviceBufferMemoryRequirements::default().create_info(&buffer);
    let mut needs = vk::MemoryRequirements2::default();
    // SAFETY: the device is live, and the create info valid: `len` is at most its
    // `maxBufferSize`, and its buffers import `handle` ([`crate::import`]).
    unsafe {
        core.device
            .get_device_buffer_memory_requirements(&of, &mut needs)
    };
    needs.memory_requirements
}

/// Why an import's block was not made.
pub(crate) enum ImportFailed {
    /// Nothing was imported: the buffer, or `vkAllocateMemory` (or the count of allocations ahead
    /// of it), failed. The handle is still the caller's.
    Before(Error),
    /// The import was made, then freed, with the handle it took: binding the buffer, or the
    /// block's numbers, failed.
    After(Error),
}

impl ImportFailed {
    pub(crate) fn error(self) -> Error {
        match self {
            ImportFailed::Before(error) | ImportFailed::After(error) => error,
        }
    }
}

/// Makes an import's block of `block_len` bytes: a buffer of `info`'s length, which is that or
/// more, for `handle`, the import `info` asks
/// for (counted against the device's allocations, [`allocate`]), bound to the buffer at its first
/// byte, the buffer's address, and its numbers: the block's, and its allocation's, which no hook
/// is told of. `mapping` is the host address of its bytes, where the consumer imported them by
/// address. `own` is [`Own::Import`] for the consumer's import, Shared as Metal's no-copy buffers
/// are, counted in the imports gauge; or [`Own::Surface`] for a dma-buf surface's buffer
/// ([`crate::Surface::buffer`]), Private as an export is, counted in the surface gauges.
///
/// # Safety
///
/// `info` is a valid import of `handle` into a type its buffers can use.
pub(crate) unsafe fn import(
    core: &Core,
    info: &vk::MemoryAllocateInfo<'_>,
    block_len: u64,
    handle: vk::ExternalMemoryHandleTypeFlags,
    mapping: Option<Mapping>,
    own: Own,
) -> Result<Memory, ImportFailed> {
    let device = &core.device;
    let len = info.allocation_size;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
    let buffer = vk::BufferCreateInfo::default()
        .size(len)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external);
    // SAFETY: as for `import_requirements`.
    let buffer = unsafe { device.create_buffer(&buffer, None) }.map_err(|result| {
        ImportFailed::Before(Error::Vulkan {
            call: "vkCreateBuffer",
            result,
        })
    })?;
    // SAFETY: the caller's.
    let memory = match unsafe { allocate(device, &core.counters, core.max_allocations, info, None) }
    {
        Ok(memory) => memory,
        Err(error) => {
            // SAFETY: `buffer` is unused.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(ImportFailed::Before(error));
        }
    };
    let undo = |error: Error| {
        // SAFETY: nothing uses the buffer or the memory.
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        core.counters.fall(Gauge::Blocks);
        ImportFailed::After(error)
    };
    // SAFETY: the memory is of a type the buffer can use, and at least its size
    // ([`crate::import`] checks both), and no other buffer is bound to it.
    if let Err(result) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        return Err(undo(Error::Vulkan {
            call: "vkBindBufferMemory",
            result,
        }));
    }
    let (id, allocation) = core.pool.own_numbers();
    // SAFETY: the buffer has device-address usage and is bound.
    let address = unsafe { address_of(core, buffer) };
    let class = match own {
        Own::Import { .. } => {
            core.counters.imported(len);
            MemoryClass::Shared
        }
        _ => {
            core.counters.rise(Gauge::SurfaceBuffers);
            #[cfg(unix)]
            core.counters.surface_imported(len);
            MemoryClass::Private
        }
    };
    Ok(Memory {
        id,
        class,
        len: block_len,
        allocation,
        memory,
        base: 0,
        buffer,
        address,
        mapping,
        device_local: core.device_local & (1 << info.memory_type_index) != 0,
        spilled: false,
        own: Some(own),
    })
}

/// The device address of `buffer`'s first byte.
///
/// # Safety
///
/// `buffer` is `core`'s, made with device-address usage, and bound to memory unless it is sparse
/// (`VUID-VkBufferDeviceAddressInfo-buffer-02600`).
pub(crate) unsafe fn address_of(core: &Core, buffer: vk::Buffer) -> u64 {
    let of = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the caller's.
    unsafe { core.device.get_buffer_device_address(&of) }
}

/// The opaque capture address of `buffer`.
///
/// # Safety
///
/// As for [`address_of`]; `buffer` was made for capture and replay, on a device made with that
/// feature.
#[cfg(unix)]
pub(crate) unsafe fn opaque_address_of(core: &Core, buffer: vk::Buffer) -> u64 {
    let of = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the caller's.
    unsafe { core.device.get_buffer_opaque_capture_address(&of) }
}

/// Makes the sparse buffer dma-bufs' imports are bound into ([`crate::import::Sparse`]): `len`
/// bytes of the floor's usage, for dma-bufs, made with `flags`, bound to nothing yet; at the opaque
/// capture address `opaque`, where the caller replays one.
///
/// Err: [`Error::Vulkan`] where the buffer cannot be made.
///
/// # Safety
///
/// `flags` hold `VK_BUFFER_CREATE_SPARSE_BINDING_BIT`, the device was made with the features they
/// ask and imports a dma-buf for such buffers ([`crate::import::binds_dma_bufs`]), they hold the
/// capture-replay flag where `opaque` is `Some`
/// (`VUID-VkBufferCreateInfo-opaqueCaptureAddress-03337`), and `len` is at most the device's
/// `maxBufferSize`.
#[cfg(unix)]
pub(crate) unsafe fn sparse_buffer(
    core: &Core,
    len: u64,
    flags: vk::BufferCreateFlags,
    opaque: Option<u64>,
) -> Result<vk::Buffer, Error> {
    let device = &core.device;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut at = vk::BufferOpaqueCaptureAddressCreateInfo::default()
        .opaque_capture_address(opaque.unwrap_or_default());
    let mut info = vk::BufferCreateInfo::default()
        .flags(flags)
        .size(len)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external);
    if opaque.is_some() {
        info = info.push_next(&mut at);
    }
    // SAFETY: the caller's.
    unsafe { device.create_buffer(&info, None) }.map_err(Error::vulkan("vkCreateBuffer"))
}

/// Imports one dma-buf of an import over several, `info`'s, with no buffer: counted against the
/// device's allocations ([`allocate`]) and in the imports gauge.
///
/// # Safety
///
/// `info` is a valid import of a dma-buf.
#[cfg(unix)]
pub(crate) unsafe fn import_chunk(
    core: &Core,
    info: &vk::MemoryAllocateInfo<'_>,
) -> Result<vk::DeviceMemory, Error> {
    // SAFETY: the caller's.
    let memory = unsafe {
        allocate(
            &core.device,
            &core.counters,
            core.max_allocations,
            info,
            None,
        )
    }?;
    core.counters.imported(info.allocation_size);
    Ok(memory)
}

/// Frees a chunk's import that no block holds: an import over several dma-bufs that failed past
/// it, before its bind.
///
/// # Safety
///
/// Nothing is bound to `memory`, an import of `bytes`, and nothing uses it.
#[cfg(unix)]
pub(crate) unsafe fn free_chunk(core: &Core, memory: vk::DeviceMemory, bytes: u64) {
    // SAFETY: the caller's.
    unsafe { core.device.free_memory(memory, None) };
    core.counters.fall(Gauge::Blocks);
    core.counters.import_freed(bytes);
}

/// What [`sparse_block`] and [`bound_block`] make a block of `len` bytes of: the sparse buffer, its
/// chunks' imports in order with their lengths, the memory type they are of, the buffer's bind, and
/// the block's numbers.
#[cfg(unix)]
pub(crate) struct SparseParts {
    pub(crate) buffer: vk::Buffer,
    pub(crate) len: u64,
    pub(crate) chunks: Vec<(vk::DeviceMemory, u64)>,
    pub(crate) index: u32,
    pub(crate) bound: Bound,
    pub(crate) numbers: (BlockId, AllocationId),
}

/// The block of a dma-buf's one import whose buffer is a sparse one ([`Own::Import`]'s `bound`):
/// as an import with a plain buffer ([`import`]) in all but its buffer, its memory the import's,
/// which an image over it binds in.
#[cfg(unix)]
pub(crate) fn bound_block(core: &Arc<Core>, parts: SparseParts, release: Option<Release>) -> Block {
    let SparseParts {
        buffer,
        len,
        chunks,
        index,
        bound,
        numbers: (id, allocation),
    } = parts;
    let (memory, bytes) = chunks.first().copied().unwrap_or_default();
    let memory = Memory {
        id,
        class: MemoryClass::Shared,
        len,
        allocation,
        memory,
        base: 0,
        buffer,
        // SAFETY: the buffer has device-address usage, and it is sparse.
        address: unsafe { address_of(core, buffer) },
        mapping: None,
        device_local: core.device_local & (1 << index) != 0,
        spilled: false,
        own: Some(Own::Import {
            handle: crate::ImportHandle::DmaBuf,
            memory_type: index,
            bytes,
            bound: Ok(bound),
        }),
    };
    Block::imported(memory, Arc::clone(core), release)
}

/// The block of an import over several dma-bufs: Shared, as an import is, over the sparse buffer
/// from its first byte, at the buffer's device address, never mapped. Each chunk is a block of its
/// own under it ([`Block::_chunks`]), of the same numbers, its memory and no buffer, the last one
/// holding `release`.
#[cfg(unix)]
pub(crate) fn sparse_block(
    core: &Arc<Core>,
    parts: SparseParts,
    release: Option<Release>,
) -> Block {
    let SparseParts {
        buffer,
        len,
        chunks,
        index,
        bound,
        numbers: (id, allocation),
    } = parts;
    // SAFETY: the buffer has device-address usage, and it is sparse. Its addresses run over its
    // whole size (`VUID-VkDeviceAddress-size-11364`), across its chunks.
    let address = unsafe { address_of(core, buffer) };
    let device_local = core.device_local & (1 << index) != 0;
    let memory =
        |memory: vk::DeviceMemory, len: u64, buffer: vk::Buffer, address: u64, own: Own| Memory {
            id,
            class: MemoryClass::Shared,
            len,
            allocation,
            memory,
            base: 0,
            buffer,
            address,
            mapping: None,
            device_local,
            spilled: false,
            own: Some(own),
        };
    let chunk = |(memory_of, chunk_len): (vk::DeviceMemory, u64), release: Option<Release>| {
        let held = memory(memory_of, chunk_len, vk::Buffer::null(), 0, Own::Chunk);
        Block::imported(held, Arc::clone(core), release)
    };
    let bytes = chunks.iter().map(|&(_, bytes)| bytes).sum();
    let chunks = match chunks.split_last() {
        Some((&last, before)) => (before.iter())
            .map(|&before| chunk(before, None))
            .chain(std::iter::once(chunk(last, release)))
            .collect(),
        None => Vec::new(),
    };
    let own = Own::Sparse { bytes, bound };
    let memory = memory(vk::DeviceMemory::null(), len, buffer, address, own);
    note(core, &memory);
    Block {
        memory,
        core: Arc::clone(core),
        release: Mutex::new(None),
        made: 0,
        _under: None,
        _chunks: chunks,
        addressed: None,
        unseen_writers: AtomicBool::new(false),
        aliases: None,
        #[cfg(unix)]
        dma_buf: None,
    }
}

/// The allocate flags of every allocation of a payload that another allocation of the device may
/// make or import: each export's allocation ([`export`], [`export_surface`], a dma-buf surface's),
/// and each import of a dma-buf or of host memory, a texture's own import of a block's dma-buf
/// included. Device addresses, which an import's buffer needs
/// (`VUID-vkBindBufferMemory-bufferDeviceAddress-03339`). Vulkan lets one payload be imported many
/// times into one device, and has an import fail with `VK_ERROR_INVALID_EXTERNAL_HANDLE` where the
/// handle and its payload do not give a valid memory object "when used as allowed according to its
/// allocation parameters"; so each allocation of one payload in one device asks the same flags,
/// these.
pub(crate) fn payload_flags() -> vk::MemoryAllocateFlagsInfo<'static> {
    vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS)
}

/// Makes an export's block: a buffer of `len` bytes rounded up to 64 KiB, as a take's are, that
/// exports `handle`, its dedicated allocation in the Private memory type, exportable as `handle`
/// (counted against the device's allocations, [`allocate`]), bound at its first byte, the
/// buffer's address, and its numbers: the block's, and its allocation's, which no hook is told
/// of. Private; never mapped. With it, the allocation's size, which an import of
/// the handle names.
///
/// Err: [`Limit::BlockLen`] past the device's longest allocation or buffer; [`Limit::ExportType`]
/// where the buffer's memory requirements do not list the Private type;
/// [`Limit::MemoryAllocations`]; [`Error::Vulkan`] where the buffer, the
/// allocation or its binding fails.
///
/// # Safety
///
/// The device's buffers export `handle` with the floor's usage, its extensions enabled
/// ([`crate::export`]).
pub(crate) unsafe fn export(
    core: &Core,
    len: u64,
    handle: crate::ExportHandle,
) -> Result<(Memory, u64), Error> {
    let device = &core.device;
    let handle_type = handle.vk();
    let len = round(len, GRANULE, core.max_block_len)?;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
    let info = vk::BufferCreateInfo::default()
        .size(len)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external);
    // SAFETY: `len` is at most `maxBufferSize` (`round`), and the buffers export `handle` (the
    // caller's).
    let buffer =
        unsafe { device.create_buffer(&info, None) }.map_err(Error::vulkan("vkCreateBuffer"))?;
    let destroy = || {
        // SAFETY: nothing uses the buffer.
        unsafe { device.destroy_buffer(buffer, None) }
    };
    // SAFETY: the buffer is live.
    let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let index = core.memory_type(MemoryClass::Private);
    if needs.memory_type_bits & (1 << index) == 0 {
        destroy();
        return Err(Error::Limit(Limit::ExportType {
            handle,
            listed: Some(needs.memory_type_bits),
        }));
    }
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let mut flags = payload_flags();
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(needs.size)
        .memory_type_index(index)
        .push_next(&mut export)
        .push_next(&mut dedicated)
        .push_next(&mut flags);
    let started = crate::host_time();
    // SAFETY: a dedicated allocation of the buffer's size in a type it lists, exportable as a
    // handle its buffers export.
    let memory =
        match unsafe { allocate(device, &core.counters, core.max_allocations, &info, None) } {
            Ok(memory) => memory,
            Err(error) => {
                destroy();
                return Err(error);
            }
        };
    let nanos = crate::host_time() - started;
    (core.counters).timed(Part::ExportAllocation, needs.size, nanos, true);
    let undo = |error: Error| {
        // SAFETY: nothing uses the buffer or the memory.
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        core.counters.fall(Gauge::Blocks);
        error
    };
    // SAFETY: the memory is the buffer's dedicated allocation, of its size and a type it lists.
    if let Err(result) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        return Err(undo(Error::Vulkan {
            call: "vkBindBufferMemory",
            result,
        }));
    }
    let (id, allocation) = core.pool.own_numbers();
    let address = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the buffer has device-address usage and is bound.
    let address = unsafe { device.get_buffer_device_address(&address) };
    core.counters.exported(needs.size);
    let memory = Memory {
        id,
        class: MemoryClass::Private,
        len,
        allocation,
        memory,
        base: 0,
        buffer,
        address,
        mapping: None,
        device_local: core.device_local & (1 << index) != 0,
        spilled: false,
        own: Some(Own::Export {
            handle,
            bytes: needs.size,
        }),
    };
    Ok((memory, needs.size))
}

/// Makes a surface's allocation in place ([`crate::surface`]): `len` bytes rounded up to 64 KiB
/// of memory type `index`, exportable as `handle`, with device addresses, counted against the
/// device's allocations ([`allocate`]), and its numbers: an opaque handle's, dedicated to nothing,
/// which the surface's plane images are bound in, or, where `dedicated` names an image, a
/// dma-buf's of the consumer's modifiers, dedicated to that one image
/// (`VkMemoryDedicatedAllocateInfo`). It holds no buffer: its block's buffer is null and its
/// address 0. An opaque surface's buffer, where the consumer asks for one, is bound in it later
/// ([`surface_view`]). Counted as an export; its `vkAllocateMemory` timed in
/// [`Metrics::surface_allocations`](crate::Metrics::surface_allocations).
///
/// Err: [`Limit::BlockLen`] past the device's longest allocation; [`Limit::MemoryAllocations`];
/// [`Error::Vulkan`] where the allocation fails.
///
/// # Safety
///
/// Every image bound in it is made for `handle`; without `dedicated`, none requires an
/// allocation of its own, and with it, that image alone is bound in it, at its first byte.
pub(crate) unsafe fn export_surface(
    core: &Core,
    len: u64,
    index: u32,
    handle: crate::ExportHandle,
    dedicated: Option<vk::Image>,
) -> Result<Memory, Error> {
    let device = &core.device;
    let len = round(len, GRANULE, core.max_block_len)?;
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle.vk());
    let mut image = vk::MemoryDedicatedAllocateInfo::default();
    // A buffer bound in it later takes a device address
    // (`VUID-vkBindBufferMemory-bufferDeviceAddress-03339`).
    let mut flags = payload_flags();
    let mut info = vk::MemoryAllocateInfo::default()
        .allocation_size(len)
        .memory_type_index(index)
        .push_next(&mut export)
        .push_next(&mut flags);
    if let Some(dedicated) = dedicated {
        image = image.image(dedicated);
        info = info.push_next(&mut image);
    }
    let started = crate::host_time();
    // SAFETY: the caller's; the type is the images'.
    let memory = unsafe { allocate(device, &core.counters, core.max_allocations, &info, None) }?;
    let nanos = crate::host_time() - started;
    (core.counters).timed(Part::SurfaceAllocation, len, nanos, true);
    let (id, allocation) = core.pool.own_numbers();
    core.counters.exported(len);
    Ok(Memory {
        id,
        class: MemoryClass::Private,
        len,
        allocation,
        memory,
        base: 0,
        buffer: vk::Buffer::null(),
        address: 0,
        mapping: None,
        device_local: core.device_local & (1 << index) != 0,
        spilled: false,
        own: Some(Own::Export { handle, bytes: len }),
    })
}

/// Makes an opaque surface's buffer ([`crate::Surface::buffer`]) on its allocation, which `under`
/// holds: a buffer of the allocation's length that names `handle`, bound at its first byte, its
/// address, and its numbers, which no hook is told of. Private and never mapped, as the
/// allocation is; it frees no memory, and holds `under` until it is given back, which then goes
/// back after it. Counted in the surface buffers gauge.
///
/// Err: [`Limit::ExportType`] where the buffer's memory requirements do not list the
/// allocation's type `index`, ask more than its length or require an allocation of its own;
/// [`Error::Vulkan`] where the buffer or its binding fails.
///
/// # Safety
///
/// `under` is an opaque surface's allocation ([`export_surface`]) of type `index`, exportable as
/// `handle`.
pub(crate) unsafe fn surface_view(
    core: &Arc<Core>,
    under: &Arc<Block>,
    handle: crate::ExportHandle,
    index: u32,
) -> Result<Block, Error> {
    let device = &core.device;
    let len = under.memory.len;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle.vk());
    let info = vk::BufferCreateInfo::default()
        .size(len)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external);
    // SAFETY: `len` is the allocation's, at most `maxBufferSize` (`export_surface` rounds it), and
    // the device's buffers export `handle` (`crate::Device::new_exported_surface` checked it).
    let buffer =
        unsafe { device.create_buffer(&info, None) }.map_err(Error::vulkan("vkCreateBuffer"))?;
    let destroy = || {
        // SAFETY: nothing uses the buffer.
        unsafe { device.destroy_buffer(buffer, None) }
    };
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut needs = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    let of = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
    // SAFETY: the buffer is live.
    unsafe { device.get_buffer_memory_requirements2(&of, &mut needs) };
    let needs = needs.memory_requirements;
    // A buffer that requires an allocation of its own is bound in no other
    // (`VUID-vkBindBufferMemory-buffer-01444`).
    if needs.memory_type_bits & (1 << index) == 0
        || needs.size > len
        || dedicated.requires_dedicated_allocation != vk::FALSE
    {
        destroy();
        return Err(Error::Limit(Limit::ExportType {
            handle,
            listed: Some(needs.memory_type_bits),
        }));
    }
    // SAFETY: the allocation is of a type the buffer lists, at least its size, dedicated to
    // nothing, made with device addresses and exportable as a handle the buffer names
    // (`VUID-vkBindBufferMemory-memory-02726`); an offset of 0 meets every alignment.
    if let Err(result) = unsafe { device.bind_buffer_memory(buffer, under.memory.memory, 0) } {
        destroy();
        return Err(Error::Vulkan {
            call: "vkBindBufferMemory",
            result,
        });
    }
    let (id, allocation) = core.pool.own_numbers();
    let address = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the buffer has device-address usage and is bound.
    let address = unsafe { device.get_buffer_device_address(&address) };
    core.counters.rise(Gauge::SurfaceBuffers);
    let memory = Memory {
        id,
        class: MemoryClass::Private,
        len,
        allocation,
        memory: under.memory.memory,
        base: 0,
        buffer,
        address,
        mapping: None,
        device_local: under.memory.device_local,
        spilled: false,
        own: Some(Own::Surface {
            import: false,
            family: handle.family(),
        }),
    };
    Ok(Block::over(memory, Arc::clone(core), Arc::clone(under)))
}

/// Frees an imported or exported block given back: its buffer, then its memory, then runs an
/// import's release, as the bytes are the consumer's alone again; of a surface's buffer on the
/// opaque handle's allocation, the buffer alone; of an import over several dma-bufs, the sparse
/// buffer alone, its bind complete ([`bound`]), as a dma-buf's one import's sparse buffer's is, and
/// of each of its chunks, the memory alone, the
/// last one's release after it. The submissions made during the `vkFreeMemory` are counted.
fn free_own(core: &Core, given: Given) {
    let Given {
        memory,
        release,
        made,
    } = given;
    (core.spans).freed(memory.buffer, core.pool.in_flight(), None);
    // SAFETY: no GPU work that uses the block is pending (a command buffer or upload that uses it
    // holds it until it retires), and no buffer of it is left. A sparse buffer's bind, the one use
    // of it no command buffer held, completed before it was taken out of the queue, or before the
    // teardown that frees it (`VUID-vkDestroyBuffer-buffer-00922`). A chunk's buffer is null.
    unsafe { core.device.destroy_buffer(memory.buffer, None) };
    #[cfg(unix)]
    if let (Some(bound), Some(sparse)) = (memory.sparse(), core.imports.sparse.as_ref()) {
        sparse.unreserve(bound.space);
    }
    // An import over several dma-bufs: its chunks, given back after it and freed in that order,
    // free the memory.
    #[cfg(unix)]
    if matches!(memory.own, Some(Own::Sparse { .. })) {
        return;
    }
    // A surface's buffer on the opaque handle's allocation frees no memory: the block under it,
    // given back after it, does.
    if matches!(memory.own, Some(Own::Surface { import: false, .. })) {
        core.counters.fall(Gauge::SurfaceBuffers);
        return;
    }
    // SAFETY: as above; nothing else is bound to the memory.
    unsafe { free(&core.device, memory.memory) };
    core.counters.fall(Gauge::Blocks);
    if made != 0 {
        core.settle.let_go(memory.len);
    }
    match memory.own {
        Some(Own::Export { bytes, .. }) => core.counters.export_freed(bytes),
        Some(Own::Surface { .. }) => {
            core.counters.fall(Gauge::SurfaceBuffers);
            #[cfg(unix)]
            core.counters.surface_import_freed(memory.len);
        }
        _ => core.counters.import_freed(memory.bytes()),
    }
    if let Some(release) = release {
        release();
    }
}

/// Whether an imported or exported block given back may be freed as far as Vulkan's own work on it
/// goes: for an import of dma-bufs whose buffer is a sparse one, once its bind completed, which no
/// command buffer orders and none of the block's may have waited for, read on the host without
/// waiting ([`Sparse::reached`](crate::import::Sparse::reached)); for every other block, at once.
/// Its chunks, given back after it, wait behind it in the queue.
#[cfg(unix)]
fn bound(core: &Core, memory: &Memory) -> bool {
    match (memory.sparse(), core.imports.sparse.as_ref()) {
        (Some(bound), Some(sparse)) => sparse.reached(core, bound.bind),
        _ => true,
    }
}

/// Whether a block given back may be freed: at once, where no import is over several dma-bufs.
#[cfg(not(unix))]
fn bound(_: &Core, _: &Memory) -> bool {
    true
}

/// Frees memory of its own another thread's object held ([`Loose`]): the buffer, then the memory,
/// then its gauges fall. On the block-maker thread, the free is in its form of every free
/// ([`free`]), and the submissions made during it are counted.
///
/// # Safety
///
/// As [`Pool::give_back_loose`].
unsafe fn free_loose(core: &Core, loose: Loose) {
    let counters = &core.counters;
    match loose {
        Loose::Texture {
            memory,
            bytes,
            spilled,
        } => {
            // SAFETY: the caller's.
            unsafe { free(&core.device, memory) };
            counters.fall(Gauge::Blocks);
            counters.fall_by(Gauge::TextureOwnBytes, bytes);
            counters.fall_by(Gauge::SpilledBytes, spilled);
            // The host charge of a spilled one ([`allocate_spilling`]); one in the Private type
            // took none.
            counters.fall_by(Gauge::HostBytes, spilled);
        }
        Loose::SurfaceImport { memory, bytes } => {
            // SAFETY: the caller's.
            unsafe { free(&core.device, memory) };
            counters.fall(Gauge::Blocks);
            counters.surface_import_freed(bytes);
        }
        Loose::OverImport { memory } => {
            // SAFETY: the caller's.
            unsafe { free(&core.device, memory) };
            counters.fall(Gauge::Blocks);
            counters.fall(Gauge::OverImports);
        }
        Loose::Preprocess {
            buffer,
            memory,
            bytes,
        } => {
            (core.spans).freed(buffer, core.pool.in_flight(), None);
            // SAFETY: the caller's.
            unsafe {
                core.device.destroy_buffer(buffer, None);
                free(&core.device, memory);
            }
            counters.fall(Gauge::Blocks);
            counters.fall_by(Gauge::PreprocessIdleBytes, bytes);
        }
        Loose::RingBlock { buffer, memory, .. } => {
            (core.spans).freed(buffer, core.pool.in_flight(), None);
            // SAFETY: the caller's; freeing the memory unmaps it.
            unsafe {
                core.device.destroy_buffer(buffer, None);
                free(&core.device, memory);
            }
            counters.fall(Gauge::Blocks);
        }
    }
}

/// Frees an allocation the idle rule took out ([`idle_step`]), after the consumer's unmap of it,
/// and counts its idle time and why it was freed, `cause`. On the block-maker thread, the
/// submissions made during its `vkFreeMemory` are counted ([`free`]). Where the unmap panics, the consumer's mappings of the
/// allocation may stand, so it is not freed here: it goes back to the pool, stopped at once under
/// the same lock so that no take lands in it, and teardown frees it with no second unmap (it is
/// no longer mapped); then the panic goes on: the block-maker thread ends as [`Ends`] says, and on
/// a take's thread it goes out of the consumer's call.
fn free_idle(core: &Core, allocation: Allocation, cause: Cause) {
    let id = allocation.id;
    if let Err(panicked) = panic::catch_unwind(AssertUnwindSafe(|| core.pool.unmap(id))) {
        let class = allocation.class;
        let mut state = core.pool.lock();
        state.stop = true;
        state.push(allocation);
        core.pool.settle(&mut state, class);
        drop(state);
        panic::resume_unwind(panicked);
    }
    let since = allocation.idle_since.at;
    let began = core.pool.clock();
    core.counters.freed_idle(began.saturating_sub(since), cause);
    free_allocation(core, allocation);
    core.counters.count(Metric::AllocationsFreed);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    lock(&core.pool.frees).push((since, began, core.pool.clock()));
}

/// Frees an allocation and its buffer, whose blocks are all given back or gone with the device,
/// and whose unmap has run. Freeing the memory also unmaps the runtime's own mapping of it.
fn free_allocation(core: &Core, allocation: Allocation) {
    let in_flight = core.pool.in_flight();
    (core.spans).freed(allocation.buffer, in_flight, allocation.wait.progress());
    // SAFETY: no GPU work uses the buffer or the memory: a command buffer or upload that uses a
    // block holds it until it retires.
    unsafe {
        core.device.destroy_buffer(allocation.buffer, None);
        free(&core.device, allocation.memory);
    }
    core.counters.fall(Gauge::Blocks);
    (core.counters).fall_by(allocation.class.allocation_gauge(), allocation.len);
    if allocation.spilled {
        core.counters.fall_by(Gauge::SpilledBytes, allocation.len);
    }
    // The host charge its making took ([`allocate_spilling`]).
    if allocation.class == MemoryClass::Shared || allocation.spilled {
        core.counters.fall_by(Gauge::HostBytes, allocation.len);
    }
}

/// As the device is quiesced, its threads ended and every command buffer retired: frees the
/// imported and exported blocks given back that the block-maker thread had not freed as it
/// stopped, on this thread, and runs the imports' releases. One given back later goes at teardown
/// ([`free_all`]), as does one whose sparse bind is pending or whose settling submission has not
/// completed by `deadline` ([`crate::settle`]), and those after it.
pub(crate) fn free_given_back(core: &Core, deadline: Option<Instant>) {
    loop {
        let (given, wait) = {
            let mut state = core.pool.lock();
            let Some(own) = state.owned.pop_front() else {
                state.set_behind(&core.counters, OWNED, 0);
                return;
            };
            own
        };
        let mut still = wait;
        if !(still.over(core)
            && bound(core, &given.memory)
            && core.settle.now(core, given.made, deadline))
        {
            let mut state = core.pool.lock();
            state.owned.push_front((given, still));
            return;
        }
        let len = given.memory.len;
        free_own(core, given);
        core.counters.fall(Gauge::ReleasesWaiting);
        core.counters.fall_by(Gauge::UnfreedBytes, len);
    }
}

/// At teardown, after the block-maker thread is joined and every resource is freed: frees the
/// imported and exported blocks given back and runs the imports' releases, then every
/// allocation, each after the
/// consumer's unmap of it where it is mapped.
pub(crate) fn free_all(core: &mut Core) {
    let mut allocations = Vec::new();
    let mut idle = [0; 2];
    // The GPU completed everything submitted: no wait holds. What was held goes first, as its
    // memory and places come back here.
    let held: Vec<Free> = {
        let state = (core.pool.state.get_mut()).unwrap_or_else(PoisonError::into_inner);
        let behind = state.behind[HELD] + state.behind[OWNED];
        core.counters
            .fall_by(Gauge::ReleasesBehindUnsubmitted, behind);
        state.behind = [0; 2];
        state
            .held
            .drain(..)
            .map(|((object, _), _)| object)
            .collect()
    };
    for object in held {
        core.counters.fall(Gauge::ReleasesWaiting);
        crate::reaper::free(core, object);
    }
    let (owned, loose): (Vec<Given>, Vec<Loose>) = {
        let state = (core.pool.state.get_mut()).unwrap_or_else(PoisonError::into_inner);
        (
            state.owned.drain(..).map(|(own, _)| own).collect(),
            state.loose.drain(..).collect(),
        )
    };
    for given in owned {
        core.settle.now(core, given.made, None);
        let len = given.memory.len;
        free_own(core, given);
        core.counters.fall(Gauge::ReleasesWaiting);
        core.counters.fall_by(Gauge::UnfreedBytes, len);
    }
    for loose in loose {
        let bytes = loose.bytes();
        // SAFETY: as given back.
        unsafe { free_loose(core, loose) };
        core.counters.fall(Gauge::ReleasesWaiting);
        core.counters.fall_by(Gauge::UnfreedBytes, bytes);
    }
    {
        let state = (core.pool.state.get_mut()).unwrap_or_else(PoisonError::into_inner);
        for class in MemoryClass::ALL {
            let index = class.index();
            allocations.append(&mut state.allocations[index]);
            idle[index] = state.idle_bytes[index];
            state.idle_bytes[index] = 0;
            state.shares[index] = Share::default();
        }
        state.unit_take_bytes = 0;
    }
    for class in MemoryClass::ALL {
        let shared = class == MemoryClass::Shared;
        core.counters
            .fall_by(class.idle_gauge(), idle[class.index()]);
        // The blocks still taken go with their allocations.
        core.counters.set(class.placed_gauge(), 0);
        (core.counters).idle_since(shared, 0);
        (core.counters).reserve_bytes(shared, 0);
        (core.counters).long_reused_bytes(shared, 0);
    }
    // The blocks still taken, texture blocks among them, go with their allocations.
    for gauge in [
        Gauge::AllocationsInUse,
        Gauge::TextureBlockHeldBytes,
        Gauge::PrivateTakeHeldBytes,
        Gauge::PrivateTakeBytes,
        Gauge::PrivateTakeSparseBytes,
        Gauge::PrivateTakeSparseAllocations,
        Gauge::PrivateUnits,
        Gauge::PrivateUnitUsedBytes,
    ] {
        core.counters.set(gauge, 0);
    }
    for allocation in allocations {
        core.pool.unmap(allocation.id);
        free_allocation(core, allocation);
    }
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[path = "tests/retirement.rs"]
mod retirement_tests;

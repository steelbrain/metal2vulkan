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
use crate::own_buffer::OwnBuffer;
use crate::places::{Fits, Ranges, Sides};
use crate::reaching::{Reaching, Wait};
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
/// the bytes. Measured on an RTX 3090 and an RTX 2080 (NVIDIA's Linux driver 620.70.06): one thread
/// allocating memory with a device address while another times empty `vkQueueSubmit`s in a loop,
/// the longest of which takes 1.76 ms on the 3090 and 2.08 ms on the 2080 with no allocation beside
/// it. A 16 MiB Private allocation holds no submission past that, and one of 256 MiB holds one for
/// 6.6 to 8 ms. A 16 MiB Shared allocation (host-visible, host-coherent and host-cached) holds one
/// for 3.3 ms at the median and 4.5 ms at most, and one of 256 MiB for 51 ms on the 3090 and 58 ms
/// on the 2080. Freeing 16 MiB of Private memory holds none past the baseline, and 256 MiB about 5
/// ms; freeing 16 MiB of Shared memory holds one for 4.1 ms at the median and up to 19 ms, and 256
/// MiB for 93 ms at the median and up to 242 ms. So allocations are short, and a take longer than
/// one pays its own length once: the allocation it makes, a long allocation, serves later takes of
/// that length.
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

/// The memory types of `types`, a device's, that `holds` takes, one bit each.
pub(crate) fn types_where(
    types: &[vk::MemoryType],
    holds: impl Fn(&vk::MemoryType) -> bool,
) -> u32 {
    (0u32..)
        .zip(types)
        .filter(|(_, kind)| holds(kind))
        .fold(0, |bits, (index, _)| bits | 1 << index)
}

/// The first memory type of `types`, which holds one, a type of `device_local` before any other.
pub(crate) fn local_first(types: u32, device_local: u32) -> u32 {
    match types & device_local {
        0 => types.trailing_zeros(),
        local => local.trailing_zeros(),
    }
}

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
/// device's next event. While it holds a block of the pool, of any class, the device keeps each
/// store's reserve, one unit of 16 MiB, and its first staging region, 16 MiB: at most 48 MiB kept
/// through a quiet second, and 16 MiB more where the driver-bug table has a store beside the
/// classes' two ([`Store::Buffers`]). So the take that ends the quiet, of a class the program took
/// no block of before among them, and the copy that ends it make nothing on their threads. Once
/// the device is quiet and holds no block, they go too. So a program that
/// stops and gives its blocks back gives back what it held within a second of its last call; the
/// clock runs only while nothing is in flight, so no device's frame time starts it. The price:
/// the first take of each class and the first copy after a quiet second with no block held
/// make their memory on their own thread. A further staging region goes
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

/// The store for buffers alone can defer an ordinary free of up to four spare units
/// until a 50 ms pause in device activity. The reserve counts separately.
const BUFFER_SPARES: u64 = 4;
const BUFFER_PAUSE_NANOS: u64 = 50_000_000;

/// How soon the block-maker thread reads again a sparse bind that an imported block given back
/// waits for ([`bound`]), or the submission that settles an import of host memory given back
/// ([`crate::settle`]): either completes with no retirement round to wake the thread where no
/// submission of the device's work waited for it, so the thread looks again this often, and only
/// while such a block is the oldest owned one given back.
const BIND_POLL_NANOS: u64 = 1_000_000;

/// The bound on the wait for a moment, in nanoseconds of [`host_time`](crate::host_time): a
/// second. Memory given back to the block-maker thread (an imported or exported block, once the
/// last work that may use it retired, or [`Loose`] memory) is freed at a moment no submit is near
/// ([`SubmitCalls::moment`]): a driver may hold a submission made during a free for the rest of it,
/// and the free of an import of host memory costs by the byte there. A program that always has a
/// command buffer recording gives no such moment, so what was given back this long ago is freed at
/// any time ([`Metrics::frees_past_moment`](crate::Metrics::frees_past_moment)).
const MOMENT_NANOS: u64 = 1_000_000_000;

/// The bytes given back and not yet freed ([`Gauge::UnfreedBytes`]) past which the block-maker
/// thread waits for no moment ([`MOMENT_NANOS`]): 64 MiB, four units.
const MOMENT_BYTES: u64 = 64 << 20;

/// The pieces of memory given back and not yet freed, owned blocks and [`Loose`] memory together,
/// past which the block-maker thread waits for no moment ([`MOMENT_NANOS`]): on Mesa's AMD
/// driver each live import costs every submission host time (the README's Memory imports).
const MOMENT_PIECES: usize = 32;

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
    /// Every idle allocation the rule weighs and each idle preprocess region, ring block and
    /// staging region past the first the rules of their own weigh, whatever their age, for a call
    /// short of memory ([`free_idle_inline`]); each class's reserve stays.
    Short,
    /// Everything idle, the further staging regions and every idle ring block past the first
    /// included, and each store's reserve and the first staging region where the device holds no
    /// block of the pool, and the idle recorders' command buffers over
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

    /// The gauges of when the oldest idle allocation of the class that the idle rule weighs became
    /// idle, and of the bytes of its reserve, the idle allocations the rule does not weigh.
    fn aging_gauges(self) -> (Gauge, Gauge) {
        match self {
            MemoryClass::Private => (Gauge::PrivateIdleSince, Gauge::PrivateReserveBytes),
            MemoryClass::Shared => (Gauge::SharedIdleSince, Gauge::SharedReserveBytes),
        }
    }

    /// The gauge of the bytes of the class's long allocations that hold a block of a take after the
    /// one each was made for.
    fn long_reused_gauge(self) -> Gauge {
        match self {
            MemoryClass::Private => Gauge::PrivateLongReusedBytes,
            MemoryClass::Shared => Gauge::SharedLongReusedBytes,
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
}

/// Where the pool keeps an allocation: with those of its class, or, where a row of the driver-bug
/// table keeps them apart ([`Pool::apart`]), a Private one that holds buffers alone, whose memory
/// is of a type of its own ([`Core::store_type`]). An allocation never changes its store, and
/// each store keeps a reserve and frees what is idle by the rules of a class of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Store {
    /// Private memory that may hold an image.
    Private,
    /// Shared memory.
    Shared,
    /// Private memory of the blocks taken for buffers alone, apart from the rest.
    Buffers,
}

impl Store {
    /// The stores, those of a pool that keeps nothing apart first.
    const ALL: [Store; STORES] = [Store::Private, Store::Shared, Store::Buffers];

    /// The storage mode of its blocks.
    pub(crate) fn class(self) -> MemoryClass {
        match self {
            Store::Private | Store::Buffers => MemoryClass::Private,
            Store::Shared => MemoryClass::Shared,
        }
    }

    fn index(self) -> usize {
        match self {
            Store::Private => 0,
            Store::Shared => 1,
            Store::Buffers => 2,
        }
    }
}

/// How many stores there are.
const STORES: usize = 3;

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
    /// The block was taken for buffers alone
    /// ([`Device::take_buffer_block`](crate::Device::take_buffer_block)), and the replayed one is
    /// too. A capture kept without the word, by a build before it, is false: a block for anything,
    /// as that build's were.
    pub buffers_only: bool,
    /// The block is Private memory whose pages the runtime has the driver gather ahead of its first
    /// use, in a type the host can map; the replayed one is too. A capture kept without the word, by
    /// a build before it, is false: the allocation made for its block takes the Private type that
    /// build took, and where this device has made a unit at the block's address already, the block
    /// is taken from that one, whose word it answers. False for a Shared block and for an import.
    pub host_mapped: bool,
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
    /// Whether it was taken for buffers alone
    /// ([`Device::take_buffer_block`](crate::Device::take_buffer_block)): no heap is placed in it.
    pub buffers_only: bool,
}

// SAFETY: plain data. `contents` is an address; reading or writing through it is the consumer's
// own unsafe code, under the contract of `BlockMappings`.
unsafe impl Send for BlockInfo {}
// SAFETY: as above.
unsafe impl Sync for BlockInfo {}

/// No Metal counterpart: what asked for an allocation of the pool ([`AllocationInfo::make_cause`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MakeCause {
    /// The device's making: the first allocation of each kind the pool keeps, in
    /// [`Device::new`](crate::Device::new).
    DeviceMade,
    /// The block-maker thread, ahead of need: the pool held no wholly free allocation of the kind.
    Ahead,
    /// A take that found no room and waits for the block-maker thread, which makes this one for
    /// it.
    Awaited,
    /// A take that found no room, on the thread of the call that takes.
    Take,
    /// A replay ([`Device::take_block_replayed`](crate::Device::take_block_replayed)) whose
    /// address no allocation of the device holds, on the thread that calls it.
    Replay,
}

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
    /// What asked for it.
    pub make_cause: MakeCause,
    /// How many allocations of its storage mode the pool held as its make began, this one not
    /// among them: those with blocks out and the idle ones.
    pub held: u64,
    /// Those allocations' lengths added up, in bytes.
    pub held_len: u64,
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
    /// ([`AllocationInfo::make_start`], [`AllocationInfo::make_nanos`]), what asked for it
    /// ([`AllocationInfo::make_cause`]) and how much the pool held then
    /// ([`AllocationInfo::held`], [`AllocationInfo::held_len`]).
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
    /// (the calls [`map`](Self::map) names; and one whose parameters take a new block of the ring,
    /// as a `set_bytes`, a draw or a dispatch may, a copy between a texture and the host, a fill
    /// or a new texture that takes the zero source, and an execution of indirect commands, for its
    /// preprocess region) whose first `vkAllocateMemory` failed for want of
    /// memory, which frees the idle allocations itself ahead of its second, or on the submit
    /// thread, whose `vkQueueSubmit2` or own recording failed for want of memory, ahead of its
    /// second, or inside
    /// [`Device::take_block_replayed`](crate::Device::take_block_replayed), which frees the idle
    /// allocations whose device addresses its own takes; in
    /// [`Device::quiesce`](crate::Device::quiesce), on the thread that calls it, for every
    /// allocation still mapped; or at teardown, on the thread that ends it, once the runtime's
    /// other threads are joined. Never under the pool's or the arena's lock. It makes no call into
    /// the runtime and drops no runtime handle, and, as [`map`](Self::map), it never waits for a
    /// lock that a thread inside a runtime call holds. Nor does it wait for a command buffer to be
    /// scheduled or completed, for an event's value, or for a lock a thread holds while it waits
    /// for one: the submit thread, which such a wait needs, may be the thread it runs on.
    ///
    /// Where it panics before an idle allocation's free, the runtime keeps the allocation, whose
    /// mappings may stand, and frees it at teardown with no second unmap, and the pool stops as a
    /// panic of [`map`](Self::map) on the block-maker thread stops it; the panic goes on, to the
    /// end of the block-maker thread, or out of the consumer's call on its thread; the submit
    /// thread catches it and goes on.
    fn unmap(&self, allocation: AllocationId);
}

/// A block: a range of an allocation, its allocation's `VkBuffer`, and its mapping.
#[derive(Clone, Copy)]
pub(crate) struct Memory {
    pub(crate) id: BlockId,
    pub(crate) class: MemoryClass,
    pub(crate) len: u64,
    /// It was taken for buffers alone
    /// ([`Device::take_buffer_block`](crate::Device::take_buffer_block)), so no heap is placed in it.
    pub(crate) buffers_only: bool,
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
    /// A Private block of the Private type, where the host can map that type
    /// ([`Core::maps_private`]); false for one a capture of an older build brought back
    /// ([`BlockCaptureInfo::host_mapped`]).
    pub(crate) host_mapped: bool,
    /// A texture block's: how far images of each kind ever reached into its allocation, which it
    /// fills, moved by its places ([`crate::places`]) and handed back with it.
    pub(crate) sides: Sides,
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
        /// ([`crate::import::Sparse`]), that buffer's; else why its address is not taken again.
        #[cfg(unix)]
        bound: Result<Bound, Unreplayable>,
    },
    /// A dedicated allocation the consumer shares by a handle of `handle`'s kind ([`export`],
    /// [`export_surface`]), of `bytes`, its allocation size.
    Export {
        handle: crate::ExportHandle,
        bytes: u64,
    },
    /// An import over several dma-bufs ([`crate::Device::import_dma_bufs`]), of `bytes` together:
    /// its sparse buffer, which its dma-bufs' imports are bound into.
    #[cfg(unix)]
    Sparse { bytes: u64, bound: Bound },
    /// One dma-buf's import under the buffer of such a block, or of a dma-buf's one import:
    /// memory, of the type `memory_type`, and no buffer ([`Beneath`]).
    #[cfg(unix)]
    Chunk { memory_type: u32 },
}

/// A sparse buffer that dma-bufs' imports are bound into ([`crate::import::Sparse`]).
#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Bound {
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

    /// What a block of `len` bytes with an allocation of its own, `own`, of memory type `index`
    /// starts as: from its allocation's first byte and never mapped, its memory, buffer and address
    /// left for the caller to name.
    fn own(
        core: &Core,
        class: MemoryClass,
        len: u64,
        (id, allocation): (BlockId, AllocationId),
        index: u32,
        own: Own,
    ) -> Memory {
        Memory {
            id,
            class,
            len,
            buffers_only: false,
            allocation,
            memory: vk::DeviceMemory::null(),
            base: 0,
            buffer: vk::Buffer::null(),
            address: 0,
            mapping: None,
            device_local: core.device_local & (1 << index) != 0,
            spilled: false,
            host_mapped: false,
            sides: Sides::new(len),
            own: Some(own),
        }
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

    /// Whether a heap may lie in it. Err: [`Refusal::BuffersOnlyBlock`] where it was taken for
    /// buffers alone.
    pub(crate) fn check_heap(&self) -> Result<(), Error> {
        match self.buffers_only {
            true => Err(Error::Refused(Refusal::BuffersOnlyBlock { block: self.id })),
            false => Ok(()),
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
    pub(crate) fn sparse(&self) -> Option<Bound> {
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

    /// Whether no host write reaches its bytes: a Private block of the pool, whose allocation the
    /// runtime never maps (it maps the Shared allocations alone) and whose memory no public call
    /// names ([`BlockInfo::contents`] and [`AllocationInfo::contents`] are `None` for it, as
    /// `Buffer::contents` is for a buffer in it, and [`crate::RawDevice`] holds no memory), or an
    /// exported block, Private and never mapped, whose other API's writes the consumer marks
    /// (`crate::Block::external_writes_done`), or an import of a dma-buf of a device's own memory,
    /// marked the same way (`crate::import`). Not a Shared import, whose memory the consumer
    /// brought and writes.
    pub(crate) fn host_unwritten(&self) -> bool {
        self.class == MemoryClass::Private
    }

    /// The other API's queue family, where another API shares the memory and each submission part
    /// that uses it hands it over (`crate::handed`): an exported block's, and that of an import of
    /// a dma-buf of a device's own memory, the foreign one. `None` for every other block, an import
    /// of the consumer's pages among them.
    pub(crate) fn handed_family(&self) -> Option<u32> {
        match self.own {
            Some(Own::Export { handle, .. }) => Some(handle.family()),
            Some(_) if self.imported() && self.class == MemoryClass::Private => {
                Some(vk::QUEUE_FAMILY_FOREIGN_EXT)
            }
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
            buffers_only: self.buffers_only,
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
    /// An import's release ([`Ending`]).
    release: Option<Arc<Ending>>,
    /// Of host memory's import, the number of its making, by which its pages wait to go back
    /// ([`crate::settle::Settle`]); 0 for any other block, which waits for nothing.
    made: u64,
    /// The value on the binds' timeline that this block's free waits for ([`bound`]): of the last
    /// bind that names its sparse buffer, or its memory; 0 where none does
    /// (`crate::import::Sparse`, on Unix).
    bind: AtomicU64,
    /// Of an import of dma-bufs, the imports its buffer is bound to: given back after this one, so
    /// the block-maker thread destroys the buffer before it frees any of their memory.
    beneath: Mutex<Beneath>,
    /// Of an exported block: set once a public call hands out a device address of its memory
    /// ([`address_out`](Self::address_out)), which the textures over it read at each submission
    /// (`crate::over::PrivateOvers`). `None` for every other block, a block of the pool among
    /// them, whose handle states its address from the take ([`BlockInfo::gpu_address`]).
    pub(crate) addressed: Option<Arc<AtomicBool>>,
    /// The bytes of it that a heap texture's image or a Managed buffer's device copy was placed at
    /// ([`unseen_writer`](Self::unseen_writer)), in order, no two meeting: at most
    /// [`UNSEEN_SPANS`] spans.
    unseen_writers: Mutex<Vec<(u64, u64)>>,
    /// Of the import beneath a block of one dma-buf (`crate::Device::import_dma_buf`) on a device
    /// that may lay a texture over it as an explicit `DRM_FORMAT_MOD_LINEAR` image (the foreign
    /// queue family and the modifier extension): a duplicate of the dma-buf's fd, the runtime's
    /// own, from which each such texture's own import of the dma-buf is made (`crate::texture`'s
    /// `Bind::InPlace`). Closed with the import, once no block's buffer is bound to it and no
    /// texture holds it. `None` for every other block.
    #[cfg(unix)]
    pub(crate) dma_buf: Option<std::os::fd::OwnedFd>,
}

/// The dma-bufs' imports a block's buffer is bound to, each a block of its own
/// (`Own::Chunk`, on Unix) that any number of blocks share: in order, one behind the other,
/// or, once the block has moved (`crate::Device::move_blocks`, on Unix), the one it moved to.
#[derive(Default)]
struct Beneath {
    /// The offset in the first of them of the block's first byte.
    at: u64,
    imports: Vec<Arc<Block>>,
}

/// The most spans a block keeps of the bytes unseen writers were placed at
/// ([`Block::unseen_writer`]).
const UNSEEN_SPANS: usize = 16;

/// An import's release, which the block and the imports made with it hold: it runs once the last
/// of them is freed ([`free_own`]). Behind a lock, as a block is shared between threads and the
/// release is only `Send`.
struct Ending(Mutex<Release>);

impl Ending {
    fn of(release: Option<Release>) -> Option<Arc<Ending>> {
        release.map(|release| Arc::new(Ending(Mutex::new(release))))
    }
}

impl Block {
    /// A heap texture's image or a Managed buffer's device copy is placed at its bytes `start` to
    /// `end`: from here on their writes change those bytes unseen by the copies over buffers, which
    /// track a write by the bytes of the buffer named (a heap texture's texels lie as the device
    /// lays them, and a write of a Managed buffer names its own block, not its device copy's). The
    /// textures over buffers there in images of their own take the Shared rules
    /// (`crate::over::PrivateOvers`). The span counts out to whole pages of the device's
    /// `bufferImageGranularity`, and no span is taken back: past [`UNSEEN_SPANS`] of them the two
    /// nearest are one with what lies between.
    pub(crate) fn unseen_writer(&self, start: u64, end: u64) {
        let page = self.core.granularity.max(crate::places::IMAGE_UNIT);
        let mut start = start / page * page;
        let mut end = end.saturating_add(page - 1) / page * page;
        let mut spans = lock(&self.unseen_writers);
        spans.retain(|&(from, to)| {
            let apart = to < start || end < from;
            if !apart {
                (start, end) = (start.min(from), end.max(to));
            }
            apart
        });
        let at = spans.partition_point(|&(from, _)| from < start);
        spans.insert(at, (start, end));
        if spans.len() > UNSEEN_SPANS {
            let gap = |at: usize| spans[at + 1].0 - spans[at].1;
            let nearest = (0..UNSEEN_SPANS).min_by_key(|&at| gap(at)).unwrap_or(0);
            spans[nearest].1 = spans[nearest + 1].1;
            spans.remove(nearest + 1);
        }
    }

    /// Whether an unseen writer was placed at any of its bytes `bytes`
    /// ([`unseen_writer`](Self::unseen_writer)).
    pub(crate) fn written_unseen(&self, bytes: (u64, u64)) -> bool {
        (lock(&self.unseen_writers).iter()).any(|&span| crate::over::meets(span, bytes))
    }

    pub(crate) fn new(memory: Memory, core: Arc<Core>) -> Block {
        note(&core, &memory);
        Block {
            addressed: memory.exported().then(Arc::default),
            unseen_writers: Mutex::default(),
            memory,
            core,
            release: None,
            made: 0,
            bind: AtomicU64::new(0),
            beneath: Mutex::default(),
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

    /// Host memory's import's block ([`import`]), whose `release` runs once its memory is freed.
    pub(crate) fn imported(memory: Memory, core: Arc<Core>, release: Option<Release>) -> Block {
        let mut block = Block::new(memory, core);
        block.made = block.core.settle.made();
        block.release = Ending::of(release);
        block
    }

    /// The import a block of one dma-buf lies in, and the offset there of its first byte; `None`
    /// for every other block. The import lives while the caller holds it, whatever the block moves
    /// to meanwhile.
    pub(crate) fn beneath(&self) -> Option<(Arc<Block>, u64)> {
        let one = matches!(self.memory.own, Some(Own::Import { .. }));
        let beneath = lock(&self.beneath);
        let import = beneath.imports.first().filter(|_| one)?;
        Some((Arc::clone(import), beneath.at))
    }

    /// The memory type of the imports the block's buffer is bound to; `None` for a block of no
    /// dma-buf.
    #[cfg(unix)]
    pub(crate) fn beneath_type(&self) -> Option<u32> {
        match lock(&self.beneath).imports.first()?.memory.own {
            Some(Own::Chunk { memory_type }) => Some(memory_type),
            _ => None,
        }
    }

    /// After the bind that signals `bind` bound the block's buffer to `import` from the byte `at`
    /// (`crate::Device::move_blocks`): the block holds that import alone, and the ones it leaves
    /// are freed once nothing else holds them.
    #[cfg(unix)]
    pub(crate) fn moved(&self, import: &Arc<Block>, at: u64, bind: u64) {
        let to = Beneath {
            at,
            imports: vec![Arc::clone(import)],
        };
        let left = std::mem::replace(&mut *lock(&self.beneath), to);
        for block in (left.imports.iter().map(|left| &**left)).chain([self, &**import]) {
            block.bind.fetch_max(bind, Ordering::AcqRel);
        }
    }

    /// After a bind of the block's buffer to `import` failed: the driver may have changed the
    /// binding, or not, so the block holds that import with its own, both over the same pages.
    #[cfg(unix)]
    pub(crate) fn also_beneath(&self, import: &Arc<Block>) {
        lock(&self.beneath).imports.push(Arc::clone(import));
    }
}

/// Notes an imported or exported block's allocation of its own among the device's ranges a shader
/// reaches by device address (`crate::fault::Spans`), until [`free_own`] frees it. A block of the
/// pool, whose allocation is noted, and a dma-buf's import beneath a block ([`Beneath`]), which has
/// no buffer, are not.
fn note(core: &Core, memory: &Memory) {
    let kind = match memory.own {
        None => return,
        Some(Own::Import { .. }) => RangeKind::Import,
        Some(Own::Export { .. }) => RangeKind::Export(memory.id),
        #[cfg(unix)]
        Some(Own::Sparse { .. }) => RangeKind::Sparse,
        #[cfg(unix)]
        Some(Own::Chunk { .. }) => return,
    };
    (core.spans).made(memory.buffer, memory.address, memory.len, kind);
}

/// An imported or exported block given back, for the block-maker thread to free.
struct Given {
    memory: Memory,
    /// An import's.
    release: Option<Arc<Ending>>,
    /// The value on the binds' timeline it waits for ([`Block::bind`]).
    bind: u64,
    /// The number of the making it waits to see settled ([`crate::settle::Settle`]), else 0.
    made: u64,
    /// When it was given back, on the idle rule's clock ([`Pool::clock`]), for [`MOMENT_NANOS`].
    at: u64,
    /// Since when it was seen to wait for its sparse bind ([`bound`]), in nanoseconds of
    /// [`host_time`](crate::host_time), where it was: recorded in
    /// [`Metrics::sparse_bind_pending_max_nanos`](crate::Metrics::sparse_bind_pending_max_nanos)
    /// as it is freed.
    bind_since: Option<u64>,
}

impl Drop for Block {
    fn drop(&mut self) {
        if self.memory.own.is_some() {
            #[cfg(unix)]
            if self.memory.imported() {
                self.core.imports.forget(self.memory.id);
            }
            let (settle, len) = (&self.core.settle, self.memory.len);
            // Settled already, it waits for nothing.
            let held = self.made != 0 && settle.hold(&self.core, self.made, len);
            self.core.pool.give_back_own(Given {
                memory: self.memory,
                release: self.release.take(),
                bind: *self.bind.get_mut(),
                made: if held { self.made } else { 0 },
                at: self.core.pool.clock(),
                bind_since: None,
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

/// The make of an allocation, from where it begins ([`State::making`]).
#[derive(Clone, Copy)]
struct Make {
    /// The number of the allocation it makes.
    id: AllocationId,
    /// What asked for it.
    cause: MakeCause,
    /// The host time it began.
    start: u64,
    /// Its length in nanoseconds; 0 until the allocation is made ([`make_allocation`]).
    nanos: u64,
    /// How many allocations of the class the pool held as it began.
    held: u64,
    /// Their bytes.
    held_len: u64,
}

/// One `VkDeviceMemory` of a class, the `VkBuffer` that spans it, and the ranges of it no block
/// holds.
struct Allocation {
    id: AllocationId,
    store: Store,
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
    /// As [`Memory::host_mapped`].
    host_mapped: bool,
    /// The host charge its making took ([`allocate_spilling`]), which its free gives back.
    charged: u64,
    /// Bytes no block holds.
    free: Ranges,
    /// How far images of depth and stencil formats, and all else, ever reached into it, which each
    /// take of the Private class keeps to. A texture block out carries them on
    /// ([`Memory::sides`]).
    sides: Sides,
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
    /// Its make, as [`AllocationInfo`] states it.
    make: Make,
    /// A spilled allocation whose last block came back: no take lands in it, its bytes are not
    /// the store's free bytes, and the idle rule frees it next, so the next allocation tries
    /// device-local memory again.
    retiring: bool,
    /// A long allocation, longer than [`ALLOCATION_LEN`], that holds a block of a take after the
    /// one it was made for, until it is idle again
    /// ([`Gauges::shared_long_reused_bytes`](crate::Gauges::shared_long_reused_bytes)).
    reused: bool,
    /// Made by the block-maker thread while its store held no wholly free unit ([`run`]), and no
    /// take has landed in it yet: how many units of the store held a block as its make began. The
    /// first take that lands in it is counted at its site
    /// ([`SiteAllocations::takes_ahead`](crate::SiteAllocations::takes_ahead)); freed before one
    /// did, it was made for nothing ([`State::enough`]).
    ahead: Option<u64>,
}

impl Allocation {
    /// Whether it is a unit allocation, of [`ALLOCATION_LEN`], which any take that fits shares,
    /// where a long one, made for a take longer than the unit, serves only a take of its own
    /// length.
    fn unit(&self) -> bool {
        self.len <= ALLOCATION_LEN
    }

    /// The offset of the free range `want` takes in it, where it may land in it: in a unit
    /// allocation any take, in a long one a take of exactly its length; and a texture block only
    /// where the image it is taken for has its place on its kind's side, and any other block only
    /// before every byte a depth or stencil image ever held ([`Sides`]).
    fn take(&mut self, want: Want) -> Option<u64> {
        let Want { len, align, holds } = want;
        if self.retiring || !(self.unit() || self.len == len) {
            return None;
        }
        if let Some(fits) = holds.image() {
            return (self.sides.hold(self.len, fits)).then(|| self.free.take(len, align))?;
        }
        let base = self.free.take_below(len, align, self.sides.high())?;
        self.held(base + len);
        Some(base)
    }

    /// Notes that a block that is no texture block holds bytes up to `end`. The Shared class holds no
    /// image, so none keeps to a side there.
    fn held(&mut self, end: u64) {
        if self.store == Store::Private {
            self.sides.reach(end);
        }
    }

    /// Whether it is a unit, not retiring, that no block holds and that never held a depth or stencil
    /// image, so any other take of up to a unit may land in it ([`Sides::open`]).
    fn spare(&self) -> bool {
        self.unit() && !self.retiring && self.live == 0 && self.sides.open(self.len)
    }

    /// One more block of it out, of `len` bytes, a texture block where `texture`: a block that
    /// fills it.
    fn place(&mut self, len: u64, texture: bool) {
        self.live += 1;
        self.placed += len;
        self.texture |= texture;
        self.ahead = None;
    }
}

/// What a take asks for, shaped ([`Pool::shape`]): its length and alignment, and what it is taken
/// for.
#[derive(Clone, Copy)]
struct Want {
    len: u64,
    align: u64,
    holds: Holds,
}

/// What a block is taken for.
#[derive(Clone, Copy)]
pub(crate) enum Holds {
    /// Buffers, and heaps with the images placed in them.
    Anything,
    /// Buffers alone, with the textures over them.
    Buffers,
    /// A texture block, whose first image asks for these.
    Images(Fits),
}

impl Holds {
    /// The image a texture block is taken for.
    fn image(self) -> Option<Fits> {
        match self {
            Holds::Images(fits) => Some(fits),
            Holds::Anything | Holds::Buffers => None,
        }
    }

    /// Whether it is buffers alone.
    fn buffers_only(self) -> bool {
        matches!(self, Holds::Buffers)
    }
}

/// What one allocation adds to its class's gauges ([`State::moved`]): its bytes where it is idle;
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

/// The device's buffers that a command buffer in flight may bind ([`Pool::reached`]), by address:
/// each with its address and its length.
pub(crate) struct Reached(Vec<(vk::Buffer, u64, u64)>);

impl Reached {
    /// The buffer that the `len` bytes at device address `address` lie in, and their offset in it;
    /// none where no buffer holds them all.
    pub(crate) fn at(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
        let below = self.0.partition_point(|&(_, first, _)| first <= address);
        (self.0[..below].iter().rev()).find_map(|&(buffer, first, length)| {
            let offset = address - first;
            let end = offset.checked_add(len)?;
            (end <= length).then_some((buffer, offset))
        })
    }
}

/// The pool: every allocation of each class, and the ranges of each that no block holds. Where the
/// pool keeps the Private blocks taken for buffers alone apart ([`Store`]), they are a class of
/// their own in what follows.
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
/// but each store's reserve while it holds a block, and makes none ahead until the next event. An
/// call that failed for want of memory frees every idle allocation the rule weighs at once, whatever
/// its age, on its own thread ahead of its retry: an allocation, a take's on the consumer's thread
/// or the block-maker thread's own ([`allocate_spilling`]), and a submission or a recording of the
/// submit thread's ([`free_ahead_of_retry`]).
pub(crate) struct Pool {
    state: Mutex<State>,
    /// Whether the Private blocks taken for buffers alone are kept apart ([`Pool::apart`]).
    apart: bool,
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
    /// The block-maker thread sleeps no longer than to the end of the quiet time it read with no
    /// command buffer in flight, and waits for nothing the end of one changes: at that time it
    /// reads the last end again, so the last command buffer's end need not wake it
    /// ([`ended`](Self::ended)). Set under the pool's lock as it goes to sleep, and cleared as a
    /// pass begins, before the pass reads the command buffers in flight.
    sleeps_to_quiet: AtomicBool,
    /// The calls that wait for no command buffer to be in flight
    /// ([`await_retired`](Self::await_retired)), each counted before it reads whether one is.
    awaiting_retired: AtomicU64,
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
    /// The command buffers in flight that may reach past what they keep, which what is given back
    /// waits for.
    pub(crate) reaching: Reaching,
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
    /// For the device tests: the gates set and not yet met, in the order set ([`gate`](Self::gate)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    gates: Mutex<Vec<(GateAt, Gate)>>,
}

/// For the device tests: a gate a thread meets at a [`GateAt`]: it sends on the first as it arrives,
/// then waits on the second until the test sends or drops its end, so a test that ends in a panic
/// never holds it.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) type Gate = (std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>);

/// For the device tests: where a thread meets a gate of the pool's list.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) enum GateAt {
    /// The thread that records what a command buffer left for the GPU's answer (`crate::later`), once
    /// another took its place as the submit thread, before the pipeline it makes or waits for.
    HandedOver,
    /// A step of the idle rule ([`idle_step`]) that freed no allocation, with the pool's lock
    /// dropped, before its look at the staging regions.
    Window,
    /// The block-maker thread with memory another thread made, before it has the driver gather its
    /// pages ([`gather`]).
    Gathering,
    /// A foreground take no free range fit, before its second look.
    Miss,
    /// An allocation whose first call failed for want of memory ([`allocate_spilling`]), before its
    /// own pass.
    Failed,
    /// This block's give-back ([`Pool::give_back`]), before it takes the pool's lock.
    GiveBack(BlockId),
    /// The block-maker thread with a release whose wait is over out of its queue and the pool's
    /// lock dropped, before it hands it on.
    Held,
    /// The cut of an idle recorder ([`crate::record::Recorders::cut_idle`]) or the release of its
    /// pools' memory ([`crate::record::Recorders::release_idle`]), the recorder out of the idle
    /// ones, before the driver's calls.
    Cut,
    /// An idle recorder's pool that released its memory, before its first command buffer is begun
    /// once ([`crate::record::Recorders::release_idle`]), the recorder out of the idle ones.
    Ready,
    /// The host thread ([`crate::complete::run_standby`]) that found the completion thread waiting on
    /// the GPU, before its round reads the completion side's state.
    HostRound,
    /// A thread of the completion side that let the rounds go to read from the driver what completed
    /// work left ([`crate::complete`]), before the read.
    Reading,
    /// A thread of the completion side whose handler returned, before it comes back to the rounds.
    Returned,
    /// A loss the runtime met itself, before its report is read ([`crate::fault::report`]).
    LossReport,
    /// The submit thread at a command buffer it schedules for the completion side to tell, before it
    /// says so of the queue (`QueueInner::in_line`), with the work lock held.
    Telling,
    /// The submit thread with a submission closed and its scheduled handlers told, before its
    /// `vkQueueSubmit2`.
    Submitting,
    /// The submit thread with a submission passed to `vkQueueSubmit2`, before it hands it to the
    /// completion side ([`crate::complete::Done::submitted`]).
    HandOver,
    /// The submit thread with command buffers that end with no submission of their own, before it
    /// hands them to the completion side ([`crate::complete::Done::end_all`]).
    Ended,
    /// An imported or exported block's memory freed ([`free_own`]), before the allocation leaves the
    /// count of those live.
    Counted,
    /// An imported or exported block given back that waits for its sparse bind or the submission
    /// that settles it ([`given_step`]), before it goes back into the queue.
    PutBack,
    /// A wait for no command buffer in flight ([`Pool::await_retired`]), as it begins.
    Retired,
    /// The release of an object the function holds true for ([`Pool::release_marked`]), as it
    /// begins.
    Release(fn(&Free) -> bool),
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

    /// Moves the held clock on by `nanos` and wakes the block-maker thread, waiting for no pass.
    pub(crate) fn move_on(&self, nanos: u64) {
        self.0.held_clock.fetch_add(nanos, Ordering::SeqCst);
        self.0.nudge();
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
/// while it is being made waits for that make, counted in
/// [`Metrics::maker_waits`](crate::Metrics::maker_waits), as does a take of the ring's first block
/// from before it; where the make has not begun or failed, or the thread had stopped, the call
/// makes it on its own thread with the same function, counted at its [`Site`].
/// The staging regions are made by the copies that need them ([`crate::staging`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Internal {
    /// The zero source of the fills' and new textures' copies ([`crate::fill::make`]).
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

/// What the idle rule asks of a store.
enum Rule {
    /// No idle allocation that the rule weighs.
    Keep,
    /// The next wake of the idle rule, including a deferred free of a buffer unit.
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
    /// The store's idle long allocations held more than [`IDLE_LONG_BYTES`]: the oldest of them
    /// but the newest, whatever its age.
    OverBound,
}

/// What an allocation took ([`allocate_spilling`]), kept with it, so its free gives back the same.
#[derive(Clone, Copy)]
pub(crate) struct Took {
    /// Its bytes.
    pub(crate) bytes: u64,
    /// They lie in another type than its store's: Private memory that spilled.
    pub(crate) spilled: bool,
    /// Its part of the host charge ([`Gauges::host_bytes`](crate::Gauges::host_bytes)): its bytes
    /// where they are the host's ([`holds_host_memory`]), else 0.
    pub(crate) charged: u64,
}

impl Took {
    /// The gauges of a texture's own allocation rise as it is made; its host charge rose already.
    pub(crate) fn texture_made(self, counters: &Counters) {
        counters.rise_by(Gauge::TextureOwnBytes, self.bytes);
        if self.spilled {
            counters.rise_by(Gauge::SpilledBytes, self.bytes);
        }
    }

    /// The gauges of a texture's own allocation fall once it is freed, its host charge with them.
    pub(crate) fn texture_freed(self, counters: &Counters) {
        counters.fall(Gauge::Blocks);
        counters.fall_by(Gauge::TextureOwnBytes, self.bytes);
        if self.spilled {
            counters.fall_by(Gauge::SpilledBytes, self.bytes);
        }
        counters.fall_by(Gauge::HostBytes, self.charged);
    }
}

/// Memory of its own that an object of another thread held, given back for the block-maker thread
/// to free in the form of every free it makes ([`free`]), its gauges falling after the free.
pub(crate) enum Loose {
    /// A texture's or a shadow's image-dedicated allocation (`crate::texture::Backing::Own`).
    Texture {
        memory: vk::DeviceMemory,
        took: Took,
    },
    /// A surface plane's import (`crate::texture::Backing::Import`) of `bytes`.
    SurfaceImport {
        memory: vk::DeviceMemory,
        bytes: u64,
    },
    /// A texture's own import of the dma-buf its buffer lies in
    /// (`crate::texture::Backing::OverImport`), whose pages the dma-buf's import counts.
    OverImport { memory: vk::DeviceMemory },
    /// A buffer on memory of its own, with the gauge besides [`Gauge::Blocks`] its free lowers, and
    /// by how much: an idle preprocess region, parameter ring block or staging region, or a long
    /// write's own block after its command buffer, which no such gauge counts.
    Buffer(OwnBuffer, Option<(Gauge, u64)>),
}

impl Loose {
    /// Its memory's bytes, which count in
    /// [`Gauges::unfreed_bytes`](crate::Gauges::unfreed_bytes) from its give-back to its free.
    fn bytes(&self) -> u64 {
        match self {
            Loose::Texture { took, .. } => took.bytes,
            Loose::SurfaceImport { bytes, .. } => *bytes,
            Loose::Buffer(own, _) => own.bytes,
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
    /// ([`State::freeing`]).
    Passing,
    /// A unit of the store ahead of need ([`ahead`]), off the lock.
    Making(Store),
    /// An internal it took up ([`State::asked`]), off the lock.
    Internal(Internal),
    /// Its sleep, begun at this count of [`State::wakes`]: a higher count is a wake it has not
    /// looked at yet.
    Asleep(u64),
}

/// Why the block-maker thread's last make ahead of need of a store was not made ([`ahead`]). The
/// store's next take or give-back has the thread try again.
#[derive(Clone, Copy)]
enum Unmade {
    /// The make failed.
    Failed,
    /// The consumer's limit refused it ([`Limit::HostMemory`]) at this host charge
    /// ([`Gauges::host_bytes`](crate::Gauges::host_bytes)): the thread also tries again once the
    /// charge is below it.
    Limited(u64),
}

struct State {
    /// The device's counters, whose gauges follow each change of what the pool holds.
    counters: Counters,
    /// Per store, its allocations in the order they were made.
    allocations: [Vec<Allocation>; STORES],
    /// Imported and exported blocks given back, with the imports' releases, for the block-maker
    /// thread to free, each with its [`Wait`].
    owned: VecDeque<(Given, Wait)>,
    /// The buffers of those out of [`owned`](Self::owned) to be freed, one a thread that frees one
    /// ([`given_step`]).
    taken: Vec<vk::Buffer>,
    /// Memory of its own other threads' objects held, given back for the block-maker thread to
    /// free, each with when it was given back, on the idle rule's clock ([`Pool::clock`]).
    loose: VecDeque<(Loose, u64)>,
    /// The releases of imports freed on another thread than the block-maker, in an allocation's
    /// own pass ([`free_idle_inline`]), for that thread to run: each counts as a release waiting
    /// until it returned.
    releases: VecDeque<Release>,
    /// Objects and indices released while work was in flight, each with its [`Wait`], in the
    /// order of those, for the block-maker thread to hand to the reaper ([`Pool::release`]).
    held: VecDeque<(Free, Wait)>,
    /// The block-maker has the last entry of [`held`](Self::held) out of the queue. Until it has
    /// handed it on, a later release must still queue behind it.
    handing_off_release: bool,
    /// Per store, why the block-maker thread could not make the last allocation it tried, where it
    /// could not.
    unmade: [Option<Unmade>; STORES],
    /// Per store, the units that held a block as the last unit made ahead for nothing was made: one
    /// the idle rule freed before any take landed in it. While as many hold a block, the store is
    /// as large as its program last needed it, and the block-maker thread makes it no unit ahead
    /// ([`owes`](Self::owes)). None once a take of up to a unit finds no room: the program grows.
    enough: [Option<u64>; STORES],
    /// Per store, the idle allocations of it freed last ([`Freed`]).
    freed: [Freed; STORES],
    /// End of the last unit freed by ordinary expiry in the store for buffers alone.
    buffer_freed: Option<u64>,
    /// The frees of the pool's in flight, on any thread ([`Freeing`]), by number, and the next
    /// number: an allocation that failed for want of memory waits for those in flight before its
    /// retry ([`Pool::await_frees`]). At most one a thread.
    freeing: Vec<u64>,
    free_next: u64,
    /// The internals asked of the block-maker thread and not yet taken up, by [`Internal::index`]:
    /// the zero source and the ring's first block from the device's making, and each later ring
    /// block a take asks for.
    asked: [bool; INTERNALS],
    /// Memory another thread made and went on with, whose pages the block-maker thread has the
    /// driver gather ([`gather`]), in the order it was made, and the one it gathers now, off the
    /// lock. What frees such memory takes it out of the first and waits for the second
    /// ([`gathered`]).
    gathers: VecDeque<(vk::DeviceMemory, Mapping)>,
    gathering: Option<vk::DeviceMemory>,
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
    /// Per store, the takes waiting for the block-maker thread's unit ([`Pool::await_unit`]),
    /// which it makes before its other work.
    awaited: [usize; STORES],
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
    /// Per store, the sum of its allocations' shares ([`Share`]), which each change to one moves
    /// ([`moved`](Self::moved)).
    shares: [Share; STORES],
    /// Of [`held`](Self::held) and [`owned`](Self::owned), in that order, the entries waiting
    /// behind a command buffer committed and not yet submitted as the block-maker thread last
    /// looked ([`oldest_over`]), which
    /// [`Gauges::releases_behind_unsubmitted`](crate::Gauges::releases_behind_unsubmitted) sums.
    behind: [u64; 2],
    /// For the device tests: the blocks given back.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    returned: HashSet<BlockId>,
    /// For the device tests: the makes ahead of need are held ([`Pool::hold_ahead`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    ahead_held: bool,
    /// For the device tests: the calls in [`Pool::await_frees`] waiting for a free in flight to
    /// end ([`Pool::free_waiters`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    free_waiters: usize,
    /// For the device tests: the passes of the block-maker thread asked ([`Pool::ask_pass`]), and
    /// those it answered, each once a pass begun after its ask found nothing more to do; and
    /// whether one asked and not yet answered frees what is idle whatever its age.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    passes_asked: u64,
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    passes_answered: u64,
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    short_asked: bool,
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

/// A take no free range fit: the number its block has, and whether the block-maker thread is owed a
/// look all the same ([`Pool::land`]).
#[derive(Clone, Copy)]
struct Missed {
    block: BlockId,
    owed: bool,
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
    host_mapped: bool,
    sides: Sides,
}

impl Carve {
    /// Block `id` of `class` and `len` bytes, the range, taken for buffers alone where
    /// `buffers_only`.
    fn block(self, id: BlockId, class: MemoryClass, len: u64, buffers_only: bool) -> Memory {
        Memory {
            id,
            class,
            len,
            buffers_only,
            allocation: self.allocation,
            memory: self.memory,
            base: self.base,
            buffer: self.buffer,
            address: self.address,
            mapping: self.mapping,
            device_local: self.device_local,
            spilled: self.spilled,
            host_mapped: self.host_mapped,
            sides: self.sides,
            own: None,
        }
    }
}

impl Pool {
    /// The alignment of a buffer of the pool's usage, which Vulkan's memory requirements gave at
    /// the device's making ([`floor::buffer_requirements`]).
    pub(crate) fn alignment(&self) -> u64 {
        self.alignment
    }

    /// The pool, keeping the Private blocks taken for buffers alone in memory of their own
    /// ([`Store::Buffers`]) where `apart`: where [`Core::buffer_memory`](crate::device::Core) names
    /// a type for them.
    pub(crate) fn apart(mut self, apart: bool) -> Pool {
        self.apart = apart;
        self
    }

    /// The stores the pool keeps.
    pub(crate) fn stores(&self) -> impl Iterator<Item = Store> {
        let count = if self.apart { STORES } else { STORES - 1 };
        Store::ALL.into_iter().take(count)
    }

    /// Those of `class`.
    pub(crate) fn of(&self, class: MemoryClass) -> impl Iterator<Item = Store> {
        self.stores().filter(move |store| store.class() == class)
    }

    /// Where a block of `class` lies, taken for buffers alone where `buffers_only`.
    fn store(&self, class: MemoryClass, buffers_only: bool) -> Store {
        match class {
            MemoryClass::Private if self.apart && buffers_only => Store::Buffers,
            MemoryClass::Private => Store::Private,
            MemoryClass::Shared => Store::Shared,
        }
    }

    /// Where `memory`, a block of the pool, lies.
    pub(crate) fn store_of(&self, memory: &Memory) -> Store {
        self.store(memory.class, memory.buffers_only)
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
            apart: false,
            state: Mutex::new(State {
                counters: counters.clone(),
                allocations: Default::default(),
                owned: VecDeque::new(),
                loose: VecDeque::new(),
                releases: VecDeque::new(),
                held: VecDeque::new(),
                handing_off_release: false,
                unmade: [None; STORES],
                enough: [None; STORES],
                freed: Default::default(),
                buffer_freed: None,
                freeing: Vec::new(),
                taken: Vec::new(),
                free_next: 0,
                // The device's fixed-size internals: the block-maker thread's first work.
                asked: [true; INTERNALS],
                gathers: VecDeque::new(),
                gathering: None,
                replays: 0,
                replayed_at: None,
                maker: Maker::Away,
                awaited: [0; STORES],
                stop: false,
                wakes: 0,
                next_id: 1,
                next_allocation: 1,
                mapped: HashSet::new(),
                unmapped: false,
                shares: [Share::default(); STORES],
                behind: [0, 0],
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                returned: HashSet::new(),
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                ahead_held: false,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                free_waiters: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                passes_asked: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                passes_answered: 0,
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                short_asked: false,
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
            reaching: Reaching::new(),
            frees_done: AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            rounds: AtomicU64::new(0),
            awaiting: AtomicBool::new(false),
            sleeps_to_quiet: AtomicBool::new(false),
            awaiting_retired: AtomicU64::new(0),
            mappings,
            counters,
            granule: GRANULE.max(granularity.next_power_of_two()),
            alignment,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            frees: Mutex::new(Vec::new()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            gates: Mutex::new(Vec::new()),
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
            self.reaching.committed(seq);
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

    /// A command buffer committed retired, completed or ended. Each notes when it ended, before it
    /// leaves the count, so a thread that reads none in flight reads the last one's end too; the
    /// last one in flight wakes the calls waiting for none to be
    /// ([`await_retired`](Self::await_retired)), and the block-maker thread, whose quiet time may
    /// start from then ([`QUIET_NANOS`]), where it does not sleep to such a time already
    /// ([`sleeps_to_quiet`](Self::sleeps_to_quiet)). The end leaves the count before it reads
    /// either, and each is set or cleared before its thread reads the count, so the end wakes a
    /// thread that read it in flight.
    pub(crate) fn ended(&self) {
        self.last_end.fetch_max(self.clock(), Ordering::SeqCst);
        let last = self.in_flight.fetch_sub(1, Ordering::SeqCst) == 1;
        let wanted = || {
            !self.sleeps_to_quiet.load(Ordering::SeqCst)
                || self.awaiting_retired.load(Ordering::SeqCst) != 0
        };
        if last && wanted() {
            let mut state = self.lock();
            self.wake(&mut state);
        }
    }

    /// Waits, up to `deadline`, until no command buffer committed is in flight
    /// ([`in_flight`](Self::in_flight)): true once none is, false at the deadline. Woken by the
    /// last one's end ([`ended`](Self::ended)), which takes the pool's lock to wake it. `own`: on
    /// the thread that would retire them.
    ///
    /// Err: [`Refusal::WaitOnOwnThread`] on that thread while one is in flight, one committed
    /// during the call too.
    pub(crate) fn await_retired(
        &self,
        deadline: Option<Instant>,
        own: bool,
    ) -> Result<bool, Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.meet(|at| matches!(at, GateAt::Retired));
        self.awaiting_retired.fetch_add(1, Ordering::SeqCst);
        let mut state = self.lock();
        let retired = loop {
            if self.in_flight() == 0 {
                break Ok(true);
            }
            if own {
                break Err(Error::Refused(Refusal::WaitOnOwnThread));
            }
            state = match deadline {
                None => self.wait(state),
                Some(deadline) => match deadline.checked_duration_since(Instant::now()) {
                    Some(left) if !left.is_zero() => self.wait_for(state, left),
                    _ => break Ok(false),
                },
            };
        };
        drop(state);
        self.awaiting_retired.fetch_sub(1, Ordering::SeqCst);
        retired
    }

    /// For the device tests: has the block-maker thread free, now, every idle allocation the idle
    /// rule weighs, and each idle preprocess region, ring block and staging region past the first,
    /// whatever their age ([`Pass::Short`]; the reserves stay), as a call short of memory frees
    /// them on its own thread ([`free_idle_inline`]), and waits for its answer up to `deadline`: true once a pass of the
    /// thread that began after the ask has found nothing more to free, false at the deadline or
    /// where the thread is stopped. An allocation whose work is not yet complete stays. The caller
    /// holds no work lock, which the pass takes ([`crate::submit::Work::idle_region`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn free_idle_now(&self, deadline: Instant) -> bool {
        self.ask_pass(true, deadline)
    }

    /// For the device tests: asks the block-maker thread for a pass, one that frees what is idle
    /// whatever its age where `short`, and waits for its answer up to `deadline`: true once a pass
    /// that began after the ask has found nothing more to do, false at the deadline or where the
    /// thread is stopped.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn ask_pass(&self, short: bool, deadline: Instant) -> bool {
        let mut state = self.lock();
        state.passes_asked += 1;
        state.short_asked |= short;
        let asked = state.passes_asked;
        self.wake(&mut state);
        while state.passes_answered < asked {
            let left = deadline.saturating_duration_since(Instant::now());
            if state.stop || left.is_zero() {
                return false;
            }
            state = self.wait_for(state, left);
        }
        true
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
    /// idle allocation's free runs the consumer's [`BlockMappings::unmap`] first, which waits for
    /// no thread inside a runtime call and for no work of the device's. An import's release runs
    /// after its free ended ([`free_own`]).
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
    /// is Some, noted then ([`Reaching::noted`]): an image whose last holder, which kept it for
    /// its own work (an upload, a command buffer), let it go once that work retired. It waits for
    /// the work committed before the program let go, not for later commits, which cannot reach
    /// it, and goes among the releases waiting in the order of their waits, after its equals.
    pub(crate) fn release_marked(&self, core: &Core, object: Free, marked: Option<Wait>) {
        // The device tests' gate for a release of this kind, where they set one.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.meet(|at| matches!(at, GateAt::Release(of) if of(&object)));
        let now = (self.reaching).over(marked.unwrap_or_else(|| self.reaching.noted()));
        if now
            && matches!(
                object,
                Free::TextureIndex(..)
                    | Free::TexelIndex(..)
                    | Free::SamplerIndex(..)
                    | Free::LevelElements(..)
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
        // Noted under the lock, or placed by what it was noted at, the waits rise along the queue:
        // the entries whose waits are over are its first, which the block-maker thread hands on in
        // one pass.
        let wait = marked.unwrap_or_else(|| self.reaching.noted());
        let at = (state.held).partition_point(|&(_, other)| other <= wait);
        state.held.insert(at, (object, wait));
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
        if state.awaited != [0; STORES] {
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

    /// For the device tests: whether the class holds a wholly free unit ([`State::whole`]), so
    /// the block-maker thread makes nothing for it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stocked(&self, class: MemoryClass) -> bool {
        let state = self.lock();
        self.of(class).all(|store| state.whole(store))
    }

    /// For the device tests: whether the block-maker thread's last make of the class failed
    /// ([`Unmade::Failed`]), so it makes nothing ahead of need for it until the class's next take
    /// or give-back.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn failed(&self, class: MemoryClass) -> bool {
        let state = self.lock();
        (self.of(class)).any(|store| matches!(state.unmade[store.index()], Some(Unmade::Failed)))
    }

    /// For the device tests: has the block-maker thread try again the makes ahead of need it could
    /// not make ([`State::unmade`]), as each class's next take or give-back has it do.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn retry_failed(&self) {
        let mut state = self.lock();
        state.unmade = [None; STORES];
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
        (self.of(class))
            .flat_map(|store| &state.allocations[store.index()])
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
        (self.of(class))
            .flat_map(|store| &state.allocations[store.index()])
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
    /// ([`free_idle_now`](Self::free_idle_now), [`free_idle_inline`]), which no hold delays. A pass
    /// begun before the hold read the clock running, and may have found the device quiet: it has
    /// ended, its free with it, once this returns, so a count read then holds it. A hold from the
    /// device's making met no such pass, and waits for none.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_idle_clock(&self) -> IdleClockHold<'_> {
        // The quiet time runs from the held time, set under the pool's lock with the hold, so no
        // pass reads the one without the other.
        let state = self.lock();
        let held = self.held_clock.load(Ordering::SeqCst);
        let from_making = self.held_from_making.swap(false, Ordering::SeqCst);
        let at = match from_making {
            true => held,
            false => {
                assert_eq!(held, 0, "the idle clock is held already");
                crate::host_time().max(1)
            }
        };
        self.held_clock.store(at, Ordering::SeqCst);
        self.last_event.store(at, Ordering::SeqCst);
        let begun = state.passes_begun;
        drop(state);
        // Made before the wait, so a panic in it lets the clock go on.
        let hold = IdleClockHold(self);
        if !from_making {
            let what = "the end of the block-maker thread's pass begun before the hold";
            crate::tests::command::on_device::within(what, || {
                let state = self.lock();
                state.passes_begun > begun || matches!(state.maker, Maker::Asleep(_) | Maker::Away)
            });
        }
        hold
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
        let deadline = Instant::now() + crate::tests::command::on_device::PATIENCE;
        assert!(
            self.ask_pass(false, deadline),
            "timed out waiting for a pass of the block-maker thread"
        );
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
    /// patience. A store that holds no wholly free unit meanwhile ([`State::whole`]) gets none:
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

    /// For the device tests: the passes asked so far ([`ask_pass`](Self::ask_pass)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn asks(&self) -> u64 {
        self.lock().passes_asked
    }

    /// For the device tests: the next thread at `at` meets `gate`, once, after those that meet the
    /// gates set there before.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate(&self, at: GateAt, gate: Gate) {
        lock(&self.gates).push((at, gate));
    }

    /// For the device tests: meets the first gate set where `here` holds, where one is, and takes it
    /// away.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn meet(&self, here: impl Fn(&GateAt) -> bool) {
        let gate = {
            let mut gates = lock(&self.gates);
            (gates.iter().position(|(at, _)| here(at))).map(|at| gates.remove(at))
        };
        if let Some((_, (arrived, go))) = gate {
            let _ = arrived.send(());
            let _ = go.recv();
        }
    }

    /// For the device tests: whether memory waits for the block-maker thread to have its pages
    /// gathered ([`gather`]), or is with it now.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gathers(&self) -> bool {
        let state = self.lock();
        !state.gathers.is_empty() || state.gathering.is_some()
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
    /// [`BlockMappings::map`] maps first, counted at `site`. A block's bytes are undefined. `image` is
    /// the image a texture block is taken for: the block's allocation has a place for it on its
    /// kind's side ([`Sides`]).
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
        holds: Holds,
    ) -> Result<Memory, Error> {
        let store = self.store(class, holds.buffers_only());
        let started = crate::host_time();
        let (len, align) = self.shape(len, max)?;
        let want = Want { len, align, holds };
        let missed = match self.land(store, want, site, started)? {
            Ok(memory) => return Ok(memory),
            Err(missed) => missed,
        };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.meet(|at| matches!(at, GateAt::Miss));
        let Missed { block, owed } = missed;
        if let Some(memory) = self.await_unit(core, store, want, missed, site, started)? {
            return Ok(memory);
        }
        // An allocation made wakes the block-maker thread as it joins the pool. One that was not
        // leaves the thread the look this take owed it.
        let memory = (self.own(core, store, want, block, site)).inspect_err(|_| {
            if owed {
                self.wake(&mut self.lock());
            }
        })?;
        Ok(self.took(memory, started, true))
    }

    /// A take's block counted: its bytes placed, and its time from `started`, `made` where the
    /// take made its allocation.
    fn took(&self, memory: Memory, started: u64, made: bool) -> Memory {
        self.counters
            .rise_by(memory.class.placed_gauge(), memory.len);
        let nanos = crate::host_time() - started;
        (self.counters).timed(Part::Take, memory.len, nanos, made);
        memory
    }

    /// The part of [`take`](Self::take) that needs no device: the block `want` asks for, landed in
    /// the first free range that fits; else, where none does, what the rest of the take needs of
    /// it.
    ///
    /// Err: [`Error::Quiesced`] once the pool is stopped.
    fn land(
        &self,
        store: Store,
        want: Want,
        site: Site,
        started: u64,
    ) -> Result<Result<Memory, Missed>, Error> {
        let index = store.index();
        let mut state = self.lock();
        let locked = crate::host_time();
        self.counters
            .timed(Part::TakeLock, 0, locked.saturating_sub(started), false);
        // A take is a pool event: the block-maker thread tries a failed allocation again.
        let cleared = state.unmade[index].take().is_some();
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
        // The block-maker thread looks where a failed store tries again, the events reached the
        // count the thread waits for, or the device was quiet.
        let owed = cleared || due || quiet;
        let Some(fit) = state.fit(store, want) else {
            // The program grows past what was enough.
            if want.len <= ALLOCATION_LEN {
                state.enough[index] = None;
            }
            return Ok(Err(Missed { block: id, owed }));
        };
        let block = self.landed(state, store, fit, (id, want), site, owed);
        Ok(Ok(self.took(block, started, false)))
    }

    /// The block `id` of `len` bytes at `fit`, the free range of the store a take at `site` lands
    /// in: counted, and the block-maker thread woken where the take is owed a look, as it landed
    /// in an idle allocation (the store's last wholly free unit among them, which the thread
    /// makes again) or as `owed` says.
    fn landed(
        &self,
        mut state: MutexGuard<'_, State>,
        store: Store,
        (carve, idle_since, long, ahead): Fit,
        (id, want): (BlockId, Want),
        site: Site,
        owed: bool,
    ) -> Memory {
        if ahead {
            self.counters.site_take_ahead(site, want.len);
        }
        if let Some(since) = idle_since {
            (self.counters).reused_idle(self.clock().saturating_sub(since.at));
        }
        if long {
            self.counters.count(match store.class() {
                MemoryClass::Private => Metric::PrivateLongReuses,
                MemoryClass::Shared => Metric::SharedLongReuses,
            });
        }
        self.counters.count(Metric::TakesFromFreeRanges);
        if idle_since.is_some() || owed {
            self.wake(&mut state);
        }
        drop(state);
        carve.block(id, store.class(), want.len, want.holds.buffers_only())
    }

    /// The part of [`take`](Self::take) after no free range fit: the block `missed` numbered, in
    /// a range that fits by now, as memory came back or a unit joined the pool since the take's
    /// first look; else, for a take of up to a unit, in the unit of its store the block-maker
    /// thread is making or makes next ([`State::makes`]). The take waits for the rest of that
    /// make, where an allocation of its own would be a second one beside it, and is counted in
    /// [`Metrics::take_unit_waits`](crate::Metrics::take_unit_waits). While it waits the thread
    /// makes the unit before its other work, and holds the make for no submit call
    /// ([`SubmitCalls::hurry`]). `None`, for the take to allocate at once, where the thread is
    /// inside a free, an internal's make or another store's, where the make failed, and on that
    /// thread. The thread tells the takes that wait as it goes on to any of those, or to sleep.
    ///
    /// Err: [`Error::Quiesced`] once the pool is stopped.
    fn await_unit(
        &self,
        core: &Core,
        store: Store,
        want: Want,
        missed: Missed,
        site: Site,
        started: u64,
    ) -> Result<Option<Memory>, Error> {
        let len = want.len;
        let waits = len <= ALLOCATION_LEN && !on_maker();
        let mut waited = None;
        let mut state = self.lock();
        let fit = loop {
            if state.stop {
                break Err(Error::Quiesced);
            }
            if let Some(fit) = state.fit(store, want) {
                break Ok(Some(fit));
            }
            if !waits || !state.makes(store) {
                break Ok(None);
            }
            if waited.is_none() {
                state.awaited[store.index()] += 1;
                // In a pass that is past its look for such a take, the thread makes another for
                // the wake.
                if state.maker == Maker::Passing {
                    self.wake(&mut state);
                }
                waited = Some((crate::host_time(), core.submit_calls.hurry()));
            }
            state = self.wait(state);
        };
        if let Some((since, hurry)) = waited {
            drop(hurry);
            state.awaited[store.index()] -= 1;
            let nanos = crate::host_time().saturating_sub(since);
            (self.counters).timed(Part::TakeWait, len, nanos, false);
        }
        let Some(fit) = fit? else {
            return Ok(None);
        };
        let block = self.landed(state, store, fit, (missed.block, want), site, missed.owed);
        Ok(Some(self.took(block, started, false)))
    }

    /// For the instruction budget's tests: a take of `len` bytes of `class` that lands in the
    /// allocations the pool holds ([`land`](Self::land)), a texture block for `image`, with no
    /// device; `None` where none fits.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn land_for_test(
        &self,
        class: MemoryClass,
        len: u64,
        image: Option<Fits>,
    ) -> Option<Memory> {
        let (len, align) = self.shape(len, u64::MAX).ok()?;
        let site = match (class, image) {
            (MemoryClass::Shared, _) => Site::SharedTake,
            (MemoryClass::Private, None) => Site::PrivateTake,
            (MemoryClass::Private, Some(_)) => Site::TextureBlock,
        };
        let holds = image.map_or(Holds::Anything, Holds::Images);
        let want = Want { len, align, holds };
        self.land(self.store(class, false), want, site, crate::host_time())
            .ok()?
            .ok()
    }

    /// For the tests: the oldest idle allocation of `class` the idle rule weighs, and how many bytes
    /// it keeps in reserve, in a pass for a call short of memory where `short`.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn weighed_for_test(
        &self,
        class: MemoryClass,
        short: bool,
    ) -> (Option<AllocationId>, u64) {
        let store = self.store(class, false);
        let state = self.lock();
        let pass = if short {
            Pass::Short
        } else {
            Pass::At(self.stamp())
        };
        let (oldest, reserve) = state.aging(store, pass);
        let named = |(_, memory)| {
            (state.allocations[store.index()].iter())
                .find(|allocation| allocation.memory == memory)
                .map(|allocation| allocation.id)
        };
        (oldest.and_then(named), reserve)
    }

    /// For the tests: `count` idle unit allocations of `class`, of [`ALLOCATION_LEN`] each, spilled
    /// ones where `spilled`, made up of handles no Vulkan call is given: a pool that holds them is
    /// never given a device, and its takes land in them ([`land_for_test`](Self::land_for_test)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn stock_for_test(&self, class: MemoryClass, count: u64, spilled: bool) {
        use ash::vk::Handle;
        let mut state = self.lock();
        for _ in 0..count {
            let store = self.store(class, false);
            let make = state.making(store, MakeCause::Ahead);
            let id = make.id;
            state.push(Allocation {
                id,
                store,
                memory: vk::DeviceMemory::from_raw(id.0),
                buffer: vk::Buffer::from_raw(id.0),
                address: id.0 * ALLOCATION_LEN,
                opaque: Opaque::default(),
                len: ALLOCATION_LEN,
                mapping: None,
                device_local: !spilled,
                spilled,
                host_mapped: false,
                charged: 0,
                free: Ranges::new(ALLOCATION_LEN),
                sides: Sides::new(ALLOCATION_LEN),
                live: 0,
                placed: 0,
                texture: false,
                idle_since: self.stamp(),
                wait: Wait::default(),
                make,
                retiring: false,
                reused: false,
                ahead: None,
            });
        }
    }

    /// Makes the block `id` that `want` asks for at the start of an allocation of its own, of
    /// [`ALLOCATION_LEN`] or `len` where that is longer, whose rest later takes share, counted at
    /// `site`; the consumer maps the allocation first.
    fn own(
        &self,
        core: &Core,
        store: Store,
        want: Want,
        id: BlockId,
        site: Site,
    ) -> Result<Memory, Error> {
        let len = want.len;
        let make = self.lock().making(store, MakeCause::Take);
        let length = len.max(ALLOCATION_LEN);
        let allocation = make_allocation(core, store, length, Some(site), make, None)?;
        let (bytes, nanos) = (allocation.len, allocation.make.nanos);
        let made = make.start + nanos;
        (self.counters).timed(Part::TakeMake, bytes, nanos, true);
        let (mut allocation, mapped) = self.map_made(core, allocation, store.class(), true);
        if self.mappings.is_some() {
            (self.counters).timed(Part::TakeMap, bytes, crate::host_time() - made, false);
        }
        if !mapped {
            free_allocation(core, allocation);
            return Err(Error::Limit(Limit::AllocationNotMapped {
                class: store.class(),
                len,
            }));
        }
        let base = allocation.take(want).unwrap_or(0);
        let memory =
            allocation
                .carve(base)
                .block(id, store.class(), len, want.holds.buffers_only());
        allocation.place(len, want.holds.image().is_some());
        let mut state = self.lock();
        state.push(allocation);
        self.wake(&mut state);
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
            self.counters.count(Metric::AllocationMapRefusals);
            return false;
        }
        self.counters.count(match on_take {
            true => Metric::AllocationsMappedOnTakes,
            false => Metric::AllocationsMapped,
        });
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

    /// Sets the idle rule's gauges of each class: when the oldest idle allocation the rule weighs
    /// became idle, and its reserve's bytes ([`State::aging`]). The block-maker thread sets them at
    /// the start of each pass, which follows each change that moves them (an allocation gone idle,
    /// or taken again, wakes it), and the device's making as it stocks the pool.
    fn age(&self, state: &State) {
        for class in MemoryClass::ALL {
            let aged =
                || (self.of(class)).map(|store| state.aging(store, Pass::At(Stamp::default())));
            let oldest = (aged().filter_map(|(weighed, _)| weighed))
                .map(|(since, _)| since.at)
                .min()
                .unwrap_or(0);
            let reserve = aged().map(|(_, reserve)| reserve).sum();
            let (since, bytes) = class.aging_gauges();
            self.counters.set(since, oldest);
            self.counters.set(bytes, reserve);
        }
    }

    /// The idle rule for `store` in `pass`: its next allocation to free is a retiring one, a
    /// spilled one that emptied, so the next allocation tries device-local memory again; else,
    /// while the device is in use, the oldest idle long allocation but the newest where the
    /// store's idle long allocations hold more than [`IDLE_LONG_BYTES`] ([`State::over_bound`]),
    /// whatever its age; else the oldest idle one it weighs ([`State::aging`]), once it is due
    /// ([`idle_due`]), whatever its age for a call short of memory, and with the store's reserve
    /// weighed too once the device is quiet and holds no block.
    fn rule(&self, state: &State, store: Store, pass: Pass) -> Rule {
        let allocations = &state.allocations[store.index()];
        if let Some(retiring) = (allocations.iter()).find(|allocation| allocation.retiring) {
            return Rule::Free(retiring.memory, Cause::Spilled);
        }
        let (oldest, reserve) = state.aging(store, pass);
        let Some((since, memory)) = oldest else {
            return Rule::Keep;
        };
        match pass {
            Pass::Short => Rule::Free(memory, Cause::Short),
            Pass::Quiet => Rule::Free(memory, Cause::Quiet),
            Pass::At(now) => match (state.over_bound(store), idle_due(since, now)) {
                (Some(long), _) => Rule::Free(long, Cause::OverBound),
                (None, Due::Now) => self
                    .buffer_wake(state, store, reserve, since.at, now)
                    .map_or(Rule::Free(memory, Cause::PassedOver), Rule::KeepUntil),
                (None, due) => Rule::KeepUntil(Wake::of(due)),
            },
        }
    }

    /// A free can hold a submission inside the driver. Leave whole units available for
    /// the next burst until a pause, unless the pool has a reason to give memory back.
    /// Only the ordinary pass, after both idle bounds, looks here.
    fn buffer_wake(
        &self,
        state: &State,
        store: Store,
        reserve: u64,
        since: u64,
        now: Stamp,
    ) -> Option<Wake> {
        if store != Store::Buffers || reserve != ALLOCATION_LEN || state.replaying(now.events) {
            return None;
        }
        let spare = state.shares[store.index()].idle.saturating_sub(reserve);
        if spare > BUFFER_SPARES * ALLOCATION_LEN
            || state.awaited != [0; STORES]
            || state.unmade.iter().any(Option::is_some)
            || state.owned.len() + state.loose.len() > MOMENT_PIECES
            || self.counters.live(Gauge::UnfreedBytes) > MOMENT_BYTES
            || state.allocations[store.index()].iter().any(|a| {
                a.live == 0
                    && (a.len != ALLOCATION_LEN || !a.device_local || a.spilled || !a.spare())
            })
        {
            return None;
        }
        let last = self
            .last_event
            .load(Ordering::SeqCst)
            .max(self.last_end.load(Ordering::SeqCst));
        // Even continuous activity gives way after a second of this allocation's own idle
        // time. Space the four frees by an idle age each. Neither a later burst nor another
        // free can move the last deadline past 1.75 s from this allocation's return.
        let first = since.saturating_add(MOMENT_NANOS);
        let last_due = first.saturating_add((BUFFER_SPARES - 1) * IDLE_AGE_NANOS);
        let pause = last.saturating_add(BUFFER_PAUSE_NANOS).min(first);
        let at = match state.buffer_freed.filter(|&at| at <= now.at) {
            Some(at) => pause.max(at.saturating_add(IDLE_AGE_NANOS)).min(last_due),
            None => pause,
        };
        (at > now.at).then_some(Wake::of(Due::At(at)))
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
                buffers_only: false,
                host_mapped: false,
            });
        }
        let mut state = self.lock();
        let allocation =
            (state.find(self.store_of(memory), memory.memory)).ok_or(Error::Quiesced)?;
        Ok(BlockCaptureInfo {
            class: memory.class,
            alloc_len: allocation.len,
            offset: memory.base,
            len: memory.len,
            gpu_address: memory.address,
            opaque_buffer_address: allocation.opaque.buffer,
            opaque_memory_address: allocation.opaque.memory,
            imported: false,
            buffers_only: memory.buffers_only,
            host_mapped: allocation.host_mapped,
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
        while matches!(
            state.maker,
            Maker::Making(_) | Maker::Internal(Internal::RingBlock)
        ) {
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
            .map(|a| (a.store, a.memory))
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
            for (store, memory) in met {
                let mut state = self.lock();
                let idle = (state.find(store, memory))
                    .is_some_and(|a| a.live == 0 && self.reaching.over(a.wait));
                let Some(allocation) = idle.then(|| state.take_out(store, memory)).flatten() else {
                    continue;
                };
                let free = Freeing::begin(self, &mut state);
                drop(state);
                let len = allocation.len;
                free_idle(core, allocation, Cause::Short);
                free.ended();
                self.lock().freed[store.index()].note(len, crate::host_time());
            }
        }
        // And what it began to free since, which it does while a replay runs.
        self.await_frees(0);
    }

    /// Takes block `capture` of the pool again at its device address: a free range of the
    /// allocation of its store and length that this device holds at that address, where there is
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
            buffers_only,
            ..
        } = capture;
        let store = self.store(class, buffers_only);
        let index = store.index();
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
            state.unmade[index] = None;
            let id = number(&mut state);
            if let Some(carve) = state.take_at(store, wanted, alloc_len, offset, len) {
                self.wake(&mut state);
                drop(state);
                return Ok(self.took(carve.block(id, class, len, buffers_only), started, false));
            }
            state.replays += 1;
            id
        };
        let _replaying = Replaying(self);
        self.await_maker();
        let met = {
            let mut state = self.lock();
            if let Some(carve) = state.take_at(store, wanted, alloc_len, offset, len) {
                drop(state);
                return Ok(self.took(carve.block(id, class, len, buffers_only), started, false));
            }
            self.idle_at(&state, wanted, alloc_len)
        };
        self.clear(core, met, wanted, alloc_len);
        let make = self.lock().making(store, MakeCause::Replay);
        let opaque = Opaque {
            buffer: capture.opaque_buffer_address,
            memory: capture.opaque_memory_address,
        };
        let replay = Some((opaque, capture.host_mapped));
        let allocation = make_allocation(core, store, alloc_len, Some(site), make, replay)?;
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
        let memory = allocation.carve(offset).block(id, class, len, buffers_only);
        allocation.held(offset + len);
        allocation.place(len, false);
        self.lock().push(allocation);
        Ok(self.took(memory, started, true))
    }

    /// The device's buffers, those of `spans`' imported and exported blocks among them, that live
    /// until the command buffer committed at `place` retires, one in flight that may reach past what
    /// it keeps ([`Reaching`]): each that holds a block, as what is given back from here on waits for
    /// that command buffer, and each whose last block was given back since its commit.
    pub(crate) fn reached(&self, spans: &crate::fault::Spans, place: u64) -> Reached {
        let state = self.lock();
        let mut buffers = spans.own();
        let going = |buffer: vk::Buffer| {
            let mut given = state.owned.iter();
            state.taken.contains(&buffer)
                || given.any(|(own, wait)| own.memory.buffer == buffer && !wait.holds(place))
        };
        if !(state.taken.is_empty() && state.owned.is_empty()) {
            buffers.retain(|&(buffer, ..)| !going(buffer));
        }
        let live = |of: &&Allocation| of.live != 0 || of.wait.holds(place);
        let pool = state.allocations.iter().flatten().filter(live);
        buffers.extend(pool.map(|of| (of.buffer, of.address, of.len)));
        buffers.sort_unstable_by_key(|&(_, address, _)| address);
        Reached(buffers)
    }

    /// Takes back a block taken with [`take`](Self::take): its bytes are a free range of its
    /// allocation at once.
    pub(crate) fn give_back(&self, memory: Memory) {
        let store = self.store_of(&memory);
        // The device tests' gate before the pool's lock, where they set one for this block.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.meet(|at| matches!(at, GateAt::GiveBack(id) if *id == memory.id));
        self.counters
            .fall_by(memory.class.placed_gauge(), memory.len);
        let mut state = self.lock();
        // A failed or limited store tries again.
        let cleared = state.unmade[store.index()].take().is_some();
        let moved = (state.find(store, memory.memory)).map(|allocation| {
            let out = Share::of(allocation);
            allocation.free.give(memory.base, memory.len);
            if allocation.texture {
                allocation.sides = memory.sides;
            }
            allocation.live -= 1;
            allocation.placed -= memory.len;
            if allocation.live == 0 {
                allocation.texture = false;
                // Its idle time starts now, however long ago the block was released.
                allocation.idle_since = self.stamp();
                // Noted under the lock, by the give-back that makes it idle: each earlier
                // give-back of its blocks held the lock before this one, so the work committed
                // before any of them was committed before this read, which waits for it.
                allocation.wait = self.reaching.noted();
                allocation.retiring = allocation.spilled;
                allocation.reused = false;
            }
            (out, Share::of(allocation), allocation.live == 0)
        });
        let mut idle = false;
        if let Some((out, in_, went_idle)) = moved {
            state.moved(store, out, in_);
            idle = went_idle;
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        state.returned.insert(memory.id);
        // The block-maker thread runs the idle rule where an allocation went idle, and makes again
        // what its store failed to make.
        if idle || cleared {
            self.wake(&mut state);
        }
    }

    /// Takes back an imported or exported block, for the block-maker thread to free, and then to
    /// run an import's release. It counts as a release waiting until it is freed.
    fn give_back_own(&self, given: Given) {
        // Noted under the lock, as a release's ([`release`](Self::release)).
        let mut state = self.lock();
        let wait = self.reaching.noted();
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
        state.loose.push_back((loose, self.clock()));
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
        }
        asked
    }

    /// For the device tests: the takes waiting in [`Pool::await_unit`].
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn takes_waiting(&self) -> usize {
        self.lock().awaited.iter().sum()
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
        while state.asked.contains(&true) || matches!(state.maker, Maker::Internal(_)) {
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
    /// Moves the sum of `store`'s shares as one of its allocations goes from `out` to `in_`, and sets
    /// the gauges that show it, with no walk of the allocations: its idle allocations' bytes and the
    /// bytes of its long allocations that hold a block of a later take; the allocations that hold a
    /// block in use, with the other stores'; and the Private class's blocks the consumer took. Each
    /// change to an allocation the pool holds goes through here. The idle rule's own gauges, its
    /// oldest idle time and its reserve, are the block-maker thread's ([`Pool::age`]).
    fn moved(&mut self, store: Store, out: Share, in_: Share) {
        let index = store.index();
        self.shares[index] = self.shares[index].moved(out, in_);
        let class = store.class();
        // The class's: of both stores where the pool keeps the blocks of buffers alone apart.
        let share = match store {
            Store::Shared => self.shares[index],
            Store::Private | Store::Buffers => self.shares[Store::Private.index()]
                .moved(Share::default(), self.shares[Store::Buffers.index()]),
        };
        let counters = &self.counters;
        counters.set(class.idle_gauge(), share.idle);
        let in_use = self.shares.iter().map(|share| share.in_use).sum();
        counters.set(Gauge::AllocationsInUse, in_use);
        counters.set(class.long_reused_gauge(), share.reused);
        // The consumer's Private allocations: those holding a block it took, which no texture
        // block shares; and the units that hold a block, and the consumer's bytes in them: a
        // texture block's places count in `crate::places`, as its block fills its unit.
        if class == MemoryClass::Private {
            counters.set(Gauge::PrivateTakeHeldBytes, share.held);
            counters.set(Gauge::PrivateTakeBytes, share.placed);
            counters.set(Gauge::PrivateTakeSparseBytes, share.sparse_bytes);
            counters.set(Gauge::PrivateTakeSparseAllocations, share.sparse);
            counters.set(Gauge::PrivateUnits, share.units);
            match in_.unit_bytes > out.unit_bytes {
                true => {
                    counters.rise_by(Gauge::PrivateUnitUsedBytes, in_.unit_bytes - out.unit_bytes)
                }
                false => {
                    counters.fall_by(Gauge::PrivateUnitUsedBytes, out.unit_bytes - in_.unit_bytes)
                }
            }
        }
    }

    /// Notes `behind` entries of the queue at `slot` ([`HELD`], [`OWNED`]) waiting behind a
    /// command buffer committed and not yet submitted, moving the gauge by the difference.
    fn set_behind(&mut self, slot: usize, behind: u64) {
        let counters = &self.counters;
        let was = self.behind[slot];
        self.behind[slot] = behind;
        match behind > was {
            true => counters.rise_by(Gauge::ReleasesBehindUnsubmitted, behind - was),
            false => counters.fall_by(Gauge::ReleasesBehindUnsubmitted, was - behind),
        }
    }

    /// One more free in flight ([`Freeing`]), counted in `Gauges::frees_in_flight`: its number.
    fn free_begin(&mut self) -> u64 {
        let id = self.free_next;
        self.free_next += 1;
        self.freeing.push(id);
        (self.counters).set(Gauge::FreesInFlight, self.freeing.len() as u64);
        id
    }

    /// The free in flight that `id` numbers ended, and leaves `Gauges::frees_in_flight`. The
    /// caller counts it in [`Pool::frees_done`] where its `vkFreeMemory` returned, and wakes the
    /// calls that wait for it.
    fn free_end(&mut self, id: u64) {
        if let Some(at) = (self.freeing.iter()).position(|&each| each == id) {
            self.freeing.swap_remove(at);
        }
        (self.counters).set(Gauge::FreesInFlight, self.freeing.len() as u64);
    }

    /// The thread that took the block of `buffer` out of [`owned`](Self::owned) freed it, or put it
    /// back.
    fn put_down(&mut self, buffer: vk::Buffer) {
        if let Some(at) = self.taken.iter().position(|&each| each == buffer) {
            self.taken.swap_remove(at);
        }
    }

    /// The next internal asked of the block-maker thread that it makes now: a parameter ring's
    /// block has a device address, so none while the consumer is `replaying`
    /// ([`replaying`](Self::replaying)).
    fn asked_now(&self, replaying: bool) -> Option<Internal> {
        (Internal::ALL.into_iter())
            .find(|&i| self.asked[i.index()] && !(replaying && i == Internal::RingBlock))
    }

    /// Whether a replay runs, or began last with none of the device's events since, `events`
    /// counted now ([`Pool::event`]): a consumer replays its captures before anything else, so the
    /// next may ask for any address, and the block-maker thread makes nothing that has one, neither
    /// an allocation ahead of need nor a parameter ring block. The next take that is no replay,
    /// copy through staging or commit ends it, or a chunk asked of a ring a replay left no block.
    fn replaying(&self, events: u64) -> bool {
        self.replays > 0 || self.replayed_at == Some(events)
    }

    /// Whether the store holds a wholly free unit: a unit allocation of [`ALLOCATION_LEN`], not
    /// retiring, that no block holds and that never held a depth or stencil image
    /// ([`Allocation::spare`]), so any other take of up to a whole unit has a free range with no
    /// Vulkan call. An idle unit that did hold one serves the takes that fit it and is weighed as
    /// any idle allocation. The block-maker thread makes the store's next allocation while it holds
    /// none ([`run`]), and the idle rule keeps one such unit, the reserve
    /// ([`aging`](Self::aging)): once the store's other idle allocations have been freed, it
    /// holds that one wholly free unit and no other, and so it does through a quiet second
    /// ([`QUIET_NANOS`]) while the device holds a block, of this store or another; no store holds
    /// one once a device that holds none is quiet, until its next event. With as many units in use
    /// as its program last needed, a store holds none either ([`owes`](Self::owes)). The trade: a
    /// small take that breaks the store's last whole unit sets off an allocation beside the
    /// consumer's next calls, where a rule on the store's free bytes would wait until they ran low;
    /// in return a take of up to a unit, the 16 MiB ones among them, lands in memory made ahead
    /// once the block-maker thread has made it, the take that ends a quiet second among them.
    fn whole(&self, store: Store) -> bool {
        (self.allocations[store.index()].iter()).any(Allocation::spare)
    }

    /// Whether the block-maker thread is making a unit of `store`, or is about to begin a pass,
    /// which makes the unit a take waits for before its other work ([`run`]): it sleeps with a
    /// wake it has not looked at yet, or is in a pass that is inside no free. A free of another
    /// thread's counts as its own.
    fn makes(&self, store: Store) -> bool {
        match self.maker {
            Maker::Making(making) => making == store,
            Maker::Asleep(wakes) => self.wakes != wakes,
            Maker::Away | Maker::Internal(_) => false,
            Maker::Passing => self.freeing.is_empty(),
        }
    }

    /// Whether the block-maker thread owes `store` a unit it can make, at a host charge of
    /// `charge`: the store holds no wholly free one ([`whole`](Self::whole)), nothing it met at
    /// its last make ([`Unmade`]) still stops it, and the last unit made ahead with as many units
    /// in use was not freed unused ([`enough`](Self::enough)). Without the last, a program that
    /// gives a unit back and takes one again, seconds apart, has a unit made at each take and one
    /// freed after each give-back, and none of those made is ever used: on Mesa's AMD driver a
    /// make of Shared memory may hold every submission for hundreds of milliseconds (the README's
    /// known gaps). The trade: a program that grows past that many units waits for one make on
    /// its own thread, the take that finds no room.
    fn owes(&self, store: Store, charge: u64) -> bool {
        // The device tests' hold of the makes ahead of need, where they hold it.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if self.ahead_held {
            return false;
        }
        let stopped = match self.unmade[store.index()] {
            None => false,
            Some(Unmade::Failed) => true,
            Some(Unmade::Limited(held)) => charge >= held,
        };
        let index = store.index();
        !stopped && !self.whole(store) && self.enough[index] != Some(self.shares[index].units)
    }

    /// The allocation of `store` whose memory is `memory`.
    fn find(&mut self, store: Store, memory: vk::DeviceMemory) -> Option<&mut Allocation> {
        (self.allocations[store.index()].iter_mut()).find(|allocation| allocation.memory == memory)
    }

    /// Reserves what `want` asks for in the store's allocations, counting a block live there: the
    /// first free range that fits ([`Allocation::take`]), in the order the allocations were made.
    /// With the range, when the allocation became idle where it was, whether it is a long
    /// allocation, and whether it is the first take to land in a unit the block-maker thread made
    /// ahead ([`Allocation::ahead`]).
    fn fit(&mut self, store: Store, want: Want) -> Option<Fit> {
        let (allocation, base) = (self.allocations[store.index()].iter_mut())
            .find_map(|allocation| allocation.take(want).map(|base| (allocation, base)))?;
        let out = Share::of(allocation);
        let idle_since = (allocation.live == 0).then_some(allocation.idle_since);
        let (long, ahead) = (!allocation.unit(), allocation.ahead.is_some());
        allocation.place(want.len, want.holds.image().is_some());
        allocation.reused |= long;
        let (carve, in_) = (allocation.carve(base), Share::of(allocation));
        self.moved(store, out, in_);
        Some((carve, idle_since, long, ahead))
    }

    /// Reserves the range `offset..offset + len` of the store's allocation of `alloc_len` bytes at
    /// device address `address`, counting a block live there; `None`, changing nothing, where the
    /// store holds no such allocation or the range is not free in it. A retiring allocation serves
    /// no take.
    ///
    /// The address alone decides, so the block may lie where a depth or stencil image lay, where the
    /// device placed an allocation of its own at the address a capture of an earlier device names:
    /// this take keeps to no side ([`Sides`]).
    fn take_at(
        &mut self,
        store: Store,
        address: u64,
        alloc_len: u64,
        offset: u64,
        len: u64,
    ) -> Option<Carve> {
        let allocation = (self.allocations[store.index()].iter_mut())
            .find(|a| a.address == address && a.len == alloc_len && !a.retiring)?;
        if !allocation.free.take_at(offset, len) {
            return None;
        }
        let out = Share::of(allocation);
        allocation.held(offset + len);
        allocation.place(len, false);
        // A long allocation holds one block, so a free one held another before.
        allocation.reused |= !allocation.unit();
        let (carve, in_) = (allocation.carve(offset), Share::of(allocation));
        self.moved(store, out, in_);
        Some(carve)
    }

    /// The oldest idle allocation the idle rule weighs, as when it became idle and its memory, and
    /// the bytes of the store's reserve. The last idle unit allocation, of [`ALLOCATION_LEN`], in
    /// the order the allocations were made is the reserve, the store's wholly free unit
    /// ([`whole`](Self::whole)), one that held a block before one made ahead and never used, so
    /// that where one of the two goes it is the unused one, and tells how many units are enough
    /// ([`enough`](Self::enough)); where no device-local unit is one, as each that is idle held a
    /// depth or stencil image, the last of those: while the device is in use the rule neither
    /// weighs nor frees it. Takes land in the first allocation with room, so the last is the one
    /// they reach last, and a store whose takes come and go within a unit's bytes keeps its reserve
    /// with no allocation made or freed. A long allocation, which a take longer than the unit made
    /// for itself, is never the reserve: the rule frees it once it is due, so it is not held for
    /// the device's life. Nor is a spilled unit, made ahead of need while the device was full and
    /// holding no block since, while another unit is idle: the rule weighs it as any other, so the
    /// store's takes go back to device-local memory; but a `pass` for a call short of memory
    /// ([`Pass::Short`]) frees the device-local unit and keeps that one, as device memory is what
    /// the call wants. In a quiet `pass` ([`Pass::Quiet`]) each store keeps its reserve while the
    /// device holds a block ([`holds_blocks`](Self::holds_blocks)), so the take that ends the quiet
    /// lands in memory made ahead, the first of its class too: a make beside a process's first
    /// pipeline may wait for as long as the driver takes to load its compiler. Where the device
    /// holds none, no store has a reserve then, and the rule weighs every idle allocation.
    fn aging(&self, store: Store, pass: Pass) -> (Option<(Stamp, vk::DeviceMemory)>, u64) {
        let index = store.index();
        let idle = (self.allocations[index].iter())
            .filter(|allocation| allocation.live == 0 && !allocation.retiring);
        let mut units = idle.clone().filter(|allocation| allocation.unit());
        let last = |takes: fn(&Allocation) -> bool| {
            (units.clone())
                .filter(|allocation| takes(allocation))
                .rfind(|allocation| !allocation.spilled || pass == Pass::Short)
        };
        let own = last(|unit| unit.spare() && unit.ahead.is_none())
            .or_else(|| last(Allocation::spare))
            .or_else(|| last(|_| true));
        let reserve = (own.or_else(|| units.next_back()))
            .filter(|_| pass != Pass::Quiet || self.holds_blocks());
        let oldest = idle
            .filter(|allocation| reserve.is_none_or(|reserve| reserve.memory != allocation.memory))
            .map(|allocation| (allocation.idle_since, allocation.memory))
            .min_by_key(|&(since, _)| (since.at, since.events));
        (oldest, reserve.map_or(0, |reserve| reserve.len))
    }

    /// Whether an allocation of the pool holds a block: the device holds a block of the pool (a
    /// block the consumer took, a texture block, or one of the runtime's own), which keeps each
    /// store's reserve ([`aging`](Self::aging)) and the first staging region through a quiet second
    /// ([`Work::idle_region`](crate::submit::Work::idle_region)).
    fn holds_blocks(&self) -> bool {
        self.shares.iter().any(|share| share.in_use > 0)
    }

    /// Where the idle long allocations of `store`, each longer than [`ALLOCATION_LEN`], hold more
    /// than [`IDLE_LONG_BYTES`]: the oldest of them, never the newest.
    fn over_bound(&self, store: Store) -> Option<vk::DeviceMemory> {
        let idle_long = (self.allocations[store.index()].iter()).filter(|allocation| {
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

    /// Takes the allocation of `store` whose memory is `memory` out of the pool, for the caller to
    /// free.
    fn take_out(&mut self, store: Store, memory: vk::DeviceMemory) -> Option<Allocation> {
        let index = store.index();
        let at =
            (self.allocations[index].iter()).position(|allocation| allocation.memory == memory)?;
        let allocation = self.allocations[index].remove(at);
        self.moved(store, Share::of(&allocation), Share::default());
        Some(allocation)
    }

    /// The make of an allocation of `store` that `cause` asked for, which begins now: the number
    /// the allocation takes, and what the pool holds of the store's class.
    fn making(&mut self, store: Store, cause: MakeCause) -> Make {
        let class = store.class();
        let (held, held_len) = (Store::ALL.into_iter())
            .filter(|store| store.class() == class)
            .flat_map(|store| &self.allocations[store.index()])
            .fold((0, 0), |(held, len), allocation| {
                (held + 1, len + allocation.len)
            });
        Make {
            id: allocation_number(self),
            cause,
            start: crate::host_time(),
            nanos: 0,
            held,
            held_len,
        }
    }

    /// Puts `allocation` in its store's allocations, the last made, its share in the store's sum.
    fn push(&mut self, allocation: Allocation) {
        self.moved(allocation.store, Share::default(), Share::of(&allocation));
        self.allocations[allocation.store.index()].push(allocation);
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
            host_mapped: self.host_mapped,
            sides: self.sides,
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
            make_start: self.make.start,
            make_nanos: self.make.nanos,
            make_cause: self.make.cause,
            held: self.make.held,
            held_len: self.make.held_len,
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

/// Makes an allocation of `store` that no block is taken from yet, as `make` says, and has the
/// consumer map it: the allocation, or why it was not made, a failed one where the consumer did
/// not map it.
fn ahead(core: &Core, store: Store, make: Make) -> Result<Allocation, Unmade> {
    let allocation = match make_allocation(core, store, ALLOCATION_LEN, None, make, None) {
        Ok(allocation) => allocation,
        Err(Error::Limit(Limit::HostMemory { held, .. })) => return Err(Unmade::Limited(held)),
        Err(_) => return Err(Unmade::Failed),
    };
    (core.counters).timed(Part::MakerMake, allocation.len, allocation.make.nanos, true);
    let (allocation, mapped) = core.pool.map_made(core, allocation, store.class(), false);
    if !mapped {
        free_allocation(core, allocation);
        return Err(Unmade::Failed);
    }
    Ok(allocation)
}

/// In the device's making, before the block-maker thread starts: makes each store's first
/// allocation, and has the consumer map each, so the consumer's first
/// blocks of each store are ranges of it as the device is ready, and nothing is allocated beside
/// the consumer's first calls. Where one is not made, the block-maker thread tries again after
/// the store's next take or give-back, or, where the consumer's host-memory limit refused it, once
/// the host charge falls below what it met ([`State::unmade`]).
pub(crate) fn stock(core: &Core) {
    // Made ahead of need, as the block-maker thread's are: counted with them.
    make_ahead_here(Some(Arc::clone(&core.submit_calls)));
    for store in core.pool.stores() {
        let make = core.pool.lock().making(store, MakeCause::DeviceMade);
        let made = ahead(core, store, make);
        let mut state = core.pool.lock();
        match made {
            Ok(allocation) => state.push(allocation),
            Err(why) => state.unmade[store.index()] = Some(why),
        }
        core.pool.age(&state);
    }
    make_ahead_here(None);
}

/// The block-maker thread, until the device's teardown or a quiesce stops it. Off every caller's
/// path, in order: it makes the unit a take waits for ([`Pool::await_unit`]); it takes up each
/// internal asked of it and makes it ([`Internal`]), the device's fixed-size ones ahead of the
/// frees and the makes ahead of need, so an ask made during a make is made after it; it hands on
/// the objects held for work whose wait is over, all of those there, and only then, or where there
/// is none, makes or frees memory, the makes first, as a driver may hold a take's own allocation for
/// the rest of a free: it makes an allocation of a store that holds no wholly free unit
/// ([`State::whole`]), having the consumer map it before it joins the pool; it frees one thing given
/// back whose wait is over, an imported or exported block (then it runs an import's release) or
/// other memory of the device's own, in a pass that handed no object on; and it frees an idle
/// allocation that is due ([`idle_due`]), after the
/// consumer's unmap of it, or a preprocess region or parameter ring block the idle rules of their
/// own give it ([`crate::indirect::Indirect::due`], [`crate::ring::Ring::due`]), or a further
/// staging region that is due ([`crate::submit::Work::idle_region`]). Each pass hands on the
/// objects or frees at most one thing given back, and then weighs the idle rule, so what is idle
/// goes while releases keep coming, one free a pass of each. Once the device is quiet
/// ([`QUIET_NANOS`]) it frees everything idle, the further staging regions and the ring's idle
/// blocks past the first included, but each store's reserve and the first
/// staging region while the device holds a block of the pool, and the idle recorders' command
/// buffers over their bound ([`crate::record::Recorders::cut_idle`]) and the free descriptor pools
/// over theirs ([`crate::bound::SetPools::cut_idle`]), and makes nothing ahead of
/// need until the device's next event. In use and quiet alike, the pools of a recorder no command
/// buffer took for a while release their memory ([`crate::record::Recorders::due`]). Each of its allocations and frees starts once the submit calls inside the driver as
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
    'pass: loop {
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
        // The device tests' asks for a pass ([`Pool::ask_pass`]) made before this one, which it
        // answers where it finds nothing to do.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let passes = state.passes_asked;
        // Awake, the thread weighs every event as it looks: none needs to wake it.
        pool.due_events.store(u64::MAX, Ordering::SeqCst);
        // Before the command buffers in flight are read: the end of one read here wakes the thread.
        pool.sleeps_to_quiet.store(false, Ordering::SeqCst);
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
        if state.awaited != [0; STORES] {
            let charge = core.counters.live(Gauge::HostBytes);
            let awaited = (pool.stores()).find(|&store| {
                state.awaited[store.index()] > 0 && state.replays == 0 && state.owes(store, charge)
            });
            if let Some(store) = awaited {
                state = make_unit(&core, state, store, MakeCause::Awaited);
                continue;
            }
            pool.tell(&state);
        }
        // The pages of what another thread made, ahead of the first submission that uses it.
        if let Some((memory, byte)) = state.gathers.pop_front() {
            state.gathering = Some(memory);
            pool.tell(&state);
            drop(state);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            pool.meet(|at| matches!(at, GateAt::Gathering));
            gather_now(&core, byte);
            state = pool.lock();
            state.gathering = None;
            pool.changed.notify_all();
            continue;
        }
        if let Some(internal) = state.asked_now(replaying) {
            // Taken up before the make: an ask made while it runs (the ring asks again once it has
            // this make's block) is a new one, made next.
            state.asked[internal.index()] = false;
            state.maker = Maker::Internal(internal);
            drop(state);
            make_internal(&core, internal);
            state = pool.lock();
            state.maker = Maker::Passing;
            pool.changed.notify_all();
            continue;
        }
        // An import's release an allocation's own pass left this thread comes before every free:
        // its memory went already.
        if let Some(release) = state.releases.pop_front() {
            pool.tell(&state);
            drop(state);
            release();
            core.counters.fall(Gauge::ReleasesWaiting);
            state = pool.lock();
            continue;
        }
        // The objects held for work first, every one whose wait is over: they go to the reaper with
        // no free here, so no make and no free of memory holds them. No more than were there as the
        // pass came to them, and the look that finds the next one waiting, so the pass goes on to
        // its other work while releases keep coming.
        let mut handed = false;
        for _ in 0..=state.held.len() {
            let oldest = state.held.front().map(|&(_, wait)| wait);
            if !oldest_over(&core, &mut state, oldest, HELD, &mut held) {
                break;
            }
            let (object, _) = state.held.pop_front().expect("the oldest is over");
            state.handing_off_release = state.held.is_empty();
            pool.tell(&state);
            drop(state);
            // The device tests' gate for the releases' queue, where they set one.
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            pool.meet(|at| matches!(at, GateAt::Held));
            // An index goes here, before the gauge falls, so every released index is vacated
            // once nothing waits; an object goes to the reaper.
            match object {
                Free::TextureIndex(..)
                | Free::TexelIndex(..)
                | Free::SamplerIndex(..)
                | Free::LevelElements(..) => crate::reaper::free(&core, object),
                _ => core.reaper.give(Job::Free(object)),
            }
            core.counters.fall(Gauge::ReleasesWaiting);
            state = pool.lock();
            state.handing_off_release = false;
            handed = true;
            // What a call waits for goes ahead of the rest.
            if state.stop || state.awaited != [0; STORES] || state.asked_now(replaying).is_some() {
                continue 'pass;
            }
        }
        // The units due come before every free of memory below: a driver may hold a take's own
        // allocation for the rest of a free ([`ALLOCATION_LEN`]), and a take allocates itself where
        // it finds no unit, so no free begins while a store holds no wholly free unit it can make.
        // Quiet, the device keeps nothing ahead of need until its next event; and while its
        // consumer replays it makes nothing, which could land at the addresses a replay asks for. A
        // store whose last make the consumer's host-memory limit refused waits for the charge to
        // fall below what that make met.
        let charge = core.counters.live(Gauge::HostBytes);
        let wanted = (pool.stores()).find(|&store| !still && state.owes(store, charge));
        if let Some(store) = wanted {
            state = make_unit(&core, state, store, MakeCause::Ahead);
            continue;
        }
        // One piece of memory given back a pass, at most, and none in a pass that handed objects
        // on: the owned blocks first, then the loose memory. Each only at a moment no submit is
        // near ([`SubmitCalls::moment`]), asked again before each one, or past the bound on its
        // wait ([`MOMENT_NANOS`], [`MOMENT_BYTES`], [`MOMENT_PIECES`]). The idle rule takes its turn
        // in the same pass, so idle memory goes while releases keep coming.
        //
        // Whether the oldest owned one, freed otherwise, waits for its sparse bind or the
        // submission that settles it ([`Look::Waits`]), which no retirement round may follow: the
        // thread looks again within [`BIND_POLL_NANOS`]. And when the oldest that waits for a
        // moment was given back.
        let mut polling = false;
        let mut waiting: Option<u64> = None;
        let moment = core.submit_calls.moment();
        let full = core.counters.live(Gauge::UnfreedBytes) > MOMENT_BYTES
            || state.owned.len() + state.loose.len() > MOMENT_PIECES;
        let due = |at: u64| moment || full || clock >= at.saturating_add(MOMENT_NANOS);
        let gave = 'given: {
            if handed {
                break 'given true;
            }
            let oldest = state.owned.front().map(|&(_, wait)| wait);
            if oldest_over(&core, &mut state, oldest, OWNED, &mut held) {
                let at = state.owned.front().expect("the oldest is over").0.at;
                if due(at) {
                    let look;
                    (state, look) = given_step(&core, state);
                    match look {
                        Look::Freed(release) => {
                            drop(state);
                            if !moment {
                                core.counters.count(Metric::FreesPastMoment);
                            }
                            if let Some(release) = release {
                                release();
                            }
                            core.counters.fall(Gauge::ReleasesWaiting);
                            state = pool.lock();
                            break 'given true;
                        }
                        Look::Waits => (polling, held) = (true, true),
                    }
                } else {
                    waiting = Some(at);
                }
            }
            let Some(&(_, at)) = state.loose.front() else {
                break 'given false;
            };
            if !due(at) {
                waiting = Some(waiting.map_or(at, |other| other.min(at)));
                break 'given false;
            }
            if !moment {
                core.counters.count(Metric::FreesPastMoment);
            }
            (state, _) = loose_step(&core, state);
            true
        };
        // The idle rule. Quiet, everything idle is due but the reserve of a store that holds a
        // block.
        let pass = match quiet {
            true => Pass::Quiet,
            false => Pass::At(Stamp { at: clock, events }),
        };
        // Asked by a device test to free them now, every idle one but the reserves.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let pass = match pass {
            Pass::At(_) if state.short_asked => Pass::Short,
            pass => pass,
        };
        let step;
        (state, step) = idle_step(&core, state, pass, &mut held);
        let mut wake = match step {
            Idle::Freed => continue,
            Idle::Wake(wake) => wake,
        };
        if let Some(at) = waiting {
            wake = wake.min(Wake {
                at: Some(at.saturating_add(MOMENT_NANOS)),
                events: None,
            });
        }
        if polling {
            wake = wake.min(Wake {
                at: Some(clock.saturating_add(BIND_POLL_NANOS)),
                events: None,
            });
        }
        // A pass that freed memory given back did something: the next looks again.
        if gave {
            continue;
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if passes > state.passes_answered {
            state.passes_answered = passes;
            // A later ask's pass is still to come, and may be the one that frees what is idle.
            state.short_asked &= state.passes_asked > passes;
            pool.changed.notify_all();
        }
        // In use, the device is quiet at `quiet_at` where nothing changes; quiet, the next event
        // wakes the thread ([`Pool::event`]).
        let to_quiet = quiet_at.filter(|_| !quiet);
        if let Some(at) = to_quiet {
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
        // A wake given since the pass began, while it had the lock dropped (`idle_step`, a free
        // or a make), met no thread waiting: the next pass answers it. Held from here to the
        // wait, the lock lets no later wake in before the thread waits for it.
        if state.wakes != wakes {
            continue;
        }
        // A pass that holds a free sleeps through no retirement round it has not seen: `held` is
        // set only after `oldest_over` or `idle_step` stored `awaiting` true and before their
        // `Reaching::over` read, so a round before that store is seen by that read, and a round
        // after it takes the lock in `Pool::retired` and wakes the thread, counted.
        pool.awaiting.store(held, Ordering::SeqCst);
        // Nor does one that waits for a moment sleep through one: it looks once more after its
        // mark, which the thread that brings the moment reads after it.
        if core.submit_calls.sleeps(waiting.is_some()) {
            continue;
        }
        // A store whose make the host-memory limit refused is looked at again as the device's work
        // ends: what the work held may have left the charge.
        let limited =
            (state.unmade.iter()).any(|unmade| matches!(unmade, Some(Unmade::Limited(_))));
        (pool.sleeps_to_quiet).store(to_quiet.is_some() && !limited, Ordering::SeqCst);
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

/// On the block-maker thread: makes a unit of `store` that `cause` asked for ([`ahead`]), off the
/// lock `state` holds, puts it in the pool, or notes that it was not made, and tells the takes
/// that wait for it ([`Pool::await_unit`]).
fn make_unit<'a>(
    core: &'a Core,
    mut state: MutexGuard<'a, State>,
    store: Store,
    cause: MakeCause,
) -> MutexGuard<'a, State> {
    let pool = &core.pool;
    state.maker = Maker::Making(store);
    let in_use = state.shares[store.index()].units;
    let make = state.making(store, cause);
    drop(state);
    let made = ahead(core, store, make);
    state = pool.lock();
    state.maker = Maker::Passing;
    match made {
        // Idle from now: the reserve, which the idle rule does not weigh.
        Ok(mut allocation) => {
            allocation.ahead = Some(in_use);
            state.push(allocation);
            state.unmade[store.index()] = None;
        }
        Err(why) => state.unmade[store.index()] = Some(why),
    }
    pool.changed.notify_all();
    state
}

/// A replay past its first look for its allocation ([`Pool::take_replayed`]), counted in
/// [`State::replays`] as it began: its drop, at every exit of the replay, a `?` or a panic
/// among them, takes it out again and wakes the block-maker thread, which makes ahead of need
/// again once no replay runs and the device's next event came ([`State::replaying`]).
pub(crate) struct Replaying<'a>(&'a Pool);

/// An idle allocation a replay frees ([`Pool::clear`]): its store and its memory.
type Met = (Store, vk::DeviceMemory);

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
/// made is the asking call's to make ([`Pool::ask`], [`crate::fill::zeros`]), and the ring's next
/// block the next take's ([`crate::ring::Ring::unasked`]).
struct Ends<'a>(&'a Core);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        let pool = &self.0.pool;
        let mut state = pool.lock();
        state.stop = true;
        state.asked = [false; INTERNALS];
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

/// Whether the wait of the oldest entry of a queue of what was given back, `oldest`, is over
/// ([`Reaching::over`]), for the block-maker thread to take it out; false where the queue is empty.
/// One that waits sets `held`: the waits rise along each queue, so no entry behind it is over
/// either. Where it waits for a command buffer the submit side still holds
/// ([`Reaching::unsubmitted`]), every entry of the queue waits behind that: their count goes to
/// [`State::behind`] at `slot`, and 0 where the queue is empty or its oldest waits for the GPU
/// alone.
fn oldest_over(
    core: &Core,
    state: &mut State,
    oldest: Option<Wait>,
    slot: usize,
    held: &mut bool,
) -> bool {
    // Before the read (`run`).
    core.pool.awaiting.store(true, Ordering::SeqCst);
    let reaching = &core.pool.reaching;
    let waits = oldest.filter(|&wait| !reaching.over(wait));
    let behind = match waits.is_some_and(|wait| reaching.unsubmitted(wait)) {
        true if slot == HELD => state.held.len(),
        true => state.owned.len(),
        false => 0,
    };
    state.set_behind(slot, behind as u64);
    *held |= waits.is_some();
    oldest.is_some() && waits.is_none()
}

/// What a step of the idle rule did ([`idle_step`]).
enum Idle {
    /// It freed one thing: command buffers or pool memory of an idle recorder, a descriptor pool, a
    /// preprocess region, a parameter ring block, an idle allocation or a staging region.
    Freed,
    /// It freed nothing: the next is due at this wake, or nothing it weighs is idle (no part).
    Wake(Wake),
}

/// One step of the idle rule, every store, in `pass`: once the device is quiet, it cuts an idle
/// recorder where those hold more command buffers than their bound
/// ([`crate::record::Recorders::cut_idle`]), else destroys a free descriptor pool past theirs
/// ([`crate::bound::SetPools::cut_idle`]); else it releases the memory of an idle recorder's
/// pools that is due ([`crate::record::Recorders::due`]); else it frees a preprocess region that is
/// due ([`crate::indirect::Indirect::due`]); else a parameter ring block past the first that is due
/// ([`crate::ring::Ring::due`]); else the next allocation the rule gives ([`Pool::rule`]) whose
/// wait is over, a store whose next one waits for work moving on to the other and setting `held`;
/// else a staging region that is due ([`crate::submit::Work::idle_region`]): a further one that
/// has had no span live for the quiet time, or at once for a call short of memory, and, once the
/// device is quiet and holds no block of the pool, the first too. The pool's lock is dropped for
/// each free and for the look at the staging regions. In the block-maker thread's
/// pass ([`run`]), and in the pass of a call that failed for want of memory, on its own thread
/// ([`free_idle_inline`]).
fn idle_step<'a>(
    core: &'a Core,
    mut state: MutexGuard<'a, State>,
    pass: Pass,
    held: &mut bool,
) -> (MutexGuard<'a, State>, Idle) {
    let pool = &core.pool;
    if pass == Pass::Quiet && core.recorders.over_bound() {
        // A free in flight as the others below, so a take waits for no unit behind it
        // ([`State::makes`]).
        let free = Freeing::begin(pool, &mut state);
        drop(state);
        core.recorders.cut_idle(core);
        free.ended();
        return (pool.lock(), Idle::Freed);
    }
    let over = [&core.buffer_sets, &core.input_sets]
        .into_iter()
        .find(|sets| pass == Pass::Quiet && sets.over_bound());
    if let Some(sets) = over {
        // As above.
        let free = Freeing::begin(pool, &mut state);
        drop(state);
        sets.cut_idle(core);
        free.ended();
        return (pool.lock(), Idle::Freed);
    }
    let mut wake = Wake::default();
    match core.recorders.due(core) {
        Some(Ok(())) => {
            // As above.
            let free = Freeing::begin(pool, &mut state);
            drop(state);
            core.recorders.release_idle(core);
            free.ended();
            return (pool.lock(), Idle::Freed);
        }
        Some(Err(due)) => wake = wake.min(due),
        None => {}
    }
    let regions = || (core.indirect.as_ref()).and_then(|indirect| indirect.due(pass));
    let ring = || core.ring.due(pass);
    for due in [&regions as &dyn Fn() -> _, &ring] {
        match due() {
            // SAFETY: an idle region is in no pending work, nor is a block whose every chunk is
            // free.
            Some(Ok(loose)) => return unsafe { free_due(core, state, loose) },
            Some(Err(due)) => wake = wake.min(due),
            None => {}
        }
    }
    let mut gone = None;
    for store in pool.stores() {
        let due = match pool.rule(&state, store, pass) {
            Rule::Free(memory, cause) => {
                let Some(wait) = state.find(store, memory).map(|a| a.wait) else {
                    continue;
                };
                // Before the read (`run`).
                pool.awaiting.store(true, Ordering::SeqCst);
                if !pool.reaching.over(wait) {
                    *held = true;
                    continue;
                }
                gone = (state.take_out(store, memory)).map(|allocation| (allocation, cause));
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
        // before the region's look at the completed work, as `oldest_over` stores it.
        drop(state);
        pool.awaiting.store(true, Ordering::SeqCst);
        // The device tests' gate in this window, where they set one.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        pool.meet(|at| matches!(at, GateAt::Window));
        return match core.work.idle_region(core, pass, first, held) {
            // SAFETY: no copy uses the region, and none can reach it: it is out of the work's
            // hands.
            Some(Ok(region)) => unsafe { free_due(core, pool.lock(), region) },
            Some(Err(due)) => (pool.lock(), Idle::Wake(wake.min(due))),
            None => (pool.lock(), Idle::Wake(wake)),
        };
    };
    let free = Freeing::begin(pool, &mut state);
    drop(state);
    let (store, len, ahead) = (allocation.store, allocation.len, allocation.ahead);
    free_idle(core, allocation, cause);
    free.ended();
    let mut state = pool.lock();
    let ended = crate::host_time();
    if store == Store::Buffers && cause == Cause::PassedOver && len == ALLOCATION_LEN {
        state.buffer_freed = Some(pool.clock_at(ended));
    }
    // Made for nothing. A unit made while none held a block is what the device stocks a store with,
    // whatever its program did before; one freed for a call short of memory says nothing of the
    // program.
    if matches!(cause, Cause::PassedOver | Cause::Quiet) {
        if let Some(units) = ahead.filter(|&units| units > 0) {
            state.enough[store.index()] = Some(units);
        }
    }
    state.freed[store.index()].note(len, ended);
    (state, Idle::Freed)
}

/// Frees `loose`, idle memory a step of the idle rule took out, with the pool's lock `state`
/// dropped.
///
/// # Safety
///
/// As [`Pool::give_back_loose`].
unsafe fn free_due<'a>(
    core: &'a Core,
    mut state: MutexGuard<'a, State>,
    loose: Loose,
) -> (MutexGuard<'a, State>, Idle) {
    let free = Freeing::begin(&core.pool, &mut state);
    drop(state);
    // SAFETY: the caller's.
    unsafe { free_loose(core, loose) };
    free.ended();
    (core.pool.lock(), Idle::Freed)
}

/// A free of the pool's in flight: from the hold of the pool's lock in which what it frees left
/// the pool to the free's end. What it frees: an idle allocation, preprocess region or parameter
/// ring block of the idle rule's or an idle recorder's command buffers ([`idle_step`]), on any
/// thread, or memory given back to the block-maker thread, an imported or exported block or
/// [`Loose`] memory ([`run`]). It ends as it drops, off the pool's lock, counted as memory given
/// back where its `vkFreeMemory`, or a recorder's trim, returned ([`ended`](Self::ended)), not
/// where its unmap panicked, and wakes the calls that wait for it ([`Pool::await_frees`]).
struct Freeing<'a> {
    pool: &'a Pool,
    id: u64,
    freed: bool,
}

impl<'a> Freeing<'a> {
    /// One more in flight, under `state`, `pool`'s lock.
    fn begin(pool: &'a Pool, state: &mut State) -> Freeing<'a> {
        let id = state.free_begin();
        pool.tell(state);
        Freeing {
            pool,
            id,
            freed: false,
        }
    }

    /// Its `vkFreeMemory` or trim returned: it ends, counted as memory given back.
    fn ended(mut self) {
        self.freed = true;
    }
}

impl Drop for Freeing<'_> {
    fn drop(&mut self) {
        let mut state = self.pool.lock();
        state.free_end(self.id);
        if self.freed {
            self.pool.frees_done.fetch_add(1, Ordering::Relaxed);
        }
        self.pool.changed.notify_all();
    }
}

/// What a look at the oldest imported or exported block given back did ([`given_step`]).
enum Look {
    /// It freed it: an import's release, still to run, after which the caller counts one release
    /// fewer waiting.
    Freed(Option<Release>),
    /// It waits for its sparse bind ([`bound`]) or for the submission that settles it
    /// ([`crate::settle`]), and is back in its place. Off the block-maker thread the caller wakes
    /// that thread, which may have found the queue without it and gone to sleep.
    Waits,
}

/// The oldest imported or exported block given back, whose wait is over ([`oldest_over`]), freed
/// with the pool's lock `state` dropped, a free in flight from the hold of the lock that takes it
/// out ([`Freeing`]); or put back, where its sparse bind or its settling submission is still
/// pending. On the block-maker thread ([`run`]), in the pass of a call short of memory
/// ([`free_idle_inline`]) and in the consumer's call ([`free_given_back_now`]).
fn given_step<'a>(
    core: &'a Core,
    mut state: MutexGuard<'a, State>,
) -> (MutexGuard<'a, State>, Look) {
    let pool = &core.pool;
    let (mut given, wait) = state.owned.pop_front().expect("the oldest is over");
    let buffer = given.memory.buffer;
    state.taken.push(buffer);
    let free = Freeing::begin(pool, &mut state);
    drop(state);
    let binding = !bound(core, given.bind);
    if binding || !core.settle.over(core, given.made) {
        if binding {
            core.counters.count(Metric::SparseBindReads);
            given.bind_since.get_or_insert_with(crate::host_time);
        }
        drop(free);
        // The device tests' gate ahead of the give-back's return to the queue, where they set one.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        pool.meet(|at| matches!(at, GateAt::PutBack));
        let mut state = pool.lock();
        // Another thread may have put one back meanwhile: the waits rise along the queue.
        let at = (state.owned).partition_point(|&(_, other)| other < wait);
        state.owned.insert(at, (given, wait));
        state.put_down(buffer);
        return (state, Look::Waits);
    }
    if let Some(since) = given.bind_since {
        let nanos = crate::host_time().saturating_sub(since);
        (core.counters).most(Metric::SparseBindPendingMaxNanos, nanos);
    }
    let len = given.memory.len;
    let release = free_own(core, given, Some(free));
    core.counters.fall_by(Gauge::UnfreedBytes, len);
    let mut state = pool.lock();
    state.put_down(buffer);
    (state, Look::Freed(release))
}

/// The oldest memory given back that waits for nothing ([`Loose`]), freed with the pool's lock
/// `state` dropped: true where there was one. On the block-maker thread ([`run`]), and in the pass
/// of a call short of memory ([`free_idle_inline`]).
fn loose_step<'a>(
    core: &'a Core,
    mut state: MutexGuard<'a, State>,
) -> (MutexGuard<'a, State>, bool) {
    let Some((loose, _)) = state.loose.pop_front() else {
        return (state, false);
    };
    let free = Freeing::begin(&core.pool, &mut state);
    drop(state);
    let bytes = loose.bytes();
    // SAFETY: as given back.
    unsafe { free_loose(core, loose) };
    free.ended();
    core.counters.fall(Gauge::ReleasesWaiting);
    core.counters.fall_by(Gauge::UnfreedBytes, bytes);
    (core.pool.lock(), true)
}

/// Ahead of the one retry of a submission or a recording of the submit thread's that failed for
/// want of memory (`crate::submit`, `crate::record`): the pass of such a call
/// ([`free_idle_inline`]) on this thread, then a wait for the frees of the pool's that another
/// thread has in flight ([`Pool::await_frees`]). The caller holds none of the locks an allocation
/// that retries holds none of ([`allocate_retried`]). Where the consumer's
/// [`BlockMappings::unmap`] panics, the pool is stopped and the allocation kept, as on every
/// thread ([`free_idle`]), and the panic ends here: the submit thread goes on to its retry.
pub(crate) fn free_ahead_of_retry(core: &Core) {
    let _ = panic::catch_unwind(AssertUnwindSafe(|| free_idle_inline(core)));
    core.pool.await_frees(0);
}

/// The pass of a call that failed for want of memory, on its own thread: an allocation's
/// ([`allocate_retried`]), a take's or a runtime's own buffer's
/// ([`OwnBuffer::make`](crate::own_buffer::OwnBuffer::make)) on the consumer's thread,
/// the block-maker thread's for its makes and each store's first allocation in the device's making;
/// and a submission's or a recording's on the submit thread ([`free_ahead_of_retry`]). It frees
/// here, at once, what was given back ([`given_back_step`]), then each idle preprocess region,
/// parameter ring block and staging region past the first and each idle allocation the idle rule
/// weighs whose wait is over, whatever their age ([`Pass::Short`]); the reserves stay, and no work is
/// waited for. A stopped pool frees nothing here: where the consumer's unmap panicked, the allocation it kept
/// must stay until teardown. Each of its frees waits out the submit calls inside the driver as the
/// previous memory call returned, as the block-maker thread's do ([`Paced`]), and counts in
/// [`Pool::frees_done`] as it ends. The caller holds neither the pool's lock nor the work lock,
/// which a step takes to look at the staging regions ([`crate::submit::Work::idle_region`]); each
/// free, and its wait for the submit calls, runs with the pool's lock dropped ([`idle_step`]).
fn free_idle_inline(core: &Core) {
    let _paced = Paced::here(core);
    let mut state = core.pool.lock();
    let mut held = false;
    while !state.stop {
        let freed;
        (state, freed) = given_back_step(core, state, &mut held);
        if freed {
            continue;
        }
        let step;
        (state, step) = idle_step(core, state, Pass::Short, &mut held);
        if let Idle::Wake(_) = step {
            return;
        }
    }
}

/// The pass of an import or an export ([`make_room`], [`import_retried`]): of what
/// [`free_idle_inline`] frees, what was given back alone ([`given_back_step`]). Nothing idle of the
/// pool's goes, whose free first tells the consumer that its mapping ends ([`BlockMappings::unmap`]):
/// the consumer may hold in its call the lock its `unmap` takes.
fn free_given_back_inline(core: &Core) {
    let _paced = Paced::here(core);
    let mut state = core.pool.lock();
    let mut held = false;
    let mut freed = true;
    while freed && !state.stop {
        (state, freed) = given_back_step(core, state, &mut held);
    }
}

/// One free on this thread of what was given back and waits for nothing, whatever moment it waits
/// for: the oldest memory the block-maker thread has not taken up ([`loose_step`]), else the oldest
/// imported or exported block whose wait is over ([`given_step`]). True where there was one. An
/// import's release is left to the block-maker thread ([`State::releases`]), as it is the consumer's
/// code and this may run inside the consumer's call; `held` as [`oldest_over`] has it.
fn given_back_step<'a>(
    core: &'a Core,
    state: MutexGuard<'a, State>,
    held: &mut bool,
) -> (MutexGuard<'a, State>, bool) {
    let (mut state, freed) = loose_step(core, state);
    if freed {
        return (state, true);
    }
    let oldest = state.owned.front().map(|&(_, wait)| wait);
    if !oldest_over(core, &mut state, oldest, OWNED, held) {
        return (state, false);
    }
    let (mut state, look) = given_step(core, state);
    let Look::Freed(release) = look else {
        core.pool.wake(&mut state);
        return (state, false);
    };
    match release {
        Some(release) => {
            state.releases.push_back(release);
            core.pool.wake(&mut state);
        }
        None => core.counters.fall(Gauge::ReleasesWaiting),
    }
    (state, true)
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
        Internal::ZeroSource => (core.zero_source.ahead(|| crate::fill::make(core))).map(|_| ()),
        Internal::RingBlock => core.ring.make_ahead(core),
    };
}

/// Whether the first call of an allocation of `class` failed for want of what a free of the pool's
/// idle allocations gives back: device memory; for a Shared allocation host memory too, its memory
/// being the host's; room under the device's count of allocations
/// ([`Limit::MemoryAllocations`]), which an idle allocation counts against; or room under the
/// consumer's host-memory limit ([`Limit::HostMemory`]), which an idle allocation's bytes count
/// against where they are the host's ([`holds_host_memory`]).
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

/// Whether an allocation of `class` in memory type `index`, `spilled` where that is not its class's
/// own, holds the host's memory, so its bytes count against the consumer's host-memory limit: a
/// Shared one and a spilled one, and on a device whose memory is the host's
/// ([`Core::unified_memory`], rule 2's query of Vulkan's device type) every one but a lazily
/// allocated type's, whose pages the driver commits only where it must.
fn holds_host_memory(core: &Core, class: MemoryClass, index: u32, spilled: bool) -> bool {
    let lazy = core.lazily_allocated & (1 << index) != 0;
    class == MemoryClass::Shared || spilled || (core.unified_memory() && !lazy)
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
/// once more where it fails for want of memory (out of device memory, a Shared allocation's out of
/// host memory too, the device's count of allocations reached, or the consumer's host-memory limit
/// refused it) and a free of the pool's gives some back. The pool's idle
/// allocations whose work completed are freed first, at once, on this thread
/// ([`free_idle_inline`]), with the memory given back that waits for nothing: each class's reserve
/// stays, and no work is waited for, so memory that work in flight holds is not given back. Then
/// the frees of the pool's that another thread has in flight are waited for
/// ([`Pool::await_frees`]): of idle memory, or of memory given back to the block-maker thread.
/// Where any free of the pool's ended after the first call began ([`Pool::frees_done`], read before
/// it), its own pass's, one in flight as it failed, or one that ended between, the call is made
/// once more ([`Metrics::allocation_retries`](crate::Metrics::allocation_retries)), and its result
/// is the answer. Where none did, no second call is made. The caller holds neither the pool's lock
/// nor the work lock, nor the lock of the idle preprocess regions, the parameter ring or the staging
/// regions, which that free takes.
pub(crate) fn allocate_retried<T>(
    core: &Core,
    class: MemoryClass,
    call: impl FnMut() -> Result<T, Error>,
) -> Result<T, Error> {
    retried(core, class, free_idle_inline, call)
}

/// `call`, one import of host memory, as [`allocate_retried`] has an allocation of Shared memory, but
/// that its pass frees what was given back alone ([`free_given_back_inline`]).
pub(crate) fn import_retried<T>(
    core: &Core,
    call: impl FnMut() -> Result<T, Error>,
) -> Result<T, Error> {
    retried(core, MemoryClass::Shared, free_given_back_inline, call)
}

/// [`allocate_retried`], its pass between the two calls `pass`.
fn retried<T>(
    core: &Core,
    class: MemoryClass,
    pass: fn(&Core),
    mut call: impl FnMut() -> Result<T, Error>,
) -> Result<T, Error> {
    // The frees done before the first call: one that ends after it gives this call its second.
    let done = core.pool.frees_done();
    let result = call();
    if !result.as_ref().is_err_and(|error| short(class, error)) {
        return result;
    }
    // The device tests' gate between the failure and the pass, where they set one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    core.pool.meet(|at| matches!(at, GateAt::Failed));
    pass(core);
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
/// memory and what it took. Each call is counted at `site`, where it names one.
///
/// A call for the host's memory ([`holds_host_memory`]) takes `bytes`, the allocation's bytes in
/// its gauges, more of the host charge before the driver is called, where the charge stays within
/// the consumer's limit ([`charge_host`]), and gives them back where it fails; the allocation's
/// free gives them back once it is made ([`Took::charged`]). A call the limit refuses ends the
/// walk, as the call of every type after it would take the same bytes, and its refusal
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
) -> Result<(vk::DeviceMemory, Took), Error> {
    let out = |result: &Result<(vk::DeviceMemory, Took), Error>| {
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
        let charged = match holds_host_memory(core, class, info.memory_type_index, spill) {
            true => bytes,
            false => 0,
        };
        charge_host(core, charged)?;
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
            core.counters.fall_by(Gauge::HostBytes, charged);
        }
        let took = Took {
            bytes,
            spilled: spill,
            charged,
        };
        made.map(|memory| (memory, took))
    };
    let mut result = allocate_retried(core, class, || call(info, false));
    if class == MemoryClass::Shared {
        return result;
    }
    // Memory kept from the Private type for the driver's fault ([`Core::buffer_memory`]) never
    // spills into it.
    let kept_from = (core.buffer_memory == Some(first)).then_some(core.memory_types.private);
    let others = bits & !(1 << first) & !kept_from.map_or(0, |index| 1 << index);
    for index in (0..u32::BITS).filter(|&index| others & (1 << index) != 0) {
        if !out(&result) {
            break;
        }
        let mut next = *info;
        next.memory_type_index = index;
        result = call(&next, true);
    }
    result
}

/// Has the driver gather the pages of `memory`, just made and mapped nowhere, where the host can map
/// Private memory ([`Core::maps_private`]): maps its first byte, for as long as it lives, and reads
/// it, on the block-maker thread at once, else by handing the read to that thread, so the caller
/// goes on. A kernel driver may gather and clear every page of an allocation at its first use, a
/// submission's or a host read's of any byte, whichever comes first, and a submission that does it
/// holds each one after it. The mapping takes one page of address space, however long the allocation
/// is. The thread that made the memory maps it, before anything else has the handle, as Vulkan wants
/// no other use of the handle beside a map; the read uses none. The caller holds no lock. Where the
/// map fails, or the block-maker thread has not begun or has ended, the first submission gathers the
/// pages.
pub(crate) fn gather(core: &Core, memory: vk::DeviceMemory) {
    if !core.maps_private() {
        return;
    }
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    core.counters.gathered(false);
    let flags = vk::MemoryMapFlags::empty();
    // SAFETY: the memory is of a host-visible type, longer than a byte, not mapped, and this
    // thread's alone.
    let mapped = unsafe { core.device.map_memory(memory, 0, 1, flags) };
    let Some(byte) = (mapped.ok()).and_then(|byte| NonNull::new(byte.cast::<u8>())) else {
        return;
    };
    if on_maker() {
        return gather_now(core, Mapping::new(byte));
    }
    let mut state = core.pool.lock();
    if !state.stop && state.maker != Maker::Away {
        (state.gathers).push_back((memory, Mapping::new(byte)));
        core.pool.wake(&mut state);
    }
}

/// Reads `byte`, the first of memory whose pages the driver is to gather ([`gather`]), unless another
/// thread is in a make now. A kernel driver may keep one lock for all of a process's memory, as the
/// AMD one does, and hold it for a whole make; a page fault that meets it twice waits with the
/// process's own memory lock held, which every other fault and map of the process then waits for.
/// The pages are the first submission's then. The caller holds no lock.
fn gather_now(core: &Core, byte: Mapping) {
    if core.counters.makes() {
        return;
    }
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    core.counters.gathered(true);
    // SAFETY: the byte is mapped as long as its memory lives, what frees the memory waits for this
    // ([`gathered`]), and what is read is not used.
    unsafe { crate::readback::touched(byte.get()) };
}

/// Ahead of the free of `memory`: the block-maker thread will not read it, nor does it now. The
/// caller holds no lock.
pub(crate) fn gathered(core: &Core, memory: vk::DeviceMemory) {
    if !core.maps_private() {
        return;
    }
    let mut state = core.pool.lock();
    state.gathers.retain(|&(other, _)| other != memory);
    while state.gathering == Some(memory) {
        state = core.pool.wait(state);
    }
}

/// Ahead of an import or an export, whose call is made once as the driver may take its handle even
/// where it fails: where the device's `maxMemoryAllocationCount` are live, a pass that frees what was
/// given back ([`free_given_back_inline`]) and the wait for the frees in flight, so what was given
/// back, deferred to a moment, never refuses it. One load otherwise. Answers that count, the `max` of
/// [`allocate`]. The caller holds none of the locks [`allocate_retried`]'s holds none of.
pub(crate) fn make_room(core: &Core) -> u32 {
    #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
    let max = core.max_allocations;
    // The device tests' device at its count: their lower cap, where they set one.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let max = core.spill_max_allocations();
    if core.counters.live(Gauge::Blocks) >= u64::from(max) {
        free_given_back_inline(core);
        core.pool.await_frees(0);
    }
    max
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
        let _making = counters.making();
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
/// `replay` asks for those of an earlier one ([`Pool::take_replayed`]), and says whether the host
/// could map that one's type ([`BlockCaptureInfo::host_mapped`]): a Private one of a build before
/// that word is made in the type it was. It is `None` on any other device.
///
/// Err: what the allocation, the bind or the map returns; [`Limit::AllocationAddress`] where the
/// device placed the buffer's address off a multiple of [`BASE_ADDRESS`], the allocation freed.
fn make_allocation(
    core: &Core,
    store: Store,
    len: u64,
    site: Option<Site>,
    make: Make,
    replay: Option<(Opaque, bool)>,
) -> Result<Allocation, Error> {
    let (device, class) = (&core.device, store.class());
    let asked = replay.map_or_else(Opaque::default, |(opaque, _)| opaque);
    let host_mapped = class == MemoryClass::Private
        && core.maps_private()
        && replay.is_none_or(|(_, host_mapped)| host_mapped);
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
    let index = match store {
        Store::Private if !host_mapped => core.unmapped_private,
        _ => core.store_type(store),
    };
    let mut allocate_info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size.max(len))
        .memory_type_index(index)
        .push_next(&mut flags);
    if replay.is_some() {
        allocate_info = allocate_info.push_next(&mut memory_at);
    }
    let bits = requirements.memory_type_bits;
    // SAFETY: the floor chose the memory type for buffers of this usage on this device, and
    // `bufferDeviceAddress` is enabled; a spill takes a type the buffer's requirements allow.
    let (memory, took) =
        match unsafe { allocate_spilling(core, class, bits, &allocate_info, len, site) } {
            Ok(made) => made,
            Err(error) => {
                // SAFETY: the buffer is unused.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        };
    let mut allocation = Allocation {
        id: make.id,
        store,
        memory,
        buffer,
        address: 0,
        opaque: Opaque::default(),
        len,
        mapping: None,
        device_local: !took.spilled && core.device_local & (1 << index) != 0,
        spilled: took.spilled,
        host_mapped: host_mapped && !took.spilled,
        charged: took.charged,
        free: Ranges::new(len),
        sides: Sides::new(len),
        live: 0,
        placed: 0,
        texture: false,
        idle_since: core.pool.stamp(),
        make,
        wait: Wait::default(),
        retiring: false,
        reused: false,
        ahead: None,
    };
    core.counters.count(Metric::BlocksMade);
    core.counters.count_by(Metric::BlockBytesMade, len);
    if class == MemoryClass::Private {
        core.counters.made_private(len);
    }
    if core.pool.lock().freed[store.index()].remade(len, crate::host_time()) {
        core.counters.count(match class {
            MemoryClass::Private => Metric::PrivateRemadeAfterFrees,
            MemoryClass::Shared => Metric::SharedRemadeAfterFrees,
        });
    }
    core.counters.rise_by(class.allocation_gauge(), len);
    if took.spilled {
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
        RangeKind::Allocation(make.id, class),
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
    if allocation.host_mapped {
        gather(core, allocation.memory);
    }
    allocation.make.nanos = crate::host_time().saturating_sub(make.start);
    Ok(allocation)
}

/// The create info of a buffer of `len` bytes and the floor's usage whose memory another API
/// shares, by the handle types `external` holds.
fn external_buffer<'a>(
    len: u64,
    external: &'a mut vk::ExternalMemoryBufferCreateInfo<'_>,
) -> vk::BufferCreateInfo<'a> {
    vk::BufferCreateInfo::default()
        .size(len)
        .usage(floor::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(external)
}

/// The memory requirements of an import's own buffer of `len` bytes for `handle`.
pub(crate) fn import_requirements(
    core: &Core,
    len: u64,
    handle: vk::ExternalMemoryHandleTypeFlags,
) -> vk::MemoryRequirements {
    external_requirements(&core.device, len, handle, vk::BufferCreateFlags::empty())
}

/// The memory requirements of a buffer of `len` bytes for `handle`, made with `flags`.
pub(crate) fn external_requirements(
    device: &ash::Device,
    len: u64,
    handle: vk::ExternalMemoryHandleTypeFlags,
    flags: vk::BufferCreateFlags,
) -> vk::MemoryRequirements {
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
    let buffer = external_buffer(len, &mut external).flags(flags);
    let of = vk::DeviceBufferMemoryRequirements::default().create_info(&buffer);
    let mut needs = vk::MemoryRequirements2::default();
    // SAFETY: the device is live, and the create info valid: `len` is at most its
    // `maxBufferSize`, its buffers import `handle` ([`crate::import`]), and a sparse one is asked
    // only of a device made with `sparseBinding`, and one for capture and replay with that feature
    // too ([`crate::import::binds_dma_bufs`], for the same flags).
    unsafe { device.get_device_buffer_memory_requirements(&of, &mut needs) };
    needs.memory_requirements
}

/// Makes an import's block of `block_len` bytes: a buffer of `len` bytes, which is that or more,
/// for `handle`; the import, of `len` bytes of memory type `index`, that `import` then makes; the
/// buffer bound to it at its first byte; the buffer's address; and its numbers: the block's, and
/// its allocation's, which no hook is told of. `mapping` is the host address of its bytes, where
/// the consumer imported them by address. `own` is the import's [`Own::Import`]: Shared, as Metal's
/// no-copy buffers are, and counted in the imports gauge.
///
/// Err: `import`'s; [`Error::Vulkan`] where the buffer or its binding fails, the import then freed
/// with the handle it took.
///
/// # Safety
///
/// `import` makes a valid import of `handle` into the type, which its buffers can use.
pub(crate) unsafe fn import(
    core: &Core,
    (len, index): (u64, u32),
    block_len: u64,
    handle: vk::ExternalMemoryHandleTypeFlags,
    mapping: Option<Mapping>,
    own: Own,
    import: impl FnOnce() -> Result<vk::DeviceMemory, Error>,
) -> Result<Memory, Error> {
    let device = &core.device;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
    let buffer = external_buffer(len, &mut external);
    // SAFETY: as for `external_requirements`.
    let buffer =
        unsafe { device.create_buffer(&buffer, None) }.map_err(Error::vulkan("vkCreateBuffer"))?;
    let memory = import().inspect_err(|_| {
        // SAFETY: `buffer` is unused.
        unsafe { device.destroy_buffer(buffer, None) }
    })?;
    // SAFETY: the memory is of a type the buffer can use, and at least its size
    // ([`crate::import`] checks both), and no other buffer is bound to it.
    unsafe { bind_own(core, buffer, memory) }?;
    let numbers = core.pool.own_numbers();
    // SAFETY: the buffer has device-address usage and is bound.
    let address = unsafe { address_of(core, buffer) };
    core.counters.imported(len);
    Ok(Memory {
        memory,
        buffer,
        address,
        mapping,
        ..Memory::own(
            core,
            core.imports.class(index),
            block_len,
            numbers,
            index,
            own,
        )
    })
}

/// Binds `buffer` at the first byte of `memory`, its own allocation; where that fails, destroys
/// the one and frees the other.
///
/// Err: [`Error::Vulkan`] where the binding fails.
///
/// # Safety
///
/// The memory is of a type `buffer` can use and at least its size, and nothing uses either yet.
unsafe fn bind_own(core: &Core, buffer: vk::Buffer, memory: vk::DeviceMemory) -> Result<(), Error> {
    let device = &core.device;
    // SAFETY: the caller's.
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.map_err(|result| {
        // SAFETY: nothing uses the buffer or the memory.
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        core.counters.fall(Gauge::Blocks);
        Error::Vulkan {
            call: "vkBindBufferMemory",
            result,
        }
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

/// What [`sparse_block`] makes a block of `len` bytes of: the sparse buffer, its dma-bufs' imports
/// in order with their lengths, the memory type they are of, the value its bind signals, the
/// block's numbers, and, for a block of one dma-buf, the runtime's fd of it.
#[cfg(unix)]
pub(crate) struct SparseParts {
    pub(crate) buffer: vk::Buffer,
    pub(crate) len: u64,
    pub(crate) imports: Vec<(vk::DeviceMemory, u64)>,
    pub(crate) index: u32,
    pub(crate) bound: Bound,
    pub(crate) bind: u64,
    pub(crate) numbers: (BlockId, AllocationId),
    pub(crate) dma_buf: Option<std::os::fd::OwnedFd>,
}

/// The block of an import of dma-bufs whose buffer is a sparse one: of `handle`, one's
/// ([`Own::Import`]) or several's ([`Own::Sparse`]). Shared, as an import is, over the sparse
/// buffer from its first byte, at the buffer's device address, never mapped; its imports beneath
/// it ([`beneath_block`]).
#[cfg(unix)]
pub(crate) fn sparse_block(
    core: &Arc<Core>,
    handle: crate::ImportHandle,
    parts: SparseParts,
    release: Option<Release>,
) -> Block {
    let SparseParts {
        buffer,
        len,
        imports,
        index,
        bound,
        bind,
        numbers,
        dma_buf,
    } = parts;
    let bytes = imports.iter().map(|&(_, bytes)| bytes).sum();
    let own = match handle {
        crate::ImportHandle::DmaBufs => Own::Sparse { bytes, bound },
        handle => Own::Import {
            handle,
            memory_type: index,
            bytes,
            bound: Ok(bound),
        },
    };
    let memory = Memory {
        buffer,
        // SAFETY: the buffer has device-address usage, and it is sparse. Its addresses run over
        // its whole size (`VUID-VkDeviceAddress-size-11364`), across its imports.
        address: unsafe { address_of(core, buffer) },
        ..Memory::own(core, core.imports.class(index), len, numbers, index, own)
    };
    beneath_block(core, memory, (imports, index, bind), dma_buf, release)
}

/// The block of a dma-buf's one import whose buffer is a plain one, bound to it: `memory`, whose
/// allocation becomes the import beneath it.
#[cfg(unix)]
pub(crate) fn plain_block(
    core: &Arc<Core>,
    memory: Memory,
    index: u32,
    dma_buf: Option<std::os::fd::OwnedFd>,
    release: Option<Release>,
) -> Block {
    let imports = vec![(memory.memory, memory.bytes())];
    let memory = Memory {
        memory: vk::DeviceMemory::null(),
        ..memory
    };
    beneath_block(core, memory, (imports, index, 0), dma_buf, release)
}

/// The block of `memory`, a buffer with no memory of its own, over `imports`, each with its length,
/// of the memory type `index`, which the bind that signals `bind` binds: each a block of its own
/// beneath it, of the same numbers, its memory and no buffer ([`Beneath`]). `release` runs once the
/// block and they are freed; `dma_buf` is the first one's fd.
#[cfg(unix)]
fn beneath_block(
    core: &Arc<Core>,
    memory: Memory,
    (imports, index, bind): (Vec<(vk::DeviceMemory, u64)>, u32, u64),
    mut dma_buf: Option<std::os::fd::OwnedFd>,
    release: Option<Release>,
) -> Block {
    let release = Ending::of(release);
    let mut block = Block::new(memory, Arc::clone(core));
    let numbers = (memory.id, memory.allocation);
    let own = Own::Chunk { memory_type: index };
    let imports = (imports.into_iter())
        .map(|(import, len)| {
            let import = Memory {
                memory: import,
                ..Memory::own(core, MemoryClass::Shared, len, numbers, index, own)
            };
            let mut import = Block::new(import, Arc::clone(core));
            import.release.clone_from(&release);
            import.bind = AtomicU64::new(bind);
            import.dma_buf = dma_buf.take();
            Arc::new(import)
        })
        .collect();
    block.beneath = Mutex::new(Beneath { at: 0, imports });
    block.bind = AtomicU64::new(bind);
    block.release = release;
    block
}

/// The allocate flags of every allocation of a payload that another allocation of the device may
/// make or import: each export's allocation ([`allocate_exportable`]),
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

/// An allocation of `len` bytes of memory type `index`, exportable as `handle`, dedicated to what
/// `dedicated` names where it is given, with the payload's allocate flags ([`payload_flags`]),
/// counted against the device's allocations ([`allocate`]).
///
/// Err: as [`allocate`].
///
/// # Safety
///
/// The device's buffers or images export `handle`, its extensions enabled ([`crate::export`]);
/// `len` is at least the requirement of the resource `dedicated` names, which takes the type.
pub(crate) unsafe fn allocate_exportable(
    core: &Core,
    (len, index): (u64, u32),
    handle: crate::ExportHandle,
    dedicated: Option<vk::MemoryDedicatedAllocateInfo<'_>>,
) -> Result<vk::DeviceMemory, Error> {
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle.vk());
    let mut resource = dedicated.unwrap_or_default();
    let mut flags = payload_flags();
    let mut info = vk::MemoryAllocateInfo::default()
        .allocation_size(len)
        .memory_type_index(index)
        .push_next(&mut export)
        .push_next(&mut flags);
    if dedicated.is_some() {
        info = info.push_next(&mut resource);
    }
    let max = make_room(core);
    // SAFETY: the caller's.
    unsafe { allocate(&core.device, &core.counters, max, &info, None) }
}

/// Makes an export's block: a buffer of `len` bytes rounded up to 64 KiB, as a take's are, that
/// exports `handle`, its dedicated allocation in the Private memory type, exportable as `handle`
/// (counted against the device's allocations, [`allocate`]), bound at its first byte, the
/// buffer's address, and its numbers: the block's, and its allocation's, which no hook is told
/// of. Private; never mapped. With it, the allocation's size and memory type, which an import of
/// the handle names. On a driver of the row
/// [`DriverBug::OpaqueSurfaceCompression`](crate::floor::DriverBug::OpaqueSurfaceCompression) an
/// opaque handle's is in the Shared memory type, where the buffer lists it: on a card with memory
/// of its own the host's, which the driver does not compress.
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
) -> Result<(Memory, u64, u32), Error> {
    let device = &core.device;
    let handle_type = handle.vk();
    let len = round(len, GRANULE, core.max_block_len)?;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
    let info = external_buffer(len, &mut external);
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
    let shared = core.memory_type(MemoryClass::Shared);
    let index = match !handle.foreign()
        && core.has_bug(crate::floor::DriverBug::OpaqueSurfaceCompression)
        && needs.memory_type_bits & (1 << shared) != 0
    {
        true => shared,
        false => core.memory_type(MemoryClass::Private),
    };
    if needs.memory_type_bits & (1 << index) == 0 {
        destroy();
        return Err(Error::Limit(Limit::ExportType {
            handle,
            listed: Some(needs.memory_type_bits),
        }));
    }
    let dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let place = (needs.size, index);
    // SAFETY: a dedicated allocation of the buffer's size in a type it lists, exportable as a
    // handle its buffers export.
    let memory = unsafe { allocate_exportable(core, place, handle, Some(dedicated)) }
        .inspect_err(|_| destroy())?;
    // SAFETY: the memory is the buffer's dedicated allocation, of its size and a type it lists.
    unsafe { bind_own(core, buffer, memory) }?;
    let numbers = core.pool.own_numbers();
    // SAFETY: the buffer has device-address usage and is bound.
    let address = unsafe { address_of(core, buffer) };
    core.counters.exported(needs.size);
    let bytes = needs.size;
    let own = Own::Export { handle, bytes };
    let memory = Memory {
        memory,
        buffer,
        address,
        ..Memory::own(core, MemoryClass::Private, len, numbers, index, own)
    };
    Ok((memory, needs.size, index))
}

/// Makes a surface's allocation in place ([`crate::surface`]): `len` bytes rounded up to 64 KiB
/// of memory type `index`, exportable as `handle`, with device addresses, counted against the
/// device's allocations ([`allocate`]), and its numbers: an opaque handle's, dedicated to nothing,
/// which the surface's plane images are bound in, or, where `dedicated` names an image, a
/// dma-buf's of the consumer's modifiers, dedicated to that one image
/// (`VkMemoryDedicatedAllocateInfo`). It holds no buffer: its block's buffer is null and its
/// address 0. Counted as an export.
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
    let len = round(len, GRANULE, core.max_block_len)?;
    let dedicated = dedicated.map(|image| vk::MemoryDedicatedAllocateInfo::default().image(image));
    // SAFETY: the caller's; the type is the images'.
    let memory = unsafe { allocate_exportable(core, (len, index), handle, dedicated) }?;
    let numbers = core.pool.own_numbers();
    core.counters.exported(len);
    let own = Own::Export { handle, bytes: len };
    Ok(Memory {
        memory,
        ..Memory::own(core, MemoryClass::Private, len, numbers, index, own)
    })
}

/// Frees an imported or exported block given back: its buffer, then its memory, then runs an
/// import's release where nothing made with it is left ([`Ending`]), as the bytes are the
/// consumer's alone again. Of a block of dma-bufs, the buffer alone, its last bind complete
/// ([`bound`]), and of each import beneath it, once no block's buffer is bound to it, the memory
/// alone. The submissions made during the `vkFreeMemory` are counted. `freeing`, this free in flight
/// ([`Freeing`]), ends once the allocation has left the count of those live, which a call at the
/// device's `maxMemoryAllocationCount` waits for ([`Pool::await_frees`]), and before the release
/// runs, which may wait for that call's thread.
fn free_own(core: &Core, given: Given, freeing: Option<Freeing>) -> Option<Release> {
    let Given {
        memory,
        release,
        made,
        ..
    } = given;
    (core.spans).freed(memory.buffer, core.pool.in_flight(), None);
    // SAFETY: no GPU work that uses the block is pending (a command buffer or upload that uses it
    // holds it until it retires), and no buffer of it is left. A sparse buffer's bind, the one use
    // of it no command buffer held, completed before it was taken out of the queue, or before the
    // teardown that frees it (`VUID-vkDestroyBuffer-buffer-00922`). The buffer of an import beneath
    // a block is null.
    unsafe { core.device.destroy_buffer(memory.buffer, None) };
    #[cfg(unix)]
    if let (Some(bound), Some(sparse)) = (memory.sparse(), core.imports.sparse.as_ref()) {
        sparse.unreserve(bound.space);
    }
    // The imports beneath a block of dma-bufs free its memory. A null handle is that block's.
    if memory.memory != vk::DeviceMemory::null() {
        // SAFETY: as above; no work uses what else is bound to the memory: a buffer that was is
        // destroyed, or another thread that took it out of the queue before this destroys it now,
        // or a completed bind bound it to other memory. Memory may be freed ahead of an object
        // bound to it that nothing uses again.
        unsafe { free(&core.device, memory.memory) };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        core.pool.meet(|at| matches!(at, GateAt::Counted));
        core.counters.fall(Gauge::Blocks);
        if made != 0 {
            core.settle.let_go(memory.len);
        }
        match memory.own {
            Some(Own::Export { bytes, .. }) => core.counters.export_freed(bytes),
            _ => core.counters.import_freed(memory.bytes()),
        }
    }
    if let Some(freeing) = freeing {
        freeing.ended();
    }
    // The last to hold it runs it.
    let Ending(release) = release.and_then(Arc::into_inner)?;
    Some(release.into_inner().unwrap_or_else(PoisonError::into_inner))
}

/// Whether an imported or exported block given back may be freed as far as Vulkan's own work on it
/// goes: once the bind that signals `bind`, the last that names its sparse buffer or its memory,
/// completed, which no command buffer orders and none of the block's may have waited for, read on
/// the host without waiting ([`Sparse::reached`](crate::import::Sparse::reached)); at once where
/// none does (0).
#[cfg(unix)]
fn bound(core: &Core, bind: u64) -> bool {
    bind == 0 || (core.imports.sparse.as_ref()).is_none_or(|sparse| sparse.reached(core, bind))
}

/// Whether a block given back may be freed: at once, where no import is over several dma-bufs.
#[cfg(not(unix))]
fn bound(_: &Core, _: u64) -> bool {
    true
}

/// Frees memory of its own another thread's object held ([`Loose`]): the buffer, then the memory,
/// then its gauges fall. On the block-maker thread, the free is in its form of every free
/// ([`free`]), and the submissions made during it are counted.
///
/// # Safety
///
/// As [`Pool::give_back_loose`].
pub(crate) unsafe fn free_loose(core: &Core, loose: Loose) {
    let counters = &core.counters;
    match loose {
        Loose::Texture { memory, took } => {
            gathered(core, memory);
            // SAFETY: the caller's.
            unsafe { free(&core.device, memory) };
            took.texture_freed(counters);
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
        Loose::Buffer(own, gauge) => {
            // SAFETY: the caller's.
            unsafe { own.free(core) };
            if let Some((gauge, by)) = gauge {
                counters.fall_by(gauge, by);
            }
        }
    }
}

/// Frees an allocation the idle rule took out ([`idle_step`]), after the consumer's unmap of it,
/// and counts its idle time and why it was freed, `cause`. On the block-maker thread, the
/// submissions made during its `vkFreeMemory` are counted ([`free`]). Where the unmap panics, the
/// consumer's mappings of the allocation may stand, so it is not freed here: it goes back to the
/// pool, stopped at once under the same lock so that no take lands in it, and teardown frees it
/// with no second unmap (it is no longer mapped); then the panic goes on: the block-maker thread
/// ends as [`Ends`] says, on a take's thread it goes out of the consumer's call, and on the submit
/// thread it ends at the retry ([`free_ahead_of_retry`]).
fn free_idle(core: &Core, allocation: Allocation, cause: Cause) {
    let id = allocation.id;
    if let Err(panicked) = panic::catch_unwind(AssertUnwindSafe(|| core.pool.unmap(id))) {
        let mut state = core.pool.lock();
        state.stop = true;
        state.push(allocation);
        drop(state);
        panic::resume_unwind(panicked);
    }
    let since = allocation.idle_since.at;
    let began = core.pool.clock();
    free_allocation(core, allocation);
    core.counters.freed_idle(began.saturating_sub(since), cause);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    lock(&core.pool.frees).push((since, began, core.pool.clock()));
}

/// Frees an allocation and its buffer, whose blocks are all given back or gone with the device,
/// and whose unmap has run. Freeing the memory also unmaps the runtime's own mapping of it.
fn free_allocation(core: &Core, allocation: Allocation) {
    gathered(core, allocation.memory);
    let in_flight = core.pool.in_flight();
    (core.spans).freed(allocation.buffer, in_flight, allocation.wait.place());
    // SAFETY: no GPU work uses the buffer or the memory: a command buffer or upload that uses a
    // block holds it until it retires.
    unsafe {
        core.device.destroy_buffer(allocation.buffer, None);
        free(&core.device, allocation.memory);
    }
    core.counters.fall(Gauge::Blocks);
    (core.counters).fall_by(allocation.store.class().allocation_gauge(), allocation.len);
    if allocation.spilled {
        core.counters.fall_by(Gauge::SpilledBytes, allocation.len);
    }
    (core.counters).fall_by(Gauge::HostBytes, allocation.charged);
}

/// [`Device::free_given_back`](crate::Device::free_given_back): frees now, on this thread, each
/// imported or exported block given back whose wait is over and each piece of [`Loose`] memory
/// that the block-maker thread has not taken up, whatever moment it waits for ([`MOMENT_NANOS`]),
/// an import's release right after its free, those of an allocation's own pass included; then waits
/// for the frees another thread has in flight ([`Pool::await_frees`]). Answers how many it freed.
/// Paced as every free of the runtime's ([`Paced`]). The caller holds no lock.
pub(crate) fn free_given_back_now(core: &Core) -> usize {
    let paced = Paced::here(core);
    let mut freed = 0;
    let mut state = core.pool.lock();
    let mut held = false;
    loop {
        let loose;
        (state, loose) = loose_step(core, state);
        if loose {
            freed += 1;
            continue;
        }
        let oldest = state.owned.front().map(|&(_, wait)| wait);
        if !oldest_over(core, &mut state, oldest, OWNED, &mut held) {
            break;
        }
        let look;
        (state, look) = given_step(core, state);
        let Look::Freed(release) = look else {
            core.pool.wake(&mut state);
            break;
        };
        freed += 1;
        if let Some(release) = release {
            drop(state);
            release();
            state = core.pool.lock();
        }
        core.counters.fall(Gauge::ReleasesWaiting);
    }
    drop(state);
    drop(paced);
    run_releases(core);
    core.pool.await_frees(0);
    freed
}

/// Runs, on this thread, the releases of imports an allocation's own pass freed and left to the
/// block-maker thread ([`free_idle_inline`]) that it has not taken up.
fn run_releases(core: &Core) {
    loop {
        let Some(release) = core.pool.lock().releases.pop_front() else {
            return;
        };
        release();
        core.counters.fall(Gauge::ReleasesWaiting);
    }
}

/// As the device is quiesced, its threads ended and every command buffer retired: frees the
/// imported and exported blocks given back that the block-maker thread had not freed as it
/// stopped, on this thread, and runs the imports' releases, those left to that thread first. One
/// given back later goes at teardown ([`free_all`]), as does one whose sparse bind is pending or
/// whose settling submission has not completed by `deadline` ([`crate::settle`]), and those after
/// it.
pub(crate) fn free_given_back(core: &Core, deadline: Option<Instant>) {
    run_releases(core);
    loop {
        let (given, wait) = {
            let mut state = core.pool.lock();
            let Some(own) = state.owned.pop_front() else {
                state.set_behind(OWNED, 0);
                return;
            };
            own
        };
        if !(core.pool.reaching.over(wait)
            && bound(core, given.bind)
            && core.settle.now(core, given.made, deadline))
        {
            let mut state = core.pool.lock();
            state.owned.push_front((given, wait));
            return;
        }
        let len = given.memory.len;
        if let Some(release) = free_own(core, given, None) {
            release();
        }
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
    // The GPU completed everything submitted: no wait holds. What was held goes first, as its
    // memory and places come back here.
    let held: Vec<Free> = {
        let state = (core.pool.state.get_mut()).unwrap_or_else(PoisonError::into_inner);
        let behind = state.behind[HELD] + state.behind[OWNED];
        core.counters
            .fall_by(Gauge::ReleasesBehindUnsubmitted, behind);
        state.behind = [0; 2];
        state.held.drain(..).map(|(object, _)| object).collect()
    };
    for object in held {
        core.counters.fall(Gauge::ReleasesWaiting);
        crate::reaper::free(core, object);
    }
    run_releases(core);
    let (owned, loose): (Vec<Given>, Vec<Loose>) = {
        let state = (core.pool.state.get_mut()).unwrap_or_else(PoisonError::into_inner);
        (
            state.owned.drain(..).map(|(own, _)| own).collect(),
            state.loose.drain(..).map(|(loose, _)| loose).collect(),
        )
    };
    for given in owned {
        core.settle.now(core, given.made, None);
        let len = given.memory.len;
        if let Some(release) = free_own(core, given, None) {
            release();
        }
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
    // The pool's gauges follow its allocations, of which none is left.
    {
        let mut state = core.pool.lock();
        for store in Store::ALL {
            let index = store.index();
            allocations.append(&mut state.allocations[index]);
            let all = state.shares[index];
            state.moved(store, all, Share::default());
        }
        core.pool.age(&state);
    }
    // The blocks still taken, texture blocks among them, go with their allocations.
    for gauge in [
        MemoryClass::Shared.placed_gauge(),
        MemoryClass::Private.placed_gauge(),
        Gauge::TextureBlockHeldBytes,
        Gauge::PrivateUnitUsedBytes,
    ] {
        core.counters.set(gauge, 0);
    }
    for allocation in allocations {
        core.pool.unmap(allocation.id);
        free_allocation(core, allocation);
    }
}

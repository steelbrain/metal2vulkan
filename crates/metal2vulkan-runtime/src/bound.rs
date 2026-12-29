//! A kernel's buffer arguments as storage buffers of set 0, on a device whose translator profile
//! binds them (`DeviceProfile::binds_kernel_buffers`).
//!
//! There set 0's layout is storage buffers at the compute stage (`crate::arrays::buffer_bindings`),
//! in a kernel's pipeline as many as the least of four sizes that holds the buffers it binds
//! ([`Size`]), and every kernel's pipeline is made with robust buffer
//! access 2 for its storage buffers (`crate::pipeline::kernel_robustness`). A kernel the
//! translator gave set-0 bindings (`Interface::views`: its views in binding order, each of a
//! buffer slot) reads each argument through its binding, and each dispatch gives each binding its
//! slot's descriptor ([`Descriptor`]):
//!
//! - a buffer: the `VkBuffer` shaders reach it through, from its first byte there rounded down to
//!   the buffer base alignment (`DeviceProfile::buffer_base_alignment`,
//!   `max(minStorageBufferOffsetAlignment, 16)`) through its last byte; the bind offset's distance
//!   from that start is the slot's pushed word (`FieldValue::BindOffset`). A read past the
//!   buffer's last byte reads zero and a write there is dropped, as the pipeline's robustness
//!   gives; one before its first byte, by fewer bytes than the alignment, reaches the bytes there
//!   in the same `VkBuffer` (`docs/API.md`'s accepted differences);
//! - a `set_bytes` copy: its bytes in the ring, from its own first byte, which the ring keeps at
//!   that alignment, through its bound, its length rounded up to a multiple of the larger of the
//!   device's `robustStorageBufferAccessSizeAlignment` and 4 (`crate::ring::copy_unit`), the bytes
//!   past its last one being its tail, which the ring zeroes: the copy's own, never an earlier
//!   command buffer's;
//! - nothing bound: a null descriptor (the floor's `nullDescriptor`), which reads zero and drops
//!   every write.
//!
//! A storage view's descriptor of a buffer depends on the buffer alone, so a changed bind offset
//! changes only the pushed word. A uniform view's (`DeviceProfile::binds_constant_buffers`) starts
//! at the slot's address and pushes no word, so a changed bind offset changes its descriptor.
//! Where a dispatch's descriptors begin the set the command buffer bound last in
//! its current Vulkan command buffer, nothing is written or bound
//! ([`Metrics::buffer_sets_held`](crate::Metrics::buffer_sets_held)); where they begin the set it
//! wrote last, which a new Vulkan command buffer of the same command buffer has not bound, that set
//! is bound again, also held; else the command buffer takes the next set of its own, writes it and
//! binds it ([`Metrics::buffer_sets_written`](crate::Metrics::buffer_sets_written)). Each bound
//! dispatch counts in [`Metrics::bound_dispatches`](crate::Metrics::bound_dispatches).
//!
//! The device's sets live in pools, each of the sets of one size and of the same number of slots,
//! [`POOL_SLOTS`], whatever its size ([`Size::sets`]), so of the same weight: a driver keeps memory
//! for every descriptor of a set, whether or not a kernel reads it. A pool's sets are allocated as it
//! is made and kept with it ([`SetPools`]). Command buffers share the pool the device hands the sets
//! of a size out from: each
//! takes its sets of a size in runs, the first of one set and each next as long as all it took
//! before, at most [`RUN_SETS`], so a command buffer holds at most as many sets of a size unused as
//! it wrote, and at most `RUN_SETS - 1` ([`Sets`]); it gives every run back as it retires, or as it drops
//! uncommitted. A pool whose every set was handed out gives way to a free one, or to a new one; it
//! is free again once every set taken from it is given back. In use, the device keeps free, besides
//! the ones it hands out from, one of each size, those its work took within the last second
//! ([`QUIET_NANOS`]), as the next frame takes as many again, and [`FREE_POOLS`] whatever their age,
//! at most [`MOST_FREE`], of all sizes together; it destroys the rest, and those past
//! [`FREE_POOLS`] once it is quiet ([`SetPools::cut_idle`]). So a quiet device holds at most
//! `FREE_POOLS + 4` pools of [`POOL_SLOTS`] slots, one in use with no pending command
//! buffer `MOST_FREE + 4`, and one with pending ones also the pools their sets are of. A set is
//! written only while no pending work names it, by the one command buffer that holds it.
//!
//! A set a command buffer takes again holds what the set's last write named, from an earlier
//! command buffer, at every binding its own write does not write: buffers that command buffer
//! kept and this one does not. Set 0's bindings are not partially bound, so Vulkan counts a buffer
//! a bound set names as used by the command buffer, and its destruction before that command buffer
//! retires, which nothing orders against it, would leave it invalid (section 6.1, the lifecycle;
//! `VUID-vkQueueSubmit2-commandBuffer-03874`). So each set keeps the bindings its last write named
//! a buffer at, and a write nulls those of them it does not write, in the same call, after its own
//! null runs: a set names a buffer only where its command buffer keeps it. Dispatches whose kernels
//! name the same bindings write no null more.
//!
//! A device without the attachment feedback loop shares sets of set 3, the input attachments, the
//! same way ([`Kind::Inputs`], [`Gauge::InputSetPools`]): a pass whose draws read a colour
//! attachment in place takes one from its command buffer's runs and writes it once, with the views
//! of the colours it renders as their own inputs (`crate::render_pass`).
//!
//! The device's one lock over its pools ([`SetPools`]) orders what Vulkan synchronizes on a pool:
//! a pool's making and its sets' allocation, a run's take and give-back, and a pool's destruction,
//! once it has left the lock's lists. A set's write (`vkUpdateDescriptorSets`, synchronized on its
//! set alone) is its command buffer's, recording on one thread.

use crate::counters::{Counters, Gauge};
use crate::device::{lock, Core};
use crate::error::Error;
use crate::memory::QUIET_NANOS;
use ash::vk;
use metal2vulkan::device::KERNEL_BUFFER_BINDINGS;
use metal2vulkan::pipeline::IN_PLACE_COLORS;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex, PoisonError};

/// The slots of a pool's sets together, each of a storage buffer's descriptor and, where kernels
/// read constant-space arguments through uniform buffers ([`Core::constant_views`]), one of those.
pub(crate) const POOL_SLOTS: u32 = 1024;

/// The size of set 0 in a kernel's pipeline layout and of the sets bound for it: the least of
/// [`SLOTS`](Self::SLOTS) that holds the buffers it binds. Every other pipeline's layout has the
/// whole ([`Core::layout`]), and so has that of a kernel that binds none.
///
/// A module names bindings below the count its interface gives (`Interface::views`), which the
/// layout holds, so what a kernel can reach is the same in each size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Size {
    Four,
    Eight,
    Sixteen,
    /// Every slot.
    Whole,
}

impl Size {
    /// The buffer slots of each size, in its order.
    pub(crate) const SLOTS: [u32; 4] = [4, 8, 16, KERNEL_BUFFER_BINDINGS];
    /// The sizes smaller than the whole.
    pub(crate) const SMALLER: usize = Size::Whole.at();

    /// The size of a kernel that binds `bound` buffers.
    #[inline(always)]
    pub(crate) const fn of(bound: usize) -> Size {
        match bound {
            1..=4 => Size::Four,
            5..=8 => Size::Eight,
            9..=16 => Size::Sixteen,
            _ => Size::Whole,
        }
    }

    /// Its place in [`SLOTS`](Self::SLOTS).
    #[inline(always)]
    pub(crate) const fn at(self) -> usize {
        self as usize
    }

    /// The sets of a pool of it.
    pub(crate) const fn sets(self) -> u32 {
        POOL_SLOTS / Self::SLOTS[self.at()]
    }

    /// The layout of its pipelines, those that read set 2 where `planes`, as one byte: 0 and 1 for
    /// the whole.
    pub(crate) fn word(self, planes: bool) -> u8 {
        let below = Self::SMALLER - self.at();
        (below as u8) << 1 | u8::from(planes)
    }

    /// The size and `planes` of a [`word`](Self::word).
    pub(crate) fn of_word(word: u32) -> Option<(Size, bool)> {
        let size = match word >> 1 {
            0 => Size::Whole,
            1 => Size::Sixteen,
            2 => Size::Eight,
            3 => Size::Four,
            _ => return None,
        };
        Some((size, word & 1 == 1))
    }
}

/// The sets of a pool of set 3's.
pub(crate) const INPUT_POOL_SETS: u32 = 256;

/// The pools a quiet device keeps free besides the ones it hands sets out from, and one in use
/// whatever their age.
pub(crate) const FREE_POOLS: usize = 16;

/// The most pools the device keeps free besides the ones it hands sets out from: a pool given back
/// past them has the one longest free destroyed.
pub(crate) const MOST_FREE: usize = 64;

/// The most sets a command buffer takes at once.
pub(crate) const RUN_SETS: u32 = 32;

/// One binding's descriptor: the `VkBuffer`, the offset of the descriptor's first byte in it, its
/// range, and whether it is a uniform buffer, at binding [`KERNEL_BUFFER_BINDINGS`] past its
/// place, rather than a storage buffer at its place (`DeviceProfile::binds_constant_buffers`); a
/// null descriptor is the null handle, 0 and `VK_WHOLE_SIZE`.
pub(crate) type Descriptor = (vk::Buffer, u64, u64, bool);

/// The null descriptor of a binding nothing is bound to, a uniform buffer's where `uniform`.
pub(crate) const fn null(uniform: bool) -> Descriptor {
    (vk::Buffer::null(), 0, vk::WHOLE_SIZE, uniform)
}

/// What a device's set pools hold.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Set 0: a kernel's storage buffers, of each [`Size`], and as many uniform
    /// buffers where its kernels read constant-space arguments through them
    /// ([`Core::constant_views`]), counted in [`Gauge::BufferSetPools`].
    Buffers,
    /// Set 3: a pass's input attachments ([`IN_PLACE_COLORS`]), counted in
    /// [`Gauge::InputSetPools`].
    Inputs,
}

impl Kind {
    /// The descriptors of each set of `size`, their types and the count of each, its layout on
    /// `core`, and the sets of a pool. Set 3's sets are of one size, given as the whole.
    fn of(
        self,
        core: &Core,
        size: Size,
    ) -> (
        &'static [vk::DescriptorType],
        u32,
        vk::DescriptorSetLayout,
        u32,
    ) {
        match self {
            Kind::Buffers => (
                match core.constant_views {
                    true => &[
                        vk::DescriptorType::STORAGE_BUFFER,
                        vk::DescriptorType::UNIFORM_BUFFER,
                    ],
                    false => &[vk::DescriptorType::STORAGE_BUFFER],
                },
                Size::SLOTS[size.at()],
                core.arrays.buffer_layout(size),
                size.sets(),
            ),
            Kind::Inputs => (
                &[vk::DescriptorType::INPUT_ATTACHMENT],
                IN_PLACE_COLORS,
                (core.arrays.inputs_layout()).expect("a device that takes input sets has set 3"),
                INPUT_POOL_SETS,
            ),
        }
    }

    /// The gauge that counts its pools.
    fn gauge(self) -> Gauge {
        match self {
            Kind::Buffers => Gauge::BufferSetPools,
            Kind::Inputs => Gauge::InputSetPools,
        }
    }
}

/// A pool, its sets, each of its kind's layout of its size, and how many of them are handed out.
struct Pool {
    pool: vk::DescriptorPool,
    size: Size,
    sets: Arc<[Pooled]>,
    /// The next set handed out: every one before it was.
    next: u32,
    /// Its sets that command buffers hold: handed out and not given back.
    held: u32,
}

/// The device's set pools of one kind, behind one lock. Every pool alive is counted in its
/// kind's gauge.
pub(crate) struct SetPools {
    kind: Kind,
    pools: Mutex<Pools>,
    /// For the device tests: each call [`Held::bind`] made to write a set of these pools since a
    /// test asked for them ([`SetPools::watch`]), the set and each element it writes in the call's
    /// order ([`SetPools::calls`]). None is kept before, so a test that counts instructions counts
    /// the bind's own.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    calls: OnceLock<Mutex<Vec<Call>>>,
}

/// For the device tests: one element a call [`Held::bind`] made writes, its binding, whether it
/// is a uniform buffer rather than a storage buffer, and whether it writes a null descriptor.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) type Written = (u32, bool, bool);

/// For the device tests: one call [`Held::bind`] made, the set it writes and each element it
/// writes ([`Written`]) in the call's order.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) type Call = (vk::DescriptorSet, Vec<Written>);

#[derive(Default)]
struct Pools {
    /// The pool the sets of each size are handed out from.
    current: [Option<Pool>; Size::SLOTS.len()],
    /// The pools whose every set was handed out, of which command buffers hold some.
    out: Vec<Pool>,
    /// The pools no command buffer holds a set of, the longest free first, each with the idle
    /// clock's time ([`crate::memory::Pool::clock`]) as its last set came back: at most
    /// [`MOST_FREE`]. The next set comes from the last of its size.
    free: Vec<(Pool, u64)>,
}

/// Sets of one pool a command buffer took: the pool's sets, and how many of them.
struct Taken {
    sets: Arc<[Pooled]>,
    count: u32,
}

/// One set of a pool, and the bindings of set 0 its last write left naming a buffer
/// ([`Held::bind`]), bit `b` for binding `b`: the next write of the set nulls each of them it does
/// not write. A set of set 3 keeps 0: its bindings are partially bound, so a descriptor its draws
/// do not read names nothing they use, and its writes leave the others as they are. Only the
/// command buffer that holds the set reads or writes the bindings, and a set passes from one
/// command buffer to the next under the pools' lock, so a relaxed access sees the last holder's.
struct Pooled {
    set: vk::DescriptorSet,
    named: AtomicU64,
}

/// The bindings of set 0, every storage buffer's and every uniform buffer's, fit [`Pooled::named`].
const _: () = assert!(2 * KERNEL_BUFFER_BINDINGS <= u64::BITS);

/// The null descriptors a set-0 write gives the bindings the set's last write named a buffer at
/// and it does not write: one for each binding of a run of one type.
static NULLS: [vk::DescriptorBufferInfo; KERNEL_BUFFER_BINDINGS as usize] =
    [vk::DescriptorBufferInfo {
        buffer: vk::Buffer::null(),
        offset: 0,
        range: vk::WHOLE_SIZE,
    }; KERNEL_BUFFER_BINDINGS as usize];

/// Bit `b` for each binding `b` of the `run` bindings from `binding`, `run` at least 1.
fn bindings(binding: u32, run: u32) -> u64 {
    (u64::MAX >> (u64::BITS - run)) << binding
}

impl SetPools {
    pub(crate) fn new(kind: Kind) -> SetPools {
        SetPools {
            kind,
            pools: Mutex::new(Pools::default()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            calls: OnceLock::new(),
        }
    }

    /// For the device tests: keeps each call [`Held::bind`] makes from now on.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn watch(&self) {
        self.calls.get_or_init(Mutex::default);
    }

    /// For the device tests: each call [`Held::bind`] made to write a set of these pools since
    /// [`watch`](Self::watch), the set and each element it writes in the call's order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn calls(&self) -> Vec<Call> {
        lock(self.calls.get().expect("a test watches the calls")).clone()
    }

    /// A run of at most `want` sets of `size`, from the pool the device hands those out from: its
    /// sets from `.1` on, `.2` of them, at least one. Where that pool's every set is handed out, the
    /// next is a free one of the size, else a new one.
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool.
    fn take(
        &self,
        core: &Core,
        (want, size): (u32, Size),
    ) -> Result<(Arc<[Pooled]>, u32, u32), Error> {
        let mut pools = lock(&self.pools);
        let pools = &mut *pools;
        let current = &mut pools.current[size.at()];
        if (current.as_ref()).is_none_or(|pool| pool.next as usize == pool.sets.len()) {
            let next = match pools.free.iter().rposition(|(pool, _)| pool.size == size) {
                Some(at) => pools.free.remove(at).0,
                None => make(core, self.kind, size)?,
            };
            // A pool whose every set is handed out has some held: one whose last set came back
            // started again at its first.
            if let Some(full) = current.replace(next) {
                pools.out.push(full);
            }
        }
        let pool = current.as_mut().expect("a pool to hand out from");
        let count = want.min(pool.sets.len() as u32 - pool.next);
        let first = pool.next;
        pool.next += count;
        pool.held += count;
        Ok((Arc::clone(&pool.sets), first, count))
    }

    /// Takes back what a command buffer took, once no work that names it is pending. A pool
    /// whose sets all came back starts again at its first: the one handed out from stays so,
    /// another is kept free. Past [`FREE_POOLS`] free ones, one that was free for
    /// [`QUIET_NANOS`] is destroyed, one a call, so what a burst made goes as later work retires;
    /// past [`MOST_FREE`], the one longest free goes at once.
    fn give_back(&self, core: &Core, taken: Vec<Taken>) {
        if taken.is_empty() {
            return;
        }
        let mut destroyed = Vec::new();
        let now = core.pool.clock();
        {
            let mut pools = lock(&self.pools);
            let pools = &mut *pools;
            for Taken { sets, count } in taken {
                let mut current = pools.current.iter_mut().flatten();
                if let Some(pool) = current.find(|pool| Arc::ptr_eq(&pool.sets, &sets)) {
                    pool.held -= count;
                    if pool.held == 0 {
                        pool.next = 0;
                    }
                    continue;
                }
                let at = (pools.out.iter())
                    .position(|pool| Arc::ptr_eq(&pool.sets, &sets))
                    .expect("a pool sets are held of is handed out from or out");
                let pool = &mut pools.out[at];
                pool.held -= count;
                if pool.held > 0 {
                    continue;
                }
                let mut pool = pools.out.swap_remove(at);
                pool.next = 0;
                pools.free.push((pool, now));
                if pools.free.len() > MOST_FREE {
                    destroyed.push(pools.free.remove(0).0);
                }
            }
            let old = |&(_, since): &(Pool, u64)| now.saturating_sub(since) >= QUIET_NANOS;
            if pools.free.len() > FREE_POOLS && pools.free.first().is_some_and(old) {
                destroyed.push(pools.free.remove(0).0);
            }
        }
        for pool in destroyed {
            self.destroy_pool(core, pool);
        }
    }

    /// Whether more than [`FREE_POOLS`] pools are free, which a quiet device destroys
    /// ([`cut_idle`](Self::cut_idle)).
    pub(crate) fn over_bound(&self) -> bool {
        lock(&self.pools).free.len() > FREE_POOLS
    }

    /// Of a quiet device, on the block-maker thread (`crate::memory`'s `idle_step`): destroys the
    /// pool longest free where more than [`FREE_POOLS`] are.
    pub(crate) fn cut_idle(&self, core: &Core) {
        let pool = {
            let mut pools = lock(&self.pools);
            (pools.free.len() > FREE_POOLS).then(|| pools.free.remove(0).0)
        };
        if let Some(pool) = pool {
            self.destroy_pool(core, pool);
        }
    }

    /// Destroys `pool`, which no list holds any more and no pending work names a set of.
    fn destroy_pool(&self, core: &Core, pool: Pool) {
        // SAFETY: as above; destroying it frees its sets.
        unsafe { core.device.destroy_descriptor_pool(pool.pool, None) };
        core.counters.fall(self.kind.gauge());
    }

    /// At the device's teardown, once it is idle: destroys every pool.
    pub(crate) fn destroy(&mut self, device: &ash::Device, counters: &Counters) {
        let pools = self.pools.get_mut().unwrap_or_else(PoisonError::into_inner);
        let all = (pools.current.iter_mut().filter_map(Option::take))
            .chain(pools.out.drain(..))
            .chain(pools.free.drain(..).map(|(pool, _)| pool));
        for pool in all {
            // SAFETY: the device is idle, and no call reads the pool.
            unsafe { device.destroy_descriptor_pool(pool.pool, None) };
            counters.fall(self.kind.gauge());
        }
    }
}

/// A new pool of `kind`, its sets of `size` allocated, none handed out.
///
/// Err: [`Error::Vulkan`] where the device makes none.
fn make(core: &Core, kind: Kind, size: Size) -> Result<Pool, Error> {
    let (types, count, layout, sets) = kind.of(core, size);
    let mut sizes = [vk::DescriptorPoolSize::default(); 2];
    for (of, &ty) in sizes.iter_mut().zip(types) {
        *of = vk::DescriptorPoolSize {
            ty,
            descriptor_count: sets * count,
        };
    }
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(sets)
        .pool_sizes(&sizes[..types.len()]);
    // SAFETY: the info is complete.
    let pool = unsafe { core.device.create_descriptor_pool(&info, None) }
        .map_err(Error::vulkan("vkCreateDescriptorPool"))?;
    let layouts = vec![layout; sets as usize];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    // SAFETY: the pool is new, under the pools' lock, sized for its sets of the layout.
    match unsafe { core.device.allocate_descriptor_sets(&info) } {
        Ok(sets) => {
            core.counters.rise(kind.gauge());
            let sets = sets.into_iter().map(|set| Pooled {
                set,
                named: AtomicU64::new(0),
            });
            Ok(Pool {
                pool,
                size,
                sets: sets.collect(),
                next: 0,
                held: 0,
            })
        }
        Err(result) => {
            // SAFETY: nothing uses the pool.
            unsafe { core.device.destroy_descriptor_pool(pool, None) };
            Err(Error::Vulkan {
                call: "vkAllocateDescriptorSets",
                result,
            })
        }
    }
}

/// A command buffer's sets of one kind: what it took of each pool, in order, and its last run of
/// each size.
#[derive(Default)]
pub(crate) struct Sets {
    taken: Vec<Taken>,
    runs: [Run; Size::SLOTS.len()],
}

/// The sets of a command buffer's last run of one size that it has not used.
#[derive(Default)]
struct Run {
    /// They are `next..end` of the pool of [`Sets::taken`] at `at`.
    next: u32,
    end: u32,
    at: u32,
    /// The sets of the size it took.
    count: u32,
}

impl Sets {
    /// The next set of `size`, with the bindings its last write left naming a buffer
    /// ([`Pooled::named`]): of its last run of the size, or the first of a run taken now where it
    /// used that run's every set; the run as long as all it took of the size before, at least 1 and
    /// at most [`RUN_SETS`].
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool.
    pub(crate) fn take(
        &mut self,
        core: &Core,
        (pools, size): (&SetPools, Size),
    ) -> Result<(vk::DescriptorSet, &AtomicU64), Error> {
        let run = &mut self.runs[size.at()];
        if run.next == run.end {
            let want = run.count.clamp(1, RUN_SETS);
            let (sets, first, count) = pools.take(core, (want, size))?;
            (run.next, run.end) = (first, first + count);
            run.count += count;
            match self.taken.get_mut(run.at as usize) {
                Some(last) if Arc::ptr_eq(&last.sets, &sets) => last.count += count,
                _ => {
                    run.at = self.taken.len() as u32;
                    self.taken.push(Taken { sets, count });
                }
            }
        }
        let pooled = &self.taken[run.at as usize].sets[run.next as usize];
        run.next += 1;
        Ok((pooled.set, &pooled.named))
    }

    /// As its command buffer retires, or drops uncommitted: gives every set back to `pools`, the
    /// device's pools it took them from.
    pub(crate) fn give_back(self, core: &Core, pools: &SetPools) {
        pools.give_back(core, self.taken);
    }
}

/// What a dispatch knows of its descriptors beside those of the last bind, which the held set begins
/// with ([`Held::bind`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Likeness {
    /// Nothing: a bind compares them.
    #[default]
    Unknown,
    /// They are the same.
    Same,
    /// They are the same but for one or more a bind of a buffer made others.
    Other,
}

impl Likeness {
    /// One of the descriptors was made another.
    pub(crate) fn changed(&mut self) {
        if *self == Likeness::Same {
            *self = Likeness::Other;
        }
    }
}

/// What a command buffer bound of set 0 in its current Vulkan command buffer: the set it wrote
/// last, its size and its descriptors, and whether that Vulkan command buffer has it bound.
#[derive(Default)]
pub(crate) struct Held {
    set: Option<(vk::DescriptorSet, Size)>,
    descriptors: Vec<Descriptor>,
    bound: bool,
}

impl Held {
    /// A new Vulkan command buffer of the same command buffer binds nothing yet, and one that bound
    /// set 1 with the layout of another size has set 0 bound no more.
    pub(crate) fn unbound(&mut self) {
        self.bound = false;
    }

    /// Binds a set of `size`, the bound kernel's, whose first bindings hold `descriptors`, into
    /// `command` at set 0 of that size's layout: the held set where it is of that size and its
    /// descriptors begin with them (bound again where `command` does not hold it), else the next of
    /// `sets`, written in one call, which ends with a null at each binding the set's last write
    /// named a buffer at and this one does not write ([`Pooled::named`]): the set then names a
    /// buffer only where `descriptors` do. Whether a set was written. `like` is what the dispatch
    /// knows of `descriptors`: they are compared with the held set's only where it knows nothing.
    ///
    /// # Safety
    ///
    /// `command` is the current Vulkan command buffer of the command buffer whose sets `sets` are,
    /// recording; every buffer a descriptor names lives until that command buffer retires.
    pub(crate) unsafe fn bind(
        &mut self,
        core: &Core,
        (command, sets): (vk::CommandBuffer, &mut Sets),
        (descriptors, size, like): (&[Descriptor], Size, Likeness),
    ) -> Result<bool, Error> {
        debug_assert_eq!(
            size,
            Size::of(descriptors.len()),
            "the bound pipeline's size"
        );
        debug_assert!(
            like != Likeness::Same || self.descriptors.starts_with(descriptors),
            "the last bind's descriptors, which the held set begins with"
        );
        if like == Likeness::Same && self.bound {
            return Ok(false);
        }
        // A set the kernel's own size binds: the one held may be of another, whose dispatches came
        // between this one and the last of the same arguments.
        let held = (self.set).filter(|&(_, of)| {
            of == size
                && match like {
                    Likeness::Unknown => self.descriptors.starts_with(descriptors),
                    Likeness::Same => true,
                    Likeness::Other => false,
                }
        });
        let (set, written) = match held {
            Some(_) if self.bound => return Ok(false),
            Some((set, _)) => (set, false),
            None => {
                let (set, named) = sets.take(core, (&core.buffer_sets, size))?;
                write(core, (set, named), descriptors);
                self.set = Some((set, size));
                self.descriptors.clear();
                self.descriptors.extend_from_slice(descriptors);
                (set, true)
            }
        };
        // SAFETY: by the caller; the set is of set 0's layout in the size's.
        unsafe {
            core.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                core.kernel_layout(size, false),
                0,
                &[set],
                &[],
            );
        }
        self.bound = true;
        Ok(written)
    }
}

/// Writes `set`, a set of set 0's layout whose last write left it naming a buffer at the bindings
/// `named` ([`Pooled::named`]), in one call, so that its first bindings hold `descriptors`, and a
/// null each binding `named` holds and this write does not: a buffer an earlier command buffer
/// kept and this one does not, which Vulkan counts as used by this one once it binds the set, as
/// set 0's bindings are not partially bound, so its destruction before this one retires would
/// leave it invalid (section 6.1).
///
/// The room for the call's arrays is every binding's, and of it only what the call holds is ever
/// written: most kernels bind a few buffers.
fn write(core: &Core, (set, named): (vk::DescriptorSet, &AtomicU64), descriptors: &[Descriptor]) {
    let mut infos = [const { MaybeUninit::uninit() }; KERNEL_BUFFER_BINDINGS as usize];
    // The places of `descriptors` that hold a uniform buffer's, and those that name a buffer.
    let (mut uniforms, mut names) = (0, 0);
    for (place, (info, &(buffer, offset, range, uniform))) in
        infos.iter_mut().zip(descriptors).enumerate()
    {
        info.write(
            vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset)
                .range(range),
        );
        uniforms |= u64::from(uniform) << place;
        names |= u64::from(buffer != vk::Buffer::null()) << place;
    }
    // SAFETY: the loop wrote the first `descriptors.len()`, at most every one.
    let infos = unsafe { infos[..descriptors.len()].assume_init_ref() };
    // The bindings of `places`: the uniform buffers' come after every storage buffer's.
    let of = |places: u64| (places & !uniforms) | (places & uniforms) << KERNEL_BUFFER_BINDINGS;
    let writing = of((1 << descriptors.len()) - 1);
    let stale = named.load(Relaxed) & !writing;
    named.store(of(names), Relaxed);
    // A `VkWriteDescriptorSet` for each run of bindings of one type, each binding in one of them.
    let mut writes = [const { MaybeUninit::uninit() }; 2 * KERNEL_BUFFER_BINDINGS as usize];
    let mut count = 0;
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let mut recorded = Vec::new();
    for (mut left, held) in [(writing, infos), (stale, &NULLS[..])] {
        while left != 0 {
            let binding = left.trailing_zeros();
            let (first, ty) = match binding < KERNEL_BUFFER_BINDINGS {
                true => (0, vk::DescriptorType::STORAGE_BUFFER),
                false => (KERNEL_BUFFER_BINDINGS, vk::DescriptorType::UNIFORM_BUFFER),
            };
            let place = binding - first;
            let run = ((left >> binding).trailing_ones()).min(KERNEL_BUFFER_BINDINGS - place);
            let held = &held[place as usize..][..run as usize];
            writes[count].write(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(ty)
                    .buffer_info(held),
            );
            count += 1;
            left &= !bindings(binding, run);
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            if core.buffer_sets.calls.get().is_some() {
                recorded.extend((binding..).zip(held).map(|(binding, info)| {
                    (binding, first > 0, info.buffer == vk::Buffer::null())
                }));
            }
        }
    }
    // SAFETY: the loop wrote the first `count`.
    let writes: &[vk::WriteDescriptorSet<'_>] = unsafe { writes[..count].assume_init_ref() };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if let Some(calls) = core.buffer_sets.calls.get() {
        lock(calls).push((set, recorded));
    }
    // SAFETY: the set is the command buffer's, which no pending work names: its pool came back
    // from a retired command buffer or is new.
    unsafe { core.device.update_descriptor_sets(writes, &[]) };
}

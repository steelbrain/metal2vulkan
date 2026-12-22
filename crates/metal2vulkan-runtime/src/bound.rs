//! A kernel's buffer arguments as storage buffers of set 0, on a device whose translator profile
//! binds them (`DeviceProfile::binds_kernel_buffers`): the twelfth form a query chooses.
//!
//! There set 0's layout is [`KERNEL_BUFFER_BINDINGS`] storage buffers at the compute stage
//! (`crate::arrays::buffer_bindings`), and every kernel's pipeline is made with robust buffer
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
//! A set's one `vkUpdateDescriptorSets` call writes the bindings that name a buffer before the
//! null ones, as set 1's placements write their views before their nulls (the runtime's README,
//! Known gaps of textures).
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
//! The device's sets live in pools of [`POOL_SETS`], each allocated as its pool is made and kept
//! with it ([`SetPools`]). Command buffers share the pool the device hands sets out from: each
//! takes its sets in runs, the first of one set and each next as long as all it took before, at
//! most [`RUN_SETS`], so a command buffer holds at most as many sets unused as it wrote, and at
//! most `RUN_SETS - 1` ([`Sets`]); it gives every run back as it retires, or as it drops
//! uncommitted. A pool whose every set was handed out gives way to a free one, or to a new one; it
//! is free again once every set taken from it is given back, and the device keeps at most
//! [`FREE_POOLS`] free besides the one it hands out from, destroying the rest. So a device with no
//! pending command buffer holds at most `FREE_POOLS + 1` pools, `(FREE_POOLS + 1) * POOL_SETS`
//! sets of [`KERNEL_BUFFER_BINDINGS`] storage-buffer descriptors each, and one with pending ones
//! also the pools their sets are of. A set is written only while no pending work names it, by the
//! one command buffer that holds it.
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
use ash::vk;
use metal2vulkan::device::KERNEL_BUFFER_BINDINGS;
use metal2vulkan::pipeline::IN_PLACE_COLORS;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, PoisonError};

/// The sets of a pool.
pub(crate) const POOL_SETS: u32 = 256;

/// The most pools the device keeps free besides the one it hands sets out from: a pool given
/// back past them is destroyed.
pub(crate) const FREE_POOLS: usize = 16;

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
    /// Set 0: a kernel's storage buffers ([`KERNEL_BUFFER_BINDINGS`]), and as many uniform
    /// buffers where its kernels read constant-space arguments through them
    /// ([`Core::constant_views`]), counted in [`Gauge::BufferSetPools`].
    Buffers,
    /// Set 3: a pass's input attachments ([`IN_PLACE_COLORS`]), counted in
    /// [`Gauge::InputSetPools`].
    Inputs,
}

impl Kind {
    /// Each set's descriptors, their types and the count of each, and its layout on `core`.
    fn of(self, core: &Core) -> (&'static [vk::DescriptorType], u32, vk::DescriptorSetLayout) {
        match self {
            Kind::Buffers => (
                match core.constant_views {
                    true => &[
                        vk::DescriptorType::STORAGE_BUFFER,
                        vk::DescriptorType::UNIFORM_BUFFER,
                    ],
                    false => &[vk::DescriptorType::STORAGE_BUFFER],
                },
                KERNEL_BUFFER_BINDINGS,
                core.arrays.buffer_layout(),
            ),
            Kind::Inputs => (
                &[vk::DescriptorType::INPUT_ATTACHMENT],
                IN_PLACE_COLORS,
                (core.arrays.inputs_layout()).expect("a device that takes input sets has set 3"),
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

/// A pool, its sets, each of its kind's layout, and how many of them are handed out.
struct Pool {
    pool: vk::DescriptorPool,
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
    /// For the device tests: each call [`Held::bind`] made to write a set of these pools, the set
    /// and each element it writes in the call's order ([`SetPools::calls`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    calls: Mutex<Vec<Call>>,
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
    /// The pool sets are handed out from.
    current: Option<Pool>,
    /// The pools whose every set was handed out, of which command buffers hold some.
    out: Vec<Pool>,
    /// The pools no command buffer holds a set of: at most [`FREE_POOLS`].
    free: Vec<Pool>,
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
            calls: Mutex::new(Vec::new()),
        }
    }

    /// For the device tests: each call [`Held::bind`] made to write a set of these pools, the set
    /// and each element it writes in the call's order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn calls(&self) -> Vec<Call> {
        lock(&self.calls).clone()
    }

    /// A run of at most `want` sets, from the pool the device hands out from: its sets from
    /// `.1` on, `.2` of them, at least one. Where that pool's every set is handed out, the next
    /// is a free one, else a new one.
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool.
    fn take(&self, core: &Core, want: u32) -> Result<(Arc<[Pooled]>, u32, u32), Error> {
        let mut pools = lock(&self.pools);
        let pools = &mut *pools;
        if pools
            .current
            .as_ref()
            .is_none_or(|pool| pool.next == POOL_SETS)
        {
            let next = match pools.free.pop() {
                Some(pool) => pool,
                None => make(core, self.kind)?,
            };
            // A pool whose every set is handed out has some held: one whose last set came back
            // started again at its first.
            if let Some(full) = pools.current.replace(next) {
                pools.out.push(full);
            }
        }
        let pool = pools.current.as_mut().expect("a pool to hand out from");
        let count = want.min(POOL_SETS - pool.next);
        let first = pool.next;
        pool.next += count;
        pool.held += count;
        Ok((Arc::clone(&pool.sets), first, count))
    }

    /// Takes back what a command buffer took, once no work that names it is pending. A pool
    /// whose sets all came back starts again at its first: the one handed out from stays so,
    /// another is kept free, or destroyed where [`FREE_POOLS`] are.
    fn give_back(&self, core: &Core, taken: Vec<Taken>) {
        if taken.is_empty() {
            return;
        }
        let mut destroyed = Vec::new();
        {
            let mut pools = lock(&self.pools);
            let pools = &mut *pools;
            for Taken { sets, count } in taken {
                if let Some(pool) =
                    (pools.current.as_mut()).filter(|pool| Arc::ptr_eq(&pool.sets, &sets))
                {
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
                match pools.free.len() < FREE_POOLS {
                    true => pools.free.push(pool),
                    false => destroyed.push(pool.pool),
                }
            }
        }
        for pool in destroyed {
            // SAFETY: no pending work names the pool or its sets, and no list holds it; destroying
            // it frees them.
            unsafe { core.device.destroy_descriptor_pool(pool, None) };
            core.counters.fall(self.kind.gauge());
        }
    }

    /// At the device's teardown, once it is idle: destroys every pool.
    pub(crate) fn destroy(&mut self, device: &ash::Device, counters: &Counters) {
        let pools = self.pools.get_mut().unwrap_or_else(PoisonError::into_inner);
        let all = (pools.current.take().into_iter())
            .chain(pools.out.drain(..))
            .chain(pools.free.drain(..));
        for pool in all {
            // SAFETY: the device is idle, and no call reads the pool.
            unsafe { device.destroy_descriptor_pool(pool.pool, None) };
            counters.fall(self.kind.gauge());
        }
    }
}

/// A new pool of `kind`, its [`POOL_SETS`] sets allocated, none handed out.
///
/// Err: [`Error::Vulkan`] where the device makes none.
fn make(core: &Core, kind: Kind) -> Result<Pool, Error> {
    let (types, count, layout) = kind.of(core);
    let mut sizes = [vk::DescriptorPoolSize::default(); 2];
    for (size, &ty) in sizes.iter_mut().zip(types) {
        *size = vk::DescriptorPoolSize {
            ty,
            descriptor_count: POOL_SETS * count,
        };
    }
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(POOL_SETS)
        .pool_sizes(&sizes[..types.len()]);
    // SAFETY: the info is complete.
    let pool = unsafe { core.device.create_descriptor_pool(&info, None) }
        .map_err(Error::vulkan("vkCreateDescriptorPool"))?;
    let layouts = [layout; POOL_SETS as usize];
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

/// A command buffer's sets of one kind: what it took of each pool, in order, and the sets of its
/// last run it has not used, `next..end` of the last pool's.
#[derive(Default)]
pub(crate) struct Sets {
    taken: Vec<Taken>,
    next: u32,
    end: u32,
    /// The sets it took.
    count: u32,
}

impl Sets {
    /// The next set, with the bindings its last write left naming a buffer ([`Pooled::named`]):
    /// of its last run, or the first of a run taken now where it used that run's every set; the
    /// run as long as all it took before, at least 1 and at most [`RUN_SETS`].
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool.
    pub(crate) fn take(
        &mut self,
        core: &Core,
        pools: &SetPools,
    ) -> Result<(vk::DescriptorSet, &AtomicU64), Error> {
        if self.next == self.end {
            let want = self.count.clamp(1, RUN_SETS);
            let (sets, first, count) = pools.take(core, want)?;
            (self.next, self.end) = (first, first + count);
            self.count += count;
            match self.taken.last_mut() {
                Some(last) if Arc::ptr_eq(&last.sets, &sets) => last.count += count,
                _ => self.taken.push(Taken { sets, count }),
            }
        }
        let last = self.taken.last().expect("a run was taken");
        let pooled = &last.sets[self.next as usize];
        self.next += 1;
        Ok((pooled.set, &pooled.named))
    }

    /// As its command buffer retires, or drops uncommitted: gives every set back to `pools`, the
    /// device's pools it took them from.
    pub(crate) fn give_back(self, core: &Core, pools: &SetPools) {
        pools.give_back(core, self.taken);
    }
}

/// What a command buffer bound of set 0 in its current Vulkan command buffer: the set it wrote
/// last and its descriptors, and whether that Vulkan command buffer has it bound.
#[derive(Default)]
pub(crate) struct Held {
    set: Option<vk::DescriptorSet>,
    descriptors: Vec<Descriptor>,
    bound: bool,
}

impl Held {
    /// A new Vulkan command buffer of the same command buffer binds nothing yet.
    pub(crate) fn unbound(&mut self) {
        self.bound = false;
    }

    /// Binds a set whose first bindings hold `descriptors` into `command` at set 0 of the
    /// device's layout: the held set where its descriptors begin with them (bound again where
    /// `command` does not hold it), else the next of `sets`, written in one call, the bindings
    /// that name a buffer before the null ones, which end with a null at each binding the set's
    /// last write named a buffer at and this one does not write ([`Pooled::named`]): the set then
    /// names a buffer only where `descriptors` do. Whether a set was written.
    /// Where `same`, the held set begins with `descriptors`: they are those of the last bind.
    ///
    /// # Safety
    ///
    /// `command` is the current Vulkan command buffer of the command buffer whose sets `sets` are,
    /// recording; every buffer a descriptor names lives until that command buffer retires.
    pub(crate) unsafe fn bind(
        &mut self,
        core: &Core,
        (command, sets): (vk::CommandBuffer, &mut Sets),
        (descriptors, same): (&[Descriptor], bool),
    ) -> Result<bool, Error> {
        debug_assert!(
            !same || (self.set.is_some() && self.descriptors.starts_with(descriptors)),
            "the last bind's descriptors, which the held set begins with"
        );
        let held = self
            .set
            .filter(|_| same || self.descriptors.starts_with(descriptors));
        let (set, written) = match held {
            Some(_) if self.bound => return Ok(false),
            Some(set) => (set, false),
            None => {
                let (set, named) = sets.take(core, &core.buffer_sets)?;
                let mut infos =
                    [vk::DescriptorBufferInfo::default(); KERNEL_BUFFER_BINDINGS as usize];
                for (info, &(buffer, offset, range, _)) in infos.iter_mut().zip(descriptors) {
                    *info = vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range);
                }
                // One write for each run of places of one kind, each naming a buffer or each
                // null: a storage run at its places, a uniform run at theirs past the storage
                // bindings; a kernel has at most one binding a slot. The runs that name a buffer
                // go first, then the null ones: one driver miscounts occlusion samples after a
                // call that writes a null image element before one that names a view (the
                // runtime's README, Known gaps of textures), and set 0 keeps the same order.
                let null = |descriptor: &Descriptor| descriptor.0 == vk::Buffer::null();
                let mut writes =
                    [vk::WriteDescriptorSet::default(); KERNEL_BUFFER_BINDINGS as usize];
                let mut count = 0;
                // The bindings this write writes, and of them those it names a buffer at.
                let (mut writing, mut naming) = (0, 0);
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                let mut recorded = Vec::new();
                for nulls in [false, true] {
                    let mut at = 0;
                    while at < descriptors.len() {
                        let (uniform, first) = (descriptors[at].3, null(&descriptors[at]));
                        let run = (descriptors[at..].iter())
                            .take_while(|&descriptor| {
                                descriptor.3 == uniform && null(descriptor) == first
                            })
                            .count();
                        if first == nulls {
                            let (binding, ty) = match uniform {
                                true => (
                                    at as u32 + KERNEL_BUFFER_BINDINGS,
                                    vk::DescriptorType::UNIFORM_BUFFER,
                                ),
                                false => (at as u32, vk::DescriptorType::STORAGE_BUFFER),
                            };
                            writes[count] = vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(binding)
                                .descriptor_type(ty)
                                .buffer_info(&infos[at..at + run]);
                            count += 1;
                            writing |= bindings(binding, run as u32);
                            if !first {
                                naming |= bindings(binding, run as u32);
                            }
                            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                            for (k, descriptor) in descriptors[at..at + run].iter().enumerate() {
                                recorded.push((binding + k as u32, uniform, null(descriptor)));
                            }
                        }
                        at += run;
                    }
                }
                // The bindings the set's last write, an earlier command buffer's, named a buffer at
                // and this one does not write: buffers this command buffer does not keep, which
                // Vulkan counts as used by it once it binds the set, as set 0's bindings are not
                // partially bound, so their destruction before it retires would leave it invalid
                // (section 6.1). Each gets a null after this write's own null runs, one run for
                // each run of them of one type, in a call that also holds this write's runs: at
                // most one run a binding in all.
                let mut stale = named.load(Relaxed) & !writing;
                named.store(naming, Relaxed);
                let mut nulled;
                let writes = match stale {
                    0 => &writes[..count],
                    _ => {
                        nulled = [vk::WriteDescriptorSet::default();
                            2 * KERNEL_BUFFER_BINDINGS as usize];
                        nulled[..count].copy_from_slice(&writes[..count]);
                        while stale != 0 {
                            let binding = stale.trailing_zeros();
                            let (uniform, end) = match binding < KERNEL_BUFFER_BINDINGS {
                                true => (false, KERNEL_BUFFER_BINDINGS),
                                false => (true, 2 * KERNEL_BUFFER_BINDINGS),
                            };
                            let run = (stale >> binding).trailing_ones().min(end - binding);
                            let ty = match uniform {
                                true => vk::DescriptorType::UNIFORM_BUFFER,
                                false => vk::DescriptorType::STORAGE_BUFFER,
                            };
                            nulled[count] = vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(binding)
                                .descriptor_type(ty)
                                .buffer_info(&NULLS[..run as usize]);
                            count += 1;
                            stale &= !bindings(binding, run);
                            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                            recorded.extend((binding..binding + run).map(|at| (at, uniform, true)));
                        }
                        &nulled[..count]
                    }
                };
                #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                lock(&core.buffer_sets.calls).push((set, recorded));
                // SAFETY: the set is the command buffer's, which no pending work names: its pool
                // came back from a retired command buffer or is new.
                unsafe { core.device.update_descriptor_sets(writes, &[]) };
                self.set = Some(set);
                self.descriptors.clear();
                self.descriptors.extend_from_slice(descriptors);
                (set, true)
            }
        };
        // SAFETY: by the caller; the set is of set 0's layout, the device layout's.
        unsafe {
            core.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                core.layout,
                0,
                &[set],
                &[],
            );
        }
        self.bound = true;
        Ok(written)
    }
}

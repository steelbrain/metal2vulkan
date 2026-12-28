//! Imports: blocks over memory the consumer brings, the memory of Metal's no-copy buffers
//! (`newBufferWithBytesNoCopy:length:options:deallocator:`). A dma-buf by its fd
//! (`Device::import_dma_buf`, on Unix), several dma-bufs behind one buffer
//! (`Device::import_dma_bufs`, on Unix) or host memory by its address
//! ([`Device::import_host_memory`]), each into the memory type its own rule takes from the
//! handle's query, and each a block the consumer places buffers in as it places them in a block
//! it took.
//!
//! The two rules differ. A dma-buf's rule reads the first type its fd's query offers as the
//! driver's word for where such an import lives: a mappable, coherent view of the memory, which it
//! takes where the buffer lists it and it is host-visible and host-coherent; or the device's own
//! memory, where it is device-local, and then the rule takes the first type offered that the buffer
//! lists and that is device-local, host-visible and host-coherent, in that first type's own heap. A
//! dma-buf of a device's own memory, whose query offers device-local types the host does not map
//! and no other but one with no property flag, is imported into the first of them: the one import
//! that is Private ([`Imports::class`]), which another API writes (a video decoder's driver) and
//! each submission that uses it hands over (`crate::handed`). Anything else is refused. It makes
//! one choice from the query and one import, and never tries a type after another: on NVIDIA's
//! Linux driver (620.70.06) one failed dma-buf import into a later type broke every later
//! allocation of that type, the Shared type among them, so the rule attempts nothing it is not sure
//! of. That driver's query offers first a type with no property flag, neither a coherent view nor
//! device memory, which the rule never takes: an import into it took at 64 KiB and failed at 4 KiB,
//! `vkAllocateMemory` answering out of device memory, on the RTX 5080 Laptop (615.71.09), and took
//! at both on the RTX 2080 (620.85.02), and no query tells the lengths it takes from those it
//! fails. And it is imported, but for a dma-buf of a device's own memory, only on a device whose
//! Shared type is host-coherent (one that holds no `crate::coherence::Coherence`), and refused
//! elsewhere ([`Limit::ImportCoherence`]). The consumer writes the pages through its own cached
//! mapping, which no Vulkan flush reaches; a type's `HOST_COHERENT` speaks only for the mappings
//! Vulkan makes, and no Vulkan query says whether the driver's GPU mapping of a dma-buf from
//! another driver sees the host's caches. So the Shared type's flag is a proxy, and the refusal
//! errs to the safe side: where it refuses, a pointer import of the same pages is coherent by its
//! type's flag. On one device it refuses, a Meteor Lake GPU under Mesa's Intel driver and the i915
//! kernel driver, the kernel driver maps such a dma-buf with no cache coherency, and its pointer
//! import (userptr) snoops. Host memory is imported into the first type the pointer's query offers
//! that is host-visible and host-coherent, on every device.

use crate::block::Block;
#[cfg(unix)]
use crate::counters::Metric;
#[cfg(unix)]
use crate::device::lock;
use crate::device::{Core, Device};
#[cfg(unix)]
use crate::error::{BlockMoveRefused, Refusal, Unreplayable};
use crate::error::{Error, Limit};
use crate::floor;
#[cfg(unix)]
use crate::memory::BlockId;
use crate::memory::{self, Mapping, Own, Release};
use ash::vk;
#[cfg(unix)]
use std::collections::HashMap;
use std::ptr::NonNull;
#[cfg(unix)]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
#[cfg(unix)]
use std::sync::{OnceLock, Weak};

/// No Metal counterpart: the handle an import takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImportHandle {
    /// A Linux dma-buf by its fd (`Device::import_dma_buf`, on Unix).
    DmaBuf,
    /// Several Linux dma-bufs by their fds, behind one buffer (`Device::import_dma_bufs`, on
    /// Unix).
    DmaBufs,
    /// Host memory by its address ([`Device::import_host_memory`]).
    HostMemory,
    /// A Direct3D 11 texture by its NT handle (`D3d11Plane`, of `Device::import_d3d11_surface`,
    /// on Windows).
    D3d11Texture,
}

impl ImportHandle {
    fn vk(self) -> vk::ExternalMemoryHandleTypeFlags {
        match self {
            ImportHandle::DmaBuf | ImportHandle::DmaBufs => {
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT
            }
            ImportHandle::HostMemory => vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
            ImportHandle::D3d11Texture => vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE,
        }
    }
}

/// What the device imports, read once as it is made.
pub(crate) struct Imports {
    /// `VK_EXT_external_memory_host` and the device's `minImportedHostPointerAlignment`, where
    /// the extension is enabled and the device's buffers import host memory.
    pub(crate) host: Option<(ash::ext::external_memory_host::Device, u64)>,
    /// `VK_KHR_external_memory_fd`, where it and `VK_EXT_external_memory_dma_buf` are enabled and
    /// the device's buffers import a dma-buf.
    #[cfg(unix)]
    pub(crate) dma_buf: Option<ash::khr::external_memory_fd::Device>,
    /// The import over several dma-bufs' sparse binding, where the device was made with it
    /// ([`binds_dma_bufs`]) and its granule holds ([`Sparse::new`]).
    #[cfg(unix)]
    pub(crate) sparse: Option<Sparse>,
    /// The live blocks of dma-bufs by number, each until its last handle and its last user are gone,
    /// for [`Device::move_blocks`]: [`Core::claims`] knows a block no longer than its handle lives.
    #[cfg(unix)]
    blocks: std::sync::Mutex<HashMap<BlockId, Weak<memory::Block>>>,
    /// The host-visible and host-coherent memory types, one bit each.
    pub(crate) coherent: u32,
    /// What the dma-buf rule reads of the device's memory types ([`dma_buf_type`]).
    #[cfg(unix)]
    pub(crate) dma_buf_types: DmaBufTypes,
}

/// What the dma-buf rule reads of the device's memory types ([`dma_buf_type`]).
#[cfg(unix)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DmaBufTypes {
    /// The host-visible and host-coherent types, one bit each.
    pub(crate) coherent: u32,
    /// The device-local types, one bit each.
    pub(crate) device_local: u32,
    /// The device-local types no host mapping reaches, one bit each.
    pub(crate) unmapped: u32,
    /// The types with no property flag, one bit each.
    pub(crate) bare: u32,
    /// For each type, the types of its heap, one bit each; 0 past the device's types.
    pub(crate) heaps: [u32; vk::MAX_MEMORY_TYPES],
}

#[cfg(unix)]
impl DmaBufTypes {
    /// Of the device's memory `types`.
    pub(crate) fn of(types: &[vk::MemoryType]) -> DmaBufTypes {
        let with = |flags: vk::MemoryPropertyFlags| {
            memory::types_where(types, |kind| kind.property_flags.contains(flags))
        };
        let heaps = std::array::from_fn(|index| {
            types.get(index).map_or(0, |kind| {
                memory::types_where(types, |other| other.heap_index == kind.heap_index)
            })
        });
        DmaBufTypes {
            coherent: with(COHERENT),
            device_local: with(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            unmapped: with(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                & !with(vk::MemoryPropertyFlags::HOST_VISIBLE),
            bare: memory::types_where(types, |kind| kind.property_flags.is_empty()),
            heaps,
        }
    }
}

impl Imports {
    /// What `device`, made from `physical` with `extensions` enabled, imports.
    ///
    /// # Safety
    ///
    /// `physical` is `instance`'s, of Vulkan 1.3, and `device` was made from it.
    pub(crate) unsafe fn new(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &ash::Device,
        extensions: &[&std::ffi::CStr],
        memory: &vk::PhysicalDeviceMemoryProperties,
    ) -> Imports {
        let enabled = |name: &std::ffi::CStr| extensions.contains(&name);
        let importable = |handle: ImportHandle| {
            let info = vk::PhysicalDeviceExternalBufferInfo::default()
                .usage(floor::BUFFER_USAGE)
                .handle_type(handle.vk());
            let mut properties = vk::ExternalBufferProperties::default();
            // SAFETY: the caller's.
            unsafe {
                instance.get_physical_device_external_buffer_properties(
                    physical,
                    &info,
                    &mut properties,
                )
            };
            (properties.external_memory_properties)
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        };
        let host = (enabled(ash::ext::external_memory_host::NAME)
            && importable(ImportHandle::HostMemory))
        .then(|| {
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
            // SAFETY: the caller's; the extension is enabled, so its structure is defined.
            unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
            let alignment = host.min_imported_host_pointer_alignment;
            (
                ash::ext::external_memory_host::Device::new(instance, device),
                alignment,
            )
        });
        #[cfg(unix)]
        let dma_buf = (enabled(ash::khr::external_memory_fd::NAME)
            && enabled(ash::ext::external_memory_dma_buf::NAME)
            && importable(ImportHandle::DmaBuf))
        .then(|| ash::khr::external_memory_fd::Device::new(instance, device));
        let coherent = memory::types_where(memory.memory_types_as_slice(), |kind| {
            kind.property_flags.contains(COHERENT)
        });
        #[cfg(unix)]
        let mut dma_buf_types = DmaBufTypes::of(memory.memory_types_as_slice());
        // Memory of a device alone is handed over with its owner (`crate::handed`), which takes the
        // foreign queue family.
        #[cfg(unix)]
        if !enabled(ash::ext::queue_family_foreign::NAME) {
            dma_buf_types.unmapped = 0;
        }
        Imports {
            host,
            #[cfg(unix)]
            dma_buf,
            #[cfg(unix)]
            sparse: None,
            #[cfg(unix)]
            blocks: std::sync::Mutex::default(),
            coherent,
            #[cfg(unix)]
            dma_buf_types,
        }
    }

    /// The imports with the sparse binding of dma-bufs, where the device was made with it (`binds`,
    /// [`binds_dma_bufs`]'s answer) and its granule holds ([`Sparse::new`]), its buffers made for
    /// capture and replay where that answer says so and their granule holds too; `space` is its
    /// `sparseAddressSpaceSize`.
    #[cfg(unix)]
    pub(crate) fn with_sparse(
        self,
        device: &ash::Device,
        space: u64,
        binds: Option<bool>,
    ) -> Imports {
        let made = |replays: bool| {
            let of = |replays| Sparse::new(device, self.coherent, space, replays);
            (replays.then(|| of(true)).flatten()).or_else(|| of(false))
        };
        let sparse = (binds.filter(|_| self.dma_buf.is_some())).and_then(made);
        Imports { sparse, ..self }
    }

    /// The class of an import's block of the memory type `index`: Private where it is a dma-buf's
    /// in memory of a device alone ([`dma_buf_type`]), and Shared, as Metal's no-copy buffers are,
    /// in every type the host maps.
    pub(crate) fn class(&self, index: u32) -> crate::MemoryClass {
        #[cfg(unix)]
        if self.dma_buf_types.unmapped >> index & 1 == 1 {
            return crate::MemoryClass::Private;
        }
        #[cfg(not(unix))]
        let _ = index;
        crate::MemoryClass::Shared
    }

    /// The live block of dma-bufs of the number `id`.
    #[cfg(unix)]
    fn block(&self, id: BlockId) -> Option<Arc<memory::Block>> {
        lock(&self.blocks).get(&id).and_then(Weak::upgrade)
    }

    /// As the block `id` goes.
    #[cfg(unix)]
    pub(crate) fn forget(&self, id: BlockId) {
        lock(&self.blocks).remove(&id);
    }

    /// At the device's teardown, once it is idle and every import is freed: the binds' timeline.
    #[cfg(unix)]
    pub(crate) fn destroy(&self, device: &ash::Device) {
        if let Some(&timeline) = self
            .sparse
            .as_ref()
            .and_then(|sparse| sparse.timeline.get())
        {
            // SAFETY: the device is idle, and no wait or signal names the timeline.
            unsafe { device.destroy_semaphore(timeline, None) };
        }
    }
}

/// Whether device creation enables `sparseBinding` for imports over several dma-bufs
/// (`Device::import_dma_bufs`, on Unix): the device reports the feature and the runtime's queue
/// family binds sparse memory (`sparse`), `VK_KHR_external_memory_fd` and
/// `VK_EXT_external_memory_dma_buf` are in `extensions`, and a sparse buffer of the floor's usage imports a dma-buf with no
/// dedicated allocation (`vkGetPhysicalDeviceExternalBufferProperties`, as the Vulkan rules for a
/// sparse bind of imported memory name the handle in the buffer,
/// `VUID-VkSparseMemoryBind-memory-02731`): `Some`, and whether, on a device made with capture and
/// replay (`replays`), such a buffer made with
/// `VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` too imports one, so that an import's
/// address can be taken again (`Device::import_dma_bufs_replayed`). The query answers for the
/// flags: Mesa's Intel driver (26.2.6) imports a dma-buf for no buffer with either.
/// Elsewhere the feature stays as the floor and the consumer leave it, and the import refuses.
/// The feature changes nothing else: only a buffer made with `VK_BUFFER_CREATE_SPARSE_BINDING_BIT`
/// binds sparse, and only this import makes one.
///
/// # Safety
///
/// `physical` is `instance`'s, of Vulkan 1.3.
pub(crate) unsafe fn binds_dma_bufs(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    sparse: bool,
    extensions: &[&std::ffi::CStr],
    replays: bool,
) -> Option<bool> {
    let enabled = |name: &std::ffi::CStr| extensions.contains(&name);
    if !enabled(ash::khr::external_memory_fd::NAME)
        || !enabled(ash::ext::external_memory_dma_buf::NAME)
        || !sparse
    {
        return None;
    }
    let imported = |flags: vk::BufferCreateFlags| {
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .flags(flags)
            .usage(floor::BUFFER_USAGE)
            .handle_type(ImportHandle::DmaBufs.vk());
        let mut properties = vk::ExternalBufferProperties::default();
        // SAFETY: the caller's.
        unsafe {
            instance.get_physical_device_external_buffer_properties(
                physical,
                &info,
                &mut properties,
            )
        };
        let offered = properties
            .external_memory_properties
            .external_memory_features;
        offered.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            && !offered.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
    };
    imported(sparse_flags(false)).then(|| replays && imported(sparse_flags(true)))
}

/// The flags of a sparse buffer dma-bufs are bound into, made for capture and replay where
/// `replays` holds.
pub(crate) fn sparse_flags(replays: bool) -> vk::BufferCreateFlags {
    match replays {
        true => {
            vk::BufferCreateFlags::SPARSE_BINDING
                | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
        }
        false => vk::BufferCreateFlags::SPARSE_BINDING,
    }
}

/// The sparse binding of dma-bufs' imports: of several behind one buffer
/// ([`Device::import_dma_bufs`]), and, where the device replays an import's address
/// ([`Sparse::replays`]), of one ([`Device::import_dma_buf`]). Vulkan takes no opaque capture
/// address for imported memory (`VUID-VkMemoryAllocateInfo-opaqueCaptureAddress-03333`), and takes
/// one for a buffer: a sparse buffer's address is its own, whatever is bound into it.
///
/// One `vkQueueBindSparse` on the runtime's queue binds each such buffer to its imports, under
/// the queue's lock, and signals the next value of the binds' timeline; nothing waits for it
/// there. Vulkan orders no sparse bind against command buffers, "even within a single queue",
/// and a semaphore wait's second scope is every command of its batch "and all commands that occur
/// later in submission order", so the next submission waits for that value once ([`Sparse::owed`]),
/// and every later one is ordered after it. A block given back waits in the block-maker thread's
/// queue until the timeline reads the value ([`Sparse::reached`]) before the buffer goes, for a
/// block no command buffer used; the thread waits for nothing meanwhile.
///
/// A block moves to another import by a second bind of its buffer ([`Device::move_blocks`]), made
/// only while no submission is in flight ([`When::Idle`]): Vulkan has the application order a
/// change of a binding against the accesses through it, and a shader may reach any block by its
/// address, so every submission counts. The queue's lock is held from that check to the bind's
/// return, so a commit meanwhile submits after the bind, and waits for it as above.
#[cfg(unix)]
pub(crate) struct Sparse {
    /// What a chunk's length is a multiple of ([`Device::dma_buf_granule`]).
    pub(crate) granule: u64,
    /// Its buffers are made for capture and replay, so an import's address can be taken again
    /// ([`Device::dma_buf_replay_granule`]).
    pub(crate) replays: bool,
    /// The device's `sparseAddressSpaceSize`.
    space: u64,
    /// The bytes the live sparse buffers' memory requirements name, against `space`
    /// (`VUID-vkCreateBuffer-flags-00911`).
    live: AtomicU64,
    /// The binds' timeline, made at the first bind.
    timeline: OnceLock<vk::Semaphore>,
    /// The value the last bind signalled. Read and written under the runtime queue's lock.
    last: AtomicU64,
    /// The value of a bind no submission has waited for yet, 0 where none. Written under the
    /// runtime queue's lock, by a bind, and taken under it by the next submission.
    owed: AtomicU64,
    /// Held while blocks move ([`Device::move_blocks`]), so what a block's buffer is bound to and
    /// what the block holds beneath it change in one order.
    moving: std::sync::Mutex<()>,
    /// For the device tests: what every read of a bind answers while a hold stands, [`PENDING`]
    /// or [`LOST`], else 0, the driver's own answer ([`hold_binds`](Self::hold_binds),
    /// [`reached`](Self::reached)).
    #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
    held: std::sync::atomic::AtomicU8,
    /// For the device tests: while set, a timeline semaphore that every bind waits for at 1,
    /// which only the host signals, so the bind stays pending in the driver
    /// ([`gate_binds`](Self::gate_binds)).
    #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
    gate: std::sync::Mutex<Option<vk::Semaphore>>,
}

/// When [`Sparse::bind`] binds.
#[cfg(unix)]
#[derive(Clone, Copy)]
enum When {
    /// At once: nothing uses the buffers yet.
    New,
    /// Only where every submission made has completed ([`crate::complete::Done::all_reached`]).
    Idle,
}

/// For the device tests: a held bind reads as one not yet complete ([`Sparse::hold_binds`]).
#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
const PENDING: u8 = 1;

/// For the device tests: a held bind's read answers `VK_ERROR_DEVICE_LOST`, as a lost device's
/// driver may answer it ([`BindsHeld::lost`]).
#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
const LOST: u8 = 2;

#[cfg(unix)]
impl Sparse {
    /// The sparse binding on a device made with it, where its granule holds: a sparse buffer of
    /// the floor's usage for dma-bufs takes every host-visible and host-coherent type a plain one
    /// takes, so wherever the dma-buf rule takes a type for one import of an fd it takes the same
    /// type for a chunk of this one. Its granule is that buffer's alignment, in which Vulkan binds
    /// a sparse buffer's memory (`VUID-VkSparseMemoryBind-resourceOffset-09491`), rounded up to
    /// the host's page. `None` elsewhere. Its buffers are made for capture and replay where
    /// `replays` holds.
    fn new(device: &ash::Device, coherent: u32, space: u64, replays: bool) -> Option<Sparse> {
        // SAFETY: `sysconf` reads a constant of the host.
        let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
        let handle = ImportHandle::DmaBufs.vk();
        let of = |flags| memory::external_requirements(device, memory::GRANULE, handle, flags);
        let plain = of(vk::BufferCreateFlags::empty());
        let sparse = of(sparse_flags(replays));
        Some(Sparse {
            granule: granule(&plain, &sparse, coherent, page)?,
            replays,
            space,
            live: AtomicU64::new(0),
            timeline: OnceLock::new(),
            last: AtomicU64::new(0),
            owed: AtomicU64::new(0),
            moving: std::sync::Mutex::new(()),
            #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
            held: std::sync::atomic::AtomicU8::new(0),
            #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
            gate: std::sync::Mutex::new(None),
        })
    }

    /// For the device tests: every bind reads as one not yet complete until the hold drops, in
    /// the test's panic too.
    #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn hold_binds(&self) -> BindsHeld<'_> {
        let was = self.held.swap(PENDING, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(was, 0, "the binds are held already");
        BindsHeld(self)
    }

    /// For the device tests: every bind made while the gate lives waits in the driver for a
    /// timeline semaphore of `device` that only the host signals ([`BindsGated::open`]), and
    /// reads as the driver answers it.
    #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn gate_binds<'a>(&'a self, device: &'a ash::Device) -> BindsGated<'a> {
        let semaphore = crate::complete::timeline(device).expect("the gate's timeline semaphore");
        let was = lock(&self.gate).replace(semaphore);
        assert!(was.is_none(), "the binds are gated already");
        BindsGated {
            sparse: self,
            device,
            semaphore,
            opened: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// For the device tests: waits on the host, as the driver answers, until every bind made so
    /// far completed, whatever a hold makes [`reached`](Self::reached) read.
    #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn await_binds(&self, device: &ash::Device) {
        let Some(&timeline) = self.timeline.get() else {
            return;
        };
        let (semaphores, values) = ([timeline], [self.last.load(Relaxed)]);
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the timeline is the device's, live while the core is.
        unsafe { device.wait_semaphores(&wait, u64::MAX) }.expect("the binds' completion");
    }

    /// The memory requirements of a sparse buffer of `len` bytes for dma-bufs, with the bytes of
    /// the sparse address space they name taken for it. Err: [`Limit::SparseAddressSpace`].
    fn reserve(&self, device: &ash::Device, len: u64) -> Result<Reserved<'_>, Limit> {
        let handle = ImportHandle::DmaBufs.vk();
        let needs = memory::external_requirements(device, len, handle, sparse_flags(self.replays));
        let len = needs.size;
        (self.live)
            .try_update(Relaxed, Relaxed, |live| {
                live.checked_add(len).filter(|&total| total <= self.space)
            })
            .map(|_| Reserved {
                sparse: self,
                needs,
            })
            .map_err(|live| Limit::SparseAddressSpace {
                len,
                live,
                max: self.space,
            })
    }

    /// Gives back `len` bytes of the sparse address space, once their buffer is destroyed.
    pub(crate) fn unreserve(&self, len: u64) {
        self.live.fetch_sub(len, Relaxed);
    }

    /// Binds each buffer's `binds` into it by one `vkQueueBindSparse` on the runtime's queue, under
    /// its lock, signalling the timeline's next value, which it returns and which the next
    /// submission waits for; `None`, with nothing bound, where `when` does not hold. Counted in
    /// [`Metrics::sparse_binds`](crate::Metrics::sparse_binds).
    ///
    /// Err: [`Error::Vulkan`] where the timeline cannot be made or the bind fails, or, for
    /// [`When::Idle`], where the wait for the work submitted does.
    ///
    /// # Safety
    ///
    /// Each buffer is a sparse buffer of `core`'s device that nothing uses, or, with
    /// [`When::Idle`], that nothing but the runtime's submissions uses, and each bind lies in it
    /// and in its memory, at its alignment, in a type it takes.
    unsafe fn bind(
        &self,
        core: &Core,
        buffers: &[(vk::Buffer, &[vk::SparseMemoryBind])],
        when: When,
    ) -> Result<Option<u64>, Error> {
        let buffer_binds: Vec<_> = (buffers.iter())
            .map(|&(buffer, binds)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(buffer)
                    .binds(binds)
            })
            .collect();
        let queue = lock(&core.queue);
        if matches!(when, When::Idle) && !core.done.all_reached(core)? {
            return Ok(None);
        }
        let timeline = match self.timeline.get() {
            Some(&timeline) => timeline,
            None => {
                let made = crate::complete::timeline(&core.device)?;
                // Under the queue's lock, so no other bind set it first.
                *self.timeline.get_or_init(|| made)
            }
        };
        let value = self.last.load(Relaxed) + 1;
        let signals = [timeline];
        let values = [value];
        let mut timeline_info =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
        let info = vk::BindSparseInfo::default()
            .buffer_binds(&buffer_binds)
            .signal_semaphores(&signals);
        // For the device tests: a gated bind waits in the driver for the host's signal.
        #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
        let gated = lock(&self.gate).map(|gate| [gate]);
        #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
        let info = match &gated {
            Some(gated) => {
                timeline_info = timeline_info.wait_semaphore_values(&[1]);
                info.wait_semaphores(gated)
            }
            None => info,
        };
        let info = info.push_next(&mut timeline_info);
        core.counters.count(Metric::SparseBinds);
        // SAFETY: the caller's for the buffers and the binds; the queue's family binds sparse
        // memory ([`binds_dma_bufs`]) and the queue is held; the value is above every value the
        // timeline was given, all of them signalled under this lock.
        unsafe {
            core.device
                .queue_bind_sparse(*queue, &[info], vk::Fence::null())
        }
        .map_err(Error::vulkan("vkQueueBindSparse"))?;
        self.last.store(value, Relaxed);
        self.owed.store(value, Relaxed);
        drop(queue);
        Ok(Some(value))
    }

    /// The timeline and the value of a bind no submission has waited for yet, which the calling
    /// submission now waits for: taken, so only the next one waits. Called under the runtime
    /// queue's lock by the submission that is about to be made.
    pub(crate) fn owed(&self) -> Option<(vk::Semaphore, u64)> {
        let value = self.owed.load(Relaxed);
        if value == 0 {
            return None;
        }
        self.owed.store(0, Relaxed);
        self.timeline.get().map(|&timeline| (timeline, value))
    }

    /// Whether the bind that signals `value` completed, read on the host with
    /// `vkGetSemaphoreCounterValue`, which does not wait: its buffer is destroyed, and its
    /// memory freed, only once it did (`VUID-vkDestroyBuffer-buffer-00922`,
    /// `VUID-vkFreeMemory-memory-00677`). True where the counter reaches `value`, as it does once
    /// a submission waited for it and retired, as each that used the buffer did, and where the
    /// read itself answers `VK_ERROR_DEVICE_LOST`: the driver's own answer, after which nothing is
    /// pending (Lost Device: "a return value of VK_ERROR_DEVICE_LOST is equivalent to
    /// VK_SUCCESS"). A loss the runtime only learned of (a submission's failure for want of
    /// memory, the consumer's report) says nothing of the bind: the driver may still be running
    /// it. So a counter below `value`, or a read that fails for want of memory or with
    /// `VK_ERROR_UNKNOWN`, is false whatever loss the runtime has met, and the block-maker thread
    /// reads again (`memory::BIND_POLL_NANOS`), so no buffer whose bind may still be pending is
    /// destroyed. Its reads end at the device's teardown, whose idle wait the driver answers.
    pub(crate) fn reached(&self, core: &Core, value: u64) -> bool {
        let Some(&timeline) = self.timeline.get() else {
            return true;
        };
        // SAFETY: the timeline is live: it goes at the device's teardown, after every import.
        let read = unsafe { core.device.get_semaphore_counter_value(timeline) };
        // For the device tests: a bind held reads as one not yet complete, or as the lost
        // device's driver may answer it.
        #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
        let read = match self.held.load(std::sync::atomic::Ordering::SeqCst) {
            PENDING => read.map(|_| 0),
            LOST => Err(vk::Result::ERROR_DEVICE_LOST),
            _ => read,
        };
        match read {
            Ok(counter) if counter >= value => true,
            Err(vk::Result::ERROR_DEVICE_LOST) => true,
            Ok(_) | Err(_) => false,
        }
    }
}

/// The bytes of the sparse address space taken for a buffer not yet a block's
/// ([`Sparse::reserve`]), with its memory requirements: given back as this drops, unless the
/// block took them ([`kept`](Self::kept)).
#[cfg(unix)]
struct Reserved<'a> {
    sparse: &'a Sparse,
    needs: vk::MemoryRequirements,
}

#[cfg(unix)]
impl Reserved<'_> {
    /// The bytes, which the block gives back with its buffer (`memory::free_own`).
    fn kept(self) -> u64 {
        let bytes = self.needs.size;
        std::mem::forget(self);
        bytes
    }
}

#[cfg(unix)]
impl Drop for Reserved<'_> {
    fn drop(&mut self) {
        self.sparse.unreserve(self.needs.size);
    }
}

/// For the device tests: the binds of a device's sparse binding held as pending
/// ([`Sparse::hold_binds`]) until this drops.
#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) struct BindsHeld<'a>(&'a Sparse);

#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
impl BindsHeld<'_> {
    /// From now until the hold drops, every read of a bind answers `VK_ERROR_DEVICE_LOST`, as a
    /// lost device's driver may answer it.
    pub(crate) fn lost(&self) {
        (self.0.held).store(LOST, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
impl Drop for BindsHeld<'_> {
    fn drop(&mut self) {
        (self.0.held).store(0, std::sync::atomic::Ordering::SeqCst);
    }
}

/// For the device tests: the binds of a device's sparse binding made while this lives wait in the
/// driver for its timeline semaphore ([`Sparse::gate_binds`]). Dropped, it opens the gate where
/// the test did not, waits for every bind, and destroys the semaphore, so a failed check leaves
/// no bind waiting forever.
#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) struct BindsGated<'a> {
    sparse: &'a Sparse,
    device: &'a ash::Device,
    semaphore: vk::Semaphore,
    opened: std::sync::atomic::AtomicBool,
}

#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
impl BindsGated<'_> {
    /// The host signals the gate to 1: the binds waiting for it go. A second call changes
    /// nothing.
    pub(crate) fn open(&self) {
        if self.opened.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let signal = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(1);
        // SAFETY: the semaphore is the device's timeline semaphore at 0, which only this
        // signals.
        unsafe { self.device.signal_semaphore(&signal) }.expect("the gate's host signal");
    }
}

#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
impl Drop for BindsGated<'_> {
    fn drop(&mut self) {
        *lock(&self.sparse.gate) = None;
        self.open();
        self.sparse.await_binds(self.device);
        // SAFETY: every bind that waited for it completed, and no later bind names it.
        unsafe { self.device.destroy_semaphore(self.semaphore, None) };
    }
}

/// The granule of imports over several dma-bufs, from the memory requirements of a `plain` and a
/// `sparse` buffer for dma-bufs, the `coherent` types and the host's `page`: the sparse buffer's
/// alignment rounded up to the page, where the sparse buffer lists every coherent type the plain
/// one lists; `None` elsewhere.
#[cfg(unix)]
pub(crate) fn granule(
    plain: &vk::MemoryRequirements,
    sparse: &vk::MemoryRequirements,
    coherent: u32,
    page: u64,
) -> Option<u64> {
    let alignment = sparse.alignment.max(1);
    let granule = (alignment.checked_next_multiple_of(page))
        .filter(|granule| granule.is_multiple_of(alignment))?;
    (plain.memory_type_bits & coherent & !sparse.memory_type_bits == 0).then_some(granule)
}

/// The flags both rules ask of an import's memory type.
const COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

/// The dma-buf rule, for an import of `handle`, on a device whose Shared type is host-coherent
/// (`shared_coherent`: the device holds no `crate::coherence::Coherence`), over the types the fd's
/// query `offered` and the buffer's requirements `listed`. The first type offered is either a
/// mappable, coherent view of the memory or the device's own memory: where it is listed,
/// host-visible and host-coherent, the rule takes it; where it is device-local, the rule takes the
/// first type offered that is listed, device-local, host-visible and host-coherent, in that first
/// type's own heap. Where every type offered is device-local and none is host-visible, the memory
/// is a device's own, and the rule takes the first, where it is listed, whatever the Shared type:
/// no host cache lies before it. A type with no property flag beside them counts for nothing:
/// NVIDIA's Linux driver (620.85.02) offers one first for every dma-buf, a device's own and the
/// host's. Anything else is refused. One choice from the query, then one
/// import: no type is tried after another, as on NVIDIA's Linux driver (620.70.06) one failed
/// dma-buf import into a later type broke every later allocation of that type. Err:
/// [`Limit::ImportCoherence`] on a device whose Shared type is not host-coherent, whatever else is
/// offered; [`Limit::ImportType`] where the rule takes no type.
#[cfg(unix)]
pub(crate) fn dma_buf_type(
    handle: ImportHandle,
    shared_coherent: bool,
    offered: u32,
    listed: u32,
    types: &DmaBufTypes,
) -> Result<u32, Limit> {
    // Memory of a device alone, which the query offers in no other kind of type but one without a
    // flag, which tells nothing.
    let told = offered & !types.bare;
    let own = told.trailing_zeros();
    if told != 0 && told & !types.unmapped == 0 && listed & (1 << own) != 0 {
        return Ok(own);
    }
    if !shared_coherent {
        return Err(Limit::ImportCoherence { handle });
    }
    let refused = Limit::ImportType {
        handle,
        offered,
        listed,
    };
    let first = offered.trailing_zeros();
    let Some(&heap) = types.heaps.get(first as usize) else {
        return Err(refused);
    };
    let lead = 1 << first;
    if listed & types.coherent & lead != 0 {
        return Ok(first);
    }
    if types.device_local & lead == 0 {
        return Err(refused);
    }
    let taken = offered & listed & types.coherent & types.device_local & heap;
    (taken != 0).then(|| taken.trailing_zeros()).ok_or(refused)
}

/// The host-memory rule: the first type the pointer's query `offered` that the buffer's
/// requirements `listed` and that is one of the `coherent` types.
pub(crate) fn host_type(offered: u32, listed: u32, coherent: u32) -> Option<u32> {
    let bits = offered & listed & coherent;
    (bits != 0).then(|| bits.trailing_zeros())
}

impl Device {
    /// `newBufferWithBytesNoCopy:length:options:deallocator:`'s memory, from a Linux dma-buf: a
    /// block over the dma-buf of `chunk`, its fd with the bytes imported of it, for the consumer to
    /// place buffers in ([`Device::new_buffer`]) as in a block it took. Shared, as Metal's no-copy
    /// buffers are: the host reaches the bytes through the consumer's own mappings of the pages, so
    /// the block's `contents` is `None`, and its zero mark is 0.
    ///
    /// The block is `length` bytes long, the memory's own length: the bytes the chunk holds past
    /// it are the consumer's padding, less than a granule ([`Device::dma_buf_granule`]; none on a
    /// device without one), and no buffer placed in the block reaches them.
    ///
    /// The block's address can be taken again on a later device
    /// ([`Device::import_dma_bufs_replayed`]) where [`Device::dma_buf_replay_granule`] is `Some`
    /// and the chunk's bytes are a multiple of it: its `VkBuffer` is then a sparse one, as
    /// [`Device::import_dma_bufs`]'s is, that the one import is bound into, by one
    /// `vkQueueBindSparse` the call does not wait for. An import of another length is as on a
    /// device that replays none, and [`Block::capture_info`] names the length as why
    /// ([`Unreplayable::ImportLength`]). Textures lie in place over either.
    ///
    /// A dma-buf of a device's own memory that the host does not map, as a video decoder's driver
    /// exports, is a block of [`MemoryClass::Private`](crate::MemoryClass::Private): its buffers
    /// and textures are Private, a zeroed buffer in it is filled by the GPU, and each submission
    /// that uses it acquires it from the exporter's queue family (`VK_QUEUE_FAMILY_FOREIGN_EXT`)
    /// and releases it after, as for a block the runtime exports ([`Device::new_exported_block`]).
    /// The runtime waits for no work of the other API, and reads no fence the dma-buf carries: the
    /// consumer commits command buffers that read a picture once the decoder has completed it, and
    /// calls [`Block::external_writes_done`] before; it has the decoder write again once the
    /// command buffers that read it have completed. The bytes are read as they lie, at the offset
    /// and pitch the consumer names: a picture its driver tiles or compresses is not one to import.
    ///
    /// It imports any other dma-buf only on a device whose Shared memory type is host-coherent,
    /// into the type the dma-buf rule takes from the fd's query (`vkGetMemoryFdPropertiesKHR`) and
    /// the buffer's memory requirements: the first type offered, where the requirements list it and
    /// it is host-visible and host-coherent; else, where that first type is device-local, the first
    /// type offered that the requirements list and that is device-local, host-visible and
    /// host-coherent, in the first type's heap. It returns the block with the index of that type.
    /// Every refusal comes before any allocation is attempted, with nothing imported.
    ///
    /// The call takes the fd, the consumer's own of the dma-buf (a dup of it, where the consumer
    /// keeps one). After `Ok` the driver owns it. After a refusal (`Limit`, [`Error::Quiesced`])
    /// or a failed query the runtime closes it: no driver was given it. After a failed import
    /// (`vkAllocateMemory`'s [`Error::Vulkan`]) the runtime closes it only where it still names the
    /// same file: Vulkan leaves it the caller's, but a driver may close it itself, and the number
    /// may name another file since. After a failure past the import (binding its buffer), the
    /// import is freed, and the fd with it. On a device that enables
    /// `VK_EXT_image_drm_format_modifier` and `VK_EXT_queue_family_foreign`, the block also keeps
    /// a duplicate of the fd while its import lives, from which a texture over a buffer in it that the
    /// device's linear image does not take makes its own import
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture)): one more open fd of the process for
    /// each such block, closed when the block's import is freed.
    /// Where the process has no fd to spare for it, the block keeps none, and such textures are
    /// the counted copy ([`OverCause::Allocations`](crate::OverCause::Allocations)).
    ///
    /// The block lives until its last handle and its last buffer, command buffer or upload are
    /// gone. The block-maker thread then frees its memory, which ends the import, and runs
    /// `release`, Metal's deallocator, once after that: at the next moment when no command buffer
    /// records and none committed is due to be submitted, as a driver may hold a submission made
    /// during the free, and at any time from a second after the block's last holder went (a handle,
    /// a buffer, or a command buffer that keeps it). `release` runs on the block-maker thread, in
    /// [`Device::free_given_back`], which frees it at once, and in [`Device::quiesce`] on the
    /// thread that calls it, or at the device's teardown on the thread that ends it. `release`
    /// makes no call into the runtime and drops no runtime handle. An allocation short of memory
    /// waits for frees, never for `release`, which may so wait for a lock that a thread inside
    /// [`Device::take_block`] holds. It waits for nothing that needs the block-maker thread, which
    /// does nothing else until it returns: another import's release, [`Device::quiesce`], the
    /// device's end, or the device's first commands, those after a replay
    /// ([`Device::take_block_replayed`]) included. On an `Err` it is dropped without running.
    /// [`BlockMappings::unmap`](crate::BlockMappings::unmap) never runs for an imported block. Each
    /// import is one `VkDeviceMemory` allocation and counts against the device's
    /// `maxMemoryAllocationCount`.
    ///
    /// Metal takes any page-aligned memory; here a device that offers the dma-buf only in a type
    /// the rule does not take refuses it, and so does a device whose Shared memory type is not
    /// host-coherent, whatever it offers: the consumer writes the pages through its own cached
    /// mapping, and no Vulkan query says whether the driver's mapping of the dma-buf sees the
    /// host's caches. The consumer chooses what comes next; a pointer import of the same pages
    /// ([`Device::import_host_memory`]) takes a host-coherent type by its flag.
    ///
    /// Err: [`Limit::NoImport`] where the device does not import a dma-buf;
    /// [`Limit::ImportCoherence`] where the device's Shared memory type is not host-coherent;
    /// [`Limit::ImportType`] where the rule takes no type;
    /// [`Limit::ImportAlignment`] for a chunk of 0 bytes or of fewer than
    /// the buffer's memory requirements; [`Refusal::ImportLength`] for a `length` of 0, past the
    /// chunk's, or a granule or more below it; [`Limit::BlockLen`] past the
    /// device's longest allocation or buffer;
    /// [`Limit::MemoryAllocations`];
    /// [`Error::Vulkan`] where the query, the buffer, the
    /// import or its bind fails (the fd is no dma-buf of the chunk's bytes or more, or the device
    /// is out of memory or lost); [`Error::Quiesced`].
    #[cfg(unix)]
    pub fn import_dma_buf(
        &self,
        chunk: (std::os::fd::OwnedFd, u64),
        length: u64,
        release: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(Block, u32), Error> {
        let core = self.core();
        let handle = ImportHandle::DmaBuf;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let len = chunk.1;
        check_len(core, handle, len)?;
        check_guest_length(core, handle, length, len)?;
        // A sparse buffer, whose address a later device can give again, where the device replays
        // one and the chunk's length binds into it; else why not.
        let reserved = match &core.imports.sparse {
            Some(sparse) if sparse.replays => match len.is_multiple_of(sparse.granule) {
                true => (sparse.reserve(&core.device, len)).map_err(|_| Unreplayable::AddressSpace),
                false => Err(Unreplayable::ImportLength),
            },
            _ => Err(Unreplayable::Imported),
        };
        let unreplayable = match reserved {
            Ok(reserved) => {
                return self.import_bound(handle, vec![chunk], length, reserved, None, release)
            }
            Err(cause) => cause,
        };
        let (fd, _) = chunk;
        let Some(fds) = &core.imports.dma_buf else {
            return Err(Error::Limit(Limit::NoImport { handle }));
        };
        let offered = fd_types(fds, &fd)?;
        let needs = memory::import_requirements(core, len, handle.vk());
        let shared_coherent = core.coherence.is_none();
        let listed = needs.memory_type_bits;
        let index = dma_buf_type(
            handle,
            shared_coherent,
            offered,
            listed,
            &core.imports.dma_buf_types,
        )
        .map_err(Error::Limit)?;
        check_size(handle, len, &needs)?;
        let duplicate = explicit_fd(core, &fd);
        let own = Own::Import {
            handle,
            memory_type: index,
            bytes: len,
            bound: Err(unreplayable),
        };
        let max = memory::make_room(core);
        // SAFETY: a type the dma-buf's query offered and its buffers can use.
        let import = || unsafe { import_fd(core, max, fd, (len, index), None) };
        // SAFETY: as above.
        let memory =
            unsafe { memory::import(core, (len, index), length, handle.vk(), None, own, import) }?;
        let block = memory::plain_block(core, memory, index, duplicate, release);
        Ok((claim_dma_bufs(core, block)?, index))
    }

    /// No Metal counterpart: what [`Device::import_dma_bufs`] cuts at. Each dma-buf's length,
    /// and so its offset in the block, is a multiple of it: the alignment in which the device binds
    /// a sparse buffer's memory, rounded up to the host's page (64 KiB on RADV of Mesa 26.2.6, 4
    /// KiB on lavapipe). `None` where the call refuses every import
    /// ([`Limit::NoImport`]): the device does not bind dma-bufs into a
    /// sparse buffer (Mesa's Intel driver, 26.2.6, imports no dma-buf for one), or its sparse
    /// buffer does not take every type a plain one takes.
    #[cfg(unix)]
    pub fn dma_buf_granule(&self) -> Option<u64> {
        (self.core().imports.sparse.as_ref()).map(|sparse| sparse.granule)
    }

    /// No Metal counterpart: what the bytes of an import of dma-bufs are a multiple of where its
    /// address can be taken again on a later device ([`Block::capture_info`],
    /// [`Device::import_dma_bufs_replayed`]): [`Device::dma_buf_granule`], on a device with capture
    /// and replay ([`Device::buffer_device_address_capture_replay`]) whose sparse buffers for
    /// dma-bufs take its flag too. `None` where no import's address is taken again: without
    /// either, or on a device that binds no dma-bufs into a sparse buffer. A consumer asks it
    /// before it makes its dma-bufs: [`Device::import_dma_bufs`] takes multiples alone, and an
    /// import of one dma-buf ([`Device::import_dma_buf`]) of another length works as ever, at an
    /// address no later device gives again.
    #[cfg(unix)]
    pub fn dma_buf_replay_granule(&self) -> Option<u64> {
        (self.core().imports.sparse.as_ref())
            .filter(|sparse| sparse.replays)
            .map(|sparse| sparse.granule)
    }

    /// `newBufferWithBytesNoCopy:length:options:deallocator:`'s memory, from several Linux
    /// dma-bufs: one block over the dma-bufs of `chunks`, each fd with its length, in order, each
    /// starting where the one before ends, for the consumer to place buffers in
    /// ([`Device::new_buffer`]) as in a block it took. Metal's memory is one range; a consumer
    /// whose pages take more than one dma-buf (a udmabuf holds a bounded number of a memfd's
    /// ranges) cuts them at [`Device::dma_buf_granule`], the last padded, and imports them here.
    /// The block is `length` bytes long, the memory's own length: the padding past it, less than a
    /// granule, is the consumer's, and no buffer placed in the block reaches it. As for
    /// [`Device::import_dma_buf`], the block is Shared, its `contents` is `None` and its zero mark
    /// is 0; its `gpu_address`, and every buffer of it, run across the dma-bufs as over one range:
    /// the block's `VkBuffer` is one sparse buffer (`VK_BUFFER_CREATE_SPARSE_BINDING_BIT`) that
    /// each dma-buf's import is bound into at its offset.
    ///
    /// Each fd's import takes the dma-buf rule's type ([`Device::import_dma_buf`]) of the types the
    /// sparse buffer's memory requirements list, and every fd the same one, which the call returns
    /// with the block; as there, a device whose Shared memory type is not host-coherent refuses
    /// every fd. Every refusal comes before any allocation is attempted, with nothing imported. The call takes owned fds, as [`Device::import_dma_buf`] does, and returns a block,
    /// so a consumer that imports one dma-buf or several places its buffers the same way. Where
    /// [`Device::dma_buf_replay_granule`] is `Some`, the block's address can be taken again on a
    /// later device ([`Device::import_dma_bufs_replayed`]).
    ///
    /// One `vkQueueBindSparse` on the runtime's queue binds the imports, and the call does not
    /// wait for it: the runtime's next `vkQueueSubmit2` waits for it, once, and so does the block's
    /// free (on the block-maker thread) where nothing used the block. So the caller waits as long as
    /// one import's `vkAllocateMemory` takes for each dma-buf, and one queue call. Counted in
    /// [`Metrics::sparse_binds`](crate::Metrics::sparse_binds).
    ///
    /// The fds: after `Ok` the driver owns each. After a refusal or a failed query the runtime
    /// closes them all: no driver was given any. After a failed import the imports made are freed,
    /// and their fds with them; the failing fd is closed only where it still names the same file
    /// (as for [`Device::import_dma_buf`]), and the rest are closed.
    ///
    /// The block lives until its last handle and its last buffer, command buffer or upload are
    /// gone. The block-maker thread then destroys its buffer, frees each import, which ends it, and
    /// runs `release`, Metal's deallocator, after the last: as for [`Device::import_dma_buf`].
    /// Each dma-buf's import is one `VkDeviceMemory` allocation: it counts against the device's
    /// `maxMemoryAllocationCount`, and in [`Gauges::imports`](crate::Gauges::imports) and
    /// [`Gauges::blocks`](crate::Gauges::blocks) while it lives.
    ///
    /// Err: [`Limit::NoImport`] where [`Device::dma_buf_granule`] is
    /// `None`; [`Limit::ImportAlignment`] for no fds, a length of
    /// 0 or one that is no multiple of the granule (or of the sparse buffer's alignment);
    /// [`Refusal::ImportLength`] for a `length` of 0, past the chunks' bytes, or a granule or more
    /// below them; [`Limit::BlockLen`] past the device's longest allocation or buffer;
    /// [`Limit::SparseAddressSpace`]; [`Limit::ImportCoherence`] where the device's Shared memory
    /// type is not host-coherent; [`Limit::ImportType`] where the rule takes no type for an fd, or
    /// another type than the first fd's (then `listed` names that type alone);
    /// [`Limit::MemoryAllocations`]; [`Error::Vulkan`] where a query, the buffer, an import or the
    /// bind fails (an fd is no dma-buf of its length or more, or the device is out of memory or
    /// lost); [`Error::Quiesced`].
    #[cfg(unix)]
    pub fn import_dma_bufs(
        &self,
        chunks: Vec<(std::os::fd::OwnedFd, u64)>,
        length: u64,
        release: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(Block, u32), Error> {
        let core = self.core();
        let handle = ImportHandle::DmaBufs;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let Some(sparse) = &core.imports.sparse else {
            return Err(Error::Limit(Limit::NoImport { handle }));
        };
        let len = chunks_len(core, handle, sparse, &chunks)?;
        check_guest_length(core, handle, length, len)?;
        let reserved = sparse.reserve(&core.device, len).map_err(Error::Limit)?;
        self.import_bound(handle, chunks, length, reserved, None, release)
    }

    /// No Metal counterpart: an import of dma-bufs at the device address of `capture`, the
    /// [`Block::capture_info`] of an import of dma-bufs on an earlier device of the same physical
    /// device and driver, whose [`Device::replay_identity`] is `identity`. The block is
    /// [`Device::import_dma_buf`]'s where `chunks` is one dma-buf, and
    /// [`Device::import_dma_bufs`]'s where it is several, of the capture's length
    /// ([`BlockCaptureInfo::len`](crate::BlockCaptureInfo::len)): its sparse `VkBuffer` is made
    /// with the capture's address (`VkBufferOpaqueCaptureAddressCreateInfo`), and the dma-bufs'
    /// imports are bound into it. The dma-bufs are the consumer's to make again, over pages that
    /// hold what the earlier import's held: the address belongs to the buffer, so they are cut
    /// where the consumer likes, each a multiple of [`Device::dma_buf_replay_granule`], and are
    /// the capture's allocation length
    /// ([`BlockCaptureInfo::alloc_len`](crate::BlockCaptureInfo::alloc_len)) together. The block
    /// it answers has the capture's device address, or the call fails, with nothing imported.
    ///
    /// It is made before the consumer makes, takes or imports anything else, with the blocks
    /// ([`Device::take_block_replayed`]): what the runtime holds at the capture's address and
    /// nothing uses is freed for it, and nothing in use is.
    ///
    /// Err: [`Limit::NoCaptureReplay`] on a device whose
    /// [`Device::buffer_device_address_capture_replay`] is false; [`Refusal::ReplayIdentity`] where
    /// `identity` is another capture version's, device's or driver's, naming which;
    /// [`Refusal::ReplayKind`] for the capture of a block of the pool; [`Refusal::Unreplayable`]
    /// where the capture holds no opaque address; [`Refusal::ReplayLength`] where the chunks are
    /// not the capture's allocation length together; [`Error::Vulkan`] with
    /// `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, or another of `vkCreateBuffer`'s results, where
    /// the device cannot make the buffer at the capture's address (something of the device holds
    /// it), and [`Limit::ReplayAddress`] where it made it elsewhere; what
    /// [`Device::import_dma_bufs`] returns besides; [`Error::Quiesced`].
    #[cfg(unix)]
    pub fn import_dma_bufs_replayed(
        &self,
        chunks: Vec<(std::os::fd::OwnedFd, u64)>,
        capture: crate::BlockCaptureInfo,
        identity: &[u8],
        release: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(Block, u32), Error> {
        let core = self.core();
        let handle = match chunks.len() {
            1 => ImportHandle::DmaBuf,
            _ => ImportHandle::DmaBufs,
        };
        if core.closed() {
            return Err(Error::Quiesced);
        }
        crate::replay::check(core, &capture, true, identity)?;
        let Some(sparse) = (core.imports.sparse.as_ref()).filter(|sparse| sparse.replays) else {
            return Err(Error::Limit(Limit::NoImport { handle }));
        };
        let len = chunks_len(core, handle, sparse, &chunks)?;
        if len != capture.alloc_len {
            let captured = capture.alloc_len;
            return Err(Error::Refused(Refusal::ReplayLength { len, captured }));
        }
        check_guest_length(core, handle, capture.len, len)?;
        let reserved = sparse.reserve(&core.device, len).map_err(Error::Limit)?;
        let _replaying = core.pool.clear_for_replay(core, capture.gpu_address, len)?;
        self.import_bound(
            handle,
            chunks,
            capture.len,
            reserved,
            Some(&capture),
            release,
        )
    }

    /// No Metal counterpart: blocks over dma-bufs moved into another block's one dma-buf, which names
    /// the same pages: a device then holds one import for all of them, and each `vkQueueSubmit2`
    /// names one buffer object to the kernel in place of many, which is what the call is for
    /// (RADV hands the kernel every import of the device with each submission).
    ///
    /// Each of `moves` is a block's number and the offset of its first byte in `onto`, a multiple of
    /// [`Device::dma_buf_granule`]. A block is found by its number while anything holds it: its
    /// handle, a buffer of it or a texture over one, or a command buffer. The consumer made `onto`
    /// by [`Device::import_dma_buf`], on any thread and beside any work, over one dma-buf that holds
    /// each block's pages at its offset, in the block's order and with its padding (a udmabuf takes
    /// any pages, the same page many times included). The runtime cannot check that they are the
    /// same pages: a block moved to others reads those.
    ///
    /// A moved block is what it was: its number, its length, its device address, its buffers and
    /// their bindings, and its capture ([`Block::capture_info`]). Its sparse `VkBuffer` is bound
    /// anew, all of it, from its old import to `onto`'s; the call copies nothing. The old import
    /// is given to the block-maker thread as the call returns and freed there, unless something
    /// else holds it: another block moved into it, or a texture in place over a buffer of the block
    /// ([`Buffer::new_texture_in_place`](crate::Buffer::new_texture_in_place)), which stays on the
    /// old import, over the same pages, until it goes. A texture made after the move takes `onto`'s
    /// import. A block may move again.
    ///
    /// The call is refused while any submission of the runtime's has not completed
    /// ([`BlockMoveRefused::InFlight`]), whatever blocks it uses, as a shader may reach any block
    /// by its address; the consumer tries again when the queue is next idle, in the completed
    /// handler of the last command buffer in flight, for one. It waits for nothing on the GPU. The
    /// check and one `vkQueueBindSparse` for all of `moves` run under the runtime's queue lock,
    /// which a commit's `vkQueueSubmit2` waits for; that submission then waits for the bind on the
    /// GPU ([`Metrics::sparse_binds`](crate::Metrics::sparse_binds)). The lock is held for longer
    /// the more blocks a call moves, so a consumer moves a few at a time: one to four fit a short
    /// idle gap.
    ///
    /// All of `moves` move, or none: every refusal comes before the bind. After a bind that fails,
    /// each block reaches its pages through either import, and holds both.
    ///
    /// The releases: each block's own runs once the block is gone and the import made with it is
    /// freed, so never at the move. `onto`'s runs once `onto` is gone and so is every block moved
    /// into it; the consumer may drop its handle of `onto` at once. Until then every page of
    /// `onto`'s dma-buf stays the import's, those of blocks already gone too.
    ///
    /// Err: [`Refusal::OtherDevice`] for an `onto` of another device; [`Limit::NoImport`] where
    /// [`Device::dma_buf_granule`] is `None`; [`Refusal::BlockMove`], which names the block and why;
    /// [`Error::Vulkan`] where the bind fails; [`Error::Quiesced`].
    #[cfg(unix)]
    pub fn move_blocks(&self, onto: &Block, moves: &[(BlockId, u64)]) -> Result<(), Error> {
        let core = self.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        if !onto.is_of(core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let handle = ImportHandle::DmaBufs;
        let Some(sparse) = &core.imports.sparse else {
            return Err(Error::Limit(Limit::NoImport { handle }));
        };
        let refused = |block, cause| Error::Refused(Refusal::BlockMove { block, cause });
        let _moving = lock(&sparse.moving);
        let (_, target) = onto.held()?;
        let (import, base) =
            (target.beneath()).ok_or_else(|| refused(onto.id, BlockMoveRefused::Onto))?;
        let place = Onto {
            len: target.memory.bytes(),
            memory_type: target.beneath_type(),
            granule: sparse.granule,
        };
        let mut held = Vec::with_capacity(moves.len());
        for (at, &(block, offset)) in moves.iter().enumerate() {
            let Some(member) = core.imports.block(block) else {
                // A handle's block of another kind, or none.
                let cause = match lock(&core.claims).contains_key(&block) {
                    true => BlockMoveRefused::NotSparse,
                    false => BlockMoveRefused::Gone,
                };
                return Err(refused(block, cause));
            };
            let twice = (moves[..at].iter()).any(|&(other, _)| other == block);
            let moved = Member {
                len: member.memory.bytes(),
                sparse: member.memory.sparse().is_some(),
                memory_type: member.beneath_type(),
                repeated: twice || block == onto.id,
            };
            check_move(&place, &moved, offset).map_err(|cause| refused(block, cause))?;
            held.push((member, base + offset));
        }
        let Some(&(first, _)) = moves.first() else {
            return Ok(());
        };
        let binds: Vec<_> = (held.iter())
            .map(|(member, at)| {
                let (buffer, _) = member.memory.range(0);
                let bind = vk::SparseMemoryBind::default()
                    .size(member.memory.bytes())
                    .memory(import.memory.device_memory())
                    .memory_offset(*at);
                (buffer, [bind])
            })
            .collect();
        let buffers: Vec<_> = (binds.iter()).map(|(b, bind)| (*b, &bind[..])).collect();
        // SAFETY: each buffer is a sparse one of the device's for dma-bufs, live while `held`
        // holds its block, and the runtime's submissions alone use it; its one bind covers it, at
        // a multiple of the granule in an import of a dma-buf of the type its own were
        // (`check_move`).
        match unsafe { sparse.bind(core, &buffers, When::Idle) } {
            Ok(Some(bind)) => {
                for (member, at) in &held {
                    member.moved(&import, *at, bind);
                }
                Ok(())
            }
            Ok(None) => Err(refused(first, BlockMoveRefused::InFlight)),
            Err(error) => {
                for (member, _) in &held {
                    member.also_beneath(&import);
                }
                Err(error)
            }
        }
    }

    /// The block of `length` bytes over a sparse buffer that the imports of `chunks`, one dma-buf's
    /// or several's, are bound into, each at its offset ([`Device::import_dma_buf`],
    /// [`Device::import_dma_bufs`]); `reserved` is the buffer's memory requirements, of the chunks'
    /// bytes, which the caller checked against the granule and the device's longest. At the device
    /// address of `capture`, where it names one.
    #[cfg(unix)]
    fn import_bound(
        &self,
        handle: ImportHandle,
        chunks: Vec<(std::os::fd::OwnedFd, u64)>,
        length: u64,
        reserved: Reserved<'_>,
        capture: Option<&crate::BlockCaptureInfo>,
        release: Option<Release>,
    ) -> Result<(Block, u32), Error> {
        let core = self.core();
        let sparse = reserved.sparse;
        let Some(fds) = &core.imports.dma_buf else {
            return Err(Error::Limit(Limit::NoImport { handle }));
        };
        let needs = reserved.needs;
        let granule = sparse.granule;
        let len = chunks.iter().map(|&(_, bytes)| bytes).sum();
        let misaligned = |len: u64, alignment: u64| {
            Error::Limit(Limit::ImportAlignment {
                handle,
                len,
                alignment,
            })
        };
        if !granule.is_multiple_of(needs.alignment.max(1)) {
            return Err(misaligned(len, needs.alignment));
        }
        let opaque = capture.map(|capture| capture.opaque_buffer_address);
        // SAFETY: the device was made with `sparseBinding`, and for capture and replay where
        // `sparse.replays` holds, for such buffers ([`binds_dma_bufs`]), an opaque address is asked
        // only there (`import_dma_bufs_replayed`), and `len` is at most its `maxBufferSize`
        // (`check_len`).
        let buffer =
            unsafe { memory::sparse_buffer(core, len, sparse_flags(sparse.replays), opaque) }?;
        let destroy = || {
            // SAFETY: nothing uses or binds the buffer.
            unsafe { core.device.destroy_buffer(buffer, None) }
        };
        if let Some(capture) = capture {
            // SAFETY: the buffer has device-address usage and is sparse
            // (`VUID-vkGetBufferDeviceAddress-bufferDeviceAddress-03324`).
            let address = unsafe { memory::address_of(core, buffer) };
            if address != capture.gpu_address {
                destroy();
                let wanted = capture.gpu_address;
                return Err(Error::Limit(Limit::ReplayAddress { wanted, address }));
            }
        }
        let mut index = None;
        for (fd, _) in &chunks {
            let offered = fd_types(fds, fd).inspect_err(|_| destroy())?;
            let listed = index.map_or(needs.memory_type_bits, |first: u32| {
                needs.memory_type_bits & (1 << first)
            });
            let shared_coherent = core.coherence.is_none();
            match dma_buf_type(
                handle,
                shared_coherent,
                offered,
                listed,
                &core.imports.dma_buf_types,
            ) {
                Ok(taken) => index = Some(taken),
                Err(refusal) => {
                    destroy();
                    return Err(Error::Limit(refusal));
                }
            }
        }
        let Some(index) = index else {
            destroy();
            return Err(misaligned(0, granule));
        };
        let undo = |made: &[(vk::DeviceMemory, u64)]| {
            for &(memory, bytes) in made {
                // SAFETY: nothing is bound to the import yet, and nothing uses it.
                unsafe { memory::free_chunk(core, memory, bytes) };
            }
            destroy();
        };
        let numbers = core.pool.own_numbers();
        // One dma-buf's import holds what a texture in place over it takes, as an import with a
        // plain buffer does.
        let duplicate = match chunks.as_slice() {
            [(fd, _)] if handle == ImportHandle::DmaBuf => explicit_fd(core, fd),
            _ => None,
        };
        let mut made = Vec::with_capacity(chunks.len());
        let mut rest = chunks.into_iter();
        for (fd, chunk) in rest.by_ref() {
            let max = memory::make_room(core);
            // SAFETY: a type the dma-buf's query offered and the sparse buffer takes.
            match unsafe { import_fd(core, max, fd, (chunk, index), None) } {
                Ok(memory) => {
                    core.counters.imported(chunk);
                    made.push((memory, chunk));
                }
                Err(error) => {
                    // The fds after it close as `rest` drops.
                    undo(&made);
                    return Err(error);
                }
            }
        }
        let mut offset = 0;
        let binds: Vec<vk::SparseMemoryBind> = (made.iter())
            .map(|&(memory, size)| {
                let bind = vk::SparseMemoryBind::default()
                    .resource_offset(offset)
                    .size(size)
                    .memory(memory);
                offset += size;
                bind
            })
            .collect();
        // SAFETY: the buffer is new and unused; each bind lies in it at a multiple of its
        // alignment, from the first byte of an import of at least its size, of a type the buffer
        // takes, imported for the handle the buffer names (`VUID-VkSparseMemoryBind-memory-02731`).
        let bind = match unsafe { sparse.bind(core, &[(buffer, &binds)], When::New) } {
            Ok(bind) => bind.unwrap_or_default(),
            Err(error) => {
                undo(&made);
                return Err(error);
            }
        };
        let bound = memory::Bound {
            space: reserved.kept(),
            // SAFETY: the buffer was made for capture and replay, with that feature enabled.
            opaque: (sparse.replays).then(|| unsafe { memory::opaque_address_of(core, buffer) }),
        };
        let parts = memory::SparseParts {
            buffer,
            len: length,
            imports: made,
            index,
            bound,
            bind,
            numbers,
            dma_buf: duplicate,
        };
        let block = memory::sparse_block(core, handle, parts, release);
        Ok((claim_dma_bufs(core, block)?, index))
    }

    /// `newBufferWithBytesNoCopy:length:options:deallocator:`'s memory, from host memory: a block
    /// over the `len` bytes at `pointer`, for the consumer to place buffers in
    /// ([`Device::new_buffer`]) as in a block it took. Shared, as Metal's no-copy buffers are:
    /// its `contents` is `pointer`, and its zero mark is 0.
    ///
    /// It imports into the first memory type the pointer's query
    /// (`vkGetMemoryHostPointerPropertiesEXT`) offers that is host-visible and host-coherent and
    /// that the buffer's memory requirements list, and returns the block with the index of that
    /// type. Every refusal comes before any allocation is attempted, with nothing imported. A
    /// driver may refuse memory of some kinds at the import itself (RADV, Mesa 26.2, refused the
    /// pages of a shared mapping of a memfd with `VK_ERROR_INVALID_EXTERNAL_HANDLE`, after its
    /// query offered a type), which returns its [`Error::Vulkan`] with nothing imported.
    ///
    /// The pages are pinnable host memory: anonymous memory, or a mapping of a file (a memfd's
    /// among them). Pages the consumer maps through a dma-buf's fd go through
    /// `Device::import_dma_buf` (Unix) instead. On NVIDIA's Linux driver (620.70.06, an RTX
    /// 3090), a pointer into a mapping of a udmabuf is refused with
    /// `VK_ERROR_OUT_OF_DEVICE_MEMORY` in each type its query offers, and the process's later
    /// allocations fail too: a device-local one after either refusal, and a host-cached one after
    /// the refusal in the host-cached type.
    ///
    /// Under Linux's amdgpu kernel driver before Linux 7.3.10 (6.18 among them, 6.12 and 6.6 not),
    /// the free of such an import can fault the kernel and stop the whole machine, where the kernel
    /// moves one of its pages meanwhile. Vulkan does not report the kernel's version, so this call
    /// neither refuses nor warns: a consumer there keeps the memory in a memfd and hands a dma-buf of
    /// its pages to `Device::import_dma_buf` (Unix) instead. The runtime's README has the kernels, in
    /// its known gaps of memory blocks.
    ///
    /// The block lives, and `release` runs, as for `Device::import_dma_buf` (Unix): `release`,
    /// Metal's deallocator, runs once the memory is freed, and from then the pages are the
    /// consumer's alone. The memory is freed only once a submission begun after the import was
    /// made has completed. The work that used the block is one; an import given back with none
    /// takes a submission of the runtime's own, which imports given back together share
    /// ([`Metrics::import_settles`](crate::Metrics::import_settles)) and which completes behind
    /// the work already on the queue, and is made again where it fails for want of memory. Where
    /// the device is lost, the memory is freed at once. Each import is one `VkDeviceMemory`
    /// allocation and counts against the device's `maxMemoryAllocationCount`.
    ///
    /// Err: [`Limit::NoImport`] where the device does not import host
    /// memory; [`Limit::ImportType`] where the rule takes no type;
    /// [`Limit::ImportAlignment`] for a length of 0, or an address
    /// or length that is not a multiple of the device's `minImportedHostPointerAlignment` (or
    /// below the buffer's memory requirements); [`Limit::BlockLen`] past
    /// the device's longest allocation or buffer;
    /// [`Limit::MemoryAllocations`];
    /// [`Error::Vulkan`] where the query or the
    /// import fails; [`Error::Quiesced`].
    ///
    /// # Safety
    ///
    /// The `len` bytes at `pointer` are host memory mapped readable and writable, and stay
    /// mapped, and not mapped anew, until `release` runs; where the call returns `Err`, they are
    /// the consumer's again at once.
    pub unsafe fn import_host_memory(
        &self,
        pointer: NonNull<u8>,
        len: u64,
        release: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<(Block, u32), Error> {
        let core = self.core();
        let handle = ImportHandle::HostMemory;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let (host, alignment) = host_import(core, len)?;
        if !(pointer.addr().get() as u64).is_multiple_of(alignment) {
            return Err(Error::Limit(Limit::ImportAlignment {
                handle,
                len,
                alignment,
            }));
        }
        let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: the extension is enabled; the pointer is host memory (the caller's).
        unsafe {
            (host.fp().get_memory_host_pointer_properties_ext)(
                host.device(),
                handle.vk(),
                pointer.as_ptr().cast_const().cast(),
                &mut properties,
            )
        }
        .result()
        .map_err(Error::vulkan("vkGetMemoryHostPointerPropertiesEXT"))?;
        let needs = host_requirements(core, len);
        let offered = properties.memory_type_bits;
        let index = host_type(offered, needs.memory_type_bits, core.imports.coherent).ok_or(
            Error::Limit(Limit::ImportType {
                handle,
                offered,
                listed: needs.memory_type_bits,
            }),
        )?;
        check_size(handle, len, &needs)?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle.vk())
            .host_pointer(pointer.as_ptr().cast());
        let mut flags = memory::payload_flags();
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(len)
            .memory_type_index(index)
            .push_next(&mut import)
            .push_next(&mut flags);
        let max = memory::make_room(core);
        let (device, counters) = (&core.device, &core.counters);
        // Made once more where it fails for want of memory and a free of the runtime's gives some
        // back: the pointer stays the caller's either way.
        let import = || {
            memory::import_retried(core, || {
                // SAFETY: an import of the caller's memory, at the device's alignment, into a type
                // its query offered and its buffers can use.
                unsafe { memory::allocate(device, counters, max, &info, None) }
            })
        };
        // SAFETY: as above.
        let memory = unsafe {
            memory::import(
                core,
                (len, index),
                len,
                handle.vk(),
                Some(Mapping::new(pointer)),
                Own::Import {
                    handle,
                    memory_type: index,
                    bytes: len,
                    #[cfg(unix)]
                    bound: Err(Unreplayable::Imported),
                },
                import,
            )
        }?;
        Ok((claim(core, memory, release), index))
    }
}

/// The entry points of host memory's import and its alignment, for an import of `len` bytes.
///
/// Err: [`Device::import_host_memory`]'s of the device and the length alone.
fn host_import(
    core: &Core,
    len: u64,
) -> Result<(&ash::ext::external_memory_host::Device, u64), Error> {
    let handle = ImportHandle::HostMemory;
    check_len(core, handle, len)?;
    let Some((host, alignment)) = &core.imports.host else {
        return Err(Error::Limit(Limit::NoImport { handle }));
    };
    if !len.is_multiple_of(*alignment) {
        return Err(Error::Limit(Limit::ImportAlignment {
            handle,
            len,
            alignment: *alignment,
        }));
    }
    Ok((host, *alignment))
}

/// The memory requirements of the buffer over host memory's import of `len` bytes, a length
/// [`host_import`] takes.
fn host_requirements(core: &Core, len: u64) -> vk::MemoryRequirements {
    memory::import_requirements(core, len, ImportHandle::HostMemory.vk())
}

/// The memory types an import of `len` bytes of host memory may take, one bit each, asked with no
/// memory: those the host-memory rule takes ([`host_type`]) of a pointer whose query offers every
/// type. The import of a pointer takes one of them, the first that pointer's query offers.
///
/// Err: as [`Device::import_host_memory`]'s of the device and the length alone.
pub(crate) fn host_types(core: &Core, len: u64) -> Result<u32, Error> {
    host_import(core, len)?;
    let needs = host_requirements(core, len);
    check_size(ImportHandle::HostMemory, len, &needs)?;
    Ok(needs.memory_type_bits & core.imports.coherent)
}

/// A length the device holds in one block: Err for 0 and past its longest.
fn check_len(core: &Core, handle: ImportHandle, len: u64) -> Result<(), Error> {
    if len == 0 {
        return Err(Error::Limit(Limit::ImportAlignment {
            handle,
            len,
            alignment: 1,
        }));
    }
    if len > core.max_block_len {
        return Err(Error::Limit(Limit::BlockLen {
            len,
            max: core.max_block_len,
        }));
    }
    Ok(())
}

/// The bytes of `chunks` together, which the device holds in one block ([`check_len`]), each some
/// and a multiple of the granule ([`Device::dma_buf_granule`]), and one at least: Err:
/// [`Limit::ImportAlignment`], [`Limit::BlockLen`].
#[cfg(unix)]
fn chunks_len(
    core: &Core,
    handle: ImportHandle,
    sparse: &Sparse,
    chunks: &[(std::os::fd::OwnedFd, u64)],
) -> Result<u64, Error> {
    let alignment = sparse.granule;
    let misaligned = |len: u64| {
        Error::Limit(Limit::ImportAlignment {
            handle,
            len,
            alignment,
        })
    };
    if chunks.is_empty() {
        return Err(misaligned(0));
    }
    let mut len = 0u64;
    for &(_, chunk) in chunks {
        if chunk == 0 || !chunk.is_multiple_of(alignment) {
            return Err(misaligned(chunk));
        }
        len = len.saturating_add(chunk);
    }
    check_len(core, handle, len)?;
    Ok(len)
}

/// What [`check_move`] reads of the block others move into: the bytes of its dma-buf's import that
/// are its own, their memory type, and the device's granule.
#[cfg(unix)]
pub(crate) struct Onto {
    pub(crate) len: u64,
    pub(crate) memory_type: Option<u32>,
    pub(crate) granule: u64,
}

/// What [`check_move`] reads of a block to move: its imports' bytes, whether its buffer is a sparse
/// one, its imports' memory type, and whether the call names it before, or as the block to move
/// into.
#[cfg(unix)]
pub(crate) struct Member {
    pub(crate) len: u64,
    pub(crate) sparse: bool,
    pub(crate) memory_type: Option<u32>,
    pub(crate) repeated: bool,
}

/// Whether `member` moves to the byte `offset` of `onto` ([`Device::move_blocks`]), or why not.
#[cfg(unix)]
pub(crate) fn check_move(
    onto: &Onto,
    member: &Member,
    offset: u64,
) -> Result<(), BlockMoveRefused> {
    let &Onto {
        len,
        memory_type,
        granule,
    } = onto;
    if !member.sparse {
        return Err(BlockMoveRefused::NotSparse);
    }
    if member.repeated {
        return Err(BlockMoveRefused::Repeated);
    }
    if !offset.is_multiple_of(granule) {
        return Err(BlockMoveRefused::Offset { offset, granule });
    }
    if (offset.checked_add(member.len)).is_none_or(|end| end > len) {
        let bytes = member.len;
        return Err(BlockMoveRefused::Range { offset, bytes, len });
    }
    if member.memory_type != memory_type {
        return Err(BlockMoveRefused::MemoryType);
    }
    Ok(())
}

/// The block's `length` in an import of `len` bytes of dma-bufs: some bytes, within them, and less
/// than a granule below them ([`Device::dma_buf_granule`]), or all of them where the device has
/// none. Err: [`Refusal::ImportLength`].
#[cfg(unix)]
fn check_guest_length(
    core: &Core,
    handle: ImportHandle,
    length: u64,
    len: u64,
) -> Result<(), Error> {
    let granule = (core.imports.sparse.as_ref()).map_or(1, |sparse| sparse.granule);
    let pad = len.checked_sub(length).filter(|_| length > 0);
    pad.filter(|&pad| pad < granule)
        .map(drop)
        .ok_or(Error::Refused(Refusal::ImportLength {
            handle,
            length,
            len,
            granule,
        }))
}

/// On a device that may lay a texture over a dma-buf's one import as an explicit
/// `DRM_FORMAT_MOD_LINEAR` image, the block's own duplicate of its `fd`, from which each such
/// texture's own import is made (`memory::Block::dma_buf`); `None` on any other, and where the
/// process has no fd to spare: such textures are then the counted copy.
#[cfg(unix)]
fn explicit_fd(core: &Core, fd: &std::os::fd::OwnedFd) -> Option<std::os::fd::OwnedFd> {
    use std::os::fd::AsFd;
    (core.exports.foreign && core.exports.modifiers)
        .then(|| duplicate(core, fd.as_fd()))
        .flatten()
}

/// The import's length holds the buffer's memory requirements.
fn check_size(handle: ImportHandle, len: u64, needs: &vk::MemoryRequirements) -> Result<(), Error> {
    if needs.size > len {
        return Err(Error::Limit(Limit::ImportAlignment {
            handle,
            len,
            alignment: needs.alignment,
        }));
    }
    Ok(())
}

/// The consumer's handle of an imported block.
fn claim(core: &Arc<Core>, memory: memory::Memory, release: Option<Release>) -> Block {
    let info = memory.info();
    let block = memory::Block::imported(memory, Arc::clone(core), release);
    Block::claim(core, info, block)
}

/// The consumer's handle of a block of dma-bufs, which the device finds by its number while
/// anything holds it ([`Imports::blocks`]).
#[cfg(unix)]
fn claim_dma_bufs(core: &Arc<Core>, block: memory::Block) -> Result<Block, Error> {
    let block = Block::claim(core, block.memory.info(), block);
    let (_, held) = block.held()?;
    lock(&core.imports.blocks).insert(block.id, Arc::downgrade(&held));
    Ok(block)
}

/// A duplicate of the dma-buf fd `fd`, the runtime's own: a block's, from which a texture over it
/// as an explicit `DRM_FORMAT_MOD_LINEAR` image makes its own import (`memory::Block::dma_buf`),
/// or such a texture's, which its import takes. `None` where the process has no fd to spare, or
/// under the device tests' stand-in for that (`Stands::dma_buf_dups_refused`).
#[cfg(unix)]
pub(crate) fn duplicate(
    core: &Core,
    fd: std::os::fd::BorrowedFd<'_>,
) -> Option<std::os::fd::OwnedFd> {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if (core.stands.dma_buf_dups_refused).load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let _ = core;
    fd.try_clone_to_owned().ok()
}

/// The memory types the device imports the dma-buf `fd` into (`vkGetMemoryFdPropertiesKHR`).
///
/// Err: [`Error::Vulkan`] where the query fails.
#[cfg(unix)]
pub(crate) fn fd_types(
    fds: &ash::khr::external_memory_fd::Device,
    fd: &impl std::os::fd::AsRawFd,
) -> Result<u32, Error> {
    let mut properties = vk::MemoryFdPropertiesKHR::default();
    let handle = ImportHandle::DmaBuf.vk();
    // SAFETY: `fds` is the device's with the extensions enabled; `fd` is open, and the query takes
    // no ownership.
    unsafe { fds.get_memory_fd_properties(handle, fd.as_raw_fd(), &mut properties) }
        .map_err(Error::vulkan("vkGetMemoryFdPropertiesKHR"))?;
    Ok(properties.memory_type_bits)
}

/// The memory type of a dma-buf's import into an image, of `listed`, the types both the fd's query
/// and the image take: the first of `wanted` among them, else the first; `None` where there is
/// none.
#[cfg(unix)]
pub(crate) fn image_type(listed: u32, wanted: u32) -> Option<u32> {
    let taken = match listed & wanted {
        0 => listed,
        taken => taken,
    };
    (taken != 0).then(|| taken.trailing_zeros())
}

/// An import of the dma-buf `fd` names, `bytes` of memory type `index`, dedicated to `image` where
/// it is given one, with the payload's allocate flags ([`memory::payload_flags`]), held to `max`
/// live allocations ([`memory::allocate`]). The driver owns the fd once it succeeds. After one that
/// fails, the fd is closed where its number still names the same file: Vulkan leaves it the
/// caller's, but a driver may close it itself, and the number may name another file since.
///
/// In the device tests, under `Stands::over_import_refused`, a driver that fails it with
/// `VK_ERROR_INVALID_EXTERNAL_HANDLE`, the fd left open; under `Stands::over_import_fd_reused`, one
/// that fails it so after closing the fd, whose number another file, `/dev/null`, then takes.
///
/// Err: as [`memory::allocate`].
///
/// # Safety
///
/// The fd's query lists the type (`VUID-VkMemoryAllocateInfo-memoryTypeIndex-00648`), and `image`
/// is the device's, unbound, takes the type and at most `bytes`, and is made for a dma-buf.
#[cfg(unix)]
pub(crate) unsafe fn import_fd(
    core: &Core,
    max: u32,
    fd: std::os::fd::OwnedFd,
    (bytes, index): (u64, u32),
    image: Option<vk::Image>,
) -> Result<vk::DeviceMemory, Error> {
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
    let named = identity(fd.as_raw_fd());
    let raw = fd.into_raw_fd();
    let mut import = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(ImportHandle::DmaBuf.vk())
        .fd(raw);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image.unwrap_or_default());
    let mut flags = memory::payload_flags();
    let mut info = vk::MemoryAllocateInfo::default()
        .allocation_size(bytes)
        .memory_type_index(index)
        .push_next(&mut import)
        .push_next(&mut flags);
    if image.is_some() {
        info = info.push_next(&mut dedicated);
    }
    // SAFETY: the caller's; the fd is open.
    let import = || unsafe { memory::allocate(&core.device, &core.counters, max, &info, None) };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let made = refused(core, raw).and_then(|()| import());
    #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
    let made = import();
    if made.is_err() && named.is_some() && named == identity(raw) {
        // SAFETY: the number is open and names the dma-buf the call took, which no one else owns.
        drop(unsafe { OwnedFd::from_raw_fd(raw) });
    }
    made
}

/// The device tests' stand-ins of [`import_fd`] for the import of `fd`.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), unix))]
fn refused(core: &Core, fd: std::os::fd::RawFd) -> Result<(), Error> {
    use std::os::fd::AsRawFd;
    use std::sync::atomic::Ordering::Relaxed;
    let reused = core.stands.over_import_fd_reused.load(Relaxed);
    if reused {
        let null = std::fs::File::open("/dev/null").expect("/dev/null opens");
        // SAFETY: `fd` is open, the import's; the stand-in's driver closes it, and `/dev/null`
        // takes its number, as `dup2` does both at once.
        let taken = unsafe { libc::dup2(null.as_raw_fd(), fd) };
        assert_eq!(taken, fd, "dup2: {}", std::io::Error::last_os_error());
    }
    match reused || core.stands.over_import_refused.load(Relaxed) {
        true => {
            let result = vk::Result::ERROR_INVALID_EXTERNAL_HANDLE;
            Err(Error::vulkan("vkAllocateMemory")(result))
        }
        false => Ok(()),
    }
}

/// The file `fd` names, by its device and inode; `None` where it names none.
#[cfg(unix)]
fn identity(fd: std::os::fd::RawFd) -> Option<(libc::dev_t, libc::ino_t)> {
    let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `stat` is written by the call where it succeeds, and read only then.
    match unsafe { libc::fstat(fd, stat.as_mut_ptr()) } {
        0 => {
            // SAFETY: the call succeeded.
            let stat = unsafe { stat.assume_init() };
            Some((stat.st_dev, stat.st_ino))
        }
        _ => None,
    }
}

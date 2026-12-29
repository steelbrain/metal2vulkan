//! A buffer that spans memory of its own, for the runtime's internals: a block of the parameter
//! ring or a long write's own (`crate::ring`), a staging region (`crate::staging`), a preprocess
//! region (`crate::indirect`) and the zero source (`crate::fill`). One maker, whose allocation is
//! made again after a free of the pool's idle memory where it fails for want of some, as the
//! pool's own are ([`memory::allocate_retried`]), and one free. A kind in the ring's memory type
//! goes to the Shared type where its own is out of device memory all the same: with resizable BAR
//! off that type is a heap of 246 MiB, which every program on the machine shares.

use crate::counters::{Gauge, Metric, Site};
use crate::device::Core;
use crate::dgc;
use crate::error::Error;
use crate::fault::RangeKind;
use crate::floor;
use crate::index_tables::IndexTable;
use crate::memory::{self, Mapping, MemoryClass};
use ash::vk;
use std::ptr::NonNull;

/// What an [`OwnBuffer`] is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnKind {
    /// Parameters the host writes and shaders reach by address: every buffer usage, the ring's
    /// memory type, mapped.
    RingBlock,
    /// Bytes of copies between textures and the host: the Shared type, mapped.
    Staging,
    /// The bytes fills copy from: the ring's memory type, mapped.
    ZeroSource,
    /// A table by the index of a resource ID (`crate::index_tables`), which the host writes and
    /// shaders read by address: the ring's memory type, mapped.
    IndexTable(IndexTable),
    /// Preprocess memory of generated commands, by address, in a memory type of `bits`, a
    /// device-local one first; not mapped.
    Preprocess { bits: u32 },
}

impl OwnKind {
    /// Its allocation's site, for one counted there.
    fn site(self) -> Option<Site> {
        match self {
            OwnKind::RingBlock => Some(Site::RingBlock),
            OwnKind::Staging => Some(Site::StagingRegion),
            OwnKind::ZeroSource => Some(Site::ZeroSource),
            OwnKind::IndexTable(_) | OwnKind::Preprocess { .. } => None,
        }
    }

    /// What a fault's report calls its bytes, for one shaders or the device reach by address.
    fn range(self) -> Option<RangeKind> {
        match self {
            OwnKind::RingBlock => Some(RangeKind::RingBlock),
            OwnKind::IndexTable(IndexTable::TexelSwizzles) => Some(RangeKind::TexelSwizzles),
            OwnKind::IndexTable(IndexTable::HandleLevels) => Some(RangeKind::HandleLevels),
            OwnKind::IndexTable(IndexTable::HandleWords) => Some(RangeKind::HandleWords),
            OwnKind::Preprocess { .. } => Some(RangeKind::Preprocess),
            OwnKind::Staging | OwnKind::ZeroSource => None,
        }
    }

    /// The class whose rule says which failures of its allocation are for want of memory
    /// ([`memory::allocate_retried`]): Shared for one the host maps, out of host memory among
    /// them.
    fn class(self) -> MemoryClass {
        match self {
            OwnKind::Preprocess { .. } => MemoryClass::Private,
            OwnKind::RingBlock
            | OwnKind::Staging
            | OwnKind::ZeroSource
            | OwnKind::IndexTable(_) => MemoryClass::Shared,
        }
    }

    /// Its place in the device tests' count of makes to fail
    /// (`crate::tests::stands::Stands::fail_own`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn place(self) -> usize {
        match self {
            OwnKind::RingBlock => 0,
            OwnKind::Staging => 1,
            OwnKind::ZeroSource => 2,
            OwnKind::Preprocess { .. } => 3,
            OwnKind::IndexTable(_) => 4,
        }
    }
}

/// A buffer bound at the first byte of an allocation of its own.
pub(crate) struct OwnBuffer {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) memory_type: u32,
    /// The buffer's bytes.
    pub(crate) len: u64,
    /// The allocation's, at least `len`.
    pub(crate) bytes: u64,
    /// Its device address, of a kind reached by one ([`OwnKind`]); else 0.
    pub(crate) address: u64,
    /// Whether the ring's memory type was out of device memory and it lies in the Shared type.
    pub(crate) spilled: bool,
    /// Where the allocation is mapped, whole, until it is freed.
    host: Option<Mapping>,
}

impl OwnBuffer {
    /// Makes a buffer of `len` bytes for `kind`, its bytes as the driver leaves them.
    ///
    /// Its allocation is made once more where it fails for want of memory and a free of the pool's
    /// idle memory, on this thread, gave some back ([`memory::allocate_retried`]), so the caller
    /// holds none of the locks that free takes: the pool's, the work's, the staging regions', the
    /// idle preprocess regions' and the parameter ring's. Where the consumer's
    /// [`BlockMappings::unmap`](crate::BlockMappings::unmap) panics in that free, the panic goes
    /// on out of this call.
    ///
    /// Where the ring's memory type is out of device memory after that, a kind that lies in it is
    /// made in the Shared type, which the GPU reads across the host's link
    /// ([`Metrics::ring_spills`](crate::Metrics::ring_spills)): on that call's own error, never a
    /// budget poll. Not where the Shared type is not host-coherent, as the ring's writes are made
    /// with no flush.
    ///
    /// Err: what [`memory::allocate`] returns; [`Error::Vulkan`] where the buffer cannot be made,
    /// bound or mapped, or no memory type serves it.
    pub(crate) fn make(core: &Core, kind: OwnKind, len: u64) -> Result<OwnBuffer, Error> {
        let device = &core.device;
        let mut preprocess = vk::BufferUsageFlags2CreateInfoKHR::default()
            .usage(dgc::PREPROCESS_USAGE | vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS);
        let info = vk::BufferCreateInfo::default()
            .size(len)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let copied = vk::BufferUsageFlags::TRANSFER_SRC;
        let info = match kind {
            OwnKind::RingBlock | OwnKind::IndexTable(_) => info.usage(floor::BUFFER_USAGE),
            OwnKind::Staging => info.usage(copied | vk::BufferUsageFlags::TRANSFER_DST),
            OwnKind::ZeroSource => info.usage(copied),
            OwnKind::Preprocess { .. } => info.push_next(&mut preprocess),
        };
        // The buffer is made once its memory is: nothing is held where the allocation fails, or
        // the consumer's unmap panics.
        let of = vk::DeviceBufferMemoryRequirements::default().create_info(&info);
        let mut needs = vk::MemoryRequirements2::default();
        // SAFETY: the device is live, and the create info valid: a preprocess region is made only
        // where the device's generated commands are enabled.
        unsafe { device.get_device_buffer_memory_requirements(&of, &mut needs) };
        let requirements = needs.memory_requirements;
        let memory_type = match kind {
            OwnKind::RingBlock | OwnKind::ZeroSource | OwnKind::IndexTable(_) => {
                core.memory_types.ring
            }
            OwnKind::Staging => core.memory_type(MemoryClass::Shared),
            OwnKind::Preprocess { bits } => match bits & requirements.memory_type_bits {
                0 => {
                    return Err(Error::Vulkan {
                        call: "vkGetGeneratedCommandsMemoryRequirementsEXT",
                        result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                    })
                }
                allowed => memory::local_first(allowed, core.device_local),
            },
        };
        let shared = core.memory_type(MemoryClass::Shared);
        let spill = (matches!(
            kind,
            OwnKind::RingBlock | OwnKind::ZeroSource | OwnKind::IndexTable(_)
        ) && shared != memory_type
            && core.coherence.is_none()
            && requirements.memory_type_bits & (1 << shared) != 0)
            .then_some(shared);
        let bytes = requirements.size.max(len);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut allocate = vk::MemoryAllocateInfo::default().allocation_size(bytes);
        if kind.range().is_some() {
            allocate = allocate.push_next(&mut flags);
        }
        let call = |memory_type: u32| {
            // The device tests' full device fails the call before the driver is called.
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            if core.fails_own(kind) {
                let failed = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
                return Err(Error::vulkan("vkAllocateMemory")(failed));
            }
            let max = core.max_allocations;
            // SAFETY: the floor chose the ring's and the Shared type for buffers of every usage,
            // so for one of fewer too, and a preprocess region's is one its buffer allows;
            // `bufferDeviceAddress` is enabled.
            let info = allocate.memory_type_index(memory_type);
            unsafe { memory::allocate(device, &core.counters, max, &info, kind.site()) }
        };
        let own = memory::allocate_retried(core, kind.class(), || call(memory_type));
        let (memory, memory_type, spilled) = match (own, spill) {
            (Err(error), Some(shared)) if error.is_out_of_device_memory() => {
                let spilled = memory::allocate_retried(core, kind.class(), || call(shared))?;
                core.counters.count(Metric::RingSpills);
                (spilled, shared, true)
            }
            (own, _) => (own?, memory_type, false),
        };
        if let OwnKind::RingBlock | OwnKind::ZeroSource = kind {
            core.counters.count(Metric::BlocksMade);
        }
        let mut made = OwnBuffer {
            buffer: vk::Buffer::null(),
            memory,
            memory_type,
            len,
            bytes,
            address: 0,
            spilled,
            host: None,
        };
        // SAFETY: just allocated, for `kind` and `info`.
        if let Err(error) = unsafe { made.finish(device, kind, &info) } {
            // SAFETY: nothing uses it.
            unsafe { made.free(core) };
            return Err(error);
        }
        if let Some(range) = kind.range() {
            (core.spans).made(made.buffer, made.address, len, range);
        }
        Ok(made)
    }

    /// Makes its buffer of `info`, binds its memory, reads its address and maps it, the last two as
    /// `kind` says.
    ///
    /// # Safety
    ///
    /// Its memory was allocated for `kind` and `info`, valid for `device`, and is not mapped.
    unsafe fn finish(
        &mut self,
        device: &ash::Device,
        kind: OwnKind,
        info: &vk::BufferCreateInfo<'_>,
    ) -> Result<(), Error> {
        // SAFETY: the caller's.
        self.buffer =
            unsafe { device.create_buffer(info, None) }.map_err(Error::vulkan("vkCreateBuffer"))?;
        // SAFETY: the allocation is at least the buffer's size and of a type its requirements
        // allow.
        unsafe { device.bind_buffer_memory(self.buffer, self.memory, 0) }
            .map_err(Error::vulkan("vkBindBufferMemory"))?;
        if kind.range().is_some() {
            let info = vk::BufferDeviceAddressInfo::default().buffer(self.buffer);
            // SAFETY: the buffer has device-address usage and is bound.
            self.address = unsafe { device.get_buffer_device_address(&info) };
        }
        if let OwnKind::Preprocess { .. } = kind {
            return Ok(());
        }
        // SAFETY: the ring's and the Shared type are host-visible, and the memory is not mapped.
        let pointer = unsafe {
            device.map_memory(self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(Error::vulkan("vkMapMemory"))?;
        self.host = NonNull::new(pointer.cast::<u8>()).map(Mapping::new);
        Ok(())
    }

    /// Where its first byte is mapped. A preprocess region is not mapped, and is not asked.
    pub(crate) fn host(&self) -> Mapping {
        self.host.expect("a successful map gives an address")
    }

    /// Frees it, its span and its allocation's gauge.
    ///
    /// # Safety
    ///
    /// No pending work uses it, and no host reads or writes it.
    pub(crate) unsafe fn free(self, core: &Core) {
        (core.spans).freed(self.buffer, core.pool.in_flight(), None);
        // SAFETY: the caller's.
        unsafe { self.destroy(&core.device) };
        core.counters.fall(Gauge::Blocks);
    }

    /// Frees it on `device`, its own, whose teardown lowers the gauges.
    ///
    /// # Safety
    ///
    /// As [`free`](Self::free).
    pub(crate) unsafe fn destroy(self, device: &ash::Device) {
        // SAFETY: the caller's; freeing the memory unmaps it.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            memory::free(device, self.memory);
        }
    }
}

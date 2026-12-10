//! Staging: the bytes a copy between a texture and the CPU passes through.
//!
//! The device has one staging region of [`REGION_LEN`] bytes, an allocation of the Shared type
//! that the first copy makes on its own thread
//! ([`Work::make_staging_region`](crate::submit::Work::make_staging_region)); a copy that comes
//! while that make runs waits for it, so one region is made. The region is kept while the device
//! is in use, so no later copy allocates memory, and given back once the device is quiet
//! (`crate::memory::QUIET_NANOS`) where no span of it is live
//! ([`Work::idle_region`](crate::submit::Work::idle_region)); the next copy makes it again. It is
//! a ring: each copy takes a span, which the host writes before the copy is recorded
//! (`replace_region`) or reads once the copy has completed (`get_bytes`), every row packed, so
//! nothing reads a byte of a span that its own copy's writer did not write, and the region's bytes
//! are never zeroed. A span is free again once the submission that carries its copy has completed
//! and no host reads it. The next span goes after the last one taken, or back at the start where
//! the end has no room and the start is free; with no span live the ring starts again at 0. Where
//! no room is free, the caller waits for the oldest span's submission
//! ([`Work::stage`](crate::submit::Work::stage)); the uploads not yet submitted go without a wait
//! once their spans take half the region, so the GPU copies while the host writes the rest. A copy
//! larger than the region has a staging buffer of its own, which the uploads' bound counts.

use crate::coherence::Range;
use crate::counters::{Gauge, Site};
use crate::device::Core;
use crate::error::Error;
use crate::memory::{self, Loose, Mapping, MemoryClass};
use ash::vk;
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::Arc;

/// The alignment of every span: a multiple of every texel block's bytes, of the 4 a depth or
/// stencil copy needs, and of every device's optimal copy offset alignment.
pub(crate) const SPAN_ALIGN: u64 = 256;

/// The staging region's bytes.
pub(crate) const REGION_LEN: u64 = 16 << 20;

/// The ring's arithmetic: its spans, oldest first, each with the progress value at which it is
/// free.
pub(crate) struct Ring {
    len: u64,
    spans: VecDeque<Span>,
    /// The number of the front span; spans are numbered in the order they were taken.
    front: u64,
}

struct Span {
    start: u64,
    end: u64,
    at: At,
    /// A host reads its bytes ([`Texture::get_bytes`](crate::Texture::get_bytes)).
    read: bool,
}

/// Where a span's copy is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum At {
    /// Taken: its bytes are being written, or its copy is being recorded.
    Taken,
    /// Its copy is in an upload not yet submitted.
    Recorded,
    /// Its copy is in the submission of this progress value.
    Submitted(u64),
    /// Given up with no copy recorded.
    Done,
}

/// What frees the ring's oldest span, for a caller that finds no room.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Oldest {
    /// The submission of this progress value completing.
    Submitted(u64),
    /// The uploads not yet submitted going, and then completing.
    Pending,
    /// Another thread finishing its call: writing the span's bytes, or reading them.
    Busy,
}

impl Ring {
    pub(crate) fn new(len: u64) -> Ring {
        Ring {
            len,
            spans: VecDeque::new(),
            front: 0,
        }
    }

    /// For the tests: the ring's bytes.
    #[cfg(test)]
    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    /// Frees the spans at the front that are done: given up, or carried by a submission at or
    /// before `completed` with no host reading them.
    pub(crate) fn reclaim(&mut self, completed: u64) {
        while let Some(span) = self.spans.front() {
            let free = !span.read
                && match span.at {
                    At::Done => true,
                    At::Submitted(value) => value <= completed,
                    At::Taken | At::Recorded => false,
                };
            if !free {
                break;
            }
            self.spans.pop_front();
            self.front += 1;
        }
    }

    /// A span of `len` bytes (at most the ring's) at a multiple of [`SPAN_ALIGN`]: its number and
    /// its offset, where there is room.
    pub(crate) fn take(&mut self, len: u64, read: bool) -> Option<(u64, u64)> {
        debug_assert!(len <= self.len);
        // The end of the last span taken, with none live 0.
        let head = self.spans.back().map_or(0, |span| span.end);
        let after = head.next_multiple_of(SPAN_ALIGN);
        let start = match self.spans.front().map(|span| span.start) {
            None => 0,
            // The live spans lie in `tail..head`: after them, else from the start.
            Some(tail) if head > tail => match after.checked_add(len) {
                Some(end) if end <= self.len => after,
                _ if len <= tail => 0,
                _ => return None,
            },
            // The live spans wrap: the room is `head..tail`.
            Some(tail) => match after.checked_add(len) {
                Some(end) if end <= tail => after,
                _ => return None,
            },
        };
        self.spans.push_back(Span {
            start,
            end: start + len,
            at: At::Taken,
            read,
        });
        Some((self.front + self.spans.len() as u64 - 1, start))
    }

    fn span(&mut self, number: u64) -> Option<&mut Span> {
        let index = number.checked_sub(self.front)?;
        self.spans.get_mut(usize::try_from(index).ok()?)
    }

    /// Moves span `number` on to `at`. Nothing for a span no longer live.
    pub(crate) fn set(&mut self, number: u64, at: At) {
        if let Some(span) = self.span(number) {
            span.at = at;
        }
    }

    /// The host no longer reads span `number`.
    pub(crate) fn unread(&mut self, number: u64) {
        if let Some(span) = self.span(number) {
            span.read = false;
        }
    }

    /// What frees the oldest span; `None` with no span live.
    pub(crate) fn oldest(&self) -> Option<Oldest> {
        let span = self.spans.front()?;
        Some(match span.at {
            At::Submitted(value) if !span.read => Oldest::Submitted(value),
            At::Recorded => Oldest::Pending,
            At::Taken | At::Submitted(_) | At::Done => Oldest::Busy,
        })
    }

    /// For the tests: every live span's offsets and where its copy is.
    #[cfg(test)]
    pub(crate) fn live(&self) -> Vec<(u64, u64, At)> {
        (self.spans.iter())
            .map(|span| (span.start, span.end, span.at))
            .collect()
    }
}

/// A ring of host-visible bytes: its buffer, the allocation of its own that the buffer spans, its
/// mapping, and its ring: the device's staging region, of [`REGION_LEN`] bytes.
pub(crate) struct Region {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    /// The allocation's size, at least `len`.
    pub(crate) size: u64,
    host: Mapping,
    len: u64,
    pub(crate) ring: Ring,
}

impl Region {
    /// A region of `len` bytes, as the driver leaves them: each user writes a span before it reads
    /// it.
    ///
    /// Err: what [`memory::allocate`] returns; [`Error::Vulkan`] where the buffer cannot be made,
    /// bound or mapped.
    pub(crate) fn new(core: &Core, len: u64, site: Site) -> Result<Region, Error> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let park = crate::device::lock(&core.park_region).take();
            if let Some(park) = park {
                park.wait();
                park.wait();
            }
        }
        let (buffer, memory, host, size) = host_buffer(core, len, site)?;
        Ok(Region {
            buffer,
            memory,
            size,
            host,
            len,
            ring: Ring::new(len),
        })
    }

    /// The host address of the byte at `offset`, at most the region's length.
    pub(crate) fn host(&self, offset: u64) -> Mapping {
        debug_assert!(offset <= self.len);
        // SAFETY: the mapping spans the region, and `offset` is in it or one past its end.
        Mapping::new(unsafe { self.host.at(offset) })
    }

    /// Frees the region, and its allocation's gauge.
    ///
    /// # Safety
    ///
    /// No GPU work that uses it is pending, and no host reads or writes it.
    pub(crate) unsafe fn free(self, core: &Core) {
        // SAFETY: the caller's; freeing the memory unmaps it.
        unsafe {
            core.device.destroy_buffer(self.buffer, None);
            memory::free(&core.device, self.memory);
        }
        core.counters.fall(Gauge::Blocks);
    }
}

/// Where a copy's bytes are staged.
pub(crate) enum Stage {
    /// Span `number` of the region, of `len` bytes at `offset` in its buffer, which spans its
    /// allocation `memory` of `size` bytes.
    Region {
        number: u64,
        len: u64,
        buffer: vk::Buffer,
        offset: u64,
        host: Mapping,
        memory: vk::DeviceMemory,
        size: u64,
    },
    /// A staging buffer of its own, for a copy larger than the region.
    Own(Arc<Staging>),
}

impl Stage {
    /// The buffer the copy reads or writes.
    pub(crate) fn buffer(&self) -> vk::Buffer {
        match self {
            Stage::Region { buffer, .. } => *buffer,
            Stage::Own(staging) => staging.buffer,
        }
    }

    /// The copy's offset in [`buffer`](Self::buffer).
    pub(crate) fn offset(&self) -> u64 {
        match self {
            Stage::Region { offset, .. } => *offset,
            Stage::Own(_) => 0,
        }
    }

    /// The host address of the copy's first byte.
    pub(crate) fn host(&self) -> NonNull<u8> {
        match self {
            Stage::Region { host, .. } => host.get(),
            Stage::Own(staging) => staging.mapping.get(),
        }
    }

    /// The copy's `len` bytes, widened to whole atoms of `atom` bytes: what the host's writes
    /// before the copy are flushed over, and its reads after it invalidated over
    /// (`crate::coherence`). The memory is mapped whole, of the Shared type.
    pub(crate) fn range(&self, len: u64, atom: u64) -> Option<Range> {
        match self {
            Stage::Region {
                offset,
                memory,
                size,
                ..
            } => Range::widened(*memory, *offset, len, *size, atom),
            Stage::Own(staging) => Range::widened(staging.memory, 0, len, staging.size, atom),
        }
    }
}

/// A host-visible buffer of a copy's bytes, in memory of its own of the Shared type, mapped for
/// its life, for a copy larger than the region, counted in `Gauges::staging_bytes` while it lives.
/// The block-maker thread frees it once its last holder, the upload that copies through it among
/// them, is gone (`crate::memory::Loose::Staging`); from then until that free its allocation's
/// bytes count in `Gauges::unfreed_bytes`.
pub(crate) struct Staging {
    core: Arc<Core>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// The allocation's size, at least `len`.
    size: u64,
    mapping: Mapping,
    pub(crate) len: u64,
}

impl Staging {
    /// A staging buffer of `len` bytes.
    ///
    /// Err: what [`memory::allocate`] returns; [`Error::Vulkan`] where the buffer cannot be made,
    /// bound or mapped.
    pub(crate) fn new(core: &Arc<Core>, len: u64) -> Result<Staging, Error> {
        let (buffer, memory, mapping, size) = host_buffer(core, len, Site::StagingBuffer)?;
        core.counters.rise_by(Gauge::StagingBytes, len);
        Ok(Staging {
            core: Arc::clone(core),
            buffer,
            memory,
            size,
            mapping,
            len,
        })
    }
}

/// A buffer of `len` bytes for copies to and from images, bound to an allocation of its own of the
/// Shared type, mapped whole, its allocation counted at `site`; with the allocation's size.
fn host_buffer(
    core: &Core,
    len: u64,
    site: Site,
) -> Result<(vk::Buffer, vk::DeviceMemory, Mapping, u64), Error> {
    let device = &core.device;
    let info = vk::BufferCreateInfo::default()
        .size(len)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: the device is live.
    let buffer =
        unsafe { device.create_buffer(&info, None) }.map_err(Error::vulkan("vkCreateBuffer"))?;
    // SAFETY: the buffer is the device's.
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(core.memory_type(MemoryClass::Shared));
    // SAFETY: the Shared type serves a buffer of every usage, so one of fewer too.
    let allocated = unsafe {
        memory::allocate(
            device,
            &core.counters,
            core.max_allocations,
            &allocate,
            Some(site),
        )
    };
    let memory = match allocated {
        Ok(memory) => memory,
        Err(error) => {
            // SAFETY: the buffer is unused.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(error);
        }
    };
    // SAFETY: the allocation is the buffer's size, of a type it allows; the memory is
    // host-visible and not mapped.
    let mapped = unsafe {
        device
            .bind_buffer_memory(buffer, memory, 0)
            .map_err(Error::vulkan("vkBindBufferMemory"))
            .and_then(|()| {
                device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .map_err(Error::vulkan("vkMapMemory"))
            })
    };
    let pointer = match mapped {
        Ok(pointer) => pointer,
        Err(error) => {
            // SAFETY: nothing uses them.
            unsafe {
                device.destroy_buffer(buffer, None);
                memory::free(device, memory);
            }
            core.counters.fall(Gauge::Blocks);
            return Err(error);
        }
    };
    // A successful map gives a non-null address.
    let Some(pointer) = NonNull::new(pointer.cast::<u8>()) else {
        // SAFETY: nothing uses them.
        unsafe {
            device.destroy_buffer(buffer, None);
            memory::free(device, memory);
        }
        core.counters.fall(Gauge::Blocks);
        return Err(Error::Vulkan {
            call: "vkMapMemory",
            result: vk::Result::ERROR_MEMORY_MAP_FAILED,
        });
    };
    Ok((buffer, memory, Mapping::new(pointer), requirements.size))
}

impl Drop for Staging {
    fn drop(&mut self) {
        self.core.counters.fall_by(Gauge::StagingBytes, self.len);
        let loose = Loose::Staging {
            buffer: self.buffer,
            memory: self.memory,
            bytes: self.size,
        };
        // SAFETY: its last holder is gone: the upload that copied through it retired, and no
        // reader holds its mapping.
        unsafe { self.core.pool.give_back_loose(loose) };
    }
}

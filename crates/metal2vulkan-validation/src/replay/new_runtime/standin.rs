//! The stand-in for the other API that writes an exported surface's pictures
//! (`docs/REPLAY-STREAM.md`, section 7, "Exported surfaces"). The decoder that wrote them where
//! the stream was recorded is not there on replay, so a Vulkan device of the player's own, on the
//! runtime's instance and physical device (`rt::Device::raw`), takes its place: it imports the
//! surface's handle as one buffer over the whole memory, copies a picture's rows into it from a
//! host-visible staging buffer of its own (or fills it with one byte), releases it to the handle's
//! queue family (`VK_QUEUE_FAMILY_FOREIGN_EXT` for a dma-buf, `VK_QUEUE_FAMILY_EXTERNAL` for an
//! opaque handle) and waits for that work on its own fence, bounded under the hang protocol, as a
//! decoder writes a picture and hands it over. The runtime's own tests stand in for the other API
//! so (its `tests/surface.rs`, a second device of the same physical device). Its writes reach the
//! memory outside every queue of the runtime's, so the runtime's commands see them only through
//! its hand-over of the memory.
//!
//! The module is Linux's and macOS's (the handles are fds): its writes wait under the crate's
//! bounded fence waits (`crate::gpu::wait::vulkan`), which those hosts alone have. Elsewhere the
//! backend's stand-in is the absent one (`super::standin` there), which says why.
//!
//! An opaque handle is imported at the size and memory type it was exported with, as Vulkan asks
//! of an import of the API's own opaque payload, in an allocation dedicated to no buffer: where
//! the driver keeps the stand-in's buffer to a dedicated allocation, the import would have to name
//! a buffer identical to the exporter's, whose create info the export does not give, so the
//! import fails with that reason. A dma-buf is imported into a memory type its fd's query lists,
//! dedicated to the buffer. Either import fails, with its reason, where the stand-in's buffer
//! lists no memory type of the import. The device holds a handle of the runtime's device, so the instance it lives on
//! outlives it, and frees its imports and itself before that handle goes.
//!
//! The device keeps its loader word as the candidate's context does
//! (`candidate`'s `LoaderWord`): recorded as `vkCreateDevice` returns it, and put back before each
//! call the loader serves itself (`vkGetDeviceQueue`, `vkAllocateCommandBuffers`,
//! `vkDestroyDevice`), which a driver that writes over it while reporting a message would fault.

use super::exported::Rows;
use super::videos::VideoHandle;
use crate::candidate::LoaderWord;
use crate::gpu::wait::{self, SubmissionBackend};
use ash::vk;
use metal2vulkan_runtime as rt;
use std::collections::HashMap;

/// The stand-in's buffer over one surface's memory.
struct Import {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// The queue family the stand-in releases the memory to: the handle's.
    family: u32,
}

/// Host-visible memory the stand-in copies pictures from, mapped at each write.
struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    len: u64,
}

/// The stand-in's device, queue and imports.
pub(super) struct StandIn {
    device: ash::Device,
    /// The device's loader word (the module's docs).
    word: LoaderWord,
    queue: vk::Queue,
    family: u32,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    types: vk::PhysicalDeviceMemoryProperties,
    fds: ash::khr::external_memory_fd::Device,
    staging: Option<Staging>,
    /// Each surface's import, by the surface's stream id.
    imports: HashMap<u64, Import>,
    backend: SubmissionBackend,
    /// The runtime's device, whose instance the stand-in's device lives on: held so that the
    /// instance outlives it.
    _runtime: rt::Device,
}

/// `VK_EXT_queue_family_foreign`'s family: a dma-buf's other API.
const FOREIGN: u32 = vk::QUEUE_FAMILY_FOREIGN_EXT;

/// The handle type of an fd `handle`; Err for an NT handle, which no surface of these hosts has
/// (`exported` refuses one before it is made).
fn handle_type(handle: VideoHandle) -> Result<vk::ExternalMemoryHandleTypeFlags, String> {
    match handle {
        VideoHandle::DmaBuf => Ok(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT),
        VideoHandle::OpaqueFd => Ok(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD),
        VideoHandle::OpaqueWin32 => Err("an NT handle, which the stand-in imports none of".into()),
    }
}

impl StandIn {
    /// The stand-in on `runtime`'s instance and physical device: a device of one queue of the
    /// first family that copies, with the external-memory extensions of fds that the physical
    /// device offers. Err where the hang tripwire is set (it is made at a play's first export,
    /// after the play's GPU work began), where the device offers no fd's, or where the device
    /// cannot be made.
    #[expect(
        clippy::disallowed_methods,
        reason = "the stand-in's own device: its queue as vkCreateDevice returns it, its command \
                  buffer and its destruction each after its loader word is put back"
    )]
    pub(super) fn new(runtime: &rt::Device, backend: SubmissionBackend) -> Result<Self, String> {
        crate::gpu::tripwire::refuse_if_tripped()?;
        let raw = runtime.raw();
        let (instance, physical) = (raw.instance, raw.physical_device);
        // SAFETY: the physical device is the instance's, which is live while `runtime` is.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let copies = vk::QueueFlags::TRANSFER | vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let family = (families.iter())
            .position(|f| f.queue_count > 0 && f.queue_flags.intersects(copies))
            .ok_or("no queue family copies")? as u32;
        // SAFETY: as above.
        let offered = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(|error| format!("vkEnumerateDeviceExtensionProperties: {error}"))?;
        let offers = |name: &std::ffi::CStr| {
            (offered.iter()).any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        let needed = ash::khr::external_memory_fd::NAME;
        let optional = [
            ash::ext::external_memory_dma_buf::NAME,
            ash::ext::queue_family_foreign::NAME,
        ];
        if !offers(needed) {
            return Err(format!("the device offers no {needed:?}"));
        }
        let names: Vec<*const std::ffi::c_char> = (std::iter::once(needed))
            .chain(optional.into_iter().filter(|name| offers(name)))
            .map(std::ffi::CStr::as_ptr)
            .collect();
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names);
        // SAFETY: the extensions are the physical device's, and the family one of its families.
        let device = unsafe { instance.create_device(physical, &info, None) }
            .map_err(|error| format!("vkCreateDevice: {error}"))?;
        // SAFETY: the loader just returned the handle; the stand-in destroys it last.
        let word = unsafe { LoaderWord::of_device(device.handle()) };
        let word_back = || {
            // SAFETY: the device is live, and only this thread calls the loader with it.
            unsafe { word.restore() };
        };
        // SAFETY: the device is new, and its one queue of `family` exists; nothing has reported
        // on the device since its word was recorded.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let made = (|| {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            // SAFETY: the device is live.
            let pool = unsafe { device.create_command_pool(&pool_info, None) }?;
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            word_back();
            // SAFETY: the pool is the device's.
            let command = match unsafe { device.allocate_command_buffers(&allocate) } {
                Ok(buffers) => buffers[0],
                Err(error) => {
                    // SAFETY: nothing of the pool is in use.
                    unsafe { device.destroy_command_pool(pool, None) };
                    return Err(error);
                }
            };
            // SAFETY: the device is live.
            match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
                Ok(fence) => Ok((pool, command, fence)),
                Err(error) => {
                    // SAFETY: nothing of the pool is in use.
                    unsafe { device.destroy_command_pool(pool, None) };
                    Err(error)
                }
            }
        })();
        let (pool, command, fence) = match made {
            Ok(made) => made,
            Err(error) => {
                word_back();
                // SAFETY: nothing of the device is in use.
                unsafe { device.destroy_device(None) };
                return Err(format!("the stand-in's command pool or fence: {error}"));
            }
        };
        // SAFETY: as above.
        let types = unsafe { instance.get_physical_device_memory_properties(physical) };
        Ok(StandIn {
            fds: ash::khr::external_memory_fd::Device::new(instance, &device),
            device,
            word,
            queue,
            family,
            pool,
            command,
            fence,
            types,
            staging: None,
            imports: HashMap::new(),
            backend,
            _runtime: runtime.clone(),
        })
    }

    /// The lowest memory type of `bits` with `flags`.
    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        let types = &self.types.memory_types[..self.types.memory_type_count as usize];
        (0..types.len() as u32)
            .find(|&at| bits & (1 << at) != 0 && types[at as usize].property_flags.contains(flags))
    }

    /// Imports `export`, of `handle`, as surface `surface`'s buffer over its whole memory.
    pub(super) fn import(
        &mut self,
        surface: u64,
        handle: VideoHandle,
        export: &rt::Export,
    ) -> Result<(), String> {
        let kind = handle_type(handle)?;
        let len = export.size;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
        let info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: the device is live; the buffer's handle type is one its extensions import.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|error| format!("the import's vkCreateBuffer: {error}"))?;
        let memory = self.import_memory(buffer, handle, kind, export);
        let memory = match memory {
            Ok(memory) => memory,
            Err(why) => {
                // SAFETY: nothing uses the buffer.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(why);
            }
        };
        // SAFETY: the memory is the buffer's import, at least its size.
        if let Err(error) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: nothing uses either.
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("the import's vkBindBufferMemory: {error}"));
        }
        let family = match handle {
            VideoHandle::DmaBuf => FOREIGN,
            VideoHandle::OpaqueFd | VideoHandle::OpaqueWin32 => vk::QUEUE_FAMILY_EXTERNAL,
        };
        let import = Import {
            buffer,
            memory,
            family,
        };
        if let Some(old) = self.imports.insert(surface, import) {
            self.free(old);
        }
        Ok(())
    }

    /// The memory of `export`'s import, an fd of `kind`, for `buffer` (the module's docs).
    fn import_memory(
        &self,
        buffer: vk::Buffer,
        handle: VideoHandle,
        kind: vk::ExternalMemoryHandleTypeFlags,
        export: &rt::Export,
    ) -> Result<vk::DeviceMemory, String> {
        use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
        let mut dedicated_needs = vk::MemoryDedicatedRequirements::default();
        let mut needs2 = vk::MemoryRequirements2::default().push_next(&mut dedicated_needs);
        let asked = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        // SAFETY: the buffer is live.
        unsafe {
            (self.device).get_buffer_memory_requirements2(&asked, &mut needs2);
        }
        let needs = needs2.memory_requirements;
        let required = dedicated_needs.requires_dedicated_allocation == vk::TRUE;
        let opaque = handle != VideoHandle::DmaBuf;
        if opaque && needs.size > export.size {
            return Err(format!(
                "the import's buffer needs {} bytes, past the export's {}",
                needs.size, export.size
            ));
        }
        // A buffer the driver keeps to a dedicated allocation names it in the import
        // (`VUID-vkBindBufferMemory-buffer-01444`), and an opaque fd's dedicated import must name a
        // buffer identical to the exporter's (`VUID-VkMemoryDedicatedAllocateInfo-buffer-01879`),
        // whose create info the export does not give.
        if opaque && required {
            return Err(
                "the driver keeps the import's buffer to a dedicated allocation, which an \
                        opaque fd's import may name only with a buffer identical to the \
                        exporter's, whose create info the export does not give"
                    .into(),
            );
        }
        let (size, index) = match opaque {
            true => (export.size, export.memory_type),
            false => {
                let mut properties = vk::MemoryFdPropertiesKHR::default();
                // SAFETY: the fd is a dma-buf the runtime's device exported.
                unsafe {
                    (self.fds).get_memory_fd_properties(
                        kind,
                        export.handle.as_raw_fd(),
                        &mut properties,
                    )
                }
                .map_err(|error| format!("vkGetMemoryFdPropertiesKHR: {error}"))?;
                let bits = properties.memory_type_bits & needs.memory_type_bits;
                let index = match bits & (1 << export.memory_type) {
                    0 if bits == 0 => return Err("no memory type takes the dma-buf".into()),
                    0 => bits.trailing_zeros(),
                    _ => export.memory_type,
                };
                (export.size.max(needs.size), index)
            }
        };
        // The buffer binds only memory of a type it lists (`VUID-vkBindBufferMemory-memory-01035`).
        if needs.memory_type_bits & (1 << index) == 0 {
            return Err(format!(
                "the export's memory type {index} is none of the import's buffer's (bits {:#x})",
                needs.memory_type_bits
            ));
        }
        let fd = (export.handle.try_clone())
            .map_err(|error| format!("a new fd of the export: {error}"))?
            .into_raw_fd();
        let mut import = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(kind)
            .fd(fd);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(index)
            .push_next(&mut import);
        // A dma-buf's import is dedicated to the buffer; an opaque fd's never is (above).
        if !opaque {
            info = info.push_next(&mut dedicated_info);
        }
        // SAFETY: an import of the fd, of the type and size the module's docs name; a successful
        // import owns the fd, a failed one leaves it the caller's.
        unsafe { self.device.allocate_memory(&info, None) }.map_err(|error| {
            // SAFETY: the fd is ours again, and nothing else holds it.
            drop(unsafe { OwnedFd::from_raw_fd(fd) });
            format!("the import's vkAllocateMemory: {error}")
        })
    }

    /// Whether surface `surface` has an import.
    pub(super) fn imported(&self, surface: u64) -> bool {
        self.imports.contains_key(&surface)
    }

    /// Staging memory of at least `len` bytes: its buffer and memory.
    fn staging(&mut self, len: u64) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        if let Some(staging) = &self.staging {
            if staging.len >= len {
                return Ok((staging.buffer, staging.memory));
            }
        }
        if let Some(old) = self.staging.take() {
            // SAFETY: the fence wait after each write leaves no command using it.
            unsafe {
                self.device.destroy_buffer(old.buffer, None);
                self.device.free_memory(old.memory, None);
            }
        }
        let len = len.next_power_of_two();
        let info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is live.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|error| format!("the staging vkCreateBuffer: {error}"))?;
        // SAFETY: the buffer is live.
        let needs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(index) = self.memory_type(needs.memory_type_bits, flags) else {
            // SAFETY: nothing uses the buffer.
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err("no host-visible coherent memory type takes the staging buffer".into());
        };
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(index);
        let made = (|| {
            // SAFETY: an allocation of the buffer's size in a type it lists.
            let memory = unsafe { self.device.allocate_memory(&info, None) }?;
            // SAFETY: the memory is the buffer's size, and unbound.
            match unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
                Ok(()) => Ok(memory),
                Err(error) => {
                    // SAFETY: nothing uses the memory.
                    unsafe { self.device.free_memory(memory, None) };
                    Err(error)
                }
            }
        })();
        let memory = match made {
            Ok(memory) => memory,
            Err(error) => {
                // SAFETY: nothing uses the buffer.
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(format!("the staging memory: {error}"));
            }
        };
        self.staging = Some(Staging {
            buffer,
            memory,
            len,
        });
        Ok((buffer, memory))
    }

    /// Writes `planes`' rows into surface `surface`'s memory, then releases it to its handle's
    /// queue family, and waits for that work.
    pub(super) fn write(&mut self, surface: u64, planes: &[Rows<'_>]) -> Result<(), String> {
        let len: u64 = planes
            .iter()
            .map(|&(_, _, _, bytes)| bytes.len() as u64)
            .sum();
        let (staging, memory) = self.staging(len.max(4))?;
        let flags = vk::MemoryMapFlags::empty();
        // SAFETY: the memory is host-visible and unmapped, and no command uses it: each write
        // waits for its fence.
        let mapped = unsafe { self.device.map_memory(memory, 0, vk::WHOLE_SIZE, flags) }
            .map_err(|error| format!("the staging vkMapMemory: {error}"))?
            .cast::<u8>();
        let mut regions = Vec::new();
        let mut at = 0u64;
        for &(offset, pitch, row, bytes) in planes {
            // SAFETY: the mapping is at least `len` bytes long.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(at as usize), bytes.len());
            }
            let rows = bytes.len() as u64 / row.max(1);
            regions.extend((0..rows).map(|y| vk::BufferCopy {
                src_offset: at + y * row,
                dst_offset: offset + y * pitch,
                size: row,
            }));
            at += bytes.len() as u64;
        }
        // SAFETY: the memory is mapped; its coherent type needs no flush.
        unsafe { self.device.unmap_memory(memory) };
        self.record(surface, |device, command, import| {
            if !regions.is_empty() {
                // SAFETY: the command buffer is recording; both buffers are live, the regions lie
                // in each.
                unsafe { device.cmd_copy_buffer(command, staging, import, &regions) };
            }
        })
    }

    /// Fills surface `surface`'s whole memory with `byte`, then releases it as [`write`] does.
    ///
    /// [`write`]: Self::write
    pub(super) fn fill(&mut self, surface: u64, byte: u8) -> Result<(), String> {
        let word = u32::from_ne_bytes([byte; 4]);
        self.record(surface, |device, command, import| {
            // SAFETY: the command buffer is recording; the buffer is live and a transfer
            // destination.
            unsafe { device.cmd_fill_buffer(command, import, 0, vk::WHOLE_SIZE, word) };
        })
    }

    /// Records `commands` into the stand-in's command buffer, then the release of surface
    /// `surface`'s buffer to its handle's queue family; submits it and waits.
    fn record(
        &mut self,
        surface: u64,
        commands: impl FnOnce(&ash::Device, vk::CommandBuffer, vk::Buffer),
    ) -> Result<(), String> {
        let import = self
            .imports
            .get(&surface)
            .ok_or("no import of the surface")?;
        let (buffer, to) = (import.buffer, import.family);
        let device = &self.device;
        let command = self.command;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer is not in use: each submission's fence was waited for.
        unsafe { device.begin_command_buffer(command, &begin) }
            .map_err(|error| format!("vkBeginCommandBuffer: {error}"))?;
        commands(device, command, buffer);
        let release = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .src_queue_family_index(self.family)
            .dst_queue_family_index(to)
            .buffer(buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        // SAFETY: the command buffer is recording; the barrier releases the live import, whose
        // family's extension the device enabled (a dma-buf's foreign family with its export).
        unsafe {
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &release,
                &[],
            );
        }
        // SAFETY: the command buffer is recording.
        unsafe { device.end_command_buffer(command) }
            .map_err(|error| format!("vkEndCommandBuffer: {error}"))?;
        let commands = [command];
        let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
        // SAFETY: the fence is unsignaled (reset after each wait), the command buffer executable.
        unsafe { device.queue_submit(self.queue, &submit, self.fence) }
            .map_err(|error| format!("vkQueueSubmit: {error}"))?;
        let operation = "the replay stand-in's write into an exported surface";
        wait::vulkan::wait_for_fence(device, self.fence, self.backend, operation)?;
        // SAFETY: the fence's submission has completed.
        unsafe { device.reset_fences(&[self.fence]) }
            .map_err(|error| format!("vkResetFences: {error}"))?;
        Ok(())
    }

    /// Frees surface `surface`'s import, where it has one.
    pub(super) fn forget(&mut self, surface: u64) {
        if let Some(import) = self.imports.remove(&surface) {
            self.free(import);
        }
    }

    fn free(&self, import: Import) {
        // SAFETY: each write waited for its fence, so no command uses the import.
        unsafe {
            self.device.destroy_buffer(import.buffer, None);
            self.device.free_memory(import.memory, None);
        }
    }
}

impl Drop for StandIn {
    #[expect(
        clippy::disallowed_methods,
        reason = "the stand-in's one vkDestroyDevice, after its loader word is put back"
    )]
    fn drop(&mut self) {
        // Each write waited for its fence, so the queue is idle; the drain bounds the wait all the
        // same. A device whose drain fails is leaked rather than destroyed.
        if wait::vulkan::drain_queue(&self.device, self.queue, self.backend).is_err() {
            return;
        }
        let imports: Vec<Import> = self.imports.drain().map(|(_, import)| import).collect();
        for import in imports {
            self.free(import);
        }
        // SAFETY: the queue is idle and nothing else holds these.
        unsafe {
            if let Some(staging) = self.staging.take() {
                self.device.destroy_buffer(staging.buffer, None);
                self.device.free_memory(staging.memory, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
            self.word.restore();
            self.device.destroy_device(None);
        }
    }
}

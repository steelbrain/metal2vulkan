//! Exports: a block of device memory the consumer shares with another API through a handle
//! ([`Device::new_exported_block`]), such as a video decoder that writes decoded frames into it.
//! Metal has no counterpart, as it has none of presenting: the consumer's own path.
//!
//! The form is one: an allocation of its own, dedicated to its one buffer
//! (`VkMemoryDedicatedAllocateInfo`), never a place in a pooled block. Vulkan lets a driver
//! require a dedicated allocation for an export (`VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT`),
//! so this is the form every driver takes, and what exportable memory costs a submission falls on
//! these allocations alone. A handle type is offered where the device lists its extensions and its
//! buffers export it (`vkGetPhysicalDeviceExternalBufferProperties`), and refused elsewhere.

use crate::block::Block;
use crate::counters::Part;
use crate::device::Device;
use crate::error::{Error, Limit, Refusal};
use crate::floor;
use crate::handed::{Aliases, Handed};
use crate::memory::{self, Own};
use ash::vk;
use std::ffi::CStr;
use std::sync::Arc;

/// No Metal counterpart: the handle an export gives ([`Device::new_exported_block`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExportHandle {
    /// An opaque fd (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`), on a Unix host: another
    /// API of the same device and driver imports it, the NVIDIA decoder's route among them.
    OpaqueFd,
    /// A Linux dma-buf fd (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`), on a Unix host:
    /// another driver imports it, VA-API's decoders among them.
    DmaBuf,
    /// An NT handle (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT`), on a Windows host.
    OpaqueWin32,
}

impl ExportHandle {
    pub(crate) const ALL: [ExportHandle; 3] = [
        ExportHandle::OpaqueFd,
        ExportHandle::DmaBuf,
        ExportHandle::OpaqueWin32,
    ];

    pub(crate) fn vk(self) -> vk::ExternalMemoryHandleTypeFlags {
        match self {
            ExportHandle::OpaqueFd => vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
            ExportHandle::DmaBuf => vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            ExportHandle::OpaqueWin32 => vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32,
        }
    }

    /// The device extensions that give it.
    fn extensions(self) -> &'static [&'static CStr] {
        match self {
            ExportHandle::OpaqueFd => &[ash::khr::external_memory_fd::NAME],
            ExportHandle::DmaBuf => &[
                ash::khr::external_memory_fd::NAME,
                ash::ext::external_memory_dma_buf::NAME,
            ],
            ExportHandle::OpaqueWin32 => &[ash::khr::external_memory_win32::NAME],
        }
    }

    /// Whether the other side of its handle is another driver, whose ownership transfers name
    /// the foreign queue family (`VK_QUEUE_FAMILY_FOREIGN_EXT`): a dma-buf's. An opaque handle is
    /// imported by the same device and driver, which `VK_QUEUE_FAMILY_EXTERNAL` names.
    pub(crate) fn foreign(self) -> bool {
        self == ExportHandle::DmaBuf
    }

    /// The queue family an ownership transfer names as the other side of its handle.
    pub(crate) fn family(self) -> u32 {
        match self.foreign() {
            true => vk::QUEUE_FAMILY_FOREIGN_EXT,
            false => vk::QUEUE_FAMILY_EXTERNAL,
        }
    }
}

/// No Metal counterpart: an exported block's memory as another API imports it
/// ([`Device::new_exported_block`]).
#[non_exhaustive]
#[derive(Debug)]
pub struct Export {
    /// A new handle of the memory, the consumer's own to close: an fd on a Unix host.
    #[cfg(unix)]
    pub handle: std::os::fd::OwnedFd,
    /// A new handle of the memory, the consumer's own to close: an NT handle on a Windows host.
    #[cfg(windows)]
    pub handle: std::os::windows::io::OwnedHandle,
    /// The allocation's size, at least the block's length, which an import of the handle names
    /// (`VkMemoryAllocateInfo::allocationSize`).
    pub size: u64,
    /// The index of the memory type it is in, the device's Private type, which a Vulkan import of
    /// an opaque handle names again.
    pub memory_type: u32,
}

/// What the device exports, read once as it is made.
pub(crate) struct Exports {
    /// Whether the device exports each handle, by its place in [`ExportHandle::ALL`].
    offered: [bool; 3],
    /// Whether `VK_EXT_queue_family_foreign` is enabled, which a dma-buf's export needs.
    pub(crate) foreign: bool,
    /// Whether `VK_EXT_image_drm_format_modifier` is enabled, which a dma-buf's surface in place
    /// needs ([`Device::new_exported_surface`]).
    pub(crate) modifiers: bool,
    /// `VK_KHR_external_memory_fd`, where it is enabled.
    #[cfg(unix)]
    fd: Option<ash::khr::external_memory_fd::Device>,
    /// `VK_EXT_image_drm_format_modifier`, where it is enabled: the modifier the driver chose
    /// for a dma-buf surface's image of the consumer's modifiers.
    #[cfg(unix)]
    drm: Option<ash::ext::image_drm_format_modifier::Device>,
    /// `VK_KHR_external_memory_win32`, where it is enabled.
    #[cfg(windows)]
    win32: Option<ash::khr::external_memory_win32::Device>,
    /// `VK_KHR_external_semaphore_fd`, where it is enabled and a binary semaphore imports a Linux
    /// sync file (`vkGetPhysicalDeviceExternalSemaphoreProperties` of
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT`, importable): the waits for a surface's
    /// release points ([`Surface::wait_for_release`](crate::Surface::wait_for_release)).
    #[cfg(target_os = "linux")]
    pub(crate) sync_file: Option<ash::khr::external_semaphore_fd::Device>,
}

impl Exports {
    /// What `device`, made from `physical` with `extensions` enabled, exports: each handle this
    /// host has whose extensions are enabled and that the device's buffers of the floor's usage
    /// export.
    ///
    /// # Safety
    ///
    /// `physical` is `instance`'s, of Vulkan 1.3, and `device` was made from it.
    pub(crate) unsafe fn new(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &ash::Device,
        extensions: &[&CStr],
    ) -> Exports {
        let enabled = |name: &CStr| extensions.contains(&name);
        let exportable = |handle: ExportHandle| {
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
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        };
        let host = |handle: ExportHandle| match handle {
            ExportHandle::OpaqueFd | ExportHandle::DmaBuf => cfg!(unix),
            ExportHandle::OpaqueWin32 => cfg!(windows),
        };
        let offered = ExportHandle::ALL.map(|handle| {
            host(handle)
                && handle.extensions().iter().all(|&name| enabled(name))
                && exportable(handle)
        });
        Exports {
            offered,
            foreign: enabled(ash::ext::queue_family_foreign::NAME),
            modifiers: enabled(ash::ext::image_drm_format_modifier::NAME),
            #[cfg(unix)]
            fd: enabled(ash::khr::external_memory_fd::NAME)
                .then(|| ash::khr::external_memory_fd::Device::new(instance, device)),
            #[cfg(unix)]
            drm: enabled(ash::ext::image_drm_format_modifier::NAME)
                .then(|| ash::ext::image_drm_format_modifier::Device::new(instance, device)),
            #[cfg(windows)]
            win32: enabled(ash::khr::external_memory_win32::NAME)
                .then(|| ash::khr::external_memory_win32::Device::new(instance, device)),
            #[cfg(target_os = "linux")]
            sync_file: (enabled(ash::khr::external_semaphore_fd::NAME) && {
                let info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
                let mut properties = vk::ExternalSemaphoreProperties::default();
                // SAFETY: the caller's; the info names a binary semaphore, as no type info
                // chains.
                unsafe {
                    instance.get_physical_device_external_semaphore_properties(
                        physical,
                        &info,
                        &mut properties,
                    )
                };
                (properties.external_semaphore_features)
                    .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE)
            })
            .then(|| ash::khr::external_semaphore_fd::Device::new(instance, device)),
        }
    }

    /// Whether the device exports `handle`.
    pub(crate) fn offers(&self, handle: ExportHandle) -> bool {
        let at = ExportHandle::ALL.iter().position(|&h| h == handle);
        at.is_some_and(|at| self.offered[at])
    }
}

impl Device {
    /// No Metal counterpart: a block of Private memory of `len` bytes rounded up to 64 KiB, as a
    /// take's are ([`Device::take_block`]), for the consumer to place buffers in, whose memory it
    /// shares with another API through `handle`'s kind of handle: a video decoder that writes
    /// frames into it, for one. The block is one allocation of its own, dedicated to the one
    /// buffer that spans it, never a place in a pooled block, and exportable as `handle` alone.
    /// Its bytes are undefined, as a taken block's are.
    ///
    /// It is offered where the device lists the handle's extensions (`VK_KHR_external_memory_fd`
    /// for an opaque fd; with it `VK_EXT_external_memory_dma_buf` for a dma-buf;
    /// `VK_KHR_external_memory_win32` for an NT handle), which device creation enables where
    /// listed, and its buffers export the handle (`vkGetPhysicalDeviceExternalBufferProperties`).
    /// A dma-buf also needs `VK_EXT_queue_family_foreign`: the other side of a dma-buf is another
    /// driver, which an ownership transfer names as the foreign queue family
    /// (`VUID-VkBufferMemoryBarrier2-srcQueueFamilyIndex-09099`). The memory is in the device's
    /// Private type.
    ///
    /// With the block comes the [`Export`]: a new handle of the memory (`vkGetMemoryFdKHR`,
    /// `vkGetMemoryWin32HandleKHR`), the consumer's to close, and what an import of it names: the
    /// allocation's size and its memory type. The block lives until its last handle and its last
    /// buffer, command buffer or upload are gone; the block-maker thread then frees its memory.
    /// What another API reads or writes through an import of it after that is undefined, as
    /// Vulkan leaves it; an import may outlive the block unused. Each export is one
    /// `VkDeviceMemory` allocation and counts against the device's `maxMemoryAllocationCount`;
    /// [`Gauges::exports`](crate::Gauges::exports) counts those live.
    ///
    /// No image is made in its memory, which is dedicated to its buffer
    /// (`VUID-vkBindImageMemory-memory-10926`): a texture over a buffer in it is copied, as over
    /// host memory's import ([`Buffer::new_texture`](crate::Buffer::new_texture)), and it is no
    /// heap's memory ([`Device::new_heap_texture`]). The block's handle states no device address
    /// ([`BlockInfo::gpu_address`](crate::BlockInfo::gpu_address) is `None`): an address of its
    /// memory goes out only as [`Buffer::gpu_address`](crate::Buffer::gpu_address) of a buffer in
    /// it, which counts in
    /// [`Metrics::exported_blocks_addressed`](crate::Metrics::exported_blocks_addressed).
    ///
    /// The call makes no submission and waits for nothing. The block is the runtime's until its
    /// making, the release of its buffer to the other API's queue family in one barrier, at the
    /// head of the runtime's submission that carries the next commit, ahead of every command
    /// buffer committed after the make. The other API's first access waits for that submission
    /// ([`Block::wait_until_ready`]), which has it go at once where none has. From then the other
    /// API owns the block between the runtime's submissions: each `vkQueueSubmit2` that uses it
    /// acquires it at its head and releases it at its end
    /// ([`Block::external_writes_done`]).
    ///
    /// Err: [`Limit::NoExport`] where the device does not export the handle;
    /// [`Limit::ExportType`] for a dma-buf on a device without the foreign queue family, or where
    /// the buffer's memory requirements do not list the Private type;
    /// [`Limit::BlockLen`] past the device's longest allocation or
    /// buffer; [`Limit::MemoryAllocations`];
    /// [`Error::Vulkan`] where the buffer, the
    /// allocation, its binding, the handle or the upload's command buffer fails;
    /// [`Error::Quiesced`].
    pub fn new_exported_block(
        &self,
        handle: ExportHandle,
        len: u64,
    ) -> Result<(Block, Export), Error> {
        self.exported_block(handle, len, None)
    }

    /// [`Device::new_exported_block`], the block's memory joined to `aliases` where given: a
    /// copy-form surface's, whose release points the block's hand-overs wait for
    /// (`crate::release`).
    pub(crate) fn exported_block(
        &self,
        handle: ExportHandle,
        len: u64,
        aliases: Option<Arc<Aliases>>,
    ) -> Result<(Block, Export), Error> {
        let started = crate::host_time();
        let core = self.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        if !core.exports.offers(handle) {
            return Err(Error::Limit(Limit::NoExport { handle }));
        }
        if handle.foreign() && !core.exports.foreign {
            return Err(Error::Limit(Limit::ExportType {
                handle,
                listed: None,
            }));
        }
        // SAFETY: the device's buffers export `handle`, its extensions enabled.
        let (memory, size) = unsafe { memory::export(core, len, handle) }?;
        let info = memory.info();
        let raw = memory.device_memory();
        let claiming = crate::host_time();
        let mut made = memory::Block::new(memory, Arc::clone(core));
        made.aliases = aliases;
        let block = Block::claim(core, info, made);
        // Its buffer goes to the other API in the next commit's submission, which the make does
        // not wait for: the consumer waits for it on its own thread (`Block::wait_until_ready`).
        let (_, made) = block.held()?;
        if let Some(aliases) = &made.aliases {
            aliases.join(&Handed::Block(Arc::clone(&made)));
        }
        block.set_ready(core.work.create(core, &[Handed::Block(made)])?);
        let exporting = crate::host_time();
        (core.counters).timed(Part::ExportClaim, size, exporting - claiming, false);
        // A failure here gives the block back with its memory as `block` drops.
        let handle = core.exports.handle(raw, handle)?;
        let exported = crate::host_time();
        (core.counters).timed(Part::ExportHandle, size, exported - exporting, false);
        let export = Export {
            handle,
            size,
            memory_type: core.memory_type(crate::MemoryClass::Private),
        };
        (core.counters).timed(Part::ExportMake, size, exported - started, true);
        Ok((block, export))
    }
}

impl Block {
    /// No Metal counterpart: the other API's writes into this exported block
    /// ([`Device::new_exported_block`]) are done, and the runtime's commands may now read them.
    /// The consumer calls it once the other API's work that wrote the block has completed (its
    /// own wait on the decoder, for one), and before it commits the command buffers that read
    /// what it wrote.
    ///
    /// The call records nothing and waits for nothing: each `vkQueueSubmit2` that uses the block
    /// acquires it from the other API's queue family at its head and releases it to that family
    /// at its end ([`Metrics::external_acquires`](crate::Metrics::external_acquires),
    /// [`Metrics::external_releases`](crate::Metrics::external_releases)), whether the call
    /// comes before or after the commit. It marks what the other API wrote on the host side
    /// alone: each texture over a buffer in the block in an image of its own
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture)) takes the block's bytes again
    /// before its next use.
    ///
    /// Err: [`Refusal::NotExported`] for a block that is not exported;
    /// [`Refusal::InScheduledHandler`] in a scheduled handler; [`Error::Quiesced`].
    pub fn external_writes_done(&self) -> Result<(), Error> {
        crate::command::not_in_scheduled_handler()?;
        let (core, block) = self.held()?;
        if !matches!(block.memory.own, Some(Own::Export { .. })) {
            return Err(Error::Refused(Refusal::NotExported { block: self.id }));
        }
        // The other API's writes change the bytes of the textures over the block
        // (`crate::over::PrivateOvers`).
        core.work
            .private_changed(block.memory.id, (0, block.memory.len));
        Ok(())
    }

    /// No Metal counterpart: waits until this exported block ([`Device::new_exported_block`]) is
    /// the other API's to access, on the calling thread, the consumer's own. Metal has no such
    /// wait, as it has no exports. The twin of
    /// [`Surface::wait_until_ready`](crate::Surface::wait_until_ready).
    ///
    /// The block is the runtime's until its making: the release of its buffer to the other API's
    /// queue family, which [`Device::new_exported_block`] records for the runtime's first
    /// submission after the make and does not wait for. The other API's first access of the
    /// block comes after the making. The call has that submission go at once where it is not yet
    /// made, so it returns with no command buffer committed, and returns once the making has
    /// completed: once that submission has, where it went before the call; else once the batch
    /// at its head that carries the making and the uploads has, ahead of the command buffers of
    /// a group that goes in it, which the call does not wait for (where an upload in that batch
    /// uses memory another API shares, the batch is a part of its own, which acquires that
    /// memory). The runtime's own commands need no such wait: the making goes ahead of every command buffer
    /// committed after the make. Each call counts in
    /// [`Metrics::surface_waits`](crate::Metrics::surface_waits), with its time and the
    /// submissions it waited for.
    ///
    /// Err: [`Refusal::NotExported`] for a block that is not exported;
    /// [`Refusal::InScheduledHandler`] in a scheduled handler; [`Error::Quiesced`];
    /// [`Error::Vulkan`] where the device is lost first or the progress semaphore cannot be read.
    pub fn wait_until_ready(&self) -> Result<(), Error> {
        crate::command::not_in_scheduled_handler()?;
        let (core, _) = self.held()?;
        let Some(ready) = self.ready() else {
            return Err(Error::Refused(Refusal::NotExported { block: self.id }));
        };
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let (waited, submissions) = core.work.wait_ready(&core, &ready)?;
        core.counters.surface_wait(waited, submissions);
        Ok(())
    }
}

impl Exports {
    /// `VK_KHR_external_memory_fd`, where it is enabled.
    #[cfg(unix)]
    pub(crate) fn fds(&self) -> Option<&ash::khr::external_memory_fd::Device> {
        self.fd.as_ref()
    }

    /// `VK_EXT_image_drm_format_modifier`, where it is enabled.
    #[cfg(unix)]
    pub(crate) fn drm(&self) -> Option<&ash::ext::image_drm_format_modifier::Device> {
        self.drm.as_ref()
    }

    /// A new fd of `memory`, exported as `handle`.
    #[cfg(unix)]
    pub(crate) fn handle(
        &self,
        memory: vk::DeviceMemory,
        handle: ExportHandle,
    ) -> Result<std::os::fd::OwnedFd, Error> {
        use std::os::fd::FromRawFd;
        let fds = (self.fd.as_ref()).ok_or(Error::Limit(Limit::NoExport { handle }))?;
        let info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(handle.vk());
        // SAFETY: the extension is enabled; the memory is live and exportable as `handle`.
        let fd = unsafe { fds.get_memory_fd(&info) }.map_err(Error::vulkan("vkGetMemoryFdKHR"))?;
        // SAFETY: the call made the fd, which no one else owns.
        Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
    }

    /// `VK_KHR_external_memory_win32`, where it is enabled.
    #[cfg(windows)]
    pub(crate) fn win32(&self) -> Option<&ash::khr::external_memory_win32::Device> {
        self.win32.as_ref()
    }

    /// A new NT handle of `memory`, exported as `handle`.
    #[cfg(windows)]
    pub(crate) fn handle(
        &self,
        memory: vk::DeviceMemory,
        handle: ExportHandle,
    ) -> Result<std::os::windows::io::OwnedHandle, Error> {
        use std::os::windows::io::{FromRawHandle, OwnedHandle, RawHandle};
        let handles = (self.win32.as_ref()).ok_or(Error::Limit(Limit::NoExport { handle }))?;
        let info = vk::MemoryGetWin32HandleInfoKHR::default()
            .memory(memory)
            .handle_type(handle.vk());
        // SAFETY: the extension is enabled; the memory is live and exportable as `handle`.
        let raw = unsafe { handles.get_memory_win32_handle(&info) }
            .map_err(Error::vulkan("vkGetMemoryWin32HandleKHR"))?;
        // SAFETY: the call made the handle, which no one else owns.
        Ok(unsafe { OwnedHandle::from_raw_handle(raw as RawHandle) })
    }
}

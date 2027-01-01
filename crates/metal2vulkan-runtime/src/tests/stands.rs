//! What the device tests set on a device in place of its driver's, its queries' or the process's own
//! answers, and what they read of it ([`Stands`]). It exists in device test builds alone, as every
//! read of it in product code does.

use crate::device::lock;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// A device's stand-ins, each with no effect until a test sets it (`crate::device::Core`'s
/// `stands`).
#[derive(Default)]
pub(crate) struct Stands {
    /// Whether the device was lost, however it was told (`complete::lose` sets it): what a test
    /// reads of it once the device is gone.
    pub(crate) lost: Arc<AtomicBool>,
    /// How many more Private allocations of the Private type fail as out of device memory, before
    /// the driver is called.
    pub(crate) fail_private: AtomicU32,
    /// How many more Shared allocations of the Shared type fail as out of host memory, before the
    /// driver is called.
    pub(crate) fail_shared: AtomicU32,
    /// How many more makes of a buffer on memory of its own (`crate::own_buffer::OwnBuffer::make`)
    /// fail out of device memory, before the driver is called, by what it is for
    /// (`OwnKind::place`).
    pub(crate) fail_own: [AtomicU32; 5],
    /// Where nonzero, the count of live allocations the pool's allocations and textures'
    /// allocations of their own are held to (`memory::allocate_spilling`), in place of
    /// `Core::max_allocations` where it is lower: their stand-in for a device at
    /// its `maxMemoryAllocationCount`.
    pub(crate) allocation_cap: AtomicU32,
    /// How many more begins of a command buffer's recording (`command::Building::begin`) fail as
    /// `vkBeginCommandBuffer` out of host memory, before the driver is called.
    pub(crate) fail_begins: AtomicU32,
    /// How many more begins of a transient resolve's secondary command buffer
    /// (`record::next_secondary`) fail out of device memory in place of the driver's calls.
    pub(crate) fail_secondary_begins: AtomicU32,
    /// How many more ends of one (`record::end_secondary`) do.
    pub(crate) fail_secondary_ends: AtomicU32,
    /// The segments' command buffers whose commands ended (`command::Building::close`).
    pub(crate) segment_ends: AtomicU64,
    /// How many more of those ends answer out of device memory, whatever the driver did.
    pub(crate) fail_segment_ends: AtomicU32,
    /// How many more ends of a segment's copies that go ahead of it (`crate::joined`) fail, out
    /// of device memory, in place of the driver's calls.
    pub(crate) fail_ahead_ends: AtomicU32,
    /// How many more host waits on what the GPU has pending (the device's idle wait, an import's
    /// bind wait, a wait for a batch's progress value) fail as out of host memory, before the
    /// driver is called.
    pub(crate) fail_waits: AtomicU32,
    /// How many more of the completion thread's GPU waits (its `vkWaitSemaphores` of no timeout)
    /// fail as out of host memory once the driver's call returned, which loses the device as the
    /// driver's failure would.
    pub(crate) fail_gpu_waits: AtomicU32,
    /// The runtime's own submission that asks whether the device is lost (`Settle::ask`) answers
    /// `VK_ERROR_DEVICE_LOST`, in place of the driver's call.
    pub(crate) lose_asks: AtomicBool,
    /// Every timeline semaphore answers as a lost device's driver may, while the device runs: a
    /// wait of timeout 0 succeeds, one the completion thread is in does at its next poll, and the
    /// counter reads 2^64-1. On a CPU device the timestamps of
    /// work not yet run read as not available too, as a GPU's do unaided.
    pub(crate) lost_answers: AtomicBool,
    /// What the reads of the timestamps of the command buffers in flight at a loss
    /// (`times::Pair::written`) answer in place of the driver, the first first: whether the start
    /// and the end are written, or the call's failure.
    pub(crate) loss_reads: Mutex<VecDeque<Result<(bool, bool), ash::vk::Result>>>,
    /// Past those, the driver is asked on a CPU device too, whose call waits for the device to be
    /// idle, which work a test holds never is: there, else, neither is written.
    pub(crate) loss_reads_ask: AtomicBool,
    /// How many more of the submit thread's `vkQueueSubmit2` calls fail as out of device memory,
    /// before the driver is called, once [`pass_submits`](Self::pass_submits) more have gone to the
    /// driver.
    pub(crate) fail_submits: AtomicU32,
    /// Where nonzero, the result those answer in place of out of device memory (a `VkResult`).
    pub(crate) submit_result: AtomicI32,
    /// How many more of the submit thread's `vkQueueSubmit2` calls go to the driver before
    /// [`fail_submits`](Self::fail_submits) takes the next.
    pub(crate) pass_submits: AtomicU32,
    /// How many milliseconds each of the submit thread's `vkQueueSubmit2` calls takes to return
    /// once the driver has its work, a driver's slow return.
    pub(crate) late_submits: AtomicU64,
    /// How many more begins of an upload's command buffer (`submit::Upload::begin`) fail as
    /// `vkBeginCommandBuffer` out of device memory, in place of the driver's calls, the upload's
    /// recorder taken and given back.
    pub(crate) fail_record_begins: AtomicU32,
    /// How many more ends of an upload's command buffer (`submit::Upload::end`) fail as
    /// `vkEndCommandBuffer` out of device memory, in place of the driver's call.
    pub(crate) fail_record_ends: AtomicU32,
    /// How many more makes of a render pass object (`crate::render_pass`) fail as
    /// `vkCreateRenderPass2` out of device memory, before the driver is called.
    pub(crate) fail_render_passes: AtomicU32,
    /// What a make of a render pass object or a framebuffer (`crate::render_pass`) runs before the
    /// driver is called: a test holds the make there.
    pub(crate) render_pass_makes: Mutex<Option<crate::encoded::Hook>>,
    /// How many more binds of set 2 (`Building::bind_planes`) fail as the making of its pool,
    /// `vkCreateDescriptorPool` out of device memory, before it is made.
    pub(crate) fail_plane_binds: AtomicU32,
    /// Where nonzero, the private arena's budget in place of the device's (`Core::arena_budget`),
    /// so a small dispatch splits.
    pub(crate) arena_budget: AtomicU64,
    /// The linear image query of a texture over a buffer refuses the image extended for its views'
    /// storage (`texture::Plan`'s `extended`), as a device whose linear tiling or external image
    /// query makes the plain image alone does. Read in `texture::linear_refused`.
    pub(crate) extended_linear_refused: AtomicBool,
    /// The image format query refuses an `A2R10G10B10_UNORM_PACK32` image of extended usage with
    /// the storage usage that lists `A2B10G10R10_UNORM_PACK32`, as Intel's Windows driver for the
    /// UHD Graphics 630 (101.2140) refuses it. Read in `Core::image_format_properties`.
    pub(crate) extended_storage_refused: AtomicBool,
    /// Every draw asks all a draw asks (`RenderCommandEncoder::draw`), and none is recorded through
    /// what the last one left (`RenderCommandEncoder::draw_again`): what `tests::drawn_again` holds
    /// the short path to.
    pub(crate) draws_ask: AtomicBool,
    /// The one thing that has an encoder's next draw ask all a draw asks which leaves the encoder
    /// settled instead, by its place among `render_encoder::Unsettles`, counted from 1.
    pub(crate) left_settled: AtomicU32,
    /// The image format query refuses an image of extended usage with the colour attachment usage
    /// where its own format's optimal features lack that usage, as a device may answer for an image
    /// only a view of another format it lists renders. Read in `Core::image_format_properties`.
    pub(crate) extended_attachment_refused: AtomicBool,
    /// The image format query refuses an `R8_UNORM` image the attachment feedback loop usage, as a
    /// device may where it takes the usage for another format: a two-plane target's alpha plane is
    /// then at home where shaders read it (`texture::Plan`'s `plane_loop`). Read in
    /// `Core::image_format_properties`.
    pub(crate) plane_loop_refused: AtomicBool,
    /// The image format query refuses every image the input attachment usage, as a device may a
    /// format's: without the feedback loop, a draw then reads its pass's colour through a shadow.
    /// Read in `Core::image_format_properties`.
    pub(crate) inputs_refused: AtomicBool,
    /// The image format queries the device's own kept answers asked of it
    /// (`Core::image_format_properties`).
    pub(crate) image_format_asks: AtomicU64,
    /// The forms the device's own kept answers walked its profile for (`texture::Kept::form`).
    pub(crate) forms_made: AtomicU64,
    /// The linear image query of a texture over a buffer refuses the input attachment usage
    /// (`texture::Plan`'s `linear_inputs`), as a device whose linear tiling query makes the image
    /// without it does. Read in `texture::linear_refused`.
    pub(crate) linear_inputs_refused: AtomicBool,
    /// The linear image query of a texture over a buffer refuses the sampled usage a render target
    /// shaders are not made to read takes (`texture::Plan`'s `linear_samples`), as a device whose
    /// linear tiling query makes the image without it does. Read in `texture::linear_refused`.
    pub(crate) linear_samples_refused: AtomicBool,
    /// The linear images `Buffer::texture_copy_cause` and `Device::texture_copy_cause` made to read
    /// the device's layout (`crate::texture`).
    pub(crate) fit_images: AtomicU64,
    /// Where not 0, that many more such images from now, one's making fails as out of device memory,
    /// once: a Vulkan failure of the question, which answers nothing of the image's place. Read in
    /// `texture::in_place_fit`.
    pub(crate) fail_fit_image: AtomicU64,
    /// The linear tiling of `R32_UINT` and `R32_SINT` lacks
    /// `VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT`, as a device's may where its optimal tiling
    /// has it. Read in `Core::format_features`.
    pub(crate) linear_atomics_dropped: AtomicBool,
    /// The linear tiling of every format lacks `VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT` and
    /// `VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT`, as a device's may where its optimal tiling
    /// has them. Read in `Core::format_features`.
    pub(crate) linear_attachments_dropped: AtomicBool,
    /// The external image query refuses a linear image made for a dma-buf, as RADV's does, so a
    /// texture over a dma-buf's import takes the explicit `DRM_FORMAT_MOD_LINEAR` image where the
    /// device offers that one. Read in `texture::linear_extent`.
    pub(crate) linear_dma_buf_refused: AtomicBool,
    /// The driver refuses the plane of each explicit `DRM_FORMAT_MOD_LINEAR` image of a texture
    /// over a dma-buf (`VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`), as RADV does a
    /// plane whose place or pitch is no multiple of 256 bytes: the image the driver makes is
    /// destroyed and that error answered in its place. Read in `texture::explicit_image`.
    pub(crate) plane_layout_refused: AtomicBool,
    /// The driver makes each explicit `DRM_FORMAT_MOD_LINEAR` image of a texture over a dma-buf and
    /// lays its plane 256 bytes of pitch past the pitch asked, derived from the ask and never from
    /// the driver's own answer, so it never lands on the ask: the plane layout read from the made
    /// image answers that pitch. Read in `texture::explicit_image`.
    pub(crate) plane_layout_moved: AtomicBool,
    /// Driver-bug rows that apply beside those of the device's driver, on a live device
    /// (`Core::has_bug`). A row that the floor's check or the making of a pipeline reads goes in
    /// `DeviceOptions::driver_bugs`.
    pub(crate) driver_bugs: Mutex<Vec<crate::floor::DriverBug>>,
    /// Where not 0, the driver lays the plane of each explicit `DRM_FORMAT_MOD_LINEAR` image of a
    /// texture over a dma-buf at this row pitch of its own, whatever pitch was asked, as AMDVLK
    /// 2025.Q2.1 lays a plane whose asked pitch is not its own: each read of the made image's plane
    /// layout answers it, the runtime's (`texture::explicit_image`, before `plane_layout_moved`)
    /// and the tests' own.
    pub(crate) plane_layout_own_pitch: AtomicU64,
    /// The process has no fd to spare for a duplicate of a dma-buf's fd, so each duplicate the
    /// runtime makes of one, the block's at its import and a texture's for its own import
    /// (`import::duplicate`), is refused while it is set.
    #[cfg(unix)]
    pub(crate) dma_buf_dups_refused: AtomicBool,
    /// A driver that fails an import of a dma-buf with
    /// `VK_ERROR_INVALID_EXTERNAL_HANDLE`, the fd it was given left open, while it is set. Read in
    /// `import::import_fd`.
    #[cfg(unix)]
    pub(crate) over_import_refused: AtomicBool,
    /// A driver that fails an import of a dma-buf with
    /// `VK_ERROR_INVALID_EXTERNAL_HANDLE` after closing the fd it was given, whose number another
    /// file (`/dev/null`) then takes, while it is set. Read in `import::import_fd`.
    #[cfg(unix)]
    pub(crate) over_import_fd_reused: AtomicBool,
    /// The fd of each new dma-buf surface lists no memory type for its planes' own imports, while
    /// it is set. Read in `Device::dma_buf_in_place`.
    #[cfg(unix)]
    pub(crate) surface_types_none: AtomicBool,
    /// Treat `device_local` as lazily allocated on a device that lists no
    /// `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` memory type, so transient `Memoryless` paths run
    /// on every device (`tests::memoryless`).
    pub(crate) simulate_lazily_allocated: AtomicBool,
    /// Nanoseconds added to the host time of each calibration read, as a calibration whose host
    /// clock is read that long after its GPU tick, or, negative, that long before it.
    pub(crate) calibration_shift: AtomicI64,
    /// Each pair of timestamps the completion thread read, a Metal command buffer's or the
    /// runtime's own (an upload's or a copy-in's), in the order it retired them, in raw ticks
    /// ([`Stamped`](crate::times::Stamped)).
    pub(crate) stamped: Mutex<Vec<crate::times::Stamped>>,
    /// Where set, how many bytes of the import a restoring make's upload fills with the word, from
    /// its first, between its save of the texels and their write-back: what a CPU that writes the
    /// pages at that moment, and an image's move that discards what is under it, leave there.
    pub(crate) written_in_a_restore: Mutex<Option<(u64, u32)>>,
    /// Where set, the next making of a staging region takes the barrier and meets the test at it
    /// twice before it allocates, once parked and once released; a later making finds none and
    /// meets nothing.
    pub(crate) park_region: Mutex<Option<Arc<std::sync::Barrier>>>,
}

impl Stands {
    /// Whether something leaves the encoder settled ([`left_settled`](Self::left_settled)).
    pub(crate) fn leaves_any(&self) -> bool {
        self.left_settled.load(Ordering::Relaxed) != 0
    }

    /// Whether `by` leaves the encoder settled ([`left_settled`](Self::left_settled)).
    pub(crate) fn leaves_settled(&self, by: crate::render_encoder::Unsettles) -> bool {
        self.left_settled.load(Ordering::Relaxed) == by as u32 + 1
    }

    /// What stands in for the next read of a command buffer's timestamps at a loss
    /// ([`loss_reads`](Self::loss_reads)); None where the driver is asked.
    pub(crate) fn loss_read(&self) -> Option<Result<(bool, bool), ash::vk::Result>> {
        let ask = cfg!(not(m2v_cpu_icd)) || self.loss_reads_ask.load(Ordering::SeqCst);
        let stand = lock(&self.loss_reads).pop_front();
        stand.or((!ask).then_some(Ok((false, false))))
    }
}

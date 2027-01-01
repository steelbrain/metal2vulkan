//! The layouts the device's commands name each image in, recorded for a test that reads them: a
//! device made while [`RECORDING`] is set has its table of Vulkan commands loaded with this
//! module's own for each core command rt records that names an image layout (its barriers, its
//! copies between images and buffers, its blits, its resolves, its colour clears, dynamic
//! rendering's attachments and its descriptor writes), each noting the layouts it names, then
//! calling the driver's. Its copies between images keep each region's aspects too ([`image_copies`]), and its
//! renderings each colour attachment's view and image as made ([`rendered`]). Its barrier
//! commands are counted too. The core commands that name a layout and that rt does not record get
//! no entry, so that a call of one panics (ash's stub for a command it did not load) and the test
//! learns of it.
//!
//! Each image made with external memory info (`VkExternalMemoryImageCreateInfo`) is kept with the
//! layout it was made in ([`no_external_preinitialized`]).
//!
//! The same table counts each `vkFlushMappedMemoryRanges` and `vkInvalidateMappedMemoryRanges`
//! call and the bytes of the ranges it names, a range of `VK_WHOLE_SIZE` to the end of its
//! memory's mapping as `vkMapMemory` named it ([`coherence_calls`]): the calls themselves, which
//! the runtime's own counters of them claim (`crate::coherence`).
//!
//! It keeps the device's queues too: the queue create infos of the create info the device was
//! made with ([`queues_asked`]), each `vkGetDeviceQueue` and `vkGetDeviceQueue2` call with the
//! queue it gave ([`queues_gotten`]), and each queue a `vkQueueSubmit2` call named
//! ([`submitted_on`]).
//!
//! Its barrier commands' image barriers are counted by kind too: those that move an image out of
//! its home layout or back for a use (`crate::counters::home_moves`, [`home_moves`]), and those
//! to or from the attachment feedback layout ([`feedback_moves`]).
//!
//! Each command buffer's barriers, copies to a buffer, dispatches and timestamp writes are kept in
//! the order recorded, for every command buffer submitted ([`submitted`]). So are each barrier's
//! entries that move ownership to or from another API's queue family, the external or the foreign
//! one, its acquires apart from its releases: each image with its old and new layouts, and each
//! buffer ([`transfers`]).
//!
//! The same commands keep each image's moves in the order the queue runs them ([`moves`]): each
//! command buffer's steps, as recorded, are taken in the order `vkQueueSubmit2` hands the command
//! buffers to the queue. An image made while recording moves home once: a barrier of its first
//! level from the undefined or the preinitialized layout, which keeps no bytes (the undefined
//! one) or the host's (the preinitialized one). An image made over memory another API owns (made
//! with external memory info and bound to memory imported from a handle: a dma-buf's import, a
//! Direct3D 11 texture's) moves home instead by its first acquire from the external or foreign
//! queue family from the general layout, the image's true initial layout (section 12.10.1); a
//! later acquire of it is a use, and its first move from the general layout by any other barrier
//! is a step before its move home, as for every other image. An exported surface's dma-buf planes
//! are bound to the runtime's own imports of its export, which the record does not tell from
//! another API's. A later move of its first level from the undefined layout is a discard, which
//! the image's next step must be a copy into its whole first level, from a buffer or from another
//! image, or a rendering whose loads write its whole first level, to make good: each aspect of the
//! attachment's view cleared or not cared for, and none loaded, over a render area at the origin
//! of the level's width and height, in every layer of the view, in a rendering that does not
//! resume another and views no other layers: a `vkCmdBeginRendering`, or a `vkCmdBeginRenderPass2`
//! of a render pass object of one subpass with no view mask, whose attachments' loads and stencil
//! loads are those, over its framebuffer's layers, with no device group's render areas. A
//! resolve attachment is a use. Any other second move of an image that moved home is a
//! step that drops its bytes, as is a discard that any other step follows, and any other command
//! that names it before its move home (a copy into it among them) reads or writes it in a layout
//! it is not in; each is noted against the device.
//!
//! Under a device cfg, on every device of the cfg's kind: one command buffer runs every blit
//! entry that takes a texture over a texture over a Shared buffer in place (a copy from and to
//! another texture, from and to a buffer, and a fill of its buffer), then a pass that clears it as
//! its colour attachment where the device takes the render target in place; then a
//! read of its image, and every layout recorded for the image, its descriptor's included, is the
//! general layout but the move home's old one, preinitialized. The image is host-accessible at
//! every moment, so it and the buffer are aliases that interpret their bytes alike (Vulkan's
//! memory aliasing): a copy that moved it to a transfer layout fails this. A copy from a buffer
//! into a texture of its own memory moves it from the undefined layout where the copy writes the
//! whole level and slice, through a blit and through `replace_region` alike, and from home where
//! it does not.

use ash::vk;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread;

/// Whether a device made now has its commands' layouts recorded.
pub(crate) static RECORDING: AtomicBool = AtomicBool::new(false);

/// Sets [`RECORDING`] while it lives, so that no device a later test makes in the same process
/// (libtest runs every test in one) is recorded.
pub(crate) struct Recording;

impl Recording {
    pub(crate) fn start() -> Recording {
        RECORDING.store(true, Ordering::Relaxed);
        Recording
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        RECORDING.store(false, Ordering::Relaxed);
    }
}

/// A layout a command of `device` named `image` in, `what` saying where.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Named {
    pub(crate) what: &'static str,
    pub(crate) device: vk::Device,
    pub(crate) image: vk::Image,
    pub(crate) layout: vk::ImageLayout,
}

impl Named {
    /// Where, and the layout's number (`VkImageLayout`).
    fn shown(&self) -> String {
        format!("{}: layout {}", self.what, self.layout.as_raw())
    }
}

/// What a command does to an image, as the queue's order of commands takes it.
#[derive(Clone, Copy)]
enum Step {
    /// A barrier's move of its first level from `layout`, undefined or preinitialized.
    Home(vk::ImageLayout),
    /// A barrier's acquire of its first level from the external or foreign queue family, from
    /// the general layout, of an image made over memory another API owns ([`foreign_acquire`]):
    /// its move home where it has not moved home, else a use.
    Acquire,
    /// A copy from a buffer into it, and whether a region of it writes its whole first level.
    CopyIn { whole: bool },
    /// A copy from an image into it, and whether a region of it writes its whole first level.
    ImageCopyIn { whole: bool },
    /// A rendering's attachment whose loads write its whole first level ([`written_whole`]).
    WholeRendering,
    /// Any other command that names it, `what` saying which.
    Use(&'static str),
}

/// A copy from a buffer: [`Moves::copies_in`] counts its steps.
const COPY_IN: &str = "a copy from a buffer";

/// A render pass object's resolve attachment: a use at its pass's begin, as a dynamic rendering's
/// resolve is.
const RESOLVE: &str = "a resolve attachment";

/// A command of a command buffer, as [`submitted`] keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ordered {
    Barrier,
    /// `vkCmdBeginRendering` or `vkCmdBeginRenderPass2`.
    Rendering,
    /// `vkCmdCopyImageToBuffer`.
    CopyToBuffer,
    /// `vkCmdDispatch`.
    Dispatch,
    /// `vkCmdWriteTimestamp2` of this query.
    Stamp(u32),
}

/// A `vkCmdPipelineBarrier2`'s entries that move ownership to or from another API's queue family
/// (`VK_QUEUE_FAMILY_EXTERNAL` or `VK_QUEUE_FAMILY_FOREIGN_EXT`) in one direction, as
/// [`transfers`] keeps them.
#[derive(Clone, Default)]
pub(crate) struct Transfer {
    /// Its entries acquire (their source family is the other API's); else they release.
    pub(crate) acquire: bool,
    /// Its images' entries: the image, and its old and new layouts.
    pub(crate) images: Vec<(vk::Image, vk::ImageLayout, vk::ImageLayout)>,
    /// Its buffers' entries.
    pub(crate) buffers: Vec<vk::Buffer>,
}

/// One device's images' moves, in the order its queue ran its submitted command buffers.
#[derive(Clone, Default, Debug)]
pub(crate) struct Moves {
    /// The moves home taken.
    pub(crate) homes: u64,
    /// Every other step taken.
    pub(crate) uses: u64,
    /// Of `uses`, the copies from a buffer into an image.
    pub(crate) copies_in: u64,
    /// The moves from the undefined layout of an image that had moved home, each followed by a
    /// copy into its whole first level or a rendering that writes it whole.
    pub(crate) discards: u64,
    /// The steps out of order: a second move home of an image, or a step before its move home.
    pub(crate) broken: Vec<String>,
}

/// The driver's commands this module records, of one device.
#[derive(Clone, Copy)]
struct Driver {
    begin_command_buffer: vk::PFN_vkBeginCommandBuffer,
    create_image: vk::PFN_vkCreateImage,
    get_device_queue: vk::PFN_vkGetDeviceQueue,
    get_device_queue2: vk::PFN_vkGetDeviceQueue2,
    queue_submit2: vk::PFN_vkQueueSubmit2,
    allocate_command_buffers: vk::PFN_vkAllocateCommandBuffers,
    create_image_view: vk::PFN_vkCreateImageView,
    update_descriptor_sets: vk::PFN_vkUpdateDescriptorSets,
    cmd_pipeline_barrier2: vk::PFN_vkCmdPipelineBarrier2,
    cmd_copy_image: vk::PFN_vkCmdCopyImage,
    cmd_copy_buffer_to_image: vk::PFN_vkCmdCopyBufferToImage,
    cmd_copy_image_to_buffer: vk::PFN_vkCmdCopyImageToBuffer,
    cmd_blit_image: vk::PFN_vkCmdBlitImage,
    cmd_resolve_image: vk::PFN_vkCmdResolveImage,
    cmd_clear_color_image: vk::PFN_vkCmdClearColorImage,
    cmd_clear_depth_stencil_image: vk::PFN_vkCmdClearDepthStencilImage,
    cmd_begin_rendering: vk::PFN_vkCmdBeginRendering,
    create_render_pass2: vk::PFN_vkCreateRenderPass2,
    create_framebuffer: vk::PFN_vkCreateFramebuffer,
    cmd_begin_render_pass2: vk::PFN_vkCmdBeginRenderPass2,
    cmd_write_timestamp2: vk::PFN_vkCmdWriteTimestamp2,
    cmd_dispatch: vk::PFN_vkCmdDispatch,
    map_memory: vk::PFN_vkMapMemory,
    allocate_memory: vk::PFN_vkAllocateMemory,
    bind_image_memory: vk::PFN_vkBindImageMemory,
    flush_mapped_memory_ranges: vk::PFN_vkFlushMappedMemoryRanges,
    invalidate_mapped_memory_ranges: vk::PFN_vkInvalidateMappedMemoryRanges,
}

#[derive(Default)]
struct Record {
    named: Vec<Named>,
    /// The command buffers the runtime submits on its own account (`crate::settle`), whose one
    /// barrier no count holds: a device that completes nothing for five seconds, on a crowded host,
    /// has it recorded beside whatever a test then counts. They alone may be pending twice at once.
    own: HashSet<vk::CommandBuffer>,
    /// Each recorded device's `vkCmdPipelineBarrier2` calls.
    barriers: HashMap<vk::Device, u64>,
    /// Of those, each recorded device's on its submit thread ([`submit_thread_barriers`]).
    submit_barriers: HashMap<vk::Device, u64>,
    /// The calls recorded for a device off its submit thread that name a global memory barrier.
    global_barriers: HashMap<vk::Device, u64>,
    /// Those recorded on its submit thread that do ([`submit_thread_global_barriers`]).
    submit_global_barriers: HashMap<vk::Device, u64>,
    /// Each recorded device's image barriers, in the order recorded ([`image_barriers`]).
    image_barriers: HashMap<vk::Device, Vec<ImageBarrier>>,
    /// The calls recorded for a device whose image barriers have the fragment stages alone wait
    /// ([`fragment_barriers`]).
    fragment_barriers: HashMap<vk::Device, u64>,
    /// Each recorded device's image barriers that move an image out of its home layout or back
    /// ([`home_moves`]).
    home_moves: HashMap<vk::Device, u64>,
    /// Each recorded device's image barriers to or from the attachment feedback layout
    /// ([`feedback_moves`]).
    feedback_moves: HashMap<vk::Device, u64>,
    /// The images each command buffer moved to that layout since its begin and not away again.
    in_feedback: HashMap<vk::CommandBuffer, HashSet<vk::Image>>,
    /// How many each recorded device's submitted command buffers left there ([`left_in_feedback`]).
    left_in_feedback: HashMap<vk::Device, usize>,
    /// Each recorded device's driver commands.
    drivers: HashMap<vk::Device, Driver>,
    /// Each recorded device's `vkFlushMappedMemoryRanges` and `vkInvalidateMappedMemoryRanges`
    /// calls and their ranges' bytes ([`coherence_calls`]).
    coherence: HashMap<vk::Device, [u64; 4]>,
    /// The devices whose next `vkInvalidateMappedMemoryRanges` fails ([`fail_next_invalidate`]).
    failing_invalidates: HashSet<vk::Device>,
    /// The end of each memory's mapping where `vkMapMemory` named its size, `None` where it named
    /// `VK_WHOLE_SIZE`.
    mapped: HashMap<(vk::Device, vk::DeviceMemory), Option<u64>>,
    /// Each command buffer's device.
    devices: HashMap<vk::CommandBuffer, vk::Device>,
    /// Each image view's image, type and range.
    views: HashMap<
        (vk::Device, vk::ImageView),
        (vk::Image, vk::ImageViewType, vk::ImageSubresourceRange),
    >,
    /// Each image's type and create flags, as made while recording.
    made: HashMap<(vk::Device, vk::Image), (vk::ImageType, vk::ImageCreateFlags)>,
    /// Each image's extent, as made while recording.
    extents: HashMap<(vk::Device, vk::Image), vk::Extent3D>,
    /// Each image made while recording with external memory info, and the layout it was made in.
    external: HashMap<(vk::Device, vk::Image), vk::ImageLayout>,
    /// Each memory allocated while recording from another API's handle (`VkImportMemoryFdInfoKHR`,
    /// `VkImportMemoryWin32HandleInfoKHR`).
    imported: HashSet<(vk::Device, vk::DeviceMemory)>,
    /// Each image made with external memory info and bound to imported memory: memory another API
    /// owns.
    foreign: HashSet<(vk::Device, vk::Image)>,
    /// The images whose last step was a discard: a move of their first level from the undefined
    /// layout after their move home.
    discarding: HashSet<(vk::Device, vk::Image)>,
    /// Each queue's device.
    queues: HashMap<vk::Queue, vk::Device>,
    /// Each recorded device's queue create infos, as its create info named them.
    asked: HashMap<vk::Device, Vec<QueueAsked>>,
    /// Each recorded device's `vkGetDeviceQueue` and `vkGetDeviceQueue2` calls, in the order made.
    gotten: HashMap<vk::Device, Vec<QueueGotten>>,
    /// The queues each recorded device's `vkQueueSubmit2` calls named.
    submitted_on: HashMap<vk::Device, HashSet<vk::Queue>>,
    /// Each command buffer's steps since its begin, in the order recorded.
    steps: HashMap<vk::CommandBuffer, Vec<(vk::Image, Step)>>,
    /// Each image made while recording, and whether it moved home: a handle made again starts
    /// again.
    homed: HashMap<(vk::Device, vk::Image), bool>,
    /// Each device's moves.
    moves: HashMap<vk::Device, Moves>,
    /// Each command buffer's commands since its begin, in the order recorded.
    order: HashMap<vk::CommandBuffer, Vec<Ordered>>,
    /// Each device's submitted command buffers' commands, in the order submitted.
    submitted: HashMap<vk::Device, Vec<Vec<Ordered>>>,
    /// Each command buffer's ownership transfers since its begin, in the order recorded.
    transfers: HashMap<vk::CommandBuffer, Vec<Transfer>>,
    /// Each device's submitted ownership transfers, in the order submitted.
    handed_over: HashMap<vk::Device, Vec<Transfer>>,
    /// Every copy between images recorded, in the order recorded.
    copies: Vec<ImageCopied>,
    /// Every colour attachment of a rendering recorded whose view and image were made while
    /// recording, in the order recorded.
    rendered: Vec<Rendered>,
    /// Each render pass object made while recording, as a pass begins it ([`Begins`]).
    render_passes: HashMap<(vk::Device, vk::RenderPass), Begins>,
    /// Each framebuffer made while recording, of views: its views, by attachment, and its layers.
    framebuffers: HashMap<(vk::Device, vk::Framebuffer), (Vec<vk::ImageView>, u32)>,
}

/// A queue create info of the create info a device was made with (`VkDeviceQueueCreateInfo`), as
/// [`queues_asked`] keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueueAsked {
    pub(crate) family: u32,
    /// Its `queueCount`.
    pub(crate) count: u32,
    /// Its `VkDeviceQueueCreateFlags`, raw: ash's flags implement no `Debug` without its `debug`
    /// feature.
    pub(crate) flags: u32,
}

/// A `vkGetDeviceQueue` or `vkGetDeviceQueue2` call of a device, as [`queues_gotten`] keeps it:
/// the family and index it named, the flags (none for `vkGetDeviceQueue`), raw as
/// [`QueueAsked`]'s, and the queue it gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueueGotten {
    pub(crate) family: u32,
    pub(crate) index: u32,
    pub(crate) flags: u32,
    pub(crate) queue: vk::Queue,
}

/// A render pass object as a pass begins it: its attachments, and whether it is of one subpass
/// with no view mask, which views no other layers.
#[derive(Clone, Default)]
struct Begins {
    attachments: Vec<Begun>,
    plain: bool,
}

/// An attachment of a render pass object as a pass begins it: its layout, where the begin names
/// it, whether its subpass renders it as a colour attachment, and its load and its stencil load.
#[derive(Clone, Copy)]
struct Begun {
    layout: vk::ImageLayout,
    what: &'static str,
    color: bool,
    loads: [vk::AttachmentLoadOp; 2],
}

/// A colour attachment a `vkCmdBeginRendering` or `vkCmdBeginRenderPass2` of `device` named: its view's type and range, and
/// its image's type and create flags.
#[derive(Clone, Copy)]
pub(crate) struct Rendered {
    pub(crate) device: vk::Device,
    pub(crate) image: vk::Image,
    pub(crate) image_type: vk::ImageType,
    pub(crate) flags: vk::ImageCreateFlags,
    pub(crate) view_type: vk::ImageViewType,
    pub(crate) range: vk::ImageSubresourceRange,
}

/// A `vkCmdCopyImage` of `device`: its images, the layouts it names them in and each region's
/// source and destination aspects.
#[derive(Clone)]
pub(crate) struct ImageCopied {
    pub(crate) device: vk::Device,
    pub(crate) source: vk::Image,
    pub(crate) destination: vk::Image,
    pub(crate) layouts: [vk::ImageLayout; 2],
    pub(crate) aspects: Vec<[vk::ImageAspectFlags; 2]>,
}

static RECORD: LazyLock<Mutex<Record>> = LazyLock::new(Mutex::default);

fn record() -> MutexGuard<'static, Record> {
    RECORD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Every layout recorded for `image` of `device`, in the order its commands named them.
pub(crate) fn named(device: vk::Device, image: vk::Image) -> Vec<Named> {
    (record().named.iter())
        .filter(|named| named.device == device && named.image == image)
        .copied()
        .collect()
}

/// Follows an image of one level and one layer whose bytes the commands past the first `kept` of
/// `named` need, by the layouts they named it in ([`named`]): how many barriers past those moved it
/// to another layout, and each command past those that named it in another layout than the last
/// barrier left it in, or moved it from the undefined layout, which drops its bytes. A barrier
/// between equal layouts moves nothing, and a descriptor's layout is of no command.
pub(crate) fn followed(named: &[Named], kept: usize) -> (usize, Vec<String>) {
    let (mut moves, mut broken, mut held) = (0, Vec::new(), None);
    let mut commands = named.iter().enumerate();
    while let Some((at, named)) = commands.next() {
        let to = match named.what {
            "descriptor" => continue,
            "a barrier's old layout" => (commands.next()).map(|(_, new)| new.layout),
            _ => None,
        };
        if to == Some(named.layout) {
            continue;
        }
        if at >= kept {
            moves += usize::from(to.is_some());
            if held.is_some_and(|held| held != named.layout) {
                broken.push(named.shown());
            }
        }
        held = to.or(held);
    }
    (moves, broken)
}

/// Checks every image of `device` made while recording with external memory info
/// (`VkExternalMemoryImageCreateInfo`: a dma-buf's import, memory rt exports, a Direct3D 11
/// texture's): made in the undefined layout (`VUID-VkImageCreateInfo-pNext-01443`), and named by
/// no command in the preinitialized layout, the layout of linear bytes the host wrote through the
/// image's own memory. An acquire's old layout is such an image's true initial layout (section
/// 12.10.1). Returns how many of them a command named.
pub(crate) fn no_external_preinitialized(name: &str, device: vk::Device) -> usize {
    let record = record();
    let mut images: Vec<(vk::Image, vk::ImageLayout)> = (record.external.iter())
        .filter(|((of, _), _)| *of == device)
        .map(|(&(_, image), &layout)| (image, layout))
        .collect();
    images.sort_unstable_by_key(|&(image, _)| ash::vk::Handle::as_raw(image));
    let mut used = 0;
    for (image, made) in images {
        let shown = format!("image {:#x}", ash::vk::Handle::as_raw(image));
        assert!(
            made == vk::ImageLayout::UNDEFINED,
            "{name}: {shown}, made with external memory info, made in layout {}",
            made.as_raw()
        );
        let named: Vec<&Named> = (record.named.iter())
            .filter(|named| named.device == device && named.image == image)
            .collect();
        let preinitialized: Vec<String> = (named.iter())
            .filter(|named| named.layout == vk::ImageLayout::PREINITIALIZED)
            .map(|named| named.shown())
            .collect();
        assert!(
            preinitialized.is_empty(),
            "{name}: {shown}, made with external memory info, named preinitialized: \
             {preinitialized:?}"
        );
        used += usize::from(!named.is_empty());
    }
    used
}

/// Whether `info`'s chain holds a `VkExternalMemoryImageCreateInfo`.
///
/// # Safety
///
/// `info`'s chain is of Vulkan structures, each starting with its type and next pointer.
unsafe fn external_memory(info: &vk::ImageCreateInfo<'_>) -> bool {
    // SAFETY: the caller's chain.
    unsafe {
        chain_holds(
            info.p_next,
            &[vk::StructureType::EXTERNAL_MEMORY_IMAGE_CREATE_INFO],
        )
    }
}

/// Whether the chain at `next` holds a structure of one of `types`.
///
/// # Safety
///
/// The chain is of Vulkan structures, each starting with its type and next pointer.
unsafe fn chain_holds(next: *const c_void, types: &[vk::StructureType]) -> bool {
    let mut next = next.cast::<vk::BaseInStructure<'_>>();
    while !next.is_null() {
        // SAFETY: a structure of the caller's chain.
        let structure = unsafe { &*next };
        if types.contains(&structure.s_type) {
            return true;
        }
        next = structure.p_next;
    }
    false
}

/// What `barrier` does to its image, as the queue takes it ([`Step`]), `foreign` saying whether
/// the image is made over memory another API owns.
fn barrier_step(barrier: &vk::ImageMemoryBarrier2<'_>, foreign: bool) -> Step {
    let first = [vk::ImageLayout::UNDEFINED, vk::ImageLayout::PREINITIALIZED];
    let level = barrier.subresource_range.base_mip_level == 0;
    if level && first.contains(&barrier.old_layout) {
        Step::Home(barrier.old_layout)
    } else if level && foreign && foreign_acquire(barrier) {
        Step::Acquire
    } else {
        Step::Use("a barrier")
    }
}

/// Whether `barrier` acquires its image from the external or foreign queue family from the
/// general layout.
fn foreign_acquire(barrier: &vk::ImageMemoryBarrier2<'_>) -> bool {
    let other = [vk::QUEUE_FAMILY_EXTERNAL, vk::QUEUE_FAMILY_FOREIGN_EXT];
    other.contains(&barrier.src_queue_family_index)
        && !other.contains(&barrier.dst_queue_family_index)
        && barrier.old_layout == vk::ImageLayout::GENERAL
}

/// The `vkCmdPipelineBarrier2` calls recorded for `device` so far.
pub(crate) fn barriers(device: vk::Device) -> u64 {
    record().barriers.get(&device).copied().unwrap_or(0)
}

/// The name of each device's submit thread (`crate::device`).
const SUBMIT_THREAD: &str = "m2v-submit";

/// Of [`barriers`], those recorded for `device` on its submit thread so far.
pub(crate) fn submit_thread_barriers(device: vk::Device) -> u64 {
    record().submit_barriers.get(&device).copied().unwrap_or(0)
}

/// Of [`barriers`], those recorded for `device` off its submit thread so far that name a global
/// memory barrier: every write of the memory, not of images alone.
pub(crate) fn global_barriers(device: vk::Device) -> u64 {
    record().global_barriers.get(&device).copied().unwrap_or(0)
}

/// Of [`submit_thread_barriers`], those that name a global memory barrier.
pub(crate) fn submit_thread_global_barriers(device: vk::Device) -> u64 {
    (record().submit_global_barriers.get(&device).copied()).unwrap_or(0)
}

/// An image barrier as recorded: the levels and layers it names, the layout it moves them from and
/// the writes it waits for.
#[derive(Clone, Copy)]
pub(crate) struct ImageBarrier {
    pub(crate) range: vk::ImageSubresourceRange,
    pub(crate) from: vk::ImageLayout,
    pub(crate) writes: vk::AccessFlags2,
}

/// The image barriers recorded for `device` so far, in the order recorded.
pub(crate) fn image_barriers(device: vk::Device) -> Vec<ImageBarrier> {
    (record().image_barriers.get(&device).cloned()).unwrap_or_default()
}

/// Of [`barriers`], those recorded for `device` so far that make no stage before the fragments,
/// no kernel and no copy wait (`crate::unordered`).
pub(crate) fn fragment_barriers(device: vk::Device) -> u64 {
    record()
        .fragment_barriers
        .get(&device)
        .copied()
        .unwrap_or(0)
}

/// The image barriers recorded for `device` so far that move an image out of its home layout or
/// back, as `crate::counters::home_moves` tells them, which `Metrics::home_moves` counts.
pub(crate) fn home_moves(device: vk::Device) -> u64 {
    record().home_moves.get(&device).copied().unwrap_or(0)
}

/// The image barriers recorded for `device` so far whose old or new layout is the attachment
/// feedback layout: a draw's reads of an attachment through the loop.
pub(crate) fn feedback_moves(device: vk::Device) -> u64 {
    record().feedback_moves.get(&device).copied().unwrap_or(0)
}

/// Forgets the layouts recorded so far: a handle of a destroyed image may name another since.
pub(crate) fn forget() {
    record().named.clear();
}

/// How many images `device`'s command buffers submitted so far moved to the attachment feedback
/// layout and left there at their ends, each command buffer's counted: an image at home there is
/// such a one as it is made.
pub(crate) fn left_in_feedback(device: vk::Device) -> usize {
    (record().left_in_feedback.get(&device).copied()).unwrap_or_default()
}

/// `device`'s `vkFlushMappedMemoryRanges` and `vkInvalidateMappedMemoryRanges` calls since it was
/// made, and the bytes of the ranges they named: the flushes, their bytes, the invalidates, their
/// bytes. A range whose end is unknown (`VK_WHOLE_SIZE` past a mapping of `VK_WHOLE_SIZE`) counts
/// `u64::MAX` bytes. `None` for a device made while no [`Recording`] lived.
pub(crate) fn coherence_calls(device: vk::Device) -> Option<[u64; 4]> {
    record().coherence.get(&device).copied()
}

/// The next `vkInvalidateMappedMemoryRanges` of `device`, made while a [`Recording`] lived, fails
/// for want of host memory and does not reach the driver; those after it do.
pub(crate) fn fail_next_invalidate(device: vk::Device) {
    record().failing_invalidates.insert(device);
}

/// The queue create infos of the create info `device` was made with, in its order. `None` for a
/// device made while no [`Recording`] lived.
pub(crate) fn queues_asked(device: vk::Device) -> Option<Vec<QueueAsked>> {
    record().asked.get(&device).cloned()
}

/// `device`'s `vkGetDeviceQueue` and `vkGetDeviceQueue2` calls since it was made, in the order
/// made.
pub(crate) fn queues_gotten(device: vk::Device) -> Vec<QueueGotten> {
    record().gotten.get(&device).cloned().unwrap_or_default()
}

/// The queues `device`'s `vkQueueSubmit2` calls named since it was made, each once, in the order
/// of their handles.
pub(crate) fn submitted_on(device: vk::Device) -> Vec<vk::Queue> {
    let mut queues: Vec<vk::Queue> = (record().submitted_on.get(&device))
        .map(|queues| queues.iter().copied().collect())
        .unwrap_or_default();
    queues.sort_by_key(|&queue| ash::vk::Handle::as_raw(queue));
    queues
}

/// Every copy between images `device` recorded so far, in the order recorded.
pub(crate) fn image_copies(device: vk::Device) -> Vec<ImageCopied> {
    (record().copies.iter())
        .filter(|copy| copy.device == device)
        .cloned()
        .collect()
}

/// Every colour attachment `device`'s renderings named so far, in the order recorded.
pub(crate) fn rendered(device: vk::Device) -> Vec<Rendered> {
    (record().rendered.iter())
        .filter(|rendered| rendered.device == device)
        .copied()
        .collect()
}

/// `device`'s images' moves so far, in the order its queue ran its command buffers.
pub(crate) fn moves(device: vk::Device) -> Moves {
    record().moves.get(&device).cloned().unwrap_or_default()
}

/// The commands of each command buffer `device` submitted so far, in the order submitted.
pub(crate) fn submitted(device: vk::Device) -> Vec<Vec<Ordered>> {
    record().submitted.get(&device).cloned().unwrap_or_default()
}

/// The ownership transfers to or from another API's queue family that `device`'s submitted
/// command buffers recorded so far, in the order submitted.
pub(crate) fn transfers(device: vk::Device) -> Vec<Transfer> {
    record()
        .handed_over
        .get(&device)
        .cloned()
        .unwrap_or_default()
}

/// Notes `command` of `command_buffer`, in the order recorded.
fn ordered(command_buffer: vk::CommandBuffer, command: Ordered) {
    (record().order.entry(command_buffer).or_default()).push(command);
}

/// Notes `steps` of `command_buffer`, in the order recorded.
fn step(command_buffer: vk::CommandBuffer, steps: impl IntoIterator<Item = (vk::Image, Step)>) {
    (record().steps.entry(command_buffer).or_default()).extend(steps);
}

/// Takes `command_buffer`'s steps, of `device`, as its queue runs it: after every command buffer
/// submitted before it.
fn take(record: &mut Record, device: vk::Device, command_buffer: vk::CommandBuffer) {
    let left = (record.in_feedback.remove(&command_buffer)).map_or(0, |held| held.len());
    *record.left_in_feedback.entry(device).or_default() += left;
    let steps = record.steps.remove(&command_buffer).unwrap_or_default();
    let moves = record.moves.entry(device).or_default();
    for (image, step) in steps {
        // An image not made while recording (a swapchain's) has no record.
        let Some(homed) = record.homed.get_mut(&(device, image)) else {
            continue;
        };
        let shown = format!("image {:#x}", ash::vk::Handle::as_raw(image));
        let discarded = record.discarding.remove(&(device, image));
        let made_good = matches!(
            step,
            Step::CopyIn { whole: true } | Step::ImageCopyIn { whole: true } | Step::WholeRendering
        );
        if discarded && !made_good {
            let broken = format!("{shown}: a move from the undefined layout not followed by a copy into or a rendering of its whole first level");
            moves.broken.push(broken);
        }
        match step {
            Step::Home(vk::ImageLayout::UNDEFINED) if *homed => {
                record.discarding.insert((device, image));
            }
            Step::Home(layout) => {
                if *homed {
                    let layout = layout.as_raw();
                    let broken = format!("{shown}: a second move from layout {layout}");
                    moves.broken.push(broken);
                }
                *homed = true;
                moves.homes += 1;
            }
            Step::Acquire => match *homed {
                false => {
                    *homed = true;
                    moves.homes += 1;
                }
                true => moves.uses += 1,
            },
            Step::CopyIn { whole } => {
                if !*homed {
                    moves
                        .broken
                        .push(format!("{shown}: {COPY_IN} before its move home"));
                }
                moves.uses += 1;
                moves.copies_in += 1;
                moves.discards += u64::from(discarded && whole);
            }
            Step::ImageCopyIn { whole } => {
                if !*homed {
                    let broken =
                        format!("{shown}: an image copy's destination before its move home");
                    moves.broken.push(broken);
                }
                moves.uses += 1;
                moves.discards += u64::from(discarded && whole);
            }
            Step::WholeRendering => {
                if !*homed {
                    let broken = format!("{shown}: an attachment before its move home");
                    moves.broken.push(broken);
                }
                moves.uses += 1;
                moves.discards += u64::from(discarded);
            }
            Step::Use(what) => {
                if !*homed {
                    moves
                        .broken
                        .push(format!("{shown}: {what} before its move home"));
                }
                moves.uses += 1;
            }
        }
    }
}

/// The core commands that name an image layout and that rt does not record: none loaded.
const UNRECORDED: [&CStr; 9] = [
    c"vkCmdPipelineBarrier",
    c"vkCmdWaitEvents",
    c"vkCmdWaitEvents2",
    c"vkCmdCopyImage2",
    c"vkCmdCopyBufferToImage2",
    c"vkCmdCopyImageToBuffer2",
    c"vkCmdBlitImage2",
    c"vkCmdResolveImage2",
    c"vkCmdBeginRenderPass",
];

/// This module's command of `name`, which calls the driver's, where [`RECORDING`] is set.
pub(crate) fn ours(name: &CStr) -> Option<*const c_void> {
    if !RECORDING.load(Ordering::Relaxed) {
        return None;
    }
    let function: *const c_void = match name.to_bytes() {
        b"vkBeginCommandBuffer" => begin_command_buffer as *const c_void,
        b"vkCreateImage" => create_image as *const c_void,
        b"vkGetDeviceQueue" => get_device_queue as *const c_void,
        b"vkGetDeviceQueue2" => get_device_queue2 as *const c_void,
        b"vkQueueSubmit2" => queue_submit2 as *const c_void,
        b"vkAllocateCommandBuffers" => allocate_command_buffers as *const c_void,
        b"vkCreateImageView" => create_image_view as *const c_void,
        b"vkUpdateDescriptorSets" => update_descriptor_sets as *const c_void,
        b"vkCmdPipelineBarrier2" => cmd_pipeline_barrier2 as *const c_void,
        b"vkCmdCopyImage" => cmd_copy_image as *const c_void,
        b"vkCmdCopyBufferToImage" => cmd_copy_buffer_to_image as *const c_void,
        b"vkCmdCopyImageToBuffer" => cmd_copy_image_to_buffer as *const c_void,
        b"vkCmdBlitImage" => cmd_blit_image as *const c_void,
        b"vkCmdResolveImage" => cmd_resolve_image as *const c_void,
        b"vkCmdClearColorImage" => cmd_clear_color_image as *const c_void,
        b"vkCmdClearDepthStencilImage" => cmd_clear_depth_stencil_image as *const c_void,
        b"vkCmdBeginRendering" => cmd_begin_rendering as *const c_void,
        b"vkCreateRenderPass2" => create_render_pass2 as *const c_void,
        b"vkCreateFramebuffer" => create_framebuffer as *const c_void,
        b"vkCmdBeginRenderPass2" => cmd_begin_render_pass2 as *const c_void,
        b"vkCmdWriteTimestamp2" => cmd_write_timestamp2 as *const c_void,
        b"vkCmdDispatch" => cmd_dispatch as *const c_void,
        b"vkMapMemory" => map_memory as *const c_void,
        b"vkAllocateMemory" => allocate_memory as *const c_void,
        b"vkBindImageMemory" => bind_image_memory as *const c_void,
        b"vkFlushMappedMemoryRanges" => flush_mapped_memory_ranges as *const c_void,
        b"vkInvalidateMappedMemoryRanges" => invalidate_mapped_memory_ranges as *const c_void,
        _ => return None,
    };
    Some(function)
}

/// `device`, made from `instance` just now with `info`, with its commands' layouts recorded, and
/// `info`'s queue create infos kept ([`queues_asked`]), where [`RECORDING`] is set; else `device`
/// itself.
///
/// # Safety
///
/// `device` was made from `instance` with `info`, whose arrays are live, and nothing has used it
/// yet.
pub(crate) unsafe fn recorded(
    instance: &ash::Instance,
    info: &vk::DeviceCreateInfo<'_>,
    device: ash::Device,
) -> ash::Device {
    if !RECORDING.load(Ordering::Relaxed) {
        return device;
    }
    let handle = device.handle();
    // SAFETY: the caller's contract: `info`'s queue create infos are live.
    let asked = unsafe { slice(info.p_queue_create_infos, info.queue_create_info_count) };
    let asked = (asked.iter())
        .map(|asked| QueueAsked {
            family: asked.queue_family_index,
            count: asked.queue_count,
            flags: asked.flags.as_raw(),
        })
        .collect();
    // SAFETY: the caller's contract: `handle` is a device of `instance`.
    let driver_fn = |name: &CStr| unsafe { instance.get_device_proc_addr(handle, name.as_ptr()) };
    let load = |name: &CStr| {
        let function = driver_fn(name).unwrap_or_else(|| panic!("the driver's {name:?}"));
        function as *const c_void
    };
    // SAFETY: each pointer is the driver's command of its name, whose type its field names.
    let driver = unsafe {
        Driver {
            begin_command_buffer: std::mem::transmute::<*const c_void, vk::PFN_vkBeginCommandBuffer>(
                load(c"vkBeginCommandBuffer"),
            ),
            create_image: std::mem::transmute::<*const c_void, vk::PFN_vkCreateImage>(load(
                c"vkCreateImage",
            )),
            get_device_queue: std::mem::transmute::<*const c_void, vk::PFN_vkGetDeviceQueue>(load(
                c"vkGetDeviceQueue",
            )),
            get_device_queue2: std::mem::transmute::<*const c_void, vk::PFN_vkGetDeviceQueue2>(
                load(c"vkGetDeviceQueue2"),
            ),
            queue_submit2: std::mem::transmute::<*const c_void, vk::PFN_vkQueueSubmit2>(load(
                c"vkQueueSubmit2",
            )),
            allocate_command_buffers: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkAllocateCommandBuffers,
            >(load(c"vkAllocateCommandBuffers")),
            create_image_view: std::mem::transmute::<*const c_void, vk::PFN_vkCreateImageView>(
                load(c"vkCreateImageView"),
            ),
            update_descriptor_sets: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkUpdateDescriptorSets,
            >(load(c"vkUpdateDescriptorSets")),
            cmd_pipeline_barrier2: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkCmdPipelineBarrier2,
            >(load(c"vkCmdPipelineBarrier2")),
            cmd_copy_image: std::mem::transmute::<*const c_void, vk::PFN_vkCmdCopyImage>(load(
                c"vkCmdCopyImage",
            )),
            cmd_copy_buffer_to_image: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkCmdCopyBufferToImage,
            >(load(c"vkCmdCopyBufferToImage")),
            cmd_copy_image_to_buffer: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkCmdCopyImageToBuffer,
            >(load(c"vkCmdCopyImageToBuffer")),
            cmd_blit_image: std::mem::transmute::<*const c_void, vk::PFN_vkCmdBlitImage>(load(
                c"vkCmdBlitImage",
            )),
            cmd_resolve_image: std::mem::transmute::<*const c_void, vk::PFN_vkCmdResolveImage>(
                load(c"vkCmdResolveImage"),
            ),
            cmd_clear_color_image: std::mem::transmute::<*const c_void, vk::PFN_vkCmdClearColorImage>(
                load(c"vkCmdClearColorImage"),
            ),
            cmd_clear_depth_stencil_image: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkCmdClearDepthStencilImage,
            >(load(c"vkCmdClearDepthStencilImage")),
            cmd_begin_rendering: std::mem::transmute::<*const c_void, vk::PFN_vkCmdBeginRendering>(
                load(c"vkCmdBeginRendering"),
            ),
            create_render_pass2: std::mem::transmute::<*const c_void, vk::PFN_vkCreateRenderPass2>(
                load(c"vkCreateRenderPass2"),
            ),
            create_framebuffer: std::mem::transmute::<*const c_void, vk::PFN_vkCreateFramebuffer>(
                load(c"vkCreateFramebuffer"),
            ),
            cmd_begin_render_pass2: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkCmdBeginRenderPass2,
            >(load(c"vkCmdBeginRenderPass2")),
            cmd_write_timestamp2: std::mem::transmute::<*const c_void, vk::PFN_vkCmdWriteTimestamp2>(
                load(c"vkCmdWriteTimestamp2"),
            ),
            cmd_dispatch: std::mem::transmute::<*const c_void, vk::PFN_vkCmdDispatch>(load(
                c"vkCmdDispatch",
            )),
            map_memory: std::mem::transmute::<*const c_void, vk::PFN_vkMapMemory>(load(
                c"vkMapMemory",
            )),
            allocate_memory: std::mem::transmute::<*const c_void, vk::PFN_vkAllocateMemory>(load(
                c"vkAllocateMemory",
            )),
            bind_image_memory: std::mem::transmute::<*const c_void, vk::PFN_vkBindImageMemory>(
                load(c"vkBindImageMemory"),
            ),
            flush_mapped_memory_ranges: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkFlushMappedMemoryRanges,
            >(load(c"vkFlushMappedMemoryRanges")),
            invalidate_mapped_memory_ranges: std::mem::transmute::<
                *const c_void,
                vk::PFN_vkInvalidateMappedMemoryRanges,
            >(load(c"vkInvalidateMappedMemoryRanges")),
        }
    };
    let mut fresh = record();
    fresh.drivers.insert(handle, driver);
    // A handle made again starts again.
    fresh.coherence.insert(handle, [0; 4]);
    fresh.asked.insert(handle, asked);
    fresh.gotten.remove(&handle);
    fresh.submitted_on.remove(&handle);
    fresh.mapped.retain(|&(device, _), _| device != handle);
    fresh.imported.retain(|&(device, _)| device != handle);
    fresh.foreign.retain(|&(device, _)| device != handle);
    drop(fresh);
    // SAFETY: each entry is the driver's command of its name, or this module's of the same type,
    // which calls the driver's; an unrecorded one is null, which ash loads as a stub that panics.
    unsafe {
        ash::Device::load_with(
            |name| match (ours(name), UNRECORDED.contains(&name)) {
                (Some(function), _) => function,
                (None, true) => std::ptr::null(),
                (None, false) => driver_fn(name).map_or(std::ptr::null(), |f| f as *const c_void),
            },
            handle,
        )
    }
}

/// The driver's commands of `command_buffer`'s device, and the device.
fn driver_of(command_buffer: vk::CommandBuffer) -> (vk::Device, Driver) {
    let record = record();
    let device = *(record.devices.get(&command_buffer)).expect("a recorded command buffer");
    (device, record.drivers[&device])
}

/// Notes each of `named`'s layouts of `device`.
fn note(
    device: vk::Device,
    named: impl IntoIterator<Item = (&'static str, vk::Image, vk::ImageLayout)>,
) {
    let mut record = record();
    for (what, image, layout) in named {
        record.named.push(Named {
            what,
            device,
            image,
            layout,
        });
    }
}

/// The image of `view` of `device`, where the record knows it.
fn image_of(device: vk::Device, view: vk::ImageView) -> Option<vk::Image> {
    record()
        .views
        .get(&(device, view))
        .map(|&(image, _, _)| image)
}

/// A slice of `count` elements at `pointer`, empty where it is null.
///
/// # Safety
///
/// A non-null `pointer` points to `count` elements, alive through the returned borrow.
unsafe fn slice<'a, T>(pointer: *const T, count: u32) -> &'a [T] {
    match pointer.is_null() {
        true => &[],
        // SAFETY: the caller's contract.
        false => unsafe { std::slice::from_raw_parts(pointer, count as usize) },
    }
}

unsafe extern "system" fn map_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    flags: vk::MemoryMapFlags,
    data: *mut *mut c_void,
) -> vk::Result {
    let driver = record().drivers[&device];
    let end = match size {
        vk::WHOLE_SIZE => None,
        size => Some(offset + size),
    };
    record().mapped.insert((device, memory), end);
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.map_memory)(device, memory, offset, size, flags, data) }
}

unsafe extern "system" fn allocate_memory(
    device: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    memory: *mut vk::DeviceMemory,
) -> vk::Result {
    let driver = record().drivers[&device];
    let imports = [
        vk::StructureType::IMPORT_MEMORY_FD_INFO_KHR,
        vk::StructureType::IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
    ];
    // SAFETY: the caller's info, whose chain is of Vulkan structures, read before the driver
    // takes the handle.
    let imported = unsafe { chain_holds((*info).p_next, &imports) };
    // SAFETY: the caller's arguments, passed on.
    let result = unsafe { (driver.allocate_memory)(device, info, allocator, memory) };
    if result == vk::Result::SUCCESS {
        // SAFETY: the call wrote the memory.
        let memory = unsafe { *memory };
        match imported {
            true => record().imported.insert((device, memory)),
            false => record().imported.remove(&(device, memory)),
        };
    }
    result
}

unsafe extern "system" fn bind_image_memory(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
) -> vk::Result {
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    let result = unsafe { (driver.bind_image_memory)(device, image, memory, offset) };
    let mut record = record();
    let foreign = result == vk::Result::SUCCESS
        && record.external.contains_key(&(device, image))
        && record.imported.contains(&(device, memory));
    match foreign {
        true => record.foreign.insert((device, image)),
        false => record.foreign.remove(&(device, image)),
    };
    result
}

/// Counts one call of `device`'s at `at` of its [`coherence_calls`] (0 a flush, 2 an
/// invalidate), and the bytes of its `ranges` one further.
fn mapped_call(device: vk::Device, at: usize, ranges: &[vk::MappedMemoryRange<'_>]) {
    let mut record = record();
    let bytes = (ranges.iter())
        .map(|range| match range.size {
            vk::WHOLE_SIZE => (record
                .mapped
                .get(&(device, range.memory))
                .copied()
                .flatten())
            .map_or(u64::MAX, |end| end.saturating_sub(range.offset)),
            size => size,
        })
        .fold(0, u64::saturating_add);
    let tally = record.coherence.entry(device).or_default();
    tally[at] += 1;
    tally[at + 1] = tally[at + 1].saturating_add(bytes);
}

unsafe extern "system" fn flush_mapped_memory_ranges(
    device: vk::Device,
    count: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    let driver = record().drivers[&device];
    // SAFETY: the caller's `count` ranges.
    mapped_call(device, 0, unsafe { slice(ranges, count) });
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.flush_mapped_memory_ranges)(device, count, ranges) }
}

unsafe extern "system" fn invalidate_mapped_memory_ranges(
    device: vk::Device,
    count: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    let driver = record().drivers[&device];
    // SAFETY: the caller's `count` ranges.
    mapped_call(device, 2, unsafe { slice(ranges, count) });
    if record().failing_invalidates.remove(&device) {
        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    }
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.invalidate_mapped_memory_ranges)(device, count, ranges) }
}

unsafe extern "system" fn allocate_command_buffers(
    device: vk::Device,
    info: *const vk::CommandBufferAllocateInfo<'_>,
    command_buffers: *mut vk::CommandBuffer,
) -> vk::Result {
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    let result = unsafe { (driver.allocate_command_buffers)(device, info, command_buffers) };
    if result == vk::Result::SUCCESS {
        // SAFETY: the call wrote `command_buffer_count` handles there.
        let made = unsafe { slice(command_buffers, (*info).command_buffer_count) };
        let mut record = record();
        for &command_buffer in made {
            record.devices.insert(command_buffer, device);
        }
    }
    result
}

unsafe extern "system" fn begin_command_buffer(
    command_buffer: vk::CommandBuffer,
    info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    let (_, driver) = driver_of(command_buffer);
    // Steps of a recording never submitted are not the queue's.
    let mut record = record();
    record.steps.remove(&command_buffer);
    record.order.remove(&command_buffer);
    record.transfers.remove(&command_buffer);
    record.in_feedback.remove(&command_buffer);
    // SAFETY: the caller's begin info.
    let own = unsafe { (*info).flags }.contains(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
    match own {
        true => record.own.insert(command_buffer),
        false => record.own.remove(&command_buffer),
    };
    drop(record);
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.begin_command_buffer)(command_buffer, info) }
}

unsafe extern "system" fn create_image(
    device: vk::Device,
    info: *const vk::ImageCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    image: *mut vk::Image,
) -> vk::Result {
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    let result = unsafe { (driver.create_image)(device, info, allocator, image) };
    if result == vk::Result::SUCCESS {
        // SAFETY: the call wrote the image, of the caller's info.
        let (image, info) = unsafe { (*image, &*info) };
        let mut record = record();
        record.homed.insert((device, image), false);
        record.discarding.remove(&(device, image));
        (record.made).insert((device, image), (info.image_type, info.flags));
        (record.extents).insert((device, image), info.extent);
        // SAFETY: the caller's info, whose chain is of Vulkan structures.
        match unsafe { external_memory(info) } {
            true => record.external.insert((device, image), info.initial_layout),
            false => record.external.remove(&(device, image)),
        };
        record.foreign.remove(&(device, image));
    }
    result
}

unsafe extern "system" fn get_device_queue(
    device: vk::Device,
    family: u32,
    index: u32,
    queue: *mut vk::Queue,
) {
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.get_device_queue)(device, family, index, queue) };
    // SAFETY: the call wrote the queue.
    let queue = unsafe { *queue };
    let gotten = QueueGotten {
        family,
        index,
        flags: 0,
        queue,
    };
    got(device, gotten);
}

unsafe extern "system" fn get_device_queue2(
    device: vk::Device,
    info: *const vk::DeviceQueueInfo2<'_>,
    queue: *mut vk::Queue,
) {
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.get_device_queue2)(device, info, queue) };
    // SAFETY: the caller's info, and the queue the call wrote.
    let (info, queue) = unsafe { (*info, *queue) };
    let gotten = QueueGotten {
        family: info.queue_family_index,
        index: info.queue_index,
        flags: info.flags.as_raw(),
        queue,
    };
    got(device, gotten);
}

/// Notes `gotten`, a queue of `device`'s.
fn got(device: vk::Device, gotten: QueueGotten) {
    let mut record = record();
    record.queues.insert(gotten.queue, device);
    record.gotten.entry(device).or_default().push(gotten);
}

unsafe extern "system" fn queue_submit2(
    queue: vk::Queue,
    count: u32,
    submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let driver = {
        let mut record = record();
        let device = record.queues[&queue];
        record.submitted_on.entry(device).or_default().insert(queue);
        // SAFETY: the caller's `count` submissions, each with its command buffer infos.
        for submit in unsafe { slice(submits, count) } {
            // SAFETY: as above.
            let infos = unsafe {
                slice(
                    submit.p_command_buffer_infos,
                    submit.command_buffer_info_count,
                )
            };
            for info in infos {
                take(&mut record, device, info.command_buffer);
                let order = (record.order.remove(&info.command_buffer)).unwrap_or_default();
                record.submitted.entry(device).or_default().push(order);
                let transfers = record.transfers.remove(&info.command_buffer);
                (record.handed_over.entry(device).or_default())
                    .extend(transfers.into_iter().flatten());
            }
        }
        record.drivers[&device]
    };
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.queue_submit2)(queue, count, submits, fence) }
}

unsafe extern "system" fn create_image_view(
    device: vk::Device,
    info: *const vk::ImageViewCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    view: *mut vk::ImageView,
) -> vk::Result {
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    let result = unsafe { (driver.create_image_view)(device, info, allocator, view) };
    if result == vk::Result::SUCCESS {
        // SAFETY: the call wrote the view, of the caller's info.
        let (view, info) = unsafe { (*view, &*info) };
        let viewed = (info.image, info.view_type, info.subresource_range);
        record().views.insert((device, view), viewed);
    }
    result
}

unsafe extern "system" fn update_descriptor_sets(
    device: vk::Device,
    write_count: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
    copy_count: u32,
    copies: *const vk::CopyDescriptorSet<'_>,
) {
    use vk::DescriptorType as T;
    let mut named = Vec::new();
    // SAFETY: the caller's arguments: `write_count` writes, each with its image infos where its
    // type takes them.
    for write in unsafe { slice(writes, write_count) } {
        if ![
            T::SAMPLED_IMAGE,
            T::STORAGE_IMAGE,
            T::COMBINED_IMAGE_SAMPLER,
            T::INPUT_ATTACHMENT,
        ]
        .contains(&write.descriptor_type)
        {
            continue;
        }
        // SAFETY: as above.
        for info in unsafe { slice(write.p_image_info, write.descriptor_count) } {
            if let Some(image) = image_of(device, info.image_view) {
                named.push(("descriptor", image, info.image_layout));
            }
        }
    }
    note(device, named);
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.update_descriptor_sets)(device, write_count, writes, copy_count, copies) }
}

unsafe extern "system" fn cmd_pipeline_barrier2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::DependencyInfo<'_>,
) {
    let (device, driver) = driver_of(command_buffer);
    if record().own.contains(&command_buffer) {
        // SAFETY: the caller's arguments, passed on.
        return unsafe { (driver.cmd_pipeline_barrier2)(command_buffer, info) };
    }
    *record().barriers.entry(device).or_default() += 1;
    // SAFETY: the caller's dependency info.
    let global = u64::from(unsafe { (*info).memory_barrier_count } > 0);
    if thread::current().name() == Some(SUBMIT_THREAD) {
        *record().submit_barriers.entry(device).or_default() += 1;
        *(record().submit_global_barriers.entry(device)).or_default() += global;
    } else {
        *record().global_barriers.entry(device).or_default() += global;
    }
    ordered(command_buffer, Ordered::Barrier);
    // SAFETY: the caller's dependency info and its image and buffer barriers.
    let (barriers, buffers) = unsafe {
        let info = &*info;
        (
            slice(
                info.p_image_memory_barriers,
                info.image_memory_barrier_count,
            ),
            slice(
                info.p_buffer_memory_barriers,
                info.buffer_memory_barrier_count,
            ),
        )
    };
    let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
    let feedback = (barriers.iter())
        .filter(|b| b.old_layout == looped || b.new_layout == looped)
        .count() as u64;
    {
        let mut record = record();
        (record.image_barriers.entry(device).or_default()).extend(barriers.iter().map(|b| {
            ImageBarrier {
                range: b.subresource_range,
                from: b.old_layout,
                writes: b.src_access_mask,
            }
        }));
        type Stage = vk::PipelineStageFlags2;
        let fragments = Stage::EARLY_FRAGMENT_TESTS
            | Stage::LATE_FRAGMENT_TESTS
            | Stage::FRAGMENT_SHADER
            | Stage::COLOR_ATTACHMENT_OUTPUT;
        if !barriers.is_empty() && barriers.iter().all(|b| b.dst_stage_mask == fragments) {
            *record.fragment_barriers.entry(device).or_default() += 1;
        }
        *record.home_moves.entry(device).or_default() += crate::counters::home_moves(barriers);
        *record.feedback_moves.entry(device).or_default() += feedback;
        let held = record.in_feedback.entry(command_buffer).or_default();
        for b in barriers.iter().filter(|b| b.old_layout != b.new_layout) {
            match b.new_layout == looped {
                true => held.insert(b.image),
                false => held.remove(&b.image),
            };
        }
    }
    let other =
        |family: u32| [vk::QUEUE_FAMILY_EXTERNAL, vk::QUEUE_FAMILY_FOREIGN_EXT].contains(&family);
    for acquire in [true, false] {
        let moved = |source: u32, destination: u32| match acquire {
            true => other(source) && !other(destination),
            false => other(destination) && !other(source),
        };
        let transfer = Transfer {
            acquire,
            images: (barriers.iter())
                .filter(|b| moved(b.src_queue_family_index, b.dst_queue_family_index))
                .map(|b| (b.image, b.old_layout, b.new_layout))
                .collect(),
            buffers: (buffers.iter())
                .filter(|b| moved(b.src_queue_family_index, b.dst_queue_family_index))
                .map(|b| b.buffer)
                .collect(),
        };
        if !transfer.images.is_empty() || !transfer.buffers.is_empty() {
            (record().transfers.entry(command_buffer).or_default()).push(transfer);
        }
    }
    note(
        device,
        barriers.iter().flat_map(|barrier| {
            [
                ("a barrier's old layout", barrier.image, barrier.old_layout),
                ("a barrier's new layout", barrier.image, barrier.new_layout),
            ]
        }),
    );
    let steps: Vec<(vk::Image, Step)> = {
        let record = record();
        (barriers.iter())
            .map(|barrier| {
                let foreign = record.foreign.contains(&(device, barrier.image));
                (barrier.image, barrier_step(barrier, foreign))
            })
            .collect()
    };
    step(command_buffer, steps);
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.cmd_pipeline_barrier2)(command_buffer, info) }
}

/// Whether one of `regions`, each a level, an offset and a size of the image made as `image`,
/// covers its whole first level.
fn covers_first_level(
    image: (vk::Device, vk::Image),
    mut regions: impl Iterator<Item = (u32, vk::Offset3D, vk::Extent3D)>,
) -> bool {
    let whole = record().extents.get(&image).copied();
    regions.any(|(level, at, size)| {
        level == 0
            && [at.x, at.y, at.z] == [0; 3]
            && whole.is_some_and(|whole| {
                [size.width, size.height, size.depth] == [whole.width, whole.height, whole.depth]
            })
    })
}

unsafe extern "system" fn cmd_copy_image(
    command_buffer: vk::CommandBuffer,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    count: u32,
    regions: *const vk::ImageCopy,
) {
    let (device, driver) = driver_of(command_buffer);
    // SAFETY: the caller's `count` regions.
    let aspects = unsafe { slice(regions, count) }
        .iter()
        .map(|r| [r.src_subresource.aspect_mask, r.dst_subresource.aspect_mask])
        .collect();
    record().copies.push(ImageCopied {
        device,
        source,
        destination,
        layouts: [source_layout, destination_layout],
        aspects,
    });
    note(
        device,
        [
            ("an image copy's source", source, source_layout),
            (
                "an image copy's destination",
                destination,
                destination_layout,
            ),
        ],
    );
    // SAFETY: the caller's `count` regions.
    let regions_of = unsafe { slice(regions, count) }.iter();
    let whole = covers_first_level(
        (device, destination),
        regions_of.map(|r| (r.dst_subresource.mip_level, r.dst_offset, r.extent)),
    );
    // The destination's step first: a copy between two levels of one image, its destination
    // level moved from undefined, names the image as its source too, which is no step between
    // the discard and the copy that makes it good.
    step(
        command_buffer,
        [
            (destination, Step::ImageCopyIn { whole }),
            (source, Step::Use("an image copy's source")),
        ],
    );
    // SAFETY: the caller's arguments, passed on.
    unsafe {
        (driver.cmd_copy_image)(
            command_buffer,
            source,
            source_layout,
            destination,
            destination_layout,
            count,
            regions,
        )
    }
}

unsafe extern "system" fn cmd_copy_buffer_to_image(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    count: u32,
    regions: *const vk::BufferImageCopy,
) {
    let (device, driver) = driver_of(command_buffer);
    note(device, [(COPY_IN, image, layout)]);
    let extent = record().extents.get(&(device, image)).copied();
    // SAFETY: the caller's regions.
    let regions_given = unsafe { slice(regions, count) };
    let whole = regions_given.iter().any(|region| {
        let at = region.image_offset;
        region.image_subresource.mip_level == 0
            && [at.x, at.y, at.z] == [0; 3]
            && extent.is_some_and(|extent| {
                let size = region.image_extent;
                [size.width, size.height, size.depth] == [extent.width, extent.height, extent.depth]
            })
    });
    step(command_buffer, [(image, Step::CopyIn { whole })]);
    // SAFETY: the caller's arguments, passed on.
    unsafe {
        (driver.cmd_copy_buffer_to_image)(command_buffer, buffer, image, layout, count, regions)
    }
}

unsafe extern "system" fn cmd_copy_image_to_buffer(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    buffer: vk::Buffer,
    count: u32,
    regions: *const vk::BufferImageCopy,
) {
    let (device, driver) = driver_of(command_buffer);
    note(device, [("a copy to a buffer", image, layout)]);
    step(command_buffer, [(image, Step::Use("a copy to a buffer"))]);
    ordered(command_buffer, Ordered::CopyToBuffer);
    // SAFETY: the caller's arguments, passed on.
    unsafe {
        (driver.cmd_copy_image_to_buffer)(command_buffer, image, layout, buffer, count, regions)
    }
}

unsafe extern "system" fn cmd_write_timestamp2(
    command_buffer: vk::CommandBuffer,
    stage: vk::PipelineStageFlags2,
    pool: vk::QueryPool,
    query: u32,
) {
    let (_, driver) = driver_of(command_buffer);
    ordered(command_buffer, Ordered::Stamp(query));
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.cmd_write_timestamp2)(command_buffer, stage, pool, query) }
}

unsafe extern "system" fn cmd_dispatch(command_buffer: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    let (_, driver) = driver_of(command_buffer);
    ordered(command_buffer, Ordered::Dispatch);
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.cmd_dispatch)(command_buffer, x, y, z) }
}

unsafe extern "system" fn cmd_blit_image(
    command_buffer: vk::CommandBuffer,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    count: u32,
    regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    let (device, driver) = driver_of(command_buffer);
    note(
        device,
        [
            ("a blit's source", source, source_layout),
            ("a blit's destination", destination, destination_layout),
        ],
    );
    step(
        command_buffer,
        [
            (source, Step::Use("a blit's source")),
            (destination, Step::Use("a blit's destination")),
        ],
    );
    // SAFETY: the caller's arguments, passed on.
    unsafe {
        (driver.cmd_blit_image)(
            command_buffer,
            source,
            source_layout,
            destination,
            destination_layout,
            count,
            regions,
            filter,
        )
    }
}

unsafe extern "system" fn cmd_resolve_image(
    command_buffer: vk::CommandBuffer,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    count: u32,
    regions: *const vk::ImageResolve,
) {
    let (device, driver) = driver_of(command_buffer);
    note(
        device,
        [
            ("a resolve's source", source, source_layout),
            ("a resolve's destination", destination, destination_layout),
        ],
    );
    // SAFETY: the caller's `count` regions.
    let regions_of = unsafe { slice(regions, count) }.iter();
    let whole = covers_first_level(
        (device, destination),
        regions_of.map(|r| (r.dst_subresource.mip_level, r.dst_offset, r.extent)),
    );
    step(
        command_buffer,
        [
            (destination, Step::ImageCopyIn { whole }),
            (source, Step::Use("a resolve's source")),
        ],
    );
    // SAFETY: the caller's arguments, passed on.
    unsafe {
        (driver.cmd_resolve_image)(
            command_buffer,
            source,
            source_layout,
            destination,
            destination_layout,
            count,
            regions,
        )
    }
}

unsafe extern "system" fn cmd_clear_color_image(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    color: *const vk::ClearColorValue,
    count: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    let (device, driver) = driver_of(command_buffer);
    note(device, [("a colour clear", image, layout)]);
    step(command_buffer, [(image, Step::Use("a colour clear"))]);
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.cmd_clear_color_image)(command_buffer, image, layout, color, count, ranges) }
}

unsafe extern "system" fn cmd_clear_depth_stencil_image(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    value: *const vk::ClearDepthStencilValue,
    count: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    let (device, driver) = driver_of(command_buffer);
    note(device, [("a depth-stencil clear", image, layout)]);
    step(
        command_buffer,
        [(image, Step::Use("a depth-stencil clear"))],
    );
    // SAFETY: the caller's arguments, passed on.
    unsafe {
        (driver.cmd_clear_depth_stencil_image)(command_buffer, image, layout, value, count, ranges)
    }
}

unsafe extern "system" fn cmd_begin_rendering(
    command_buffer: vk::CommandBuffer,
    info: *const vk::RenderingInfo<'_>,
) {
    let (device, driver) = driver_of(command_buffer);
    let (mut named, mut steps) = (Vec::new(), Vec::new());
    // SAFETY: the caller's rendering info, its attachments and its optional depth and stencil.
    let (given, colors, depth, stencil) = unsafe {
        let info = &*info;
        (
            info,
            slice(info.p_color_attachments, info.color_attachment_count),
            info.p_depth_attachment.as_ref(),
            info.p_stencil_attachment.as_ref(),
        )
    };
    let slots: Vec<Slot> = (colors.iter().map(|a| (a, vk::ImageAspectFlags::COLOR)))
        .chain(depth.map(|a| (a, vk::ImageAspectFlags::DEPTH)))
        .chain(stencil.map(|a| (a, vk::ImageAspectFlags::STENCIL)))
        .map(|(a, aspect)| (a.image_view, aspect, a.load_op))
        .collect();
    let anew = !given.flags.contains(vk::RenderingFlags::RESUMING) && given.view_mask == 0;
    let (area, layers) = (given.render_area, given.layer_count);
    let wholes = written_whole(&record(), device, (area, layers, anew), &slots);
    for attachment in colors.iter().chain(depth).chain(stencil) {
        if let Some(image) = image_of(device, attachment.image_view) {
            named.push(("an attachment", image, attachment.image_layout));
            let step = match wholes.contains(&image) {
                true => Step::WholeRendering,
                false => Step::Use("an attachment"),
            };
            steps.push((image, step));
        }
        if let Some(image) = image_of(device, attachment.resolve_image_view) {
            named.push((
                "a resolve attachment",
                image,
                attachment.resolve_image_layout,
            ));
            steps.push((image, Step::Use("a resolve attachment")));
        }
    }
    let colors: Vec<vk::ImageView> = colors.iter().map(|a| a.image_view).collect();
    began(command_buffer, device, named, steps, &colors);
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.cmd_begin_rendering)(command_buffer, info) }
}

/// An attachment of a rendering's begin as [`written_whole`] reads it: its view, an aspect it
/// writes, and that aspect's load.
type Slot = (vk::ImageView, vk::ImageAspectFlags, vk::AttachmentLoadOp);

/// The images whose first level a rendering's begin of `device`, as `record` knows its views and
/// images, writes whole as its loads begin, of the attachments of `slots`: each aspect of the
/// attachment's view named by a slot that clears it or does not care for it and by none that
/// loads it, over the render area `area` at the origin of the level's width and height, in every
/// layer of the view (its `layers` at least the view's), in a rendering that is `anew`: one that
/// resumes none and views no other layers.
fn written_whole(
    record: &Record,
    device: vk::Device,
    (area, layers, anew): (vk::Rect2D, u32, bool),
    slots: &[Slot],
) -> HashSet<vk::Image> {
    // Each image's aspects its views name, and those its slots write whole.
    let mut written: HashMap<vk::Image, [vk::ImageAspectFlags; 2]> = HashMap::new();
    let mut kept = HashSet::new();
    for &(view, aspect, load) in slots {
        let Some(&(image, _, range)) = record.views.get(&(device, view)) else {
            continue;
        };
        let level = record.extents.get(&(device, image)).is_some_and(|extent| {
            let size = [area.extent.width, area.extent.height, extent.depth];
            [area.offset.x, area.offset.y] == [0; 2] && size == [extent.width, extent.height, 1]
        });
        let whole = anew
            && level
            && range.base_mip_level == 0
            && layers >= range.layer_count
            && matches!(
                load,
                vk::AttachmentLoadOp::CLEAR | vk::AttachmentLoadOp::DONT_CARE
            );
        let [viewed, wrote] = written.entry(image).or_default();
        *viewed |= range.aspect_mask;
        match whole {
            true => *wrote |= aspect,
            false => {
                kept.insert(image);
            }
        }
    }
    (written.into_iter())
        .filter(|(image, [viewed, wrote])| !kept.contains(image) && wrote.contains(*viewed))
        .map(|(image, _)| image)
        .collect()
}

/// A rendering's begin on `command_buffer` of `device`: each of `named` is noted, `steps` are its
/// steps, and each colour attachment of `colors` whose view and image were made while recording
/// rendered.
fn began(
    command_buffer: vk::CommandBuffer,
    device: vk::Device,
    named: Vec<(&'static str, vk::Image, vk::ImageLayout)>,
    steps: Vec<(vk::Image, Step)>,
    colors: &[vk::ImageView],
) {
    step(command_buffer, steps);
    ordered(command_buffer, Ordered::Rendering);
    note(device, named);
    let mut record = record();
    for view in colors {
        let Some(&(image, view_type, range)) = record.views.get(&(device, *view)) else {
            continue;
        };
        if let Some(&(image_type, flags)) = record.made.get(&(device, image)) {
            record.rendered.push(Rendered {
                device,
                image,
                image_type,
                flags,
                view_type,
                range,
            });
        }
    }
}

/// `vkCreateRenderPass2`, its attachments' layouts as a pass begins them recorded.
unsafe extern "system" fn create_render_pass2(
    device: vk::Device,
    info: *const vk::RenderPassCreateInfo2<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    pass: *mut vk::RenderPass,
) -> vk::Result {
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    let result = unsafe { (driver.create_render_pass2)(device, info, allocator, pass) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    // SAFETY: the call wrote the object, of the caller's info, its attachments and subpasses.
    let (pass, attachments, subpasses) = unsafe {
        let info = &*info;
        (
            *pass,
            slice(info.p_attachments, info.attachment_count),
            slice(info.p_subpasses, info.subpass_count),
        )
    };
    let plain = subpasses.len() == 1 && subpasses.iter().all(|s| s.view_mask == 0);
    let mut roles = vec![("an attachment", false); attachments.len()];
    let mut role = |at: u32, what, color| {
        if let Some(r) = roles.get_mut(at as usize) {
            *r = (what, color);
        }
    };
    for subpass in subpasses {
        let count = subpass.color_attachment_count;
        // SAFETY: the subpass's references, as the caller's info holds them.
        let (colors, resolves) = unsafe {
            (
                slice(subpass.p_color_attachments, count),
                slice(subpass.p_resolve_attachments, count),
            )
        };
        for r in colors {
            role(r.attachment, "an attachment", true);
        }
        for r in resolves {
            role(r.attachment, RESOLVE, false);
        }
        let mut next = subpass.p_next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: each link of the subpass's chain, as the caller's info holds it.
        while let Some(link) = unsafe { next.as_ref() } {
            if link.s_type == vk::StructureType::SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE {
                // SAFETY: a structure of that type.
                let resolve =
                    unsafe { &*next.cast::<vk::SubpassDescriptionDepthStencilResolve<'_>>() };
                // SAFETY: its attachment, where it names one.
                if let Some(r) = unsafe { resolve.p_depth_stencil_resolve_attachment.as_ref() } {
                    role(r.attachment, RESOLVE, false);
                }
            }
            next = link.p_next;
        }
    }
    let attachments = (attachments.iter().zip(roles))
        .map(|(a, (what, color))| Begun {
            layout: a.initial_layout,
            what,
            color,
            loads: [a.load_op, a.stencil_load_op],
        })
        .collect();
    let begins = Begins { attachments, plain };
    record().render_passes.insert((device, pass), begins);
    result
}

/// `vkCreateFramebuffer`, its views and layers recorded.
unsafe extern "system" fn create_framebuffer(
    device: vk::Device,
    info: *const vk::FramebufferCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    framebuffer: *mut vk::Framebuffer,
) -> vk::Result {
    let driver = record().drivers[&device];
    // SAFETY: the caller's arguments, passed on.
    let result = unsafe { (driver.create_framebuffer)(device, info, allocator, framebuffer) };
    if result == vk::Result::SUCCESS {
        // SAFETY: the call wrote the framebuffer, of the caller's info and its views.
        let (framebuffer, views, layers) = unsafe {
            let info = &*info;
            (
                *framebuffer,
                slice(info.p_attachments, info.attachment_count),
                info.layers,
            )
        };
        (record().framebuffers).insert((device, framebuffer), (views.to_vec(), layers));
    }
    result
}

/// `vkCmdBeginRenderPass2`: each attachment's view's image in the layout its render pass object
/// begins it in, a rendering of its whole first level where the begin writes it whole, else used
/// ([`pass_begun`]), and each colour attachment rendered.
unsafe extern "system" fn cmd_begin_render_pass2(
    command_buffer: vk::CommandBuffer,
    begin: *const vk::RenderPassBeginInfo<'_>,
    contents: *const vk::SubpassBeginInfo<'_>,
) {
    let (device, driver) = driver_of(command_buffer);
    // SAFETY: the caller's begin info, whose chain is of Vulkan structures.
    let (info, grouped) = unsafe {
        let info = &*begin;
        let group = [vk::StructureType::DEVICE_GROUP_RENDER_PASS_BEGIN_INFO];
        (info, chain_holds(info.p_next, &group))
    };
    let (named, steps, colors) = pass_begun(&record(), device, info, grouped);
    began(command_buffer, device, named, steps, &colors);
    // SAFETY: the caller's arguments, passed on.
    unsafe { (driver.cmd_begin_render_pass2)(command_buffer, begin, contents) }
}

/// What a rendering's begin names: each image in the layout it names it in, where, each image's
/// step, and the colour attachments' views.
type Opened = (
    Vec<(&'static str, vk::Image, vk::ImageLayout)>,
    Vec<(vk::Image, Step)>,
    Vec<vk::ImageView>,
);

/// What a `vkCmdBeginRenderPass2` of `device` with `info` names, as `record` knows its render pass
/// object, its framebuffer and their views: each attachment's view's image in the layout the
/// object begins it in, where the begin names it; each one's step, a rendering of its whole first
/// level where the begin's loads write it whole ([`written_whole`]: of an object of one subpass
/// with no view mask, over the framebuffer's layers, `grouped` saying whether a device group's
/// render areas replace the begin's), else a use, a resolve attachment's always a use; and the
/// colour attachments' views.
fn pass_begun(
    record: &Record,
    device: vk::Device,
    info: &vk::RenderPassBeginInfo<'_>,
    grouped: bool,
) -> Opened {
    let begins = (record.render_passes.get(&(device, info.render_pass)))
        .cloned()
        .unwrap_or_default();
    let (views, layers) = (record.framebuffers.get(&(device, info.framebuffer)))
        .cloned()
        .unwrap_or_default();
    let laid: Vec<(vk::ImageView, Begun)> = views.into_iter().zip(begins.attachments).collect();
    // A resolve attachment's view is a use, as a dynamic rendering's resolve is.
    let mut slots: Vec<Slot> = Vec::new();
    for &(view, a) in laid.iter().filter(|(_, a)| a.what != RESOLVE) {
        let Some(&(_, _, range)) = record.views.get(&(device, view)) else {
            continue;
        };
        for aspect in [
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageAspectFlags::STENCIL,
        ] {
            if range.aspect_mask.contains(aspect) {
                let load = match aspect {
                    vk::ImageAspectFlags::STENCIL => a.loads[1],
                    _ => a.loads[0],
                };
                slots.push((view, aspect, load));
            }
        }
    }
    let anew = begins.plain && !grouped;
    let wholes = written_whole(record, device, (info.render_area, layers, anew), &slots);
    let (mut named, mut steps, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    for (view, a) in laid {
        if let Some(&(image, _, _)) = record.views.get(&(device, view)) {
            named.push((a.what, image, a.layout));
            let whole = a.what != RESOLVE && wholes.contains(&image);
            let step = match whole {
                true => Step::WholeRendering,
                false => Step::Use(a.what),
            };
            steps.push((image, step));
        }
        if a.color {
            colors.push(view);
        }
    }
    (named, steps, colors)
}

/// A first move from the general layout is an image's move home only as an acquire of its first
/// level from the external or foreign queue family, of an image made over memory another API
/// owns; for every other image, at another level, as a release or as a plain barrier it stays a
/// step that is no move home. The first such acquire moves it home and a later one is a use; a
/// plain barrier first is a step before its move home.
#[test]
fn a_first_move_from_the_general_layout_is_a_move_home_only_over_another_api_s_memory() {
    let general = vk::ImageLayout::GENERAL;
    let barrier = |from: u32, to: u32, level: u32| {
        vk::ImageMemoryBarrier2::default()
            .src_queue_family_index(from)
            .dst_queue_family_index(to)
            .old_layout(general)
            .new_layout(general)
            .subresource_range(vk::ImageSubresourceRange::default().base_mip_level(level))
    };
    let acquired = |step: Step| matches!(step, Step::Acquire);
    for other in [vk::QUEUE_FAMILY_EXTERNAL, vk::QUEUE_FAMILY_FOREIGN_EXT] {
        let acquire = barrier(other, 0, 0);
        assert!(
            acquired(barrier_step(&acquire, true)),
            "an acquire over another API's memory"
        );
        assert!(
            !acquired(barrier_step(&acquire, false)),
            "an acquire over the runtime's memory"
        );
        assert!(
            !acquired(barrier_step(&barrier(other, 0, 1), true)),
            "at another level"
        );
        assert!(
            !acquired(barrier_step(&barrier(0, other, 0), true)),
            "a release"
        );
    }
    let plain = barrier(vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED, 0);
    assert!(!acquired(barrier_step(&plain, true)), "a plain barrier");
    let undefined =
        barrier(vk::QUEUE_FAMILY_FOREIGN_EXT, 0, 0).old_layout(vk::ImageLayout::UNDEFINED);
    assert!(
        matches!(barrier_step(&undefined, false), Step::Home(_)),
        "from undefined"
    );

    use ash::vk::Handle as _;
    let device = vk::Device::from_raw(1);
    let [over, own] = [2, 3].map(vk::Image::from_raw);
    let command_buffer = vk::CommandBuffer::from_raw(4);
    let mut record = Record::default();
    record.homed.insert((device, over), false);
    record.homed.insert((device, own), false);
    let steps = vec![
        (over, Step::Acquire),
        (over, Step::Acquire),
        (own, Step::Use("a barrier")),
    ];
    record.steps.insert(command_buffer, steps);
    take(&mut record, device, command_buffer);
    let moves = &record.moves[&device];
    assert_eq!((moves.homes, moves.uses), (1, 2), "homes, uses");
    assert_eq!(moves.broken.len(), 1, "{:?}", moves.broken);
    assert!(
        moves.broken[0].ends_with("a barrier before its move home"),
        "{:?}",
        moves.broken
    );
}

/// A move of an image's first level from the undefined layout after its move home is made good by
/// a rendering that writes that level whole, and by no rendering short of one: one that loads it,
/// or writes part of it, follows the discard as a step that drops its bytes.
#[test]
fn a_whole_rendering_makes_a_discard_good_and_any_other_rendering_does_not() {
    use ash::vk::Handle;
    let device = vk::Device::from_raw(1);
    let [whole, short] = [2, 3].map(vk::Image::from_raw);
    let command_buffer = vk::CommandBuffer::from_raw(4);
    let mut record = Record::default();
    record.homed.insert((device, whole), false);
    record.homed.insert((device, short), false);
    let undefined = Step::Home(vk::ImageLayout::UNDEFINED);
    let steps = vec![
        (whole, undefined),
        (short, undefined),
        (whole, undefined),
        (short, undefined),
        (whole, Step::WholeRendering),
        (short, Step::Use("an attachment")),
    ];
    record.steps.insert(command_buffer, steps);
    take(&mut record, device, command_buffer);
    let moves = &record.moves[&device];
    assert_eq!(
        (moves.homes, moves.uses, moves.discards),
        (2, 2, 1),
        "homes, uses, discards"
    );
    assert_eq!(moves.broken.len(), 1, "{:?}", moves.broken);
    let shown = format!(
        "image {:#x}: a move from the undefined layout",
        short.as_raw()
    );
    assert!(moves.broken[0].starts_with(&shown), "{:?}", moves.broken);
}

/// A render pass object's begin makes a discard good where it writes the image's first level
/// whole, as a dynamic rendering's does: its attachment cleared or not cared for, over a render
/// area at the origin of the level's size, in every layer of the view, of an object of one subpass
/// with no view mask, with no device group's render areas. A begin over part of the level, one
/// that loads it, one in fewer layers than the view, one of a multiview subpass and one with a
/// device group's render areas follow the discard as uses that drop its bytes.
#[test]
fn a_render_pass_object_s_whole_begin_makes_a_discard_good_and_any_other_does_not() {
    use ash::vk::Handle;
    let device = vk::Device::from_raw(1);
    let command_buffer = vk::CommandBuffer::from_raw(2);
    let extent = vk::Extent3D {
        width: 64,
        height: 32,
        depth: 1,
    };
    let (clear, load) = (vk::AttachmentLoadOp::CLEAR, vk::AttachmentLoadOp::LOAD);
    let begins = |op, plain| Begins {
        attachments: vec![Begun {
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            what: "an attachment",
            color: true,
            loads: [op, vk::AttachmentLoadOp::DONT_CARE],
        }],
        plain,
    };
    let mut record = Record::default();
    let [cleared, loaded, multiview] = [10, 11, 12].map(vk::RenderPass::from_raw);
    record
        .render_passes
        .insert((device, cleared), begins(clear, true));
    record
        .render_passes
        .insert((device, loaded), begins(load, true));
    record
        .render_passes
        .insert((device, multiview), begins(clear, false));
    // Each case: its object, its render area's size, its view's and its framebuffer's layers,
    // whether a device group's render areas replace the begin's, and whether it writes the level
    // whole.
    let cases = [
        (cleared, [64, 32], [1, 1], false, true),
        (cleared, [64, 16], [1, 1], false, false),
        (loaded, [64, 32], [1, 1], false, false),
        (cleared, [64, 32], [2, 1], false, false),
        (multiview, [64, 32], [1, 1], false, false),
        (cleared, [64, 32], [1, 1], true, false),
    ];
    let mut images = Vec::new();
    let mut begun = Vec::new();
    for (at, &(pass, [width, height], [viewed, layers], grouped, _)) in (20..).zip(&cases) {
        let image = vk::Image::from_raw(at);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: viewed,
        };
        let view = vk::ImageView::from_raw(at + 100);
        let framebuffer = vk::Framebuffer::from_raw(at + 200);
        record.extents.insert((device, image), extent);
        record.homed.insert((device, image), false);
        (record.views).insert(
            (device, view),
            (image, vk::ImageViewType::TYPE_2D_ARRAY, range),
        );
        (record.framebuffers).insert((device, framebuffer), (vec![view], layers));
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D { width, height },
            });
        let (named, steps, colors) = pass_begun(&record, device, &info, grouped);
        assert_eq!(named.len(), 1, "one attachment named");
        assert_eq!(colors, [view], "its colour rendered");
        images.push(image);
        begun.extend(steps);
    }
    let undefined = Step::Home(vk::ImageLayout::UNDEFINED);
    let mut steps: Vec<(vk::Image, Step)> = (images.iter())
        .flat_map(|&image| [(image, undefined), (image, undefined)])
        .collect();
    steps.extend(begun);
    record.steps.insert(command_buffer, steps);
    take(&mut record, device, command_buffer);
    let moves = &record.moves[&device];
    let n = cases.len() as u64;
    assert_eq!(
        (moves.homes, moves.uses, moves.discards),
        (n, n, 1),
        "homes, uses, discards"
    );
    for (image, &(.., whole)) in images.iter().zip(&cases) {
        let shown = format!(
            "image {:#x}: a move from the undefined layout",
            image.as_raw()
        );
        let broken = moves.broken.iter().any(|b| b.starts_with(&shown));
        assert_eq!(broken, !whole, "{shown}: {:?}", moves.broken);
    }
    assert_eq!(moves.broken.len(), cases.len() - 1, "{:?}", moves.broken);
}

mod on_device {
    use super::{
        barriers, feedback_moves, forget, home_moves, moves, named, submit_thread_barriers,
        submitted, Ordered, Recording, COPY_IN,
    };
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{put, texels_of};
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, ClearColor, IndexClass, LoadAction, MemoryClass, PixelFormat, Region,
        RenderPassDescriptor, StorageMode, StoreAction, TextureDescriptor, TexturePlace,
        TextureType, TextureUsage,
    };
    use ash::vk;

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 8;
    const ROW: u64 = WIDTH as u64 * 4;
    /// The buffer's offset in its block: a multiple of every answer and memory alignment.
    const AT: u64 = 65_536;
    const LEN: u64 = 65_536;

    /// A texture over a Shared buffer in place keeps its image in the general layout through
    /// every command: in every barrier, copy and attachment of one command buffer that runs every
    /// blit entry that takes a texture over it, and a pass that renders to it where the device
    /// takes it in place as a render target, and in its descriptor and a read of its image; the
    /// one other layout named is preinitialized, the old layout of its move home. Where a draw
    /// reads the render target as an attachment of its own pass through the feedback loop (its
    /// linear image took the feedback usage), its second element of set 1 names the feedback
    /// layout, which only a pass with such a draw moves it to: no command here does.
    #[test]
    fn a_texture_over_a_buffer_in_place_is_in_the_general_layout_in_every_command() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer);
            let block = (device.take_block(MemoryClass::Shared, AT + LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, AT, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 2)).expect("a grant");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            forget();
            // A render target where the device takes one in place.
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let mut texture = (buffer.new_texture(&d, Some(first), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let renders = texture.copied_over().is_none();
            if !renders {
                drop(texture);
                forget();
                d.usage = TextureUsage::SHADER_READ;
                texture = (buffer.new_texture(&d, Some(first), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                // The linear tiling's answer.
                skipped(name, "no render target over a buffer in place");
            }
            assert!(texture.copied_over().is_none(), "{name}: in place");
            let mut plain_d = d;
            plain_d.usage = TextureUsage::SHADER_READ;
            plain_d.storage_mode = StorageMode::Shared;
            let plain = (device.new_texture(&plain_d, Some(first + 1)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let other = (device.new_buffer(block.id, 0, ROW * u64::from(HEIGHT), None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let size = [WIDTH, HEIGHT, 1];
            let packed = BufferLayout {
                offset: 0,
                bytes_per_row: ROW,
                bytes_per_image: 0,
            };
            let at = TexturePlace::default();
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let done = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            done(blit.copy_from_texture(&plain, at, size, &texture, at));
            done(blit.copy_from_texture(&texture, at, size, &plain, at));
            done(blit.copy_from_buffer(&other, packed, size, &texture, at));
            done(blit.copy_from_texture_to_buffer(&texture, at, size, &other, packed));
            done(blit.fill_buffer(&buffer, 0..pitch * u64::from(HEIGHT), 0x5A));
            blit.end_encoding();
            if renders {
                let mut pass = RenderPassDescriptor::default();
                let color = &mut pass.color_attachments[0];
                color.texture = Some(texture.clone());
                color.load_action = LoadAction::Clear;
                color.store_action = StoreAction::Store;
                color.clear_color = ClearColor {
                    red: 1.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                let encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
            }
            ran(name, &command_buffer);
            let mut bytes = vec![0; (ROW * u64::from(HEIGHT)) as usize];
            let whole = Region {
                origin: [0; 3],
                size,
            };
            (texture.image_bytes(&mut bytes, ROW, whole, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));

            let named = named(handle, texture.image());
            let general = vk::ImageLayout::GENERAL;
            let moved_home = |n: &&super::Named| {
                n.what == "a barrier's old layout" && n.layout == vk::ImageLayout::PREINITIALIZED
            };
            let looped = texture.looped();
            let second = |n: &&super::Named| {
                n.what == "descriptor"
                    && n.layout == vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
            };
            let others: Vec<String> = (named.iter())
                .filter(|n| n.layout != general && !moved_home(n) && !(looped && second(n)))
                .map(super::Named::shown)
                .collect();
            assert!(
                others.is_empty(),
                "{name}: layouts other than general named for the image in place: {others:?}"
            );
            assert_eq!(
                named.iter().filter(moved_home).count(),
                1,
                "{name}: one move home from preinitialized: {:?}",
                named.iter().map(super::Named::shown).collect::<Vec<_>>()
            );
            assert_eq!(
                named.iter().filter(second).count(),
                usize::from(looped),
                "{name}: the second element's feedback layout, where it reads through the loop"
            );
            let mut kinds: Vec<&str> = named.iter().map(|n| n.what).collect();
            kinds.sort_unstable();
            kinds.dedup();
            let mut expected = vec![
                "a barrier's new layout",
                "a barrier's old layout",
                "a copy from a buffer",
                "a copy to a buffer",
                "an image copy's destination",
                "an image copy's source",
                "descriptor",
            ];
            if renders {
                expected.push("an attachment");
            }
            expected.sort_unstable();
            assert_eq!(
                kinds, expected,
                "{name}: every kind of command named the image"
            );
            println!(
                "layouts: {name}: {} layouts named for the image in place, every one general but \
                 the move home's old one{}; kinds {kinds:?}",
                named.len(),
                match looped {
                    true => " and the second element's feedback layout",
                    false => "",
                }
            );
            drop((texture, plain, other, buffer, command_buffer, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// Every `vkCmdPipelineBarrier2` rt records is counted in [`crate::Metrics::barriers`], each
    /// in its cause: textures' moves home in an upload, a replace and a read of a texture's image
    /// through the staging region (each a barrier away from home and one back) and each upload's
    /// end, all upload barriers; a command buffer's blit between two textures, two blit barriers;
    /// a pass that renders a texture whose home is the shader-read layout, its start and its move
    /// home; and the segment's end. Counted against the barrier commands the device's table saw.
    /// Under unified image layouts the texture is at home in the general layout, which the pass
    /// renders it in: it moves nothing, so its end records no barrier, owing the segment's end
    /// the order (`floor::Capabilities::unified_layouts`).
    #[test]
    fn every_barrier_rt_records_is_counted() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let unified = device.core().capabilities.unified_layouts;
            let causes = |m: &crate::Metrics| {
                [
                    m.pass_start_barriers,
                    m.pass_home_barriers,
                    m.blit_barriers,
                    m.dispatch_hazard_barriers,
                    m.segment_end_barriers,
                    m.upload_barriers,
                    m.other_barriers,
                ]
            };
            let before = (device.counters().metrics(), barriers(handle));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 3)).expect("a grant");
            let new = |d: &TextureDescriptor, index| {
                (device.new_texture(d, Some(index))).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let (a, b) = (new(&d, first), new(&d, first + 1));
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let target = new(&d, first + 2);
            let size = [WIDTH, HEIGHT, 1];
            let written = vec![0x5Au8; (ROW * u64::from(HEIGHT)) as usize];
            put(&a, 0, 0, &written);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let at = TexturePlace::default();
            (blit.copy_from_texture(&a, at, size, &b, at))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            blit.end_encoding();
            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(target.clone());
            color.load_action = LoadAction::Clear;
            color.store_action = StoreAction::Store;
            let encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let read = texels_of(&b, 0, 0, written.len());
            assert_eq!(read, written, "{name}: the bytes through the copy");
            let after = (device.counters().metrics(), barriers(handle));
            let recorded = after.1 - before.1;
            // At least: a move home, two for the replace, an upload's end, two for the blit, two
            // for the pass (none under unified image layouts, where it moves nothing after the
            // blit's last barrier), the segment's end, two for the read and its upload's end.
            let least = if unified { 10 } else { 12 };
            assert!(
                recorded >= least,
                "{name}: {recorded} barrier commands recorded"
            );
            assert_eq!(
                after.0.barriers - before.0.barriers,
                recorded,
                "{name}: barriers counted, against the barrier commands recorded"
            );
            let grown: Vec<u64> = (causes(&after.0).into_iter())
                .zip(causes(&before.0))
                .map(|(after, before)| after - before)
                .collect();
            assert_eq!(
                grown.iter().sum::<u64>(),
                recorded,
                "{name}: the causes, against the barriers"
            );
            let uploads = grown[5];
            assert!(uploads >= 6, "{name}: {uploads} upload barriers");
            let pass_home = u64::from(!unified);
            assert_eq!(
                grown,
                [pass_home, pass_home, 2, 0, 1, uploads, 0],
                "{name}: pass start, pass home, blit, dispatch hazard, segment end, upload, other"
            );
            println!(
                "layouts: {name}: {recorded} barriers recorded, each counted in its cause: \
                 {grown:?}"
            );
        });
    }

    /// Every image barrier rt records that moves an image out of its home layout or back is
    /// counted in [`crate::Metrics::home_moves`], and no other: new textures of shader-read usage
    /// (a replace's destination, a blit's two sides, a mipmap chain's texture) and a target of
    /// shader-read and render-target usage, through a replace, a blit copy, a mipmap chain, a pass
    /// that clears the target and a read, counted against the moves the device's table saw
    /// (`crate::counters::home_moves` telling them). The work reads no attachment through the
    /// loop: no barrier names the feedback layout. On a device with unified image layouts
    /// (`floor::Capabilities::unified_layouts`) none is recorded, and every layout a command names
    /// for the four textures is the general one but a first move's undefined old layout and the
    /// feedback layout the target's second element names, through the loop; on a device without
    /// them, at least the moves listed below.
    #[test]
    fn every_home_move_rt_records_is_counted() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let unified = device.core().capabilities.unified_layouts;
            let before = (device.counters().metrics(), home_moves(handle));
            let looped_before = feedback_moves(handle);
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 4)).expect("a grant");
            let new = |d: &TextureDescriptor, index| {
                (device.new_texture(d, Some(index))).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let (a, b) = (new(&d, first), new(&d, first + 1));
            d.mipmap_level_count = 4;
            let chain = new(&d, first + 2);
            d.mipmap_level_count = 1;
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let target = new(&d, first + 3);
            let size = [WIDTH, HEIGHT, 1];
            let written = vec![0x69u8; (ROW * u64::from(HEIGHT)) as usize];
            put(&a, 0, 0, &written);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let at = TexturePlace::default();
            (blit.copy_from_texture(&a, at, size, &b, at))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (blit.generate_mipmaps(&chain)).unwrap_or_else(|error| panic!("{name}: {error}"));
            blit.end_encoding();
            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(target.clone());
            color.load_action = LoadAction::Clear;
            color.store_action = StoreAction::Store;
            let encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let read = texels_of(&b, 0, 0, written.len());
            assert_eq!(read, written, "{name}: the bytes through the copy");
            let after = (device.counters().metrics(), home_moves(handle));
            let (counted, recorded) =
                (after.0.home_moves - before.0.home_moves, after.1 - before.1);
            let form = if unified { "unified" } else { "own" };
            println!("home moves: {name}: {form} layouts: {recorded} recorded, {counted} counted");
            assert_eq!(
                counted, recorded,
                "{name}: home moves counted, against those recorded"
            );
            if unified {
                assert_eq!(recorded, 0, "{name}: home moves under unified layouts");
                let first = vk::ImageLayout::UNDEFINED;
                let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
                for texture in [&a, &b, &chain, &target] {
                    for n in named(handle, texture.image()) {
                        let second = n.what == "descriptor" && n.layout == looped;
                        assert!(
                            [vk::ImageLayout::GENERAL, first].contains(&n.layout) || second,
                            "{name}: under unified layouts, {}",
                            n.shown()
                        );
                    }
                }
            } else {
                // At least: the replace's move home (its move away discards), the blit's source
                // away and both sides home (the destination's move away discards), the chain's
                // first level away, its two levels between blits and its two ranges home (its
                // other levels' moves away discard), the pass's target away and home, and the
                // read's two.
                assert!(recorded >= 13, "{name}: {recorded} home moves recorded");
            }
            assert_eq!(
                feedback_moves(handle) - looped_before,
                0,
                "{name}: no barrier names the feedback layout"
            );
            drop((a, b, chain, target, command_buffer, queue));
        });
    }

    /// The barriers the submit thread records are counted in
    /// [`crate::Metrics::submit_barriers`] but the one after textures' zeroing
    /// ([`crate::Metrics::texture_clear_barriers`]), and the rest of
    /// [`crate::Metrics::barriers`] are those recorded off it. First, new textures that no call
    /// uses before a command buffer's submission, which blits one into another: the submit thread
    /// moves them home, zeroing them, and ends the upload, so every barrier of theirs is its own,
    /// and the blit's and the segment's end are recorded at the calls. Then, over those textures,
    /// home now: a replace, a blit, a pass and a read. The read's and the command buffer's barriers
    /// are recorded at the calls; the two around the replace's copy, its upload's last, and each
    /// upload's end on the submit thread, with no zeroing. Counted against the barrier commands the device's table saw on each thread.
    #[test]
    fn the_submit_thread_s_barriers_are_counted_apart() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            // The barriers counted, the submit thread's and those after clears, then the barrier
            // commands seen and the submit thread's.
            let read = || {
                let m = device.counters().metrics();
                [
                    m.barriers,
                    m.submit_barriers,
                    m.texture_clear_barriers,
                    barriers(handle),
                    submit_thread_barriers(handle),
                ]
            };
            let grown = |before: [u64; 5]| {
                let after = read();
                std::array::from_fn::<u64, 5, _>(|at| after[at] - before[at])
            };
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 3)).expect("a grant");
            let new = |d: &TextureDescriptor, index| {
                (device.new_texture(d, Some(index))).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let before = read();
            let (a, b) = (new(&d, first), new(&d, first + 1));
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let target = new(&d, first + 2);
            let size = [WIDTH, HEIGHT, 1];
            let at = TexturePlace::default();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            (blit.copy_from_texture(&a, at, size, &b, at))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            blit.end_encoding();
            ran(name, &command_buffer);
            let [all, submit, clears, recorded, on_submit] = grown(before);
            println!(
                "submit barriers: {name}: new textures: {recorded} recorded, {on_submit} on the \
                 submit thread; counted {all}, {submit} at submission, {clears} after clears"
            );
            assert!(
                clears >= 1,
                "{name}: the textures' zeroing, a barrier after it"
            );
            // At least the textures' move home and the upload's end.
            assert!(submit >= 2, "{name}: {submit} submit barriers");
            assert_eq!(
                (all, submit + clears),
                (recorded, on_submit),
                "{name}: new textures: the barriers and the submit thread's, against those seen"
            );
            let before = read();
            let written = vec![0x3Cu8; (ROW * u64::from(HEIGHT)) as usize];
            put(&a, 0, 0, &written);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            (blit.copy_from_texture(&a, at, size, &b, at))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            blit.end_encoding();
            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(target.clone());
            color.load_action = LoadAction::Clear;
            color.store_action = StoreAction::Store;
            let encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let bytes = texels_of(&b, 0, 0, written.len());
            assert_eq!(bytes, written, "{name}: the bytes through the copy");
            let [all, submit, clears, recorded, on_submit] = grown(before);
            println!(
                "submit barriers: {name}: calls: {recorded} recorded, {on_submit} on the submit \
                 thread; counted {all}, {submit} at submission, {clears} after clears"
            );
            assert_eq!(clears, 0, "{name}: no texture zeroed");
            // At least two for the replace, the last copy of its upload, that upload's end and the
            // read's.
            assert!(submit >= 4, "{name}: {submit} submit barriers");
            // At least two for the blit, two for the pass (none under unified image layouts, where
            // the target moves nothing), the segment's end and two for the read.
            let least = if device.core().capabilities.unified_layouts {
                5
            } else {
                7
            };
            assert!(
                all - submit >= least,
                "{name}: {} barriers at the calls",
                all - submit
            );
            assert_eq!(
                (all, submit),
                (recorded, on_submit),
                "{name}: calls: the barriers and the submit thread's, against those seen"
            );
            drop((a, b, target, command_buffer, queue));
        });
    }

    /// A command buffer's end timestamp is its last command, after its tail: a blit writes a
    /// texture over a Shared buffer in an image of its own (a texel off the linear image's memory
    /// alignment), so the command buffer's last segment ends with the copy of that image back to
    /// the buffer and its end barrier, and only then the end timestamp (the pair's second query,
    /// an odd one), which `vkCmdWriteTimestamp2` orders after every earlier command. In every
    /// command buffer the device submits, the uploads among them, an end timestamp is the last
    /// command seen. lavapipe makes the texture an image of its own; a device that takes it in
    /// place runs no copy back, and the test says so.
    #[test]
    fn a_command_buffer_s_end_timestamp_follows_its_tail() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer);
            let block = (device.take_block(MemoryClass::Shared, AT + LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, AT, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let source = (device.new_buffer(block.id, 0, ROW * u64::from(HEIGHT), None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ;
            let texture = (buffer.new_texture(&d, Some(first), 4, pitch))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let copied = texture.copied_over().is_some();
            if cfg!(m2v_cpu_icd) {
                assert!(copied, "{name}: an image of its own");
            }
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let packed = BufferLayout {
                offset: 0,
                bytes_per_row: ROW,
                bytes_per_image: 0,
            };
            let (size, at) = ([WIDTH, HEIGHT, 1], TexturePlace::default());
            (blit.copy_from_buffer(&source, packed, size, &texture, at))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            blit.end_encoding();
            ran(name, &command_buffer);
            let submitted = submitted(handle);
            for order in &submitted {
                let end = order
                    .iter()
                    .position(|c| matches!(c, Ordered::Stamp(q) if q % 2 == 1));
                if let Some(at) = end {
                    assert_eq!(
                        at + 1,
                        order.len(),
                        "{name}: an end stamp not last: {order:?}"
                    );
                }
            }
            // The tail: the copy back between its two barriers, the end barrier, the end stamp.
            let tail = |order: &Vec<Ordered>| match order.as_slice() {
                [.., Ordered::CopyToBuffer, Ordered::Barrier, Ordered::Barrier, last] => {
                    matches!(last, Ordered::Stamp(q) if q % 2 == 1)
                }
                _ => false,
            };
            let tails = submitted.iter().filter(|order| tail(order)).count();
            println!("end stamp: {name}: image of its own {copied}; {tails} tails: {submitted:?}");
            assert_eq!(tails, usize::from(copied), "{name}: {submitted:?}");
            drop((command_buffer, queue, texture, source, buffer));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A texture over a Shared buffer in an image of its own (its rows one alignment past the
    /// device's own pitch, which no linear image takes), used by a blit and written by one in each
    /// of two command buffers: every copy of the buffer's bytes into its image moves the image from
    /// the undefined layout, as the copy writes its whole level and slice, and every copy back
    /// moves it from home, which keeps its texels. In the order the queue runs them, each move from
    /// undefined after the image's move home is a discard that a copy into its whole level
    /// follows, and no step is out of order (`moves`).
    #[test]
    fn an_over_image_is_copied_in_from_undefined_and_back_from_home() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let answer = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = ROW.next_multiple_of(answer) + answer;
            let block = (device.take_block(MemoryClass::Shared, AT + LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let buffer = (device.new_buffer(block.id, AT, LEN, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 2)).expect("a grant");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let texture = (buffer.new_texture(&d, Some(first), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (_, over) = (texture.copied_over()).unwrap_or_else(|| {
                panic!("{name}: rows one alignment past the pitch take an image of its own")
            });
            let mut plain_d = d;
            plain_d.usage = TextureUsage::SHADER_READ;
            plain_d.storage_mode = StorageMode::Private;
            let plain = (device.new_texture(&plain_d, Some(first + 1)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let size = [WIDTH, HEIGHT, 1];
            let at = TexturePlace::default();
            let queue = device.new_command_queue(4).expect("a queue");
            let before = moves(handle);
            for _ in 0..2 {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                let done = |result: Result<(), crate::Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                done(blit.copy_from_texture(&texture, at, size, &plain, at));
                done(blit.copy_from_texture(&plain, at, size, &texture, at));
                blit.end_encoding();
                ran(name, &command_buffer);
            }
            // Each copy's old layout: the last barrier's for the image before it.
            let (mut old, mut into, mut back) = (None, Vec::new(), Vec::new());
            for n in named(handle, over.image) {
                match n.what {
                    "a barrier's old layout" => old = Some(n.layout),
                    COPY_IN => into.push(old),
                    "a copy to a buffer" => back.push(old),
                    _ => {}
                }
            }
            // Each layout by its number (`VkImageLayout`).
            let shown = |froms: &[Option<vk::ImageLayout>]| -> Vec<Option<i32>> {
                froms
                    .iter()
                    .map(|from| from.map(vk::ImageLayout::as_raw))
                    .collect()
            };
            let (ins, backs, home) = (shown(&into), shown(&back), over.layout.as_raw());
            println!("over copy layouts: {name}: copies in from {ins:?}, back from {backs:?}, home {home}");
            assert!(
                into.len() >= 2 && !back.is_empty(),
                "{name}: two copies in and a copy back: in {ins:?}, back {backs:?}"
            );
            assert!(
                into.iter()
                    .all(|&from| from == Some(vk::ImageLayout::UNDEFINED)),
                "{name}: each copy in from undefined (0): {ins:?}"
            );
            assert!(
                back.iter().all(|&from| from == Some(over.layout)),
                "{name}: each copy back from home ({home}): {backs:?}"
            );
            let after = moves(handle);
            assert!(
                after.broken.is_empty(),
                "{name}: steps out of order: {:?}",
                after.broken
            );
            assert!(
                after.discards - before.discards >= 2,
                "{name}: the discards taken, each with its whole copy: {after:?}"
            );
            drop((queue, plain, texture, buffer));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A copy from a buffer into a texture of its own memory moves its level and layer from the
    /// undefined layout where it writes the whole subresource, and from home where it does not
    /// (`TextureObject::away_into`), through each entry that records one: a blit's
    /// `copy_from_buffer` into the whole first level, then into the second short of its edge, and
    /// `replace_region` of the whole first level. Each copy's move is the last barrier naming the
    /// image before it.
    #[test]
    fn a_whole_copy_in_moves_from_undefined_through_each_entry_and_a_short_one_from_home() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let block = (device.take_block(MemoryClass::Shared, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let source = (device.new_buffer(block.id, 0, LEN, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
            d.mipmap_level_count = 2;
            d.usage = TextureUsage::SHADER_READ;
            d.storage_mode = StorageMode::Shared;
            let texture = (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let packed = BufferLayout {
                offset: 0,
                bytes_per_row: ROW,
                bytes_per_image: 0,
            };
            let level = |level| TexturePlace {
                level,
                ..TexturePlace::default()
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let done = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            done(blit.copy_from_buffer(&source, packed, [WIDTH, HEIGHT, 1], &texture, level(0)));
            let short = [WIDTH / 2 - 1, HEIGHT / 2, 1];
            done(blit.copy_from_buffer(&source, packed, short, &texture, level(1)));
            blit.end_encoding();
            ran(name, &command_buffer);
            let texels = vec![0x5a; (ROW * u64::from(HEIGHT)) as usize];
            put(&texture, 0, 0, &texels);
            // The read's submission takes the upload, which records its last copies then.
            assert_eq!(texels_of(&texture, 0, 0, texels.len()), texels, "{name}");
            // Each copy's old layout, by its number: the last barrier's for the image before it.
            let (mut old, mut froms) = (None, Vec::new());
            for n in named(handle, texture.image()) {
                match n.what {
                    "a barrier's old layout" => old = Some(n.layout.as_raw()),
                    COPY_IN => froms.push(old),
                    _ => {}
                }
            }
            println!("whole copy in layouts: {name}: copies in from {froms:?}");
            let undefined = Some(vk::ImageLayout::UNDEFINED.as_raw());
            assert!(
                froms.len() == 3
                    && froms[0] == undefined
                    && froms[1].is_some_and(|from| Some(from) != undefined)
                    && froms[2] == undefined,
                "{name}: the blit's whole copy from undefined (0), its short copy from home, \
                 replace_region's whole copy from undefined: {froms:?}"
            );
            drop((command_buffer, queue, texture, source));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A `Clear` pass over the whole of level 1 of slice 1 of a two-level, two-slice texture of
    /// shader-read and render-target usage keeps the other three subresources' texels, and moves
    /// nothing from the undefined layout. Each subresource first takes a `Clear` pass of a colour
    /// of its own; the last pass clears level 1 of slice 1 to a fifth, and each subresource then
    /// reads back its own colour. The last pass's moves of the image, where it makes any (a device
    /// without unified image layouts, whose texture's home is not the layout the pass renders in),
    /// are printed by their old layouts: the first is its home's. A barrier of the image between
    /// equal layouts moves nothing.
    #[test]
    fn a_whole_level_clear_keeps_every_other_level_and_slice() {
        let _recording = Recording::start();
        each_device(|name, _, device| {
            let handle = device.core().device.handle();
            let mut d = TextureDescriptor::new(
                TextureType::Type2DArray,
                PixelFormat::RGBA8Unorm,
                WIDTH,
                HEIGHT,
            );
            d.mipmap_level_count = 2;
            d.array_length = 2;
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Shared;
            let texture = (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            // A pass that clears `level` of `slice` whole to opaque `red` codes of 255.
            let clear = |level: u32, slice: u32, red: u8| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut pass = RenderPassDescriptor::default();
                let color = &mut pass.color_attachments[0];
                color.texture = Some(texture.clone());
                color.level = level;
                color.slice = slice;
                color.load_action = LoadAction::Clear;
                color.store_action = StoreAction::Store;
                color.clear_color = ClearColor {
                    red: f64::from(red) / 255.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 1.0,
                };
                let encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
            };
            let olds = || {
                (named(handle, texture.image()).windows(2))
                    .filter(|pair| {
                        pair[0].what == "a barrier's old layout" && pair[0].layout != pair[1].layout
                    })
                    .map(|pair| pair[0].layout)
                    .collect::<Vec<_>>()
            };
            let reds = [(0, 0, 51), (0, 1, 102), (1, 0, 153), (1, 1, 204)];
            for (level, slice, red) in reds {
                clear(level, slice, red);
            }
            let before = olds().len();
            clear(1, 1, 255);
            // The old layouts by their numbers (`VkImageLayout`).
            let last: Vec<i32> = (olds().split_off(before).into_iter())
                .map(|layout| layout.as_raw())
                .collect();
            println!("whole level clear: {name}: the last pass's moves of the image from {last:?}");
            assert!(
                !last.contains(&vk::ImageLayout::UNDEFINED.as_raw()),
                "{name}: the last pass moves the image from the undefined layout (0): {last:?}"
            );
            for (level, slice, red) in [(0, 0, 51), (0, 1, 102), (1, 0, 153), (1, 1, 255)] {
                let [width, height] = [WIDTH >> level, HEIGHT >> level];
                let row = u64::from(width) * 4;
                let mut bytes = vec![0xee; (row * u64::from(height)) as usize];
                let len = bytes.len() as u64;
                let region = Region {
                    origin: [0; 3],
                    size: [width, height, 1],
                };
                (texture.get_bytes(&mut bytes, row, len, region, level, slice))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                assert!(
                    bytes.chunks(4).all(|texel| texel == [red, 0, 0, 255]),
                    "{name}: level {level} of slice {slice} holds red {red}, from {:?}",
                    &bytes[..4]
                );
            }
            drop((texture, queue));
        });
    }
}

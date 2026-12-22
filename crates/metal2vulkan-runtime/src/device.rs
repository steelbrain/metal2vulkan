//! The device: one `VkDevice` for every command queue, every guest process and the compositor;
//! its queue, its memory blocks, its threads, quiesce and teardown.

use crate::arrays::Arrays;
use crate::block::{Block, Claim};
use crate::cache::{self, Caches};
use crate::command::DeviceLoss;
use crate::complete::{self, Done};
use crate::counters::{Counters, Gauge, Site};
use crate::error::{Error, Refusal};
use crate::export::Exports;
use crate::extension::{self, ConsumerFeature, DeviceExtension};
use crate::fault::{LossTiming, RecentCommandBuffer};
use crate::fill::Filler;
use crate::floor;
use crate::hazard::{HeapIds, Ids};
use crate::import::Imports;
use crate::instance::{Instance, PhysicalDevice};
use crate::kernel_map::KernelMap;
use crate::memory::{self, BlockId, BlockMappings, Memory, MemoryClass, Pool};
use crate::pass::ResolveModes;
use crate::pipeline::{PUSH_STAGES, VOTE_BYTES};
use crate::places::Places;
use crate::positions::SamplePosition;
use crate::reaper::{self, Job, Reaper};
use crate::record::Recorders;
use crate::ring::Ring;
use crate::sampler::{Constexpr, SamplerTable};
use crate::submit::{self, Work};
use crate::submit_calls::SubmitCalls;
use crate::times::{StampPools, Ticks};
use crate::visibility::OcclusionPools;
use ash::vk;
use metal2vulkan::device::{ApiVersion, DeviceDescription, KERNEL_BUFFER_BINDINGS};
use metal2vulkan::metal::{ArgumentBuffersTier, ReadWriteTextureTier};
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{c_char, CString};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// `MTLDevice`, over one `VkDevice` that every command queue, every guest process and the
/// compositor share.
///
/// A cheap handle: clones share one device, and every object made from it holds a clone, except
/// a committed command buffer. Blocks the consumer holds do not, and nothing the runtime keeps for
/// itself counts as a handle of the device: what a command buffer keeps of a buffer, a texture or
/// a sampler state it used is the object alone.
///
/// The runtime runs four threads: the block-maker, which makes the pool's allocations ahead of need
/// and the runtime's fixed-size internals (the zero source and the parameter ring's blocks) off
/// every caller's thread, and frees device memory; the submit thread, which
/// runs every scheduled handler; the completion thread, which runs every completed handler and
/// listener; and the reaper, which frees the semaphores and command pools the others give up, one
/// at a time, so no driver free runs on the completion thread. A make of a render state's
/// pipelines on a device without the attachment feedback loop starts one more, which lives only for
/// that make ([`RenderPipelineState::finish_pipeline`](crate::RenderPipelineState::finish_pipeline)). The device is torn down when the
/// last handle is dropped: the submit thread submits what is ready and ends what it holds with
/// [`CommandBufferError::NotRun`](crate::CommandBufferError::NotRun); the completion thread
/// retires the rest as the GPU completes it; the threads are joined; then every allocation is
/// freed, after [`BlockMappings::unmap`] for each the consumer mapped, and the
/// `VkDevice` is destroyed; every gauge reads zero only then. A last handle dropped on the
/// consumer's thread tears the device down in that drop, and so the drop waits, with no deadline,
/// for every scheduled and completed handler of a command buffer still to retire, every listener
/// whose value is reached before the threads end, and every [`BlockMappings`] hook or import
/// release the block-maker thread runs, to return: a handler, listener or hook that waits for a
/// lock the dropping thread holds never lets the drop return. Where the last handle drops in a
/// handler or a listener, the reaper runs the teardown once the handler returns, and the consumer
/// calls [`Instance::wait_until_devices_torn_down`](crate::Instance::wait_until_devices_torn_down)
/// before it drops its instance or exits. Nothing relies on a static destructor or an `atexit`
/// handler: the consumer drops every handle before the process exits, or, where a handle is still
/// out, calls [`quiesce`](Device::quiesce) and ends with `_exit`. `exit()` with a live device is
/// supported on no device.
#[derive(Clone)]
pub struct Device {
    shared: Arc<Shared>,
}

/// What the device's handles share: the core and the runtime's threads, which hold the core but
/// no handle.
struct Shared {
    core: Arc<Core>,
    threads: Mutex<Threads>,
}

/// The runtime's threads, each until it is stopped.
#[derive(Default)]
struct Threads {
    blocks: Option<Runner>,
    submit: Option<Runner>,
    complete: Option<Runner>,
    reaper: Option<Runner>,
}

struct Runner {
    handle: JoinHandle<()>,
    ended: Arc<Ended>,
    role: Role,
}

/// What a runtime thread does.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Not a runtime thread.
    None,
    Blocks,
    /// The submit thread: it runs the consumer's scheduled handlers.
    Submit,
    /// The completion thread: it runs the consumer's completed handlers and listeners.
    Complete,
    Reaper,
}

/// Set as a runtime thread ends, so a stop can wait for it with a deadline.
#[derive(Default)]
struct Ended {
    flag: Mutex<bool>,
    changed: Condvar,
}

/// Marks its thread ended when dropped, after the thread's body, panics included.
struct Ending(Arc<Ended>);

impl Drop for Ending {
    fn drop(&mut self) {
        *lock(&self.0.flag) = true;
        self.0.changed.notify_all();
    }
}

/// The devices of one instance not yet torn down, and the runtime threads that ran a teardown,
/// until a wait joins them ([`Instance::wait_until_devices_torn_down`]).
#[derive(Default)]
pub(crate) struct Teardowns {
    state: Mutex<Torn>,
    changed: Condvar,
}

#[derive(Default)]
struct Torn {
    /// The devices whose core has not dropped its last field.
    live: usize,
    /// The runtime threads that ran a teardown and are not yet joined: those still ending, as
    /// each hand joins the ones that have ended.
    threads: Vec<Runner>,
}

/// A device's count among its instance's [`Teardowns`]: the core's last field, which drops once
/// every other field has, the `VkDevice` destroyed among them.
pub(crate) struct Live(Arc<Teardowns>);

impl Drop for Live {
    fn drop(&mut self) {
        lock(&self.0.state).live -= 1;
        self.0.changed.notify_all();
    }
}

impl Teardowns {
    /// Counts a new device of the instance until its core's last field drops.
    pub(crate) fn live(self: &Arc<Self>) -> Live {
        lock(&self.state).live += 1;
        Live(Arc::clone(self))
    }

    /// Keeps `runner`, the runtime thread that ran a teardown and ends once it returns, for a
    /// wait to join, and joins those kept earlier that have ended.
    fn hand(&self, runner: Runner) {
        let ended: Vec<Runner> = {
            let mut torn = lock(&self.state);
            let (ended, running) =
                (torn.threads.drain(..)).partition(|kept: &Runner| kept.handle.is_finished());
            torn.threads = running;
            torn.threads.push(runner);
            ended
        };
        for kept in ended {
            // A thread that panicked has ended all the same.
            let _ = kept.handle.join();
        }
    }

    /// Waits, up to `deadline`, for every device counted to drop its core's last field, then
    /// for each thread handed to end, and joins it: true once all have. False at once on a
    /// thread of the runtime, which would wait for itself.
    pub(crate) fn wait(&self, deadline: Option<Instant>) -> bool {
        if SERVES.get().1 != Role::None {
            return false;
        }
        let mut torn = lock(&self.state);
        while torn.live > 0 {
            torn = match deadline {
                None => (self.changed.wait(torn)).unwrap_or_else(PoisonError::into_inner),
                Some(deadline) => {
                    let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                        return false;
                    };
                    (self.changed.wait_timeout(torn, left))
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
            };
        }
        // No device is left to hand a thread: each one handed has ended its teardown, and ends.
        while let Some(runner) = torn.threads.pop() {
            if !runner.ended.wait(deadline) {
                torn.threads.push(runner);
                return false;
            }
            // A thread that panicked has ended all the same.
            let _ = runner.handle.join();
        }
        true
    }
}

thread_local! {
    /// The core a runtime thread serves, by address, and its role; 0 and `Role::None` on every
    /// other thread. Constant and without a destructor, so it reads the same while the thread's
    /// other thread-locals are torn down (in `exit()`).
    static SERVES: Cell<(usize, Role)> = const { Cell::new((0, Role::None)) };
}

/// The role of this thread for `core`.
/// Whether this thread is `core`'s completion thread, which runs its completed handlers and its
/// listeners.
pub(crate) fn on_completion_thread(core: &Arc<Core>) -> bool {
    role(core) == Role::Complete
}

/// Whether this thread is one of `core`'s threads that run the consumer's code: the submit thread
/// (its scheduled handlers) or the completion thread (its completed handlers and listeners).
pub(crate) fn on_handler_thread(core: &Arc<Core>) -> bool {
    matches!(role(core), Role::Submit | Role::Complete)
}

fn role(core: &Arc<Core>) -> Role {
    let (serves, role) = SERVES.get();
    if serves == Arc::as_ptr(core) as usize {
        role
    } else {
        Role::None
    }
}

/// The device itself: what the runtime's threads, every block and every object a command buffer
/// keeps hold.
pub(crate) struct Core {
    pub(crate) instance: Instance,
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    /// The family of the device's queue, which ownership transfers name as the device's own.
    pub(crate) family: u32,
    extensions: Vec<CString>,
    /// The consumer's features enabled.
    consumer_features: Vec<ConsumerFeature>,
    /// The device's one queue, the first of `family`, behind the lock that Vulkan's external
    /// synchronization of a queue needs: the runtime's submissions and binds hold it for their
    /// calls, and the consumer's presents for theirs ([`Device::with_present_queue`]). One queue
    /// on every device, as presenting on a second queue of the family lost the device within
    /// seconds on GTX 10-series cards under NVIDIA's Windows drivers 581 and 582 (the crate's
    /// README, "Presenting"); the device tests
    /// `every_device_is_made_with_one_queue_however_many_its_family_offers` and
    /// `every_device_gets_one_queue_and_presents_and_submits_on_it` hold it.
    pub(crate) queue: Mutex<vk::Queue>,
    pub(crate) memory_types: floor::MemoryTypes,
    /// The flushes and invalidates of Shared memory where its type is not host-coherent: the
    /// device's atom, and the command buffers in flight that may write Shared memory
    /// (`crate::coherence`). `None` where the Shared type is host-coherent, decided at the make:
    /// such a device keeps no ranges and makes no call.
    pub(crate) coherence: Option<crate::coherence::Coherence>,
    /// The device-local memory types, one bit each: a texture's image takes the first its
    /// requirements allow.
    pub(crate) device_local: u32,
    /// The `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` memory types without `HOST_VISIBLE` or
    /// `PROTECTED`, one bit each: a standalone transient `Memoryless` attachment takes a dedicated
    /// allocation from one of these, preferring `device_local`.
    pub(crate) lazily_allocated: u32,
    unified_memory: bool,
    pub(crate) counters: Counters,
    /// What the device's timestamps count.
    pub(crate) ticks: Ticks,
    /// The clock calibration extension's commands, which read the GPU's clock with the host's,
    /// where the floor chose one (`floor::CALIBRATED_TIMESTAMP_EXTENSIONS`); none on a device
    /// without clock calibration, which pairs the clocks at completions (`times::Calibration`).
    pub(crate) calibrated: Option<crate::times::CalibratedTimestamps>,
    /// Device creation enabled the attachment feedback loop (`floor::Capabilities::feedback_loop`):
    /// a draw reads an attachment of its pass with the image in the feedback layout, and sets the
    /// loop's enable, which every render pipeline takes as dynamic state, to the colour aspect
    /// where it reads one through the loop (`crate::render_encoder`).
    pub(crate) feedback_loop: bool,
    /// `VK_EXT_attachment_feedback_loop_dynamic_state`'s command, where device creation enabled the
    /// attachment feedback loop ([`feedback_loop`](Self::feedback_loop)): each draw sets the loop's
    /// enable through it where it changes (`crate::command::Building::loop_needed`).
    pub(crate) loop_enable: Option<ash::ext::attachment_feedback_loop_dynamic_state::Device>,
    /// Device creation enabled the tile image's colour read (`floor::Capabilities::
    /// tile_image_color_read`): every render content is lowered under
    /// `VariantKey::tile_image_attachments`, and a draw reads a colour attachment its fragment
    /// function fetches in place through its tile image where the attachment allows it
    /// (`crate::render_encoder`'s attachment reads), with no barrier.
    pub(crate) tile_image_color_read: bool,
    /// Device creation enabled unified image layouts (`floor::Capabilities::unified_layouts`):
    /// every image's home is the general layout, and a pass, blit, copy or staging write uses an
    /// image there with no move ([`home`](Self::home)).
    pub(crate) unified_layouts: bool,
    /// Whether the own inputs form orders its colour reads in primitive order
    /// ([`floor::Capabilities::raster_order`]).
    pub(crate) raster_order: bool,
    /// Without the loop, every pass renders through a render pass object (`crate::render_pass`):
    /// the render pass objects the device keeps.
    pub(crate) render_passes: crate::render_pass::RenderPasses,
    /// Device creation enabled `bufferDeviceAddressCaptureReplay`
    /// (`floor::Capabilities::buffer_device_address_capture_replay`): allocations and buffers
    /// carry their opaque capture addresses, and a block's capture (`Device::capture_info`)
    /// can be replayed on a new device to restore the same device addresses.
    pub(crate) capture_replay: bool,
    /// Device creation enabled graphics pipeline libraries
    /// (`floor::Capabilities::pipeline_libraries`): every render content is made as libraries,
    /// each of its `VkPipeline`s a fast link of them (`crate::render`).
    pub(crate) pipeline_libraries: bool,
    /// The driver-bug row `floor::DriverBug::LinearPlanePitch` applies to the device's driver
    /// (`floor::Capabilities::driver_bugs`): a texture over a dma-buf whose explicit
    /// `DRM_FORMAT_MOD_LINEAR` plane's pitch the driver misreads is the counted copy
    /// (`texture::explicit_image`).
    pub(crate) linear_plane_pitch: bool,
    /// `VK_EXT_device_fault`'s command, where device creation enabled it (where the device lists
    /// it): a lost device's fault report, read once, at its first loss (`crate::fault`).
    pub(crate) fault: Option<ash::ext::device_fault::Device>,
    /// `VK_EXT_mesh_shader`'s draw commands, where device creation enabled it with its stages
    /// (`floor::MESH_EXTENSIONS`): a mesh render pipeline state's draws record them.
    pub(crate) mesh: Option<ash::ext::mesh_shader::Device>,
    /// `VK_EXT_device_generated_commands`' entry points, limits and the indirect command buffers'
    /// caches, where device creation enabled it (`floor::Capabilities::indirect_commands`); an
    /// indirect command buffer is refused without them.
    pub(crate) indirect: Option<crate::indirect::Indirect>,
    /// Device creation enabled `linearColorAttachment` (`VK_NV_linear_color_attachment`, where
    /// the device lists it): an opaque handle's surface plane whose format's `LINEAR` tiling
    /// renders through `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` alone lies in place
    /// (`crate::surface`), its image marked: a pass of such planes alone renders it in place, and
    /// a pass that mixes it with another attachment renders it through its stand-in
    /// (`crate::pass::StandIn`).
    pub(crate) linear_attachments: bool,
    /// The depth and stencil resolve modes a render pass may resolve by.
    pub(crate) resolve_modes: ResolveModes,
    /// `VK_EXT_sample_locations`' commands and sample counts, where device creation enabled it
    /// and its properties hold what a pass's sample positions need
    /// ([`Locations::offered`](crate::positions::Locations::offered)): the device answers
    /// `programmableSamplePositionsSupported` yes.
    pub(crate) sample_locations: Option<crate::positions::Locations>,
    /// The longest block: the device's `maxMemoryAllocationSize` or `maxBufferSize`, whichever is
    /// less.
    pub(crate) max_block_len: u64,
    /// The device's `maxMemoryAllocationCount`: the most allocations live at once
    /// ([`memory::allocate`]).
    pub(crate) max_allocations: u32,
    /// The device's `bufferImageGranularity`, which a heap texture's size and alignment are
    /// rounded to.
    pub(crate) granularity: u64,
    /// For the device tests: how many more Private allocations of the Private type fail as out
    /// of device memory, before the driver is called.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_private: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more Shared allocations of the Shared type fail as out of
    /// host memory, before the driver is called.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_shared: std::sync::atomic::AtomicU32,
    /// For the device tests: where nonzero, the count of live allocations the pool's allocations
    /// and textures' allocations of their own are held to ([`memory::allocate_spilling`]), in
    /// place of [`max_allocations`](Self::max_allocations) where it is lower: their stand-in for a
    /// device at its `maxMemoryAllocationCount`.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) allocation_cap: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more begins of a command buffer's recording
    /// (`command::Building::begin`) fail as `vkBeginCommandBuffer` out of host memory, before the
    /// driver is called.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_begins: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more begins of a transient resolve's secondary command
    /// buffer (`record::next_secondary`) fail out of device memory in place of the driver's calls.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_secondary_begins: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more ends of one (`record::end_secondary`) do.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_secondary_ends: std::sync::atomic::AtomicU32,
    /// For the device tests: the segments' command buffers whose commands ended
    /// (`command::Building::close`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) segment_ends: std::sync::atomic::AtomicU64,
    /// For the device tests: how many more of the completion thread's wakes
    /// (`complete::Done::wake`) fail as `vkSignalSemaphore` out of host memory, before the driver
    /// is called.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_wakes: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more host waits on what the GPU has pending (the device's
    /// idle wait, an import's bind wait, a wait for a batch's progress value) fail as out of host
    /// memory, before the driver is called.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_waits: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more of the completion thread's GPU waits (its
    /// `vkWaitSemaphores` of no timeout) fail as out of host memory once the driver's call
    /// returned, which loses the device as the driver's failure would.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_gpu_waits: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more of the submit thread's `vkQueueSubmit2` calls fail as
    /// out of device memory, before the driver is called, once [`pass_submits`](Self::pass_submits)
    /// more have gone to the driver.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_submits: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more of the submit thread's `vkQueueSubmit2` calls go to the
    /// driver before [`fail_submits`](Self::fail_submits) takes the next.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) pass_submits: std::sync::atomic::AtomicU32,
    /// For the device tests: how many milliseconds each of the submit thread's `vkQueueSubmit2`
    /// calls takes to return once the driver has its work, a driver's slow return.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) late_submits: std::sync::atomic::AtomicU64,
    /// For the device tests: how many more begins of an upload's command buffer
    /// (`submit::Upload::begin`) fail as `vkBeginCommandBuffer` out of device memory, in place of
    /// the driver's calls, the upload's recorder taken and given back.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_record_begins: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more ends of an upload's command buffer
    /// (`submit::Upload::end`) fail as `vkEndCommandBuffer` out of device memory, in place of the
    /// driver's call.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fail_record_ends: std::sync::atomic::AtomicU32,
    /// For the device tests: how many more imports of a surface's release point into a semaphore
    /// (`crate::release`) fail as `vkImportSemaphoreFdKHR` out of host memory, in place of the
    /// driver's call, the semaphore made and destroyed.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), target_os = "linux"))]
    pub(crate) fail_sync_file_imports: std::sync::atomic::AtomicU32,
    /// For the device tests: where nonzero, the private arena's budget in place of the device's
    /// ([`Core::arena_budget`]), so a small dispatch splits.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) arena_budget: std::sync::atomic::AtomicU64,
    /// For the device tests: the linear image query of a texture over a buffer refuses the image
    /// extended for its views' storage (`texture::Plan`'s `extended`), as a device whose linear
    /// tiling or external image query makes the plain image alone does. It exists in device test
    /// builds alone, and so does its read (`texture::linear_extent`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) extended_linear_refused: AtomicBool,
    /// For the device tests: the image format query refuses an image of extended usage with the
    /// colour attachment usage where its own format's optimal features lack that usage, as a
    /// device may answer for an image only a view of another format it lists renders. It exists
    /// in device test builds alone, and so does its read ([`Core::image_format_properties`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) extended_attachment_refused: AtomicBool,
    /// For the device tests: the image format query refuses an `R8_UNORM` image the attachment
    /// feedback loop usage, as a device may where it takes the usage for another format: a
    /// two-plane target's alpha plane is then at home where shaders read it
    /// (`texture::Plan`'s `plane_loop`). It exists in device test builds alone, and so does its
    /// read ([`Core::image_format_properties`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) plane_loop_refused: AtomicBool,
    /// For the device tests: the image format queries the device's own kept answers asked of it
    /// ([`image_format_properties`](Self::image_format_properties)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) image_format_asks: std::sync::atomic::AtomicU64,
    /// For the device tests: the linear image query of a texture over a buffer refuses the input
    /// attachment usage (`texture::Plan`'s `linear_inputs`), as a device whose linear tiling
    /// query makes the image without it does. It exists in device test builds alone, and so does
    /// its read (`texture::linear_extent`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) linear_inputs_refused: AtomicBool,
    /// For the device tests: the linear tiling of `R32_UINT` and `R32_SINT` lacks
    /// `VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT`, as a device's may where its optimal tiling
    /// has it. It exists in device test builds alone, and so does its read
    /// ([`Core::format_features`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) linear_atomics_dropped: AtomicBool,
    /// For the device tests: the linear tiling of every format lacks
    /// `VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT` and
    /// `VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT`, as a device's may where its optimal tiling
    /// has them. It exists in device test builds alone, and so does its read
    /// ([`Core::format_features`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) linear_attachments_dropped: AtomicBool,
    /// For the device tests: the external image query refuses a linear image made for a
    /// dma-buf, as RADV's does, so a texture over a dma-buf's import takes the explicit
    /// `DRM_FORMAT_MOD_LINEAR` image where the device offers that one. It exists in device test
    /// builds alone, and so does its read (`texture::linear_extent`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) linear_dma_buf_refused: AtomicBool,
    /// For the device tests: the driver refuses the plane of each explicit
    /// `DRM_FORMAT_MOD_LINEAR` image of a texture over a dma-buf
    /// (`VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT`), as RADV does a plane whose place
    /// or pitch is no multiple of 256 bytes: the image the driver makes is destroyed and that
    /// error answered in its place. It exists in device test builds alone, and so does its read
    /// (`texture::explicit_image`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) plane_layout_refused: AtomicBool,
    /// For the device tests: the driver makes each explicit `DRM_FORMAT_MOD_LINEAR` image of a
    /// texture over a dma-buf and lays its plane 256 bytes of pitch past the pitch asked, derived
    /// from the ask and never from the driver's own answer, so it never lands on the ask: the
    /// plane layout read from the made image answers that pitch. It exists in device test builds
    /// alone, and so does its read (`texture::explicit_image`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) plane_layout_moved: AtomicBool,
    /// For the device tests: the driver-bug row `floor::DriverBug::LinearPlanePitch` applies, as
    /// on RADV, whatever the device's driver (`linear_plane_pitch`). It exists in device test
    /// builds alone, and so does its read (`texture::explicit_image`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) linear_plane_pitch_row: AtomicBool,
    /// For the device tests: where not 0, the driver lays the plane of each explicit
    /// `DRM_FORMAT_MOD_LINEAR` image of a texture over a dma-buf at this row pitch of its own,
    /// whatever pitch was asked, as AMDVLK 2025.Q2.1 lays a plane whose asked pitch is not its own:
    /// each read of the made image's plane layout answers it, the runtime's
    /// (`texture::explicit_image`, before `plane_layout_moved`) and the tests' own. It exists in
    /// device test builds alone, and so do its reads.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) plane_layout_own_pitch: std::sync::atomic::AtomicU64,
    /// For the device tests: the process has no fd to spare for a duplicate of a dma-buf's fd,
    /// so each duplicate the runtime makes of one, the block's at its import and a texture's for
    /// its own import (`import::duplicate`), is refused while it is set. It exists in device test
    /// builds alone, and so does its read.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), unix))]
    pub(crate) dma_buf_dups_refused: AtomicBool,
    /// For the device tests: a driver that fails a texture's own import of a dma-buf with
    /// `VK_ERROR_INVALID_EXTERNAL_HANDLE`, the fd it was given left open, while it is set. It
    /// exists in device test builds alone, and so does its read (`texture::over_allocate`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), unix))]
    pub(crate) over_import_refused: AtomicBool,
    /// For the device tests: a driver that fails a texture's own import of a dma-buf with
    /// `VK_ERROR_INVALID_EXTERNAL_HANDLE` after closing the fd it was given, whose number another
    /// file (`/dev/null`) then takes, while it is set. It exists in device test builds alone, and
    /// so does its read (`texture::over_allocate`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), unix))]
    pub(crate) over_import_fd_reused: AtomicBool,
    /// For the device tests: treat `device_local` as lazily allocated on a device that lists no
    /// `VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT` memory type, so transient `Memoryless` paths run
    /// on every device (`tests::memoryless`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) simulate_lazily_allocated: AtomicBool,
    /// The private arena's last block (`crate::arena`).
    pub(crate) arena: crate::arena::Last,
    /// For the device tests: nanoseconds added to the host time of each calibration read, as a
    /// calibration whose host clock is read that long after its GPU tick, or, negative, that long
    /// before it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) calibration_shift: std::sync::atomic::AtomicI64,
    /// For the device tests: each pair of timestamps the completion thread read, a Metal command
    /// buffer's or the runtime's own (an upload's or a copy-in's), in the order it retired them,
    /// in raw ticks ([`Stamped`](crate::times::Stamped)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) stamped: Mutex<Vec<crate::times::Stamped>>,
    /// For the device tests: where set, the next making of a staging region takes the barrier
    /// and meets the test at it twice before it allocates, once parked and once released; a
    /// later making finds none and meets nothing.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) park_region: Mutex<Option<Arc<std::sync::Barrier>>>,
    /// For the device tests: what the block-maker thread does with the internals asked of it
    /// ([`DeviceOptions::maker`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) maker_test: memory::MakerTest,
    /// For the device tests: [`DeviceOptions::placed_past`].
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) placed_past: u64,
    pub(crate) pool: Pool,
    /// The runtime's `vkQueueSubmit2` calls inside the driver, which the block-maker thread waits
    /// out after each of its memory calls.
    pub(crate) submit_calls: Arc<SubmitCalls>,
    /// What the device imports (`Device::import_dma_buf` on Unix, [`Device::import_host_memory`]).
    pub(crate) imports: Imports,
    /// What the device exports ([`Device::new_exported_block`]).
    pub(crate) exports: Exports,
    /// The blocks the consumer holds handles of, by number ([`Block`]): each claim goes once its
    /// last handle drops, or at teardown.
    pub(crate) claims: Mutex<HashMap<BlockId, Weak<Claim>>>,
    /// The blocks textures are placed in.
    pub(crate) places: Places,
    /// The zero source, once the block-maker thread made it ([`crate::fill::zeros`]).
    pub(crate) filler: OnceLock<Filler>,
    pub(crate) recorders: Recorders,
    pub(crate) work: Work,
    pub(crate) done: Done,
    pub(crate) reaper: Reaper,
    /// The timestamp pools every command buffer takes its pair of queries from.
    pub(crate) stamps: StampPools,
    /// The occlusion query pools command buffers take their visibility results' queries from.
    pub(crate) occlusion: OcclusionPools,
    /// The pools command buffers take their sets of set 0 from (`crate::bound`).
    pub(crate) buffer_sets: crate::bound::SetPools,
    /// The pools command buffers take their passes' sets of set 3, the input attachments, from,
    /// on a device without the attachment feedback loop (`crate::bound`); none are made on
    /// another.
    pub(crate) input_sets: crate::bound::SetPools,
    /// The one pipeline layout of every pipeline: the empty set 0, set 1, and the push window
    /// over every stage, the translator's `DeviceProfile::push_window` bytes.
    pub(crate) layout: vk::PipelineLayout,
    /// The pipeline layout of every pipeline whose functions read a second plane (set 2,
    /// `pipeline::SECOND_PLANE_SET` in the translator, of a texture of a format Metal holds in
    /// two planes): [`layout`](Self::layout)'s sets and push range with set 2 after them, so a
    /// set or push recorded with either layout serves a pipeline of the other, set 2 aside.
    /// `None` where the device holds no set 2 layout (`Arrays`), which makes no such texture.
    pub(crate) planes_layout: Option<vk::PipelineLayout>,
    /// The pipeline layout of every render pipeline whose fragment function reads an input
    /// attachment (set 3, `pipeline::INPUT_ATTACHMENT_SET` in the translator): [`layout`]'s sets
    /// and push range with set 2 (the second-plane array's layout where the device holds it, else
    /// an empty one) and set 3 after them, so a set or push recorded with another of the device's
    /// layouts serves a pipeline of it. `None` on a device with the attachment feedback loop,
    /// which reads its attachments through it (`crate::render_pass`).
    ///
    /// [`layout`]: Self::layout
    pub(crate) inputs_layout: Option<vk::PipelineLayout>,
    /// Set 1: the texture and sampler arrays, and the grants of their indices.
    pub(crate) arrays: Arrays,
    /// The sampler states' device samplers, shared by create info.
    pub(crate) samplers: Mutex<SamplerTable>,
    /// The constexpr samplers the live pipeline states number, by index and state words.
    pub(crate) constexprs: Mutex<HashMap<(u32, [u64; 2]), Constexpr>>,
    /// [`Device::minimum_linear_texture_alignment`]'s answers, one per pixel format asked.
    pub(crate) linear_alignments: Mutex<HashMap<metal2vulkan::metal::PixelFormat, u64>>,
    /// What a texture's plan asks the device, kept for its life (`crate::facts`).
    pub(crate) facts: crate::facts::Facts,
    /// What a texture buffer's offset and width take
    /// ([`Device::minimum_texture_buffer_alignment`]).
    pub(crate) texels: crate::texture::TexelLimits,
    /// The live textures over a buffer in an image of their own (`crate::over`): while there are
    /// any, the commands track what they write.
    pub(crate) copied_overs: AtomicUsize,
    /// The device's compute limits.
    pub(crate) limits: EncoderLimits,
    /// A kernel the runtime lowers reads its constant-space arguments through uniform buffers of
    /// set 0 (`LoweringInputs::uniform_constant_buffers`): the translator's profile binds them so
    /// (`DeviceProfile::binds_constant_buffers`) and set 1 holds them beside set 0's storage
    /// buffers ([`Capabilities::constant_views`](crate::floor::Capabilities::constant_views)).
    pub(crate) constant_views: bool,
    /// The parameter ring.
    pub(crate) ring: Ring,
    /// The device's own ranges a shader reaches by device address, live and lately freed, for a
    /// lost device's fault report.
    pub(crate) spans: crate::fault::Spans,
    /// Resource ids, for the hazard sets.
    pub(crate) ids: Ids,
    /// The heaps' ids in the hazard sets, which their resources take.
    pub(crate) heap_ids: HeapIds,
    /// The translator, for what device creation enables, under the identity domains.
    pub(crate) translator: metal2vulkan::device::Device,
    /// The lowered kernels on disk, and the `VkPipelineCache` every pipeline is made through with
    /// its blob.
    pub(crate) caches: Caches,
    /// [`DeviceOptions::stage_memory_ceiling`], kept with a memory breach and compared at a make.
    pub(crate) stage_memory_ceiling: u64,
    /// [`DeviceOptions::host_memory_limit`], which each allocation that holds host memory is
    /// compared with ([`memory::allocate_spilling`]); the most a `u64` holds where it is `None`.
    pub(crate) host_memory_limit: u64,
    /// This device life's id, kept with a time breach and compared at a make
    /// (`crate::stage::life`).
    pub(crate) stage_life: u64,
    /// The compiled kernels by content, which every compute pipeline state of a content shares.
    pub(crate) kernels: KernelMap,
    /// The runtime's own kernels made so far (`crate::own`).
    pub(crate) own: crate::own::OwnKernels,
    /// The translator's decodes and specialized entries of the functions the device's pipeline
    /// states lowered, which every creation reads, so a module is decoded and a stage
    /// specialized once for the device rather than once a state. Bounded by the translator: the
    /// least recently used go ([`StageEntries`](metal2vulkan::pipeline::StageEntries)).
    pub(crate) entries: metal2vulkan::pipeline::StageEntries,
    /// Quiesced or torn down: calls that need a thread are refused.
    closed: AtomicBool,
    /// [`RUNNING`], [`HALTING`], or the answer of the stop that ran.
    halt: AtomicU8,
    /// Its count among its instance's devices not yet torn down, which only its drop reads: the
    /// last field, so it drops once every other field has.
    _live: Live,
}

/// Metal's `maxThreadgroupMemoryLength` on Apple's GPUs: 32 KiB, the most
/// [`Device::max_threadgroup_memory_length`] answers.
const METAL_THREADGROUP_MEMORY: u32 = 32 * 1024;

/// No stop has begun.
const RUNNING: u8 = 0;
/// A stop is running.
const HALTING: u8 = 1;
/// A stop ended with the GPU idle and every thread joined.
const HALTED_IDLE: u8 = 2;
/// A stop ended at its deadline.
const HALTED_LATE: u8 = 3;

/// No Metal counterpart: what [`Device::new`] takes besides the physical device.
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct DeviceOptions {
    /// The consumer's hooks around each allocation of the pool: its map before any of its blocks
    /// goes out, and its unmap before the allocation is freed. `None` where the consumer keeps no
    /// mapping of its own.
    pub block_mappings: Option<Arc<dyn BlockMappings>>,
    /// Device extensions the consumer uses beyond the floor's, each enabled where the device
    /// offers it and the features the consumer needs ([`Device::extensions`]).
    pub extensions: Vec<DeviceExtension>,
    /// Vulkan features the consumer needs for its own raw Vulkan work, each enabled where the
    /// device reports it ([`Device::features`]).
    pub features: Vec<ConsumerFeature>,
    /// The directory the device keeps the compute and render functions it lowered, each render
    /// content's record of its lowerings and its pipeline cache in, made where it is missing, so a
    /// later device on it, in this process or another, takes them in place of lowering and
    /// compiling again ([`Metrics::translations_loaded`]). The lowerings take at most
    /// [`pipeline_cache_cap`](Self::pipeline_cache_cap) bytes, in two generations of half of it
    /// each: a file used again moves into the young one, and the old one is removed whole when
    /// the young one fills. Both are removed at the open of a device whose translator is newer, in
    /// its semantics or artifact format version, than every one before it on the directory,
    /// since none of its lookups reads their files; a device of an older one removes nothing of
    /// a newer one's. Beside them, one file per pipeline cache header (a kind of device and
    /// driver version; at most four such files, the oldest by last write removed) holds the data
    /// of the `VkPipelineCache` every `VkPipeline` of the device is made through, at most 256 MiB:
    /// the device's cache takes it in off every guest thread, and it is
    /// replaced, never appended to, once pipeline creation has been quiet for 20 ms after the
    /// cache's size at least doubled, and at the device's drop where the cache changed. A
    /// file that does not check, or a failed read or write, is a miss and never fails a call.
    /// `None` keeps nothing on disk, so every boot lowers every function and compiles every
    /// pipeline cold: a consumer should pass a directory. Metal keeps its compiled shaders in a
    /// system cache the program does not name.
    ///
    /// [`Metrics::translations_loaded`]: crate::Metrics::translations_loaded
    pub pipeline_cache_dir: Option<PathBuf>,
    /// The most bytes the lowerings in [`pipeline_cache_dir`](Self::pipeline_cache_dir) take;
    /// `None` is 128 MiB. The pipeline cache's file, at most 256 MiB per kind of device, is beside
    /// them. Half of the cap is what the directory is sure to keep: a lowering stays for at least
    /// half the cap, and at most the cap, of lowerings written or used after its last use, and
    /// one larger than half is not kept. Devices on one directory, in one process or several,
    /// share its files and one count of their bytes, and should pass one cap: each starts a new
    /// generation at half its own.
    pub pipeline_cache_cap: Option<u64>,
    /// No Metal counterpart: the memory ceiling, in bytes, the consumer gives its helper process
    /// for a kernel past the stage bound ([`serve_stage`](crate::serve_stage)). It is a fact about
    /// the consumer's helper that the runtime only stores with a memory breach
    /// ([`StageBreach::Memory`](crate::StageBreach::Memory)) and compares at a make; the runtime
    /// takes no other path by it, on any device. At the make, a memory breach kept under a lower
    /// ceiling is a miss ([`Error::StageUnfilled`]), so the helper is
    /// asked again under this one; one kept under this ceiling or a higher one refuses. A memory
    /// breach entry that holds no ceiling counts as kept under 0, the default, so on a device
    /// given 0 every memory breach refuses.
    pub stage_memory_ceiling: u64,
    /// No Metal counterpart: the most bytes the runtime holds in host memory at once for the
    /// pool's Shared allocations and for Private memory that spilled out of the Private memory
    /// type, a block's allocation or a texture's own
    /// ([`Gauges::host_bytes`](crate::Gauges::host_bytes)). It is a contract value the consumer
    /// computes from the memory it gives the program; the runtime takes no other path by it, on
    /// any device. An allocation that would take those bytes past it is refused before the
    /// driver is called ([`Limit::HostMemory`](crate::Limit::HostMemory)), where it still would
    /// once the pool has freed its idle allocations whose work completed; an allocation the
    /// block-maker thread makes ahead of need that it refuses is not made, and is made once the
    /// bytes fall. The staging of copies between textures and the CPU, the parameter ring's
    /// blocks, imported memory and Private memory in the Private type count against no limit.
    /// `None`, the default, is no limit. Metal's nearest counterpart is
    /// `recommendedMaxWorkingSetSize`, which this does not implement.
    pub host_memory_limit: Option<u64>,
    /// For the device tests: what the block-maker thread does with the internals asked of it,
    /// from its first work on.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) maker: memory::MakerTest,
    /// For the device tests: bytes added to the device address each allocation of the pool reads
    /// (`vkGetBufferDeviceAddress`), as a device that places its memory there would answer; 0
    /// for the device's own answer.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) placed_past: u64,
    /// For the device tests: the device's description as the translator is to read it, in place
    /// of the device's own answers (a device that answers otherwise); the Vulkan device is the
    /// same.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) described: Option<fn(DeviceDescription) -> DeviceDescription>,
    /// For the device tests: the device's memory types and heaps as the runtime is to read them,
    /// in place of the device's own answers, from the floor's memory types on; the floor's check
    /// of the physical device reads the device's own. The Vulkan device is the same, so a view
    /// only takes flags away from a type or leaves it.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) memory: Option<fn(&mut vk::PhysicalDeviceMemoryProperties)>,
    /// For the device tests: the two-copy view. Where true, the device keeps a device copy of
    /// every Managed buffer whatever Vulkan's device type, as a discrete or virtual GPU does, and
    /// [`Device::has_unified_memory`] answers false; where false, Vulkan's device type decides
    /// both. The Vulkan device, its memory types and every other answer are the same.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) two_copies: bool,
    /// For the device tests: the view of a device that lists none of these extensions. The
    /// floor's check decides as on such a device (`floor::check_without`), so device creation
    /// enables none of them and every answer that reads them is that device's: without the
    /// floor's calibration extensions (`floor::CALIBRATED_TIMESTAMP_EXTENSIONS`) the completion
    /// thread pairs the clocks at completions, without `VK_EXT_shader_stencil_export` a
    /// `[[stencil]]` output is drawn by bits, and without any of the attachment feedback loop's
    /// (`floor::ATTACHMENT_READ_EXTENSIONS`) the device has neither the loop nor a tile image's
    /// colour read, renders every pass through a render pass object, and orders an input
    /// attachment read within a draw where it lists the raster-order extension and reports its
    /// colour feature (`floor::Capabilities::raster_order`). Empty, the floor's query decides.
    /// The Vulkan device and every other answer are the same.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) without: &'static [&'static std::ffi::CStr],
    /// For the device tests: the view of a device that reports its features otherwise, taking
    /// some away. The floor's check decides on them as this leaves them (`floor::check_without`),
    /// so device creation enables none that is taken away, and the translator's description and
    /// every answer that reads one are that device's: the `VkDevice` itself lacks it. `None`, the
    /// device's own answers.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) reported: Option<fn(&mut floor::Features)>,
    /// For the device tests: the physical device's queue families as the device's making reads
    /// them, in place of the device's own answers (a family that offers more queues); the floor's
    /// check of the physical device, which chooses the family, reads the device's own. The Vulkan
    /// device is the same.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) queue_families: Option<fn(&mut [vk::QueueFamilyProperties])>,
    /// For the device tests: caps set 1's optional fetch tail (e.g. `Some(0)` or `Some(1)`).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fetch_elements_cap: Option<u32>,
}

/// Takes a lock. A panic while another thread held it leaves what it guards usable (a queue, the
/// pool's lists, the claims), so the lock is taken whatever that thread left behind.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether `device` copies through a capture-replay allocation without corrupting a linear
/// texture bound in place over it: the measured fault (conformance's
/// `fresh-texture-over-buffer-private`, divergent on Turing/Ampere with driver 620.70.06 and
/// exact on Blackwell) where the image read back only part of each row's fill. The probe binds a
/// linear image and a buffer over one capture-replay allocation, with the buffer spanning the
/// image's range, and compares every byte it reads back; any error or mismatch answers false, so
/// capture-replay stays off on devices it does not survive. It runs at device creation, before
/// any pool allocation exists.
///
/// The first phase fills through the buffer, copies buffer-to-image-to-staging, and needs every
/// byte. That order writes the image before it reads it, which a fault in the image's read of
/// buffer-written bytes survives. The last round therefore repeats the measured sequence itself:
/// write the range through the buffer, read it through the image, with no image write between,
/// 9,600 times (a 64x64 image, upstream's measured shape). The measured divergence is
/// probabilistic, 27 of 9,600 iterations on an RTX 2080, so at that rate the stress misses it
/// with probability (1 - 27/9600)^9600 < 2e-12, where five single reads would miss it 98.6% of
/// the time. The first mismatch answers false at once, and every round needs to be exact.
///
/// SAFETY: the caller passes the device the queue was made on, live for the call, and a queue of
/// `family` on it.
fn capture_replay_probe(
    device: &ash::Device,
    queue: vk::Queue,
    family: u32,
    memory_types: &[vk::MemoryType],
) -> bool {
    // The measured fault is probabilistic: 27 of 9,600 iterations read other
    // bytes through the image on an RTX 2080. The last round repeats the exact
    // failing sequence that many times, so a fault at that rate is missed with
    // probability (1 - 27/9600)^9600 < 2e-12, where five single reads would
    // miss it 98.6% of the time.
    const ROUNDS: [(u64, u32, u32, u32, usize); 6] = [
        (131_072, 64, 16, 1, 1),
        (65_536, 64, 8, 7, 1),
        (262_144, 64, 32, 13, 1),
        (196_608, 64, 4, 29, 1),
        (32_768, 64, 24, 43, 1),
        (131_072, 64, 64, 1, 9_600),
    ];
    ROUNDS
        .iter()
        .all(|&(offset, width, height, seed, iterations)| {
            capture_replay_probe_round(
                device,
                queue,
                family,
                memory_types,
                offset,
                width,
                height,
                seed,
                iterations,
            )
        })
}

/// One probe round at one offset, height and fill pattern; see [`capture_replay_probe`].
///
/// SAFETY: as [`capture_replay_probe`].
#[allow(clippy::too_many_arguments)]
fn capture_replay_probe_round(
    device: &ash::Device,
    queue: vk::Queue,
    family: u32,
    memory_types: &[vk::MemoryType],
    offset: u64,
    width: u32,
    height: u32,
    seed: u32,
    iterations: usize,
) -> bool {
    let offset: u64 = offset;
    let width: u32 = width;
    let height: u32 = height;
    let size = width as usize * height as usize * 4;
    // The aliasing stress records this many iterations per submission.
    const BATCH: usize = 256;
    let batch = iterations.min(BATCH);
    let span = (size * batch) as u64;

    fn probe_byte(byte: usize, seed: u32) -> u8 {
        ((byte * 31 + seed as usize * 17) % 251) as u8
    }

    fn host_type(memory_types: &[vk::MemoryType], bits: u32) -> Option<u32> {
        memory_types.iter().enumerate().find_map(|(index, kind)| {
            let index = index as u32;
            (index < 32
                && bits & (1 << index) != 0
                && kind.property_flags.contains(
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                ))
            .then_some(index)
        })
    }

    let pattern: Vec<u8> = (0..size).map(|byte| probe_byte(byte, seed)).collect();
    let mut pool = vk::CommandPool::null();
    let mut fence = vk::Fence::null();
    let mut staging = vk::Buffer::null();
    let mut staging_memory = vk::DeviceMemory::null();
    let mut capture_buffer = vk::Buffer::null();
    let mut capture_memory = vk::DeviceMemory::null();
    let mut image = vk::Image::null();
    let mut readback = vk::Buffer::null();
    let mut readback_memory = vk::DeviceMemory::null();

    let matched = (|| -> Result<bool, ()> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(span)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC);
        // SAFETY: the device is live and the info names a plain transfer buffer.
        staging = unsafe { device.create_buffer(&buffer_info, None).map_err(|_| ())? };
        let staging_req = unsafe { device.get_buffer_memory_requirements(staging) };
        let staging_type = host_type(memory_types, staging_req.memory_type_bits).ok_or(())?;
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::empty());
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(staging_req.size)
            .memory_type_index(staging_type)
            .push_next(&mut flags_info);
        // SAFETY: the type index is within `memory_types` and the size is the requirement's.
        staging_memory = unsafe { device.allocate_memory(&alloc_info, None).map_err(|_| ())? };
        // SAFETY: the memory is unbound and at least the buffer's requirement.
        unsafe {
            device
                .bind_buffer_memory(staging, staging_memory, 0)
                .map_err(|_| ())?
        };
        // SAFETY: the memory is host-visible and coherent, and the range is the buffer's.
        let mapped = unsafe {
            device
                .map_memory(staging_memory, 0, span, vk::MemoryMapFlags::empty())
                .map_err(|_| ())?
        };
        // SAFETY: `mapped` holds size mapped bytes, unshared until the unmap below.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), mapped as *mut u8, size);
            device.unmap_memory(staging_memory);
        }

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: the info names one linear 2D image of the stated extent.
        image = unsafe { device.create_image(&image_info, None).map_err(|_| ())? };
        let image_req = unsafe { device.get_image_memory_requirements(image) };

        let capture_info = vk::BufferCreateInfo::default()
            .size(offset + size as u64)
            .usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY);
        // SAFETY: the info names a transfer buffer with the capture-replay flag under test.
        capture_buffer = unsafe { device.create_buffer(&capture_info, None).map_err(|_| ())? };
        let capture_req = unsafe { device.get_buffer_memory_requirements(capture_buffer) };
        let needed = capture_req
            .size
            .max(offset + image_req.size)
            .next_multiple_of(capture_req.alignment.max(image_req.alignment).max(1));
        let capture_type = memory_types
            .iter()
            .enumerate()
            .find_map(|(index, kind)| {
                let index = index as u32;
                (index < 32
                    && capture_req.memory_type_bits & (1 << index) != 0
                    && image_req.memory_type_bits & (1 << index) != 0
                    && kind
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
                .then_some(index)
            })
            .or_else(|| {
                memory_types.iter().enumerate().find_map(|(index, _)| {
                    let index = index as u32;
                    (index < 32
                        && capture_req.memory_type_bits & (1 << index) != 0
                        && image_req.memory_type_bits & (1 << index) != 0)
                        .then_some(index)
                })
            })
            .ok_or(())?;
        let mut capture_flags = vk::MemoryAllocateFlagsInfo::default().flags(
            vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
                | vk::MemoryAllocateFlags::DEVICE_ADDRESS,
        );
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(needed)
            .memory_type_index(capture_type)
            .push_next(&mut capture_flags);
        // SAFETY: the type index satisfies both requirements by construction above.
        capture_memory = unsafe { device.allocate_memory(&alloc_info, None).map_err(|_| ())? };
        // SAFETY: the memory is unbound and at least both requirements, each bound aligned:
        // the buffer at 0, the image at offset, a multiple of every alignment up to its own.
        unsafe {
            device
                .bind_buffer_memory(capture_buffer, capture_memory, 0)
                .map_err(|_| ())?;
            device
                .bind_image_memory(image, capture_memory, offset)
                .map_err(|_| ())?;
        }

        let readback_info = vk::BufferCreateInfo::default()
            .size(span)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: the info names a plain transfer-destination buffer.
        readback = unsafe { device.create_buffer(&readback_info, None).map_err(|_| ())? };
        let readback_req = unsafe { device.get_buffer_memory_requirements(readback) };
        let readback_type = host_type(memory_types, readback_req.memory_type_bits).ok_or(())?;
        let mut readback_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::empty());
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(readback_req.size)
            .memory_type_index(readback_type)
            .push_next(&mut readback_flags);
        // SAFETY: the type index is within `memory_types` and the size is the requirement's.
        readback_memory = unsafe { device.allocate_memory(&alloc_info, None).map_err(|_| ())? };
        // SAFETY: the memory is unbound and at least the buffer's requirement.
        unsafe {
            device
                .bind_buffer_memory(readback, readback_memory, 0)
                .map_err(|_| ())?
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: the family is the queue's.
        pool = unsafe {
            device
                .create_command_pool(&pool_info, None)
                .map_err(|_| ())?
        };
        let alloc_cmd = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is live.
        let command = unsafe {
            device
                .allocate_command_buffers(&alloc_cmd)
                .map_err(|_| ())?
        }[0];
        // SAFETY: the command buffer is new.
        unsafe {
            device
                .begin_command_buffer(
                    command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|_| ())?;
            let subresource = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range);
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            let fill = vk::BufferCopy {
                src_offset: 0,
                dst_offset: offset,
                size: size as u64,
            };
            device.cmd_copy_buffer(command, staging, capture_buffer, &[fill]);
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ,
                    )],
                &[],
                &[],
            );
            let to_image = vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(subresource)
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            device.cmd_copy_buffer_to_image(
                command,
                capture_buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[to_image],
            );
            let barrier = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range);
            device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            let from_image = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(subresource)
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            device.cmd_copy_image_to_buffer(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback,
                &[from_image],
            );
            device.end_command_buffer(command).map_err(|_| ())?;
        }
        // SAFETY: the command buffer is recorded and not pending.
        fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|_| ())?;
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
        // SAFETY: the command buffer is executable and not pending; the queue is held.
        unsafe {
            device
                .queue_submit2(queue, &submit, fence)
                .map_err(|_| ())?
        };
        // SAFETY: the fence was submitted.
        unsafe {
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|_| ())?
        };

        // SAFETY: the readback memory is host-visible and coherent, and the range is the
        // buffer's; the fence waited for the copy.
        let mapped = unsafe {
            device
                .map_memory(readback_memory, 0, size as u64, vk::MemoryMapFlags::empty())
                .map_err(|_| ())?
        };
        // SAFETY: `mapped` holds size mapped bytes the completed copy wrote; the read itself
        // is readback's.
        let matches =
            unsafe { crate::readback::probe_pattern_matches(mapped as *const u8, &pattern) };
        // SAFETY: the mapping is this call's.
        unsafe { device.unmap_memory(readback_memory) };
        if !matches {
            return Ok(false);
        }
        // The measured fault's own sequence: write the range through the buffer,
        // then read it through the image, with both bound over the same
        // capture-replay memory. The phase above writes the image before reading
        // it, which a fault in the image's read of buffer-written bytes survives;
        // this phase never writes the image.
        let subresource = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let mut expected = vec![0u8; size];
        let mut done = 0usize;
        while done < iterations {
            let n = (iterations - done).min(batch);
            // SAFETY: the staging and readback memories are host-visible and
            // coherent, and the ranges are within them; no submitted work reads
            // or writes them now, the fence before this batch having been waited
            // for. The command buffer's submission is fenced before the next.
            unsafe {
                let mapped = device
                    .map_memory(staging_memory, 0, span, vk::MemoryMapFlags::empty())
                    .map_err(|_| ())?;
                for i in 0..n {
                    let seed = (done + i) as u32;
                    for byte in 0..size {
                        *(mapped as *mut u8).add(i * size + byte) = probe_byte(byte, seed);
                    }
                }
                device.unmap_memory(staging_memory);
                device
                    .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())
                    .map_err(|_| ())?;
                device
                    .begin_command_buffer(command, &begin)
                    .map_err(|_| ())?;
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                    &[],
                    &[],
                );
                for i in 0..n {
                    let at = (i * size) as u64;
                    device.cmd_copy_buffer(
                        command,
                        staging,
                        capture_buffer,
                        &[vk::BufferCopy {
                            src_offset: at,
                            dst_offset: offset,
                            size: size as u64,
                        }],
                    );
                    device.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                        &[],
                        &[],
                    );
                    device.cmd_copy_image_to_buffer(
                        command,
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        readback,
                        &[vk::BufferImageCopy::default()
                            .buffer_offset(at)
                            .image_subresource(subresource)
                            .image_extent(extent)],
                    );
                    device.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                        &[],
                        &[],
                    );
                }
                device.end_command_buffer(command).map_err(|_| ())?;
                device.reset_fences(&[fence]).map_err(|_| ())?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
                let submit = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
                device
                    .queue_submit2(queue, &submit, fence)
                    .map_err(|_| ())?;
                device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|_| ())?;
                let mapped = device
                    .map_memory(readback_memory, 0, span, vk::MemoryMapFlags::empty())
                    .map_err(|_| ())?;
                for i in 0..n {
                    let seed = (done + i) as u32;
                    for (byte, want) in expected.iter_mut().enumerate() {
                        *want = probe_byte(byte, seed);
                    }
                    let got = (mapped as *const u8).add(i * size);
                    if !crate::readback::probe_pattern_matches(got, &expected) {
                        device.unmap_memory(readback_memory);
                        return Ok(false);
                    }
                }
                device.unmap_memory(readback_memory);
            }
            done += n;
        }
        Ok(true)
    })();

    // SAFETY: every handle destroyed here was made above; once any submitted work was fenced
    // (the success path) nothing is in flight, and on an error before the submit nothing was
    // submitted, so no destroy races the GPU either way.
    unsafe {
        if fence != vk::Fence::null() {
            device.destroy_fence(fence, None);
        }
        if pool != vk::CommandPool::null() {
            device.destroy_command_pool(pool, None);
        }
        if readback != vk::Buffer::null() {
            device.destroy_buffer(readback, None);
        }
        if readback_memory != vk::DeviceMemory::null() {
            device.free_memory(readback_memory, None);
        }
        if image != vk::Image::null() {
            device.destroy_image(image, None);
        }
        if capture_buffer != vk::Buffer::null() {
            device.destroy_buffer(capture_buffer, None);
        }
        if capture_memory != vk::DeviceMemory::null() {
            device.free_memory(capture_memory, None);
        }
        if staging != vk::Buffer::null() {
            device.destroy_buffer(staging, None);
        }
        if staging_memory != vk::DeviceMemory::null() {
            device.free_memory(staging_memory, None);
        }
    }
    matched.unwrap_or(false)
}

impl Device {
    /// `MTLCreateSystemDefaultDevice`, for the physical device the consumer chose.
    ///
    /// Checks the floor ([`PhysicalDevice::check`]), then makes one `VkDevice` with the floor's
    /// features and extensions, each of the optional features and extensions the device has, and
    /// each of the consumer's extensions ([`DeviceOptions::extensions`]) the device offers with the
    /// features the consumer needs, and chooses its memory types on it. It takes one queue, of the
    /// floor's queue family, on every device: the runtime submits on it and the consumer presents
    /// on it, under one lock ([`Device::with_present_queue`]). It makes one allocation of each
    /// memory class for blocks, then starts the block-maker thread, the submit thread and the
    /// completion thread. The block-maker thread's first work, after the call
    /// returns, is the runtime's fixed-size internals: the zero source (64 KiB) and the parameter
    /// ring's first block (2 MiB). A call that needs one before it is made waits for that make,
    /// counted in [`Metrics::maker_waits`](crate::Metrics::maker_waits); where the make failed,
    /// the call makes it on its own thread. The first staging region (16 MiB) is made by the first
    /// copy between a texture and the CPU, on its thread, and a further one (16 MiB, at most three)
    /// by a copy that finds no room in those made. After that the thread makes a class's next
    /// allocation while the class holds no wholly free unit (16 MiB that no block holds) and the
    /// device is in use.
    ///
    /// Err: [`Error::BelowFloor`] with every item the device lacks; [`Error::Vulkan`] where a
    /// Vulkan call fails; [`Error::Thread`]; [`Error::Translation`] where the translator takes no
    /// description of the device.
    pub fn new(physical: &PhysicalDevice, options: DeviceOptions) -> Result<Device, Error> {
        Device::open(physical, options, |_| {})
    }

    /// [`Device::new`], with the device's limits as `answer` leaves them: the tests' way to run a
    /// device at a smaller limit than its own.
    pub(crate) fn open(
        physical: &PhysicalDevice,
        options: DeviceOptions,
        answer: impl FnOnce(&mut vk::PhysicalDeviceLimits),
    ) -> Result<Device, Error> {
        let instance = physical.instance().clone();
        let vk_instance = instance.vk();
        let raw = physical.raw();
        #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
        let capabilities = physical.check().map_err(Error::BelowFloor)?;
        // The view of a device that lists none of `options.without` (`DeviceOptions::without`) and
        // reports its features as `options.reported` leaves them (`DeviceOptions::reported`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let capabilities = physical
            .check_without(options.without, options.reported)
            .map_err(Error::BelowFloor)?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let capabilities = match options.memory {
            Some(view) => {
                let mut capabilities = capabilities;
                view(&mut capabilities.memory);
                capabilities
            }
            None => capabilities,
        };
        // SAFETY: `raw` is the instance's, which was made at the floor's version.
        let description = unsafe { description(vk_instance, raw, &capabilities) }?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let description = match options.described {
            Some(described) => described(description),
            None => description,
        };
        let translator = (metal2vulkan::device::Device::from_queries(description))
            .map_err(Error::translation)?;
        let family = capabilities.queue_family;
        // SAFETY: as above.
        let families = unsafe { vk_instance.get_physical_device_queue_family_properties(raw) };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let families = match options.queue_families {
            Some(view) => {
                let mut families = families;
                view(&mut families);
                families
            }
            None => families,
        };
        // One queue on every device, however many the family offers: the consumer presents on
        // the queue the runtime renders on.
        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        // Every structure of the floor's features goes in the chain: a structure added to
        // `floor::Features` fails to compile here until it is chained.
        // SAFETY: as for the floor check.
        let (enabled_features, consumer_features) =
            unsafe { consumer_features(vk_instance, raw, &capabilities, &options.features) };
        let floor::Features {
            core,
            mut vulkan11,
            mut vulkan12,
            mut vulkan13,
            mut maximal_reconvergence,
            mut subgroup_uniform_control_flow,
            mut quad_control,
            mut interlock,
            mut barycentric,
            mut robustness2,
            mut portability,
            mut feedback_loop,
            mut feedback_loop_dynamic,
            mut local_read,
            mut divisor,
            mut raster_order,
            mut border_swizzle,
            mut linear_attachment,
            mut fault,
            mut line_rasterization,
            mut generated_commands,
            mut maintenance5,
            mut maintenance8,
            mut pipeline_robustness,
            mut extended_dynamic_state,
            mut mesh,
            mut tile_image,
            mut unified_layouts,
            mut graphics_pipeline_library,
        } = enabled_features;
        // `sparseBinding` for imports over several dma-bufs (`Device::import_dma_bufs`), only where
        // the device's queries offer that import: it changes no other path, as only that import
        // makes a sparse buffer.
        // SAFETY: as for the floor check.
        let sparse = unsafe {
            crate::import::binds_dma_bufs(
                vk_instance,
                raw,
                &families[family as usize],
                &capabilities.extensions,
            )
        };
        let core = vk::PhysicalDeviceFeatures {
            sparse_binding: core.sparse_binding | vk::Bool32::from(sparse),
            ..core
        };
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .features(core)
            .push_next(&mut vulkan11)
            .push_next(&mut vulkan12)
            .push_next(&mut vulkan13)
            .push_next(&mut robustness2)
            .push_next(&mut line_rasterization);
        // An optional extension's structure goes in only where the extension is enabled.
        let enabled = |name: &std::ffi::CStr| capabilities.extensions.contains(&name);
        if enabled(ash::khr::shader_maximal_reconvergence::NAME) {
            features = features.push_next(&mut maximal_reconvergence);
        }
        if enabled(ash::khr::shader_subgroup_uniform_control_flow::NAME) {
            features = features.push_next(&mut subgroup_uniform_control_flow);
        }
        if enabled(ash::khr::shader_quad_control::NAME) {
            features = features.push_next(&mut quad_control);
        }
        if enabled(ash::ext::fragment_shader_interlock::NAME) {
            features = features.push_next(&mut interlock);
        }
        if enabled(ash::khr::fragment_shader_barycentric::NAME) {
            features = features.push_next(&mut barycentric);
        }
        if enabled(ash::khr::portability_subset::NAME) {
            features = features.push_next(&mut portability);
        }
        if capabilities.feedback_loop {
            features = features
                .push_next(&mut feedback_loop)
                .push_next(&mut feedback_loop_dynamic)
                .push_next(&mut local_read);
        }
        if capabilities.tile_image_color_read {
            features = features.push_next(&mut tile_image);
        }
        if capabilities.unified_layouts {
            features = features.push_next(&mut unified_layouts);
        }
        if capabilities.raster_order {
            features = features.push_next(&mut raster_order);
        }
        if enabled(ash::khr::vertex_attribute_divisor::NAME)
            || enabled(ash::ext::vertex_attribute_divisor::NAME)
        {
            features = features.push_next(&mut divisor);
        }
        if enabled(ash::ext::border_color_swizzle::NAME) {
            features = features.push_next(&mut border_swizzle);
        }
        if enabled(ash::nv::linear_color_attachment::NAME) {
            features = features.push_next(&mut linear_attachment);
        }
        if enabled(ash::ext::device_fault::NAME) {
            features = features.push_next(&mut fault);
        }
        if capabilities.indirect_commands.is_some() {
            features = features
                .push_next(&mut generated_commands)
                .push_next(&mut maintenance5);
        }
        if enabled(floor::MAINTENANCE8) {
            features = features.push_next(&mut maintenance8);
        }
        if enabled(ash::ext::pipeline_robustness::NAME) {
            features = features.push_next(&mut pipeline_robustness);
        }
        if enabled(ash::ext::extended_dynamic_state::NAME) {
            features = features.push_next(&mut extended_dynamic_state);
        }
        if enabled(ash::ext::mesh_shader::NAME) {
            features = features.push_next(&mut mesh);
        }
        if capabilities.pipeline_libraries {
            features = features.push_next(&mut graphics_pipeline_library);
        }
        // SAFETY: as for the floor check.
        let listed = unsafe { vk_instance.enumerate_device_extension_properties(raw) }
            .map_err(Error::vulkan("vkEnumerateDeviceExtensionProperties"))?;
        // SAFETY: as for the floor check.
        let (extensions, mut links) = unsafe {
            extension::choose(
                vk_instance,
                raw,
                &listed,
                &capabilities.extensions,
                &options.extensions,
            )
        };
        let pointers: Vec<*const c_char> = extensions.iter().map(|name| name.as_ptr()).collect();
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&pointers)
            .push_next(&mut features);
        // SAFETY: `info.p_next` heads the floor's chain, and the links live through the call.
        info.p_next = unsafe { extension::chain(info.p_next, &mut links) };
        // SAFETY: `info` and everything it points to live through the call; the floor checked
        // that the device offers every feature and extension of its own it enables, and
        // `extension::choose` that it offers each of the consumer's and its features.
        let device = unsafe { vk_instance.create_device(raw, &info, None) }
            .map_err(Error::vulkan("vkCreateDevice"))?;
        // The layouts its commands name, and the queues it was made with, gets and submits on,
        // where a test records them (`tests::layouts`).
        // SAFETY: the device was made from `vk_instance` with `info` just now, and nothing has
        // used it.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let device = unsafe { crate::tests::layouts::recorded(vk_instance, &info, device) };
        drop(links);
        let mut vulkan11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut vulkan12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut vulkan13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default();
        {
            let mut queried = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut vulkan11)
                .push_next(&mut vulkan12)
                .push_next(&mut vulkan13);
            // SAFETY: as for the floor check; the device is Vulkan 1.3, which defines the three
            // structures.
            unsafe { vk_instance.get_physical_device_properties2(raw, &mut queried) };
            properties.properties = queried.properties;
        }
        answer(&mut properties.properties.limits);
        let max_allocations = properties.properties.limits.max_memory_allocation_count;
        let max_color_attachments = properties.properties.limits.max_color_attachments;
        let granularity = properties.properties.limits.buffer_image_granularity;
        let atom = properties.properties.limits.non_coherent_atom_size;
        let render_passes = crate::render_pass::RenderPasses::new();
        let counters = Counters::new();
        let caches = Caches::new(
            options.pipeline_cache_dir.as_deref(),
            (options.pipeline_cache_cap).unwrap_or(cache::DEFAULT_CAP),
            &counters,
        );
        // The translator's window: the device's `maxPushConstantsSize` up to 256 bytes.
        let window = translator.profile().push_window();
        // Set 0's bindings: a kernel's storage buffers where it reaches its buffer arguments
        // through them, and its uniform buffers past them where it reaches its constant-space
        // arguments through those (`crate::arrays::buffer_bindings`); and whether the device's
        // limits hold set 2, the second-plane array.
        let profile = translator.profile();
        // Constant-space arguments through uniform buffers where the translator's profile binds
        // them so and set 1 holds them beside set 0's storage buffers (`Core::constant_views`).
        let constant_views = profile.binds_constant_buffers() && capabilities.constant_views;
        let buffers = match (profile.binds_kernel_buffers(), constant_views) {
            (false, _) => 0,
            (true, false) => KERNEL_BUFFER_BINDINGS,
            (true, true) => 2 * KERNEL_BUFFER_BINDINGS,
        };
        let planes = profile.second_planes();
        // A device without the attachment feedback loop reads a colour attachment at the
        // fragment's own pixel through its input attachment, set 3 (`crate::render_pass`).
        let inputs = !capabilities.feedback_loop;
        let fetch_elements =
            floor::fetch_elements(&vulkan12, max_color_attachments, planes, buffers, inputs);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let fetch_elements = match options.fetch_elements_cap {
            Some(cap) => fetch_elements.min(cap),
            None => fetch_elements,
        };
        // SAFETY: the device was made from `raw` with `capabilities.features`, the family is its
        // queue's family, its push limit holds the window, and its limits the second-plane array
        // where `planes`.
        let made = unsafe {
            objects(
                &device,
                &capabilities,
                &counters,
                (window, buffers, planes, inputs, fetch_elements),
            )
        };
        let (memory_types, done, arrays, (layout, planes_layout, inputs_layout)) = match made {
            Ok(made) => made,
            Err(error) => {
                // SAFETY: nothing made from the device is left.
                unsafe { device.destroy_device(None) };
                return Err(error);
            }
        };

        // SAFETY: the device was made with one queue of `family`.
        let queue = Mutex::new(unsafe { device.get_device_queue(family, 0) });
        let unified_memory = matches!(
            properties.properties.device_type,
            vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
        );
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let unified_memory = unified_memory && !options.two_copies;
        let ticks = Ticks::new(
            properties.properties.limits.timestamp_period,
            families[family as usize].timestamp_valid_bits,
        );
        let calibrated = crate::times::CalibratedTimestamps::load(
            vk_instance,
            &device,
            &capabilities.extensions,
        );
        // SAFETY: the device was made from `raw` with `capabilities.extensions`.
        let imports = unsafe {
            Imports::new(
                vk_instance,
                raw,
                &device,
                &capabilities.extensions,
                &capabilities.memory,
            )
        };
        #[cfg(unix)]
        let imports = imports.with_sparse(
            &device,
            sparse.then_some(properties.properties.limits.sparse_address_space_size),
        );
        // SAFETY: as above.
        let exports = unsafe { Exports::new(vk_instance, raw, &device, &capabilities.extensions) };
        let fault = (capabilities
            .extensions
            .contains(&ash::ext::device_fault::NAME))
        .then(|| ash::ext::device_fault::Device::new(vk_instance, &device));
        let mesh = (capabilities.extensions)
            .contains(&ash::ext::mesh_shader::NAME)
            .then(|| ash::ext::mesh_shader::Device::new(vk_instance, &device));
        let loop_enable = (capabilities.feedback_loop).then(|| {
            ash::ext::attachment_feedback_loop_dynamic_state::Device::new(vk_instance, &device)
        });
        let sample_locations = (capabilities.extensions)
            .contains(&ash::ext::sample_locations::NAME)
            .then(|| {
                let mut locations = vk::PhysicalDeviceSampleLocationsPropertiesEXT::default();
                {
                    let mut properties =
                        vk::PhysicalDeviceProperties2::default().push_next(&mut locations);
                    // SAFETY: as for the floor check; the device lists the extension, which
                    // defines the structure.
                    unsafe { vk_instance.get_physical_device_properties2(raw, &mut properties) };
                }
                // The translator's flags are its own `vk`'s: the same bits.
                let raster = translator.metal_properties().raster_sample_counts.as_raw();
                let raster = vk::SampleCountFlags::from_raw(raster);
                crate::positions::Locations::offered(&locations, raster).then(|| {
                    crate::positions::Locations {
                        loader: ash::ext::sample_locations::Device::new(vk_instance, &device),
                        counts: locations.sample_location_sample_counts,
                    }
                })
            })
            .flatten();
        let indirect = (capabilities.indirect_commands).and_then(|limits| {
            // SAFETY: the device was made from `vk_instance`, with the extension, as the limits
            // are there.
            let entries = unsafe { crate::dgc::Dgc::load(vk_instance, device.handle()) }?;
            Some(crate::indirect::Indirect::new(entries, limits))
        });
        let limits = &properties.properties.limits;
        // The sampler arrays' two defaults count against the device's samplers too.
        let sampler_cap = limits.max_sampler_allocation_count.saturating_sub(2);
        let max_block_len = vulkan11
            .max_memory_allocation_size
            .min(vulkan13.max_buffer_size);
        let texels = crate::texture::TexelLimits {
            alignments: [
                (
                    vulkan13.uniform_texel_buffer_offset_alignment_bytes,
                    vulkan13.uniform_texel_buffer_offset_single_texel_alignment == vk::TRUE,
                ),
                (
                    vulkan13.storage_texel_buffer_offset_alignment_bytes,
                    vulkan13.storage_texel_buffer_offset_single_texel_alignment == vk::TRUE,
                ),
            ],
            max_elements: limits.max_texel_buffer_elements,
        };
        let limits = EncoderLimits {
            max_group_count: limits.max_compute_work_group_count,
            max_shared_memory: limits.max_compute_shared_memory_size,
            max_viewport: limits.max_viewport_dimensions,
            viewport_bounds: limits.viewport_bounds_range,
            max_framebuffer_layers: limits.max_framebuffer_layers,
            arena_budget: crate::arena::budget(&capabilities.memory, max_block_len),
            max_framebuffer: [limits.max_framebuffer_width, limits.max_framebuffer_height],
            max_vertex_stride: limits.max_vertex_input_binding_stride,
        };
        let resolve_modes = ResolveModes {
            depth: vulkan12.supported_depth_resolve_modes,
            stencil: vulkan12.supported_stencil_resolve_modes,
            independent_none: vulkan12.independent_resolve_none == vk::TRUE,
            independent: vulkan12.independent_resolve == vk::TRUE,
        };
        let device_local = (0u32..)
            .zip(capabilities.memory.memory_types_as_slice())
            .filter(|(_, kind)| {
                kind.property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .fold(0, |bits, (index, _)| bits | 1 << index);
        let lazily_allocated = crate::texture::lazily_allocated_memory_types(&capabilities.memory);

        let work = Work::new();
        let alignment = memory::buffer_alignment(&device);
        let pool = Pool::new(
            options.block_mappings,
            counters.clone(),
            granularity,
            alignment,
        );
        let submit_calls = Arc::new(SubmitCalls::new(counters.clone()));
        let reaper = Reaper::new(counters.clone());
        let live = instance.teardowns().live();
        // Capture-replay stays on only where it survives the probe (or the
        // consumer forces it with METAL2VULKAN_CAPTURE_REPLAY=1); the floor
        // already turned it off for =0 and for devices without the feature.
        let capture_replay = capabilities.buffer_device_address_capture_replay
            && (std::env::var_os("METAL2VULKAN_CAPTURE_REPLAY").is_some_and(|value| value == "1")
                || capture_replay_probe(
                    &device,
                    *lock(&queue),
                    family,
                    capabilities.memory.memory_types_as_slice(),
                ));
        let core = Arc::new(Core {
            instance,
            physical: raw,
            device,
            family,
            extensions,
            consumer_features,
            queue,
            memory_types,
            coherence: crate::coherence::Coherence::of(&capabilities.memory, memory_types, atom),
            device_local,
            lazily_allocated,
            unified_memory,
            counters,
            ticks,
            calibrated,
            feedback_loop: capabilities.feedback_loop,
            loop_enable,
            tile_image_color_read: capabilities.tile_image_color_read,
            unified_layouts: capabilities.unified_layouts,
            raster_order: capabilities.raster_order,
            render_passes,
            capture_replay,
            pipeline_libraries: capabilities.pipeline_libraries,
            linear_plane_pitch: (capabilities.driver_bugs)
                .contains(&crate::floor::DriverBug::LinearPlanePitch),
            fault,
            mesh,
            indirect,
            linear_attachments: (capabilities.features.linear_attachment).linear_color_attachment
                == vk::TRUE,
            resolve_modes,
            sample_locations,
            max_block_len,
            max_allocations,
            granularity,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_private: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_shared: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            allocation_cap: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_begins: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_secondary_begins: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_secondary_ends: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            segment_ends: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_wakes: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_waits: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_gpu_waits: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_submits: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            pass_submits: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            late_submits: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_record_begins: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            fail_record_ends: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), target_os = "linux"))]
            fail_sync_file_imports: std::sync::atomic::AtomicU32::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            arena_budget: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            extended_linear_refused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            extended_attachment_refused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            plane_loop_refused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            image_format_asks: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            linear_inputs_refused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            linear_atomics_dropped: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            linear_attachments_dropped: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            linear_dma_buf_refused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            plane_layout_refused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            plane_layout_moved: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            linear_plane_pitch_row: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            plane_layout_own_pitch: std::sync::atomic::AtomicU64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), unix))]
            dma_buf_dups_refused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), unix))]
            over_import_refused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), unix))]
            over_import_fd_reused: AtomicBool::new(false),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            simulate_lazily_allocated: AtomicBool::new(false),
            arena: Mutex::new(Weak::new()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            calibration_shift: std::sync::atomic::AtomicI64::new(0),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            stamped: Mutex::default(),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            park_region: Mutex::new(None),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            maker_test: options.maker,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            placed_past: options.placed_past,
            pool,
            submit_calls,
            imports,
            exports,
            claims: Mutex::new(HashMap::new()),
            places: Places::new(),
            filler: OnceLock::new(),
            recorders: Recorders::new(family),
            work,
            done,
            reaper,
            stamps: StampPools::new(),
            occlusion: OcclusionPools::new(),
            buffer_sets: crate::bound::SetPools::new(crate::bound::Kind::Buffers),
            input_sets: crate::bound::SetPools::new(crate::bound::Kind::Inputs),
            layout,
            planes_layout,
            inputs_layout,
            arrays,
            samplers: Mutex::new(SamplerTable::new(sampler_cap)),
            constexprs: Mutex::new(HashMap::new()),
            linear_alignments: Mutex::new(HashMap::new()),
            facts: crate::facts::Facts::new(),
            texels,
            copied_overs: AtomicUsize::new(0),
            limits,
            constant_views,
            ring: Ring::new(
                translator.profile().buffer_base_alignment(),
                match constant_views {
                    true => metal2vulkan::device::CONSTANT_COPY_ALIGNMENT,
                    false => 0,
                },
            ),
            spans: crate::fault::Spans::default(),
            ids: Ids::new(),
            heap_ids: HeapIds::default(),
            translator,
            caches,
            stage_memory_ceiling: options.stage_memory_ceiling,
            host_memory_limit: options.host_memory_limit.unwrap_or(u64::MAX),
            stage_life: crate::stage::life(),
            kernels: KernelMap::new(),
            own: crate::own::OwnKernels::default(),
            entries: metal2vulkan::pipeline::StageEntries::new(),
            closed: AtomicBool::new(false),
            halt: AtomicU8::new(RUNNING),
            _live: live,
        });
        let device = Device {
            shared: Arc::new(Shared {
                core,
                threads: Mutex::new(Threads::default()),
            }),
        };
        device.shared.core.counters.rise(Gauge::HandlesOut);
        // A thread that does not start drops the device, which stops those that did.
        let core = &device.shared.core;
        memory::stock(core);
        let reaper = spawn("m2v-reaper", core, Role::Reaper, reaper::run)?;
        lock(&device.shared.threads).reaper = Some(reaper);
        let blocks = spawn("m2v-blocks", core, Role::Blocks, memory::run)?;
        lock(&device.shared.threads).blocks = Some(blocks);
        let submit = spawn("m2v-submit", core, Role::Submit, submit::run)?;
        lock(&device.shared.threads).submit = Some(submit);
        let complete = spawn("m2v-complete", core, Role::Complete, complete::run)?;
        lock(&device.shared.threads).complete = Some(complete);
        Ok(device)
    }

    /// `readWriteTextureSupport`: `MTLReadWriteTextureTier2` on every device above the floor.
    /// Tier 2's 18 formats are storage images Vulkan requires of every device (the four-channel
    /// and the 32-bit ones) or the floor's `shaderStorageImageExtendedFormats` requires (the six 8-
    /// and 16-bit single-channel ones), read and written through `access::read_write`.
    pub fn read_write_texture_support(&self) -> ReadWriteTextureTier {
        ReadWriteTextureTier::Tier2
    }

    /// `argumentBuffersSupport`: `MTLArgumentBuffersTier2` on every device above the floor, which
    /// holds what tier 2 stands on: buffer device addresses (a program writes a buffer's
    /// `gpuAddress` into an argument buffer and indexes through it), and the set-1 arrays'
    /// runtime descriptor arrays, partial binding and update-after-bind of sampled and storage
    /// images (a program writes a texture's `gpuResourceID`, of a writable texture too).
    pub fn argument_buffers_support(&self) -> ArgumentBuffersTier {
        ArgumentBuffersTier::Tier2
    }

    /// `supportsFunctionPointers`: true on every device above the floor. A kernel's call through
    /// a visible-function table is a switch over the functions its pipeline state links, known
    /// when the state is made, which needs no Vulkan feature
    /// ([`VisibleFunctionTable`](crate::VisibleFunctionTable)); a call through a function pointer
    /// the translator does not trace to a table entry or a function is its typed refusal
    /// (`DynamicCall`). The render stages' answer (`supportsFunctionPointersFromRender`) is not
    /// given: a render pipeline state of a function that reads a table is refused.
    pub fn supports_function_pointers(&self) -> bool {
        true
    }

    /// `hasUnifiedMemory`: true where Vulkan's device type is integrated or CPU, false for a
    /// discrete or virtual GPU. On a discrete GPU, `Shared` memory is system memory the GPU reads
    /// across its bus, as on a Mac with a discrete GPU, and a Shared heap's texture is an image of
    /// its own in device memory ([`Device::new_heap_texture`]).
    pub fn has_unified_memory(&self) -> bool {
        self.shared.core.unified_memory
    }

    /// `maxThreadgroupMemoryLength`: the device's `maxComputeSharedMemorySize` less the 4-byte
    /// vote word a kernel's partial-threadgroups variant may take beside its threadgroup memory,
    /// rounded down to 16, and at most Metal's 32 KiB. A kernel whose threadgroup memory, its own
    /// and the lengths set, is within this answer runs its every dispatch, ragged grids included.
    /// On a device of 32,768 bytes it is 32,752, where a Mac answers 32,768. It changes only the
    /// answer: every dispatch is still checked against the device's own limit
    /// ([`Limit::ThreadgroupMemory`](crate::Limit::ThreadgroupMemory)), so one past this answer
    /// and within that limit runs as before. An emulated SIMD group's scratch, which varies by
    /// kernel, is not counted (the crate's README, known gaps).
    pub fn max_threadgroup_memory_length(&self) -> u32 {
        let max = self.shared.core.limits.max_shared_memory;
        (max.saturating_sub(VOTE_BYTES) / 16 * 16).min(METAL_THREADGROUP_MEMORY)
    }

    /// `supportsTextureSampleCount:`: whether `count` is a sample count the device renders into a
    /// colour, a depth and a stencil attachment (its `framebufferColorSampleCounts`,
    /// `framebufferDepthSampleCounts` and `framebufferStencilSampleCounts`, of which Vulkan
    /// requires 1 and 4) that a Mac's Metal renders: 1, 2, 4 or 8. A Mac's AMD GPU answers yes for
    /// 8 (an AMD Radeon Pro 5300M, macOS 26.7.1), as Apple10 does, where an Apple M3 Max answers
    /// no; so a device that renders 8 answers yes where the M3 Max does not. A count Vulkan has no
    /// bit for (0, 3, above 64) is not, nor is 16. A texture's own format may take fewer
    /// ([`Limit::TextureSamples`](crate::Limit::TextureSamples)).
    pub fn supports_texture_sample_count(&self, count: u32) -> bool {
        let counts = self
            .shared
            .core
            .translator
            .metal_properties()
            .raster_sample_counts;
        count.is_power_of_two() && count <= 64 && counts.as_raw() & count != 0
    }

    /// `programmableSamplePositionsSupported`: whether a render pass rasterizes at the sample
    /// positions its descriptor sets
    /// ([`RenderPassDescriptor::sample_positions`](crate::RenderPassDescriptor::sample_positions)).
    /// True where the device lists `VK_EXT_sample_locations` (one of the floor's
    /// [`OPTIONAL_EXTENSIONS`](crate::floor::OPTIONAL_EXTENSIONS)) with locations at each sample
    /// count above 1 that [`supports_texture_sample_count`](Device::supports_texture_sample_count)
    /// answers, one set for every pixel, every sixteenth of a pixel from 0 to 15/16 (Metal's
    /// grid), and locations that may differ between the pipelines of one command buffer
    /// (`variableSampleLocations`). False elsewhere, where a pass whose positions differ from the
    /// defaults is refused ([`Refusal::SamplePositions`]), as Metal refuses positions on a device
    /// that does not support them.
    pub fn programmable_sample_positions_supported(&self) -> bool {
        self.shared.core.sample_locations.is_some()
    }

    /// `getDefaultSamplePositions:count:`: where the samples of a pass of `count` samples lie when
    /// it sets no positions, sample `i` at `i`: Vulkan's standard sample locations, which the
    /// floor's `standardSampleLocations` makes every pass that sets none rasterize at. At 1, 2, 4
    /// and 8 samples, the counts
    /// [`supports_texture_sample_count`](Device::supports_texture_sample_count) can answer, they
    /// are Metal's own (an Apple M3 Max, macOS 27.0.1: (0.5, 0.5); (0.75, 0.75), (0.25, 0.25);
    /// (0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875); and an AMD Radeon Pro 5300M,
    /// macOS 26.7.1, at 8: (0.5625, 0.3125), (0.4375, 0.6875), (0.8125, 0.5625), (0.3125, 0.1875),
    /// (0.1875, 0.8125), (0.0625, 0.4375), (0.6875, 0.9375), (0.9375, 0.0625)). Metal writes the
    /// positions into the caller's array; this returns them.
    ///
    /// Err: [`Refusal::DefaultSamplePositions`] for a count the device does not render, where plain
    /// Metal ends the process.
    pub fn default_sample_positions(&self, count: u32) -> Result<Vec<SamplePosition>, Error> {
        let table = (self.supports_texture_sample_count(count))
            .then(|| crate::positions::standard(count))
            .flatten();
        let Some(table) = table else {
            return Err(Error::Refused(Refusal::DefaultSamplePositions { count }));
        };
        Ok(table
            .iter()
            .map(|&[x, y]| SamplePosition::new(x, y))
            .collect())
    }

    /// No Metal counterpart: the device extensions enabled: the floor's first, then each of the
    /// consumer's ([`DeviceOptions::extensions`]) the device offers with its features.
    pub fn extensions(&self) -> &[CString] {
        &self.shared.core.extensions
    }

    /// No Metal counterpart: the consumer's features enabled, each of
    /// [`DeviceOptions::features`] the device reports, in the consumer's order.
    pub fn features(&self) -> &[ConsumerFeature] {
        &self.shared.core.consumer_features
    }

    /// No Metal counterpart: the alignment of the device's buffers of the runtime's usage, which
    /// Vulkan's memory requirements give (`vkGetDeviceBufferMemoryRequirements`) and the device
    /// read once at its making: Vulkan holds it the same for every such buffer, and every block's
    /// first byte is a multiple of it.
    pub fn buffer_alignment(&self) -> u64 {
        self.shared.core.pool.alignment()
    }

    /// No Metal counterpart: the memory types the device's buffers are allocated from, as the
    /// floor chose them on the device.
    pub fn memory_types(&self) -> floor::MemoryTypes {
        self.shared.core.memory_types
    }

    /// No Metal counterpart: the translator device creation built, which every pipeline state of
    /// the device lowers its functions on: the physical device's queries with what creation
    /// enables, under the identity domains. The modules of a state of a kernel function
    /// (`StageSource::Function`) are this device's lowerings of the kernel's variants, each under
    /// `LoweringInputs::kernel_variant` of the inputs `kernel_inputs_read` gives the descriptor's.
    pub fn translator(&self) -> &metal2vulkan::device::Device {
        &self.shared.core.translator
    }

    /// No Metal counterpart: the Vulkan handles, for the consumer's swapchain and presents. The
    /// runtime keeps owning them; the consumer destroys none of them, and destroys whatever it
    /// makes with them before the device is torn down.
    pub fn raw(&self) -> RawDevice<'_> {
        let core = &self.shared.core;
        RawDevice {
            instance: core.instance.vk(),
            physical_device: core.physical,
            device: &core.device,
            queue_family_index: core.family,
        }
    }

    /// No Metal counterpart: runs `f` with the presenting queue, holding its lock for the call.
    /// On every device the presenting queue is the runtime's own, the device's one queue, and its
    /// lock is the one every submission of the runtime takes: `f` and the runtime never submit at
    /// once, and `f` holds the runtime's submissions for its length, counted in
    /// [`Metrics::queue_lock_wait_nanos`](crate::Metrics::queue_lock_wait_nanos).
    ///
    /// The queue is externally synchronized only inside `f`, so the Vulkan calls `f` makes with it
    /// keep no handle past its return. `f` waits for nothing that needs a thread of the runtime's
    /// or the lock `f` holds: not for a command buffer committed and not yet scheduled, whose
    /// submission waits for the lock. A wait for work already submitted to the queue ends
    /// (`vkQueueWaitIdle` included: no batch the runtime submits waits on a signal that only a
    /// later submission gives). A present in `f` waits only on semaphores whose signal is already
    /// submitted: the command buffer that presents the image
    /// ([`CommandBuffer::present_drawable`](crate::CommandBuffer::present_drawable)) is
    /// scheduled
    /// ([`CommandBuffer::wait_until_scheduled`](crate::CommandBuffer::wait_until_scheduled) has
    /// returned for it, or `f` runs in its scheduled handler). A present that blocks holds the
    /// runtime's submissions while it blocks. A batch `f` submits that waits for a host signal
    /// given later delays the completion of earlier command buffers on a driver whose query read
    /// waits for the device's idle, lavapipe being the one read (Mesa's `lvp_query.c`).
    ///
    /// One queue on every device, as presenting on a second queue of the family lost the device
    /// within seconds on GTX 10-series cards under NVIDIA's Windows drivers 581 and 582 (the
    /// crate's README, "Presenting"); the device tests
    /// `every_device_is_made_with_one_queue_however_many_its_family_offers` and
    /// `every_device_gets_one_queue_and_presents_and_submits_on_it` hold it.
    pub fn with_present_queue<R>(&self, f: impl FnOnce(vk::Queue) -> R) -> R {
        let queue = lock(&self.shared.core.queue);
        f(*queue)
    }

    /// No Metal counterpart: the device's metrics and gauges. The handle stays readable after the
    /// device is torn down.
    pub fn counters(&self) -> Counters {
        self.shared.core.counters.clone()
    }

    /// No Metal counterpart (x86Sim): forgets the compiled contents, compute and render, of the
    /// device's map of the last 1,024 contents used that nothing else holds (no pipeline state,
    /// and no command buffer that has not retired) and whose last lookup or keep is at least
    /// `idle` old. Each goes at once, with its `VkPipeline`s and shader modules; a later state of
    /// its content compiles it again, from the cache directory where it holds the lowerings. A
    /// content a live state holds stays in the map, so a later state of it shares it rather than
    /// compiling a second. For a long-lived consumer whose programs come and go (a simulator's
    /// apps), whose map otherwise keeps every content its ended programs made, up to the cap, for
    /// the device's life. Answers the entries forgotten (`Gauges::kernel_entries` falls by as
    /// many).
    pub fn forget_idle_contents(&self, idle: Duration) -> usize {
        let core = &self.shared.core;
        core.kernels.forget_idle(idle, &core.counters)
    }

    /// What lost the device: the Vulkan call and result of its first loss, a call of the
    /// runtime's or one the consumer reported ([`Device::report_loss`]), None while it is not
    /// lost. Metal's counterpart is the code and description of `MTLCommandBuffer.error`
    /// (`MTLCommandBufferError`'s `OutOfMemory`, `PageFault`, `Timeout`, ...). The runtime ends
    /// every command buffer a loss reaches with
    /// [`CommandBufferError::DeviceLost`](crate::CommandBufferError::DeviceLost), whatever the
    /// cause; this names the call and result behind it ([`DeviceLoss`]). It is set before any
    /// command buffer ends `DeviceLost`, and a later loss never changes it. A `vkQueueSubmit2`
    /// that answers out of memory is no loss unless the call of the runtime's own work after its
    /// retry fails too: the command buffers it withdrew end
    /// [`CommandBufferError::OutOfMemory`](crate::CommandBufferError::OutOfMemory). Nor is a
    /// recording of the runtime's own that answers out of memory once, which is made again
    /// ([`Metrics::record_retries`](crate::Metrics::record_retries)); an upload's
    /// `vkEndCommandBuffer` and the recording of the moves a segment's checks find owed are the
    /// exceptions ([`DeviceLoss`]).
    pub fn loss(&self) -> Option<DeviceLoss> {
        self.shared.core.work.lock().loss()
    }

    /// No Metal counterpart: when the device's first loss came, against the last time the
    /// completion thread saw the GPU complete the device's work before it, with the command
    /// buffers then still in flight; how long the failing call was inside the driver, where the
    /// runtime timed it, and, for a `vkQueueSubmit2`, whether a free of the runtime's ran beside
    /// it; and the frees in flight and the ranges freed in the second before the loss
    /// ([`LossTiming`]); None while the device is not lost. It is set as the runtime learns of
    /// the loss, its own Vulkan call's or one the consumer reports ([`Device::report_loss`]),
    /// before [`Device::loss`] answers it and before any command buffer ends
    /// [`CommandBufferError::DeviceLost`](crate::CommandBufferError::DeviceLost) by it, and a
    /// later loss never changes it. The completion side keeps it under the lock it already
    /// takes: a count of the command buffers in flight, and the host time each round that sees a
    /// completion already reads. A submission's call is timed by the reads its counts already
    /// make; the completion thread reads the host clock once before each of its waits on the GPU,
    /// into a local of its own. The frees in flight and the ranges freed are read at the loss
    /// alone. A read takes that lock and changes nothing.
    pub fn loss_timing(&self) -> Option<LossTiming> {
        self.shared.core.done.loss_timing()
    }

    /// No Metal counterpart: each live queue's last 8 command buffers committed, in commit
    /// order, each with its tag, its commit time, whether it retired and the pipeline states its
    /// encoders set ([`RecentCommandBuffer`]), read now under the device's work lock. It is the
    /// record a fault report names ([`DeviceFault::recent`](crate::DeviceFault::recent)), read
    /// on any device: one whose driver gives no fault report (no `VK_EXT_device_fault`) and one
    /// not lost included. A commit after a loss is not recorded, so after a loss this names what
    /// ran up to it. Metal's nearest is a failed command buffer's own encoders' status
    /// (`MTLCommandBufferEncoderInfoErrorKey`, under
    /// `MTLCommandBufferErrorOptionEncoderExecutionStatus`), which names no other command
    /// buffer. A read changes nothing.
    pub fn recent_command_buffers(&self) -> Vec<RecentCommandBuffer> {
        crate::fault::recent(&self.shared.core)
    }

    /// No Metal counterpart: the consumer reports a loss that its own Vulkan call on this device
    /// returned, as a [`DeviceLoss`] of that call's name and result: an acquire, a present or
    /// another swapchain call, such as `vkQueuePresentKHR` returning `ERROR_DEVICE_LOST`. Such a
    /// call can meet the loss before any call of the runtime's, which otherwise learns of it only
    /// at its own next submission or wait. The runtime ends the device's work by the path of its
    /// own loss: the submit thread ends what it holds, the completion thread ends what is in
    /// flight once the device is idle as its driver answers (the report itself says nothing of
    /// what the driver still runs, so nothing that work uses goes back before), host waits for
    /// pending signals end false, and every command buffer the loss reaches, each later commit
    /// included, ends [`CommandBufferError::DeviceLost`](crate::CommandBufferError::DeviceLost),
    /// as at a loss the runtime meets itself. [`Device::loss`] then answers `loss`, unless the
    /// device was already lost: the first loss is kept, and a later report changes nothing. The
    /// runtime takes `loss` as given and reads nothing of its result, so a report of a result
    /// that is no error, `SUCCESS` included, ends the device's work all the same, and the loss's
    /// [`fault`](DeviceLoss::fault) is the one `loss` carries. As at any loss, the device is not
    /// recovered.
    pub fn report_loss(&self, loss: DeviceLoss) {
        complete::lose(&self.shared.core, loss, None);
    }

    /// No Metal counterpart: waits, up to `timeout`, until every command buffer committed is no
    /// longer in flight (each completed on the GPU, its writes to Shared memory the host's, or
    /// ended without running) and every upload recorded (a buffer's zeroing, a texture's bytes, a
    /// Managed buffer's copy-in) has completed on the GPU, stopping nothing: for a consumer that
    /// reads the device's memory out with nothing running (a VM's suspend). Metal's nearest is
    /// `waitUntilCompleted` on each queue's last command buffer. The uploads not yet submitted go
    /// at once. It waits on the runtime's own completion: no poll, and no `vkDeviceWaitIdle`, so
    /// the consumer's own work on the presenting queue is not waited for. A command buffer's
    /// completed handlers may still be running as it returns.
    ///
    /// True once all of that holds; false where `timeout` passed first: a command buffer still
    /// held (waiting for an event's value, or for room in its queue), or still running on the
    /// GPU. A command buffer committed during the wait is waited for too.
    ///
    /// Err: [`Refusal::InScheduledHandler`] in a scheduled handler, and
    /// [`Refusal::WaitOnOwnThread`] in a completed handler or a listener while a command buffer
    /// is in flight, whose retirement that thread would make; [`Error::Vulkan`] with the loss's
    /// call and result where the device was lost ([`Device::loss`]), after which nothing runs;
    /// [`Error::Quiesced`] after [`Device::quiesce`], which stopped the threads this waits on and
    /// whose answer says whether the GPU went idle.
    pub fn wait_idle(&self, timeout: Duration) -> Result<bool, Error> {
        crate::command::not_in_scheduled_handler()?;
        let core = &self.shared.core;
        if on_completion_thread(core) && core.pool.in_flight() > 0 {
            return Err(Error::Refused(Refusal::WaitOnOwnThread));
        }
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let deadline = Instant::now().checked_add(timeout);
        let uploads = core.work.flush();
        let idle = core.pool.await_retired(deadline)
            && core.wait_progress(core.work.progress().max(uploads), deadline);
        match self.loss() {
            Some(loss) => Err(Error::Vulkan {
                call: loss.call,
                result: loss.result,
            }),
            None => Ok(idle),
        }
    }

    /// Whether Vulkan `bufferDeviceAddressCaptureReplay` is enabled on this device.
    pub fn buffer_device_address_capture_replay(&self) -> bool {
        self.shared.core.capture_replay
    }

    /// Replays a previously captured block at its exact Vulkan device address.
    pub fn take_block_replayed(&self, capture: memory::BlockCaptureInfo) -> Result<Block, Error> {
        let core = &self.shared.core;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let memory =
            core.pool
                .take_replayed(core, capture, crate::counters::Site::take(capture.class))?;
        let info = memory.info();
        let block = memory::Block::new(memory, Arc::clone(core));
        Ok(Block::claim(core, info, block))
    }

    /// No Metal counterpart: takes a block of `class` memory of `len` bytes rounded up to 64 KiB
    /// (to the device's `bufferImageGranularity` where that is larger), for the consumer to place
    /// buffers in: a handle ([`Block`]) whose last drop gives it back. A block is a range of one
    /// of the device's allocations, whose one `VkBuffer` spans it
    /// ([`BlockInfo::allocation`](crate::BlockInfo::allocation),
    /// [`BlockInfo::offset`](crate::BlockInfo::offset)).
    ///
    /// It is a free range of the class's allocations: the first that fits, in the order the
    /// allocations were made, with no Vulkan call. An allocation longer than
    /// [`MemoryClass::block_len`] (16 MiB), a long one, which a longer take made for itself,
    /// serves only takes of its own length. Where no free range fits,
    /// it is the start of an allocation made in this call, of 16 MiB or the block's length where
    /// that is longer, whose rest later blocks share, which [`BlockMappings::map`] maps before the
    /// call returns. The block-maker thread makes a class's next allocation of 16 MiB off every
    /// caller's path while the class holds no wholly free unit, an allocation of 16 MiB that no
    /// block holds, so a take of up to 16 MiB lands in memory made ahead once it has made it; a
    /// small take that breaks the class's last whole unit sets off an allocation beside the
    /// consumer's next calls.
    ///
    /// A block's bytes are undefined, new or taken again: the runtime zeroes nothing ahead of
    /// need. They are the consumer's to zero where Metal owes zeros
    /// ([`Device::zero_block_range`] zeroes a range of a Private block ahead of the next commit).
    /// A buffer reads zero where
    /// [`Device::new_buffer`] zeroes its range, as `newBufferWithLength:options:` does in Metal;
    /// Metal is silent on the bytes of a placement heap's memory and of a texture placed there.
    ///
    /// Err: [`Limit::BlockLen`](crate::Limit::BlockLen) past the device's largest allocation or
    /// buffer;
    /// [`Limit::MemoryAllocations`](crate::Limit::MemoryAllocations) where the block takes an
    /// allocation past the device's count;
    /// [`Limit::HostMemory`](crate::Limit::HostMemory) where the allocation the block takes, a
    /// Shared one or a spilled Private one, would take the runtime's host memory past
    /// [`DeviceOptions::host_memory_limit`];
    /// [`Limit::AllocationNotMapped`](crate::Limit::AllocationNotMapped) where the consumer did not
    /// map the allocation the take made;
    /// [`Limit::AllocationAddress`](crate::Limit::AllocationAddress) where the device placed the
    /// allocation the take made off a multiple of 16; [`Error::Vulkan`] where the device is out of
    /// memory or lost; [`Error::Quiesced`].
    pub fn take_block(&self, class: MemoryClass, len: u64) -> Result<Block, Error> {
        let core = &self.shared.core;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let memory = core.take_memory(class, len, Site::take(class))?;
        let info = memory.info();
        let block = memory::Block::new(memory, Arc::clone(core));
        Ok(Block::claim(core, info, block))
    }

    /// No Metal counterpart: stops the runtime's threads and its GPU work, for a process that must
    /// end while a handle of the device is still out. True once the GPU went idle and every thread
    /// ended within `timeout`; false where the timeout passed first, or the call ran in a handler
    /// or a listener (the submit thread, which runs the scheduled handlers, and the completion
    /// thread, which runs the completed handlers and listeners, cannot wait for themselves).
    ///
    /// In order, each wait bounded by `timeout`: the submit thread submits what is ready, ends
    /// every command buffer it holds or has not yet submitted with
    /// [`CommandBufferError::NotRun`](crate::CommandBufferError::NotRun), and ends; the
    /// block-maker thread ends; the GPU completes everything submitted; the completion thread
    /// retires it, runs the completed handlers, and ends; the reaper thread writes the pipeline
    /// cache's blob ([`DeviceOptions::pipeline_cache_dir`]) where the cache changed since its last
    /// write, waiting for a pipeline creation still running until the same deadline, and ends; it
    /// begins no write past the deadline, which it skips (`Metrics::pipeline_cache_writes_skipped`)
    /// whether a creation or the waits before it took the time; then [`BlockMappings::unmap`] runs
    /// on this thread for every allocation still mapped. A write begun before the deadline runs to
    /// its end, and where it ends past it the call answers false; cut short by the process's end,
    /// it leaves the blob as it was. After it, no runtime thread touches a block,
    /// unless the call answered false. A thread past the timeout ends alone: the completion
    /// thread once the GPU completed what was submitted and it retired that, running its
    /// completed handlers, so what the work held goes then. Such a thread is not joined here; the
    /// device's last handle joins it, with no deadline, before it destroys anything the thread can
    /// reach.
    ///
    /// It frees nothing: every allocation's memory and mapping stays valid until the process ends,
    /// or until the device's last handle drops, which then frees it without the hook. Later calls
    /// that need a runtime thread return [`Error::Quiesced`]: taking a block, a command buffer,
    /// an enqueue or commit, a zeroed Private buffer, and a listener.
    ///
    /// The consumer then ends the process with `_exit`, whatever it answered: `exit()` with a live
    /// device is supported on no device (a driver's own exit teardown can fault after work ran;
    /// the crate's README, "Quiesce and exit"). It joins a thread only once that thread has ended
    /// and takes no lock a consumer's thread can hold. A second call returns at once, with the
    /// first call's answer, or false while the first is still running. After a true answer, the
    /// last handle dropped on the consumer's thread tears the device down in that drop. After a
    /// false answer, the consumer keeps the device and ends with `_exit`, or drops its last
    /// handle on its own thread, which joins with no deadline; a handle a handler still holds is
    /// then freed only by the process's end.
    pub fn quiesce(&self, timeout: Duration) -> bool {
        let threads = self.shared.take_threads();
        let deadline = Instant::now().checked_add(timeout);
        let (idle, left) = halt(&self.shared.core, threads, deadline, true);
        self.shared.keep_threads(left);
        idle
    }

    /// No Metal counterpart: gives a block back where `block` is its last handle: the drop of the
    /// handle, made explicit ([`Block`]).
    ///
    /// It takes effect once no [`Buffer`](crate::Buffer) of the block remains and every command
    /// buffer that used it has retired. Its bytes are then a free range of its allocation, which
    /// stays mapped, for a later [`take_block`](Device::take_block) to land in. An allocation none
    /// of whose blocks is held is idle, and one that holds a block is in use. The block-maker
    /// thread frees each allocation that has been idle for both 250 ms and 1,024 of the device's
    /// events (its takes of blocks, its copies' spans of staging and its command buffers
    /// committed), after [`BlockMappings::unmap`] of it, one at a time and whatever the device's
    /// queues are doing; a take that lands in an idle allocation before then ends its idle time.
    /// While the device is in use, each class keeps a reserve that it does not free, its wholly
    /// free unit: the last idle 16 MiB allocation in the order the allocations were made. A long
    /// allocation, which a take longer than 16 MiB made for itself, is never the reserve. Once the
    /// device is quiet, with no command buffer in flight and no event for a second, the thread
    /// frees every idle allocation but the reserve of a class that holds a block, which it keeps
    /// through the quiet, so the take that ends it lands in memory made ahead.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's block, whose handle is dropped all the
    /// same.
    pub fn release_block(&self, block: Block) -> Result<(), Error> {
        if !block.is_of(&self.shared.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        drop(block);
        Ok(())
    }

    /// The core, for the objects made from the device.
    pub(crate) fn core(&self) -> &Arc<Core> {
        &self.shared.core
    }

    /// Gives up this handle where it is not the last, which ends nothing; the last comes back,
    /// for the caller to drop once it holds no lock, which ends the device on its thread. A call
    /// that holds a handle while another thread may drop the consumer's last one gives its own up
    /// first, so the consumer's drop is the last and the teardown runs where the contract says.
    pub(crate) fn release(self) -> Option<Device> {
        Arc::into_inner(self.shared).map(|shared| Device {
            shared: Arc::new(shared),
        })
    }

    /// For the device tests: how many handles of the device there are.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn handles(&self) -> usize {
        Arc::strong_count(&self.shared)
    }

    /// A block the consumer holds a handle of. Err: [`Error::NoSuchBlock`].
    pub(crate) fn block(&self, id: BlockId) -> Result<Arc<memory::Block>, Error> {
        let claim = lock(&self.shared.core.claims)
            .get(&id)
            .and_then(Weak::upgrade);
        claim
            .and_then(|claim| claim.block())
            .ok_or(Error::NoSuchBlock(id))
    }
}

/// Starts a thread of the runtime's named `name`, which runs `body` holding a slot of the
/// device's [`Gauges::threads`](crate::Gauges::threads) until it ends: every thread the runtime
/// starts starts here. It returns once the thread holds its slot, so a reading of the gauge
/// counts every thread started before it.
pub(crate) fn start(
    name: &str,
    counters: &Counters,
    body: impl FnOnce() + Send + 'static,
) -> std::io::Result<thread::JoinHandle<()>> {
    let counters = counters.clone();
    // Nothing is sent: the thread drops `holding` once it holds its slot, or as it unwinds.
    let (holding, held) = mpsc::channel::<()>();
    let handle = thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            let _slot = counters.thread_started();
            drop(holding);
            body();
        })?;
    let _ = held.recv();
    Ok(handle)
}

/// Starts a runtime thread that serves `core` in `role`.
fn spawn(name: &str, core: &Arc<Core>, role: Role, body: fn(Arc<Core>)) -> Result<Runner, Error> {
    let ended = Arc::new(Ended::default());
    let ending = Ending(Arc::clone(&ended));
    let core = Arc::clone(core);
    let counters = core.counters.clone();
    let handle = start(name, &counters, move || {
        let _ending = ending;
        SERVES.set((Arc::as_ptr(&core) as usize, role));
        body(core);
    })
    .map_err(Error::Thread)?;
    Ok(Runner {
        handle,
        ended,
        role,
    })
}

impl Ended {
    /// Waits for the thread to end, up to `deadline`. True once it has.
    fn wait(&self, deadline: Option<Instant>) -> bool {
        let mut flag = lock(&self.flag);
        while !*flag {
            flag = match deadline {
                None => self
                    .changed
                    .wait(flag)
                    .unwrap_or_else(PoisonError::into_inner),
                Some(deadline) => {
                    let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                        return false;
                    };
                    self.changed
                        .wait_timeout(flag, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
            };
        }
        true
    }
}

impl Shared {
    /// The runtime's threads, for the stop that waits for them.
    fn take_threads(&self) -> Threads {
        let mut threads = lock(&self.threads);
        Threads {
            blocks: threads.blocks.take(),
            submit: threads.submit.take(),
            complete: threads.complete.take(),
            reaper: threads.reaper.take(),
        }
    }

    /// The threads a stop left running, kept for the teardown to join.
    fn keep_threads(&self, left: Threads) {
        let mut guard = lock(&self.threads);
        let threads = &mut *guard;
        let Threads {
            blocks,
            submit,
            complete,
            reaper,
        } = left;
        for (slot, runner) in [
            (&mut threads.blocks, blocks),
            (&mut threads.submit, submit),
            (&mut threads.complete, complete),
            (&mut threads.reaper, reaper),
        ] {
            if runner.is_some() {
                *slot = runner;
            }
        }
    }
}

/// Stops the runtime's threads and its GPU work, and runs the consumer's unmap hook for every
/// allocation still mapped, on this thread: for [`Device::quiesce`] (`quiesce`, with its deadline)
/// and for teardown, with none. Only the first call stops anything; a later one answers at once
/// and hands `threads` back. Each wait is bounded by `deadline`: a thread that has not ended by
/// then is left running, not joined, and handed back, with this thread's own, for the teardown to
/// join ([`join`]). True once the GPU went idle and every thread ended by `deadline`.
fn halt(
    core: &Arc<Core>,
    threads: Threads,
    deadline: Option<Instant>,
    quiesce: bool,
) -> (bool, Threads) {
    match core
        .halt
        .compare_exchange(RUNNING, HALTING, Ordering::AcqRel, Ordering::Acquire)
    {
        Ok(_) => {}
        Err(halt) => return (halt == HALTED_IDLE, threads),
    }
    core.closed.store(true, Ordering::Release);
    let Threads {
        blocks,
        submit,
        complete,
        reaper,
    } = threads;
    let mut left = Threads::default();
    // Where a scheduled handler quiesces, on the submit thread, the thread's own submission and
    // the completion thread wait for the handler to return: neither is waited for.
    let on_submit = role(core) == Role::Submit;
    // Submission stops: what is ready goes, and what is held ends.
    core.work.stop();
    let submitted = finish(submit, core, deadline, &mut left.submit);
    let mut idle = submitted;
    core.pool.stop();
    idle &= finish(blocks, core, deadline, &mut left.blocks);
    if quiesce && !on_submit {
        idle &= core.wait_progress(core.work.progress(), deadline);
    }
    // The submit thread stops the completion thread as it ends; here only where it has ended, or
    // never ran. One past the deadline stops it when it ends alone.
    if submitted {
        core.done.stop(core);
    }
    match on_submit {
        false => idle &= finish(complete, core, deadline, &mut left.complete),
        true => left.complete = complete,
    }
    core.reaper.stop(deadline);
    idle &= finish(reaper, core, deadline, &mut left.reaper);
    // The consumer's mappings go here, on the thread that stops the device, whichever thread
    // later drops the core's last reference and frees the memory.
    core.pool.unmap_all();
    let answer = if idle { HALTED_IDLE } else { HALTED_LATE };
    core.halt.store(answer, Ordering::Release);
    (idle, left)
}

/// Waits for a thread to end, up to `deadline`, and joins it once it has: true. A thread past the
/// deadline is left running, not joined, its handle put in `left` for the teardown to join; so is
/// this thread's own, which is never waited for by itself (the completion thread where a
/// completed handler or a listener quiesces, the submit thread where a scheduled handler does,
/// the reaper where it runs a teardown) and ends once the call returns.
fn finish(
    runner: Option<Runner>,
    core: &Arc<Core>,
    deadline: Option<Instant>,
    left: &mut Option<Runner>,
) -> bool {
    let Some(runner) = runner else {
        return true;
    };
    if role(core) == runner.role || !runner.ended.wait(deadline) {
        *left = Some(runner);
        return false;
    }
    // A thread that panicked has ended all the same.
    let _ = runner.handle.join();
    true
}

/// Joins each thread a stop left running ([`halt`]), with no deadline, before the teardown
/// destroys anything such a thread can reach (the device, the instance, a queue): after a late
/// quiesce, the threads still in the driver or ending alone. This thread's own handle goes to the
/// instance, for [`Instance::wait_until_devices_torn_down`] to join: it ends once the teardown
/// returns.
fn join(core: &Arc<Core>, threads: Threads) {
    let Threads {
        blocks,
        submit,
        complete,
        reaper,
    } = threads;
    for runner in [submit, blocks, complete, reaper] {
        let mut own = None;
        finish(runner, core, None, &mut own);
        if let Some(own) = own {
            core.instance.teardowns().hand(own);
        }
    }
}

/// The description of `raw` the translator is made of, with what device creation enables of
/// `capabilities`: its Vulkan queries alone, so no driver or GPU identity, and no fact measured on
/// one, applies. `Device::from_queries` makes the translator of it: a buffer argument is the
/// guest's address of the buffer, a push field, and a texture or a sampler its resource ID.
///
/// # Safety
///
/// `raw` is a physical device of `instance`, which was made at [`floor::VERSION`].
unsafe fn description(
    instance: &ash::Instance,
    raw: vk::PhysicalDevice,
    capabilities: &floor::Capabilities,
) -> Result<DeviceDescription, Error> {
    // SAFETY: the caller's contract.
    let described =
        unsafe { DeviceDescription::query(instance, raw, ApiVersion::from_packed(floor::VERSION)) };
    described
        .and_then(|description| description.with_enabled(&floor::shader_enables(capabilities)))
        .map_err(Error::translation)
}

/// The features device creation enables: the floor's of `capabilities`, and each of `asked` the
/// device reports, which are returned too.
///
/// # Safety
///
/// `raw` is a physical device of `instance`, of Vulkan 1.3.
unsafe fn consumer_features(
    instance: &ash::Instance,
    raw: vk::PhysicalDevice,
    capabilities: &floor::Capabilities,
    asked: &[ConsumerFeature],
) -> (floor::Features, Vec<ConsumerFeature>) {
    let mut enabled = capabilities.features;
    if asked.is_empty() {
        return (enabled, Vec::new());
    }
    let mut vulkan11 = vk::PhysicalDeviceVulkan11Features::<'static>::default();
    let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::<'static>::default();
    let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::<'static>::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut vulkan11)
        .push_next(&mut vulkan12)
        .push_next(&mut vulkan13);
    // SAFETY: the caller's contract; the structures are Vulkan 1.3's and live through the call.
    unsafe { instance.get_physical_device_features2(raw, &mut features) };
    let core = features.features;
    vulkan11.p_next = std::ptr::null_mut();
    vulkan12.p_next = std::ptr::null_mut();
    vulkan13.p_next = std::ptr::null_mut();
    let mut reported = floor::Features {
        core,
        vulkan11,
        vulkan12,
        vulkan13,
        ..floor::Features::default()
    };
    let mut granted = Vec::new();
    for &feature in asked {
        let field = floor::consumer_feature(feature).field;
        if *field(&mut reported) == vk::TRUE && !granted.contains(&feature) {
            *field(&mut enabled) = vk::TRUE;
            granted.push(feature);
        }
    }
    (enabled, granted)
}

/// The memory types the floor chooses on a new device, the completion thread's semaphores, set 1's
/// arrays (with set 2's layout where `planes`, and set 3's where `inputs`) and the pipeline
/// layouts: the one of every pipeline, whose one push range is `window` bytes and whose set 0
/// holds `buffers` bindings of a kernel's buffers (`crate::arrays::buffer_bindings`); where the
/// device holds set 2's layout, the same sets and push range with set 2 after them, of the
/// pipelines whose functions read a second plane ([`Core::planes_layout`]); and where `inputs`,
/// the same with sets 2 and 3 after them, of the pipelines whose fragment function reads an input
/// attachment ([`Core::inputs_layout`]).
///
/// # Safety
///
/// `device` was made with `capabilities.features`, and its `maxPushConstantsSize` is at least
/// `window`.
unsafe fn objects(
    device: &ash::Device,
    capabilities: &floor::Capabilities,
    counters: &Counters,
    (window, buffers, planes, inputs, fetch_elements): (u32, u32, bool, bool, u32),
) -> Result<(floor::MemoryTypes, Done, Arrays, Layouts), Error> {
    // SAFETY: the caller's contract.
    let memory_types =
        unsafe { floor::memory_types(device, capabilities) }.map_err(Error::BelowFloor)?;
    // SAFETY: the device is live.
    let made = unsafe { Done::new(device) }.and_then(|mut done| {
        // SAFETY: the device is live, with the floor's features.
        let args = (buffers, planes, inputs, fetch_elements);
        let arrays = match unsafe { Arrays::new(device, counters, args) } {
            Ok(arrays) => arrays,
            Err(error) => {
                // SAFETY: the completion objects are unused.
                unsafe { done.destroy(device) };
                return Err(error);
            }
        };
        let push = [vk::PushConstantRange {
            stage_flags: PUSH_STAGES,
            offset: 0,
            size: window,
        }];
        let layout_of = |sets: &[vk::DescriptorSetLayout]| {
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(sets)
                .push_constant_ranges(&push);
            // SAFETY: the device is live, it holds `window` bytes of push constants (the caller's
            // contract), the floor holds set 1's update-after-bind descriptors in one stage, the
            // device's limits hold set 2's beside them where it has set 2's layout, and Vulkan's
            // least limits set 3's four input attachments and its four sets.
            unsafe { device.create_pipeline_layout(&info, None) }
        };
        // Each layout of the sets each takes, the second and third where the device holds their
        // sets; each made is destroyed where a later one fails.
        let sets: [Option<Vec<vk::DescriptorSetLayout>>; 3] = [
            Some(arrays.set_layouts().to_vec()),
            arrays.planes_set_layouts().map(|sets| sets.to_vec()),
            arrays.inputs_set_layouts().map(|sets| sets.to_vec()),
        ];
        let mut made: Vec<Option<vk::PipelineLayout>> = Vec::new();
        let mut failed = None;
        for sets in &sets {
            match sets.as_deref().map(layout_of).transpose() {
                Ok(layout) => made.push(layout),
                Err(result) => {
                    failed = Some(result);
                    break;
                }
            }
        }
        let layouts = match failed {
            None => Ok((
                made[0].expect("the layout of every pipeline"),
                made[1],
                made[2],
            )),
            Some(result) => {
                for layout in made.into_iter().flatten() {
                    // SAFETY: the layout is unused.
                    unsafe { device.destroy_pipeline_layout(layout, None) };
                }
                Err(result)
            }
        };
        match layouts {
            Ok(layouts) => Ok((done, arrays, layouts)),
            Err(result) => {
                // SAFETY: the completion objects and set 1 are unused.
                unsafe {
                    arrays.destroy(device, counters);
                    done.destroy(device);
                }
                Err(Error::Vulkan {
                    call: "vkCreatePipelineLayout",
                    result,
                })
            }
        }
    });
    let (done, arrays, layouts) = made?;
    Ok((memory_types, done, arrays, layouts))
}

/// The device's pipeline layouts ([`objects`]): the one of every pipeline, the one of the
/// pipelines whose functions read a second plane, where the device holds set 2's layout, and the
/// one of the pipelines whose fragment function reads an input attachment, where it holds set 3's.
type Layouts = (
    vk::PipelineLayout,
    Option<vk::PipelineLayout>,
    Option<vk::PipelineLayout>,
);

/// The device's limits a dispatch or a render encoder's state is checked against.
pub(crate) struct EncoderLimits {
    /// `maxComputeWorkGroupCount`.
    pub(crate) max_group_count: [u32; 3],
    /// `maxComputeSharedMemorySize`.
    pub(crate) max_shared_memory: u32,
    /// `maxViewportDimensions`.
    pub(crate) max_viewport: [u32; 2],
    /// `viewportBoundsRange`.
    pub(crate) viewport_bounds: [f32; 2],
    /// `maxFramebufferLayers`: the most layers a render pass renders (`renderTargetArrayLength`).
    pub(crate) max_framebuffer_layers: u32,
    /// The most bytes a dispatch's slots of the private arena take (`crate::arena::budget`).
    pub(crate) arena_budget: u64,
    /// `maxFramebufferWidth` and `maxFramebufferHeight`: the largest area of a render pass with
    /// no attachment, whose area is its `renderTargetWidth` and `renderTargetHeight` alone.
    pub(crate) max_framebuffer: [u32; 2],
    /// `maxVertexInputBindingStride`: the largest stride a draw binds a fixed-function vertex
    /// buffer at.
    pub(crate) max_vertex_stride: u32,
}

impl Core {
    /// The home layout of an image whose use's own layout is `wanted`: the general layout where
    /// device creation enabled unified image layouts ([`unified_layouts`](Self::unified_layouts)),
    /// in which every use of the image is as fast as in its own (Vulkan's `unifiedImageLayouts`);
    /// `wanted` elsewhere. The attachment feedback layout and the present layout are kept on both:
    /// a read through the loop moves the image to the feedback layout (the general layout in its
    /// place would take `VkAttachmentFeedbackLoopInfoEXT` on the rendering, which the runtime does
    /// not chain), and a drawable is presented from the present layout.
    pub(crate) fn home(&self, wanted: vk::ImageLayout) -> vk::ImageLayout {
        let kept = [
            vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
            vk::ImageLayout::PRESENT_SRC_KHR,
        ];
        match self.unified_layouts && !kept.contains(&wanted) {
            true => vk::ImageLayout::GENERAL,
            false => wanted,
        }
    }

    /// The layout of a pipeline that reads set 3 where `inputs` ([`Core::inputs_layout`], which a
    /// pipeline that reads it is made only beside: `crate::pipeline::reads_input_attachments`),
    /// else of one that reads set 2 where `planes` ([`Core::planes_layout`], likewise:
    /// `crate::pipeline::reads_second_planes`), else the one layout of every pipeline.
    pub(crate) fn pipeline_layout(&self, (planes, inputs): (bool, bool)) -> vk::PipelineLayout {
        match (inputs, self.inputs_layout, planes, self.planes_layout) {
            (true, Some(layout), _, _) | (_, _, true, Some(layout)) => layout,
            _ => self.layout,
        }
    }

    /// A digest of what the device enabled: its extensions, the consumer's features and the
    /// translator's profile of the device (its features, properties and limits). Two devices of
    /// one physical device opened with the same [`DeviceOptions`] have one; the stage keys and a
    /// helper's device check it (`crate::stage`).
    pub(crate) fn enables(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        for name in &self.extensions {
            h.update(name.as_bytes_with_nul());
        }
        for feature in &self.consumer_features {
            h.update(format!("{feature:?};"));
        }
        h.update(self.translator.profile().fingerprint());
        h.finalize().into()
    }

    /// The most bytes a dispatch's slots of the private arena take: the device's
    /// ([`EncoderLimits::arena_budget`]), or in a device test the one the test set.
    pub(crate) fn arena_budget(&self) -> u64 {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let set = self.arena_budget.load(Ordering::Relaxed);
            if set != 0 {
                return set;
            }
        }
        self.limits.arena_budget
    }

    /// The gauges of the device's stage entries ([`Gauges::stage_entries`] and
    /// [`Gauges::stage_entry_bytes`]), read after a creation moved them.
    ///
    /// [`Gauges::stage_entries`]: crate::Gauges::stage_entries
    /// [`Gauges::stage_entry_bytes`]: crate::Gauges::stage_entry_bytes
    pub(crate) fn note_entries(&self) {
        let (entries, decodes, bytes) = self.entries.held();
        self.counters.set(Gauge::StageEntries, entries + decodes);
        self.counters.set(Gauge::StageEntryBytes, bytes);
    }

    /// What the device makes of an image of `query`'s format, type, tiling, usage, flags and
    /// listed formats, `None` where it makes none: the answer the device keeps
    /// (`crate::facts`), asked once.
    pub(crate) fn image_format_properties(
        &self,
        query: &crate::facts::ImageQuery,
    ) -> crate::facts::Answer {
        self.kept_image_format(&self.facts, Some(&self.counters), query)
    }

    /// [`image_format_properties`](Self::image_format_properties)'s answer from `facts`, whose
    /// new entries count in `counters` where it is given: the device's maps, or, for a comparison
    /// the device tests make, maps of their own.
    pub(crate) fn kept_image_format(
        &self,
        facts: &crate::facts::Facts,
        counters: Option<&Counters>,
        query: &crate::facts::ImageQuery,
    ) -> crate::facts::Answer {
        // The device tests' stand-in for a device that refuses an image of extended usage the
        // colour attachment usage its own format lacks (`extended_attachment_refused`), asked
        // before the kept answers so that it holds whatever they kept.
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (self.extended_attachment_refused).load(std::sync::atomic::Ordering::Relaxed)
            && query.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE)
            && query.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            && !(self.format_features(query.format).1)
                .contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT)
        {
            return None;
        }
        // And for one that refuses an `R8_UNORM` image the feedback loop usage
        // (`plane_loop_refused`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (self.plane_loop_refused).load(std::sync::atomic::Ordering::Relaxed)
            && query.format == vk::Format::R8_UNORM
            && (query.usage).contains(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT)
        {
            return None;
        }
        facts.query(query, counters, || {
            // The device tests count the queries a device's own maps ask of it.
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            if counters.is_some() {
                (self.image_format_asks).fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            query.ask(self.instance.vk(), self.physical)
        })
    }

    /// The device's features for `format`: its linear tiling's, then its optimal tiling's.
    pub(crate) fn format_features(
        &self,
        format: vk::Format,
    ) -> (vk::FormatFeatureFlags2, vk::FormatFeatureFlags2) {
        let mut three = vk::FormatProperties3::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut three);
        // SAFETY: the physical device is the instance's, which is Vulkan 1.3.
        unsafe {
            (self.instance.vk()).get_physical_device_format_properties2(
                self.physical,
                format,
                &mut properties,
            )
        };
        let linear = three.linear_tiling_features;
        // The device tests' stand-in for a device whose linear tiling of the 32-bit integer
        // formats lacks the image atomic (`linear_atomics_dropped`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let linear = match (self.linear_atomics_dropped).load(std::sync::atomic::Ordering::Relaxed)
            && matches!(format, vk::Format::R32_UINT | vk::Format::R32_SINT)
        {
            true => linear & !vk::FormatFeatureFlags2::STORAGE_IMAGE_ATOMIC,
            false => linear,
        };
        // And for one whose linear tiling renders no format (`linear_attachments_dropped`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let linear =
            match (self.linear_attachments_dropped).load(std::sync::atomic::Ordering::Relaxed) {
                true => {
                    linear
                        & !(vk::FormatFeatureFlags2::COLOR_ATTACHMENT
                            | vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND)
                }
                false => linear,
            };
        (linear, three.optimal_tiling_features)
    }

    pub(crate) fn memory_type(&self, class: MemoryClass) -> u32 {
        match class {
            MemoryClass::Private => self.memory_types.private,
            MemoryClass::Shared => self.memory_types.shared,
        }
    }

    /// The error an allocation of `class` in its own type is to fail with, before the driver is
    /// called: the device tests' stand-in for a full device, which only they set. A Private one
    /// fails out of device memory while [`fail_private`](Self::fail_private) counts, a Shared one
    /// out of host memory while [`fail_shared`](Self::fail_shared) does.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn fails_first(&self, class: MemoryClass) -> Option<Error> {
        let fail = |left: u32| left.checked_sub(1);
        let ordering = Ordering::Relaxed;
        let (left, result) = match class {
            MemoryClass::Private => (&self.fail_private, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            MemoryClass::Shared => (&self.fail_shared, vk::Result::ERROR_OUT_OF_HOST_MEMORY),
        };
        let failed = left.try_update(ordering, ordering, fail).is_ok();
        failed.then_some(Error::Vulkan {
            call: "vkAllocateMemory",
            result,
        })
    }

    /// The count of live allocations [`memory::allocate_spilling`] holds the device to: its
    /// `maxMemoryAllocationCount`, or the device tests' lower cap where they set one
    /// ([`allocation_cap`](Self::allocation_cap)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn spill_max_allocations(&self) -> u32 {
        match self.allocation_cap.load(Ordering::Relaxed) {
            0 => self.max_allocations,
            cap => cap.min(self.max_allocations),
        }
    }

    /// Whether Vulkan's device type is integrated or CPU ([`Device::has_unified_memory`]): then a
    /// Managed buffer is its Shared range, with no device copy, and a Shared heap's texture lies in
    /// its heap; else every Managed buffer keeps one, and a Shared heap's texture is an image of
    /// its own ([`Device::new_heap_texture`]).
    pub(crate) fn unified_memory(&self) -> bool {
        self.unified_memory
    }

    /// A block of `class` for `len` bytes ([`Pool::take`]).
    ///
    /// Err: what [`Pool::take`] returns; [`Limit::BlockLen`](crate::Limit::BlockLen) past the
    /// device's longest allocation or buffer.
    pub(crate) fn take_memory(
        &self,
        class: MemoryClass,
        len: u64,
        site: Site,
    ) -> Result<Memory, Error> {
        self.pool.take(self, class, len, self.max_block_len, site)
    }

    /// Quiesced or torn down.
    pub(crate) fn closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Waits for the device to go idle. A lost device does so at once.
    ///
    /// `vkDeviceWaitIdle` fails with `VK_ERROR_DEVICE_LOST`, after which nothing is pending, or for
    /// want of memory or with `VK_ERROR_UNKNOWN`, which say nothing of what is pending: the wait is
    /// then made again ([`complete::wait_through`]) until it succeeds or the device is lost. A
    /// lasting out-of-memory result on a live device so waits, and nothing the device may still
    /// use is destroyed after it.
    pub(crate) fn wait_idle(&self) {
        complete::wait_through(self, || {
            // `vkDeviceWaitIdle` needs every queue of the device externally synchronized.
            let _queue = lock(&self.queue);
            // SAFETY: the device's one queue is held.
            unsafe { self.device.device_wait_idle() }
        });
    }
}

/// No Metal counterpart: a device's Vulkan handles ([`Device::raw`]).
#[non_exhaustive]
pub struct RawDevice<'a> {
    /// The instance's function table.
    pub instance: &'a ash::Instance,
    /// The physical device.
    pub physical_device: vk::PhysicalDevice,
    /// The device's function table.
    pub device: &'a ash::Device,
    /// The family of the device's one queue, which the runtime submits on and the consumer
    /// presents on.
    pub queue_family_index: u32,
}

impl Drop for Shared {
    fn drop(&mut self) {
        // The last handle is gone, and the teardown starts.
        self.core.counters.fall(Gauge::HandlesOut);
        let threads = self.take_threads();
        let teardown = move |core: &Arc<Core>| {
            // Every thread is joined before anything it can reach goes: those this stop waits
            // for, and those a late quiesce left running.
            let (_, left) = halt(core, threads, None, false);
            join(core, left);
            // The blocks the consumer still holds handles of go back to the pool once the threads
            // have stopped and the consumer's unmap hook has returned for each allocation
            // (`halt`), for the core to free; a handle dropped later finds its claim empty. No
            // buffer of them is left: the consumer's each hold a handle of the device, and the
            // command buffers that kept one have retired.
            let claims: Vec<Weak<Claim>> = lock(&core.claims).drain().map(|(_, c)| c).collect();
            let blocks: Vec<Arc<memory::Block>> = (claims.iter())
                .filter_map(Weak::upgrade)
                .filter_map(|claim| claim.take())
                .collect();
            drop(blocks);
            // The map's kernels hold the core: a kernel no state holds goes now, its modules and
            // pipelines freed with the core.
            core.kernels.clear(&core.counters);
            // The kept answers of texture plans go with it.
            core.facts.clear(&core.counters);
            // So do the render pass objects it keeps.
            core.render_passes.clear();
            // So do the templates of reset commands, whose blocks hold it.
            if let Some(indirect) = &core.indirect {
                indirect.clear(core);
            }
        };
        if matches!(role(&self.core), Role::Complete | Role::Submit) {
            // A handler or listener dropped the last handle: the reaper tears down, once the
            // handler returns and its thread can end.
            self.core.reaper.give(Job::Teardown(Box::new(teardown)));
        } else {
            teardown(&self.core);
        }
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        self.wait_idle();
        // The stage entries go with the core.
        self.counters.set(Gauge::StageEntries, 0);
        self.counters.set(Gauge::StageEntryBytes, 0);
        // The runtime's threads have ended: the core is dropped only once none holds it, and with
        // it every command buffer and upload, each of which held what it used. The teardown ran
        // the consumer's unmap hook, so freeing runs none.
        self.recorders.destroy_all(&self.device);
        // The reaper has ended; what it was given since is freed here (a texture's place among
        // it, which may give a texture block back to the pool), and then the pools of the queues
        // still alive.
        self.reaper.drain(self);
        // SAFETY: the caches are the device's, and no creation runs: every handle is gone.
        unsafe { self.caches.close(&self.device, &self.counters) };
        // The store's removal thread, the one thread no stop ends, is waited for here, so every
        // gauge, `Gauges::threads` among them, reads zero once the core is gone.
        self.caches.join_removal();
        for region in self.work.take_regions() {
            self.counters
                .fall_by(Gauge::StagingBytes, crate::staging::REGION_LEN);
            // SAFETY: every upload that copied through it retired, and no call reads it.
            unsafe { region.free(self) };
        }
        // The idle preprocess regions of executions that retired after the teardown's.
        if let Some(indirect) = &self.indirect {
            indirect.clear(self);
        }
        memory::free_all(self);
        #[cfg(unix)]
        self.imports.destroy(&self.device);
        self.stamps.destroy(&self.device, &self.counters);
        self.occlusion.destroy(&self.device, &self.counters);
        self.buffer_sets.destroy(&self.device, &self.counters);
        self.input_sets.destroy(&self.device, &self.counters);
        // SAFETY: the device is idle, and nothing records any more.
        unsafe { self.own.destroy(self) };
        // SAFETY: the device is idle; nothing reads the ring.
        let ring_blocks = unsafe { self.ring.destroy(&self.device) };
        let filler = self.filler.take();
        // SAFETY: the device is idle, and nothing made from it is left but these objects.
        let zero_source = unsafe {
            self.device.destroy_pipeline_layout(self.layout, None);
            for layout in [self.planes_layout, self.inputs_layout]
                .into_iter()
                .flatten()
            {
                self.device.destroy_pipeline_layout(layout, None);
            }
            self.arrays.destroy(&self.device, &self.counters);
            self.done.destroy(&self.device);
            let zero_source = filler.is_some_and(|mut filler| filler.destroy(&self.device));
            self.device.destroy_device(None);
            zero_source
        };
        // The ring's and the zero source's gauges fall last, once the `VkDevice` is destroyed:
        // where the block-maker thread made them, every gauge reads zero only when the teardown
        // has made its last Vulkan call, so a consumer whose last handle dropped in a handler can
        // wait for that before it exits.
        for _ in 0..ring_blocks + usize::from(zero_source) {
            self.counters.fall(Gauge::Blocks);
        }
        self.counters.fall_by(Gauge::RingBlocks, ring_blocks as u64);
    }
}

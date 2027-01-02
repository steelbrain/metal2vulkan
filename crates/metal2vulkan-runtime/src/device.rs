//! The device: one `VkDevice` for every command queue, every guest process and the compositor;
//! its queue, its memory blocks, its threads, quiesce and teardown.

use crate::arrays::Arrays;
use crate::block::{Block, Claim};
use crate::bound::Size;
use crate::cache::{self, Caches};
use crate::cache_folder::CacheDirUnused;
use crate::cache_thread::{self, CacheThread};
use crate::command::DeviceLoss;
use crate::complete::{self, Done};
use crate::counters::{Counters, Gauge, Metric, Site};
use crate::error::{Error, Refusal, ReplayGap};
use crate::export::Exports;
use crate::extension::{self, ConsumerFeature, DeviceExtension};
use crate::fault::{LossMetBy, LossTiming, RecentCommandBuffer};
use crate::floor::{self, DriverBug, IndirectCommandForm, Queried};
use crate::hazard::{HeapIds, Ids};
use crate::import::Imports;
use crate::indirect::Form;
use crate::instance::{Instance, PhysicalDevice};
use crate::kept::AddressHasher;
use crate::kernel_map::KernelMap;
use crate::made::Made;
use crate::memory::{self, BlockId, BlockMappings, Holds, Memory, MemoryClass, Pool};
use crate::own_buffer::OwnBuffer;
use crate::pass::ResolveModes;
use crate::pipeline::{PUSH_STAGES, VOTE_BYTES};
use crate::places::{Fits, Places};
use crate::positions::SamplePosition;
use crate::program::Program;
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
use metal2vulkan::metal::{ArgumentBuffersTier, ReadWriteTextureTier, TriangleFillMode};
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{c_char, CString};
use std::hash::BuildHasherDefault;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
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
/// The runtime runs six threads: the block-maker, which makes the pool's allocations ahead of need
/// and the runtime's fixed-size internals (the zero source and the parameter ring's blocks) off
/// every caller's thread, and frees device memory; the submit thread, which
/// runs every scheduled handler; the completion thread, which runs every completed handler and
/// listener; the host thread, which runs them in its place, one round at a time with it, where a
/// change the host makes comes while the completion thread waits on the GPU
/// (`crate::complete`); the reaper, which frees the command pools the others give up, one at a
/// time, so no driver free runs on the completion thread; and the cache thread, which does the
/// reads and writes of [`DeviceOptions::pipeline_cache_dir`] that no pipeline's make waits for. A
/// make of a render state's pipelines on a device without the attachment feedback loop starts one
/// more, which lives only for that make
/// ([`RenderPipelineState::finish_pipeline`](crate::RenderPipelineState::finish_pipeline)). The
/// device is torn down when the last handle is dropped: the submit thread submits what is ready and ends what it holds with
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
/// no handle. A program's handles ([`Device::for_program`]) share one of their own.
struct Shared {
    core: Arc<Core>,
    /// Whose objects are made through the handles (`crate::program`).
    program: Arc<Program>,
    /// The device a program's handles keep, with its threads: none of the device's own.
    of: Option<Device>,
    threads: Mutex<Threads>,
    /// The runtime's own ([`Device::aside`]), whose end is not the device's.
    aside: bool,
}

/// The runtime's threads, each until it is stopped.
#[derive(Default)]
struct Threads {
    blocks: Option<Runner>,
    submit: Option<Runner>,
    complete: Option<Runner>,
    host: Option<Runner>,
    reaper: Option<Runner>,
    cache: Option<Runner>,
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
    /// The submit thread: it runs the consumer's submitted handlers.
    Submit,
    /// The completion thread: it runs the consumer's other handlers and its listeners.
    Complete,
    /// The host thread: it runs them while the completion thread waits on the GPU or is inside one
    /// that stays.
    Host,
    /// A thread started for a handler that may stay ([`stand_by`]).
    Standby,
    Reaper,
    Cache,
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
            torn = match wait_until(&self.changed, torn, deadline) {
                Some(torn) => torn,
                None => return false,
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

impl Role {
    /// Whether the thread is one of the completion side's (`crate::complete`), which run the
    /// consumer's scheduled and completed handlers and its listeners: none of them ends before each
    /// has returned from its own.
    fn completes(self) -> bool {
        matches!(self, Role::Complete | Role::Host | Role::Standby)
    }
}

/// Whether this thread is one of `core`'s completion side, which run its handlers and its listeners.
pub(crate) fn on_completion_thread(core: &Arc<Core>) -> bool {
    role(core).completes()
}

/// Whether this thread is `core`'s submit thread: for a call the consumer makes, whether it is in a
/// submitted handler of the device's, where nothing the call waits for could come.
pub(crate) fn on_submit_thread(core: &Core) -> bool {
    role(core) == Role::Submit
}

/// Whether this thread runs the handlers or listeners of any device.
fn runs_handlers() -> bool {
    let role = SERVES.get().1;
    role == Role::Submit || role.completes()
}

/// The role of this thread for `core`.
fn role(core: &Core) -> Role {
    let (serves, role) = SERVES.get();
    if serves == std::ptr::from_ref(core) as usize {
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
    /// seconds on GTX 10-series cards under NVIDIA's Windows drivers 581 and 582
    /// (docs/runtime/PRESENTING.md); the device tests
    /// `every_device_is_made_with_one_queue_however_many_its_family_offers` and
    /// `every_device_gets_one_queue_and_presents_and_submits_on_it` hold it.
    pub(crate) queue: Mutex<vk::Queue>,
    pub(crate) memory_types: floor::MemoryTypes,
    /// The Private type before [`floor::host_private`], which the same type is where that changed
    /// nothing: the blocks captured by a build before [`host_mapped`] lie in it
    /// ([`BlockCaptureInfo::host_mapped`](crate::BlockCaptureInfo::host_mapped)).
    ///
    /// [`host_mapped`]: crate::BlockCaptureInfo::host_mapped
    pub(crate) unmapped_private: u32,
    /// The memory type of the Private blocks taken for buffers alone, where a driver compresses
    /// memory of the Private type under one of a buffer and a linear image over it and not under
    /// the other ([`floor::uncompressed`]); `None` where they are Private memory as any other.
    pub(crate) buffer_memory: Option<u32>,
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
    /// The completion side's threads beside its two, each until one after it starts or the teardown
    /// joins it ([`stand_by`]).
    standbys: Mutex<Vec<Runner>>,
    /// The threads that took the submit thread's place, each until one after it starts or the
    /// teardown joins it ([`take_over`]).
    successors: Mutex<Vec<Runner>>,
    pub(crate) counters: Counters,
    /// What the device's timestamps count.
    pub(crate) ticks: Ticks,
    /// The clock calibration extension's commands, which read the GPU's clock with the host's,
    /// where the floor chose one (`floor::CALIBRATED_TIMESTAMP_EXTENSIONS`); none on a device
    /// without clock calibration, which pairs the clocks at completions (`times::Calibration`).
    pub(crate) calibrated: Option<crate::times::CalibratedTimestamps>,
    /// What the floor's check answered of the device, and what device creation enabled: each path
    /// that a query chooses reads its answer here, and a driver-bug row's through
    /// [`has_bug`](Self::has_bug).
    pub(crate) capabilities: floor::Capabilities,
    /// `VK_EXT_attachment_feedback_loop_dynamic_state`'s command, where device creation enabled the
    /// attachment feedback loop (`floor::Capabilities::feedback_loop`): each draw sets the loop's
    /// enable through it where it changes (`crate::command::Building::loop_needed`).
    pub(crate) loop_enable: Option<ash::ext::attachment_feedback_loop_dynamic_state::Device>,
    /// Without the loop, every pass renders through a render pass object (`crate::render_pass`):
    /// the render pass objects the device keeps.
    pub(crate) render_passes: crate::render_pass::RenderPasses,
    /// Device creation enabled `bufferDeviceAddressCaptureReplay`
    /// (`floor::Capabilities::buffer_device_address_capture_replay`): every allocation of the pool
    /// and its buffer are made with the capture-replay flags and keep their opaque capture
    /// addresses, so a block's capture (`Block::capture_info`) can be taken again at its device
    /// address on a later device (`Device::take_block_replayed`). Else why it did not.
    pub(crate) capture_replay: Result<(), ReplayGap>,
    /// The identity of the device's captures ([`Device::replay_identity`]).
    pub(crate) replay_identity: Vec<u8>,
    /// `VK_EXT_device_fault`'s command, where device creation enabled it (where the device lists
    /// it): a lost device's fault report, read once, at its first loss (`crate::fault`).
    pub(crate) fault: Option<ash::ext::device_fault::Device>,
    /// `VK_EXT_mesh_shader`'s draw commands, where device creation enabled it with its stages
    /// (`floor::MESH_EXTENSIONS`): a mesh render pipeline state's draws record them.
    pub(crate) mesh: Option<ash::ext::mesh_shader::Device>,
    /// `vkCmdSetPrimitiveRestartIndexEXT`, where device creation enabled the extension
    /// (`floor::Capabilities::primitive_restart_index`).
    pub(crate) restart_index: Option<crate::restart::SetRestartIndex>,
    /// How the device runs indirect command buffers' commands, with their limits and caches
    /// (`floor::Capabilities::indirect_commands`); an indirect command buffer is refused without
    /// one.
    pub(crate) indirect: Option<crate::indirect::Indirect>,
    /// What [`Device::render_area_granularity`] answers, asked once at the device's making.
    pub(crate) render_area_granularity: Option<[u32; 2]>,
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
    /// The device's `nonCoherentAtomSize`, "the size and alignment in bytes that bounds concurrent
    /// access to host-mapped device memory": the least alignment of a heap texture, so that no
    /// texture starts in a line of memory another resource of the heap has bytes in.
    pub(crate) atom: u64,
    /// The device tests' stand-ins.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) stands: crate::tests::stands::Stands,
    /// The private arena's last block (`crate::arena`).
    pub(crate) arena: crate::arena::Last,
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
    /// What the imports of host memory wait for before their pages go back to the consumer.
    pub(crate) settle: crate::settle::Settle,
    /// The turns the queue's submissions take on the GPU, under a driver-bug row.
    pub(crate) turns: crate::turns::Turns,
    /// What the device exports ([`Device::new_exported_block`]).
    pub(crate) exports: Exports,
    /// The blocks the consumer holds handles of, by number ([`Block`]): each claim goes once its
    /// last handle drops, or at teardown.
    pub(crate) claims: Mutex<HashMap<BlockId, Weak<Claim>, BuildHasherDefault<AddressHasher>>>,
    /// The same blocks by their device addresses, for the consumer's readers
    /// ([`Device::block_addresses`]).
    pub(crate) addresses: Arc<crate::addresses::Table>,
    /// The blocks textures are placed in.
    pub(crate) places: Places,
    /// The zero source, once the block-maker thread made it ([`crate::fill::zeros`]).
    pub(crate) zero_source: Made<OwnBuffer>,
    pub(crate) recorders: Recorders,
    pub(crate) work: Work,
    /// What the last `getBytes` of an image read, and ahead of the program (`crate::rows_ahead`):
    /// none before the first, once the device was quiet, and while a call has it.
    pub(crate) rows_ahead: Mutex<Option<crate::rows_ahead::RowsAhead>>,
    pub(crate) done: Done,
    pub(crate) reaper: Reaper,
    pub(crate) cache_thread: CacheThread,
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
    /// The pipeline layout of every pipeline but those named below: set 0 (empty, or, on a device
    /// whose kernels bind their buffers, a kernel's every slot), set 1, and the push window over
    /// every stage, the translator's `DeviceProfile::push_window` bytes.
    pub(crate) layout: vk::PipelineLayout,
    /// The pipeline layout of every pipeline whose functions read a second plane (set 2,
    /// `pipeline::SECOND_PLANE_SET` in the translator, of a texture of a format Metal holds in
    /// two planes): [`layout`](Self::layout)'s sets and push range with set 2 after them, so a
    /// set or push recorded with either layout serves a pipeline of the other, set 2 aside.
    /// `None` where the device holds no set 2 layout (`Arrays`), which makes no such texture.
    pub(crate) planes_layout: Option<vk::PipelineLayout>,
    /// The pipeline layouts of the kernels' pipelines ([`kernel_layout`](Self::kernel_layout)).
    kernel_layouts: KernelLayouts,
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
    /// The textures over buffers placed in heaps that take copies, by the heap's block.
    pub(crate) copied_by_block: crate::over::ByBlock,
    /// The device's compute limits.
    pub(crate) limits: EncoderLimits,
    /// A kernel the runtime lowers reads its constant-space arguments through uniform buffers of
    /// set 0 (`LoweringInputs::uniform_constant_buffers`): the translator's profile binds them so
    /// (`DeviceProfile::binds_constant_buffers`) and set 1 holds them beside set 0's storage
    /// buffers ([`Capabilities::constant_views`](crate::floor::Capabilities::constant_views)).
    pub(crate) constant_views: bool,
    /// The alignments and limits of set 0's descriptors and `set_bytes` copies, once for every
    /// dispatch.
    pub(crate) bases: crate::encoder::Bases,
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
    /// The lowered kernels on disk, and the pipeline cache every pipeline is made through, in parts.
    pub(crate) caches: Caches,
    /// What every creation of a pipeline waits for.
    pub(crate) first_compile: crate::first_compile::First,
    /// [`DeviceOptions::stage_memory_ceiling`], kept with a memory breach and compared at a make.
    pub(crate) stage_memory_ceiling: u64,
    /// [`DeviceOptions::host_memory_limit`], which each allocation that holds host memory is
    /// compared with ([`memory::allocate_spilling`]); the most a `u64` holds where it is `None`.
    pub(crate) host_memory_limit: u64,
    /// This device life's id, kept with a time or an ended breach and compared at a make
    /// (`crate::stage::life`).
    pub(crate) stage_life: u64,
    /// The data of the last fills of heavy kernels whose entry the cache directory did not take.
    pub(crate) unwritten: crate::stage::Unwritten,
    /// The pipelines whose entry the driver answered compile-required for (`crate::stage`).
    pub(crate) unloaded: crate::stage::Unloaded,
    /// The compiled kernels by content, which every compute pipeline state of a content shares.
    pub(crate) kernels: KernelMap,
    /// The runtime's own kernels made so far (`crate::own`).
    pub(crate) own: crate::own::OwnKernels,
    /// The counts of what is made through the device's own handles, and the programs that count it
    /// too (`crate::program`).
    pub(crate) everyone: Arc<Program>,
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
    /// content's record of its lowerings and its pipeline cache in, made for this user alone where
    /// it is missing, and closed to other users where it is this user's (one others can put files
    /// in is not used, [`Device::cache_dir_unused`]), so a later device on it, in this process or
    /// another, takes them in place of lowering and compiling again
    /// ([`Metrics::translations_loaded`]). The lowerings take at most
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
    /// cache's size at least doubled, once it has been quiet for 10 s where the file lacks a
    /// second of compile time or more, and at the device's drop where the cache changed. A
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
    /// pool's Shared allocations and for Private memory, a block's allocation or a texture's own,
    /// where the device's memory is the host's ([`Device::has_unified_memory`]) or where it
    /// spilled out of the Private memory type
    /// ([`Gauges::host_bytes`](crate::Gauges::host_bytes)). It is a contract value the consumer
    /// computes from the memory it gives the program; the runtime takes no other path by it, on
    /// any device. An allocation that would take those bytes past it is refused before the
    /// driver is called ([`Limit::HostMemory`](crate::Limit::HostMemory)), where it still would
    /// once the pool has freed its idle allocations whose work completed; an allocation the
    /// block-maker thread makes ahead of need that it refuses is not made, and is made once the
    /// bytes fall. The staging of copies between textures and the CPU, the parameter ring's
    /// blocks, imported and exported memory, a memoryless texture's lazily allocated memory and,
    /// on a device without unified memory, Private memory in the Private type count against no
    /// limit.
    /// `None`, the default, is no limit. Metal's nearest counterpart is
    /// `recommendedMaxWorkingSetSize`, which this does not implement.
    pub host_memory_limit: Option<u64>,
    /// For the device tests: what the block-maker thread does with the internals asked of it,
    /// from its first work on.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) maker: memory::MakerTest,
    /// For the device tests: the idle clock is held from the pool's making on, until the test's own
    /// hold of it ([`memory::Pool::hold_idle_clock`]) drops, or for the device's life. For a test
    /// that counts what the pool made or freed: however late its thread runs, the quiet time
    /// ([`memory::QUIET_NANOS`]) does not pass before it looks.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) idle_clock_held: bool,
    /// For the device tests: bytes added to the device address each allocation of the pool reads
    /// (`vkGetBufferDeviceAddress`), as a device that places its memory there would answer; 0
    /// for the device's own answer.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) placed_past: u64,
    /// For the device tests: Private memory in the type a build before
    /// [`floor::host_private`] took, whose captures a later build is to take again.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) unmapped_private: bool,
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
    /// [`Device::has_unified_memory`] answers false, so Private memory takes no host charge; where
    /// false, Vulkan's device type decides them. The Vulkan device, its memory types and every other answer are the same.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) two_copies: bool,
    /// For the device tests: the view of a device that lists none of these extensions. The
    /// floor's check decides as on such a device (`floor::Queried`), so device creation
    /// enables none of them and every answer that reads them is that device's: without the
    /// floor's calibration extensions (`floor::CALIBRATED_TIMESTAMP_EXTENSIONS`) the completion
    /// thread pairs the clocks at completions, without `VK_EXT_shader_stencil_export` a
    /// `[[stencil]]` output goes through a colour (`crate::stencil_values`),
    /// and without any of the attachment feedback loop's
    /// (`floor::ATTACHMENT_READ_EXTENSIONS`) the device has neither the loop nor a tile image's
    /// colour read, renders every pass through a render pass object, and orders an input
    /// attachment read within a draw where it lists the raster-order extension and reports its
    /// colour feature (`floor::Capabilities::raster_order`). Empty, the floor's query decides.
    /// The Vulkan device and every other answer are the same.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) without: &'static [&'static std::ffi::CStr],
    /// For the device tests: driver-bug rows that apply beside those of the device's driver, from
    /// the floor's check on, so what the check decides by a row and every read of one
    /// (`Core::has_bug`) are those of a driver with the bug.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) driver_bugs: &'static [DriverBug],
    /// For the device tests: driver-bug rows of the device's driver that do not apply, so the
    /// device takes the path a row keeps it from.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) lifted_bugs: &'static [DriverBug],
    /// For the device tests: the view of a device that reports its features otherwise, taking
    /// some away. The floor's check decides on them as this leaves them (`floor::Queried`),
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
    /// For the device tests: caps the colour attachments read as input attachments
    /// (`floor::Capabilities::in_place_colors`), as on a device whose limits take fewer than 8.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) in_place_colors_cap: Option<u32>,
    /// For the device tests: caps the commands of one multi-draw over an indirect command
    /// buffer's records (`floor::IndirectCommandForm::Draws`), so that an execution takes several.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) record_draws_cap: Option<u32>,
    /// For the device tests: caps `maxComputeWorkGroupCount` on each axis as an encoder reads it, so
    /// that a dispatch splits. The Vulkan device is the same.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) group_count_cap: Option<u32>,
}

/// Takes a lock. A panic while another thread held it leaves what it guards usable (a queue, the
/// pool's lists, the claims), so the lock is taken whatever that thread left behind.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Waits once on `changed` with `guard`'s lock let go, up to `deadline` where there is one: the
/// lock again, or `None` once the deadline has passed.
pub(crate) fn wait_until<'a, T>(
    changed: &Condvar,
    guard: MutexGuard<'a, T>,
    deadline: Option<Instant>,
) -> Option<MutexGuard<'a, T>> {
    let Some(deadline) = deadline else {
        return Some((changed.wait(guard)).unwrap_or_else(PoisonError::into_inner));
    };
    let left = deadline.checked_duration_since(Instant::now())?;
    let waited = (changed.wait_timeout(guard, left)).unwrap_or_else(PoisonError::into_inner);
    Some(waited.0)
}

/// Why a device whose driver has the bugs `bugs` enables no capture and replay
/// ([`Core::capture_replay`]): its driver-bug row, or, with none, that it does not report the
/// feature.
pub(crate) fn replay_gap(bugs: &[DriverBug]) -> ReplayGap {
    match bugs.contains(&DriverBug::CaptureReplay) {
        true => ReplayGap::DriverBug,
        false => ReplayGap::Feature,
    }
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
    /// ring's first block (2 MiB). A call that needs one while it is being made waits for that
    /// make, as does one that needs the ring's first block before it, counted in
    /// [`Metrics::maker_waits`](crate::Metrics::maker_waits); a call that needs the zero source
    /// before its make began, or either after a make that failed, makes it on its own thread. The
    /// first staging region (16 MiB) is made by the first
    /// copy between a texture and the CPU, on its thread, and a further one (16 MiB, at most three)
    /// by a copy that finds no room in those made. After that the thread makes a class's next
    /// allocation while the class holds no wholly free unit (16 MiB that no block holds), the
    /// device is in use, and the last one it made with as many units in use was not freed unused.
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
        let without = &[];
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let without = options.without;
        let mut queried = physical.query(without);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(view) = options.reported {
            view(&mut queried.features);
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let lifted = options.lifted_bugs;
            queried.driver_bugs.retain(|bug| !lifted.contains(bug));
            queried.driver_bugs.extend(options.driver_bugs);
        }
        let capabilities = floor::decide(&queried).map_err(Error::BelowFloor)?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let capabilities = match options.memory {
            Some(view) => {
                let mut capabilities = capabilities;
                view(&mut capabilities.memory);
                capabilities
            }
            None => capabilities,
        };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let capabilities = floor::Capabilities {
            in_place_colors: (capabilities.in_place_colors)
                .min(options.in_place_colors_cap.unwrap_or(u32::MAX)),
            ..capabilities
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
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(view) = options.queue_families {
            view(&mut queried.families);
        }
        answer(&mut queried.properties.limits);
        let queue_family = queried.families[family as usize];
        // One queue on every device, however many the family offers: the consumer presents on
        // the queue the runtime renders on.
        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        // SAFETY: as for the floor check.
        let (mut enabled_features, consumer_features) =
            unsafe { consumer_features(vk_instance, raw, &capabilities, &options.features) };
        // `sparseBinding` for imports of dma-bufs behind a sparse buffer
        // (`Device::import_dma_bufs`), only where the device's queries offer that: it changes no
        // other path, as only such an import makes a sparse buffer.
        // SAFETY: as for the floor check.
        let sparse = unsafe {
            crate::import::binds_dma_bufs(
                vk_instance,
                raw,
                queried.features.core.sparse_binding == vk::TRUE
                    && (queue_family.queue_flags).contains(vk::QueueFlags::SPARSE_BINDING),
                &capabilities.extensions,
                capabilities.buffer_device_address_capture_replay,
            )
        };
        enabled_features.core.sparse_binding |= vk::Bool32::from(sparse.is_some());
        // An optional extension's structure goes in only where the extension is enabled.
        let mut features = enabled_features.chain(|name| capabilities.extensions.contains(&name));
        // SAFETY: as for the floor check.
        let (extensions, mut links) = unsafe {
            extension::choose(
                vk_instance,
                raw,
                &queried.extensions,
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
        // The commands its threads record, where a test compares them (`crate::recorded_calls`).
        // SAFETY: as above.
        #[cfg(any(all(test, any(m2v_gpu, m2v_cpu_icd)), m2v_draws_checked))]
        let device = unsafe { crate::recorded_calls::recorded(vk_instance, device) };
        drop(links);
        let Queried {
            properties,
            vulkan11,
            vulkan12,
            vulkan13,
            ..
        } = &queried;
        let max_allocations = properties.limits.max_memory_allocation_count;
        let max_color_attachments = properties.limits.max_color_attachments;
        let granularity = properties.limits.buffer_image_granularity;
        let atom = properties.limits.non_coherent_atom_size;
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
        let inputs = match capabilities.feedback_loop {
            true => 0,
            false => capabilities.in_place_colors,
        };
        let fetch_elements =
            floor::fetch_elements(vulkan12, max_color_attachments, planes, buffers, inputs);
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
        let (memory_types, done, arrays, layouts) = match made {
            Ok(made) => made,
            Err(error) => {
                // SAFETY: nothing made from the device is left.
                unsafe { device.destroy_device(None) };
                return Err(error);
            }
        };

        let (layout, planes_layout, inputs_layout, kernel_layouts) = layouts;

        // SAFETY: the device was made with one queue of `family`.
        let queue = Mutex::new(unsafe { device.get_device_queue(family, 0) });
        let unified_memory = matches!(
            properties.device_type,
            vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
        );
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let unified_memory = unified_memory && !options.two_copies;
        let ticks = Ticks::new(
            properties.limits.timestamp_period,
            queue_family.timestamp_valid_bits,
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
        let imports =
            imports.with_sparse(&device, properties.limits.sparse_address_space_size, sparse);
        // SAFETY: as above.
        let exports = unsafe { Exports::new(vk_instance, raw, &device, &capabilities.extensions) };
        let fault = (capabilities
            .extensions
            .contains(&ash::ext::device_fault::NAME))
        .then(|| ash::ext::device_fault::Device::new(vk_instance, &device));
        let mesh = (capabilities.extensions)
            .contains(&ash::ext::mesh_shader::NAME)
            .then(|| ash::ext::mesh_shader::Device::new(vk_instance, &device));
        let restart_index = (capabilities.primitive_restart_index)
            // SAFETY: the device was made from `vk_instance`, with the extension enabled.
            .then(|| unsafe { crate::restart::load(vk_instance, device.handle()) })
            .flatten();
        let loop_enable = (capabilities.feedback_loop).then(|| {
            ash::ext::attachment_feedback_loop_dynamic_state::Device::new(vk_instance, &device)
        });
        let sample_locations = (capabilities.extensions)
            .contains(&ash::ext::sample_locations::NAME)
            .then(|| {
                let locations = &queried.sample_locations;
                // The translator's flags are its own `vk`'s: the same bits.
                let raster = translator.metal_properties().raster_sample_counts.as_raw();
                let raster = vk::SampleCountFlags::from_raw(raster);
                let unified = capabilities.unified_layouts;
                crate::positions::Locations::offered(locations, raster, unified).then(|| {
                    crate::positions::Locations {
                        loader: ash::ext::sample_locations::Device::new(vk_instance, &device),
                        counts: locations.sample_location_sample_counts,
                    }
                })
            })
            .flatten();
        let indirect = (capabilities.indirect_commands).and_then(|made| {
            let form = match made {
                IndirectCommandForm::Generated(_) => {
                    // SAFETY: the device was made from `vk_instance`, with the extension, as the
                    // form says.
                    Form::Generated(unsafe { crate::dgc::Dgc::load(vk_instance, device.handle()) }?)
                }
                IndirectCommandForm::Draws { most, .. } => {
                    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
                    let most = most.min(options.record_draws_cap.unwrap_or(u32::MAX));
                    Form::Draws { most }
                }
            };
            Some(crate::indirect::Indirect::new(form, made.limits()))
        });
        let render_area_granularity = (capabilities.features.maintenance5.maintenance5 == vk::TRUE)
            .then(|| {
                let loader = ash::khr::maintenance5::Device::new(vk_instance, &device);
                let colors = [vk::Format::B8G8R8A8_UNORM];
                let pass = vk::RenderingAreaInfoKHR::default().color_attachment_formats(&colors);
                // SAFETY: device creation enabled the extension with its feature, and `pass` and
                // the format it names live through the call.
                let answer = unsafe { loader.get_rendering_area_granularity(&pass) };
                [answer.width, answer.height]
            });
        let limits = &properties.limits;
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
            max_framebuffer_layers: limits.max_framebuffer_layers,
            arena_budget: crate::arena::budget(&capabilities.memory, max_block_len),
            max_framebuffer: [limits.max_framebuffer_width, limits.max_framebuffer_height],
            max_vertex_stride: limits.max_vertex_input_binding_stride,
            widest_line: match capabilities.wide_lines {
                true => limits.line_width_range[1],
                false => 1.0,
            },
        };
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let limits = EncoderLimits {
            max_group_count: (limits.max_group_count)
                .map(|axis| axis.min(options.group_count_cap.unwrap_or(u32::MAX))),
            ..limits
        };
        let resolve_modes = ResolveModes {
            depth: vulkan12.supported_depth_resolve_modes,
            stencil: vulkan12.supported_stencil_resolve_modes,
            independent_none: vulkan12.independent_resolve_none == vk::TRUE,
            independent: vulkan12.independent_resolve == vk::TRUE,
        };
        let device_local =
            memory::types_where(capabilities.memory.memory_types_as_slice(), |kind| {
                (kind.property_flags).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            });
        let lazily_allocated = crate::texture::lazily_allocated_memory_types(&capabilities.memory);

        let unmapped_private = memory_types.private;
        let kinds = || {
            // SAFETY: the device was made from the physical device, and the exports are its own.
            unsafe { floor::image_types(vk_instance, raw, &device, &exports) }
        };
        let mapped = floor::host_private(&capabilities.memory, memory_types, unified_memory, kinds);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let mapped = match options.unmapped_private {
            true => memory_types,
            false => mapped,
        };
        let memory_types = mapped;
        let buffer_memory = floor::uncompressed(&capabilities, memory_types);

        let work = Work::new();
        // SAFETY: the device was created with the floor's features.
        let alignment = unsafe { floor::buffer_requirements(&device) }.alignment;
        let pool = Pool::new(
            options.block_mappings,
            counters.clone(),
            granularity,
            alignment,
        )
        .apart(buffer_memory.is_some());
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if options.idle_clock_held {
            pool.hold_idle_clock_from_making();
        }
        let submit_calls = Arc::new(SubmitCalls::new(counters.clone()));
        let reaper = Reaper::new(counters.clone());
        let live = instance.teardowns().live();
        let ring = Ring::new(
            translator.profile().buffer_base_alignment(),
            match constant_views {
                true => metal2vulkan::device::CONSTANT_COPY_ALIGNMENT,
                false => 0,
            },
        );
        let core = Arc::new(Core {
            instance,
            physical: raw,
            device,
            family,
            extensions,
            consumer_features,
            queue,
            memory_types,
            unmapped_private,
            buffer_memory,
            coherence: crate::coherence::Coherence::of(&capabilities.memory, memory_types, atom),
            device_local,
            lazily_allocated,
            unified_memory,
            standbys: Mutex::new(Vec::new()),
            successors: Mutex::new(Vec::new()),
            render_area_granularity,
            counters,
            ticks,
            calibrated,
            loop_enable,
            render_passes,
            capture_replay: match capabilities.buffer_device_address_capture_replay {
                true => Ok(()),
                false => Err(replay_gap(&capabilities.driver_bugs)),
            },
            capabilities,
            replay_identity: crate::replay::of_parts(
                vulkan11.device_uuid,
                vulkan11.driver_uuid,
                properties,
            ),
            fault,
            mesh,
            restart_index,
            indirect,
            resolve_modes,
            sample_locations,
            max_block_len,
            max_allocations,
            granularity,
            atom,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            stands: Default::default(),
            arena: Mutex::new(Weak::new()),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            maker_test: options.maker,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            placed_past: options.placed_past,
            pool,
            submit_calls,
            imports,
            settle: crate::settle::Settle::default(),
            turns: crate::turns::Turns::default(),
            exports,
            claims: Mutex::default(),
            addresses: Arc::default(),
            places: Places::new(),
            zero_source: Made::default(),
            recorders: Recorders::new(family),
            work,
            rows_ahead: Mutex::default(),
            done,
            reaper,
            cache_thread: CacheThread::default(),
            stamps: StampPools::new(),
            occlusion: OcclusionPools::new(),
            buffer_sets: crate::bound::SetPools::new(crate::bound::Kind::Buffers),
            input_sets: crate::bound::SetPools::new(crate::bound::Kind::Inputs),
            layout,
            planes_layout,
            kernel_layouts,
            inputs_layout,
            arrays,
            samplers: Mutex::new(SamplerTable::new(sampler_cap)),
            constexprs: Mutex::new(HashMap::new()),
            linear_alignments: Mutex::new(HashMap::new()),
            facts: crate::facts::Facts::new(),
            texels,
            copied_overs: AtomicUsize::new(0),
            copied_by_block: crate::over::ByBlock::default(),
            limits,
            constant_views,
            bases: crate::encoder::Bases::of(translator.profile(), ring.align()),
            ring,
            spans: crate::fault::Spans::default(),
            ids: Ids::new(),
            heap_ids: HeapIds::default(),
            translator,
            caches,
            first_compile: Default::default(),
            stage_memory_ceiling: options.stage_memory_ceiling,
            host_memory_limit: options.host_memory_limit.unwrap_or(u64::MAX),
            stage_life: crate::stage::life(),
            unwritten: crate::stage::Unwritten::default(),
            unloaded: crate::stage::Unloaded::default(),
            kernels: KernelMap::new(),
            own: crate::own::OwnKernels::default(),
            everyone: Program::everyone(),
            entries: metal2vulkan::pipeline::StageEntries::new(),
            closed: AtomicBool::new(false),
            halt: AtomicU8::new(RUNNING),
            _live: live,
        });
        let device = Device {
            shared: Arc::new(Shared {
                program: Arc::clone(&core.everyone),
                core,
                of: None,
                threads: Mutex::new(Threads::default()),
                aside: false,
            }),
        };
        device.shared.core.counters.rise(Gauge::HandlesOut);
        // A thread that does not start drops the device, which stops those that did.
        let core = &device.shared.core;
        memory::stock(core);
        let reaper = spawn("m2v-reaper", core, Role::Reaper, reaper::run)?;
        lock(&device.shared.threads).reaper = Some(reaper);
        let cache = spawn("m2v-cache", core, Role::Cache, cache_thread::run)?;
        lock(&device.shared.threads).cache = Some(cache);
        let blocks = spawn("m2v-blocks", core, Role::Blocks, memory::run)?;
        lock(&device.shared.threads).blocks = Some(blocks);
        let submit = spawn("m2v-submit", core, Role::Submit, submit::run)?;
        lock(&device.shared.threads).submit = Some(submit);
        let counted = |name, role, body| {
            core.done.one_more(&core.counters);
            spawn(name, core, role, body).inspect_err(|_| core.done.one_less(&core.counters))
        };
        let complete = counted("m2v-complete", Role::Complete, complete::run)?;
        lock(&device.shared.threads).complete = Some(complete);
        let host = counted("m2v-host", Role::Host, complete::run_standby)?;
        lock(&device.shared.threads).host = Some(host);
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
    /// (`DynamicCall`).
    pub fn supports_function_pointers(&self) -> bool {
        true
    }

    /// `supportsFunctionPointersFromRender`: true on every device above the floor, a vertex or a
    /// fragment function's call through a visible-function table being the switch a kernel's is
    /// ([`supports_function_pointers`](Self::supports_function_pointers)).
    pub fn supports_function_pointers_from_render(&self) -> bool {
        true
    }

    /// `hasUnifiedMemory`: true where Vulkan's device type is integrated or CPU, false for a
    /// discrete or virtual GPU. On a discrete GPU, `Shared` memory is system memory the GPU reads
    /// across its bus, as on a Mac with a discrete GPU, and a Shared heap's texture is an image of
    /// its own in device memory ([`Device::new_heap_texture`]).
    pub fn has_unified_memory(&self) -> bool {
        self.shared.core.unified_memory
    }

    /// No Metal counterpart: the width and height, in pixels, a render pass's area is best a
    /// multiple of, by the driver's own answer (`vkGetRenderingAreaGranularityKHR`): on a tiled
    /// GPU its tile, and `[1, 1]` where the driver prefers none. It is a preference, which no
    /// pass is refused for. It is asked once, when the device is made, for a pass of one
    /// `BGRA8Unorm` colour attachment of one layer, with no depth and no stencil; a pass of other
    /// attachments may have another. `None` on a device that does not list
    /// `VK_KHR_maintenance5`.
    pub fn render_area_granularity(&self) -> Option<[u32; 2]> {
        self.shared.core.render_area_granularity
    }

    /// `maxThreadgroupMemoryLength`: the device's `maxComputeSharedMemorySize` less the 4-byte
    /// vote word a kernel's partial-threadgroups variant may take beside its threadgroup memory,
    /// rounded down to 16, and at most Metal's 32 KiB. A kernel whose threadgroup memory, its own
    /// and the lengths set, is within this answer runs its every dispatch, ragged grids included.
    /// On a device of 32,768 bytes it is 32,752, where a Mac answers 32,768. It changes only the
    /// answer: every dispatch is still checked against the device's own limit
    /// ([`Limit::ThreadgroupMemory`](crate::Limit::ThreadgroupMemory)), so one past this answer
    /// and within that limit runs as before. An emulated SIMD group's scratch, which varies by
    /// kernel, is not counted (docs/runtime/COMPUTE-PIPELINE-GAPS.md).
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

    /// No Metal counterpart: whether an encoder draws under `mode`
    /// ([`RenderCommandEncoder::set_triangle_fill_mode`](crate::RenderCommandEncoder::set_triangle_fill_mode)).
    /// `Fill` on every device; `Lines` where the device has `fillModeNonSolid`, and it is refused
    /// elsewhere; `Points`, the raw value 2 that no SDK header declares, where it has
    /// `fillModeNonSolid` and, on a portability-subset device, `pointPolygons`, and it draws `Fill`
    /// elsewhere.
    pub fn supports_triangle_fill_mode(&self, mode: TriangleFillMode) -> bool {
        let profile = self.shared.core.translator.profile();
        metal2vulkan::metal::state::polygon_mode(mode, profile).is_ok()
    }

    /// No Metal counterpart: whether an encoder takes
    /// [`ProvokingVertexMode::LastVertex`](crate::ProvokingVertexMode::LastVertex)
    /// ([`RenderCommandEncoder::set_provoking_vertex_mode`](crate::RenderCommandEncoder::set_provoking_vertex_mode)),
    /// which Metal takes on every Mac measured. True where the device lists
    /// `VK_EXT_provoking_vertex` with `provokingVertexLast` and `provokingVertexModePerPipeline`
    /// ([`Capabilities::provoking_vertex_last`](crate::floor::Capabilities::provoking_vertex_last)).
    pub fn supports_provoking_vertex_mode(&self) -> bool {
        self.shared.core.capabilities.provoking_vertex_last
    }

    /// No Metal counterpart: whether an encoder's indexed strips restart at an index of the
    /// program's own
    /// ([`PrimitiveRestart::Index`](crate::PrimitiveRestart::Index),
    /// [`RenderCommandEncoder::set_primitive_restart`](crate::RenderCommandEncoder::set_primitive_restart)).
    /// True where the device lists `VK_EXT_primitive_restart_index` and reports its feature
    /// `primitiveRestartIndex`; false elsewhere, where such an index is refused.
    pub fn supports_primitive_restart_index(&self) -> bool {
        self.shared.core.restart_index.is_some()
    }

    /// No Metal counterpart: whether an encoder's indexed lists restart too, as in a Metal render
    /// pass in OpenGL mode
    /// ([`PrimitiveRestart::AllOnesInLists`](crate::PrimitiveRestart::AllOnesInLists),
    /// [`PrimitiveRestart::IndexInLists`](crate::PrimitiveRestart::IndexInLists)). True where the
    /// device lists `VK_EXT_primitive_topology_list_restart` and reports its feature
    /// `primitiveTopologyListRestart`; false elsewhere, where both values are refused.
    ///
    /// It answers for lists alone. The index of the second value is one of the program's own, as a
    /// strip's is: other than the index type's all-ones one it is taken where
    /// [`supports_primitive_restart_index`](Self::supports_primitive_restart_index) is true too, and
    /// refused elsewhere.
    pub fn supports_primitive_restart_in_lists(&self) -> bool {
        self.shared.core.capabilities.primitive_restart_in_lists
    }

    /// No Metal counterpart: whether the device takes a render pass in OpenGL mode, Apple's
    /// `openGLModeEnabled` SPI of the pass descriptor
    /// ([`RenderPassDescriptor::open_gl_mode_enabled`](crate::RenderPassDescriptor::open_gl_mode_enabled)).
    /// True where the device lists `VK_EXT_depth_clip_control` and reports its feature
    /// `depthClipControl`; false elsewhere, where such a pass is refused.
    ///
    /// It answers for the depth clip volume alone:
    /// [`supports_primitive_restart_in_lists`](Self::supports_primitive_restart_in_lists) answers
    /// for the lists that restart in such a pass.
    pub fn supports_open_gl_depth_mode(&self) -> bool {
        self.shared.core.capabilities.depth_clip_control
    }

    /// `programmableSamplePositionsSupported`: whether a render pass rasterizes at the sample
    /// positions its descriptor sets
    /// ([`RenderPassDescriptor::sample_positions`](crate::RenderPassDescriptor::sample_positions)).
    /// True where the device lists `VK_EXT_sample_locations` (one of the floor's
    /// [`OPTIONAL_EXTENSIONS`](crate::floor::OPTIONAL_EXTENSIONS)) with locations at each sample
    /// count above 1 that [`supports_texture_sample_count`](Device::supports_texture_sample_count)
    /// answers, one set for every pixel, every sixteenth of a pixel from 0 to 15/16 (Metal's
    /// grid), and locations that may differ between the pipelines of one command buffer
    /// (`variableSampleLocations`), and where every image stays in the general layout
    /// (`unifiedImageLayouts`), without which a pass could not keep its depth at positions of its
    /// own. False elsewhere, where a pass whose positions differ from the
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

    /// No Metal counterpart: why the device keeps nothing in the directory
    /// [`DeviceOptions::pipeline_cache_dir`] names; `None` where it uses it, or was given none.
    /// The runtime writes no log: a consumer must ask this once after it makes a device and log
    /// the reason's text, or nobody learns why each start compiles every shader again.
    pub fn cache_dir_unused(&self) -> Option<CacheDirUnused> {
        self.shared.core.caches.unused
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
    /// within seconds on GTX 10-series cards under NVIDIA's Windows drivers 581 and 582
    /// (docs/runtime/PRESENTING.md); the device tests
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
    /// device's map of the last 2,048 contents used that nothing else holds (no pipeline state,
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
    /// alone, and so is which of its two timestamps the GPU had written of each command buffer in
    /// flight ([`GpuProgress`](crate::GpuProgress)). A read takes that lock and changes nothing.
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
        complete::lose(&self.shared.core, LossMetBy::Consumer, None, || loss);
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
    /// held (waiting for an event's value, or for room in its queue), still running on the GPU, or
    /// behind a completed handler or a listener of any queue that has not returned. A command
    /// buffer committed during the wait is waited for too. A Managed buffer's copy-in that a commit
    /// took whose command buffer ended without running waits for the next command buffer submitted,
    /// or for [`settle_managed_copies`](Device::settle_managed_copies), and not for this.
    ///
    /// Err: [`Refusal::WaitOnOwnThread`] in a handler or a listener while a command buffer is in
    /// flight, a scheduled handler's own among them, whose completion may wait for its return;
    /// [`Error::Vulkan`] with the loss's call and result where the device was lost
    /// ([`Device::loss`]), after which nothing runs; [`Error::Quiesced`] after [`Device::quiesce`],
    /// which stopped the threads this waits on and whose answer says whether the GPU went idle.
    pub fn wait_idle(&self, timeout: Duration) -> Result<bool, Error> {
        let core = &self.shared.core;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let deadline = Instant::now().checked_add(timeout);
        let uploads = core.work.flush();
        let own = on_completion_thread(core) || on_submit_thread(core);
        let idle = core.pool.await_retired(deadline, own)?
            && core.wait_progress(core.work.progress().max(uploads), deadline);
        match self.loss() {
            Some(loss) => Err(Error::Vulkan {
                call: loss.call,
                result: loss.result,
            }),
            None => Ok(idle),
        }
    }

    /// No Metal counterpart: whether device creation enabled Vulkan's
    /// `bufferDeviceAddressCaptureReplay`, which it does where the device reports it and its driver
    /// is not one of [`DriverBug::CaptureReplay`]: then every allocation of the pool is made with
    /// the capture-replay flags, a block of the pool answers [`Block::capture_info`], and
    /// [`Device::take_block_replayed`] takes one again at its device address. Whether an import's
    /// is taken again too is `Device::dma_buf_replay_granule`'s answer, on Unix.
    pub fn buffer_device_address_capture_replay(&self) -> bool {
        self.shared.core.capture_replay.is_ok()
    }

    /// No Metal counterpart: the bytes that name what a block's capture ([`Block::capture_info`])
    /// means something to: the version of what a capture means, this physical device and its
    /// driver. The consumer keeps them once beside the captures it keeps, and
    /// [`Device::take_block_replayed`] refuses a capture whose identity is another. Opaque bytes,
    /// the same in every run on one card and driver version, of every build of the runtime whose
    /// captures mean the same, so a guest suspended before an update of the runtime resumes after
    /// it; and a consumer may compare them itself: on a device whose
    /// [`buffer_device_address_capture_replay`](Self::buffer_device_address_capture_replay) is
    /// true,
    /// `take_block_replayed` refuses with [`Refusal::ReplayIdentity`] exactly where they differ
    /// from the device's own. Equal bytes do not promise that the driver gives every address back:
    /// a replay may still fail with [`Limit::ReplayAddress`](crate::Limit::ReplayAddress) or the
    /// device's own refusal ([`Device::take_block_replayed`]).
    pub fn replay_identity(&self) -> Vec<u8> {
        self.shared.core.replay_identity.clone()
    }

    /// No Metal counterpart: takes a block of the pool at the device address of `capture`, a
    /// block's [`Block::capture_info`] on an earlier device of the same physical device and driver,
    /// whose [`Device::replay_identity`] is `identity`, as [`Device::take_block`] takes one. The
    /// allocation the block is a range of is made again with Vulkan's capture-replay addresses
    /// (`VkBufferOpaqueCaptureAddressCreateInfo`, `VkMemoryOpaqueCaptureAddressAllocateInfo`) where
    /// no allocation of this device holds it. The block it answers has the capture's device
    /// address, or the call fails. Its bytes are undefined, as a taken block's are.
    ///
    /// A consumer takes every block it kept again, and every import, before it makes, takes,
    /// encodes or commits anything else on the device. What the runtime itself made since the
    /// device's making is given up where it is in a replay's way, and nothing in use is.
    ///
    /// Err: [`Limit::NoCaptureReplay`](crate::Limit::NoCaptureReplay) on a device whose
    /// [`buffer_device_address_capture_replay`](Self::buffer_device_address_capture_replay) is
    /// false; [`Refusal::ReplayIdentity`] where `identity` is another capture version's, device's
    /// or driver's, naming which; [`Refusal::Unreplayable`] where the capture holds no opaque
    /// address of its memory; [`Refusal::ReplayKind`] for an import's capture, which
    /// `Device::import_dma_bufs_replayed` (on Unix) takes; [`Refusal::ReplayRange`] where the
    /// capture's block is no block of the pool; [`Error::Vulkan`] with
    /// `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, or from Mesa's Intel driver
    /// `VK_ERROR_OUT_OF_DEVICE_MEMORY`, where the device cannot make the allocation at
    /// the capture's addresses (another allocation of the device holds them), and
    /// [`Limit::ReplayAddress`](crate::Limit::ReplayAddress) where it made it elsewhere; what
    /// [`Device::take_block`] returns besides; [`Error::Quiesced`].
    pub fn take_block_replayed(
        &self,
        capture: memory::BlockCaptureInfo,
        identity: &[u8],
    ) -> Result<Block, Error> {
        let core = &self.shared.core;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        crate::replay::check(core, &capture, false, identity)?;
        let site = Site::take(capture.class);
        let memory = (core.pool).take_replayed(core, capture, core.max_block_len, site)?;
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
    /// serves only takes of its own length. Where no free range fits and the block-maker thread
    /// is making a unit of the class, or makes it next, a block of up to 16 MiB waits for
    /// the rest of that make and lands in the unit
    /// ([`Metrics::take_unit_waits`](crate::Metrics::take_unit_waits)); else
    /// it is the start of an allocation made in this call, of 16 MiB or the block's length where
    /// that is longer, whose rest later blocks share, which [`BlockMappings::map`] maps before the
    /// call returns. The block-maker thread makes a class's next allocation of 16 MiB off every
    /// caller's path while the class holds no wholly free unit, an allocation of 16 MiB that no
    /// block holds, so a take of up to 16 MiB lands in memory made ahead once it has made it. It
    /// makes none with as many units in use as when it made one that was then freed unused, until a
    /// take finds no room and makes the next unit in its own call. A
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
    /// Shared one, a spilled Private one or, on a device with unified memory
    /// ([`Device::has_unified_memory`]), any, would take the runtime's host memory past
    /// [`DeviceOptions::host_memory_limit`];
    /// [`Limit::AllocationNotMapped`](crate::Limit::AllocationNotMapped) where the consumer did not
    /// map the allocation the take made;
    /// [`Limit::AllocationAddress`](crate::Limit::AllocationAddress) where the device placed the
    /// allocation the take made off a multiple of 16; [`Error::Vulkan`] where the device is out of
    /// memory or lost; [`Error::Quiesced`].
    pub fn take_block(&self, class: MemoryClass, len: u64) -> Result<Block, Error> {
        self.take_for(class, len, Holds::Anything)
    }

    /// No Metal counterpart: takes a block as [`Device::take_block`] does, of which the consumer
    /// says that it places buffers alone in it, Managed buffers' device copies among them, and no
    /// heap ([`HeapRange`](crate::HeapRange)). Textures over those buffers
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture)) are no heap's, and are made as over
    /// any buffer. The block is the class's memory as any other, but on a device whose driver may
    /// keep a buffer's memory and a linear image over it compressed under one and not under the
    /// other ([`DriverBug::AliasCompression`]): there, where
    /// the device has such a type on the same memory heap, a Private block taken so is of a memory
    /// type the driver never compresses, which no optimal image can be placed in, so the textures
    /// over its buffers and the buffers read each other's bytes.
    ///
    /// The word holds on every device: a heap placed in the block is refused
    /// ([`Refusal::BuffersOnlyBlock`]) whether or not the driver has the fault.
    /// [`BlockInfo::buffers_only`](crate::BlockInfo::buffers_only) answers it, and
    /// [`BlockCaptureInfo::buffers_only`](crate::BlockCaptureInfo::buffers_only) carries it to a
    /// replay. [`Device::keeps_buffer_blocks_apart`] says whether it changes the block's memory.
    ///
    /// Err: as [`Device::take_block`].
    pub fn take_buffer_block(&self, class: MemoryClass, len: u64) -> Result<Block, Error> {
        self.take_for(class, len, Holds::Buffers)
    }

    /// No Metal counterpart: whether a Private block taken for buffers alone
    /// ([`Device::take_buffer_block`]) is of another memory type than one taken for anything, in
    /// allocations of its own: true on a device whose driver has the fault that call names and
    /// whose host-visible device memory is of the Private memory's heap, for the device's life.
    /// False on every other device: there both calls take the same memory, so a consumer that keeps
    /// blocks of its own for reuse needs none apart for buffers.
    pub fn keeps_buffer_blocks_apart(&self) -> bool {
        self.shared.core.buffer_memory.is_some()
    }

    /// A block of `class` for `len` bytes that the consumer places what `holds` says in
    /// ([`Device::take_block`]).
    fn take_for(&self, class: MemoryClass, len: u64, holds: Holds) -> Result<Block, Error> {
        let core = &self.shared.core;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let site = Site::take(class);
        let memory = (core.pool).take(core, class, len, core.max_block_len, site, holds)?;
        let info = memory.info();
        let block = memory::Block::new(memory, Arc::clone(core));
        Ok(Block::claim(core, info, block))
    }

    /// No Metal counterpart: stops the runtime's threads and its GPU work, for a process that must
    /// end while a handle of the device is still out. True once the GPU went idle and every thread
    /// ended within `timeout`; false where the timeout passed first, or the call ran in a handler
    /// or a listener (the completion side, whose threads run them, ends after they return, and so
    /// does the submit thread, which runs the submitted ones).
    ///
    /// In order, each wait bounded by `timeout`: the submit thread submits what is ready, ends
    /// every command buffer it holds or has not yet submitted with
    /// [`CommandBufferError::NotRun`](crate::CommandBufferError::NotRun), and ends; the
    /// block-maker thread ends; the GPU completes everything submitted; the completion thread
    /// retires it, runs the completed handlers, and ends; the cache thread writes the pipeline
    /// cache's open part ([`DeviceOptions::pipeline_cache_dir`]) where it changed since its last
    /// write, waiting for a pipeline creation still running until the same deadline, and ends; it
    /// begins no write past the deadline, which it skips (`Metrics::pipeline_cache_writes_skipped`)
    /// whether a creation or the waits before it took the time; then each imported or exported
    /// block given back before the call and not yet freed is freed, and an import's `release` runs,
    /// on this thread; then [`BlockMappings::unmap`] runs
    /// on this thread for every allocation still mapped. A write begun before the deadline runs to
    /// its end, and where it ends past it the call answers false; cut short by the process's end,
    /// it leaves the part's file as it was. After it, no runtime thread touches a block,
    /// unless the call answered false. A thread past the timeout ends alone: the completion
    /// thread once the GPU completed what was submitted and it retired that, running its
    /// completed handlers, so what the work held goes then. Such a thread is not joined here; the
    /// device's last handle joins it, with no deadline, before it destroys anything the thread can
    /// reach.
    ///
    /// It frees nothing else: every other allocation's memory and mapping stays valid until the
    /// process ends,
    /// or until the device's last handle drops, which then frees it without the hook. Later calls
    /// that need a runtime thread return [`Error::Quiesced`]: taking a block, a command buffer,
    /// an enqueue or commit, a zeroed Private buffer, and a listener. So does a call already
    /// waiting in [`CommandQueue::command_buffer`](crate::CommandQueue::command_buffer) for a
    /// place in its queue.
    ///
    /// The consumer then ends the process with `_exit`, whatever it answered: `exit()` with a live
    /// device is supported on no device (a driver's own exit teardown can fault after work ran;
    /// "Quiesce and exit" in docs/runtime/QUEUES.md). It joins a thread only once that thread has
    /// ended and takes no lock a consumer's thread can hold. A second call returns at once, with
    /// the first call's answer, or false while the first is still running. After a true answer, the
    /// last handle dropped on the consumer's thread tears the device down in that drop. After a
    /// false answer, the consumer keeps the device and ends with `_exit`, or drops its last handle
    /// on its own thread, which joins with no deadline; a handle a handler still holds is then
    /// freed only by the process's end.
    pub fn quiesce(&self, timeout: Duration) -> bool {
        // The threads are the device's own handles'.
        let shared = &self.shared.of.as_ref().unwrap_or(self).shared;
        let threads = shared.take_threads();
        let deadline = Instant::now().checked_add(timeout);
        let (idle, left) = halt(&shared.core, threads, deadline, true);
        shared.keep_threads(left);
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
    /// free unit: the last idle 16 MiB allocation in the order the allocations were made, one that
    /// held a block before one that never did. A long
    /// allocation, which a take longer than 16 MiB made for itself, is never the reserve. Once the
    /// device is quiet, with no command buffer in flight and no event for a second, the thread
    /// frees every idle allocation but, while the device holds a block, each class's reserve, which
    /// it keeps through the quiet, so the take that ends it lands in memory made ahead. A device
    /// that holds no block gives the reserves back too.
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

    /// No Metal counterpart: frees now, on the calling thread, what the consumer gave back and no
    /// work uses any longer, without waiting for the GPU: imported and exported blocks, each
    /// import's `release` run right after its free, and the memory of released textures. Answers
    /// how many allocations it freed.
    ///
    /// The runtime frees them by itself: one at a time, at a moment when no command buffer records
    /// and none committed is due to be submitted, as a driver may hold a submission made during a
    /// free for the rest of it, and at any time from one second after its last holder went (a
    /// handle, a buffer, or a command buffer that keeps it). This call is for a consumer that needs
    /// the pages, their mappings or the allocations' places at once.
    ///
    /// What work in flight may still use stays, for the runtime to free as that work completes. A
    /// free another thread was in the middle of has ended too as this returns, though not
    /// necessarily that import's `release`, which runs on the thread that freed it. From any
    /// thread, a handler's and a listener's among them, that holds no lock a `release` takes; not
    /// from a `release` itself, which makes no call into the runtime. After [`Device::quiesce`],
    /// which freed them, it frees nothing and answers 0.
    pub fn free_given_back(&self) -> usize {
        let core = self.core();
        match core.closed() {
            true => 0,
            false => memory::free_given_back_now(core),
        }
    }

    /// The core, for the objects made from the device.
    pub(crate) fn core(&self) -> &Arc<Core> {
        &self.shared.core
    }

    /// Whose the objects made through the handle are.
    pub(crate) fn program(&self) -> &Arc<Program> {
        &self.shared.program
    }

    /// A handle of the same device whose objects are `program`'s.
    fn of_program(&self, program: Arc<Program>) -> Device {
        let of = self.shared.of.as_ref().unwrap_or(self);
        Device {
            shared: Arc::new(Shared {
                core: Arc::clone(of.core()),
                program,
                of: Some(of.clone()),
                threads: Mutex::default(),
                aside: false,
            }),
        }
    }

    /// The device for one program: the counterpart of the `MTLDevice` a process makes, where the
    /// consumer serves several processes by one device.
    ///
    /// The handle is the device in every respect but one: what is made through it (textures, views
    /// of them, texture buffers, heaps and what they hold, samplers, pipeline states, and queues with
    /// what they encode) belongs to a program of its own. In Metal a handle in an argument buffer or
    /// a resource ID names only what its own process made. So where a draw or dispatch runs a
    /// function that reads textures through handles, the runtime asks which kinds of texture that
    /// take a content of their own (held in two planes, `GBGR422`, extended-range, swizzled texture
    /// buffers and the others of [`Gauges::two_plane_textures`](crate::Gauges::two_plane_textures)'s
    /// like) live in the program of its command buffer's queue, and lowers, compiles and runs such a
    /// content for those alone.
    ///
    /// Each call makes a new program, whichever handle it is called on. Clones of the handle are one
    /// program. A program's objects may outlive its handles. What is made through the device's own
    /// handle, which [`Instance`] made, counts for every program, and a queue made
    /// through it looks at every program's textures.
    ///
    /// A state may be used by the queues of several programs: each draw and dispatch looks at its
    /// own queue's program. Equal states of two programs share one compiled content. A buffer or a
    /// texture one program made is another's too through a handle of it that the other takes
    /// ([`Buffer::in_program`](crate::Buffer::in_program),
    /// [`Texture::in_program`](crate::Texture::in_program)): the texture counts for both, and a
    /// texture or view made through that handle belongs to the program that makes it. A texture at a
    /// slot is read right whoever made it. One that only another program made, which this one took no
    /// handle of, reached through its resource ID, is not read as Metal reads it where its kind asks a
    /// content of its own.
    pub fn for_program(&self) -> Device {
        self.of_program(self.shared.core.everyone.one())
    }

    /// The device for the consumer's own objects, which no program's handle names: no Metal
    /// counterpart. What is made through it counts for no program
    /// ([`for_program`](Self::for_program)), the device's own handle's queues included, so a cache or
    /// a read-back texture the consumer makes has no program's states lowered again.
    ///
    /// It is for what no function reaches but at a slot, and for storage that programs share, each
    /// of which takes a handle of its own of it ([`Texture::in_program`](crate::Texture::in_program)).
    /// A function that reaches a texture made through it by an argument buffer's handle or a resource
    /// ID, in a program that took none or of this handle's own queues, does not read it as Metal does
    /// where its kind asks a content of its own.
    pub fn for_host(&self) -> Device {
        self.of_program(self.shared.core.everyone.host())
    }

    /// A handle of the runtime's own, which keeps the core and not the device: for a recording that
    /// outlives its command buffer's commit (`crate::later`), as the program's last handle ends the
    /// device while one is still to be made.
    pub(crate) fn aside(core: &Arc<Core>, program: &Arc<Program>) -> Device {
        Device {
            shared: Arc::new(Shared {
                core: Arc::clone(core),
                program: Arc::clone(program),
                of: None,
                threads: Mutex::default(),
                aside: true,
            }),
        }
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
        self.shared.core.claimed(id)
    }

    /// The block a heap lies in, which the consumer holds. Err: [`Error::NoSuchBlock`];
    /// [`Refusal::BuffersOnlyBlock`] for one taken for buffers alone.
    pub(crate) fn heap_block(&self, id: BlockId) -> Result<Arc<memory::Block>, Error> {
        let block = self.block(id)?;
        block.memory.check_heap()?;
        Ok(block)
    }
}

/// The stack of each thread of the runtime's that may enter `vkCreateGraphicsPipelines` or
/// `vkCreateComputePipelines`, 8 MiB: the driver's compiler runs on the calling thread, and no
/// driver states how deep it goes, so such a thread has the main thread's usual stack on Linux and
/// macOS, not Rust's default of 2 MiB.
pub(crate) const COMPILE_STACK: usize = 8 << 20;

/// Starts a thread of the runtime's by `builder`, which names it and runs `body` holding a slot of
/// the device's [`Gauges::threads`](crate::Gauges::threads) until it ends: every thread the runtime
/// starts starts here. It returns once the thread holds its slot, so a reading of the gauge
/// counts every thread started before it, and no library the caller loads next holds the thread up:
/// on Linux a new thread registers a thread-local's destructor under the lock that glibc's `dlopen`
/// holds until it returns, and the caller goes on into the driver, which may load its compiler, or
/// into a handler of the program's.
pub(crate) fn start(
    builder: thread::Builder,
    counters: &Counters,
    body: impl FnOnce() + Send + 'static,
) -> std::io::Result<thread::JoinHandle<()>> {
    let counters = counters.clone();
    // Nothing is sent: the thread drops `holding` once it holds its slot, or as it unwinds.
    let (holding, held) = mpsc::channel::<()>();
    let handle = builder.spawn(move || {
        let _slot = counters.thread_started();
        drop(holding);
        body();
    })?;
    let _ = held.recv();
    Ok(handle)
}

/// Asks macOS to run the calling thread at the user-initiated quality-of-service class, which it
/// describes as work the user is likely waiting for the results of, above the default class a
/// thread starts at (`pthread/qos.h`, `sys/qos.h`). A refusal leaves the thread at its class.
#[cfg(target_os = "macos")]
fn user_initiated() {
    let class = libc::qos_class_t::QOS_CLASS_USER_INITIATED;
    // SAFETY: it takes two values and sets a property of the calling thread alone.
    let _ = unsafe { libc::pthread_set_qos_class_self_np(class, 0) };
}

/// Starts one more standby of the completion side, for a handler that may stay
/// ([`crate::complete`]), and joins those started before that have ended. None where there are as
/// many threads as the completion side takes, or the system starts no more.
pub(crate) fn stand_by(core: &Arc<Core>) {
    if !core.done.one_more(&core.counters) {
        return;
    }
    match spawn("m2v-standby", core, Role::Standby, complete::run_standby) {
        Ok(runner) => {
            let ended: Vec<Runner> = {
                let mut standbys = lock(&core.standbys);
                let ended = standbys.extract_if(.., |kept| kept.handle.is_finished());
                let ended = ended.collect();
                standbys.push(runner);
                ended
            };
            for kept in ended {
                // A thread that panicked has ended all the same.
                let _ = kept.handle.join();
            }
        }
        Err(_) => core.done.one_less(&core.counters),
    }
}

/// Starts a thread that takes the place of the submit thread, which the calling thread is, and joins
/// those of its like that have ended. False where the system starts none.
pub(crate) fn take_over(core: &Arc<Core>) -> bool {
    let Ok(runner) = spawn("m2v-submit", core, Role::Submit, submit::run) else {
        return false;
    };
    let ended: Vec<Runner> = {
        let mut successors = lock(&core.successors);
        let ended = successors.extract_if(.., |kept| kept.handle.is_finished());
        let ended = ended.collect();
        successors.push(runner);
        ended
    };
    for kept in ended {
        // A thread that panicked has ended all the same.
        let _ = kept.handle.join();
    }
    true
}

/// Starts a runtime thread that serves `core` in `role`. One that runs the consumer's handlers or
/// listeners has [`COMPILE_STACK`], as a handler may make a pipeline state, and on macOS the
/// user-initiated class (`user_initiated`): a commit and the handlers that follow it wait for it.
fn spawn(name: &str, core: &Arc<Core>, role: Role, body: fn(Arc<Core>)) -> Result<Runner, Error> {
    let ended = Arc::new(Ended::default());
    let ending = Ending(Arc::clone(&ended));
    let core = Arc::clone(core);
    let counters = core.counters.clone();
    let mut builder = thread::Builder::new().name(name.to_string());
    let hands_on = role == Role::Submit || role.completes();
    if hands_on {
        builder = builder.stack_size(COMPILE_STACK);
    }
    let handle = start(builder, &counters, move || {
        let _ending = ending;
        #[cfg(target_os = "macos")]
        if hands_on {
            user_initiated();
        }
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
            flag = match wait_until(&self.changed, flag, deadline) {
                Some(flag) => flag,
                None => return false,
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
            host: threads.host.take(),
            reaper: threads.reaper.take(),
            cache: threads.cache.take(),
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
            host,
            reaper,
            cache,
        } = left;
        for (slot, runner) in [
            (&mut threads.blocks, blocks),
            (&mut threads.submit, submit),
            (&mut threads.complete, complete),
            (&mut threads.host, host),
            (&mut threads.reaper, reaper),
            (&mut threads.cache, cache),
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
    // A thread waiting for a queue's place finds the device closed.
    let queues: Vec<_> = core.work.lock().queues().collect();
    for queue in queues {
        queue.wake_waiters();
    }
    let Threads {
        blocks,
        submit,
        complete,
        host,
        reaper,
        cache,
    } = threads;
    let mut left = Threads::default();
    // Submission stops: what is ready goes, and what is held ends.
    core.work.stop();
    let submitted = finish(submit, core, deadline, &mut left.submit)
        && finish_each(&core.successors, core, deadline);
    let mut idle = submitted;
    core.pool.stop();
    idle &= finish(blocks, core, deadline, &mut left.blocks);
    // A scheduled or a submitted handler's quiesce answers false at once: what runs on the GPU may
    // wait for what the program does once that handler returned.
    let ahead =
        on_submit_thread(core) || role(core).completes() && crate::command::in_scheduled_handler();
    if quiesce && !ahead {
        idle &= core.wait_progress(core.work.progress(), deadline);
    }
    // The submit thread stops the completion thread as it ends; here only where it has ended, or
    // never ran. One past the deadline stops it when it ends alone.
    if submitted {
        core.done.stop();
    }
    // The one of the completion side's threads that ends last, whichever it is, ends the others.
    idle &= finish(complete, core, deadline, &mut left.complete);
    idle &= finish(host, core, deadline, &mut left.host);
    idle &= finish_each(&core.standbys, core, deadline);
    core.reaper.stop();
    core.cache_thread.stop(deadline);
    idle &= finish(reaper, core, deadline, &mut left.reaper);
    idle &= finish(cache, core, deadline, &mut left.cache);
    // What the block-maker thread had not freed as it stopped goes here, an import's release with
    // it: a consumer may wait for its pages while it still holds the device.
    if quiesce && idle {
        memory::free_given_back(core, deadline);
    }
    // The consumer's mappings go here, on the thread that stops the device, whichever thread
    // later drops the core's last reference and frees the memory.
    core.pool.unmap_all();
    let answer = if idle { HALTED_IDLE } else { HALTED_LATE };
    core.halt.store(answer, Ordering::Release);
    (idle, left)
}

/// Waits for a thread to end, up to `deadline`, and joins it once it has: true. A thread past the
/// deadline is left running, not joined, its handle put in `left` for the teardown to join; so is
/// this thread's own, which is never waited for by itself (every thread of the completion side where
/// a handler or a listener quiesces on one, as none ends before it returns, the submit thread and
/// those behind it, which it ends, where a submitted handler does, and the reaper where it runs a
/// teardown) and ends once the call returns.
fn finish(
    runner: Option<Runner>,
    core: &Arc<Core>,
    deadline: Option<Instant>,
    left: &mut Option<Runner>,
) -> bool {
    let Some(runner) = runner else {
        return true;
    };
    let own = role(core);
    let behind = (own.completes() || own == Role::Submit) && runner.role.completes();
    if own == runner.role || behind || !runner.ended.wait(deadline) {
        *left = Some(runner);
        return false;
    }
    // A thread that panicked has ended all the same.
    let _ = runner.handle.join();
    true
}

/// [`finish`] of every thread of `list`, the standbys ([`stand_by`]) or those that took the submit
/// thread's place ([`take_over`]), those another starts before it ends among them: one not joined
/// stays in the list.
fn finish_each(list: &Mutex<Vec<Runner>>, core: &Arc<Core>, deadline: Option<Instant>) -> bool {
    let mut kept = Vec::new();
    loop {
        let Some(runner) = lock(list).pop() else {
            break;
        };
        let mut left = None;
        finish(Some(runner), core, deadline, &mut left);
        kept.extend(left);
    }
    let all = kept.is_empty();
    lock(list).extend(kept);
    all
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
        host,
        reaper,
        cache,
    } = threads;
    let mut own = None;
    finish(submit, core, None, &mut own);
    finish_each(&core.successors, core, None);
    for runner in [own, blocks, complete, host, reaper, cache] {
        let mut own = None;
        finish(runner, core, None, &mut own);
        if let Some(own) = own {
            core.instance.teardowns().hand(own);
        }
    }
    finish_each(&core.standbys, core, None);
}

/// The description of `raw` the translator is made of, with what device creation enables of
/// `capabilities`: its Vulkan queries, and of the driver-bug rows the four the translator works
/// around ([`DriverBug::QuantizeToF16`], [`DriverBug::CounterSums`],
/// [`DriverBug::IntegerBounds`], [`DriverBug::LoopBools`]); no other driver or GPU identity, and no
/// fact measured on one, applies. `Device::from_queries` makes the translator of it: a buffer
/// argument is the guest's address of the buffer, a push field, and a texture or a sampler its
/// resource ID.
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
        .map(|mut description| {
            description.quantize_to_f16_unusable =
                (capabilities.driver_bugs).contains(&DriverBug::QuantizeToF16);
            description.counter_sums_unusable =
                (capabilities.driver_bugs).contains(&DriverBug::CounterSums);
            description.integer_bounds_misread =
                (capabilities.driver_bugs).contains(&DriverBug::IntegerBounds);
            description.loop_bools_misread =
                (capabilities.driver_bugs).contains(&DriverBug::LoopBools);
            description
        })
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

/// The memory types the floor chooses on a new device, the progress semaphore, set 1's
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
    (window, buffers, planes, inputs, fetch_elements): (u32, u32, bool, u32, u32),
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
        let mut sets: Vec<Option<Vec<vk::DescriptorSetLayout>>> = vec![
            Some(arrays.set_layouts().to_vec()),
            arrays.planes_set_layouts().map(|sets| sets.to_vec()),
            arrays.inputs_set_layouts().map(|sets| sets.to_vec()),
        ];
        // Then a smaller size's, and the same with set 2, for each.
        for size in arrays.smaller_set_layouts() {
            sets.push(size.map(|sets| sets.to_vec()));
            sets.push(
                size.zip(arrays.planes_layout())
                    .map(|([first, second], planes)| vec![first, second, planes]),
            );
        }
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
                std::array::from_fn(|size| {
                    let own = |planes| made.get(3 + 2 * size + planes).copied().flatten();
                    let whole = made[0].expect("the layout of every pipeline");
                    [own(0).unwrap_or(whole), own(1).or(made[1]).unwrap_or(whole)]
                }),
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
/// pipelines whose functions read a second plane, where the device holds set 2's layout, the
/// one of the pipelines whose fragment function reads an input attachment, where it holds set 3's,
/// and those of the smaller sizes of set 0.
type Layouts = (
    vk::PipelineLayout,
    Option<vk::PipelineLayout>,
    Option<vk::PipelineLayout>,
    KernelLayouts,
);

/// By the size of set 0 in it (`crate::bound::Size`) and whether set 2 is after it, a pipeline layout.
type KernelLayouts = [[vk::PipelineLayout; 2]; Size::SLOTS.len()];

/// The device's limits a dispatch or a render encoder's state is checked against.
pub(crate) struct EncoderLimits {
    /// `maxComputeWorkGroupCount`.
    pub(crate) max_group_count: [u32; 3],
    /// `maxComputeSharedMemorySize`.
    pub(crate) max_shared_memory: u32,
    /// `maxViewportDimensions`.
    pub(crate) max_viewport: [u32; 2],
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
    /// The widest line: `lineWidthRange`'s upper bound on a device that enabled `wideLines`, 1 on
    /// one that did not.
    pub(crate) widest_line: f32,
}

impl EncoderLimits {
    /// The widest and the tallest viewport a draw records: Metal's largest 2D texture's side, on
    /// every device whose `maxViewportDimensions` holds it, so each maps the same viewports
    /// (`RenderCommandEncoder::set_viewport`). `viewportBoundsRange` reaches twice it on each side
    /// of the origin, as Vulkan has it reach twice `maxViewportDimensions`.
    pub(crate) fn viewport_sides(&self) -> [f64; 2] {
        self.max_viewport.map(|side| f64::from(side.min(16_384)))
    }
}

/// The digest of a device that enabled `extensions` and the consumer's `features`, whose
/// translator's profile (its features, properties and limits) has `fingerprint`: each extension's
/// name but the presenting ones' ([`extension::PRESENTING`]), each feature and the fingerprint, in
/// their order. An extension's own feature structure is not in it: it is enabled with its extension
/// or not at all.
pub(crate) fn enables_digest(
    extensions: &[CString],
    features: &[ConsumerFeature],
    fingerprint: &[u8; 32],
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for name in extensions {
        if !extension::PRESENTING.contains(&name.as_c_str()) {
            h.update(name.as_bytes_with_nul());
        }
    }
    for feature in features {
        h.update(format!("{feature:?};"));
    }
    h.update(fingerprint);
    h.finalize().into()
}

impl Core {
    /// Whether the driver-bug row of `bug` applies to the device's driver
    /// (`floor::Capabilities::driver_bugs`). A device test sets a row on a live device through
    /// `Stands::driver_bugs`.
    pub(crate) fn has_bug(&self, bug: DriverBug) -> bool {
        let has = self.capabilities.driver_bugs.contains(&bug);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let has = has || lock(&self.stands.driver_bugs).contains(&bug);
        has
    }

    /// Whether no resource of the device has a draw look for a copy or a move it may owe: no texture
    /// over a buffer, nor over a Managed buffer's device copy, lives in an image of its own
    /// (`crate::over`), and no heap placement takes part (`crate::alias`).
    #[inline]
    pub(crate) fn tracks_no_copies(&self) -> bool {
        self.copied_overs.load(Ordering::Relaxed) == 0
            && self.counters.live(Gauge::ManagedOvers) == 0
            && !self.heap_ids.any_linked()
    }

    /// Whether a read in place through an input attachment waits on a by-region barrier for a
    /// colour a draw before it wrote (`crate::render_encoder`): where the device does not order
    /// such reads (`floor::Capabilities::raster_order`), and where its driver misses the colour
    /// written through a pipeline without the order's flag, one that reads no input attachment
    /// (the driver-bug row `floor::DriverBug::RasterOrderWrites`). Asked as a pass begins.
    pub(crate) fn unordered_writes(&self) -> bool {
        !self.capabilities.raster_order || self.has_bug(DriverBug::RasterOrderWrites)
    }

    /// The home layout of an image whose use's own layout is `wanted`: the general layout where
    /// device creation enabled unified image layouts (`floor::Capabilities::unified_layouts`),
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
        match self.capabilities.unified_layouts && !kept.contains(&wanted) {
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

    /// The layout of the pipelines of the kernels whose set 0 is of `size`, and of the sets bound for
    /// them: of one that reads set 2 where `planes`. On a device whose kernels bind their buffers a
    /// smaller size has its own, [`layout`](Self::layout)'s push range and set 1 under a set 0 of the
    /// size's slots, and [`planes_layout`](Self::planes_layout)'s set 2 after them where the device
    /// holds it; every other is the layout of every pipeline, as
    /// [`pipeline_layout`](Self::pipeline_layout). A push recorded with any of the device's layouts
    /// serves a pipeline of each; a set serves those of one size.
    #[inline(always)]
    pub(crate) fn kernel_layout(&self, size: Size, planes: bool) -> vk::PipelineLayout {
        self.kernel_layouts[size.at()][usize::from(planes)]
    }

    /// The digest of what the device enabled that a compiled stage can depend on
    /// ([`enables_digest`]). Two devices of one physical device opened with the same
    /// [`DeviceOptions`] have one, and so do two that differ in the presenting extensions alone;
    /// the stage keys and a helper's device check it (`crate::stage`).
    pub(crate) fn enables(&self) -> [u8; 32] {
        enables_digest(
            &self.extensions,
            &self.consumer_features,
            &self.translator.profile().fingerprint(),
        )
    }

    /// The most bytes a dispatch's slots of the private arena take: the device's
    /// ([`EncoderLimits::arena_budget`]), or in a device test the one the test set.
    pub(crate) fn arena_budget(&self) -> u64 {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            let set = self.stands.arena_budget.load(Ordering::Relaxed);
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
        if (self.stands.extended_attachment_refused).load(std::sync::atomic::Ordering::Relaxed)
            && query.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE)
            && query.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            && !(self.format_features(query.format).1)
                .contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT)
        {
            return None;
        }
        // And for one that makes no extended `BGR10A2Unorm` image for its storage alias's views
        // (`extended_storage_refused`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (self.stands.extended_storage_refused).load(std::sync::atomic::Ordering::Relaxed)
            && query.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE)
            && query.usage.contains(vk::ImageUsageFlags::STORAGE)
            && query.format == vk::Format::A2R10G10B10_UNORM_PACK32
            && (query.view_formats).contains(&vk::Format::A2B10G10R10_UNORM_PACK32)
        {
            return None;
        }
        // And for one that refuses an `R8_UNORM` image the feedback loop usage
        // (`plane_loop_refused`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (self.stands.plane_loop_refused).load(std::sync::atomic::Ordering::Relaxed)
            && query.format == vk::Format::R8_UNORM
            && (query.usage).contains(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT)
        {
            return None;
        }
        // And for one that refuses an image the input attachment usage (`inputs_refused`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if (self.stands.inputs_refused).load(std::sync::atomic::Ordering::Relaxed)
            && (query.usage).contains(vk::ImageUsageFlags::INPUT_ATTACHMENT)
        {
            return None;
        }
        facts.query(query, counters, || {
            // The device tests count the queries a device's own maps ask of it.
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            if counters.is_some() {
                (self.stands.image_format_asks).fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
        let linear = match (self.stands.linear_atomics_dropped)
            .load(std::sync::atomic::Ordering::Relaxed)
            && matches!(format, vk::Format::R32_UINT | vk::Format::R32_SINT)
        {
            true => linear & !vk::FormatFeatureFlags2::STORAGE_IMAGE_ATOMIC,
            false => linear,
        };
        // And for one whose linear tiling renders no format (`linear_attachments_dropped`).
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let linear = match (self.stands.linear_attachments_dropped)
            .load(std::sync::atomic::Ordering::Relaxed)
        {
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

    /// Whether the host can map Private memory, on a device whose memory is the host's and one heap:
    /// its first device-local type is one the host can map, or it moved to that type
    /// ([`floor::host_private`]).
    pub(crate) fn maps_private(&self) -> bool {
        let one_heap = self.capabilities.memory.memory_heap_count == 1;
        self.unified_memory && one_heap && self.memory_types.private == self.memory_types.ring
    }

    /// The memory types an image in a block of `class` is to take, as bits: that of the class, and
    /// for Private blocks the one of those a capture of an older build brings back
    /// ([`unmapped_private`](Self::unmapped_private)).
    pub(crate) fn placed_types(&self, class: MemoryClass) -> u32 {
        match class {
            MemoryClass::Private => 1 << self.memory_types.private | 1 << self.unmapped_private,
            MemoryClass::Shared => 1 << self.memory_types.shared,
        }
    }

    /// The memory type of the allocations of `store`.
    pub(crate) fn store_type(&self, store: memory::Store) -> u32 {
        match (store, self.buffer_memory) {
            (memory::Store::Buffers, Some(index)) => index,
            _ => self.memory_type(store.class()),
        }
    }

    /// The memory type block `memory` of the pool lies in, one that did not spill.
    pub(crate) fn block_type(&self, memory: &Memory) -> u32 {
        match self.pool.store_of(memory) {
            memory::Store::Private if !memory.host_mapped => self.unmapped_private,
            store => self.store_type(store),
        }
    }

    /// Why the driver may keep `block` compressed under a linear image and not under its buffer, or
    /// the other way ([`DriverBug::AliasCompression`]), as the metric that counts a texture over a
    /// buffer in it, one of a heap where `heap`; `None` where it may not: the row does not apply,
    /// the block is no Private one of the pool, or its memory is the host's or of the type kept for
    /// buffers alone.
    pub(crate) fn compresses_under(&self, block: &Memory, heap: bool) -> Option<Metric> {
        let compressible = block.class == MemoryClass::Private
            && block.pooled()
            && !block.spilled()
            && self.pool.store_of(block) != memory::Store::Buffers
            && self.has_bug(DriverBug::AliasCompression);
        compressible.then_some(match (self.buffer_memory, heap) {
            (None, _) => Metric::TexturesOverCompressibleNoType,
            (Some(_), true) => Metric::TexturesOverCompressibleHeap,
            (Some(_), false) => Metric::TexturesOverCompressibleBlock,
        })
    }

    /// The error an allocation of `class` in its own type is to fail with, before the driver is
    /// called: the device tests' stand-in for a full device, which only they set. A Private one
    /// fails out of device memory while [`fail_private`](crate::tests::stands::Stands::fail_private) counts, a Shared one
    /// out of host memory while [`fail_shared`](crate::tests::stands::Stands::fail_shared) does.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn fails_first(&self, class: MemoryClass) -> Option<Error> {
        let fail = |left: u32| left.checked_sub(1);
        let ordering = Ordering::Relaxed;
        let (left, result) = match class {
            MemoryClass::Private => (
                &self.stands.fail_private,
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            ),
            MemoryClass::Shared => (
                &self.stands.fail_shared,
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            ),
        };
        let failed = left.try_update(ordering, ordering, fail).is_ok();
        failed.then_some(Error::Vulkan {
            call: "vkAllocateMemory",
            result,
        })
    }

    /// For the device tests: whether a make of a buffer on memory of its own for `kind` is to fail
    /// out of device memory ([`fail_own`](crate::tests::stands::Stands::fail_own)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn fails_own(&self, kind: crate::own_buffer::OwnKind) -> bool {
        let ordering = Ordering::Relaxed;
        (self.stands.fail_own[kind.place()])
            .try_update(ordering, ordering, |left| left.checked_sub(1))
            .is_ok()
    }

    /// The count of live allocations [`memory::allocate_spilling`] holds the device to: its
    /// `maxMemoryAllocationCount`, or the device tests' lower cap where they set one
    /// ([`allocation_cap`](crate::tests::stands::Stands::allocation_cap)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn spill_max_allocations(&self) -> u32 {
        match self.stands.allocation_cap.load(Ordering::Relaxed) {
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

    /// A block of `class` for `len` bytes of the runtime's own buffers ([`Pool::take`]).
    ///
    /// Err: what [`Pool::take`] returns; [`Limit::BlockLen`](crate::Limit::BlockLen) past the
    /// device's longest allocation or buffer.
    pub(crate) fn take_memory(
        &self,
        class: MemoryClass,
        len: u64,
        site: Site,
    ) -> Result<Memory, Error> {
        self.pool
            .take(self, class, len, self.max_block_len, site, Holds::Buffers)
    }

    /// A texture block of `len` bytes, a Private block, with a place for an image that asks for
    /// `fits` ([`Pool::take`]).
    ///
    /// Err: as [`take_memory`](Self::take_memory).
    pub(crate) fn take_texture_block(&self, len: u64, fits: Fits) -> Result<Memory, Error> {
        let (class, site) = (MemoryClass::Private, Site::TextureBlock);
        (self.pool).take(
            self,
            class,
            len,
            self.max_block_len,
            site,
            Holds::Images(fits),
        )
    }

    /// A block the consumer holds a handle of. Err: [`Error::NoSuchBlock`].
    pub(crate) fn claimed(&self, id: BlockId) -> Result<Arc<memory::Block>, Error> {
        let claim = lock(&self.claims).get(&id).and_then(Weak::upgrade);
        claim
            .and_then(|claim| claim.block())
            .ok_or(Error::NoSuchBlock(id))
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
        // A program's last handle gives its count of the device back after this.
        if self.aside || self.of.is_some() {
            return;
        }
        // The last handle is gone, and the teardown starts.
        self.core.counters.fall(Gauge::HandlesOut);
        let threads = self.take_threads();
        let teardown = move |core: &Arc<Core>| {
            // Every thread is joined before anything it can reach goes: those this stop waits
            // for, and those a late quiesce left running.
            let (_, left) = halt(core, threads, None, false);
            join(core, left);
            // A reader that outlives the device finds no block from here on.
            core.addresses.close();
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
            // pipelines freed with the core, and the map keeps none a state makes from here on.
            core.kernels.close(&core.counters);
            // The kept answers of texture plans go with it.
            core.facts.clear(&core.counters);
            // So do the render pass objects it keeps.
            core.render_passes.clear();
            // So do the templates of reset commands, whose blocks hold it.
            if let Some(indirect) = &core.indirect {
                indirect.clear(core);
            }
        };
        if runs_handlers() {
            // A handler or listener dropped the last handle: this device's reaper tears down, once
            // the handler returns and its thread can end. One of another device's too: the thread
            // it runs on is all that ends that device's work, which a handler of this one still to
            // run may wait for.
            self.core.reaper.give(Job::Teardown(Box::new(teardown)));
        } else {
            teardown(&self.core);
        }
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        #[cfg(m2v_draws_checked)]
        crate::render_encoder::checked::report();
        self.wait_idle();
        // The stage entries go with the core.
        self.counters.set(Gauge::StageEntries, 0);
        self.counters.set(Gauge::StageEntryBytes, 0);
        // The runtime's threads have ended: the core is dropped only once none holds it, and with
        // it every command buffer and upload, each of which held what it used. The teardown ran
        // the consumer's unmap hook, so freeing runs none.
        self.recorders.destroy_all(&self.device, &self.counters);
        // The reaper has ended; what it was given since is freed here (a texture's place among
        // it, which may give a texture block back to the pool), and then the pools of the queues
        // still alive.
        self.reaper.drain(self);
        // SAFETY: the caches are the device's, and no creation runs: every handle is gone.
        unsafe { self.caches.close(&self.device, &self.counters) };
        for region in self.work.take_regions() {
            // SAFETY: every upload that copied through it retired, and no call reads it.
            unsafe { memory::free_loose(self, region.into_loose()) };
        }
        // The idle preprocess regions of executions that retired after the teardown's.
        if let Some(indirect) = &self.indirect {
            indirect.clear(self);
        }
        memory::free_all(self);
        #[cfg(unix)]
        self.imports.destroy(&self.device);
        self.settle.destroy(&self.device);
        self.turns.destroy(&self.device);
        self.stamps.destroy(&self.device, &self.counters);
        self.occlusion.destroy(&self.device, &self.counters);
        self.buffer_sets.destroy(&self.device, &self.counters);
        self.input_sets.destroy(&self.device, &self.counters);
        // SAFETY: the device is idle, and nothing records any more.
        unsafe { self.own.destroy(self) };
        // SAFETY: the device is idle; nothing reads the ring.
        let ring_blocks = unsafe { self.ring.destroy(&self.device) };
        let mut owned: Vec<_> = self.arrays.tables.take().collect();
        let tables = owned.len();
        owned.extend(self.zero_source.take());
        // SAFETY: the device is idle, and nothing made from it is left but these objects.
        let owned = unsafe {
            self.device.destroy_pipeline_layout(self.layout, None);
            let smaller = (self.kernel_layouts.into_iter().flatten())
                .filter(|&layout| layout != self.layout && Some(layout) != self.planes_layout);
            let others = [self.planes_layout, self.inputs_layout]
                .into_iter()
                .flatten();
            for layout in others.chain(smaller) {
                self.device.destroy_pipeline_layout(layout, None);
            }
            self.arrays.destroy(&self.device, &self.counters);
            self.done.destroy(&self.device);
            let owned = (owned.into_iter())
                .map(|own| own.destroy(&self.device))
                .count();
            self.device.destroy_device(None);
            owned
        };
        // The ring's, the zero source's and the tables' gauges fall last, once the `VkDevice` is destroyed:
        // where the block-maker thread made them, every gauge reads zero only when the teardown
        // has made its last Vulkan call, so a consumer whose last handle dropped in a handler can
        // wait for that before it exits.
        for _ in 0..ring_blocks + owned {
            self.counters.fall(Gauge::Blocks);
        }
        self.counters.fall_by(Gauge::RingBlocks, ring_blocks as u64);
        self.counters.fall_by(Gauge::IndexTables, tables as u64);
    }
}

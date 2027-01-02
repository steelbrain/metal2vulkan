//! The runtime's side: the case vocabulary on `metal2vulkan-runtime`'s public API.
//!
//! A call this side has no answer for returns [`Failure::unavailable`] with its name, so a case
//! that needs it ends refused, its row naming the call: nothing is skipped, and nothing is answered
//! for it. The rows it refuses are held to the ledger, `known-gaps-rt.tsv`
//! ([`crate::known_gaps::ledger`]). A translator refusal that names capabilities the device offers
//! is the runtime's refusal and not the venue's lack: the runtime's floor leaves them off
//! (`RtDevice::failure`).
//!
//! The runtime places a buffer where its consumer says, in a block the consumer took; this side
//! takes a block of the buffer's own length for each buffer, Shared, as a case's buffers are, and
//! the runtime zeroes it as `newBufferWithLength:options:` does. It grants itself every texture and
//! sampler index once the device is made ([`RtDevice::open`]), and gives each texture a shader
//! reaches the next texture index and each constexpr sampler the index the first state that
//! numbered its state words took, as Metal gives an equal one the same ID.
//!
//! The runtime announces no degrade notice: where a kernel's answers may differ from Metal's, its
//! state carries static precision notes ([`metal2vulkan_runtime::ComputePipelineState::precision_notes`],
//! [`metal2vulkan_runtime::RenderPipelineState::precision_notes`]), and so do a texture of a
//! block-compressed format ([`metal2vulkan_runtime::Texture::precision_note`]) and a sampler state that
//! reads an opaque-black border ([`metal2vulkan_runtime::SamplerState::precision_note`]). This side
//! announces the notes of each state its case dispatched or drew with, of each texture and
//! sampler state it made, and of each upload into a 32-bit float depth or a multisample texture's
//! 16-bit depth (`upload_note`), by the codes the suite's allowances name
//! (`metal2vulkan-degrade-<kind>`).
//!
//! A state a command of an indirect command buffer set is one of those, whether or not the command
//! runs: each is a state the CPU set, since a function that sets a command's state is the
//! translator's refusal. A command a function encodes draws or dispatches with the state the CPU
//! set on it, or with the encoder's.

use crate::case::{
    Answer, ArgumentSlot, Bindings, Failure, Handle, SamplerSpec, ShaderSource, Side,
    StageInRegion, StageInput, TextureBlit, TextureSpec, Venue,
};
use crate::command_buffer_facts::CommandBufferFacts;
use crate::device::Venues;
use crate::empty_command_buffers::{
    Alone, Behind, EmptyCommandBuffers, ARRIVAL, EMPTY, FILL, FILL_BYTES,
};
use crate::event_orders::Status;
use crate::layer_says::{Heard, Texels};
use crate::render::{copied_bytes, StepResource};
use crate::residency::Residency;
use crate::transcript::{Negative, Value};
use ash::vk;
use metal2vulkan::device::{ApiVersion, DeviceDescription, VkFeature};
use metal2vulkan::metal::PixelFormat;
use metal2vulkan_devtools::waits::{brought, process_cpu, HANGS};
use metal2vulkan_runtime as rt;
use std::collections::{BTreeSet, HashMap};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

mod api_probes;
mod argument_encoders;
mod chain_probes;
mod compute;
mod creation;
mod descriptors;
mod events;
mod fences;
pub(crate) mod fields;
mod form_probes;
mod functions;
mod handler_probes;
mod heap_sizes;
mod libraries;
mod linked_runs;
mod managed_naming;
mod memory_probes;
mod mesh;
mod open_cl;
mod order_probes;
mod program_probes;
mod queue_orders;
mod rate_maps;
mod reflection;
mod refusals;
mod render;
mod resource_probes;
mod state_facts;
mod states;
mod surface_turns;
mod table_draws;
mod tables;
mod tiled_textures;
#[cfg(all(test, m2v_cpu_icd))]
mod waits;
mod work;

/// How long a wait for a command buffer waits before the side records that it never returned, on a
/// host that does not hold the work up ([`waited_for`]).
pub(crate) const WAIT: Duration = Duration::from_secs(60);

/// The bytes the command-buffer facts' one blit fills, as the other sides fill.
const TIMED_BYTES: usize = 256;

/// The bytes the command buffer of a handler's own wait fills.
const HANDLER_FILL: usize = 64;

/// Why the command-buffer facts' queue label and getters are not this side's to answer.
const THE_CONSUMERS: &str = "a queue's label and a command buffer's device and commandQueue \
                             never reach the GPU: metal2vulkan-runtime leaves them to its consumer";

/// The command buffers a queue of this side's holds at once: `newCommandQueue`'s.
const QUEUE_COMMAND_BUFFERS: u32 = 64;

/// The runtime's device a replay runs on, with the venue it reports and the indices it hands
/// out.
pub struct RtDevice {
    device: rt::Device,
    venue: Venue,
    indices: Mutex<Indices>,
    /// What the physical device offers, as the translator's description reads it: what decides
    /// whether a refusal that names capabilities is the venue's lack or the runtime's
    /// ([`RtDevice::failure`]).
    offered: DeviceDescription,
}

impl RtDevice {
    /// The first physical device of the kind `venues` names that opens, in the order Metal's
    /// default device would take it (discrete, integrated, virtual; a CPU implementation for
    /// [`Venues::Cpu`]), with every texture and sampler index granted to this side.
    pub fn open(venues: Venues) -> Result<RtDevice, String> {
        Self::open_over(venues, None)
    }

    /// [`open`](Self::open), over the cache directory `cache` where it names one.
    pub(crate) fn open_over(
        venues: Venues,
        cache: Option<&std::path::Path>,
    ) -> Result<RtDevice, String> {
        let instance = rt::Instance::new(&[]).map_err(|error| error.to_string())?;
        let (_, raw) = instance.raw();
        let mut candidates: Vec<(u8, rt::PhysicalDevice)> = (instance.physical_devices())
            .map_err(|error| error.to_string())?
            .into_iter()
            .filter_map(|physical| {
                // SAFETY: the physical device is the instance's, which is live for the call.
                let kind =
                    unsafe { raw.get_physical_device_properties(physical.raw()) }.device_type;
                let rank = match (venues, kind) {
                    (Venues::Gpu, vk::PhysicalDeviceType::DISCRETE_GPU) => 0,
                    (Venues::Gpu, vk::PhysicalDeviceType::INTEGRATED_GPU) => 1,
                    (Venues::Gpu, vk::PhysicalDeviceType::VIRTUAL_GPU) => 2,
                    (Venues::Cpu, vk::PhysicalDeviceType::CPU) => 0,
                    _ => return None,
                };
                Some((rank, physical))
            })
            .collect();
        candidates.sort_by_key(|(rank, _)| *rank);
        let mut refused = Vec::new();
        for (_, physical) in candidates {
            let named = venue(&instance, &physical, runtime_form(true, false, true));
            // SAFETY: the physical device is the instance's, which the runtime made at its
            // floor's version.
            let offered = unsafe {
                DeviceDescription::query(
                    raw,
                    physical.raw(),
                    ApiVersion::from_packed(rt::floor::VERSION),
                )
            }
            .map_err(|error| format!("{}: {error}", named.device))?;
            let mut options = rt::DeviceOptions::default();
            options.pipeline_cache_dir = cache.map(std::path::Path::to_path_buf);
            match rt::Device::new(&physical, options) {
                Ok(device) => {
                    let features = &device.translator().profile().enabled().features;
                    let looped = features.contains(&VkFeature::AttachmentFeedbackLoopLayout);
                    let halves = features.contains(&VkFeature::ShaderFloat16);
                    let enabled: Vec<&std::ffi::CStr> = device
                        .extensions()
                        .iter()
                        .map(|name| name.as_c_str())
                        .collect();
                    let modifiers = enabled.contains(&ash::ext::image_drm_format_modifier::NAME);
                    let dma_bufs = dma_buf_surfaces(cfg!(unix), &enabled, || {
                        // SAFETY: the physical device is the instance's, which is live for the
                        // call, and the device made from it enabled the handle's extensions.
                        unsafe { exports_dma_bufs(raw, physical.raw()) }
                    });
                    let unified = (rt::floor::UNIFIED_LAYOUT_EXTENSIONS.iter())
                        .all(|name| enabled.contains(name));
                    let form = runtime_form(looped, dma_bufs, modifiers);
                    let mut venue = venue(&instance, &physical, form);
                    venue.driver.push_str(layouts_form(unified));
                    venue.driver.push_str(halves_form(halves));
                    for class in [rt::IndexClass::Texture, rt::IndexClass::Sampler] {
                        let range = class.range();
                        (device.grant_indices(class, range.start, range.end - range.start))
                            .map_err(|error| error.to_string())?;
                    }
                    return Ok(RtDevice {
                        device,
                        venue,
                        indices: Mutex::new(Indices::new()),
                        offered,
                    });
                }
                Err(why) => refused.push(format!("{}: {why}", named.device)),
            }
        }
        Err(format!(
            "no {venues:?} device opens for metal2vulkan-runtime: {}",
            refused.join("; ")
        ))
    }

    /// The venue the device reports.
    pub fn venue(&self) -> &Venue {
        &self.venue
    }

    /// The runtime's device.
    pub fn device(&self) -> &rt::Device {
        &self.device
    }

    /// The failure a typed error of the runtime is on this device. A translator refusal that names
    /// capabilities is the venue's lack only where the device offers none of its alternatives;
    /// where it offers one, the capability is one `metal2vulkan-runtime`'s floor leaves off, a typed
    /// refusal of the runtime's until a stream uses it, and the failure is the runtime's refusal.
    pub(crate) fn failure(&self, error: &rt::Error) -> Failure {
        let mut failure = Failure::of_rt(error);
        if let rt::Error::Translation {
            error: metal2vulkan::error::Error::Unsupported(unsupported),
            ..
        } = error
        {
            if offers_one(&self.offered, unsupported) {
                failure.lacks = None;
            }
        }
        failure
    }

    /// [`RtDevice::failure`] of a translator error, where the side calls the translator's library
    /// itself.
    pub(crate) fn translation_failure(&self, error: &metal2vulkan::error::Error) -> Failure {
        let mut failure = Failure::of_translation(error);
        if let metal2vulkan::error::Error::Unsupported(unsupported) = error {
            if offers_one(&self.offered, unsupported) {
                failure.lacks = None;
            }
        }
        failure
    }

    fn indices(&self) -> MutexGuard<'_, Indices> {
        self.indices.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next index of `class`, round the class's range: an object made there takes the index
    /// from an earlier one, which a case, making far fewer objects than the range holds, does not
    /// keep that long. A sampler state's range is what [`CONSTEXPR_SAMPLERS`] leaves of its class's,
    /// so the state that takes an earlier one's index is as many later whatever ran before.
    fn next_index(&self, class: rt::IndexClass) -> u32 {
        let mut indices = self.indices();
        let mut range = class.range();
        if class == rt::IndexClass::Sampler {
            range.start += CONSTEXPR_SAMPLERS;
        }
        let last = indices.last(class);
        *last = match *last + 1 {
            next if range.contains(&next) => next,
            _ => range.start,
        };
        *last
    }

    /// The next texture index ([`RtDevice::next_index`]) for a texture of `pf` and `usage` where a
    /// shader reaches it (shader read or write, the private bit `BlockWritesOnly`, which the
    /// runtime takes as a write, no bit, which it takes as every usage, or a colour render target,
    /// which a fragment function reads through its attachment), and `None` where none does, as the
    /// runtime's texture makers take an index.
    fn texture_index(&self, pf: rt::PixelFormat, usage: rt::TextureUsage) -> Option<u32> {
        let reached = rt::TextureUsage::SHADER_READ
            | rt::TextureUsage::SHADER_WRITE
            | rt::TextureUsage::BLOCK_WRITES_ONLY;
        let color_target = usage.contains(rt::TextureUsage::RENDER_TARGET)
            && !metal2vulkan::metal::format::is_depth_stencil(pf);
        (usage.is_empty() || usage.intersects(reached) || color_target)
            .then(|| self.next_index(rt::IndexClass::Texture))
    }

    /// The indices of a pipeline state's numbered samplers: a constexpr sampler takes the index
    /// its state words took first; a read's or a write's sampler takes nothing at its index.
    fn sampler_ids(&self, samplers: &[rt::NumberedSampler]) -> Vec<u32> {
        samplers
            .iter()
            .map(|sampler| match sampler {
                rt::NumberedSampler::Constexpr(words) => {
                    let constexprs = &mut self.indices().constexprs;
                    let next = rt::IndexClass::Sampler.range().start + constexprs.len() as u32;
                    let index = *constexprs.entry(*words).or_insert(next);
                    assert!(
                        index <= CONSTEXPR_SAMPLERS,
                        "the cases of one replay hold more than {CONSTEXPR_SAMPLERS} constexpr \
                         samplers"
                    );
                    index
                }
                _ => 0,
            })
            .collect()
    }
}

/// Whether `offered` holds every capability of one of the alternatives `unsupported` names: its
/// features and extensions. A property, limit, format or version is the device's own answer,
/// which device creation does not choose, and a refusal of another kind names no alternative.
pub(crate) fn offers_one(
    offered: &DeviceDescription,
    unsupported: &metal2vulkan::error::Unsupported,
) -> bool {
    use metal2vulkan::error::{Capability, Needs};
    let Needs::AnyOf(alternatives) = &unsupported.needs else {
        return false;
    };
    alternatives.iter().any(|all| {
        all.iter().all(|capability| match capability {
            Capability::Feature(feature) => offered.features.contains(feature),
            Capability::Extension(extension) => offered.extensions.contains(extension),
            _ => false,
        })
    })
}

/// How many of the sampler indices, the first of them, are the constexpr samplers' of every case the
/// side runs, a different one each.
const CONSTEXPR_SAMPLERS: u32 = 510;

/// The texture and sampler indices the side hands out: the last index of each class taken, and
/// each constexpr sampler's index by its state words.
struct Indices {
    texture: u32,
    sampler: u32,
    constexprs: HashMap<[u64; 2], u32>,
}

impl Indices {
    /// None taken. The first texture takes the index after a sampler's last, so that every case's
    /// textures have an index no sampler has: a texture's ID read as a sampler's shows.
    fn new() -> Self {
        Self {
            texture: rt::IndexClass::Sampler.range().end - 1,
            sampler: CONSTEXPR_SAMPLERS,
            constexprs: HashMap::new(),
        }
    }

    /// The last index of `class` taken.
    fn last(&mut self, class: rt::IndexClass) -> &mut u32 {
        match class {
            rt::IndexClass::Sampler => &mut self.sampler,
            _ => &mut self.texture,
        }
    }
}

/// Whether a device's surfaces are dma-bufs, decided as the runtime decides where it makes a
/// dma-buf surface (`Device::new_exported_surface` makes one only where the device exports
/// `ExportHandle::DmaBuf`): a Unix host, the handle's extensions `VK_KHR_external_memory_fd` and
/// `VK_EXT_external_memory_dma_buf` enabled, and the device's buffers of the floor's usage
/// exportable as one (`exportable`, asked only where the rest holds). On macOS no driver enables
/// `VK_EXT_external_memory_dma_buf`, and Windows is no Unix host, so neither has dma-buf surfaces.
pub(crate) fn dma_buf_surfaces(
    unix: bool,
    enabled: &[&std::ffi::CStr],
    exportable: impl FnOnce() -> bool,
) -> bool {
    let extensions = [
        ash::khr::external_memory_fd::NAME,
        ash::ext::external_memory_dma_buf::NAME,
    ];
    unix && extensions.iter().all(|name| enabled.contains(name)) && exportable()
}

/// The handles a surface of `route` is asked of a device under, in turn, of those a host has: an NT
/// handle on Windows and an fd elsewhere. A refusal names the last.
pub(crate) fn surface_handles(
    route: crate::case::SurfaceRoute,
    windows: bool,
) -> &'static [rt::ExportHandle] {
    match (windows, route) {
        (true, _) => &[rt::ExportHandle::OpaqueWin32],
        (false, crate::case::SurfaceRoute::VaApi) => {
            &[rt::ExportHandle::DmaBuf, rt::ExportHandle::OpaqueFd]
        }
        (false, crate::case::SurfaceRoute::Nvidia) => &[rt::ExportHandle::OpaqueFd],
    }
}

/// Whether `physical`'s buffers of the floor's usage (`rt::floor::BUFFER_USAGE`) export as a
/// dma-buf (`vkGetPhysicalDeviceExternalBufferProperties`), the runtime's query of the same.
///
/// # Safety
///
/// `physical` is `instance`'s, and `VK_EXT_external_memory_dma_buf` is among its extensions.
unsafe fn exports_dma_bufs(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(rt::floor::BUFFER_USAGE)
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut properties = vk::ExternalBufferProperties::default();
    // SAFETY: the caller's.
    unsafe {
        instance.get_physical_device_external_buffer_properties(physical, &info, &mut properties)
    };
    (properties.external_memory_properties)
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
}

/// The runtime's form on a device, as a venue's description names it before the driver: on a
/// device whose creation did not enable the attachment feedback loop (the translator profile's
/// enabled features lack it), the runtime reads attachments through copies and renders every pass
/// through render pass objects, and a case whose translation needs the loop lacks the feature
/// there, so the venue says so; on a device whose surfaces are dma-bufs (`dma_bufs`,
/// [`dma_buf_surfaces`]) and whose creation did not enable `VK_EXT_image_drm_format_modifier`
/// (`modifiers`), a dma-buf surface takes the copy form for the missing modifier
/// (`SurfaceCopy::NoModifier`), whose planes the CPU does not reach, so the venue says that too.
/// A device whose surfaces are no dma-bufs (macOS's, Windows') has no such form, and its venue
/// names no modifier. Each absence is a phrase of its own, joined by "and", so a ledger row can
/// name either. A ledger row of an answer only the loop gives names
/// `metal2vulkan-runtime on <driver>`, which covers the device with the loop (and format
/// modifiers, where its surfaces are dma-bufs) and not the same device without either.
pub(crate) fn runtime_form(looped: bool, dma_bufs: bool, modifiers: bool) -> String {
    let lacks: Vec<&str> = [
        (!looped, "without the attachment feedback loop"),
        (dma_bufs && !modifiers, "without format modifiers"),
    ]
    .into_iter()
    .filter_map(|(lacks, phrase)| lacks.then_some(phrase))
    .collect();
    match lacks.is_empty() {
        true => "metal2vulkan-runtime".to_owned(),
        false => format!("metal2vulkan-runtime {}", lacks.join(" and ")),
    }
}

/// What a venue's description says behind its driver of the runtime's image layouts there: where the
/// device's creation did not enable unified image layouts, images move between layouts, and a pass
/// with sample positions of its own renders no depth attachment. It stands behind the driver, where
/// the forms of [`runtime_form`] stand before it, so a row of `metal2vulkan-runtime on <driver>` and
/// the list of what the pinned lavapipe lacks (`crate::lacked_features`) cover the device with and
/// without them, and a row that names `without unified image layouts` covers every device without.
pub(crate) fn layouts_form(unified: bool) -> &'static str {
    match unified {
        true => "",
        false => ", without unified image layouts",
    }
}

/// What a venue's description says last of the runtime's `half` there: where the device's creation did
/// not enable `shaderFloat16`, a `half` is a 32-bit float rounded after each operation. It stands
/// behind the driver, as [`layouts_form`]'s phrase does, and covers venues as that one does.
pub(crate) fn halves_form(sixteen: bool) -> &'static str {
    match sixteen {
        true => "",
        false => ", without 16-bit floats",
    }
}

/// The venue of `physical`, a device of `instance`: its name, the runtime's form there (`form`,
/// [`runtime_form`]) and the driver, and the API version as Vulkan reports them, and the host's
/// vector instruction set for a CPU implementation.
fn venue(instance: &rt::Instance, physical: &rt::PhysicalDevice, form: String) -> Venue {
    let (_, raw) = instance.raw();
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    // SAFETY: the physical device is the instance's, which is live for the call.
    unsafe { raw.get_physical_device_properties2(physical.raw(), &mut properties) };
    let properties = properties.properties;
    let text = |chars: &[std::ffi::c_char]| {
        let bytes: Vec<u8> = chars
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    };
    Venue {
        device: text(&properties.device_name),
        driver: format!(
            "{} on {} {}",
            form,
            text(&driver.driver_name),
            text(&driver.driver_info)
        ),
        api: format!(
            "{}.{}",
            vk::api_version_major(properties.api_version),
            vk::api_version_minor(properties.api_version)
        ),
        lossless_compression: false,
        host: (properties.device_type == vk::PhysicalDeviceType::CPU)
            .then(crate::case::host_vector_isa),
    }
}

/// A heap as the runtime's consumer makes one: a block of the heap's size and storage, and the
/// range of it the heap is. The runtime keeps no heap object; what Metal's `MTLHeap` answers of
/// itself is the consumer's ([`heap_is_the_consumers`]).
struct RtHeap {
    block: rt::Block,
    range: rt::HeapRange,
    /// Whether the heap is a placement heap, whose buffers its calls place at an offset.
    placement: bool,
}

/// The consumer's own, for `MTLHeap`'s calls and getters and an automatic heap's suballocation:
/// the runtime keeps no heap object, and docs/runtime/DEVICE.md names the heap as the consumer's.
fn heap_is_the_consumers() -> Failure {
    Failure::named(
        "TheConsumers",
        "metal2vulkan-runtime keeps no heap object: its consumer places resources in the blocks it takes \
         and implements MTLHeap's calls and getters",
    )
}

/// A Shared block of `length` bytes for a buffer over all of it, and from which byte the runtime
/// zeroes that: from the first, but where a test brings pages of zeroes itself, whose block then moves
/// (`crate::moved_blocks`).
fn shared_block(device: &rt::Device, length: u64) -> Answer<(rt::Block, Option<u64>)> {
    #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
    if let Some(block) = crate::moved_blocks::taken(device, length)? {
        return Ok((block, None));
    }
    let block = device.take_block(rt::MemoryClass::Shared, length);
    Ok((block.map_err(|error| Failure::of_rt(&error))?, Some(0)))
}

/// `contents` of `buffer`, which the host reaches.
fn host_address(buffer: &rt::Buffer) -> Answer<std::ptr::NonNull<u8>> {
    #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
    if let Some(address) = crate::moved_blocks::contents(buffer) {
        return Ok(address);
    }
    (buffer.contents())
        .ok_or_else(|| Failure::named("NoContents", "a buffer the host does not reach"))
}

/// What `call` answers, called on a thread of its own where `elsewhere`, and waited for.
fn on_a_thread<T: Send>(elsewhere: bool, call: impl FnOnce() -> T + Send) -> T {
    match elsewhere {
        true => std::thread::scope(|threads| threads.spawn(call).join())
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
        false => call(),
    }
}

/// The runtime's side of one case.
pub struct RtSide<'a> {
    on: &'a RtDevice,
    queue: Option<rt::CommandQueue>,
    /// The queue [`Side::other_queue`] changes places with, once a case asked for one.
    other_queue: Option<rt::CommandQueue>,
    /// The queues past those two, once a call of [`Side::render_on_queues`] names one.
    more_queues: Vec<rt::CommandQueue>,
    libraries: Vec<rt::Library>,
    pipelines: Vec<rt::ComputePipelineState>,
    function_tables: Vec<rt::VisibleFunctionTable>,
    /// Each buffer, with the block it lies in, which it alone takes.
    buffers: Vec<(rt::Buffer, rt::Block)>,
    /// The blocks of the buffers the case let go of ([`crate::render::Released::Buffer`]), kept as
    /// long as the side: a consumer gives a block back once no work uses it.
    left_blocks: Vec<rt::Block>,
    /// The managed buffers, each with the block of its device copy where the device keeps one.
    managed: Vec<(Handle, Option<rt::Block>)>,
    textures: Vec<rt::Texture>,
    command_buffers: Vec<rt::CommandBuffer>,
    samplers: Vec<rt::SamplerState>,
    render_pipelines: Vec<rt::RenderPipelineState>,
    /// The reflection of each render pipeline made with one, by its handle.
    reflections: HashMap<u32, metal2vulkan::reflection::RenderPipelineReflection>,
    /// The indirect command buffers a case encoded ([`Side::indirect_command_buffer`]).
    indirect_commands: Vec<rt::IndirectCommandBuffer>,
    /// Each argument buffer that names an indirect command buffer, and that one: a dispatch over
    /// the first declares the second written, as the Metal side does.
    argument_commands: Vec<(Handle, Handle)>,
    depth_stencils: Vec<rt::DepthStencilState>,
    /// Each heap the case made, as its consumer makes one ([`Side::heap`]).
    heaps: Vec<RtHeap>,
    /// The fences the case made ([`Side::fence`]).
    fences: Vec<rt::Fence>,
    /// The fence of the command being encoded ([`crate::render::Fenced`]): its handle, and whether
    /// the encoder waits for it and updates it.
    fencing: Option<(Handle, bool, bool)>,
    /// The pipelines the case dispatched, or a command it encoded set, whose precision notes
    /// [`Side::announced`] answers.
    dispatched: BTreeSet<usize>,
    /// The render pipeline states a pass, or a command of an indirect command buffer, the case
    /// encoded set, whose precision notes [`Side::announced`] answers too.
    drawn: BTreeSet<usize>,
    /// The static notes of what a pass the case encoded set beside its pipeline states: a depth
    /// bias other than 0 (`RenderCommandEncoder::DEPTH_BIAS_NOTE`), a draw of lines or a line
    /// strip and the `Lines` fill mode (`RenderCommandEncoder::LINE_NOTE`), and each
    /// depth-stencil state's (`DepthStencilState::precision_note`); and of each texture and
    /// sampler state the case made
    /// (`Texture::precision_note`, `SamplerState::precision_note`), which [`Side::announced`]
    /// answers too.
    encoder_notes: BTreeSet<rt::PrecisionNote>,
    /// Each argument buffer the case made ([`Side::argument_buffer`]), with the textures its
    /// resource IDs name, which a dispatch that binds it makes resident.
    argument_residents: Vec<(Handle, Vec<Handle>)>,
    /// The rasterization rate maps the case made ([`Side::rate_map`]).
    rate_maps: Vec<metal2vulkan::bind::RasterizationRateMap>,
    /// The argument encoders the case made ([`Side::argument_encoder`]).
    argument_encoders: Vec<argument_encoders::ArgumentEncoder>,
    /// What the case's argument buffers name, which each pass must declare.
    residency: Residency,
    /// What the case's encoders are told, where [`RtSide::listening`] asked for it.
    heard: Option<Heard>,
    /// Each surface a texture of the case lies over ([`Side::surface_texture`]).
    surfaces: Vec<rt::Surface>,
    /// Each texture over a surface's planes the case made ([`Side::plane_texture`],
    /// [`Side::plane_target`], [`Side::plane_texture_of_usage`]), with the buffer it lies over,
    /// whose bytes [`Side::read_plane`] reads.
    plane_buffers: Vec<(Handle, Handle)>,
    /// How the passes this side encodes are cut, where a test has them cut.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) cuts: Option<crate::cut_work::Cuts>,
    /// For a test that holds the device's submit thread until the reading
    /// ([`Side::event_wait_behind_a_running_signal`]): told once each row has read what the command
    /// buffers say while the signaller runs.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) read_while_running: Option<std::sync::mpsc::Sender<()>>,
}

impl<'a> RtSide<'a> {
    /// The bytes of the arguments `slots`, eight each.
    fn argument_words(&self, slots: &[ArgumentSlot]) -> Answer<Vec<u8>> {
        let mut words = Vec::with_capacity(slots.len() * 8);
        for slot in slots {
            let word = match *slot {
                ArgumentSlot::Texture(handle) => {
                    self.held_texture(handle)?.gpu_resource_id().to_bits()
                }
                ArgumentSlot::Sampler(handle) => {
                    self.held_sampler(handle)?.gpu_resource_id().to_bits()
                }
                ArgumentSlot::Address { buffer, offset } => {
                    self.held(buffer)?.gpu_address() + offset
                }
                ArgumentSlot::Plain(word) => word,
                ArgumentSlot::Commands(handle) => self.held_commands(handle)?.gpu_resource_id(),
                ArgumentSlot::RenderPipeline(handle) => {
                    self.held_drawing(handle)?.gpu_resource_id()
                }
                ArgumentSlot::ComputePipeline(handle) => {
                    self.held_kernel(handle)?.gpu_resource_id()
                }
            };
            words.extend(word.to_le_bytes());
        }
        Ok(words)
    }

    /// A side of one case on `on`.
    pub fn new(on: &'a RtDevice) -> Self {
        Self {
            on,
            queue: None,
            other_queue: None,
            more_queues: Vec::new(),
            libraries: Vec::new(),
            pipelines: Vec::new(),
            function_tables: Vec::new(),
            buffers: Vec::new(),
            left_blocks: Vec::new(),
            managed: Vec::new(),
            textures: Vec::new(),
            command_buffers: Vec::new(),
            samplers: Vec::new(),
            render_pipelines: Vec::new(),
            reflections: HashMap::new(),
            indirect_commands: Vec::new(),
            argument_commands: Vec::new(),
            depth_stencils: Vec::new(),
            heaps: Vec::new(),
            fences: Vec::new(),
            fencing: None,
            dispatched: BTreeSet::new(),
            drawn: BTreeSet::new(),
            encoder_notes: BTreeSet::new(),
            argument_residents: Vec::new(),
            rate_maps: Vec::new(),
            argument_encoders: Vec::new(),
            residency: Residency::default(),
            heard: None,
            surfaces: Vec::new(),
            plane_buffers: Vec::new(),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            cuts: None,
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            read_while_running: None,
        }
    }

    /// This side, which keeps what the case's encoders are told ([`crate::layer_says`]).
    pub fn listening(mut self) -> Self {
        self.heard = Some(Heard::default());
        self
    }

    /// What the case's encoders were told, of a side that listens.
    pub fn heard(&self) -> Option<&Heard> {
        self.heard.as_ref()
    }

    /// Has a side that listens hear what `tell` tells it, with the textures it names.
    fn hears(&mut self, tell: impl FnOnce(&mut Heard)) {
        let Some(heard) = &mut self.heard else { return };
        let from = heard.encoders.len();
        tell(heard);
        let textures = &self.textures;
        heard.textures(from, |at| {
            let of = textures.get(at as usize)?.descriptor();
            let faces = match of.texture_type {
                rt::TextureType::Cube | rt::TextureType::CubeArray => 6,
                _ => 1,
            };
            Some(Texels {
                usage: u64::from(of.usage.as_raw()),
                format: of.pixel_format,
                levels: of.mipmap_level_count,
                slices: of.depth.max(faces * of.array_length),
                swizzled: of.swizzle != rt::TextureSwizzleChannels::DEFAULT,
            })
        });
    }

    /// Keeps `state`, the pipeline of `descriptor`.
    fn keep_kernel(
        &mut self,
        descriptor: &rt::ComputePipelineDescriptor,
        state: rt::ComputePipelineState,
    ) -> Handle {
        let handle = keep(&mut self.pipelines, state);
        if let Some(heard) = &mut self.heard {
            if let Ok(held) = descriptor.reflection(&metal2vulkan::Budget::standard()) {
                heard.kernel(handle, held.bindings());
            }
        }
        handle
    }

    /// Keeps `state`, the pipeline whose descriptor's reflection is `reflection`'s.
    fn keep_drawing(
        &mut self,
        reflection: impl FnOnce(
            &metal2vulkan::Budget,
        ) -> Result<
            metal2vulkan::reflection::RenderPipelineReflection,
            metal2vulkan::error::Error,
        >,
        fetched: Option<&rt::VertexDescriptor>,
        colors: &[Option<rt::ColorAttachmentDescriptor>],
        state: rt::RenderPipelineState,
    ) -> Handle {
        let handle = keep(&mut self.render_pipelines, state);
        if let Some(heard) = &mut self.heard {
            if let Ok(held) = reflection(&metal2vulkan::Budget::standard()) {
                let writes = colors.iter().map(|color| {
                    color
                        .as_ref()
                        .is_some_and(|color| color.write_mask.as_raw() != 0)
                });
                let lies_in = (fetched.iter())
                    .flat_map(|of| of.attributes.values())
                    .filter(|of| of.format != metal2vulkan::metal::VertexFormat::Invalid)
                    .map(|of| of.buffer_index);
                let laid_out = (fetched.iter())
                    .flat_map(|of| &of.layouts)
                    .filter(|(_, layout)| layout.stride != Some(0))
                    .map(|(index, _)| *index);
                let fetched: Vec<_> = lies_in.chain(laid_out).collect();
                heard.drawing(handle, &held, &fetched, writes.collect());
            }
        }
        handle
    }

    /// Ahead of a draw of `encoder`, whose open pass is `command_buffer`'s, of `queue`: nothing, but
    /// where a test has the side's passes cut (`crate::cut_work`). The pass then goes on in a new
    /// command buffer, which takes `command_buffer`'s place, and the one that held it is committed.
    fn ahead_of_a_draw(
        &self,
        queue: &rt::CommandQueue,
        command_buffer: &mut rt::CommandBuffer,
        encoder: &mut rt::RenderCommandEncoder,
    ) -> Answer<()> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            return cuts.cut(queue, command_buffer, encoder);
        }
        let _ = (queue, command_buffer, encoder);
        Ok(())
    }

    /// Whether the command buffers that held a pass up to a cut are committed with the case's own
    /// commit (`wait`), or at the cut: with it where the host writes, behind an encoded pass, what
    /// its draws read. A side that asks says when that commit comes, too
    /// ([`pieces_go`](Self::pieces_go), [`ahead_of_the_commits`](Self::ahead_of_the_commits)).
    fn pieces_wait(&self, wait: bool) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            cuts.wait(wait);
        }
        let _ = wait;
    }

    /// Whether a cut from here on would part an execution of indirect commands from a later change of
    /// them on the GPU, which `asked` answers where a test has the side's work cut
    /// (`crate::cut_work`): it is then kept whole while the pieces wait.
    fn parts_a_change(&self, asked: impl FnOnce() -> bool) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            cuts.parts_a_change(asked());
        }
        let _ = asked;
    }

    /// `encodes`, with none of its work cut where a test has the case's cut (`crate::cut_work`).
    fn kept_whole<T>(&mut self, encodes: impl FnOnce(&mut Self) -> T) -> T {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let cuts = self.cuts.take();
        let encoded = encodes(self);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            self.cuts = cuts;
        }
        encoded
    }

    /// How many command buffers the case's work was cut into so far, but for those it commits itself.
    fn pieces_so_far(&self) -> usize {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            return cuts.pieces_so_far();
        }
        0
    }

    /// Those of them from the place `first` on, in the order of the work: of a command buffer the case
    /// encoded since, what lies ahead of the part it commits itself.
    fn pieces_from(&self, first: usize) -> Vec<rt::CommandBuffer> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            return cuts.pieces_from(first);
        }
        let _ = first;
        Vec::new()
    }

    /// Ahead of a case's own commit: commits those that waited for it.
    fn pieces_go(&self) -> Answer<()> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            return cuts.go();
        }
        Ok(())
    }

    /// Ahead of an encoder of `command_buffer`, of `queue`, which has none open: nothing, but where a
    /// test has each encoder in a command buffer of its own (`crate::cut_work`), as for a cut pass.
    fn ahead_of_an_encoder(
        &self,
        queue: &rt::CommandQueue,
        command_buffer: &mut rt::CommandBuffer,
    ) -> Answer<()> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            return cuts.encoder(queue, command_buffer);
        }
        let _ = (queue, command_buffer);
        Ok(())
    }

    /// How many command buffers more than the case's own a queue of the case has room for: none, but
    /// where a test has the case's work cut into more than the case made.
    fn room_of_the_cuts(&self) -> u32 {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if self.cuts.is_some() {
            return crate::cut_work::WAITING;
        }
        0
    }

    /// Ahead of the commits of a case's command buffers: commits the pieces that waited for them
    /// ([`pieces_go`](Self::pieces_go)). Where a test has the case's blocks moved
    /// (`crate::moved_blocks`), they move first.
    fn ahead_of_the_commits(&self) -> Answer<()> {
        #[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
        crate::moved_blocks::ahead_of_the_commits(&self.on.device)?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            cuts.commits();
        }
        self.pieces_go()
    }

    /// The command buffer whose status and error are `command_buffer`'s, which returned from its
    /// wait: itself, or the one of the pieces it was cut into that ended with an error.
    fn stands_for(&self, command_buffer: &rt::CommandBuffer) -> rt::CommandBuffer {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(failed) = (self.cuts.as_ref()).and_then(crate::cut_work::Cuts::failed) {
            return failed;
        }
        command_buffer.clone()
    }

    /// Whether a list of commands is encoded on a thread of its own, which commits none of it: where
    /// a test has the case's work encoded elsewhere (`crate::cut_work`).
    fn encodes_elsewhere(&self) -> bool {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        return self
            .cuts
            .as_ref()
            .is_some_and(crate::cut_work::Cuts::elsewhere);
        #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
        false
    }

    /// Behind the encoding of a `command_buffer` the case commits after others it still encodes: where
    /// a test has their passes cut, it takes its place in its queue now, ahead of the pieces of those,
    /// as its commit ahead of theirs would give it.
    fn takes_its_place(&self, command_buffer: &rt::CommandBuffer) -> Answer<()> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            return cuts.takes_its_place(command_buffer);
        }
        let _ = command_buffer;
        Ok(())
    }

    /// [`ahead_of_a_draw`](Self::ahead_of_a_draw), ahead of each `step` of a pass, or of its end:
    /// which of them are cut is the test's.
    fn ahead_of_a_step(
        &self,
        queue: &rt::CommandQueue,
        command_buffer: &mut rt::CommandBuffer,
        encoder: &mut rt::RenderCommandEncoder,
        step: Option<&crate::render::RenderStep>,
    ) -> Answer<()> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if let Some(cuts) = &self.cuts {
            return match cuts.takes(step) {
                true => cuts.cut(queue, command_buffer, encoder),
                false => Ok(()),
            };
        }
        let _ = (queue, command_buffer, encoder, step);
        Ok(())
    }

    /// The case's queue, made at its first use.
    fn queue(&mut self) -> Answer<&rt::CommandQueue> {
        if self.queue.is_none() {
            let room = QUEUE_COMMAND_BUFFERS + self.room_of_the_cuts();
            let queue =
                (self.on.device.new_command_queue(room)).map_err(|error| Failure::of_rt(&error))?;
            self.queue = Some(queue);
        }
        Ok(self.queue.as_ref().expect("made above"))
    }

    /// Keep `texture` as the case's, with the static note it carries (`Texture::precision_note`:
    /// the device's decode of a block-compressed format), which [`Side::announced`] answers.
    fn keep_texture(&mut self, texture: rt::Texture) -> Handle {
        self.encoder_notes.extend(texture.precision_note());
        keep(&mut self.textures, texture)
    }

    /// `replace_region` of `bytes` into `texture`, with its static note where it reaches a 32-bit
    /// float depth ([`upload_note`]), which [`Side::announced`] answers.
    fn replace(
        &mut self,
        texture: &rt::Texture,
        (region, level, slice): (rt::Region, u32, u32),
        bytes: &[u8],
        pitches: (u64, u64),
    ) -> Answer<()> {
        (texture.replace_region(region, level, slice, bytes.into(), pitches.0, pitches.1))
            .map_err(|error| Failure::of_rt(&error))?;
        let note = upload_note(texture, rt::BlitOption::None);
        self.encoder_notes.extend(note);
        Ok(())
    }

    fn held(&self, handle: Handle) -> Answer<&rt::Buffer> {
        (self.buffers.get(handle.0 as usize))
            .map(|(buffer, _)| buffer)
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("buffer {}", handle.0)))
    }

    fn held_fence(&self, handle: Handle) -> Answer<&rt::Fence> {
        (self.fences.get(handle.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("fence {}", handle.0)))
    }

    /// `call` of the fence the encoder of the command being encoded waits for, where it does.
    fn waits(&self, call: impl FnOnce(&rt::Fence) -> Result<(), rt::Error>) -> Answer<()> {
        match self.fencing {
            Some((fence, true, _)) => {
                call(self.held_fence(fence)?).map_err(|error| Failure::of_rt(&error))
            }
            _ => Ok(()),
        }
    }

    /// `call` of the fence it updates, where it does.
    fn updates(&self, call: impl FnOnce(&rt::Fence) -> Result<(), rt::Error>) -> Answer<()> {
        match self.fencing {
            Some((fence, _, true)) => {
                call(self.held_fence(fence)?).map_err(|error| Failure::of_rt(&error))
            }
            _ => Ok(()),
        }
    }

    fn held_heap(&self, handle: Handle) -> Answer<&RtHeap> {
        (self.heaps.get(handle.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("heap {}", handle.0)))
    }

    fn held_texture(&self, handle: Handle) -> Answer<&rt::Texture> {
        (self.textures.get(handle.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("texture {}", handle.0)))
    }

    fn held_kernel(&self, handle: Handle) -> Answer<&rt::ComputePipelineState> {
        (self.pipelines.get(handle.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("pipeline {}", handle.0)))
    }

    fn held_drawing(&self, handle: Handle) -> Answer<&rt::RenderPipelineState> {
        (self.render_pipelines.get(handle.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("render pipeline {}", handle.0)))
    }

    fn held_library(&self, handle: Handle) -> Answer<&rt::Library> {
        (self.libraries.get(handle.0 as usize))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("library {}", handle.0)))
    }

    /// A compute command buffer of `pipeline` with `bindings` at index 0 up, `dispatch` encoded
    /// into it, committed.
    fn encode(
        &mut self,
        pipeline: Handle,
        bindings: &Bindings<'_>,
        dispatch: impl FnOnce(&mut rt::ComputeCommandEncoder) -> Result<(), rt::Error>,
    ) -> Answer<Handle> {
        let at = pipeline.0 as usize;
        let state = (self.pipelines.get(at))
            .ok_or_else(|| Failure::named("NoSuchHandle", format!("pipeline {at}")))?
            .clone();
        let buffers = (bindings.buffers.iter())
            .map(|&handle| self.held(handle).cloned())
            .collect::<Answer<Vec<rt::Buffer>>>()?;
        let textures = (bindings.textures.iter())
            .map(|&handle| self.held_texture(handle).cloned())
            .collect::<Answer<Vec<rt::Texture>>>()?;
        let samplers = (bindings.samplers.iter())
            .map(|&handle| {
                (self.samplers.get(handle.0 as usize).cloned())
                    .ok_or_else(|| Failure::named("NoSuchHandle", format!("sampler {}", handle.0)))
            })
            .collect::<Answer<Vec<rt::SamplerState>>>()?;
        // The textures the bound argument buffers name: Metal keeps a resource a kernel reaches
        // through an argument buffer resident only where the encoder was told so.
        let resident = (self.argument_residents.iter())
            .filter(|(buffer, _)| bindings.buffers.contains(buffer))
            .flat_map(|(_, textures)| textures.iter())
            .map(|&handle| self.held_texture(handle).cloned())
            .collect::<Answer<Vec<rt::Texture>>>()?;
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
        let mut encoder =
            (command_buffer.compute_command_encoder(rt::DispatchType::Serial)).map_err(of_rt)?;
        encoder.set_compute_pipeline_state(&state).map_err(of_rt)?;
        for (index, buffer) in buffers.iter().enumerate() {
            (encoder.set_buffer(Some(buffer), 0, index as u32)).map_err(of_rt)?;
        }
        for (index, texture) in textures.iter().enumerate() {
            (encoder.set_texture(Some(texture), index as u32)).map_err(of_rt)?;
        }
        for (index, sampler) in samplers.iter().enumerate() {
            (encoder.set_sampler_state(Some(sampler), index as u32)).map_err(of_rt)?;
        }
        for texture in &resident {
            (encoder.use_resource(rt::Resource::Texture(texture), rt::ResourceUsage::READ))
                .map_err(of_rt)?;
        }
        dispatch(&mut encoder).map_err(of_rt)?;
        encoder.end_encoding();
        command_buffer.commit().map_err(of_rt)?;
        self.dispatched.insert(at);
        Ok(keep(&mut self.command_buffers, command_buffer))
    }
}

/// The layout of a copy of `size` texels between `texture` and `buffer`, from `offset` on.
///
/// Err: where the buffer does not hold its rows ([`copied_bytes`]).
fn rows_layout(
    texture: &rt::Texture,
    size: [u32; 2],
    row_pitch: u32,
    buffer: &rt::Buffer,
    offset: u64,
) -> Answer<rt::BufferLayout> {
    let format = texture.descriptor().pixel_format.as_raw();
    Ok(rt::BufferLayout {
        offset,
        bytes_per_row: row_pitch.into(),
        bytes_per_image: copied_bytes(format, size, row_pitch, offset, buffer.length())?,
    })
}

/// The static note of an upload into `texture` of `option`, where it reaches a 32-bit float depth:
/// `Depth32Float`'s, or `Depth32Float_Stencil8`'s under its depth option
/// ([`rt::Texture::FLOAT_DEPTH_UPLOAD_NOTE`]); or the 16-bit depth of a multisample texture, which
/// the runtime's own draw writes ([`rt::Texture::SAMPLE_DEPTH_COPY_NOTE`]).
fn upload_note(texture: &rt::Texture, option: rt::BlitOption) -> Option<rt::PrecisionNote> {
    let d = texture.descriptor();
    let pixel_format = d.pixel_format;
    if pixel_format == PixelFormat::Depth16Unorm && d.sample_count > 1 {
        return Some(rt::Texture::SAMPLE_DEPTH_COPY_NOTE);
    }
    let depth = pixel_format == PixelFormat::Depth32Float
        || (pixel_format == PixelFormat::Depth32FloatStencil8
            && option == rt::BlitOption::DepthFromDepthStencil);
    depth.then_some(rt::Texture::FLOAT_DEPTH_UPLOAD_NOTE)
}

/// `value` kept in `kept`, by its handle.
fn keep<T>(kept: &mut Vec<T>, value: T) -> Handle {
    kept.push(value);
    Handle(u32::try_from(kept.len() - 1).expect("fewer than 2^32 objects"))
}

/// Host nanoseconds as Metal's seconds.
fn seconds(nanos: u64) -> f64 {
    nanos as f64 / 1e9
}

/// A command buffer's kernel times, in seconds.
fn kernel_times(command_buffer: &rt::CommandBuffer) -> [f64; 2] {
    [
        seconds(command_buffer.kernel_start_time()),
        seconds(command_buffer.kernel_end_time()),
    ]
}

/// A command buffer's GPU times, in seconds.
fn gpu_times(command_buffer: &rt::CommandBuffer) -> [f64; 2] {
    [
        seconds(command_buffer.gpu_start_time()),
        seconds(command_buffer.gpu_end_time()),
    ]
}

/// What a view the runtime does not make answers: nil where the consumer answers nil, as Metal's
/// creator does, else the refusal.
fn viewed(error: rt::Error) -> Failure {
    match error {
        rt::Error::Refused(rt::Refusal::MemorylessView) => Failure::named("Nil", error.to_string()),
        error => Failure::of_rt(&error),
    }
}

/// The status word once `command_buffer`'s wait returned, or `None` where it did not within
/// `bound`; the refusal's text where the runtime refused the wait. A host that holds up the work this
/// process still does, as a CPU device's is, gets longer ([`brought`]).
pub(crate) fn waited_for(command_buffer: &rt::CommandBuffer, bound: Duration) -> Option<String> {
    waited_within(command_buffer, (bound, HANGS))
}

/// [`waited_for`] with [`brought`]'s limits. The runtime's wait has no bound, so it runs on a thread
/// of its own, which a wait that never returns leaves behind.
fn waited_within(
    command_buffer: &rt::CommandBuffer,
    limits: (Duration, Duration),
) -> Option<String> {
    let (sent, received) = mpsc::channel();
    let waiting = command_buffer.clone();
    std::thread::spawn(move || {
        let word = match waiting.wait_until_completed() {
            Ok(()) => format!("{:?}", waiting.status()),
            Err(error) => error.to_string(),
        };
        let _ = sent.send(word);
    });
    let word = brought(&received, limits, process_cpu).ok()?;
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    crate::cut_work::goes_on();
    Some(word)
}

/// The runtime's descriptor of a query, each field as the query states it, a zero included, so
/// that what Metal refuses of it the runtime is asked too.
fn queried(query: &crate::texture_query::HeapTextureQuery) -> rt::TextureDescriptor {
    let [width, height, depth] = query.size;
    let mut d = rt::TextureDescriptor::new(query.texture_type, query.format, width, height);
    d.depth = depth;
    d.mipmap_level_count = query.levels;
    d.sample_count = query.samples;
    d.array_length = query.array_length;
    d.usage = query.usage;
    d.storage_mode = work::storage_mode(query.storage);
    d
}

/// What a texture the runtime made answers of itself, read of its descriptor: each `MTLTexture`
/// getter the runtime's descriptor states, and at `cpuCacheMode`, `hazardTrackingMode` and
/// `allowGPUOptimizedContents`, which it does not, the consumer's own.
fn texture_facts(texture: &rt::Texture) -> crate::buffer_texture::BufferTextureFacts {
    let d = texture.descriptor();
    let consumers = || {
        Failure::named(
            "TheConsumers",
            "metal2vulkan-runtime's TextureDescriptor states no cpuCacheMode, hazardTrackingMode or \
             allowGPUOptimizedContents: its consumer implements them",
        )
        .recorded()
    };
    crate::buffer_texture::BufferTextureFacts {
        texture_type: u64::from(d.texture_type.as_raw()),
        pixel_format: u64::from(d.pixel_format.as_raw()),
        width: d.width.into(),
        height: d.height.into(),
        depth: d.depth.into(),
        mipmap_level_count: d.mipmap_level_count.into(),
        array_length: d.array_length.into(),
        sample_count: d.sample_count.into(),
        usage: u64::from(d.usage.as_raw()),
        storage_mode: storage_mode(d.storage_mode),
        cpu_cache_mode: consumers(),
        hazard_tracking_mode: consumers(),
        gpu_optimized: consumers(),
    }
}

/// `MTLStorageMode`'s raw value of `mode`.
fn storage_mode(mode: rt::StorageMode) -> u64 {
    match mode {
        rt::StorageMode::Shared => 0,
        rt::StorageMode::Managed => 1,
        rt::StorageMode::Private => 2,
        rt::StorageMode::Memoryless => 3,
    }
}

/// The consumer's own, for `MTLResource`'s getters but `storageMode`: the runtime keeps no label,
/// device, CPU cache or hazard tracking mode, option word or heap on a buffer or texture, and its
/// consumer keeps what it made each with and where it placed it.
fn resource_is_the_consumers() -> Failure {
    Failure::named(
        "TheConsumers",
        "metal2vulkan-runtime keeps no label, device, cpuCacheMode, hazardTrackingMode, resourceOptions, \
         heap, heapOffset or isAliasable of a resource: its consumer keeps what it made each with \
         and where it placed it",
    )
}

/// [`waited_for`] within [`ARRIVAL`], as a status.
fn waited(command_buffer: &rt::CommandBuffer) -> Status {
    waited_for(command_buffer, ARRIVAL).map_or(Status::NeverSettled, Status::read)
}

impl Side for RtSide<'_> {
    fn venue(&self) -> Venue {
        self.on.venue.clone()
    }

    fn library(&mut self, source: &ShaderSource<'_>) -> Answer<Handle> {
        let library = rt::Library::from_air(source.bitcode)
            .map_err(|error| self.on.translation_failure(&error))?;
        Ok(keep(&mut self.libraries, library))
    }

    fn compute_pipeline(&mut self, library: Handle, entry: &str) -> Answer<Handle> {
        let function = (self.held_library(library)?.function(entry))
            .map_err(|error| self.on.translation_failure(&error))?;
        let descriptor = rt::ComputePipelineDescriptor::new(rt::StageSource::Function(
            rt::FunctionDescriptor::new(function),
        ));
        let on = self.on;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(self.keep_kernel(&descriptor, state))
    }

    fn compute_pipeline_with_constants(
        &mut self,
        library: Handle,
        entry: &str,
        constants: &[crate::function_facts::ConstantValue],
    ) -> Answer<Handle> {
        let function = (self.held_library(library)?.function(entry))
            .map_err(|error| self.on.translation_failure(&error))?;
        let mut function = rt::FunctionDescriptor::new(function);
        function.constants = crate::function_facts::constant_values(constants);
        let descriptor = rt::ComputePipelineDescriptor::new(rt::StageSource::Function(function));
        let on = self.on;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(self.keep_kernel(&descriptor, state))
    }

    fn compute_pipeline_with_constants_and_stage_input(
        &mut self,
        library: Handle,
        entry: &str,
        constants: &[crate::function_facts::ConstantValue],
        stage_input: &StageInput,
    ) -> Answer<Handle> {
        let function = (self.held_library(library)?.function(entry))
            .map_err(|error| self.on.translation_failure(&error))?;
        let mut function = rt::FunctionDescriptor::new(function);
        function.constants = crate::function_facts::constant_values(constants);
        let mut descriptor =
            rt::ComputePipelineDescriptor::new(rt::StageSource::Function(function));
        descriptor.stage_input = Some(fields::stage_input_descriptor(stage_input));
        let on = self.on;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(self.keep_kernel(&descriptor, state))
    }

    fn argument_buffer_length(
        &mut self,
        library: Handle,
        entry: &str,
        buffer_index: u32,
    ) -> Answer<u64> {
        Ok((self.argument_layout(library, entry, buffer_index)?).encoded_length)
    }

    fn argument_encoder(
        &mut self,
        library: Handle,
        entry: &str,
        buffer_index: u32,
    ) -> Answer<Handle> {
        self.encoder_of_a_function(library, entry, buffer_index)
    }

    fn argument_encoder_with_arguments(
        &mut self,
        arguments: &[crate::argument_encoders::ArgumentDescriptorSpec],
    ) -> Answer<Handle> {
        self.encoder_of_descriptors(arguments)
    }

    fn argument_encoder_facts(
        &mut self,
        encoder: Handle,
        _label: &str,
    ) -> Answer<crate::argument_encoders::EncoderFacts> {
        self.encoder_facts(encoder)
    }

    fn set_argument_buffer(
        &mut self,
        encoder: Handle,
        buffer: Handle,
        offset: u64,
        element: Option<u64>,
    ) -> Answer<()> {
        self.aim_encoder(encoder, buffer, offset, element)
    }

    fn nested_argument_encoder(&mut self, encoder: Handle, index: u32) -> Answer<Option<Handle>> {
        self.nested_encoder(encoder, index)
    }

    fn constant_data_offset(&mut self, encoder: Handle, index: u32) -> Answer<u64> {
        self.constant_offset(encoder, index)
    }

    fn encode_argument(
        &mut self,
        encoder: Handle,
        write: &crate::argument_encoders::ArgumentWrite,
    ) -> Answer<()> {
        self.encode_write(encoder, write)
    }

    fn rate_map(&mut self, request: &crate::case::RateMapRequest<'_>) -> Answer<Handle> {
        self.compiled_rate_map(request)
    }

    fn rate_map_facts(&mut self, map: Handle, layers: &[u64]) -> Answer<crate::case::RateMapFacts> {
        self.facts_of_a_rate_map(map, layers)
    }

    fn copy_rate_map_parameters(&mut self, map: Handle, into: Handle, offset: u64) -> Answer<()> {
        work::write_at(
            self.held(into)?,
            offset,
            &self.held_rate_map(map)?.to_bytes(),
        )
    }

    fn rate_map_coordinates(
        &mut self,
        map: Handle,
        probes: &[crate::case::CoordinateProbe],
    ) -> Answer<Vec<crate::case::MappedCoordinates>> {
        self.mapped_coordinates(map, probes)
    }

    fn rate_map_device_is_the_sides(&mut self, _map: Handle) -> Answer<bool> {
        Err(Failure::unavailable("device"))
    }

    fn pipeline_both_paths(
        &mut self,
        library: Handle,
        form: &crate::pipeline_handlers::Form<'_>,
    ) -> Answer<crate::pipeline_handlers::BothPaths> {
        self.both_paths(library, form)
    }

    fn compute_pipeline_linking(
        &mut self,
        library: Handle,
        entry: &str,
        linking: &crate::case::Linking<'_>,
    ) -> Answer<Handle> {
        let on = self.on;
        let mut linked = metal2vulkan::pipeline::LinkedFunctions::new();
        for (defining, names) in linking.parts() {
            for name in names {
                let function = (self.held_library(defining)?.function(name))
                    .map_err(|error| on.translation_failure(&error))?;
                linked = linked.with_function(function);
            }
        }
        let function = (self.held_library(library)?.function(entry))
            .map_err(|error| on.translation_failure(&error))?;
        let mut function = rt::FunctionDescriptor::new(function).with_linked(linked);
        if let Some(values) = linking.constants {
            function.constants = crate::function_facts::constant_values(values);
        }
        let mut descriptor =
            rt::ComputePipelineDescriptor::new(rt::StageSource::Function(function));
        descriptor.max_call_stack_depth = linking.depth;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(self.keep_kernel(&descriptor, state))
    }

    fn function_table(
        &mut self,
        pipeline: Handle,
        functions: Handle,
        entries: &[Option<&str>],
    ) -> Answer<Handle> {
        let on = self.on;
        let state = self.held_pipeline(pipeline)?;
        let defining = self.held_library(functions)?;
        let descriptor = rt::VisibleFunctionTableDescriptor::new(entries.len() as u64);
        let table =
            (state.new_visible_function_table(&descriptor)).map_err(|error| on.failure(&error))?;
        for (at, name) in (0..).zip(entries) {
            let handle = match name {
                None => None,
                Some(name) => {
                    let function = defining.function(name);
                    let function = function.map_err(|error| on.translation_failure(&error))?;
                    let linked = metal2vulkan::pipeline::LinkedFunction::new(function);
                    let handle = state.function_handle(&linked);
                    let absent = || Failure::named("FunctionHandle", (*name).to_owned());
                    Some(handle.ok_or_else(absent)?)
                }
            };
            (table.set_function(handle, at)).map_err(|error| on.failure(&error))?;
        }
        Ok(keep(&mut self.function_tables, table))
    }

    fn compute_pipeline_loading(
        &mut self,
        caller: &ShaderSource<'_>,
        exporter: &ShaderSource<'_>,
        call_stack: u32,
    ) -> Answer<Handle> {
        use metal2vulkan::library::DynamicLibrary;
        // The name the caller's linker wrote into its module's table.
        const INSTALL_NAME: &str = "/metal2vulkan/conformance/libdynamic_functions.metallib";
        let on = self.on;
        let library = |source: &ShaderSource<'_>, install_name, dependencies: &[&str]| {
            // 2 is a kernel's metallib `TYPE` code.
            let entries = [(source.entry, 2)];
            let bytes =
                crate::archives::container(source.bitcode, &entries, install_name, dependencies);
            rt::Library::parse(&bytes)
        };
        let exported = library(exporter, Some(INSTALL_NAME), &[])
            .and_then(|library| DynamicLibrary::new(library, &metal2vulkan::Budget::standard()))
            .map_err(|error| on.translation_failure(&error))?;
        let function = library(caller, None, &[INSTALL_NAME])
            .and_then(|library| library.function(caller.entry))
            .map_err(|error| on.translation_failure(&error))?;
        let libraries = metal2vulkan::pipeline::DynamicLibraries::new()
            .with_preloaded(exported.clone())
            .with_loaded(INSTALL_NAME, exported);
        let mut descriptor = rt::ComputePipelineDescriptor::new(rt::StageSource::Function(
            rt::FunctionDescriptor::new(function).with_libraries(libraries),
        ));
        descriptor.max_call_stack_depth = call_stack;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(self.keep_kernel(&descriptor, state))
    }

    fn static_threadgroup_memory_length(&mut self, pipeline: Handle) -> Answer<u64> {
        let state = self.held_pipeline(pipeline)?;
        Ok(u64::from(state.static_threadgroup_memory_length()))
    }

    fn compute_pipeline_facts(
        &mut self,
        state: Handle,
        imageblock: [u32; 3],
    ) -> Answer<crate::pipeline_facts::ComputeStateFacts> {
        self.compute_state_facts(state, imageblock)
    }

    fn render_pipeline_facts(
        &mut self,
        state: Handle,
        imageblock: [u32; 3],
    ) -> Answer<crate::pipeline_facts::RenderStateFacts> {
        self.render_state_facts(state, imageblock)
    }

    fn buffer(&mut self, bytes: &[u8]) -> Answer<Handle> {
        let handle = self.zeroed_buffer(bytes.len())?;
        let contents = host_address(self.held(handle)?)?;
        // SAFETY: the buffer was just made with at least `bytes.len()` bytes, the host reaches
        // them, and no command uses it yet.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len()) };
        Ok(handle)
    }

    fn zeroed_buffer(&mut self, length: usize) -> Answer<Handle> {
        let length = length.max(1) as u64;
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let (block, zeroes) = shared_block(&self.on.device, length)?;
        let buffer = (self.on.device.new_buffer(block.id, 0, length, zeroes)).map_err(of_rt)?;
        Ok(keep(&mut self.buffers, (buffer, block)))
    }

    fn buffer_of_address(&mut self, of: Handle) -> Answer<Handle> {
        let address: u64 = self.held(of)?.gpu_address();
        self.buffer(&address.to_le_bytes())
    }

    /// `newBufferWithBytesNoCopy:length:options:deallocator:` of writable pages: the runtime's
    /// import of them (`Device::import_host_memory`), whose release unmaps them once the runtime
    /// frees the memory, and a buffer over the whole block, its bytes the pages' own. Metal's
    /// private read-only bit (`MTLResourceOptions` bit 24) has no counterpart in the runtime, so
    /// that form answers its call unavailable.
    fn managed_buffer(&mut self, length: usize) -> Answer<Handle> {
        let (buffer, blocks) = work::buffer_of(
            self.on,
            length as u64,
            crate::texture_query::Storage::Managed,
        )?;
        let mut blocks = blocks.into_iter();
        let bytes = (blocks.next())
            .ok_or_else(|| Failure::named("NoBlock", "a managed buffer lies in none"))?;
        let handle = keep(&mut self.buffers, (buffer, bytes));
        self.managed.push((handle, blocks.next()));
        Ok(handle)
    }

    fn private_buffer(&mut self, length: usize) -> Answer<Handle> {
        let length = length.max(1) as u64;
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let block = (self.on.device.take_block(rt::MemoryClass::Private, length)).map_err(of_rt)?;
        let buffer = (self.on.device.new_buffer(block.id, 0, length, Some(0))).map_err(of_rt)?;
        Ok(keep(&mut self.buffers, (buffer, block)))
    }

    fn host_buffer(&mut self, spec: &crate::host_pages::HostBufferSpec) -> Answer<Handle> {
        if let Some(why) = spec.unmappable() {
            return Err(Failure::named("UnmappableHostBuffer", why));
        }
        if spec.read_only {
            return Err(Failure::unavailable(
                "newBufferWithBytesNoCopy:length:options:deallocator: with MTLResourceOptions bit 24",
            ));
        }
        let length = usize::try_from(spec.bytes)
            .map_err(|_| Failure::named("UnmappableHostBuffer", "more bytes than a usize"))?;
        let pages = crate::host_pages::HostPages::of(length, spec.pattern)
            .ok_or_else(|| Failure::named("MmapFailed", format!("{length} bytes")))?;
        let pointer = pages.pointer();
        let release: Box<dyn FnOnce() + Send> = Box::new(move || drop(pages));
        // SAFETY: the pages are this side's own mapping of `length` readable and writable bytes.
        // The release owns them and unmaps them only once the runtime freed the import, or at
        // once where the import fails, and nothing maps them anew meanwhile.
        let imported =
            unsafe { (self.on.device).import_host_memory(pointer, spec.bytes, Some(release)) };
        let (block, _) = imported.map_err(|error| self.on.failure(&error))?;
        let buffer = (self.on.device.new_buffer(block.id, 0, spec.bytes, None))
            .map_err(|error| self.on.failure(&error))?;
        Ok(keep(&mut self.buffers, (buffer, block)))
    }

    fn read_texture_over(
        &mut self,
        texture: Handle,
        size: [u32; 2],
        row_pitch: u32,
        before: &[u8],
    ) -> Answer<Vec<u8>> {
        let wanted = row_pitch as usize * size[1] as usize;
        if before.len() != wanted {
            return Err(Failure::named(
                "TooFewBytes",
                format!(
                    "{} bytes before the read, and it reads {wanted}",
                    before.len()
                ),
            ));
        }
        let texture = self.held_texture(texture)?;
        let mut bytes = before.to_vec();
        let region = rt::Region {
            origin: [0, 0, 0],
            size: [size[0], size[1], 1],
        };
        (texture.get_bytes(&mut bytes, row_pitch.into(), 0, region, 0, 0))
            .map_err(|error| Failure::of_rt(&error))?;
        Ok(bytes)
    }

    fn read_texture_slice(
        &mut self,
        texture: Handle,
        at: crate::render::ReadAt,
        size: [u32; 2],
        row_pitch: u32,
    ) -> Answer<Vec<u8>> {
        let texture = self.held_texture(texture)?;
        let mut bytes = vec![0; row_pitch as usize * size[1] as usize];
        let region = rt::Region {
            origin: [0, 0, at.depth_plane],
            size: [size[0], size[1], 1],
        };
        (texture.get_bytes(&mut bytes, row_pitch.into(), 0, region, at.level, at.slice))
            .map_err(|error| Failure::of_rt(&error))?;
        Ok(bytes)
    }

    /// `newTextureWithDescriptor:` of the query, kept, and what it answers of itself
    /// (`texture_facts`).
    fn queried_texture_facts(
        &mut self,
        query: &crate::texture_query::HeapTextureQuery,
    ) -> Answer<Option<crate::buffer_texture::BufferTextureFacts>> {
        let descriptor = queried(query);
        let index = (self.on).texture_index(descriptor.pixel_format, descriptor.usage);
        let texture = work::texture_of(self.on, &descriptor, index)?;
        let facts = texture_facts(&texture);
        self.keep_texture(texture);
        Ok(Some(facts))
    }

    /// `newTextureWithDescriptor:offset:bytesPerRow:` on a buffer of the request's length and
    /// storage, in blocks of its own, and what the texture answers of itself
    /// (`texture_facts`). The texture is kept; it holds the buffer, and the buffer its blocks'
    /// memory, as the runtime's `Buffer::new_texture` says.
    fn buffer_texture(
        &mut self,
        request: &crate::buffer_texture::BufferTextureRequest,
    ) -> Answer<crate::buffer_texture::BufferTextureFacts> {
        let (buffer, _blocks) =
            work::buffer_of(self.on, request.buffer_length, request.buffer_storage)?;
        let descriptor = queried(&request.descriptor);
        let index = (self.on).texture_index(descriptor.pixel_format, descriptor.usage);
        let made = buffer.new_texture(&descriptor, index, request.offset, request.bytes_per_row);
        let texture = made.map_err(|error| Failure::of_rt(&error))?;
        let facts = texture_facts(&texture);
        self.keep_texture(texture);
        Ok(facts)
    }

    /// The runtime's answer, held to the property the side's `heap_sizes` states before it is
    /// answered: the numbers are the device's own, which the cases do not compare with Metal's on
    /// this side.
    fn heap_texture_size_and_align(
        &mut self,
        query: &crate::texture_query::HeapTextureQuery,
    ) -> Answer<crate::texture_query::SizeAndAlign> {
        let descriptor = queried(query);
        let sized = (self.on.device.heap_texture_size_and_align(&descriptor))
            .map_err(|error| Failure::of_rt(&error))?;
        let queue = self.queue()?.clone();
        heap_sizes::hold(self.on, &queue, query, &descriptor, sized)?;
        Ok(crate::texture_query::SizeAndAlign {
            size: sized.size,
            align: sized.align,
        })
    }

    /// The runtime's own answer, which reads none of the query's option bits.
    fn heap_buffer_size_and_align(
        &mut self,
        query: &crate::device_queries::HeapBufferQuery,
    ) -> Answer<crate::texture_query::SizeAndAlign> {
        let sized = (self.on.device).heap_buffer_size_and_align(query.length, query.options);
        Ok(crate::texture_query::SizeAndAlign {
            size: sized.size,
            align: sized.align,
        })
    }

    fn default_sample_positions(&mut self, count: u32) -> Answer<Vec<[f32; 2]>> {
        let positions = (self.on.device.default_sample_positions(count))
            .map_err(|error| Failure::of_rt(&error))?;
        Ok(positions.iter().map(|at| [at.x, at.y]).collect())
    }

    /// Whether `newTextureWithDescriptor:` of the query makes a texture, at the next texture index
    /// where a shader reaches it. The runtime answers no texture Metal answers nil for: what it
    /// does not make is its typed error, recorded as the failure it is.
    fn makes_texture(&mut self, query: &crate::texture_query::HeapTextureQuery) -> Answer<bool> {
        let descriptor = queried(query);
        let index = (self.on).texture_index(descriptor.pixel_format, descriptor.usage);
        let texture = work::texture_of(self.on, &descriptor, index)?;
        self.encoder_notes.extend(texture.precision_note());
        Ok(true)
    }

    fn fence(&mut self) -> Answer<Handle> {
        let fence = self.on.device.new_fence();
        Ok(keep(&mut self.fences, fence))
    }

    /// `newHeapWithDescriptor:` as the runtime's consumer makes a heap: a block of the heap's size
    /// and storage. The descriptor's CPU cache and hazard tracking modes are the consumer's own,
    /// which the runtime's blocks state neither of.
    fn heap(&mut self, spec: &crate::heap_query::HeapSpec) -> Answer<Handle> {
        if let Some(why) = spec.is_well_formed() {
            return Err(Failure::named("WouldEndMetalsProcess", why));
        }
        let (block, range) = work::heap_of(self.on, spec.size, spec.storage)?;
        let placement = matches!(spec.heap_type, crate::values::HeapType::Placement);
        Ok(keep(
            &mut self.heaps,
            RtHeap {
                block,
                range,
                placement,
            },
        ))
    }

    /// A placement heap's `newBufferWithLength:options:offset:`: the device's buffer at that
    /// offset of the heap's block, its bytes not zeroed, as a heap's are not. An automatic heap's
    /// suballocation, and a call without an offset, are the consumer's own.
    fn heap_buffer(
        &mut self,
        heap: Handle,
        spec: &crate::heap_query::HeapBufferSpec,
    ) -> Answer<Handle> {
        let next = Handle(self.buffers.len() as u32);
        self.residency.in_heap(StepResource::Buffer(next), heap);
        let held = self.held_heap(heap)?;
        let Some(offset) = spec.offset.filter(|_| held.placement) else {
            return Err(heap_is_the_consumers());
        };
        let buffer = (self
            .on
            .device
            .new_heap_buffer(held.range, offset, spec.length))
        .map_err(|error| Failure::of_rt(&error))?;
        let block = held.block.clone();
        Ok(keep(&mut self.buffers, (buffer, block)))
    }

    fn heap_own_facts(&mut self, _heap: Handle) -> Answer<crate::heap_query::HeapOwnFacts> {
        Err(heap_is_the_consumers())
    }

    /// The consumer's own but for `storageMode`, which [`Side::resource_storage_mode`] answers.
    fn resource_facts(
        &mut self,
        _of: crate::heap_query::QueriedResource,
        _heap: Option<Handle>,
    ) -> Answer<crate::heap_query::ResourceFacts> {
        Err(resource_is_the_consumers())
    }

    /// A texture's or view's storage mode as the runtime made it, and a buffer's as the class of
    /// the block it lies in.
    fn resource_storage_mode(&mut self, of: crate::heap_query::QueriedResource) -> Answer<u64> {
        use crate::heap_query::QueriedResource;
        Ok(match of {
            QueriedResource::Texture(handle) => {
                storage_mode(self.held_texture(handle)?.descriptor().storage_mode)
            }
            QueriedResource::Buffer(handle) => {
                let (_, block) = (self.buffers.get(handle.0 as usize)).ok_or_else(|| {
                    Failure::named("NoSuchHandle", format!("buffer {}", handle.0))
                })?;
                match block.class {
                    rt::MemoryClass::Shared => storage_mode(rt::StorageMode::Shared),
                    rt::MemoryClass::Private => storage_mode(rt::StorageMode::Private),
                }
            }
        })
    }

    /// A heap's `newTextureWithDescriptor:`, which places the texture where the heap's own
    /// suballocation puts it: the consumer's own, as an automatic heap's buffer is. The runtime's
    /// `Device::new_heap_texture` binds a texture at the offset the consumer chose.
    fn heap_texture(
        &mut self,
        heap: Handle,
        _spec: &crate::sparse_query::SparseTextureSpec,
    ) -> Answer<Handle> {
        self.held_heap(heap)?;
        Err(heap_is_the_consumers())
    }

    fn heap_max_available_size(&mut self, _heap: Handle, _alignment: u64) -> Answer<u64> {
        Err(heap_is_the_consumers())
    }

    fn set_heap_label(&mut self, _heap: Handle, _label: &str) -> Answer<()> {
        Err(heap_is_the_consumers())
    }

    fn heap_purgeable_state(
        &mut self,
        _heap: Handle,
        _state: crate::values::PurgeableState,
    ) -> Answer<u64> {
        Err(heap_is_the_consumers())
    }

    /// The consumer's own: the runtime's `RenderPassDescriptor` is a value its consumer fills, so
    /// what Metal's descriptor object answers of its fields after its setters is the consumer's to
    /// keep, as docs/runtime/DEVICE.md says.
    fn pass_descriptor_facts(
        &mut self,
        _spec: &crate::pass_descriptors::PassSpec,
    ) -> Answer<crate::pass_descriptors::PassDescriptorFacts> {
        Err(Failure::named(
            "TheConsumers",
            "metal2vulkan-runtime's RenderPassDescriptor is a value its consumer fills: what Metal's \
             MTLRenderPassDescriptor answers of its fields is the consumer's",
        ))
    }

    fn compute_pipeline_bindings(
        &mut self,
        library: Handle,
        entry: &str,
    ) -> Answer<Vec<crate::function_bindings::BindingFacts>> {
        self.kernel_bindings(library, entry)
    }

    fn library_function_reflections(
        &mut self,
        library: Handle,
        entries: &[&str],
    ) -> Answer<Vec<Option<crate::reflected_programs::LibraryReflection>>> {
        self.library_reflections(library, entries)
    }

    fn program_reflection(
        &mut self,
        library: Handle,
        program: &crate::reflected_programs::ReflectedProgram,
    ) -> Answer<crate::reflected_programs::ProgramReflection> {
        self.reflected_program(library, program)
    }

    fn compute_pipeline_under_options(
        &mut self,
        library: Handle,
        entry: &str,
        options: u64,
    ) -> Answer<crate::pipeline_options::OptionOutcome> {
        self.kernel_under_options(library, entry, options)
    }

    fn render_pipeline_under_options(
        &mut self,
        library: Handle,
        vertex: &str,
        fragment: &str,
        attachment: PixelFormat,
        options: u64,
    ) -> Answer<crate::pipeline_options::OptionOutcome> {
        self.drawing_under_options(library, [vertex, fragment], attachment, options)
    }

    fn compute_pipeline_reflection_under(
        &mut self,
        library: Handle,
        entry: &str,
        options: u64,
    ) -> Answer<crate::pipeline_option_reflection::UnderOptions> {
        self.kernel_reflection_under(library, entry, options)
    }

    fn render_pipeline_with_reflection(
        &mut self,
        library: Handle,
        vertex: &str,
        fragment: &str,
        attachment: PixelFormat,
    ) -> Answer<Handle> {
        self.reflected_drawing(library, [vertex, fragment], attachment)
    }

    fn texture_accesses(
        &mut self,
        pipeline: Handle,
        stage: metal2vulkan::metal::RenderStages,
        indices: &[u64],
    ) -> Answer<Vec<Option<metal2vulkan::metal::BindingAccess>>> {
        self.reflected_accesses(pipeline, stage, indices)
    }

    fn read_write_texture_tier(&mut self) -> Answer<metal2vulkan::metal::ReadWriteTextureTier> {
        Ok(self.on.device.read_write_texture_support())
    }

    fn argument_buffers_tier(&mut self) -> Answer<metal2vulkan::metal::ArgumentBuffersTier> {
        Ok(self.on.device.argument_buffers_support())
    }

    fn minimum_linear_texture_alignment(&mut self, format: PixelFormat) -> Answer<u64> {
        (self.on.device.minimum_linear_texture_alignment(format))
            .map_err(|error| Failure::of_rt(&error))
    }

    /// The runtime's two view creators: `newTextureViewWithPixelFormat:` is the four-argument call
    /// over the whole texture the request names, and the swizzle's two selectors, whose
    /// `MTLTextureViewDescriptor` holds exactly the five values, are its swizzled call. A view a
    /// shader reaches takes the next texture index, as the texture it is made of did.
    fn texture_view(
        &mut self,
        of: Handle,
        request: &crate::texture_views::ViewRequest,
    ) -> Answer<Handle> {
        let next = Handle(self.textures.len() as u32);
        self.residency.views(next, of);
        if let Some(heard) = &mut self.heard {
            let first = |at: u64| u32::try_from(at).unwrap_or(u32::MAX);
            heard.views(
                next,
                of,
                first(request.first_level),
                first(request.first_slice),
            );
        }
        use crate::texture_views::ViewCall;
        let texture = self.held_texture(of)?;
        let range = |first: u64, count: u64, what: &str| -> Answer<std::ops::Range<u32>> {
            let first = work::narrow(first, what)?;
            Ok(first..first + work::narrow(count, what)?)
        };
        let levels = range(request.first_level, request.level_count, "a level")?;
        let slices = range(request.first_slice, request.slice_count, "a slice")?;
        let (format, texture_type) = (request.format, request.texture_type);
        let index = self.on.texture_index(format, texture.descriptor().usage);
        let view = match request.call {
            ViewCall::PixelFormat | ViewCall::LevelsSlices => {
                texture.new_texture_view(format, texture_type, levels, slices, index)
            }
            ViewCall::Swizzled | ViewCall::Descriptor => texture.new_texture_view_with_swizzle(
                format,
                texture_type,
                levels,
                slices,
                request.swizzle,
                index,
            ),
        }
        .map_err(viewed)?;
        Ok(self.keep_texture(view))
    }

    /// The view's shape and swizzle, read of its descriptor; its parent's facts and `shareable` are
    /// the consumer's own
    /// ([`ConsumerObject::TextureViewParents`](crate::known_gaps::ConsumerObject::TextureViewParents)):
    /// the runtime's view keeps the texture whose image it reads and no getter, and the consumer
    /// keeps what it shared.
    fn texture_view_facts(
        &mut self,
        texture: Handle,
        parent: Option<Handle>,
    ) -> Answer<crate::texture_views::ViewFacts> {
        let _ = parent;
        let d = self.held_texture(texture)?.descriptor();
        Ok(crate::texture_views::ViewFacts {
            parent: Err(Failure::named(
                "TheConsumers",
                "metal2vulkan-runtime keeps no parentTexture, parentRelativeLevel, \
                 parentRelativeSlice or shareable: its consumer keeps the texture it made a view \
                 of and what it shared",
            )),
            swizzle: crate::texture_views::swizzle_raw(d.swizzle),
            texture_type: u64::from(d.texture_type.as_raw()),
            pixel_format: u64::from(d.pixel_format.as_raw()),
            mipmap_level_count: u64::from(d.mipmap_level_count),
            array_length: u64::from(d.array_length),
        })
    }

    /// `newSharedTextureWithDescriptor:` as the runtime's consumer answers it on the runtime's one
    /// device, which every guest process shares: the texture `newTextureWithDescriptor:` makes.
    /// Metal answers nil outside `Private` storage and for a format it makes no
    /// texture of from a descriptor alone
    /// ([`WITHOUT_TEXTURES`](crate::texture_query::WITHOUT_TEXTURES)), measured on an Apple M3 Max
    /// (`shared-creator-padded-format-storage`, `shared-creator-extended-range-samples`), and so
    /// does this.
    fn shared_texture(&mut self, query: &crate::texture_query::HeapTextureQuery) -> Answer<Handle> {
        let unshared = query.storage != crate::texture_query::Storage::Private;
        if unshared || crate::texture_query::WITHOUT_TEXTURES.contains(&query.format) {
            return Err(Failure::named(
                "Nil",
                format!(
                    "newSharedTextureWithDescriptor: answers nil for {}",
                    query.site()
                ),
            ));
        }
        let descriptor = queried(query);
        let index = (self.on).texture_index(descriptor.pixel_format, descriptor.usage);
        let texture = work::texture_of(self.on, &descriptor, index)?;
        Ok(self.keep_texture(texture))
    }

    /// The consumer's own
    /// ([`ConsumerObject::SharedTextureHandle`](crate::known_gaps::ConsumerObject::SharedTextureHandle)).
    fn shared_texture_handle(
        &mut self,
        _texture: Handle,
    ) -> Answer<crate::texture_views::SharedHandleFacts> {
        Err(Failure::named(
            "TheConsumers",
            "metal2vulkan-runtime makes no MTLSharedTextureHandle: its consumer keeps the texture it \
             shared and opens it from its own handle",
        ))
    }

    fn dispatch(
        &mut self,
        pipeline: Handle,
        bindings: &Bindings<'_>,
        threadgroups: [u32; 3],
        threads: [u32; 3],
    ) -> Answer<Handle> {
        self.hears(|heard| heard.dispatch("dispatch", pipeline, bindings));
        Residency::hold(self.residency.dispatch(bindings));
        self.encode(pipeline, bindings, |encoder| {
            encoder.dispatch_threadgroups(threadgroups, threads)
        })
    }

    fn wait(&mut self, command_buffer: Handle) -> Answer<Value> {
        let held = (self.command_buffers.get(command_buffer.0 as usize)).ok_or_else(|| {
            Failure::named(
                "NoSuchHandle",
                format!("command buffer {}", command_buffer.0),
            )
        })?;
        Ok(match waited_for(held, WAIT) {
            Some(word) => Value::unit_variant(word),
            None => Value::Nothing(Negative::NeverReturned),
        })
    }

    fn read_buffer(&mut self, buffer: Handle, offset: u64, length: usize) -> Answer<Vec<u8>> {
        let buffer = self.held(buffer)?;
        let past = (offset.checked_add(length as u64)).is_none_or(|end| end > buffer.length());
        if past {
            return Err(Failure::named(
                "PastTheBuffer",
                format!(
                    "{length} bytes at {offset} of a buffer of {}",
                    buffer.length()
                ),
            ));
        }
        let contents = host_address(buffer)?;
        // SAFETY: `[offset, offset + length)` is inside the buffer's bytes, the host reaches
        // them, and the caller waited for the command buffer that wrote them.
        let bytes =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().add(offset as usize), length) };
        Ok(bytes.to_vec())
    }

    /// The codes of the precision notes of every state the case dispatched or drew with, once.
    fn announced(&mut self) -> Vec<String> {
        let dispatched = (self.dispatched.iter())
            .filter_map(|&at| self.pipelines.get(at))
            .flat_map(rt::ComputePipelineState::precision_notes);
        let drawn = (self.drawn.iter())
            .filter_map(|&at| self.render_pipelines.get(at))
            .flat_map(rt::RenderPipelineState::precision_notes);
        let encoder = self.encoder_notes.iter().copied();
        let codes: BTreeSet<&'static str> = (dispatched.chain(drawn).chain(encoder))
            .map(|note| note.code())
            .collect();
        self.dispatched.clear();
        self.drawn.clear();
        self.encoder_notes.clear();
        codes.into_iter().map(str::to_owned).collect()
    }

    /// The runtime's own answer to the descriptor, which states the stage input as the old
    /// runtime's side does.
    fn compute_pipeline_with_stage_input(
        &mut self,
        library: Handle,
        entry: &str,
        stage_input: &StageInput,
    ) -> Answer<Handle> {
        let function = (self.held_library(library)?.function(entry))
            .map_err(|error| self.on.translation_failure(&error))?;
        let mut descriptor = rt::ComputePipelineDescriptor::new(rt::StageSource::Function(
            rt::FunctionDescriptor::new(function),
        ));
        descriptor.stage_input = Some(fields::stage_input_descriptor(stage_input));
        let on = self.on;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        Ok(self.keep_kernel(&descriptor, state))
    }

    /// One level of Shared storage in the role's usage, at the next texture index where a shader
    /// reaches it.
    fn texture_2d_in_role(&mut self, spec: &TextureSpec, bytes: &[u8]) -> Answer<Handle> {
        let mut descriptor = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            spec.format,
            spec.size[0],
            spec.size[1],
        );
        descriptor.usage = fields::usage_of(spec.role);
        descriptor.storage_mode = rt::StorageMode::Shared;
        let index = (self.on).texture_index(descriptor.pixel_format, descriptor.usage);
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let texture = (self.on.device.new_texture(&descriptor, index)).map_err(of_rt)?;
        if !bytes.is_empty() {
            let region = rt::Region {
                origin: [0, 0, 0],
                size: [spec.size[0], spec.size[1], 1],
            };
            self.replace(&texture, (region, 0, 0), bytes, (spec.row_pitch.into(), 0))?;
        }
        Ok(self.keep_texture(texture))
    }

    /// The call the request names: the device's `newTextureWithDescriptor:`, the buffer's
    /// `newTextureWithDescriptor:offset:bytesPerRow:` or the parent's view, at the next texture
    /// index where a shader reaches the texture, then its uploads in order.
    ///
    /// The runtime's descriptor has no `allowGPUOptimizedContents`: each texture is in the
    /// device's own layout, which the flag allows, and Metal's texels are the same with it off, so
    /// the request's flag asks the runtime nothing. A view is
    /// `newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:` with the request's
    /// swizzle, the default one's the call without it.
    fn texture(&mut self, request: &crate::texture::TextureRequest<'_>) -> Answer<Handle> {
        let next = Handle(self.textures.len() as u32);
        self.residency.lies(next, request.over);
        if let (Some(heard), Some(crate::texture::Over::View { texture })) =
            (&mut self.heard, request.over)
        {
            heard.views(next, texture, 0, 0);
        }
        use crate::texture::Over;
        let format = PixelFormat::try_from(request.format).map_err(|problem| {
            Failure::named(
                "NoSuchPixelFormat",
                format!("{}: {problem:?}", request.format),
            )
        })?;
        let [width, height, depth] = request.size;
        let mut descriptor =
            rt::TextureDescriptor::new(request.texture_type, format, width, height);
        descriptor.depth = depth.max(1);
        descriptor.mipmap_level_count = request.levels.max(1);
        descriptor.array_length = request.slices.max(1);
        descriptor.usage = request.usage;
        descriptor.storage_mode = match (request.private, request.managed) {
            (true, _) => rt::StorageMode::Private,
            (false, true) => rt::StorageMode::Managed,
            (false, false) => rt::StorageMode::Shared,
        };
        descriptor.swizzle = request.swizzle;
        let pf = descriptor.pixel_format;
        let index = |usage| self.on.texture_index(pf, usage);
        let texture = match request.over {
            None => self
                .on
                .device
                .new_texture(&descriptor, index(request.usage)),
            Some(Over::Buffer {
                buffer,
                offset,
                bytes_per_row,
            }) => {
                let held = self.held(buffer)?;
                // A texture over a buffer is of the buffer's own storage.
                if (self.managed.iter()).any(|(managed, _)| *managed == buffer) {
                    descriptor.storage_mode = rt::StorageMode::Managed;
                }
                held.new_texture(&descriptor, index(request.usage), offset, bytes_per_row)
            }
            Some(Over::Heap { heap, offset }) => {
                let heap = self.held_heap(heap)?.range;
                (self.on.device).new_heap_texture(&descriptor, index(request.usage), heap, offset)
            }
            Some(Over::View { texture }) => {
                let parent = self.held_texture(texture)?;
                parent.new_texture_view_with_swizzle(
                    format,
                    request.texture_type,
                    0..request.levels.max(1),
                    0..request.slices.max(1),
                    request.swizzle,
                    index(parent.descriptor().usage),
                )
            }
        }
        .map_err(viewed)?;
        for upload in request.uploads {
            let [x, y, z] = upload.origin;
            let [w, h, d] = upload.size;
            let region = rt::Region {
                origin: [x, y, z],
                size: [w, h, d.max(1)],
            };
            let at = (region, upload.level, upload.slice);
            let pitches = (upload.row_pitch.into(), upload.image_pitch.into());
            self.replace(&texture, at, upload.bytes, pitches)?;
        }
        Ok(self.keep_texture(texture))
    }

    /// The program on the runtime (`rt_side::work`); a
    /// program that generates mipmaps announces the blit encoder's static note of them, and one
    /// that makes a texture its static note.
    fn work(&mut self, work: &crate::work::Work) -> Answer<crate::work::Done> {
        let queue = self.queue()?.clone();
        let mut notes = BTreeSet::new();
        let done = work::run(self, &queue, work, &mut notes);
        self.encoder_notes.extend(notes);
        let done = done?;
        let mipmaps =
            |step: &crate::work::Step| matches!(step, crate::work::Step::GenerateMipmaps { .. });
        if work.steps.iter().any(mipmaps) {
            (self.encoder_notes).insert(rt::BlitCommandEncoder::GENERATE_MIPMAPS_NOTE);
        }
        Ok(done)
    }

    /// At the next sampler index. Every state the runtime makes has a resource ID, so
    /// `supportArgumentBuffers` asks for nothing more.
    fn sampler(&mut self, spec: &SamplerSpec) -> Answer<Handle> {
        let mut descriptor = rt::SamplerDescriptor::new();
        descriptor.min_filter = spec.min_filter;
        descriptor.mag_filter = spec.mag_filter;
        descriptor.mip_filter = spec.mip_filter;
        descriptor.s_address_mode = spec.s_address_mode;
        descriptor.t_address_mode = spec.t_address_mode;
        descriptor.r_address_mode = spec.r_address_mode;
        descriptor.border_color = spec.border_color;
        descriptor.normalized_coordinates = spec.normalized_coordinates;
        descriptor.lod_min_clamp = spec.lod_min_clamp;
        descriptor.lod_max_clamp = spec.lod_max_clamp;
        descriptor.lod_average = spec.lod_average;
        descriptor.max_anisotropy = spec.max_anisotropy;
        descriptor.compare_function = spec.compare_function;
        let index = self.on.next_index(rt::IndexClass::Sampler);
        let sampler = (self.on.device.new_sampler_state(&descriptor, index))
            .map_err(|error| Failure::of_rt(&error))?;
        self.encoder_notes.extend(sampler.precision_note());
        Ok(keep(&mut self.samplers, sampler))
    }

    fn dispatch_threads(
        &mut self,
        pipeline: Handle,
        bindings: &Bindings<'_>,
        stage_in: &[StageInRegion],
        grid: [u32; 3],
        threads: [u32; 3],
    ) -> Answer<Handle> {
        self.hears(|heard| heard.dispatch("dispatch_threads", pipeline, bindings));
        Residency::hold(self.residency.dispatch(bindings));
        /// One region call: a region, or the buffer and offset an indirect one reads.
        enum Set {
            Direct(rt::Region),
            Indirect(rt::Buffer, u64),
        }
        let mut regions = Vec::with_capacity(stage_in.len());
        for region in stage_in {
            regions.push(match *region {
                StageInRegion::Direct { origin, size } => Set::Direct(rt::Region { origin, size }),
                StageInRegion::Indirect { buffer, offset } => {
                    Set::Indirect(self.held(buffer)?.clone(), offset)
                }
            });
        }
        self.encode(pipeline, bindings, |encoder| {
            for region in &regions {
                match region {
                    Set::Direct(region) => encoder.set_stage_in_region(*region),
                    Set::Indirect(buffer, offset) => {
                        encoder.set_stage_in_region_with_indirect_buffer(buffer, *offset)?
                    }
                }
            }
            encoder.dispatch_threads(grid, threads)
        })
    }

    fn target(&mut self, spec: &crate::render::TargetSpec) -> Answer<Handle> {
        let next = Handle(self.textures.len() as u32);
        if let Some(place) = &spec.heap {
            self.residency
                .in_heap(StepResource::Texture(next), place.heap);
        }
        if let Some(over) = &spec.over_buffer {
            self.residency.over_buffer(next, over.buffer);
        }
        self.make_target(spec)
    }

    fn render_pipeline(
        &mut self,
        library: Handle,
        spec: &crate::render::RenderPipelineSpec<'_>,
    ) -> Answer<Handle> {
        self.make_render_pipeline(library, spec)
    }

    fn mesh_render_pipeline(
        &mut self,
        library: Handle,
        spec: &crate::render::MeshPipelineSpec<'_>,
    ) -> Answer<Handle> {
        self.make_mesh_render_pipeline(library, spec)
    }

    fn depth_stencil_state(&mut self, spec: &rt::DepthStencilDescriptor) -> Answer<Handle> {
        if let Some(heard) = &mut self.heard {
            heard.depth_state(spec);
        }
        let state = self.on.device.new_depth_stencil_state(spec);
        Ok(keep(&mut self.depth_stencils, state))
    }

    fn replace_region(
        &mut self,
        texture: Handle,
        size: [u32; 2],
        row_pitch: u32,
        bytes: &[u8],
    ) -> Answer<()> {
        let region = rt::Region {
            origin: [0, 0, 0],
            size: [size[0], size[1], 1],
        };
        let texture = self.held_texture(texture)?.clone();
        self.replace(&texture, (region, 0, 0), bytes, (row_pitch.into(), 0))
    }

    fn render(&mut self, work: &[crate::render::RenderWork]) -> Answer<crate::case::PassOutcome> {
        Residency::hold(self.residency.work(work));
        self.hears(|heard| heard.work("render", work));
        self.run_render(work)
    }

    fn render_on_queues(
        &mut self,
        queued: &[crate::render::OnQueue<'_>],
        commits: crate::render::CommitsAt,
    ) -> Answer<Vec<crate::case::PassOutcome>> {
        for queued in queued {
            Residency::hold(self.residency.work(queued.work));
            self.hears(|heard| heard.work("render_on_queues", queued.work));
        }
        self.run_on_queues(queued, commits)
    }

    fn compute_pass(
        &mut self,
        pass: &crate::compute_pass::ComputePass<'_>,
    ) -> Answer<crate::compute_pass::ComputePassOutcome> {
        Residency::hold(self.residency.compute(pass.steps));
        self.hears(|heard| heard.compute("compute_pass", pass.steps));
        self.run_compute_pass(pass)
    }

    /// The facts the runtime holds: the status, the four times and the work's completion. The
    /// queue's label and the command buffer's `device` and `commandQueue` are the consumer's own
    /// bookkeeping ([`CommandBufferFacts::the_consumers`]), and the resource state encoder is the
    /// sparse family's, which the runtime does not make.
    fn command_buffer_facts(&mut self) -> Answer<CommandBufferFacts> {
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let scratch = self.buffer(&[0u8; TIMED_BYTES])?;
        let target = self.held(scratch)?.clone();
        let queue = self.queue()?.clone();
        let held = queue.command_buffer().map_err(of_rt)?;
        let kernel_before = kernel_times(&held);
        let gpu_before = gpu_times(&held);
        // One blit of a few bytes of the side's own buffer: enough work that the GPU ran, and no
        // shader, draw or dispatch at all.
        let mut blit = held.blit_command_encoder().map_err(of_rt)?;
        (blit.fill_buffer(&target, 0..TIMED_BYTES as u64, 0xa5)).map_err(of_rt)?;
        blit.end_encoding();
        held.commit().map_err(of_rt)?;
        let settled = |command_buffer: &rt::CommandBuffer| {
            waited_for(command_buffer, WAIT)
                .map_or(Value::Nothing(Negative::NeverReturned), Value::unit_variant)
        };
        let status = settled(&held);
        let (kernel_after, gpu_after) = (kernel_times(&held), gpu_times(&held));
        // The command buffer the encoder would be opened on, committed with nothing in it.
        let state_buffer = queue.command_buffer().map_err(of_rt)?;
        state_buffer.commit().map_err(of_rt)?;
        let state_encoder_status = settled(&state_buffer);
        let facts = CommandBufferFacts::new(
            false,
            [false; 2],
            (kernel_before, kernel_after),
            Ok((gpu_before, gpu_after)),
            false,
            status,
            state_encoder_status,
        );
        Ok(facts
            .the_consumers(THE_CONSUMERS)
            .without_resource_state_encoder(Failure::unavailable("resource_state_command_encoder")))
    }

    fn open_cl_library(&mut self, source: &ShaderSource<'_>) -> Answer<Handle> {
        self.library(source)
    }

    fn open_cl_bindings(
        &mut self,
        library: Handle,
        entry: &str,
    ) -> Answer<Vec<crate::function_bindings::BindingFacts>> {
        self.reflected_open_cl(library, entry)
    }

    fn open_cl_source(&mut self, _source: &str, bitcode: &[u8]) -> Answer<Handle> {
        self.library(&ShaderSource {
            bitcode,
            air_text: "",
            entry: "",
        })
    }

    fn open_cl_max_threads(&mut self, library: Handle, entry: &str) -> Answer<u64> {
        self.open_cl_threads(library, entry)
    }

    fn open_cl_dispatch(
        &mut self,
        library: Handle,
        dispatch: &crate::opencl_arguments::OpenClDispatch<'_>,
    ) -> Answer<Vec<Vec<u8>>> {
        self.dispatched_open_cl(library, dispatch)
    }

    /// A wait made from a command buffer's own handler: a
    /// command buffer with one small fill, whose handler `wait.from` names makes the wait
    /// `wait.wait` names on that same command buffer, and sends back what the wait answered. Both
    /// waits here are bounded, so a wait the runtime neither refused nor returned from is recorded
    /// as never returning instead of hanging the suite: the handler would still be inside it and
    /// the command buffer would never complete.
    fn handler_wait(&mut self, wait: crate::handler_waits::OwnWait) -> Answer<Value> {
        use crate::handler_waits::{HandlerKind, WaitKind};
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let filled = self.buffer(&[0u8; HANDLER_FILL])?;
        let target = self.held(filled)?.clone();
        let queue = self.queue()?.clone();
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
        (blit.fill_buffer(&target, 0..HANDLER_FILL as u64, 0x11)).map_err(of_rt)?;
        blit.end_encoding();
        let (sender, answer) = mpsc::channel();
        let kind = wait.wait;
        let handler = move |own: &rt::CommandBuffer| {
            let answered = match kind {
                WaitKind::UntilCompleted => own.wait_until_completed(),
                WaitKind::UntilScheduled => own.wait_until_scheduled(),
            };
            let _ = sender.send(answered.err().map(|error| Failure::of_rt(&error)));
        };
        match wait.from {
            HandlerKind::Scheduled => command_buffer.add_scheduled_handler(handler),
            HandlerKind::Completed => command_buffer.add_completed_handler(handler),
        }
        .map_err(of_rt)?;
        command_buffer.commit().map_err(of_rt)?;
        if waited_for(&command_buffer, WAIT).is_none() {
            return Ok(Value::Nothing(Negative::NeverReturned));
        }
        match answer.recv_timeout(WAIT) {
            Ok(None) => Ok(Value::ok(Value::Absent)),
            Ok(Some(failure)) => Err(failure),
            Err(_) => Ok(Value::Nothing(Negative::NeverReturned)),
        }
    }

    fn event_cross_queue_wait(&mut self) -> Answer<crate::event_orders::CrossQueueWait> {
        self.cross_queue_wait()
    }

    fn event_highest_signal(&mut self, values: [u64; 2]) -> Answer<u64> {
        self.highest_signal(values)
    }

    fn shared_event_handle_round_trip(
        &mut self,
        label: &str,
    ) -> Answer<crate::shared_events::EventHandleRoundTrip> {
        // As for the rising values: no label is kept, so none is set.
        let _ = label;
        self.event_handle_round_trip()
    }

    fn shared_event_rises(&mut self, label: &str) -> Answer<crate::shared_events::EventRise> {
        // The runtime keeps no label to set: the side states none, and refuses its read-back.
        let _ = label;
        self.event_rise()
    }

    fn held_command_buffer(&mut self) -> Answer<crate::event_orders::HeldCommandBuffer> {
        self.held_command_buffer_probe()
    }

    fn signal_before_a_wait(&mut self) -> Answer<crate::event_orders::SignalBeforeWait> {
        self.signal_before_wait()
    }

    fn host_writes_behind_a_wait(
        &mut self,
        states: crate::host_writes::States,
    ) -> Answer<crate::host_writes::HostWrites> {
        self.host_writes_behind_wait(states)
    }

    fn host_writes_beside_the_gpus(&mut self) -> Answer<crate::beside_writes::BesideWrites> {
        self.writes_beside_the_gpus()
    }

    fn event_wait_behind_a_running_signal(
        &mut self,
        shared: bool,
    ) -> Answer<crate::event_orders::WaitBehindRunningSignal> {
        self.wait_behind_a_running_signal(shared)
    }

    fn fence_order(
        &mut self,
        shape: crate::fence_orders::FenceShape,
    ) -> Answer<crate::fence_orders::FenceOrder> {
        self.fence_probe(shape)
    }

    fn scheduled_handler_order(
        &mut self,
    ) -> Answer<crate::scheduled_handlers::ScheduledHandlerOrder> {
        self.scheduled_handler_order_probe()
    }

    fn handlers_with_an_encoder_open(
        &mut self,
        encoder: crate::scheduled_handlers::OpenEncoder,
    ) -> Answer<crate::scheduled_handlers::HandlersWithAnEncoderOpen> {
        self.handlers_with_an_encoder_open_probe(encoder)
    }

    fn compute_pipeline_limits(
        &mut self,
        library: Handle,
        spec: &crate::pipeline_limits::ComputeLimitsSpec<'_>,
    ) -> Answer<crate::pipeline_limits::Creation<crate::pipeline_limits::ComputeStateLimits>> {
        self.compute_limits(library, spec)
    }

    fn compute_pipeline_for_commands(
        &mut self,
        library: Handle,
        entry: &str,
        stage_input: Option<&StageInput>,
    ) -> Answer<Handle> {
        self.compute_state_for_commands(library, entry, stage_input)
    }

    fn indirect_command_buffer(
        &mut self,
        descriptor: &crate::indirect_commands::IcbDescriptor,
        commands: &[crate::indirect_commands::EncodedCommand],
    ) -> Answer<crate::indirect_commands::CommandsMade> {
        self.encoded_commands(descriptor, commands)
    }

    fn indirect_commands_size(&mut self, commands: Handle) -> Answer<u64> {
        Ok(u64::from(self.held_commands(commands)?.size()))
    }

    fn reset_indirect_commands(&mut self, commands: Handle, first: u64, count: u64) -> Answer<()> {
        let range = states::command_range(first, count);
        (self.held_commands(commands)?.reset(range)).map_err(|error| Failure::of_rt(&error))
    }

    fn compute_pipeline_with_descriptor(
        &mut self,
        library: Handle,
        spec: &crate::pipeline_facts::ComputeStateSpec<'_>,
    ) -> Answer<Handle> {
        self.described_compute(library, spec)
    }

    fn render_descriptor_facts(
        &mut self,
        library: Handle,
        spec: &crate::render_descriptors::DescriptorSpec<'_>,
    ) -> Answer<crate::render_descriptors::RenderDescriptorFacts> {
        self.render_descriptor(library, spec)
    }

    fn compute_descriptor_facts(
        &mut self,
        library: Handle,
        spec: &crate::compute_descriptors::DescriptorSpec<'_>,
    ) -> Answer<crate::compute_descriptors::ComputeDescriptorFacts> {
        self.compute_descriptor(library, spec)
    }

    fn tile_descriptor_facts(
        &mut self,
        library: Handle,
        spec: &crate::tile_descriptors::DescriptorSpec<'_>,
    ) -> Answer<crate::tile_descriptors::TileDescriptorFacts> {
        self.tile_descriptor(library, spec)
    }

    fn render_pipeline_functions_descriptor_facts(
        &mut self,
        library: Handle,
        spec: &crate::pipeline_functions::FunctionsDescriptorSpec<'_>,
    ) -> Answer<crate::pipeline_functions::FunctionsDescriptorFacts> {
        self.functions_descriptor(library, spec)
    }

    fn function_facts(
        &mut self,
        library: Handle,
        entry: &str,
        constants: &[crate::function_facts::ConstantValue],
    ) -> Answer<crate::function_facts::FunctionFacts> {
        self.function_facts_of(library, entry, constants)
    }

    fn archives(
        &mut self,
        program: &crate::archives::Program<'_>,
    ) -> Answer<Vec<crate::archives::Observation>> {
        libraries::run(program)
    }

    fn library_facts(&mut self, library: Handle) -> Answer<crate::library_facts::LibraryFacts> {
        self.library_facts_of(library)
    }

    fn function_facts_from_descriptor(
        &mut self,
        library: Handle,
        descriptor: &crate::library_facts::FunctionDescriptorSpec,
    ) -> Answer<crate::function_facts::FunctionFacts> {
        self.described_function_facts(library, descriptor)
    }

    fn queue_slots(
        &mut self,
        max: Option<u32>,
        cap: u32,
    ) -> Answer<crate::queue_slots::QueueSlots> {
        self.slots(max, cap)
    }

    fn fragment_fill(
        &mut self,
        fill: &crate::case::FragmentFill<'_>,
    ) -> Answer<crate::case::FragmentFilled> {
        self.fill(fill)
    }

    fn encoded_range(
        &mut self,
        run: &crate::case::EncodedRange<'_>,
    ) -> Answer<crate::case::FragmentFilled> {
        self.execute_range(run)
    }

    fn mesh_pipeline(
        &mut self,
        library: Handle,
        functions: &crate::case::MeshFunctions<'_>,
    ) -> Answer<Handle> {
        self.mesh_state(library, functions, false)
    }

    fn mesh_pipeline_for_commands(
        &mut self,
        library: Handle,
        functions: &crate::case::MeshFunctions<'_>,
    ) -> Answer<Handle> {
        self.mesh_state(library, functions, true)
    }

    fn mesh_pass(
        &mut self,
        targets: &[Handle],
        depth: Option<Handle>,
        steps: &[crate::case::MeshStep],
    ) -> Answer<crate::case::PassOutcome> {
        Residency::hold(self.residency.mesh(steps));
        self.hears(|heard| heard.mesh("mesh_pass", steps));
        self.run_mesh_pass(targets, depth, steps)
    }

    fn mesh_pipeline_limits(
        &mut self,
        library: Handle,
        spec: &crate::pipeline_limits::MeshLimitsSpec<'_>,
    ) -> Answer<crate::pipeline_limits::Creation<crate::pipeline_limits::MeshStateLimits>> {
        self.mesh_limits(library, spec)
    }

    fn mesh_descriptor_facts(
        &mut self,
        library: Handle,
        spec: &crate::mesh_descriptors::DescriptorSpec<'_>,
    ) -> Answer<crate::mesh_descriptors::MeshDescriptorFacts> {
        self.mesh_descriptor(library, spec)
    }

    fn other_queue(&mut self) -> Answer<()> {
        self.queue()?;
        std::mem::swap(&mut self.queue, &mut self.other_queue);
        self.queue().map(|_| ())
    }

    fn render_pipeline_bindings(
        &mut self,
        library: Handle,
        spec: &crate::render::RenderPipelineSpec<'_>,
    ) -> Answer<crate::function_bindings::StageReflection> {
        self.drawing_bindings(library, spec)
    }

    fn mesh_pipeline_bindings(
        &mut self,
        library: Handle,
        spec: &crate::case::MeshReflectionSpec<'_>,
        options: u64,
    ) -> Answer<crate::function_bindings::StageReflection> {
        self.mesh_reflection(library, spec, options)
    }

    fn mesh_command_buffer(&mut self, commands: &[crate::case::MeshCommand]) -> Answer<Handle> {
        self.mesh_commands(commands)
    }

    fn execute_mesh_commands(
        &mut self,
        targets: &[Handle],
        commands: Handle,
        used: &[Handle],
    ) -> Answer<crate::case::PassOutcome> {
        self.run_mesh_commands(targets, commands, used)
    }

    fn visible_function_table(
        &mut self,
        caller: Handle,
        functions: Handle,
        spec: &crate::visible_tables::TableSpec<'_>,
    ) -> Answer<crate::visible_tables::TableOutcome> {
        self.table(caller, functions, spec)
    }

    fn table_draws(
        &mut self,
        caller: Handle,
        functions: Handle,
        spec: &crate::table_draws::TableDraws,
    ) -> Answer<Vec<crate::table_draws::TablePass>> {
        self.answer_table_draws(caller, functions, spec)
    }

    fn stitched_library(
        &mut self,
        _library: Handle,
        graphs: &[metal2vulkan_devtools::stitched::Graph<'_>],
    ) -> Answer<Handle> {
        self.stitched(graphs)
    }

    fn linked_run(
        &mut self,
        caller: Handle,
        functions: &[Handle],
        run: &crate::linked_runs::LinkedRun,
    ) -> Answer<crate::linked_runs::LinkedOutcome> {
        self.run_linked(caller, functions, run)
    }

    fn enqueue_order(&mut self) -> Answer<crate::queue_orders::EnqueueOrder> {
        self.enqueue_order_probe()
    }

    fn status_behind_a_handler(&mut self) -> Answer<crate::queue_orders::BehindAHandler> {
        self.status_behind_a_handler_probe()
    }

    fn waits_during_a_handler(&mut self) -> Answer<crate::queue_orders::DuringAHandler> {
        self.waits_during_a_handler_probe()
    }

    fn far_event_values(&mut self) -> Answer<crate::queue_orders::FarEventValues> {
        self.far_event_values_probe()
    }

    fn memory_probe(
        &mut self,
        probe: crate::memory_probes::MemoryProbe,
        library: Handle,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_memory(probe, library)
    }

    fn held_times(&mut self) -> Answer<crate::queue_orders::HeldTimes> {
        self.held_times_probe()
    }

    fn api_probe(
        &mut self,
        probe: crate::api_probes::ApiProbe,
        library: Handle,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_probe(probe, library)
    }

    fn refusal_probe(
        &mut self,
        probe: crate::refusals::RefusalProbe,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_refusal(probe)
    }

    fn surface_turns(
        &mut self,
        turns: crate::surface_turns::Turns,
        library: Handle,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_surface_turns(turns, library)
    }

    fn encoders_time(&mut self) -> Answer<crate::queue_orders::EncodersTime> {
        self.encoders_time_probe()
    }

    fn consumers_call(
        &mut self,
        call: crate::consumers_calls::ConsumersCall,
    ) -> Answer<crate::api_probes::Facts> {
        Err(call.refusal())
    }

    fn handler_probe(
        &mut self,
        probe: crate::handler_probes::HandlerProbe,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_handlers(probe)
    }

    fn resource_probe(
        &mut self,
        probe: crate::resource_probes::ResourceProbe,
        library: Handle,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_resource_probe(probe, library)
    }

    fn order_probe(
        &mut self,
        probe: crate::order_probes::OrderProbe,
        library: Handle,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_order_probe(probe, library)
    }

    fn program_probe(
        &mut self,
        probe: crate::program_probes::ProgramProbe,
        library: Handle,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_program_probe(probe, library)
    }

    fn chain_probe(
        &mut self,
        probe: crate::chain_probes::ChainProbe,
        library: Handle,
    ) -> Answer<crate::api_probes::Facts> {
        self.answer_chain_probe(probe, library)
    }

    fn argument_buffer(&mut self, slots: &[ArgumentSlot]) -> Answer<Handle> {
        let words = self.argument_words(slots)?;
        let buffer = self.buffer(&words)?;
        self.residency.holds(buffer, slots);
        let named = slots.iter().filter_map(|slot| match *slot {
            ArgumentSlot::Texture(handle) => Some(handle),
            _ => None,
        });
        self.argument_residents.push((buffer, named.collect()));
        let commands = slots.iter().filter_map(|slot| match *slot {
            ArgumentSlot::Commands(handle) => Some((buffer, handle)),
            _ => None,
        });
        self.argument_commands.extend(commands);
        Ok(buffer)
    }

    /// An IOSurface as the runtime's consumer makes one: an exported surface of the case's planes
    /// (`Device::new_exported_surface`), each a texture of its format and extent that shaders
    /// read, by the case's route ([`SurfaceRoute`](crate::case::SurfaceRoute)): VA-API's, the
    /// first of a dma-buf, an opaque fd and an NT handle the device exports at 256-byte pitch and
    /// start multiples; NVIDIA's, the first of an opaque fd and an NT handle at a pitch multiple
    /// of 4 and a start multiple of 1. The layout is the runtime's rule's. The case's texture is its plane's,
    /// at an index of its own; the other planes are reached through views alone. The case reads
    /// the texels alone, so the runtime's layout is not the case's to state.
    fn surface_texture(&mut self, spec: &crate::case::SurfaceTexture) -> Answer<Handle> {
        let at = spec.plane as usize;
        if at >= spec.planes.len() {
            return Err(Failure::named(
                "NoSuchPlane",
                format!("plane {at} of a surface of {}", spec.planes.len()),
            ));
        }
        // An index of its own for each surface made: one is the surface's that took it last, and a
        // surface that is dropped gives it back.
        let planes = |index| -> Vec<rt::PlaneSpec> {
            let laid = |(plane, laid): (usize, &crate::case::SurfacePlane)| {
                let [width, height] = laid.size;
                let mut descriptor =
                    rt::TextureDescriptor::new(rt::TextureType::Type2D, laid.format, width, height);
                descriptor.usage = rt::TextureUsage::SHADER_READ;
                if spec.rendered {
                    descriptor.usage |= rt::TextureUsage::RENDER_TARGET;
                }
                if spec.viewed {
                    descriptor.usage |= rt::TextureUsage::PIXEL_FORMAT_VIEW;
                }
                rt::PlaneSpec {
                    descriptor,
                    index: (plane == at).then_some(index),
                    rows_below: 0,
                }
            };
            (spec.planes.iter().enumerate()).map(laid).collect()
        };
        let on = self.on;
        let handles = surface_handles(spec.route, cfg!(windows));
        let (pitch_multiple, start_multiple) = match spec.route {
            crate::case::SurfaceRoute::VaApi => (256, 256),
            crate::case::SurfaceRoute::Nvidia => (4, 1),
        };
        let make = |handle| {
            let planes = planes(on.next_index(rt::IndexClass::Texture));
            let mut spec = rt::SurfaceSpec::new(handle, &planes);
            spec.pitch_multiple = pitch_multiple;
            spec.start_multiple = start_multiple;
            on.device.new_exported_surface(&spec)
        };
        let unexported = |answer: &Result<(rt::Surface, rt::SurfaceExport), rt::Error>| {
            matches!(
                answer,
                Err(rt::Error::Limit(
                    rt::Limit::NoExport { .. } | rt::Limit::ExportType { .. }
                ))
            )
        };
        let in_place = |answer: &Result<(rt::Surface, rt::SurfaceExport), rt::Error>| match answer {
            Ok((_, export)) => export.form == rt::SurfaceForm::InPlace,
            Err(_) => false,
        };
        // The handles in turn, as a consumer takes the route its device lays in place: the first
        // surface made in place is kept, and where none is, the first made at all, in the copy
        // form. A handle the device does not export is passed over. Measured: the
        // RX 550's dma-buf surfaces took the copy form and its opaque fd's were in place (53627),
        // and the RTX 3090's two-plane surfaces took the copy form under both (53626).
        let mut answer = make(handles[0]);
        for &handle in &handles[1..] {
            if in_place(&answer) || (answer.is_err() && !unexported(&answer)) {
                break;
            }
            let next = make(handle);
            if in_place(&next) || answer.is_err() {
                answer = next;
            }
        }
        let (surface, _export) = answer.map_err(|error| on.failure(&error))?;
        let texture = surface.planes()[at].clone();
        self.surfaces.push(surface);
        Ok(self.keep_texture(texture))
    }

    /// A texture over the buffer itself, the buffer's
    /// `newTextureWithDescriptor:offset:bytesPerRow:` of one 2D level at its first plane's offset
    /// and pitch, readable and writable by shaders, as the old side makes it. A texture over a
    /// surface's plane the buffer stands for is one of Metal's two-plane YCbCr formats, which
    /// converts the codes of both planes as it reads: the runtime's `Buffer::new_ycbcr_texture`
    /// over both planes, by the range and matrix the case states beside the surface, and
    /// unavailable where it states none; another format over a surface's plane is
    /// [`Side::surface_texture`]'s. A texture over a surface takes `usage`: shader read for
    /// [`Side::plane_texture`], the [`Side::plane_target`] usage's, or
    /// [`Side::plane_texture_of_usage`]'s own.
    fn texture_over_planes(
        &mut self,
        buffer: Handle,
        over: &crate::case::PlaneTexture,
        usage: rt::TextureUsage,
        swizzle: rt::TextureSwizzleChannels,
    ) -> Answer<Handle> {
        let format = rt::PixelFormat::try_from(over.format).map_err(|problem| {
            Failure::named("NoSuchPixelFormat", format!("{}: {problem}", over.format))
        })?;
        let [width, height] = over.size;
        if over.ostype.is_some() {
            // A texture of a two-plane YCbCr format over the surface the buffer stands for, made
            // as the runtime holds one: over both planes, converted by the range and matrix the
            // case states beside the surface, as a consumer does.
            let Some(conversion) = over.conversion else {
                return Err(Failure::unavailable(
                    "newTextureWithDescriptor:iosurface:plane: of a two-plane YCbCr format",
                ));
            };
            let mut descriptor =
                rt::TextureDescriptor::new(rt::TextureType::Type2D, format, width, height);
            // Metal's `MTLTextureUsageUnknown` is the runtime descriptor's empty usage.
            descriptor.usage = usage;
            descriptor.swizzle = swizzle;
            let index = (self.on).texture_index(descriptor.pixel_format, descriptor.usage);
            let texture = (self.held(buffer)?)
                .new_ycbcr_texture(&descriptor, index, over.planes, conversion)
                .map_err(|error| self.on.failure(&error))?;
            let handle = self.keep_texture(texture);
            self.plane_buffers.push((handle, buffer));
            return Ok(handle);
        }
        let mut descriptor =
            rt::TextureDescriptor::new(rt::TextureType::Type2D, format, width, height);
        descriptor.usage = rt::TextureUsage::SHADER_READ | rt::TextureUsage::SHADER_WRITE;
        let index = (self.on).texture_index(descriptor.pixel_format, descriptor.usage);
        let (offset, bytes_per_row) = over.planes[0];
        let texture = (self
            .held(buffer)?
            .new_texture(&descriptor, index, offset, bytes_per_row))
        .map_err(|error| self.on.failure(&error))?;
        Ok(keep(&mut self.textures, texture))
    }

    fn blit_textures(&mut self, copies: &[TextureBlit]) -> Answer<Handle> {
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let place = |[x, y]: [u32; 2]| rt::TexturePlace {
            slice: 0,
            level: 0,
            origin: [x, y, 0],
        };
        let whole = |[width, height]: [u32; 2]| [width, height, 1];
        let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
        let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
        for copy in copies {
            match *copy {
                TextureBlit::ToBuffer {
                    texture,
                    origin,
                    size,
                    buffer,
                    row,
                } => {
                    let (texture, buffer) = (self.held_texture(texture)?, self.held(buffer)?);
                    let rows = rows_layout(texture, size, row, buffer, 0)?;
                    blit.copy_from_texture_to_buffer(
                        texture,
                        place(origin),
                        whole(size),
                        buffer,
                        rows,
                    )
                }
                TextureBlit::FromBuffer {
                    buffer,
                    row,
                    size,
                    texture,
                    origin,
                } => {
                    let (texture, buffer) = (self.held_texture(texture)?, self.held(buffer)?);
                    let rows = rows_layout(texture, size, row, buffer, 0)?;
                    blit.copy_from_buffer(buffer, rows, whole(size), texture, place(origin))
                }
                TextureBlit::ToTexture {
                    from,
                    from_origin,
                    size,
                    to,
                    to_origin,
                } => blit.copy_from_texture(
                    self.held_texture(from)?,
                    place(from_origin),
                    whole(size),
                    self.held_texture(to)?,
                    place(to_origin),
                ),
            }
            .map_err(of_rt)?;
        }
        blit.end_encoding();
        command_buffer.commit().map_err(of_rt)?;
        Ok(keep(&mut self.command_buffers, command_buffer))
    }

    fn texture_usage(&mut self, texture: Handle) -> Answer<u64> {
        Ok(u64::from(
            self.held_texture(texture)?.descriptor().usage.as_raw(),
        ))
    }

    /// The bytes of the buffer a texture over a surface's planes lies over, whole: where the
    /// runtime's texture holds the planes, so what a pass stored into them.
    fn read_plane(&mut self, target: Handle) -> Answer<Vec<u8>> {
        let Some(&(_, buffer)) =
            (self.plane_buffers.iter()).find(|(texture, _)| *texture == target)
        else {
            return Err(Failure::unavailable("read_plane"));
        };
        let length = self.held(buffer)?.length() as usize;
        self.read_buffer(buffer, 0, length)
    }

    fn managed_naming(
        &mut self,
        way: crate::managed_naming::Way,
        libraries: crate::managed_naming::Libraries,
    ) -> Answer<Vec<u8>> {
        self.managed_naming_run(way, libraries)
    }

    fn managed_first_bytes(&mut self, bytes: &[u8]) -> Answer<Vec<u8>> {
        self.managed_first_bytes_run(bytes)
    }

    fn tiled_texture(
        &mut self,
        row: crate::tiled_textures::Row,
        examples: Option<Handle>,
    ) -> Answer<Vec<(&'static str, crate::tiled_textures::Seen)>> {
        self.tiled_texture_run(row, examples)
    }

    fn empty_command_buffers(&mut self) -> Answer<EmptyCommandBuffers> {
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let order: Arc<Mutex<Vec<String>>> = Arc::default();
        // A handler that sends the status its command buffer reads inside it, and records `name`
        // in `order` where one is given.
        let sender = |name: Option<&'static str>| {
            let (sent, received) = mpsc::channel();
            let order = Arc::clone(&order);
            let handler = move |own: &rt::CommandBuffer| {
                if let (Some(name), Ok(mut order)) = (name, order.lock()) {
                    order.push(name.to_owned());
                }
                let _ = sent.send(format!("{:?}", own.status()));
            };
            (handler, received)
        };
        let settled = |received: &mpsc::Receiver<String>| {
            (received.recv_timeout(ARRIVAL)).map_or(Status::NeverSettled, Status::read)
        };
        let queue = (self.on.device.new_command_queue(QUEUE_COMMAND_BUFFERS)).map_err(of_rt)?;
        // Alone on an idle queue.
        let alone = queue.command_buffer().map_err(of_rt)?;
        let (scheduled, in_scheduled) = sender(None);
        let (completed, in_completed) = sender(None);
        alone.add_scheduled_handler(scheduled).map_err(of_rt)?;
        alone.add_completed_handler(completed).map_err(of_rt)?;
        let kernel_before = kernel_times(&alone);
        let gpu_before = gpu_times(&alone);
        alone.commit().map_err(of_rt)?;
        let after_the_wait = waited(&alone);
        let statuses = [
            settled(&in_scheduled),
            settled(&in_completed),
            after_the_wait,
        ];
        let alone = Alone::new(
            statuses,
            (kernel_before, kernel_times(&alone)),
            Ok((gpu_before, gpu_times(&alone))),
        );
        // Behind a fill of the same queue.
        let block = (self
            .on
            .device
            .take_block(rt::MemoryClass::Private, FILL_BYTES))
        .map_err(of_rt)?;
        let target = (self.on.device.new_buffer(block.id, 0, FILL_BYTES, None)).map_err(of_rt)?;
        let fill = queue.command_buffer().map_err(of_rt)?;
        let mut blit = fill.blit_command_encoder().map_err(of_rt)?;
        (blit.fill_buffer(&target, 0..FILL_BYTES, 0x5a)).map_err(of_rt)?;
        blit.end_encoding();
        let (filled, _) = sender(Some(FILL));
        fill.add_completed_handler(filled).map_err(of_rt)?;
        let empty = queue.command_buffer().map_err(of_rt)?;
        // The empty one's completed handler records itself and reads the fill's status.
        let (fills_status, fill_read) = mpsc::channel();
        let (in_order, read_fill) = (Arc::clone(&order), fill.clone());
        (empty.add_completed_handler(move |_: &rt::CommandBuffer| {
            if let Ok(mut order) = in_order.lock() {
                order.push(EMPTY.to_owned());
            }
            let _ = fills_status.send(format!("{:?}", read_fill.status()));
        }))
        .map_err(of_rt)?;
        fill.commit().map_err(of_rt)?;
        empty.commit().map_err(of_rt)?;
        let after_the_wait = waited(&empty);
        let fills_status = settled(&fill_read);
        // Settled before the times are read: its handler may still be running.
        let _ = waited(&fill);
        let handler_order = order.lock().map(|order| order.clone()).unwrap_or_default();
        let behind = Behind::new(
            handler_order,
            [fills_status, after_the_wait],
            (
                seconds(empty.kernel_start_time()),
                seconds(fill.kernel_end_time()),
            ),
            Ok((gpu_times(&fill), gpu_times(&empty))),
        );
        Ok(EmptyCommandBuffers { alone, behind })
    }
}

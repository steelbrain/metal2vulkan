//! Compute pipeline states: the translator's kernel and its interface, and its `VkPipeline`s.
//!
//! The translator answers, lowering nothing, whether a kernel observes its threadgroup partition
//! (`Device::kernel_observes_partition`), where the cache directory holds neither a lowering of
//! its partial-threadgroups variant nor the answer a device before kept there, either of which
//! answers it. A kernel that does not observe it is lowered once,
//! as that variant, which runs its grid in tiles (`RuntimeFact::GridTiles`):
//! every direct dispatch runs in workgroups of 256 threads, each one tile of the grid whose sides
//! the translator's rule picks from the grid's extents (`grid_tile`) and its region carries, on
//! one `VkPipeline` made with the state. An image-only kernel's (`CompiledFunction::is_image_only`)
//! runs instead in workgroups of 16x16x1 over a grid one deep, on that one, and of a tile the
//! grid and the threadgroup size pick (`encoder::image_tile`) over a deeper one, on one
//! `VkPipeline` per tile made at its first dispatch. An indirect
//! dispatch runs at its own threadgroup size. A kernel that observes its partition is lowered
//! plainly: its whole grids, threadgroup dispatches and indirect dispatches run the plain module at
//! their own threadgroup size, and a `dispatchThreads` grid that is not a whole number of
//! threadgroups runs its partial-threadgroups variant at its size.
//! Each `VkPipeline` is keyed by its module, threadgroup size and threadgroup memory lengths. A
//! module keeps the first 8 it made and at most 56 more, the least recently dispatched one no
//! command buffer holds evicted past them, and a command buffer holds each of those 56 it
//! dispatches until it retires ([`Variants`]).
//!
//! What a state compiles is its content ([`KernelKey`]), never the state: the translator's key
//! of its descriptor and its `requiredThreadsPerThreadgroup`. Every state of one content shares
//! one [`Compiled`]: its translation, its modules' words and their `VkPipeline`s, its
//! variants and its notes. No shader module is kept: each make of a `VkPipeline` makes one of its
//! own from the words and destroys it once the create returns. The device's map of kernels holds
//! each content's (`kernel_map`), so a state of a content the map holds costs a lookup; past its
//! cap the map forgets the least recently used, which a state that took it keeps. What stays a
//! state's own is what the consumer gives it: the indices of its numbered samplers and the
//! constexpr samplers' elements it holds at them.
//!
//! A kernel whose tier runs each SIMD group as one subgroup, or as a 32-lane cluster of one, runs
//! only threadgroups of whole subgroups. A threadgroup that is not whole subgroups (32 threads
//! where each SIMD group is half of a 64-lane subgroup included) runs the kernel's
//! emulated-SIMD-group variant, whose SIMD groups exchange through threadgroup memory, at its own
//! size, whose last SIMD group may be partly filled, as Metal runs it.
//!
//! Each of those variants, and the two in one for a ragged grid of such threadgroups, is lowered
//! at its first need ([`Later`]): with the state where the threadgroup size it declares needs it,
//! but for the two in one, else by the first [`ComputePipelineState::prepare_dispatch`] or
//! dispatch that does.
//!
//! What a state's make is given is made at the make, as Metal compiles a state when it is made,
//! up to the driver's create: the modules of the dispatches it can name, with every refusal of its
//! whole module. The make then answers, and the one `VkPipeline` whose key the descriptor holds, the
//! content's main pipeline (a tiling kernel's tiles, an image-only kernel's square workgroups, and
//! an observing kernel's at the descriptor's `requiredThreadsPerThreadgroup`, or, with none, at
//! `[N, 1, 1]` for the bound `N` of threads its state declares), is made by the consumer's
//! [`ComputePipelineState::finish_pipeline`] call on a thread of its own, so the driver's compile
//! overlaps the program's work; a kernel past the stage bound makes it at the make, so that the
//! stage bound's refusal is the make's. Nothing the runtime records depends on when a
//! compile finishes: an encoding call whose `VkPipeline` is not made yet makes it, or waits for
//! the make in flight, then records, so there is one recorded form. Each such wait is a
//! first-use wait, counted with its time
//! ([`Metrics::first_use_waits`](crate::Metrics::first_use_waits)). No translation runs after the
//! make. Each make of a `VkPipeline` is kept in the device's counters as it ends
//! ([`Counters::variant_makes`](crate::Counters::variant_makes)): its key, who started it (a
//! `finish_pipeline` call, the state's make, a [`ComputePipelineState::prepare_dispatch`] call or
//! a first use) and the first-use waits that waited for it.

use crate::arrays::BINDINGS;
use crate::bound::Size;
use crate::cache::{self, Kept, Key};
use crate::command_functions::Stated;
use crate::constants::Constants;
use crate::counters::{FirstUse, Gauge, Metric, Origin, TranslatorCall, VariantMake, VariantStart};
use crate::device::{lock, Core};
use crate::encoder::{
    decide, imageblock_checked, short, size_checked, threadgroup_memory, Dispatch, Lengths, Module,
    Sizes, BUFFER_SLOTS,
};
use crate::error::{Error, Gap, KernelInputKind, Refusal};
use crate::fault::{Held, HeldKernel, PipelinePart};
use crate::hazard::Access;
use crate::index_tables::IndexTable;
use crate::kernel_map::{
    bound_slots, under_bindings, Chroma, Handles, KernelKey, Kinds, MadeFor, MEMO_ENTRIES,
};
use crate::last_used::{take_idle, LastUsed};
use crate::made::Made;
use crate::program::{Lives, Program};
use crate::reaper::{Free, Job};
use crate::ring::CHUNK;
use crate::sampler::{
    canonical, constexpr_notes, constexprs_read_a_border, hold_constexpr, release_constexpr, Uses,
};
use crate::stage::{Create, Heavy};
use crate::state_ids::{self, PipelineStateId, PipelineStateIdRefused, StateId};
use crate::times::host_time;
use ash::vk;
use metal2vulkan::device::KERNEL_BUFFER_BINDINGS;
use metal2vulkan::error::{
    Cause, Error as TranslationError, Feature, PartialThreadgroupsCause, Retry, Unsupported,
};
use metal2vulkan::library::{CompiledFunction, FunctionCompileKey};
use metal2vulkan::metal::{BindingAccess, BindingType, TextureType, TextureUsage};
use metal2vulkan::pipeline::{
    arena_bytes, threadgroup_constants, total_count, AccessSet, BindingSource, BufferKind,
    CombinedSampler, ComputePipeline, ComputePipelineDescriptor, DescriptorSetLayout,
    FunctionDescriptor, KernelVariant, LinkedFunctions, LoweringInputs, NumberedSampler,
    PrecisionNote, PushField, PushLoc, RuntimeFact, SampledType, SamplerRef, SlotClass,
    SlotInterface, SlotRef, SpecKey, Stage, StageEntries, StageSource, TextureAccess, TextureSlot,
    GRID_TILE_THREADS, INPUT_ATTACHMENT_SET, IN_PLACE_COLORS, SECOND_PLANE_SET,
};
use metal2vulkan::Budget;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

/// The stages of the layout's one push range, which every `vkCmdPushConstants` names: a
/// dispatch's and a draw's pushes are of one range over the compute, vertex and fragment stages.
pub(crate) const PUSH_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::ALL;

/// `MTLComputePipelineState`.
///
/// A cheap handle: clones share one state. A command buffer that dispatches with it keeps it until
/// it retires. States of one content (the kernel, its constant values and linked functions, and
/// the descriptor's fields that change the compile) share its translation and `VkPipeline`s;
/// each numbers its own samplers.
#[derive(Clone)]
pub struct ComputePipelineState {
    pub(crate) inner: Arc<PipelineInner>,
}

/// No Metal counterpart: the `VkPipeline` a dispatch of a compute state runs, as a key for a
/// consumer's pre-pass beside [`ComputePipelineState::prepare_dispatch`]
/// ([`ComputePipelineState::dispatch_variant`]). Two keys are equal exactly when their
/// dispatches run the same `VkPipeline`: of one compiled content, the same module, workgroup size,
/// threadgroup memory lengths, for a kernel that reaches an explicit imageblock, imageblock size,
/// and, for one whose private memory passes 16 KiB, both direct or both indirect. The states of one
/// content share its `VkPipeline`s, so their keys compare equal; keys of different contents never
/// do, on any device, even once one content is gone, so one memo serves every state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DispatchVariant {
    content: u64,
    module: Module,
    local: [u32; 3],
    lengths: Lengths,
    /// Its threadgroups are those a count the GPU alone reads names ([`Constant::CountedGroups`]).
    counted: bool,
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl ComputePipelineState {
    /// For the tests: the kernel function the state keeps, none for a kernel the consumer
    /// compiled.
    pub(crate) fn kept_kernel(&self) -> Option<&metal2vulkan::library::Function> {
        match self
            .inner
            .source
            .as_ref()
            .map(|(descriptor, _)| &descriptor.kernel)
        {
            Some(StageSource::Function(kernel)) => Some(&kernel.function),
            _ => None,
        }
    }

    /// For the tests: the bytes the state keeps of its kernel function's library: the whole
    /// library where it lives, the function's own module where it does not, 0 for a kernel the
    /// consumer compiled.
    pub(crate) fn kept_library_bytes(&self) -> usize {
        self.kept_kernel().map_or(0, |f| {
            (f.library()).map_or(f.bitcode().len(), |library| library.bytes().len())
        })
    }
}

#[cfg(test)]
impl DispatchVariant {
    /// For the tests: the key of content `content`'s whole module at one thread.
    pub(crate) fn of_content(content: u64) -> DispatchVariant {
        DispatchVariant {
            content,
            module: Module::Whole,
            local: [1, 1, 1],
            lengths: Lengths::default(),
            counted: false,
        }
    }
}

/// Metal's `maxTotalThreadsPerThreadgroup` of a kernel nothing bounds: Apple's 1024, which only a
/// declared bound brings Metal's answer below
/// (`ComputePipelineMetalInfo::metal_max_total_threads_per_threadgroup`).
const METAL_MAX_THREADS: u32 = 1024;

/// The bytes of a predicated walk's vote word (`RuntimeFact::PredicationVote`), which a kernel's
/// partial-threadgroups variant takes beside its threadgroup memory ([`Memory::vote`]), and which
/// [`Device::max_threadgroup_memory_length`](crate::Device::max_threadgroup_memory_length) leaves
/// room for.
pub(crate) const VOTE_BYTES: u32 = 4;

/// The number the next content takes, a [`Compiled`] or a [`crate::render::RenderCompiled`]: each
/// content made has its own, never reused in the process, which a [`DispatchVariant`] and an
/// execution's shape (`crate::indirect`) name it by.
pub(crate) static CONTENTS: AtomicU64 = AtomicU64::new(0);

pub(crate) struct PipelineInner {
    /// The list that keeps it (`crate::kept`).
    kept_by: crate::kept::KeptBy,
    /// What the state's content compiles to, shared with every state of that content.
    pub(crate) compiled: Arc<Compiled>,
    /// Its tag ([`ComputePipelineState::set_tag`]), read as an encoder sets the state.
    pub(crate) tag: AtomicU64,
    /// The samplers the state numbers and the indices the consumer gave them.
    pub(crate) numbered: Numbered,
    /// The number a command's record names it by; `None` for a state made without the descriptor's
    /// `supportIndirectCommandBuffers`.
    command: Option<StateId>,
    /// The program asked for its ID ([`ComputePipelineState::gpu_resource_id`]).
    named: OnceLock<()>,
    /// The descriptor of a state whose kernel is a function, and its content's key: what its
    /// variants are lowered from and kept under ([`PipelineInner::variant`]). `None` for a
    /// kernel the consumer compiled, which has none.
    source: Option<(ComputePipelineDescriptor, KernelKey)>,
    /// The state's variants ([`PipelineInner::variant`]), each under what it is made for: the last
    /// [`MEMO_ENTRIES`] taken, so a dispatch takes one again with no lookup of the device's map,
    /// and the state holds up to that many contents beside its own while it lives.
    taken: Mutex<LastUsed<MadeFor, Arc<Compiled>>>,
    /// The state's content for commands of an indirect command buffer
    /// ([`PipelineInner::commands_content`]), where it was made with
    /// `supportIndirectCommandBuffers`: held as long as the state. `None` for a kernel the consumer
    /// compiled.
    commands: Made<Option<Arc<Compiled>>>,
    /// The program of the handle the state was made through (`crate::program`): what lives there
    /// decides what the state is made for and what
    /// [`ComputePipelineState::finish_pipeline`] makes. A dispatch looks at its queue's.
    program: Arc<Program>,
    /// The state's first content for what its kernel reaches through a handle alone
    /// ([`Chroma::of_handles`]), and what it is for: made once, by the first dispatch that needs it
    /// or an earlier [`ComputePipelineState::finish_pipeline`], and held as long as the state.
    asked: Made<(Kinds, Arc<Compiled>)>,
    /// The state's content with the map of extended-range textures (`Kinds::maps`), where its
    /// own has none: made once, by the first dispatch that needs it or an earlier
    /// [`ComputePipelineState::finish_pipeline`], and held as long as the state. `None` for a
    /// kernel the consumer compiled.
    extended: Made<Option<Arc<Compiled>>>,
    /// What [`ComputePipelineState::kept_addresses`] answers, once asked.
    kept_addresses: OnceLock<u32>,
}

/// What one compute pipeline content ([`KernelKey`]) compiles to, shared by every state of it
/// and held by the device's map of kernels until the map forgets it.
pub(crate) struct Compiled {
    core: Arc<Core>,
    /// Its number ([`CONTENTS`]).
    pub(crate) id: u64,
    /// The module of whole grids, threadgroup dispatches and indirect dispatches of a kernel that
    /// observes its threadgroup partition; for a kernel that does not observe it, the module of
    /// indirect dispatches, and of every dispatch where it is the only one. Its interface numbers
    /// the state's samplers and answers Metal's state.
    pub(crate) whole: Kernel,
    /// How a direct dispatch runs.
    pub(crate) form: Form,
    /// The modules its dispatches run beside `whole`, each lowered at its first need. `None`
    /// where no dispatch can take one, and for a kernel the consumer compiled, which keeps the
    /// variant it was compiled under.
    later: Option<Box<Later>>,
    /// The translator's notes of where the kernel's answers may differ from Metal's, of its
    /// whole module, and its constexpr samplers' (`constexpr_notes`).
    notes: Vec<PrecisionNote>,
    /// What Metal's state answers of the content, beside its threads.
    answers: Answers,
    /// The kernel's linked functions, which number its function handles
    /// ([`ComputePipelineState::function_handle`]): none for a kernel the consumer compiled.
    pub(crate) linked: LinkedFunctions,
    /// The key of the content's main pipeline ([`Compiled::main_key`]), which a state's
    /// [`ComputePipelineState::finish_pipeline`] makes, or, for a kernel past the stage bound, its
    /// creation, but at a size that is only a declared bound of threads, where its first
    /// `prepare_dispatch` or dispatch asks for it; none where its descriptor holds no key of a `VkPipeline`.
    main: Option<DispatchVariant>,
    /// The key of an observing kernel's ragged grids at its main pipeline's size, on its
    /// partial-threadgroups variant ([`Compiled::ragged_key`]), made with the main pipeline, but
    /// past the stage bound, where the first `prepare_dispatch` or dispatch of one asks for it.
    ragged: Option<DispatchVariant>,
    /// Whether [`is_finished`](Self::is_finished) found them made, which they stay.
    finished: AtomicBool,
}

/// What Metal's compute state answers of a content beside its threads, from its whole module's
/// translation.
#[derive(Clone, Copy, Default)]
struct Answers {
    /// `staticThreadgroupMemoryLength` (`ComputePipelineMetalInfo`).
    static_threadgroup_memory_length: u32,
    /// `threadExecutionWidth` (`ComputePipelineMetalInfo`).
    thread_execution_width: u32,
    /// Whether the kernel declares an imageblock, as the compile's kept reflection answers it;
    /// `None` where the compile kept none.
    imageblock: Option<bool>,
    /// `requiredThreadsPerThreadgroup`: the descriptor's, zeros where it set none.
    required_threads_per_threadgroup: [u32; 3],
    /// `allocatedSize`: the bytes of the whole module's SPIR-V.
    allocated_size: u64,
}

impl Answers {
    /// `pipeline`'s answers, with `imageblock`.
    fn of(pipeline: &ComputePipeline, imageblock: Option<bool>) -> Answers {
        Answers {
            static_threadgroup_memory_length: pipeline.metal_info.static_threadgroup_memory_length,
            thread_execution_width: pipeline.metal_info.thread_execution_width,
            imageblock,
            required_threads_per_threadgroup: [0; 3],
            allocated_size: size_of_val(&*pipeline.stage.spirv) as u64,
        }
    }
}

/// Whether the kernel `function`, compiled for `descriptor`, declares an imageblock: what the
/// compile kept of its reflection answers, decoding nothing; `None` where it kept none (a binding
/// whose answer is unmeasured).
pub(crate) fn declares_imageblock(
    descriptor: &ComputePipelineDescriptor,
    function: &CompiledFunction,
) -> Option<bool> {
    let mut compiled = descriptor.clone();
    compiled.kernel = StageSource::Compiled(function.clone());
    let reflection = compiled.reflection(&Budget::standard()).ok()?;
    let mut bindings = reflection.bindings().iter();
    Some(bindings.any(|binding| matches!(binding.binding_type(), BindingType::Imageblock)))
}

/// The samplers a state numbers ([`Interface::numbered`]), the index the consumer gave each, and
/// the constexpr samplers' elements the state holds at theirs.
#[derive(Default)]
pub(crate) struct Numbered {
    samplers: Vec<NumberedSampler>,
    pub(crate) ids: Vec<u32>,
    /// Each constexpr sampler the state holds the elements of, by its place in `samplers`.
    held: Vec<usize>,
}

/// Whether a state of the module `whole` holds every constexpr sampler use of `later`, a variant
/// of the same entry: the samplers it numbers are its, and each use it samples
/// through is one of its, as a state holds the uses of its module ([`number`]); and whether its
/// texture slots' accesses are `whole`'s, which the state answers
/// ([`ComputePipelineState::texture_accesses`]) for every dispatch's hazards.
fn covers(whole: &Interface, later: &Interface) -> bool {
    debug_assert!(
        writes_no_more(
            (whole.writes_unbound, whole.buffers.iter().copied()),
            (
                later.writes_unbound && !later.writes_records,
                later.buffers.iter().copied()
            ),
        ),
        "a variant writes more than its state answers"
    );
    later.numbered == whole.numbered
        && later.textures == whole.textures
        && later.constexprs.iter().all(|(at, sampler)| {
            (whole.constexprs.iter())
                .any(|(held, used)| held == at && sampler_array(used) == sampler_array(sampler))
        })
}

/// Whether `later`, a content of the functions `whole` is a content of, writes no slot that `whole`
/// does not write, and past the slots only where `whole` may: each content's unbound write and its
/// slots. It holds of every content of a state, which an assertion checks at each make: the
/// translator reads what a function writes from its specialized AIR (the functions, their
/// constants and linked functions, and the OpenCL mode, which every content of a state shares),
/// and no lowering input changes it.
pub(crate) fn writes_no_more<S: PartialEq>(
    whole: (bool, impl Iterator<Item = (S, Access)> + Clone),
    later: (bool, impl Iterator<Item = (S, Access)>),
) -> bool {
    (whole.0 || !later.0)
        && (later.1.filter(|(_, access)| access.writes())).all(|(slot, _)| {
            (whole.1.clone()).any(|(written, access)| written == slot && access.writes())
        })
}

/// The border sampler array, of a plain use's samplers with another border colour.
const BORDER_ARRAY: usize = 3;

/// The sampler array of a constexpr sampler's use: 0 plain, 1 comparison, 2 integer texture.
fn sampler_array(sampler: &CombinedSampler) -> usize {
    match (sampler.compare, sampler.integer) {
        (true, _) => 1,
        (false, true) => 2,
        (false, false) => 0,
    }
}

/// The state's numbered samplers: `sampler_ids` gives an index to each of its module `whole`'s,
/// and each constexpr sampler it samples through takes the device sampler of each use at its
/// index.
fn number(
    core: &Core,
    whole: &Interface,
    sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
) -> Result<Numbered, Error> {
    let samplers = whole.numbered.clone();
    let unstated = || gap(KernelInputKind::ConstexprSampler);
    number_samplers(core, samplers, &whole.constexprs, sampler_ids, unstated)
}

/// A state's numbered samplers `samplers`: `sampler_ids` gives an index to each, and each
/// constexpr sampler of `uses` (by its place in `samplers`, with its use) takes the device sampler
/// of each use at its index. `gap` is the error of a use whose sampler the translator cannot
/// state.
pub(crate) fn number_samplers(
    core: &Core,
    samplers: Vec<NumberedSampler>,
    uses: &[(usize, CombinedSampler)],
    sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    gap: fn() -> Error,
) -> Result<Numbered, Error> {
    let ids = sampler_ids(&samplers)?;
    if ids.len() != samplers.len() {
        return Err(Error::Refused(Refusal::SamplerIds {
            numbered: samplers.len(),
            given: ids.len(),
        }));
    }
    let profile = core.translator.profile();
    let mut numbered = Numbered {
        samplers,
        ids,
        held: Vec::new(),
    };
    for (at, sampler) in numbered.samplers.iter().enumerate() {
        let NumberedSampler::Constexpr(words) = *sampler else {
            continue;
        };
        // Any refusal gives back the elements the constexpr samplers before this one took.
        let held = constexpr_uses(profile, uses, at, gap).and_then(|held| {
            if held.iter().all(Option::is_none) {
                return Ok(false);
            }
            hold_constexpr(core, numbered.ids[at], words, held).map(|()| true)
        });
        match held {
            Ok(true) => numbered.held.push(at),
            Ok(false) => {}
            Err(error) => {
                numbered.release(core);
                return Err(error);
            }
        }
    }
    Ok(numbered)
}

/// The device sampler of each sampler array the uses of `uses` at place `at` sample through.
fn constexpr_uses(
    profile: &metal2vulkan::device::DeviceProfile,
    uses: &[(usize, CombinedSampler)],
    at: usize,
    gap: fn() -> Error,
) -> Result<Uses<metal2vulkan::vk::SamplerDesc>, Error> {
    let mut held = Uses::default();
    for (_, sampler) in uses.iter().filter(|(place, _)| *place == at) {
        let desc = sampler
            .constexpr_sampler(profile)
            .map_err(Error::translation)?
            .ok_or_else(gap)?;
        held[sampler_array(sampler)] = Some(canonical(desc));
        // Beside a plain use's, the sampler of another border colour at the same index.
        let border = (sampler.constexpr_border_sampler(profile)).map_err(Error::translation)?;
        if let Some(border) = border {
            held[BORDER_ARRAY] = Some(canonical(border));
        }
    }
    Ok(held)
}

impl Numbered {
    /// Gives up the constexpr samplers' elements the state holds.
    pub(crate) fn release(&mut self, core: &Core) {
        for at in self.held.drain(..) {
            if let NumberedSampler::Constexpr(words) = self.samplers[at] {
                release_constexpr(core, self.ids[at], words);
            }
        }
    }
}

/// Who meets a variant made at its first need ([`Compiled::variant_kernel`]): a consumer's
/// [`ComputePipelineState::prepare_dispatch`], the make of a state that declares its threadgroup
/// size, or a dispatch, which make it from their state's descriptor (`None` for a kernel the
/// consumer compiled), or a key's reader ([`ComputePipelineState::dispatch_variant`]), which
/// makes nothing.
#[derive(Clone, Copy)]
pub(crate) enum Need<'a> {
    Prepare(Option<&'a ComputePipelineDescriptor>),
    Dispatch(Option<&'a ComputePipelineDescriptor>),
    Key,
}

/// The variants of a kernel function's content beside its whole module, each lowered at its first
/// need ([`Compiled::variant_kernel`]) and once.
///
/// A make that ended by a passing error ([`passes`]) keeps nothing: the next need makes it again.
struct Later {
    /// The inputs of the plain module, which each variant's are made of
    /// (`LoweringInputs::kernel_variant`): the content holds no descriptor of its own, and takes
    /// the one of the state that needs a variant first.
    plain: LoweringInputs,
    /// An observing kernel's partial-threadgroups variant ([`Module::Partial`]).
    partial: Made<Lowered>,
    /// The emulated-SIMD-group variant of a kernel whose whole module runs only whole SIMD groups
    /// ([`Module::Emulated`]).
    emulated: Made<Lowered>,
    /// The partial-threadgroups variant on emulated SIMD groups of an observing kernel whose
    /// partial-threadgroups variant runs only whole SIMD groups ([`Module::EmulatedPartial`]).
    emulated_partial: Made<Lowered>,
}

impl Later {
    /// No variant of the plain module's inputs `plain` lowered yet, the partial-threadgroups one
    /// known to be refused where `refused` says why.
    fn new(plain: LoweringInputs, refused: Option<VariantRefusal>) -> Later {
        Later {
            plain,
            partial: refused.map_or_else(Made::default, |why| Lowered::Refused(why).into()),
            emulated: Made::default(),
            emulated_partial: Made::default(),
        }
    }

    /// The variant whose module `module` is, and what the translator lowers for it: none for the
    /// content's own.
    fn of(&self, module: Module) -> Option<(&Made<Lowered>, KernelVariant)> {
        match module {
            Module::Whole | Module::Tiles => None,
            Module::Partial => Some((&self.partial, KernelVariant::PartialThreadgroups)),
            Module::Emulated => Some((&self.emulated, KernelVariant::EmulatedSimdgroups)),
            Module::EmulatedPartial => Some((
                &self.emulated_partial,
                KernelVariant::EmulatedPartialThreadgroups,
            )),
        }
    }
}

/// Whether `error` is the host's state at the call and not the translator's answer to the input
/// (its deadline, a cancel, an allocation the host refused): of such a one nothing is kept, so the
/// next need asks the translator again.
pub(crate) fn passes(error: &TranslationError) -> bool {
    error.retry() == Retry::Later
}

/// What a test makes of the host under a thread's calls into the translator ([`budget`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Host {
    /// As it is.
    Idle,
    /// The call after so many is past its deadline as it begins, and those after it are not.
    Late(u32),
    /// Each call's budget is of the first length, of which the second is gone as the call begins.
    Slow(std::time::Duration, std::time::Duration),
    /// It counts the budgets given, from this many.
    Counts(u32),
    /// Each call waits as it begins until the test lets it go.
    Held(&'static HeldCalls),
}

/// The calls of [`Host::Held`]: whether one has begun, and whether they go on.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
#[derive(Debug, Default)]
pub(crate) struct HeldCalls {
    pub(crate) begun: std::sync::atomic::AtomicBool,
    pub(crate) go: std::sync::atomic::AtomicBool,
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
thread_local! {
    /// This thread's [`Host`].
    pub(crate) static HOST: std::cell::Cell<Host> = const { std::cell::Cell::new(Host::Idle) };
}

/// The budget of one call into the translator: 20 seconds of its own ([`Budget::standard`]), so
/// that a make of several lowerings gives each what the first had.
fn budget() -> Budget {
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    match HOST.get() {
        Host::Idle => {}
        Host::Late(0) => {
            HOST.set(Host::Idle);
            return Budget::with_deadline(Some(std::time::Instant::now()));
        }
        Host::Late(after) => HOST.set(Host::Late(after - 1)),
        Host::Slow(length, gone) => {
            let budget = Budget::with_deadline(std::time::Instant::now().checked_add(length));
            std::thread::sleep(gone);
            return budget;
        }
        Host::Counts(given) => HOST.set(Host::Counts(given + 1)),
        Host::Held(calls) => {
            use std::sync::atomic::Ordering::SeqCst;
            calls.begun.store(true, SeqCst);
            while !calls.go.load(SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
    Budget::standard()
}

/// What the lowering of a kernel's variant gave ([`Later`]). A dispatch that needs it runs its
/// module, or reports why there is none.
pub(crate) enum Lowered {
    /// The module, and the translator's notes of it.
    Made(Box<Kernel>, Vec<PrecisionNote>),
    /// The translator refused the variant (`Unsupported`), now or on a device on the cache
    /// directory before (which keeps that it refused, and why: `VariantRefusal`): the need's
    /// own refusal, the variant's gap.
    Refused(VariantRefusal),
    /// The translator's lowering or compile of the variant failed otherwise, a translator bug or
    /// a limit among them: the need reports this error.
    Translation(TranslationError),
    /// The variant reads what the compute encoder does not supply ([`Gap::KernelInput`] of the
    /// kind).
    Unsupplied(KernelInputKind),
}

/// Why the translator refused a kernel's variant, which the cache directory keeps with the
/// refusal and a dispatch's [`Gap::PartialThreadgroups`] names
/// ([`PartialThreadgroupsSite`](crate::PartialThreadgroupsSite)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VariantRefusal {
    /// A structure of the kernel's the variant does not take: `Unsupported{PartialThreadgroups}`
    /// of a cause.
    Structure(PartialThreadgroupsCause),
    /// Any other refusal of its lowering or compile.
    Translator,
}

impl VariantRefusal {
    /// Why the translator's refusal `refused` refused the variant: the partial-threadgroups
    /// cause it names, if any.
    pub(crate) fn of(refused: &Unsupported) -> VariantRefusal {
        match refused.cause {
            Some(Cause::PartialThreadgroups(cause)) => VariantRefusal::Structure(cause),
            _ => VariantRefusal::Translator,
        }
    }
}

/// How a state runs a direct dispatch.
pub(crate) enum Form {
    /// The kernel does not observe its threadgroup partition: `whole`, its partial-threadgroups
    /// variant, runs its grid in tiles (`RuntimeFact::GridTiles`): every direct dispatch in
    /// workgroups of `GRID_TILE_THREADS`, each a `grid_tile` tile of its grid, whatever the
    /// threadgroup size.
    Tiled,
    /// The kernel does not observe its partition and is image-only
    /// (`CompiledFunction::is_image_only`): `whole` runs a direct dispatch at `MultiRegion` 0,
    /// whatever the threadgroup size, in workgroups of [`SQUARE`] over a grid one deep and of its
    /// `encoder::image_tile` over a deeper one, a tile deeper than `DEEP_THREADGROUP` as one row
    /// (`DeepThreadgroup`, [`Constant::Threadgroup`]).
    Square,
    /// The kernel observes its partition: a dispatch runs at its own threadgroup size on the plain
    /// module, which is the content's, and a `dispatchThreads` grid that is not a whole number of
    /// threadgroups on the partial-threadgroups variant ([`Later`]), where the content has a
    /// function to lower it from.
    Sized,
}

/// One translated module of a state, its interface, and the `VkPipeline`s made of it so far.
pub(crate) struct Kernel {
    code: Code,
    /// The module's entry point.
    entry: &'static CStr,
    pub(crate) interface: Interface,
    /// What it was made from, for the device's slowest pipeline makes
    /// ([`Counters::slow_pipelines`](crate::Counters::slow_pipelines)).
    origin: Origin,
    /// How it uses its buffers, for a loss ([`crate::HeldPipeline::kernel`]): none for a hand-made
    /// one of the tests.
    uses: Option<HeldKernel>,
    /// The `VkPipeline`s made so far, by their specialization.
    variants: Variants,
}

/// What a kernel's `VkPipeline`s are created from.
enum Code {
    /// A module at or under the stage bound: its words, of which each `VkPipeline`'s create
    /// makes a shader module of its own, specialized for it (`Create::specialize`) and destroyed
    /// once the create returns.
    Module(Arc<[u32]>),
    /// A module past the stage bound: each `VkPipeline` is made from its helper's cache data
    /// alone, through a shader module of that make's own, made from the module's words
    /// specialized for it and destroyed once the create returns (`crate::stage`).
    Heavy(Heavy),
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl Kernel {
    /// Its module's words, before a pipeline's specialization.
    pub(crate) fn words(&self) -> &[u32] {
        self.code.words()
    }
}

impl Code {
    /// The module's words.
    fn words(&self) -> &[u32] {
        match self {
            Code::Module(words) => words,
            Code::Heavy(heavy) => &heavy.words,
        }
    }
}

/// The variants of a kernel that each have a cell of their own.
const VARIANT_CELLS: usize = 8;

/// The variants past its cells a kernel keeps for its later dispatches: with the cells, 64.
const LISTED_VARIANTS: usize = 56;

/// A kernel's `VkPipeline`s, by their specialization. The first [`VARIANT_CELLS`] made each fill
/// a cell of their own, which a dispatch reads with no lock, and stay while the kernel lives. Any
/// made past them are listed under the lock, the least recently dispatched first: a make past
/// [`LISTED_VARIANTS`] of them first evicts the least recently dispatched ones no command buffer
/// holds ([`Listed`]), to the reaper, until [`LISTED_VARIANTS`] less one remain, and where every
/// one is held it evicts none, so the kernel keeps 64 and those work not yet retired held at its
/// last make. A making holds the lock only to enter its variant as pending and to keep what it
/// made, so makes of different variants run at once and one variant is made once at a time.
#[derive(Default)]
struct Variants {
    cells: [OnceLock<(DispatchVariant, Twins)>; VARIANT_CELLS],
    more: Mutex<More>,
    /// Signalled when a make ends, made or failed: a dispatch waiting for its pending variant
    /// looks again.
    ended: Condvar,
}

/// What [`Variants`] keeps under its lock.
#[derive(Default)]
struct More {
    /// The variants made past the cells, the least recently dispatched first.
    made: Vec<Arc<Listed>>,
    /// The variants a thread is making now.
    pending: Vec<Making>,
}

/// A variant a thread is making now, and the first-use waits that wait for it
/// ([`VariantMake::waits`]): how many, and when the earliest began.
struct Making {
    variant: DispatchVariant,
    waits: u32,
    first_wait: u64,
}

/// A kernel's variant past its cells ([`Variants`]). The kernel's list holds it, and so does
/// each command buffer not yet retired that dispatched it, from the first such dispatch: a hold is
/// taken only under the list's lock, so a variant the lock finds with the list's count alone is
/// idle, and stays idle while the lock is held.
pub(crate) struct Listed {
    variant: DispatchVariant,
    pipeline: Twins,
}

/// The `VkPipeline` a draw or dispatch runs where its function reaches a texture buffer: its plain
/// one or its words twin, and what asks for the twin.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WordsRun {
    /// The plain one.
    Plain,
    /// The twin: a texture buffer held as words is bound, or lives where a handle may name it.
    Held,
    /// Either, as its submission finds, for a heap the encoder declared alone
    /// ([`Metrics::heap_word_runs`]): a call that states its counts is recorded with both
    /// (`crate::either`), and any other with the twin.
    ///
    /// [`Metrics::heap_word_runs`]: crate::Metrics::heap_word_runs
    Heap,
}

impl WordsRun {
    /// Of a function a texture buffer held as words is bound to (`bound`), or that reaches one
    /// through a handle (`handles`), in an encoder of a queue of `program` that declared a heap
    /// (`heaps`).
    pub(crate) fn of(program: &Program, bound: bool, handles: bool, heaps: bool) -> WordsRun {
        if bound || handles && program.live(Lives::WordBuffer) > 0 {
            WordsRun::Held
        } else if handles && heaps {
            WordsRun::Heap
        } else {
            WordsRun::Plain
        }
    }

    /// Whether the call is recorded with the twin alone, `counts` where it states its counts.
    pub(crate) fn twin(self, counts: bool) -> bool {
        match self {
            WordsRun::Plain => false,
            WordsRun::Held => true,
            WordsRun::Heap => !counts,
        }
    }
}

/// A variant's `VkPipeline`s: its module's specialized with `SpecKey::TexelBufferWords` false,
/// and, where the module declares that constant ([`Interface::words`]), its words twin, the same
/// module specialized with it true, made in the same make; null where the module declares none.
#[derive(Clone, Copy)]
pub(crate) struct Twins {
    plain: vk::Pipeline,
    words: vk::Pipeline,
}

impl Twins {
    /// The pipeline a dispatch that binds a texture buffer held as words where the kernel reaches
    /// it runs (`words`), or the plain one.
    pub(crate) fn of(self, words: bool) -> vk::Pipeline {
        match words && self.words != vk::Pipeline::null() {
            true => self.words,
            false => self.plain,
        }
    }
}

impl More {
    fn pending(&self, key: &DispatchVariant) -> Option<usize> {
        (self.pending.iter()).position(|making| making.variant == *key)
    }

    /// Where the list holds the variant `key`.
    fn listed(&self, key: &DispatchVariant) -> Option<usize> {
        (self.made.iter()).position(|listed| listed.variant == *key)
    }
}

impl Variants {
    /// The pipeline of the variant `key` where its cell holds it, read with no lock; `more`, the
    /// list past the cells, where they are all full.
    fn in_cells(&self, key: &DispatchVariant) -> Result<Twins, bool> {
        for cell in &self.cells {
            match cell.get() {
                Some((variant, pipeline)) if variant == key => return Ok(*pipeline),
                Some(_) => {}
                // Cells fill in order, under the lock: none after an empty one is full.
                None => return Err(false),
            }
        }
        Err(true)
    }

    /// The pipeline of the variant `key` where it is made, read under the lock `more` is.
    fn made(&self, more: &More, key: &DispatchVariant) -> Option<Twins> {
        match self.in_cells(key) {
            Ok(pipeline) => Some(pipeline),
            Err(false) => None,
            Err(true) => more.listed(key).map(|at| more.made[at].pipeline),
        }
    }

    /// [`made`](Self::made) for a dispatch: a listed variant becomes the most recently
    /// dispatched, and `hold` takes it for the dispatch's command buffer under the lock.
    fn dispatched(
        &self,
        more: &mut More,
        key: &DispatchVariant,
        hold: &mut impl FnMut(&Arc<Listed>),
    ) -> Option<Twins> {
        match self.in_cells(key) {
            Ok(pipeline) => Some(pipeline),
            Err(false) => None,
            Err(true) => {
                let at = more.listed(key)?;
                more.made[at..].rotate_left(1);
                let listed = more.made.last()?;
                hold(listed);
                Some(listed.pipeline)
            }
        }
    }

    /// Keeps `pipeline`, of `variant`, under the lock `more` is, counted live: in the first empty
    /// cell, else listed as the most recently dispatched, a list of [`LISTED_VARIANTS`] first
    /// evicting its least recently dispatched idle ones; the listed variant, for a dispatch's hold.
    fn keep<'m>(
        &self,
        core: &Core,
        more: &'m mut More,
        variant: DispatchVariant,
        pipeline: Twins,
    ) -> Option<&'m Arc<Listed>> {
        core.counters.rise(Gauge::KernelVariants);
        if pipeline.words != vk::Pipeline::null() {
            core.counters.rise(Gauge::WordPipelines);
        }
        // Only a making fills a cell, under the lock: the empty one stays empty until this.
        if let Some(cell) = self.cells.iter().find(|cell| cell.get().is_none()) {
            let _ = cell.set((variant, pipeline));
            return None;
        }
        for listed in take_idle(&mut more.made, LISTED_VARIANTS - 1, |listed| listed) {
            // The list's count is the last: no command buffer that dispatched it is left.
            if let Some(Listed { pipeline, .. }) = Arc::into_inner(listed) {
                give_back(core, pipeline);
            }
        }
        more.made.push(Arc::new(Listed { variant, pipeline }));
        more.made.last()
    }

    /// Every pipeline, taken out to give back.
    fn drain(&mut self) -> impl Iterator<Item = Twins> + '_ {
        let more = self.more.get_mut().unwrap_or_else(PoisonError::into_inner);
        (self.cells.iter_mut())
            .filter_map(|cell| cell.take().map(|(_, pipeline)| pipeline))
            .chain(more.made.drain(..).map(|listed| listed.pipeline))
    }
}

/// Gives a kernel's variant's `pipeline`s to the reaper, no longer counted live.
fn give_back(core: &Core, pipeline: Twins) {
    core.counters.fall(Gauge::KernelVariants);
    core.reaper.give(Job::Free(Free::Pipeline(pipeline.plain)));
    if pipeline.words != vk::Pipeline::null() {
        core.counters.fall(Gauge::WordPipelines);
        core.reaper.give(Job::Free(Free::Pipeline(pipeline.words)));
    }
}

/// A variant entered as pending under [`Variants`]'s lock, for the thread that makes it, started
/// by `start` at `began`: the entry leaves when this ends, made or not, panicking included, what
/// it made is kept, and `hold` takes it where it is listed, the make is kept in the device's
/// counters ([`Counters::variant_makes`](crate::Counters::variant_makes)), and the waiting
/// dispatches wake.
struct Pending<'a, H: FnMut(&Arc<Listed>)> {
    variants: &'a Variants,
    core: &'a Core,
    variant: DispatchVariant,
    start: VariantStart,
    began: u64,
    made: Option<Twins>,
    hold: &'a mut H,
}

impl<H: FnMut(&Arc<Listed>)> Drop for Pending<'_, H> {
    fn drop(&mut self) {
        let mut more = lock(&self.variants.more);
        let at = more.pending(&self.variant);
        let making = at.map(|at| more.pending.swap_remove(at));
        let made = self.made.is_some();
        if let Some(pipeline) = self.made.take() {
            let kept = (self.variants).keep(self.core, &mut more, self.variant, pipeline);
            if let Some(listed) = kept {
                (self.hold)(listed);
            }
        }
        drop(more);
        let ended = host_time();
        let (waits, first_wait) = making.map_or((0, 0), |making| (making.waits, making.first_wait));
        self.core.counters.variant_made(|number| VariantMake {
            number,
            variant: self.variant,
            start: self.start,
            began: self.began,
            ended,
            made,
            waits,
            first_wait,
        });
        self.variants.ended.notify_all();
    }
}

/// What the runtime needs of a kernel, from the translator.
pub(crate) struct Interface {
    /// The kernel's constant data, where its module holds none of it.
    pub(crate) constant_data: Option<Constants>,
    /// Each buffer slot the kernel uses, with its access.
    pub(crate) buffers: Vec<(u32, Access)>,
    /// The buffer slot of each place of set 0, in place order, and whether the kernel reaches it
    /// through a uniform buffer there (binding `31 + place`, `DeviceProfile::binds_constant_buffers`)
    /// rather than a storage buffer (binding `place`), on a device that binds them
    /// (`crate::bound`); empty where it reaches every one at its device address.
    pub(crate) views: Vec<(u32, bool)>,
    /// Where each place of [`Interface::views`] has its slot's bind offset ([`FieldValue::BindOffset`]),
    /// which is made with the view's descriptor: `None` for a uniform view's.
    pub(crate) view_words: Vec<Option<Place>>,
    /// Each slot of [`Interface::views`] the kernel reaches through a uniform view, with the
    /// alignment its module takes the slot's address to have, less 1, as
    /// [`FieldValue::BindOffset`]'s `mask`: no field carries it, since the view starts at the
    /// slot's address, so the dispatch checks the address against it here.
    pub(crate) uniform_masks: Vec<(u32, u64)>,
    /// What the kernel takes of each slot of Metal's buffer table, by slot, through the last it
    /// uses ([`slot_uses`]): all that a bind, and the dispatch behind it, look at where another
    /// buffer, or the same at another offset, is bound there.
    pub(crate) slots: Box<[SlotUse]>,
    /// Each texture slot the kernel uses, with its access.
    pub(crate) textures: Vec<(u32, Access)>,
    /// Each texture slot the kernel uses, with the usage Metal asks of the texture bound there
    /// ([`slot_usage`]).
    pub(crate) usages: Vec<(u32, TextureUsage)>,
    /// The texture slots the kernel samples, gathers or reads as `float` through a sampled image,
    /// bit `i` slot `i`: those whose texels a content with the map of extended-range textures
    /// maps (`Kinds::maps`).
    pub(crate) extended_slots: u128,
    /// Each texture slot the kernel reads through its storage image (`TextureSlot::storage`, a
    /// `read_write` slot it reads), which takes no swizzle: the content lowered for a swizzled
    /// texture bound there applies it.
    pub(crate) storage_reads: Vec<u32>,
    /// Whether the kernel is of OpenCL mode (`RuntimeFact::OpenClMode`), which reads each 1D image
    /// as the 2D texture Apple's OpenCL binds for it: a 1D or 1D array texture bound at any of its
    /// texture slots, which Apple's OpenCL never binds, is `Gap::OpenClLineTexture`.
    pub(crate) open_cl_mode: bool,
    /// Each texture slot whose storage image the kernel declares without a format
    /// (`TextureSlot::declared_format`), whose reads and writes the bound texture's format answers
    /// without one: a slot declared with one (a texture atomic's) takes neither answer.
    pub(crate) formatless: Vec<u32>,
    /// The texture slots that may take the rows of the texture bound there (`TextureSlot::rows`),
    /// bit `i` slot `i`: decided from the function's structure under any lowering, so the state's
    /// own content names them, and a dispatch that binds a texture held as rows there runs the
    /// content lowered under `LoweringInputs::texture_rows` (`crate::encoder`).
    pub(crate) rows: u128,
    /// The texture slots the kernel reaches through a storage image or a storage texel buffer
    /// (`TextureSlot::storage`, a `write` or `read_write` slot), bit `i` slot `i`: a slot that
    /// takes the rows reads and writes the storage texel-buffer element there, and any other the
    /// uniform one.
    pub(crate) storage: u128,
    /// The samplers a state of the kernel numbers, in Metal's order
    /// (`PipelineInterface::numbered_samplers`).
    pub(crate) numbered: Vec<NumberedSampler>,
    /// Each constexpr sampler the kernel samples through, by its place in
    /// [`Interface::numbered`], with its use.
    pub(crate) constexprs: Vec<(usize, CombinedSampler)>,
    /// Whether the kernel reads through an address that is not one of its bound slots.
    pub(crate) reads_unbound: bool,
    /// Whether the kernel copies render commands (`RuntimeFact::CommandCopies`).
    pub(crate) copies_commands: bool,
    /// Whether the kernel copies dispatches (`RuntimeFact::DispatchCopies`).
    pub(crate) copies_dispatches: bool,
    /// What the kernel encodes that no command's record holds (`crate::command_functions`).
    pub(crate) encodes: Stated,
    /// Whether the kernel does any of the three, asked once where a dispatch's facts are found.
    pub(crate) reaches_commands: bool,
    /// Whether the kernel may read, sample or gather a `float` colour texture through a handle
    /// (`PipelineInterface::handle_float_images`): while a 4:2:2 texture lives in its program, a
    /// dispatch of it runs its content lowered under `LoweringInputs::chroma_handles`, and while
    /// a texture with a second plane lives, its content lowered under
    /// `LoweringInputs::two_plane_handles`, and while one of `BGR10_XR_sRGB` lives, its content
    /// lowered under `LoweringInputs::xr_srgb_handles`.
    pub(crate) handle_float_images: bool,
    /// Whether the kernel may write a plain 2D texture as `float` through a handle
    /// (`PipelineInterface::handle_float_writes`): it runs its content lowered under
    /// `LoweringInputs::padded_handles` while a padded 10-bit plane lives, as one that reads one so.
    pub(crate) handle_float_writes: bool,
    /// Whether the kernel may read a texture buffer through a handle
    /// (`PipelineInterface::handle_texel_reads`): while one that reads through a swizzle lives in
    /// its queue's program, a dispatch runs the content lowered under `LoweringInputs::texel_swizzles`.
    pub(crate) handle_texel_reads: bool,
    /// Whether the kernel may sample a colour texture through a sampler it reaches through a handle
    /// (`PipelineInterface::handle_samplers`): while a sampler state that reads a border lives
    /// beside an extended-range texture, a dispatch runs the content lowered under
    /// `LoweringInputs::extended_borders`.
    pub(crate) handle_samplers: bool,
    /// Whether the kernel reads set 1, the texture and sampler arrays ([`reads_arrays`]): its
    /// pipeline's bind binds set 1 first where its command buffer has not.
    pub(crate) arrays: bool,
    /// Whether the kernel reads set 2, the second-plane array ([`reads_second_planes`]): its
    /// pipelines are made with the device's second layout, and a dispatch of it binds set 2 first
    /// where its command buffer has not.
    pub(crate) planes: bool,
    /// Whether the kernel writes through an address that is not one of its bound slots.
    pub(crate) writes_unbound: bool,
    /// Whether it writes so through the slots' addresses in a command's record alone
    /// (`LoweringInputs::indirect_records`), which its state's own module writes as slots.
    pub(crate) writes_records: bool,
    /// Whether the kernel may reach a texture through its storage image through an address that
    /// is not one of its bound slots (`PipelineInterface::unbound_storage_textures`): an
    /// argument buffer's `access::write` or `access::read_write` texture, a resource ID.
    pub(crate) unbound_storage: bool,
    /// Whether the kernel may write a texture so (`PipelineInterface::writes_unbound_textures`): a
    /// texture it only reads through a handle that may write one is none.
    pub(crate) writes_handles: bool,
    /// Whether the kernel may reach a resource through something other than its bound slots, for
    /// any use (`PipelineInterface::reaches_unbound_handles`): a command buffer that dispatches it
    /// holds every release committed after it until it retires (`crate::command::Gpu::unbound`).
    pub(crate) reaches_unbound: bool,
    /// Whether the kernel may reach a texture: it uses a texture slot, or may reach a resource
    /// through something else ([`Interface::reaches_unbound`]), so an argument buffer's texture, a
    /// heap's or a declared one. What a dispatch finds of the bound textures
    /// ([`crate::encoder`]) is nothing for a kernel that cannot.
    pub(crate) reaches_textures: bool,
    /// Whether the kernel writes memory another invocation or a later command can read
    /// (`PipelineInterface::writes_memory`): a dispatch of a kernel without it records nothing.
    pub(crate) has_effects: bool,
    /// Bytes of the push window the fields use.
    pub(crate) push_len: u32,
    /// The length of the ring block of the fields past the window, a multiple of 16; 0 where
    /// every field is in the window.
    pub(crate) block_len: u32,
    /// The offset in the window of the ring block's address, a `u64`, where there is a block.
    pub(crate) block_address: u32,
    /// The parameters.
    pub(crate) fields: Vec<Field>,
    /// Those of them but the views' words ([`Interface::view_words`]).
    pub(crate) other_fields: Vec<Field>,
    /// Those of them a dispatch gives values of its own whatever the encoder has bound
    /// ([`of_each_dispatch`]).
    pub(crate) own_fields: Vec<Field>,
    /// Whether the encoder's stage-in region is one of them.
    pub(crate) stage_in_region: bool,
    /// Those of them that ask something of a bound texture beside its ID and its format's word
    /// ([`of_textures`]).
    pub(crate) texture_fields: Vec<Field>,
    /// The device's tables whose addresses are among them, a bit each (`IndexTable::bit`,
    /// [`tables_of`]).
    pub(crate) tables: u8,
    /// The bytes of each invocation's slot in the kernel's private arena
    /// (`RuntimeFact::PrivateArena`), where its private memory passes the translator's floor: a
    /// dispatch of it takes the runtime's arena (`crate::arena`, [`FieldValue::PrivateArena`]).
    pub(crate) private_arena: Option<u32>,
    /// The bytes of each cell of the kernel's explicit imageblock (`RuntimeFact::ImageblockSize`),
    /// where it reaches one. Its extent is what `setImageblockWidth:height:` sets, which each
    /// `VkPipeline` specializes (`Lengths::imageblock`).
    pub(crate) imageblock: Option<u32>,
    /// The kernel's specialization constants: each one's id and what sets it.
    pub(crate) constants: Vec<(u32, Constant)>,
    /// Where the kernel declares `SpecKey::TexelBufferWords`, what a dispatch reads to pick its
    /// words twin ([`Kernel::binds_words`]).
    pub(crate) words: Option<WordReach>,
    /// The index of each threadgroup memory argument the kernel takes, in the order of
    /// [`DispatchVariant`]'s lengths' words.
    pub(crate) threadgroups: Vec<u32>,
    /// `maxTotalThreadsPerThreadgroup`.
    pub(crate) max_total_threads: u32,
    /// Metal's `maxTotalThreadsPerThreadgroup` for the kernel before this device's limits
    /// (`ComputePipelineMetalInfo::metal_max_total_threads_per_threadgroup`), or a required
    /// size's threads.
    pub(crate) metal_max_total_threads: u32,
    /// The threadgroup memory every threadgroup takes beside the lengths set: Metal's static part,
    /// or an emulated module's arena and scratch; and a predicated walk's vote word.
    pub(crate) memory: Memory,
    /// What every threadgroup's threads must be a multiple of: the subgroup size of a tier that
    /// runs each SIMD group as one subgroup, where the local size is flattened.
    pub(crate) multiples: Vec<u32>,
    /// The subgroup size the kernel's tier pins
    /// (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`), where it pins one.
    pub(crate) required_subgroup_size: Option<u32>,
    /// The stage's create flags (`REQUIRE_FULL_SUBGROUPS`).
    pub(crate) stage_flags: vk::PipelineShaderStageCreateFlags,
}

impl Interface {
    /// What the kernel may reach through a handle that only a content lowered for it reads or
    /// writes as Metal does.
    pub(crate) fn through_handles(&self) -> Handles {
        Handles {
            reads: self.handle_float_images,
            writes: self.handle_float_writes,
            texels: self.handle_texel_reads,
            samplers: self.handle_samplers,
            border: true,
        }
    }
}

/// The threadgroup memory of a module beside the lengths set.
#[derive(Clone, Copy)]
pub(crate) struct Memory {
    pub(crate) own: OwnMemory,
    /// A predicated walk's vote word: [`VOTE_BYTES`], or 0.
    pub(crate) vote: u32,
}

/// A module's own threadgroup memory.
#[derive(Clone, Copy)]
pub(crate) enum OwnMemory {
    /// Metal's static part (`staticThreadgroupMemoryLength`), the lengths set after it.
    Static(u32),
    /// An emulated module's (`RuntimeFact::SimdgroupEmulation`): its arena, whose static part is
    /// `arena`, holding the lengths set, and `per_simdgroup` bytes of scratch for each SIMD group
    /// of a threadgroup.
    Emulated {
        arena: Option<u32>,
        per_simdgroup: u32,
    },
}

impl Memory {
    /// The threadgroup memory a threadgroup of `threads` threads takes with the lengths `lengths`
    /// set and an imageblock of `imageblock` bytes after them (0 where the kernel reaches none),
    /// each rounded up to 16 bytes.
    pub(crate) fn bytes(&self, lengths: &[u32], imageblock: u64, threads: u64) -> u64 {
        let regions = (lengths.iter().map(|&length| u64::from(length)))
            .chain([imageblock])
            .map(|bytes| bytes.next_multiple_of(16))
            .sum::<u64>();
        let own = match self.own {
            OwnMemory::Static(bytes) => u64::from(bytes) + regions,
            OwnMemory::Emulated {
                arena,
                per_simdgroup,
            } => arena_bytes(arena, regions) + u64::from(per_simdgroup) * threads.div_ceil(32),
        };
        own + u64::from(self.vote)
    }
}

/// The texture buffers of a kernel that declares `SpecKey::TexelBufferWords`
/// ([`Interface::words`]).
pub(crate) struct WordReach {
    /// Its texture buffer slots.
    pub(crate) slots: Vec<u32>,
    /// It reaches a texture buffer through a handle (an argument buffer's texture), which no slot
    /// names.
    pub(crate) handles: bool,
}

/// What sets a specialization constant.
#[derive(Clone, Copy)]
pub(crate) enum Constant {
    /// A key the threadgroup's size decides (`LocalSize`, `FlatLocalSize`, `DeepThreadgroup`,
    /// `WorkgroupSize`): the value the translator's `threadgroup_constants` gives it for the
    /// threadgroup, the one source of all of them, so they are written together and agree.
    Threadgroup(SpecKey),
    /// The length of the threadgroup memory argument at this position of
    /// [`Interface::threadgroups`].
    ThreadgroupLength(usize),
    /// The explicit imageblock's width (0) or height (1), as the encoder set it
    /// (`Lengths::imageblock`).
    Imageblock(usize),
    /// `MultiRegion`: 1 for a kernel's grid tiles ([`Module::Tiles`]), whose regions carry the
    /// tile; 0 for every other launch, whose region states the pipeline's own threadgroup size,
    /// so the kernel takes `L` from its workgroup size and reads no decode.
    MultiRegion,
    /// `TexelBufferWords`: 1 for a variant's words twin ([`Twins`]), 0 for its plain pipeline.
    TexelWords,
    /// `TextureRows`: 1, in every `VkPipeline` of a content lowered under
    /// `LoweringInputs::texture_rows`, which runs only for a dispatch that binds a texture held as
    /// rows at a slot that may take them.
    TextureRows,
    /// `CountedGroups`: 1 for the dispatches of a kernel with a private arena whose threadgroups
    /// the GPU alone counts, an indirect one's or a command's of an indirect command buffer, which
    /// run in rounds (`crate::arena`); 0 for a direct one's, whose pipeline has no loop of them.
    CountedGroups,
}

/// Where each of `views` has its slot's bind offset among `fields` ([`Interface::view_words`]).
pub(crate) fn words_of(views: &[(u32, bool)], fields: &[Field]) -> Vec<Option<Place>> {
    let word = |&(of, _): &(u32, bool)| {
        (fields.iter())
            .find(|field| matches!(field.value, FieldValue::BindOffset { slot, .. } if slot == of))
            .map(|field| field.place)
    };
    views.iter().map(word).collect()
}

/// Those of a kernel's parameters `fields` that a dispatch gives values of its own while the
/// encoder's state and argument tables stay as they are: its grid's region, the stage-in region's
/// address, which the encoder sets apart from them, its private arena's address, and its counts'.
pub(crate) fn of_each_dispatch(fields: &[Field]) -> Vec<Field> {
    let own = |field: &&Field| {
        matches!(
            field.value,
            FieldValue::DispatchRegion
                | FieldValue::StageInRegion
                | FieldValue::PrivateArena
                | FieldValue::GroupCounts
        )
    };
    fields.iter().filter(own).copied().collect()
}

/// A parameter and where it goes.
#[derive(Clone, Copy)]
pub(crate) struct Field {
    pub(crate) place: Place,
    pub(crate) value: FieldValue,
}

/// Where a parameter goes: a byte offset of the push window, or of the ring block.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    Push(u32),
    Block(u32),
}

/// The word a buffer slot's [`FieldValue::BufferAddress`] parameter holds for `address`: the
/// address less 2^31, as the translator's identity domains read a buffer slot's `SlotGuestBase`
/// (`docs/API.md`, section 5). A module adds an access's 32-bit byte offset plus 2^31 to the word,
/// zero-extended, which is the address plus the offset read as signed, and adds 2^31 back where it
/// reads the address itself.
pub(crate) fn address_word(address: u64) -> u64 {
    address.wrapping_sub(1 << 31)
}

/// What a parameter holds.
#[derive(Clone, Copy)]
pub(crate) enum FieldValue {
    /// A `u64`: the [`address_word`] of the address of the buffer bound at the slot plus its
    /// offset, of the address of the slot's `set_bytes` copy, or of the nil buffer's address where
    /// nothing is bound. `mask` is the alignment the module takes that address to have, less 1
    /// (`RuntimeFact::AddressAlignment`), 0 where it takes none: a dispatch whose bound buffer's
    /// address it does not divide is refused (`Refusal::BufferOffsetAlignment`), but at a multiple
    /// of 4 under a mask past 3, where it runs the variant that holds the slot to what its
    /// accesses need (`LoweringInputs::word_bound_buffers`).
    BufferAddress { slot: u32, mask: u64 },
    /// A `u32`: the bytes from the first byte of the slot's set-0 storage descriptor
    /// (`crate::bound`) to the slot's address, its buffer's first byte rounded down to the buffer
    /// base alignment there: that distance plus the bind offset for a buffer, 0 for a `set_bytes`
    /// copy and where nothing is bound (the translator's `PushField::SlotBindOffset`). A uniform
    /// view, whose descriptor starts at the slot's address, has none. `mask` is as
    /// [`FieldValue::BufferAddress`]'s, and the dispatch checks the slot's address against it as
    /// it checks that field's.
    BindOffset { slot: u32, mask: u64 },
    /// Two `u32`s: the bytes of the buffer bound at the slot before its bind offset, then its
    /// length (a compute `set_bytes` copy: 0 and its bound, `encoder::Bases::copy_bound`; a
    /// render one: 0 and its length; nothing bound: 0 and 0), which the module checks each access
    /// of the slot at an offset that is not a constant against (the translator's
    /// `PushField::SlotBounds`).
    BufferBounds(u32),
    /// A `u64`: the address of the ring's zero range (`Ring::zero`), where a checked load outside
    /// its buffer reads (the translator's `PushField::ZeroAddress`).
    ZeroAddress,
    /// A `u64`: the `gpuResourceID` of the texture bound at the slot, 0 where none is.
    TextureId(u32),
    /// A `u64`: the `gpuResourceID` of the sampler state bound at the slot, 0 where none is.
    SamplerId(u32),
    /// A `u32`: the channel widths of the texture bound at the slot, as an integer write
    /// saturates to them (`metal::format::integer_channels_word`), 0 where none is.
    IntegerChannels(u32),
    /// A `u32`: how Metal's bicubic filter treats the texels of the texture bound at the slot
    /// (`metal::format::bicubic_texels_word`, under the swizzle it is sampled through),
    /// `metal::format::BICUBIC_TEXELS_UNBOUND` where none is; a texture of a format with no
    /// such treatment is refused at the dispatch or the draw ([`Gap::BicubicTexels`]).
    BicubicTexels(u32),
    /// A `u32`: the level count of the texture bound at the slot, 0 where none is
    /// (`PushField::TextureLevels`).
    TextureLevels(u32),
    /// A `u32`: the width and height of the first level of the texture bound at the slot, 0 where
    /// none is (`PushField::TextureSize`).
    TextureSize(u32),
    /// A `u32`: the first element of the run of set 1's storage-texture array that holds the
    /// levels of the texture bound at the slot, 0 where none is (`PushField::TextureLevelBase`);
    /// the dispatch or the draw holds the texture's run first.
    TextureLevelBase(u32),
    /// A `u32`: the first element of the run of the same array that holds the 64-bit views of the
    /// levels of the `RG32Uint` texture bound at the slot, 0 where none is
    /// (`PushField::TextureWordBase`): a slot whose `ulong` texels a texture atomic updates, held
    /// likewise.
    TextureWordBase(u32),
    /// Four `u32`s: the address of the first texel of the texture buffer bound at the slot, its
    /// width in texels and 0; zeros where none is (`PushField::TexelBufferMemory`).
    TexelBufferMemory(u32),
    /// A `u32`: the sampler index the consumer gave the constexpr sampler at this place of the
    /// state's numbered samplers (a render state's: the vertex function's, then the fragment
    /// function's).
    ConstexprSampler(usize),
    /// The dispatch's region, 32 bytes read as two `uvec4`: the first threadgroup of the dispatch
    /// in Metal's grid (0 for a whole dispatch) with the threadgroup size packed as
    /// `(x-1) | (y-1) << 10 | (z-1) << 20`, then Metal's threads per grid (exact for
    /// `dispatch_threads`, threadgroups times their size for `dispatch_threadgroups`, and zeros
    /// for an indirect dispatch, whose kernel takes the grid from its workgroup count) and 0.
    DispatchRegion,
    /// A `u64`: the address of the compute encoder's stage-in region, six `u32`s
    /// (`crate::encoder::StageIn`).
    StageInRegion,
    /// A `u32`: the stride the buffer at the slot was bound with
    /// (`setBuffer:offset:attributeStride:atIndex:` and its forms, the low 32 bits), 0 for a
    /// plain bind and where nothing is bound, which a `[[stage_in]]` layout of
    /// `MTLBufferLayoutStrideDynamic` there fetches at (the translator's
    /// `PushField::StageInStride`).
    StageInStride(u32),
    /// A `u32`: the low 32 bits of the stride the vertex buffer at the slot was bound with
    /// (`setVertexBuffer:offset:attributeStride:atIndex:` and its forms), 0 for a plain bind and
    /// where nothing is bound, which a vertex function's pulled layout of
    /// `MTLBufferLayoutStrideDynamic` there fetches at (the translator's
    /// `PushField::VertexBufferStride`).
    VertexStride(u32),
    /// A `u32` the content fixes: a post-tessellation vertex function's pulled layout's stride,
    /// the descriptor's.
    Word(u32),
    /// A `u64`: the address of the render encoder's tessellation factor buffer plus its offset
    /// (`setTessellationFactorBuffer:offset:instanceStride:`), which a post-tessellation vertex
    /// function's control stage reads each patch's factors from.
    TessellationFactors,
    /// A `u32`: the low 32 bits of the factor buffer's `instanceStride`, the bytes from one
    /// instance's factors to the next's, which the control stage reads under a per-instance factor
    /// step function.
    TessellationFactorStride,
    /// An `f32`: the render encoder's tessellation factor scale (`setTessellationFactorScale:`) as
    /// the control stage of a state with `tessellationFactorScaleEnabled` reads it
    /// (`metal2vulkan::bind::tessellation_factor_scale`).
    TessellationFactorScale,
    /// A `u32`: the word of a patch command's own factor scale and count of control points
    /// (`IndirectDrawLayout::patch_word`), as the control stage of a state made for indirect command
    /// buffers reads it: a direct draw's scale is 1.
    CommandFactorScale,
    /// A `u32`: a patch draw's `numberOfPatchControlPoints`, from 1 to 32, which the control stage
    /// of a post-tessellation vertex function that states no count of control points reads.
    PatchControlPoints,
    /// A `u64`: the address of a patch draw's patch index buffer plus its offset
    /// (`patchIndexBuffer`, `patchIndexBufferOffset`), 0 for a draw without one, from which a
    /// post-tessellation vertex function's control stage reads each patch's `[[patch_id]]` at
    /// its position.
    PatchIndices,
    /// A `u64`: the address of an indexed patch draw's control-point index buffer plus its offset
    /// (`controlPointIndexBuffer`, `controlPointIndexBufferOffset`), from which a
    /// post-tessellation vertex function's control stage reads each control point's index.
    ControlPointIndices,
    /// A `u32`: the render encoder's alpha test reference (`setAlphaTestReferenceValue:`) as the
    /// 8-bit unorm code a fragment function under the private alpha test compares its color 0's
    /// alpha with (`metal2vulkan::bind::alpha_test_code`), Metal's 1 until the encoder sets it.
    AlphaTestReference,
    /// Four `f32`s: the render encoder's blend color (`setBlendColorRed:green:blue:alpha:`), red
    /// first, for a fragment function that blends an attachment itself by a factor of it
    /// (`PushField::BlendColor`).
    BlendColor,
    /// Four `u32`s: where the pass's samples lie, for a fragment function that calls
    /// `get_sample_position()` (`PushField::SamplePositions`, `crate::positions::words`).
    SamplePositions,
    /// A `u32`: the index of the sampled-texture array element through which the fragment
    /// function reads colour attachment `n` of the pass (`PushField::FetchedColor`), the
    /// attachment's texture's second element: its view in the feedback layout, or of its image's
    /// shadow on a device without the attachment feedback loop (`crate::render_encoder`).
    FetchedColor(u32),
    /// A `u32`: the index of set 2's element through which the fragment function reads the alpha
    /// plane of `RGB10A8_2P_XR10` colour attachment `n` of the pass (`PushField::FetchedPlane`),
    /// the attachment's texture's own index, whose element holds the plane in its home, the
    /// feedback layout, on a device with the attachment feedback loop (`crate::render_encoder`).
    FetchedPlane(u32),
    /// A `u32`: the layers the draw's pass renders (`renderTargetArrayLength`, at least 1), at or
    /// past which a vertex function's `[[render_target_array_index]]` stores `Layer` 0
    /// (`PushField::RenderTargetArrayLength`).
    RenderTargetArrayLength,
    /// A `u64`: the address of a dispatch's slots in the private arena (`crate::arena`), each
    /// invocation's at its index in the dispatch times the slot's bytes
    /// (`PushField::PrivateArenaAddress`).
    PrivateArena,
    /// A `u64`: the address of the stage's constant data (`crate::constants`,
    /// `PushField::ConstantDataAddress`).
    ConstantData,
    /// A `u64`: the address of the device's table of the texture buffers' swizzles
    /// (`crate::index_tables`, `PushField::TexelSwizzles`).
    TexelSwizzles,
    /// A `u64`: the address of the device's table of the textures' levels (`crate::index_tables`,
    /// `PushField::HandleLevels`); the dispatch or the draw names in it first the levels of each
    /// texture the function may reach through a handle (`TextureObject::name_levels`).
    HandleLevels,
    /// A `u64`: the address of the device's table of the 64-bit views of the textures' levels
    /// (`crate::index_tables`, `PushField::HandleWords`), in which those views are named likewise.
    HandleWords,
    /// A `u32`: the viewports the render encoder set (`setViewports:count:`, at least 1), at or
    /// past which a vertex function's `[[viewport_array_index]]` stores `ViewportIndex` 0
    /// (`PushField::ViewportCount`).
    ViewportCount,
    /// Two `f32`s: the near depth of the encoder's first viewport and its far depth less its
    /// near, which a depth range twin's vertex function folds into its position
    /// (`PushField::DepthRangeFold`, `crate::RenderPipelineState::folded`).
    DepthRangeFold,
    /// Four `f32`s: the scales and offsets from the clip space of the encoder's first viewport to
    /// that of the one the draw records, which a viewport twin's vertex function folds into its
    /// position (`PushField::ViewportFold`, `crate::RenderPipelineState::folded`).
    ViewportFold,
    /// Those of every viewport the encoder set, 32 bytes each, `[DepthRangeFold, ViewportFold]`,
    /// for a twin's vertex function that writes `[[viewport_array_index]]`
    /// (`PushField::ViewportFolds`), in its parameter block.
    ViewportFolds,
    /// A `u64`: the address of the execution range the vertex function of a state made for
    /// indirect command buffers tests its command against (`PushField::IndirectRange`): the
    /// ring's range of every command (`Ring::whole`) for a direct draw and an execution over a
    /// range the CPU gives, the range buffer's address plus its offset for an execution over a
    /// range read from a buffer.
    IndirectRange,
    /// A `u32`: the command of an execution the draw is (`PushField::IndirectSequence`), 0 for a
    /// direct draw; an execution's sequence index token pushes each command's own.
    IndirectSequence,
    /// A `u32`: the first command of the part of an execution the draw is
    /// (`PushField::IndirectBase`), 0 for a direct draw; an execution pushes each part's own.
    IndirectBase,
    /// A `u64`: the address of command 0's record of the buffer an execution runs as multi-draws
    /// (`PushField::IndirectRecords`, `crate::indirect::RecordDraws`), or of the command a dispatch
    /// runs (`crate::command_dispatch`); a direct draw's is a record
    /// of zeros past the ring's range of every command, or of patches, one of its own.
    IndirectRecords,
    /// A `u32`: how those records lie, and which of their fields a draw takes
    /// (`PushField::IndirectLayout`, `IndirectDrawLayout::push_word`), 0 for a direct draw.
    IndirectLayout,
    /// A `u64`: the header the vertex function finds its command's attribute strides by
    /// (`PushField::CommandStrides`): that of the buffer an execution runs, where its commands bind
    /// buffers of their own with strides, else a record of zeros, whose commands hold none.
    CommandStrides,
    /// A `u64`: the header a vertex function finds the words of its spilled slots by
    /// (`PushField::CommandHeader`): that of the buffer an execution runs, where its commands bind
    /// buffers of their own, else a record of zeros, whose commands bind none.
    CommandHeader,
    /// A `u64`: the address of a mesh draw's three threadgroup counts, Metal's
    /// `MTLDispatchThreadgroupsIndirectArguments`, which a mesh render pipeline's object function,
    /// or its launcher where it has none, reads (`PushField::GroupCountsAddress`); or, in a kernel
    /// with a private arena, of an indirect dispatch's, 0 for a direct one.
    GroupCounts,
    /// A `uvec2`: where the texture bound at the slot is held as rows of its buffer for the
    /// dispatch (`crate::encoder`), its pitch in texels, then its width in bits 0-15 and its
    /// height in bits 16-31 (the translator's `PushField::TextureRows`); 0 and 0 where it is not,
    /// or nothing is bound, so the slot reaches the texture's image.
    TextureRows(u32),
}

/// The workgroup an image-only kernel that does not observe its threadgroup partition runs a grid
/// one deep in ([`Form::Square`]).
pub(crate) const SQUARE: [u32; 3] = [16, 16, 1];

impl crate::Device {
    /// `newComputePipelineStateWithDescriptor:options:reflection:error:`, without reflection.
    ///
    /// A state's content is its descriptor's kernel with its constant values, linked functions
    /// and dynamic libraries, the descriptor's fields that change the compile, and its
    /// `requiredThreadsPerThreadgroup`. Every state of one content shares its translation and its
    /// `VkPipeline`s: a state of a content the device holds (the last 2,048 contents used) costs a
    /// lookup, its samplers' numbering and nothing compiled. For a content the device does not
    /// hold, the translator compiles the kernel on the calling
    /// thread, which waits for it, within the translator's 20-second budget per lowering: a
    /// kernel that does not observe its threadgroup partition as its partial-threadgroups
    /// variant, whose main pipeline is its 256-wide tile's `VkPipeline`, or an image-only
    /// kernel's 16x16 workgroups' one, and one that does as its plain module. Its main pipelines
    /// are the `VkPipeline`s its whole grids, threadgroup dispatches and indirect dispatches run
    /// (the plain module's) and its ragged
    /// grids run (the variant's), at the descriptor's `requiredThreadsPerThreadgroup` where it
    /// sets one, or else at `[N, 1, 1]` where the state declares a bound of threads (the
    /// descriptor's
    /// `maxTotalThreadsPerThreadgroup`, or the kernel's
    /// `[[max_total_threads_per_threadgroup(n)]]`), `N` the state's
    /// `maxTotalThreadsPerThreadgroup`, where the kernel takes no threadgroup memory length from
    /// the encoder. The variants such a kernel's dispatches at that size need are lowered here too:
    /// the partial-threadgroups one, and the emulated-SIMD-group one where the size is not whole
    /// SIMD groups of a kernel that runs only whole ones. Any other is lowered by the first
    /// [`prepare_dispatch`](ComputePipelineState::prepare_dispatch) call or dispatch that needs it,
    /// where Metal compiled the state whole: a variant the translator refuses is that dispatch's
    /// refusal, whenever it is lowered, never this call's. The translator answers whether the kernel
    /// observes its partition without lowering, where the cache directory holds no lowering of
    /// the variant to answer it. The call lowers those modules and answers before the
    /// driver's create of the main pipeline, which the consumer's
    /// [`finish_pipeline`](ComputePipelineState::finish_pipeline) call makes after it, on a
    /// thread of its own, or else the first dispatch that runs it; a kernel past the stage bound
    /// makes its main pipeline here (Err below). Where the device has a cache directory
    /// ([`DeviceOptions::pipeline_cache_dir`]), a lowering a device made before is read from it
    /// in place of lowering again, and every `VkPipeline` is made through the pipeline cache it
    /// keeps there. The content's other `VkPipeline`s, of a threadgroup size, threadgroup
    /// memory lengths and an imageblock size only a dispatch gives, are made by a
    /// [`prepare_dispatch`](ComputePipelineState::prepare_dispatch) call or by the first encoding
    /// call of any of its states that needs each ([`ComputePipelineState`]), which waits for it.
    /// Each module keeps 64 of them: the first 8 it made, and past them the 56 dispatched last,
    /// each new one past them evicting the least recently dispatched one no command buffer not yet
    /// retired dispatched ([`Gauges::kernel_variants`](crate::Gauges::kernel_variants)). One
    /// evicted and dispatched again is made again, through the device's pipeline cache, where
    /// Metal makes nothing.
    ///
    /// [`DeviceOptions::pipeline_cache_dir`]: crate::DeviceOptions::pipeline_cache_dir
    ///
    /// The state numbers samplers as Metal's pipeline creation does
    /// (`PipelineInterface::numbered_samplers`): its constexpr samplers, then one for a texture
    /// read and one for a texture write. Once the kernel is lowered, `sampler_ids` takes them in
    /// Metal's order and answers the sampler index the consumer gives each, from its live
    /// [`IndexClass::Sampler`](crate::IndexClass::Sampler) grants. Each constexpr sampler the
    /// kernel samples through takes the device sampler of each use it has
    /// (`CombinedSampler::constexpr_sampler`, shared by create info as a sampler state's are) at
    /// its index of the sampler arrays before the call returns, and every dispatch pushes the
    /// index; states that number one constexpr sampler at one index share its elements, and the
    /// last of them to go gives them back. A constexpr sampler's index has one owner, as a
    /// texture's has ([`Device::new_texture`](crate::Device::new_texture)): a sampler state made
    /// there takes it, and a later state numbering the constexpr sampler there takes it back. The
    /// consumer keeps the index from the program's sampler states while a state numbering it
    /// there lives; the runtime does not check it. The read and write samplers take nothing at
    /// their indices. What `sampler_ids` answers as an error, the call answers; once it has
    /// answered, a failing call holds none of the indices.
    ///
    /// Err: [`Error::Translation`], the translator's typed refusal or a descriptor Metal refuses,
    /// naming the kernel; [`Gap::KernelInput`] for a kernel that reads what the
    /// compute encoder does not supply; [`Refusal::SamplerIds`] where
    /// `sampler_ids` answers another count; [`Refusal::IndicesNotGranted`] for a constexpr
    /// sampler's index; [`Limit::DeviceSamplers`](crate::Limit::DeviceSamplers);
    /// [`Error::StageUnfilled`], whose request the consumer's helper fills before it makes the
    /// state again ([`Device::fill_stage`](crate::Device::fill_stage)), or [`Gap::StageSize`], for
    /// the main pipeline of a kernel past the stage bound; [`Error::Vulkan`] where a constexpr
    /// sampler or that pipeline cannot be made. Every error is the call's answer as it returns on
    /// the calling thread: no refusal waits for the consumer's helper, which the consumer runs
    /// between this call and the next. Metal's `completionHandler:` forms are not built: a consumer
    /// makes them over this call, and hands its handler this call's one answer.
    pub fn new_compute_pipeline_state(
        &self,
        descriptor: &ComputePipelineDescriptor,
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<ComputePipelineState, Error> {
        compute_pipeline_state((self.core(), self.program()), descriptor, sampler_ids)
    }
}

/// [`Device::new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state) of the handle
/// of `maker`'s device and program.
pub(crate) fn compute_pipeline_state(
    maker: (&Arc<Core>, &Arc<Program>),
    descriptor: &ComputePipelineDescriptor,
    sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
) -> Result<ComputePipelineState, Error> {
    (state_of(maker, descriptor, sampler_ids))
        .map_err(|error| error.of_stages([&descriptor.kernel]))
}

/// [`compute_pipeline_state`], its translator's error naming no function.
fn state_of(
    (core, program): (&Arc<Core>, &Arc<Program>),
    descriptor: &ComputePipelineDescriptor,
    sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
) -> Result<ComputePipelineState, Error> {
    // The encoder's dispatches run the same kernel with and without
    // `supportIndirectCommandBuffers`, so both are one content: the state alone keeps the flag, and
    // the content its commands run beside it ([`PipelineInner::commands_content`]).
    let for_commands = descriptor.support_indirect_command_buffers;
    let mut plain = None;
    let descriptor = match for_commands {
        true => {
            let plain = plain.insert(descriptor.clone());
            plain.support_indirect_command_buffers = false;
            &*plain
        }
        false => descriptor,
    };
    let key = KernelKey::compute(core, program, descriptor);
    let compiled = match core.kernels.find(&key) {
        Some(compiled) => compiled,
        None => {
            let compiled = Arc::new(Compiled::of(core, descriptor, &key.made_for)?);
            core.kernels.keep(key.clone(), compiled, &core.counters)
        }
    };
    let numbered = number(core, &compiled.whole.interface, sampler_ids)?;
    let source =
        matches!(descriptor.kernel, StageSource::Function(_)).then(|| (descriptor.clone(), key));
    let state = ComputePipelineState {
        inner: Arc::new(PipelineInner {
            kept_by: crate::kept::KeptBy::default(),
            compiled,
            tag: AtomicU64::new(0),
            numbered,
            command: for_commands.then(StateId::default),
            named: OnceLock::new(),
            source,
            taken: Mutex::new(LastUsed::new(MEMO_ENTRIES)),
            commands: Made::default(),
            program: Arc::clone(program),
            asked: Made::default(),
            extended: Made::default(),
            kept_addresses: OnceLock::new(),
        }),
    };
    if for_commands {
        // Made ahead of its first execution, which makes it again, and answers why, where it fails
        // here.
        let _ = state.inner.commands_content(false);
    }
    Ok(state)
}

impl Compiled {
    /// The translation of `descriptor`, with the variants the threadgroup size it declares needs
    /// ([`Later`] holds the others for their first need) and the `VkPipeline`s whose key the
    /// descriptor holds; a function kernel's under what `made_for` holds of its bindings
    /// ([`under_bindings`]), its constant-space slots of the high half of `words` through storage
    /// buffers (`LoweringInputs::storage_constant_buffers`), where `rows`, its slots that may
    /// take the rows of the texture bound there as those rows (`LoweringInputs::texture_rows`), and
    /// where `records`, its buffers and its regions from a command's record
    /// (`LoweringInputs::indirect_records`).
    fn of(
        core: &Arc<Core>,
        descriptor: &ComputePipelineDescriptor,
        made_for: &MadeFor,
    ) -> Result<Compiled, Error> {
        let began = host_time();
        let core = Arc::clone(core);
        let translator = &core.translator;
        let required = descriptor.required_threads_per_threadgroup;
        let (whole, notes, tiled, image_only, later, answers) = match &descriptor.kernel {
            StageSource::Function(function) => {
                let entries = &core.entries;
                let mut inputs = descriptor.lowering_inputs();
                under_bindings(&mut inputs, Stage::Kernel, made_for);
                inputs.texture_rows = made_for.rows;
                // Constant-space slots through uniform buffers where the device binds them so,
                // which this state can lower again as storage buffers for a dispatch that needs
                // it (`LoweringInputs::uniform_constant_buffers`); the slots no uniform range
                // holds, in the high half (`LoweringInputs::storage_constant_buffers`).
                inputs.uniform_constant_buffers = core.constant_views && !made_for.records;
                inputs.indirect_records = made_for.records;
                // Each buffer held to what its accesses state, which this state can lower again for
                // a dispatch that binds one at a multiple of 4 below it
                // (`LoweringInputs::stated_alignments`).
                inputs.stated_alignments = true;
                inputs.storage_constant_buffers =
                    bound_slots(Stage::Kernel, SlotClass::Buffer, made_for.words >> 32);
                let plain = translating(&core, TranslatorCall::Kernel, |budget| {
                    translator.kernel_inputs_read(function, &inputs, budget, entries)
                })
                .map_err(Error::translation)?;
                let inputs = plain.kernel_variant(KernelVariant::PartialThreadgroups);
                match partial_variant(&core, function, &inputs)? {
                    // A kernel that does not observe its partition runs its variant alone: in
                    // tiles where the variant states them, else at its own size.
                    Kept::Lowered(variant) if !variant.observes_threadgroup_partition() => {
                        let image_only = variant.is_image_only();
                        let imageblock = declares_imageblock(descriptor, &variant);
                        let pipeline =
                            link(&core, descriptor, variant).map_err(Error::translation)?;
                        let tiled = grid_tiles(&pipeline);
                        let answers = Answers::of(&pipeline, imageblock);
                        let (whole, notes) = made(&core, pipeline, (descriptor, began))?;
                        let later = Some(Later::new(plain, None));
                        (whole, notes, tiled, image_only, later, answers)
                    }
                    // The kernel observes its partition, or its variant is refused: the plain
                    // module, which its whole grids, threadgroup dispatches and indirect
                    // dispatches run. The variant, though the directory may hold its lowering, is
                    // made at the first grid that needs it.
                    variant => {
                        let refused = match variant {
                            Kept::Refused(why) => Some(why),
                            Kept::Lowered(_) | Kept::Observes => None,
                        };
                        let of = TranslatorCall::Kernel;
                        let lowered = lower(&core, function, &plain, entries, of)
                            .map_err(Error::translation)?;
                        let imageblock = declares_imageblock(descriptor, &lowered);
                        let pipeline =
                            link(&core, descriptor, lowered).map_err(Error::translation)?;
                        let answers = Answers::of(&pipeline, imageblock);
                        let (whole, notes) = made(&core, pipeline, (descriptor, began))?;
                        let later = Some(Later::new(plain, refused));
                        (whole, notes, false, false, later, answers)
                    }
                }
            }
            // A kernel the consumer compiled: the variant it was compiled under.
            StageSource::Compiled(function) => {
                let pipeline = translating(&core, TranslatorCall::Kernel, |budget| {
                    translator.compile_compute_pipeline(descriptor, budget)
                })
                .map_err(Error::translation)?;
                // Only a non-observer's partial variant runs its grid in tiles. It has no
                // emulated variant: the kernel keeps the variant it was compiled under. The
                // translator links a compiled kernel only for its own profile
                // (`ForeignCompiledFunction` otherwise), on which a non-observer's partial
                // variant states `GridTiles`: a module without it observes its partition or is
                // the plain module, and runs at its own size.
                let tiled = grid_tiles(&pipeline);
                // A constant-space argument it reads through a uniform buffer has no variant
                // that reads it through a storage buffer, which a binding no uniform range holds
                // needs: refused (`LoweringInputs::uniform_constant_buffers`).
                let views = kernel_views(&pipeline.layout.sets).unwrap_or_default();
                if let Some(&(index, _)) = views.iter().find(|&&(_, uniform)| uniform) {
                    return Err(gap(KernelInputKind::UniformConstantBuffer { index }));
                }
                let imageblock = declares_imageblock(descriptor, function);
                let answers = Answers::of(&pipeline, imageblock);
                let (whole, notes) = made(&core, pipeline, (descriptor, began))?;
                (whole, notes, tiled, function.is_image_only(), None, answers)
            }
        };
        let mut notes = notes;
        let profile = core.translator.profile();
        notes.extend(constexpr_notes(profile, &whole.interface.constexprs));
        notes.sort_unstable();
        notes.dedup();
        let form = match (tiled, image_only) {
            (false, _) => Form::Sized,
            (true, false) => Form::Tiled,
            (true, true) => Form::Square,
        };
        let answers = Answers {
            required_threads_per_threadgroup: required.unwrap_or([0; 3]),
            ..answers
        };
        // A dispatch takes a variant for a ragged grid, or for a threadgroup that is not whole SIMD
        // groups of a module that runs only whole ones.
        let varies = matches!(form, Form::Sized) || !whole.interface.multiples.is_empty();
        let mut compiled = Compiled::new(core, whole, form, (notes, answers));
        compiled.later = later.filter(|_| varies).map(Box::new);
        // What the dispatches at the size the state declares may run, for the pipelines made with
        // the state or by its `finish_pipeline`. One that is refused or fails is no refusal of
        // the state: the dispatch that needs it answers for it.
        if let Some(size) = compiled.declared_size(descriptor) {
            let need = Need::Prepare(Some(descriptor));
            if short(&compiled.whole.interface, size).is_some() {
                let _ = compiled.lower(Module::Emulated, need);
            }
            let _ = compiled.lower(Module::Partial, need);
        }
        compiled.main = compiled.main_key(descriptor, made_for.records);
        compiled.ragged = compiled.ragged_key(descriptor, made_for.records);
        if let StageSource::Function(function) = &descriptor.kernel {
            compiled.linked = function.linked.clone();
        }
        // A kernel past the stage bound makes its main pipeline here, so that a make the stage
        // bound refuses refuses the state's, which the consumer's helper then fills. Every other
        // error of the make is the dispatch's that makes it again, as a failed
        // `finish_pipeline`'s is. The ragged grids' is not made: it is another fill, for grids
        // the program may never dispatch, and a state asks for one fill at most. Nor is one at a
        // declared bound of threads, which is no size the program said it dispatches: a fill's
        // memory grows with the size, and one refused at the bound may fit at a dispatch's.
        let stated = !matches!(compiled.form, Form::Sized)
            || descriptor.required_threads_per_threadgroup.is_some();
        let main = (compiled.main.filter(|_| stated))
            .and_then(|variant| Some((compiled.kernel_of(variant.module)?, variant)));
        if let Some((kernel, variant)) = main.filter(|(kernel, _)| kernel.is_heavy()) {
            match kernel.make_ahead(&compiled.core, variant, VariantStart::State) {
                Err(error) if past_stage_bound(&error) => return Err(error),
                Ok(_) | Err(_) => {}
            }
        }
        Ok(compiled)
    }

    /// The key of the content's main pipeline, the one `VkPipeline` whose key its descriptor
    /// holds, where it has one: a tiling kernel's tiles, or an image-only kernel's square
    /// workgroups, which its grids one deep run; for an observing kernel, the one its dispatches
    /// at the size its state gives run: the descriptor's `requiredThreadsPerThreadgroup`, the
    /// size its dispatches give, or, with none, `[N, 1, 1]` where the state declares a bound of
    /// threads, `N` its `maxTotalThreadsPerThreadgroup`. The bound is declared by the
    /// descriptor's `maxTotalThreadsPerThreadgroup`, or by the kernel's
    /// `[[max_total_threads_per_threadgroup(n)]]`, which alone brings Metal's answer below its
    /// 1024; the device's own limit is no declared bound. Its whole grids, threadgroup
    /// dispatches and indirect dispatches of that size run the plain module's
    /// (`encoder::decide`), but a kernel's with a private arena run its indirect ones on a variant
    /// of their own ([`Constant::CountedGroups`]), which is the main one of a content for commands
    /// (`records`); none where the module takes a threadgroup memory length or an
    /// imageblock size from the encoder.
    fn main_key(
        &self,
        descriptor: &ComputePipelineDescriptor,
        records: bool,
    ) -> Option<DispatchVariant> {
        let (module, size) = match &self.form {
            Form::Tiled => (Module::Tiles, [GRID_TILE_THREADS, 1, 1]),
            Form::Square => (Module::Whole, SQUARE),
            Form::Sized => {
                let size = self.declared_size(descriptor)?;
                let (_, key) = self.sized_key(Dispatch::Threadgroups([1; 3]), size, records)?;
                return Some(key);
            }
        };
        let interface = &self.whole.interface;
        let lengths = Lengths::zeros(interface.threadgroups.len());
        let counted = records && interface.private_arena.is_some();
        Some(self.dispatch_key(module, size, lengths, counted))
    }

    /// The key of an observing kernel's ragged grids at the size of its main pipeline
    /// ([`Compiled::main_key`]): its partial-threadgroups variant's, where the content has it
    /// and the variant takes that size, under the main pipeline's condition; none where it would
    /// run that variant on emulated SIMD groups, which its first need makes.
    fn ragged_key(
        &self,
        descriptor: &ComputePipelineDescriptor,
        records: bool,
    ) -> Option<DispatchVariant> {
        let size = self.declared_size(descriptor)?;
        let ragged = Dispatch::Threads(size.map(|axis| axis.saturating_add(1)));
        let (module, key) = self.sized_key(ragged, size, records)?;
        (module == Module::Partial).then_some(key)
    }

    /// The size an observing kernel's state gives its dispatches: the descriptor's
    /// `requiredThreadsPerThreadgroup`, or `[N, 1, 1]` where the state declares a bound of
    /// threads ([`Compiled::main_key`]); none for another form, or where the module takes a
    /// threadgroup memory length or an imageblock size from the encoder, which its `VkPipeline`s
    /// depend on too.
    fn declared_size(&self, descriptor: &ComputePipelineDescriptor) -> Option<[u32; 3]> {
        let interface = &self.whole.interface;
        let of_the_encoder = !interface.threadgroups.is_empty() || interface.imageblock.is_some();
        if !matches!(self.form, Form::Sized) || of_the_encoder {
            return None;
        }
        let declared = descriptor.max_total_threads_per_threadgroup.is_some()
            || interface.metal_max_total_threads < METAL_MAX_THREADS;
        let bound = declared.then_some([interface.max_total_threads, 1, 1]);
        descriptor.required_threads_per_threadgroup.or(bound)
    }

    /// The module `dispatch` runs at `size`, the one its kernel declares
    /// ([`Compiled::declared_size`]), and its key, decided as the dispatch decides them, a
    /// command's of an indirect command buffer where `records`.
    fn sized_key(
        &self,
        dispatch: Dispatch,
        size: [u32; 3],
        records: bool,
    ) -> Option<(Module, DispatchVariant)> {
        let set = Sizes {
            lengths: &[],
            imageblock: [1, 1],
        };
        let (kernel, module, local, lengths, counted) =
            self.dispatched(dispatch, size, set, Need::Key)?;
        let counted = counted || records && kernel.interface.private_arena.is_some();
        Some((module, self.dispatch_key(module, local, lengths, counted)))
    }

    /// The content of `whole`, its form, notes and Metal's answers, counted live, with no variant
    /// and no main pipeline.
    fn new(
        core: Arc<Core>,
        whole: Kernel,
        form: Form,
        (notes, answers): (Vec<PrecisionNote>, Answers),
    ) -> Compiled {
        core.counters.rise(Gauge::Kernels);
        if whole.interface.words.is_some() {
            core.counters.count(Metric::WordContents);
        }
        Compiled {
            core,
            id: CONTENTS.fetch_add(1, Relaxed),
            whole,
            form,
            later: None,
            notes,
            answers,
            linked: LinkedFunctions::new(),
            main: None,
            ragged: None,
            finished: AtomicBool::new(false),
        }
    }
}

/// Whether `pipeline`'s module runs its grid in tiles (`RuntimeFact::GridTiles`): the
/// partial-threadgroups variant of a kernel that does not observe its threadgroup partition.
fn grid_tiles(pipeline: &ComputePipeline) -> bool {
    pipeline
        .dependencies
        .iter()
        .any(|dependency| dependency.fact == RuntimeFact::GridTiles)
}

/// The partial-threadgroups variant of the kernel `function`, under `inputs`, for a state's make:
/// what a device kept in the cache directory, else lowered where the kernel does not observe its
/// partition. The translator's refusal of the variant (a structure it does not take, emulated
/// simdgroups) is kept like a lowering, and so is its answer that the kernel observes it, which a
/// device on the directory then reads in place of asking.
fn partial_variant(
    core: &Core,
    function: &FunctionDescriptor,
    inputs: &LoweringInputs,
) -> Result<Kept<CompiledFunction>, Error> {
    let of = TranslatorCall::Kernel;
    let key = core.translator.function_compile_key(function, inputs);
    if let Some(kept) = kept(core, &key) {
        return Ok(kept);
    }
    let observes = translating(core, of, |budget| {
        (core.translator).kernel_observes_partition(function, inputs, budget, &core.entries)
    })
    .map_err(Error::translation);
    core.note_entries();
    if observes? {
        cache::keep_observer(core, key.digest());
        return Ok(Kept::Observes);
    }
    match lower_anew(core, &key, (function, inputs), &core.entries, of) {
        Ok(variant) => Ok(Kept::Lowered(variant)),
        Err(TranslationError::Unsupported(refused))
            if refused.feature == Feature::PartialThreadgroups =>
        {
            let why = VariantRefusal::of(&refused);
            cache::keep_refusal(core, key.digest(), why);
            Ok(Kept::Refused(why))
        }
        Err(error) => Err(Error::translation(error)),
    }
}

/// What a device kept in the cache directory under `key`, which covers everything that changes the
/// output: a lowering or a refusal counted as read.
fn kept(core: &Core, key: &FunctionCompileKey) -> Option<Kept<CompiledFunction>> {
    let kept = loaded(core, key);
    if matches!(kept, Some(Kept::Lowered(_) | Kept::Refused(_))) {
        core.counters.count(Metric::TranslationsLoaded);
    }
    kept
}

/// The variant of the kernel `function` under `inputs`: the lowering a device kept in the cache
/// directory, or one made now and kept; the translator's refusal is kept too. `whole` is the
/// content's module, which a state numbers its samplers from: a variant that samples a constexpr
/// sampler in a use the state does not hold reads what the encoder does not supply.
fn lower_variant(
    core: &Core,
    descriptor: &ComputePipelineDescriptor,
    function: &FunctionDescriptor,
    inputs: &LoweringInputs,
    whole: &Interface,
) -> Lowered {
    let began = host_time();
    let key = core.translator.function_compile_key(function, inputs);
    let of = TranslatorCall::Kernel;
    let compiled = match kept(core, &key) {
        Some(Kept::Refused(why)) => return Lowered::Refused(why),
        Some(Kept::Lowered(compiled)) => Ok(compiled),
        Some(Kept::Observes) | None => {
            lower_anew(core, &key, (function, inputs), &core.entries, of)
        }
    };
    let compiled = match compiled {
        Ok(compiled) => compiled,
        Err(TranslationError::Unsupported(refused)) => {
            let why = VariantRefusal::of(&refused);
            cache::keep_refusal(core, key.digest(), why);
            return Lowered::Refused(why);
        }
        Err(error) => return Lowered::Translation(error),
    };
    let pipeline = match link(core, descriptor, compiled) {
        Ok(pipeline) => pipeline,
        Err(TranslationError::Unsupported(refused)) => {
            return Lowered::Refused(VariantRefusal::of(&refused));
        }
        Err(error) => return Lowered::Translation(error),
    };
    let notes = pipeline.stage.precision_notes.clone();
    match Kernel::new(core, pipeline, (descriptor, began)) {
        Ok(kernel) if !covers(whole, &kernel.interface) => {
            Lowered::Unsupplied(KernelInputKind::ConstexprSampler)
        }
        Ok(kernel) => Lowered::Made(Box::new(kernel), notes),
        Err(kind) => Lowered::Unsupplied(kind),
    }
}

/// The pipeline of `descriptor` with `function`, its kernel lowered, in its kernel's place.
fn link(
    core: &Core,
    descriptor: &ComputePipelineDescriptor,
    function: CompiledFunction,
) -> Result<ComputePipeline, TranslationError> {
    let mut linked = descriptor.clone();
    linked.kernel = StageSource::Compiled(function);
    translating(core, TranslatorCall::Kernel, |budget| {
        (core.translator).compile_compute_pipeline(&linked, budget)
    })
}

/// The content's module of `pipeline`, of a state's descriptor and its make's beginning, and the
/// translator's notes of it.
fn made(
    core: &Core,
    pipeline: ComputePipeline,
    of: (&ComputePipelineDescriptor, u64),
) -> Result<(Kernel, Vec<PrecisionNote>), Error> {
    let notes = pipeline.stage.precision_notes.clone();
    Ok((Kernel::new(core, pipeline, of).map_err(gap)?, notes))
}

/// What a device kept in the cache directory under `key`, a lowering where its bytes decode for that
/// key; not counted.
pub(crate) fn loaded(core: &Core, key: &FunctionCompileKey) -> Option<Kept<CompiledFunction>> {
    let translator = &core.translator;
    (core.caches).translation(key.digest(), |bytes| {
        CompiledFunction::from_bytes_for_key(bytes, key, translator).ok()
    })
}

/// The function `function` lowered under `inputs`: the lowering a device kept in the cache directory
/// ([`kept`]), or one made now for `of` ([`lower_anew`]).
pub(crate) fn lower(
    core: &Core,
    function: &FunctionDescriptor,
    inputs: &LoweringInputs,
    entries: &StageEntries,
    of: TranslatorCall,
) -> Result<CompiledFunction, TranslationError> {
    let key = core.translator.function_compile_key(function, inputs);
    match kept(core, &key) {
        Some(Kept::Lowered(kept)) => Ok(kept),
        _ => lower_anew(core, &key, (function, inputs), entries, of),
    }
}

/// The lowering of `key`, `function` under `inputs`, made now for `of` ([`translating`]), and kept
/// in the cache directory.
fn lower_anew(
    core: &Core,
    key: &FunctionCompileKey,
    (function, inputs): (&FunctionDescriptor, &LoweringInputs),
    entries: &StageEntries,
    of: TranslatorCall,
) -> Result<CompiledFunction, TranslationError> {
    core.counters.count(Metric::Translations);
    let lowered = translating(core, of, |budget| {
        (core.translator).compile_function_from_entries(function, inputs, budget, entries)
    });
    core.note_entries();
    let lowered = lowered?;
    cache::keep_translation(core, key.digest(), lowered.to_bytes());
    Ok(lowered)
}

/// `call`, a call into the translator made for `of` within a budget of its own ([`budget`]), its
/// time counted ([`Metrics::translation_nanos`], and by `of` the render contents' and the fragment
/// lowerings' fields).
///
/// [`Metrics::translation_nanos`]: crate::Metrics::translation_nanos
pub(crate) fn translating<T>(
    core: &Core,
    of: TranslatorCall,
    call: impl FnOnce(&Budget) -> T,
) -> T {
    let began = host_time();
    let answer = call(&budget());
    core.counters
        .translation(host_time().saturating_sub(began), of);
    answer
}

/// The buffer slots whose address `function`, lowered under `inputs`, may keep
/// (`Device::kept_buffer_addresses`), its time counted as `of`'s: what `asked` holds, else
/// the translator's answer, which it holds from then on. Every slot where the function is one the
/// consumer compiled, and where the translator refuses, which the next call asks again.
pub(crate) fn kept_addresses(
    asked: &OnceLock<u32>,
    core: &Core,
    (function, inputs): (&StageSource, &LoweringInputs),
    of: TranslatorCall,
) -> u32 {
    let StageSource::Function(function) = function else {
        return u32::MAX;
    };
    if let Some(&kept) = asked.get() {
        return kept;
    }
    let answer = translating(core, of, |budget| {
        (core.translator).kept_buffer_addresses(function, inputs, budget, &core.entries)
    });
    core.note_entries();
    answer.map_or(u32::MAX, |kept| *asked.get_or_init(|| kept))
}

/// What a `vkCreateComputePipelines` or `vkCreateGraphicsPipelines` call of one pipeline
/// answers: its pipeline, or with the error what the call left.
pub(crate) type Created = Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>;

/// The one `VkPipeline` that `create` makes through the cache it is given: the part of the device's
/// pipeline cache that lists `key`, or the open one (`crate::cache::creation`).
/// `call` names `create`'s Vulkan call, whose create info chains the creation feedback it is given
/// ([`timed_creation`]). Counted as made of `origin`, and its call's time and feedback
/// (`Metrics::pipeline_creation_nanos` and the fields after it).
pub(crate) fn made_through_cache(
    core: &Core,
    origin: &Origin,
    key: Option<Key>,
    call: &'static str,
    create: impl FnOnce(vk::PipelineCache, &mut vk::PipelineCreationFeedbackCreateInfo<'_>) -> Created,
) -> Result<vk::Pipeline, Error> {
    // A link of libraries has no key: the libraries hold what the driver compiled.
    let part = match key {
        Some(_) => PipelinePart::Whole,
        None => PipelinePart::Link,
    };
    let pipeline = created_through_cache(core, (origin, part), key, call, create)?;
    core.counters.count(Metric::PipelinesCreated);
    core.counters.rise(Gauge::Pipelines);
    Ok(pipeline)
}

/// As [`made_through_cache`], counting only its call's time and feedback: for a graphics pipeline
/// library, which its caller counts as one. `part` is what the call makes.
pub(crate) fn created_through_cache(
    core: &Core,
    (origin, part): (&Origin, PipelinePart),
    key: Option<Key>,
    call: &'static str,
    create: impl FnOnce(vk::PipelineCache, &mut vk::PipelineCreationFeedbackCreateInfo<'_>) -> Created,
) -> Result<vk::Pipeline, Error> {
    let creation = cache::creation(core, key);
    let cache = creation.handle();
    let (made, compiled, missed) =
        timed_creation(core, (origin, part), |feedback| create(cache, feedback));
    creation.end(compiled, missed);
    Ok(made.map_err(|(_, result)| Error::Vulkan { call, result })?[0])
}

/// `create`'s `vkCreateComputePipelines` or `vkCreateGraphicsPipelines` call of one pipeline, which
/// every pipeline of the device but its first compile's is made by and which that compile comes
/// before (`crate::first_compile`), its create info chaining the
/// `VkPipelineCreationFeedbackCreateInfo` it is given (Vulkan 1.3's, so every device of the floor
/// takes it), which asks for the whole pipeline's feedback and no stage's and changes nothing the
/// call makes. The call's time is counted (`Metrics::pipeline_creation_nanos`,
/// `Metrics::pipeline_creation_max_nanos`), kept with `origin` where it is among the device's
/// slowest (`Counters::slow_pipelines`), and where it made the pipeline, its feedback's flags
/// (`Metrics::pipeline_cache_hits`, `Metrics::pipeline_cache_misses`), which count nothing where
/// the driver left them invalid. `origin` keeps a call that made its pipeline, which is `part`
/// (`Origin::creations`).
/// Beside what the call made, its time in nanoseconds where it made the pipeline and no feedback
/// says the cache answered it, else none; and whether its feedback says the cache did not.
pub(crate) fn timed_creation(
    core: &Core,
    (origin, part): (&Origin, PipelinePart),
    create: impl FnOnce(&mut vk::PipelineCreationFeedbackCreateInfo<'_>) -> Created,
) -> (Created, u64, bool) {
    crate::first_compile::before(core);
    let mut feedback = vk::PipelineCreationFeedback::default();
    let mut chained =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
    let in_flight = core.counters.pipeline_creation_begins();
    let began = host_time();
    let made = create(&mut chained);
    let nanos = host_time().saturating_sub(began);
    let flags = match made {
        Ok(_) => feedback.flags,
        Err(_) => vk::PipelineCreationFeedbackFlags::empty(),
    };
    let part = made.is_ok().then_some(part);
    core.counters
        .pipeline_creation(origin, (began, nanos, in_flight), flags, part);
    let valid = flags.contains(vk::PipelineCreationFeedbackFlags::VALID);
    let hit = flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
    let compiled = match made.is_ok() && !(valid && hit) {
        true => nanos,
        false => 0,
    };
    (made, compiled, valid && !hit)
}

/// Whether `error` is a refusal of a kernel past the stage bound: a make that only the consumer's
/// helper, or nothing, lets succeed.
fn past_stage_bound(error: &Error) -> bool {
    matches!(
        error,
        Error::StageUnfilled(_) | Error::Unsupported(Gap::StageSize { .. })
    )
}

/// The runtime's view of the translator's kernel, or what the kernel reads that the compute
/// encoder does not supply ([`Gap::KernelInput`] of that kind), the first this finds, on a device
/// whose push window is `window` bytes (`DeviceProfile::push_window`).
pub(crate) fn interface(
    pipeline: &ComputePipeline,
    required_size: Option<[u32; 3]>,
    window: u32,
) -> Result<Interface, KernelInputKind> {
    let translated = &pipeline.interface;
    let stage = &pipeline.stage;
    // Every argument is a pushed address, a pushed resource ID or index, a specialization, or, on
    // a device that binds a kernel's buffers, a storage buffer of set 0 with its pushed bind
    // offset: no other descriptor but set 1's and no table of the translator's own; the stage's flags
    // are its subgroups'. A `[[stage_in]]` attribute is fetched in the shader from its layout's
    // buffer slot, at that slot's pushed address, by the pushed stage-in and dispatch regions.
    let robust = (pipeline.dependencies.iter())
        .any(|dependency| dependency.fact == RuntimeFact::RobustStorageBuffers);
    let views = match robust {
        true => kernel_views(&pipeline.layout.sets),
        false => Some(Vec::new()),
    };
    let stage_flags = vk::PipelineShaderStageCreateFlags::from_raw(stage.stage_flags.as_raw());
    let subgroups = vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
        | vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE;
    let unsupplied = [
        (
            views.is_none()
                || !(pipeline.layout.sets.iter())
                    .all(|set| robust && set.set == 0 || of_the_device(set)),
            KernelInputKind::DescriptorSet,
        ),
        (
            !subgroups.contains(stage_flags),
            KernelInputKind::StageFlags,
        ),
    ];
    if let Some(&(_, kind)) = unsupplied.iter().find(|(reads, _)| *reads) {
        return Err(kind);
    }
    let views = views.unwrap_or_default();
    // The bind-time facts the encoder supplies.
    let mut multiples = Vec::new();
    let mut aligned = Vec::new();
    let mut vote = 0;
    let mut private_arena = None;
    let mut imageblock = None;
    let mut own = OwnMemory::Static(pipeline.metal_info.static_threadgroup_memory_length);
    let (mut open_cl_mode, mut copies_commands) = (false, false);
    let mut copies_dispatches = false;
    let mut encodes = Stated::default();
    for dependency in &pipeline.dependencies {
        match dependency.fact {
            RuntimeFact::LocalSizeConstraint { multiple } => multiples.push(multiple),
            // The slot's address, a multiple of its argument's alignment.
            RuntimeFact::AddressAlignment {
                slot:
                    SlotRef {
                        stage: Stage::Kernel,
                        class: SlotClass::Buffer,
                        index,
                    },
                align,
            } if align.is_power_of_two() => aligned.push((index, u64::from(align) - 1)),
            // The walk's vote word: 4 bytes beside the threadgroup memory.
            RuntimeFact::PredicationVote => vote = VOTE_BYTES,
            // Each invocation's slot of the private arena, which the encoder places
            // (`FieldValue::PrivateArena`).
            RuntimeFact::PrivateArena { slot_bytes } => private_arena = Some(slot_bytes),
            // The explicit imageblock's cells, whose extent the encoder sets.
            RuntimeFact::ImageblockSize { cell_bytes } => imageblock = Some(cell_bytes),
            // The emulated tier's arena and scratch, in place of Metal's static part.
            RuntimeFact::SimdgroupEmulation {
                bytes_per_simdgroup,
                arena,
            } => {
                own = OwnMemory::Emulated {
                    arena,
                    per_simdgroup: bytes_per_simdgroup,
                }
            }
            // Read of the state's own pipelines ([`grid_tiles`]).
            RuntimeFact::GridTiles => {}
            // Every kernel's pipeline on a device that binds its buffers is made with robust
            // buffer access 2 for its storage buffers (`kernel_robustness`), and each binding of
            // set 0 is its slot's buffer (`crate::bound`).
            RuntimeFact::RobustStorageBuffers => {}
            // What the translator checks against the descriptor when it compiles, and nothing on
            // the device reads; OpenCL mode decides which textures a dispatch takes.
            RuntimeFact::CallStackDepth { .. } => {}
            RuntimeFact::OpenClMode => open_cl_mode = true,
            // A copy of a render command, which leaves out the pipeline state of a command that
            // sets its own: refused at the dispatch while such a command lives.
            RuntimeFact::CommandCopies => copies_commands = true,
            // A copy of a dispatch, whose dispatch gives the buffers it may write what the buffers
            // it may read hold.
            RuntimeFact::DispatchCopies => copies_dispatches = true,
            // What it encodes that no command's record holds, which its dispatch joins to the
            // buffers it may write.
            fact if encodes.state(fact) => {}
            // `RuntimeFact` is non-exhaustive: a fact this match does not name is one the encoder
            // does not supply, and the refusal names it.
            fact => {
                return Err(KernelInputKind::RuntimeFact { fact: fact.name() });
            }
        }
    }
    // The mask of the alignment the module takes buffer slot `index`'s address to have, 0 where it
    // takes none.
    let mask_of = |index: u32| {
        (aligned.iter())
            .find(|&&(slot, _)| slot == index)
            .map_or(0, |&(_, mask)| mask)
    };
    let uniform_masks: Vec<(u32, u64)> = (views.iter())
        .filter(|&&(_, uniform)| uniform)
        .map(|&(slot, _)| (slot, mask_of(slot)))
        .collect();
    let mut buffers = Vec::new();
    let mut textures = Vec::new();
    let mut usages = Vec::new();
    let mut storage_reads = Vec::new();
    let mut formatless = Vec::new();
    let mut texel_buffers = Vec::new();
    let (mut rows, mut storage, mut extended_slots) = (0u128, 0u128, 0u128);
    for (slot, used) in &translated.slots {
        match (slot.stage, slot.class, used) {
            (Stage::Kernel, SlotClass::Buffer, SlotInterface::Buffer(buffer))
                if buffer.kind == BufferKind::Buffer =>
            {
                buffers.push((slot.index, access(buffer.access)));
            }
            // A visible-function table, read as its words at the slot's pushed address: the
            // table's own, which no command writes (`crate::function_table`).
            (Stage::Kernel, SlotClass::Buffer, SlotInterface::Buffer(buffer))
                if buffer.kind == BufferKind::VisibleFunctionTable => {}
            (Stage::Kernel, SlotClass::Texture, SlotInterface::Texture(texture)) => {
                textures.push((slot.index, texture_access(texture.access)));
                usages.push((slot.index, slot_usage(texture)));
                extended_slots |= extended_slot(slot.index, texture);
                if texture.storage && texture.access.read {
                    storage_reads.push(slot.index);
                }
                if texture.storage && !texture.declared_format {
                    formatless.push(slot.index);
                }
                if texture.texture_type == TextureType::TextureBuffer {
                    texel_buffers.push(slot.index);
                }
                let bit = 1u128 << slot.index;
                if texture.rows {
                    rows |= bit;
                }
                if texture.storage {
                    storage |= bit;
                }
            }
            (Stage::Kernel, SlotClass::Sampler, SlotInterface::Sampler(_)) => {}
            _ => return Err(KernelInputKind::Slot),
        }
    }
    // The samplers a state of the kernel numbers, in Metal's order.
    let numbered: Vec<NumberedSampler> = translated
        .numbered_samplers
        .iter()
        .filter(|(stage, _)| *stage == Stage::Kernel)
        .flat_map(|(_, samplers)| samplers.iter().copied())
        .collect();
    let mut constexprs = Vec::new();
    let mut fields = Vec::new();
    let mut push_len = 0;
    let mut block_len = 0;
    let mut block_address = None;
    for placement in &translated.push {
        if placement.stage != Stage::Kernel {
            return Err(KernelInputKind::PushField);
        }
        push_len = placement
            .push_range
            .map_or(0, |(offset, size)| offset + size);
        block_len = placement.argument_table_size;
        for placed in &placement.fields {
            let place = match placed.loc {
                PushLoc::Push { offset } => Place::Push(offset),
                PushLoc::ArgumentTable { offset } => Place::Block(offset),
                _ => return Err(KernelInputKind::PushField),
            };
            let named = slot_value(placed.field, |_, slot| mask_of(slot));
            if let Some((Stage::Kernel, value)) = named {
                fields.push(Field { place, value });
                continue;
            }
            let value = match (placed.field, place) {
                (PushField::ArgumentTableAddress, Place::Push(offset)) => {
                    block_address = Some(offset);
                    continue;
                }
                (PushField::ConstexprSampler(sampler), _) => {
                    let SamplerRef::Constexpr(words) = sampler.sampler else {
                        return Err(KernelInputKind::ConstexprSampler);
                    };
                    let at = numbered
                        .iter()
                        .position(|&numbered| numbered == NumberedSampler::Constexpr(words))
                        .ok_or(KernelInputKind::ConstexprSampler)?;
                    constexprs.push((at, sampler));
                    FieldValue::ConstexprSampler(at)
                }
                (PushField::DispatchRegion, _) => FieldValue::DispatchRegion,
                (PushField::StageInRegionAddress, _) => FieldValue::StageInRegion,
                (PushField::StageInStride(index), _) => FieldValue::StageInStride(index),
                (PushField::IndirectRecords, _) => FieldValue::IndirectRecords,
                (PushField::IndirectLayout, _) => FieldValue::IndirectLayout,
                // A storage view of set 0's (`crate::bound`); a uniform view starts at the slot's
                // address and takes none.
                (
                    PushField::SlotBindOffset(SlotRef {
                        stage: Stage::Kernel,
                        class: SlotClass::Buffer,
                        index,
                    }),
                    _,
                ) if views.contains(&(index, false)) => FieldValue::BindOffset {
                    slot: index,
                    mask: mask_of(index),
                },
                (PushField::ZeroAddress, _) => FieldValue::ZeroAddress,
                (PushField::PrivateArenaAddress, _) => FieldValue::PrivateArena,
                (PushField::GroupCountsAddress, _) => FieldValue::GroupCounts,
                (PushField::ConstantDataAddress, _) if stage.constant_data.is_some() => {
                    FieldValue::ConstantData
                }
                (PushField::TexelSwizzles, _) => FieldValue::TexelSwizzles,
                (PushField::HandleLevels, _) => FieldValue::HandleLevels,
                (PushField::HandleWords, _) => FieldValue::HandleWords,
                (
                    PushField::TextureRows(SlotRef {
                        stage: Stage::Kernel,
                        class: SlotClass::Texture,
                        index,
                    }),
                    _,
                ) => FieldValue::TextureRows(index),
                _ => return Err(KernelInputKind::PushField),
            };
            fields.push(Field { place, value });
        }
    }
    for (slot, asked) in &mut usages {
        *asked |= updates((fields.iter()).map(|field| field.value), *slot);
    }
    // A command's kernel reaches its buffers at the addresses its record holds.
    let records = (fields.iter()).any(|field| matches!(field.value, FieldValue::IndirectRecords));
    let reaches = |by: fn(Access) -> bool| records && buffers.iter().any(|&(_, of)| by(of));
    let (reads_records, writes_records) = (reaches(Access::reads), reaches(Access::writes));
    // The block, where there is one, is in one ring chunk, and its address in the window.
    let block_address = match (block_len, block_address) {
        (0, None) => 0,
        (1.., Some(at)) if u64::from(block_len) <= CHUNK => at,
        _ => return Err(KernelInputKind::ArgumentBlock),
    };
    if push_len > window {
        return Err(KernelInputKind::PushBytes);
    }
    // The threadgroup memory arguments are the lengths the module specializes on, each by its
    // `[[threadgroup(n)]]` index.
    let threadgroups: Vec<u32> = stage
        .specialization
        .constants
        .iter()
        .filter_map(|constant| match constant.key {
            SpecKey::TgLength(index) => Some(index),
            _ => None,
        })
        .collect();
    // At most the lengths `setThreadgroupMemoryLength:atIndex:` sets, one at each of its indices,
    // which a dispatch holds inline (`Lengths`).
    if threadgroups.len() > BUFFER_SLOTS as usize {
        return Err(KernelInputKind::Specialization);
    }
    let mut constants = Vec::new();
    let mut words = None;
    for constant in &stage.specialization.constants {
        if constant.size != 4 {
            return Err(KernelInputKind::Specialization);
        }
        let set = match constant.key {
            key if threadgroup_constants([1; 3]).iter().any(|&(k, _)| k == key) => {
                Constant::Threadgroup(key)
            }
            SpecKey::TgLength(index) => Constant::ThreadgroupLength(
                threadgroups
                    .iter()
                    .position(|&argument| argument == index)
                    .ok_or(KernelInputKind::Specialization)?,
            ),
            SpecKey::MultiRegion => Constant::MultiRegion,
            SpecKey::ImageblockWidth => Constant::Imageblock(0),
            SpecKey::ImageblockHeight => Constant::Imageblock(1),
            // Whether the dispatch binds a texture buffer held as words where the kernel reaches
            // it: each variant's words twin, made with its plain pipeline ([`Twins`]).
            SpecKey::TexelBufferWords {
                stage: Stage::Kernel,
                handles,
            } => {
                words = Some(WordReach {
                    slots: texel_buffers.clone(),
                    handles,
                });
                Constant::TexelWords
            }
            // A content lowered under `LoweringInputs::texture_rows`, every `VkPipeline` of which
            // takes the rows where a slot's pushed pitch is not 0.
            SpecKey::TextureRows {
                stage: Stage::Kernel,
            } => Constant::TextureRows,
            SpecKey::CountedGroups => Constant::CountedGroups,
            _ => return Err(KernelInputKind::Specialization),
        };
        constants.push((constant.id, set));
    }
    // A multiple is a flattened local size's.
    let flat = constants
        .iter()
        .any(|(_, set)| matches!(set, Constant::Threadgroup(SpecKey::FlatLocalSize)));
    if !multiples.is_empty() && !flat {
        return Err(KernelInputKind::Workgroup);
    }
    // Every workgroup is within the floor's sizes: a flattened one is one row of the threadgroup,
    // and any other runs a threadgroup deeper than `DEEP_THREADGROUP` as one row.
    let deep = constants
        .iter()
        .any(|(_, set)| matches!(set, Constant::Threadgroup(SpecKey::DeepThreadgroup)));
    if !flat && !deep {
        return Err(KernelInputKind::Workgroup);
    }
    // A required size's threads, which the translator holds to Metal's 1024.
    let required = required_size.map(|size| total_count(size) as u32);
    let info = &pipeline.metal_info;
    let max_total_threads = required.unwrap_or(info.max_total_threads_per_threadgroup);
    let metal_max_total_threads = required.unwrap_or(info.metal_max_total_threads_per_threadgroup);
    Ok(Interface {
        constant_data: stage.constant_data.clone().map(Constants::new),
        slots: slot_uses(&buffers, &fields, &views, &uniform_masks),
        buffers,
        uniform_masks,
        reaches_textures: !textures.is_empty() || translated.reaches_unbound_handles,
        textures,
        usages,
        storage_reads,
        extended_slots,
        open_cl_mode,
        formatless,
        rows,
        storage,
        numbered,
        constexprs,
        reads_unbound: translated.reads_unbound_resources || reads_records,
        copies_commands,
        copies_dispatches,
        reaches_commands: copies_commands || copies_dispatches || !encodes.is_empty(),
        encodes,
        handle_float_images: translated.handle_float_images,
        handle_float_writes: translated.handle_float_writes,
        handle_texel_reads: translated.handle_texel_reads,
        handle_samplers: translated.handle_samplers,
        arrays: reads_arrays(&pipeline.layout.sets),
        planes: reads_second_planes(&pipeline.layout.sets),
        writes_unbound: translated.writes_unbound_resources || writes_records,
        writes_records: writes_records && !translated.writes_unbound_resources,
        unbound_storage: translated.unbound_storage_textures,
        writes_handles: translated.writes_unbound_textures,
        reaches_unbound: translated.reaches_unbound_handles,
        has_effects: translated.writes_memory,
        push_len,
        block_len,
        block_address,
        private_arena,
        imageblock,
        view_words: words_of(&views, &fields),
        other_fields: (fields.iter().copied())
            .filter(|field| !matches!(field.value, FieldValue::BindOffset { .. }))
            .collect(),
        views,
        own_fields: of_each_dispatch(&fields),
        stage_in_region: (fields.iter())
            .any(|field| matches!(field.value, FieldValue::StageInRegion)),
        texture_fields: of_textures(&fields),
        tables: tables_of(fields.iter().map(|field| field.value)),
        fields,
        constants,
        words,
        threadgroups,
        max_total_threads,
        metal_max_total_threads,
        memory: Memory { own, vote },
        multiples,
        required_subgroup_size: stage.required_subgroup_size,
        stage_flags,
    })
}

/// What a kernel takes of a slot of Metal's buffer table ([`Interface::slots`]): nothing, of one it
/// does not use.
#[derive(Clone, Copy, Default)]
pub(crate) struct SlotUse {
    /// The alignment its fields or its uniform view take the slot's address to have, less 1; 0
    /// where none does.
    pub(crate) mask: u64,
    /// Whether the kernel writes the buffer.
    pub(crate) writes: bool,
    /// Where its address goes ([`FieldValue::BufferAddress`]).
    pub(crate) address: Option<Place>,
    /// Where its bounds go ([`FieldValue::BufferBounds`]).
    pub(crate) bounds: Option<Place>,
    pub(crate) view: Option<SlotView>,
}

/// The view of set 0 a kernel reaches a slot through ([`Interface::views`]).
#[derive(Clone, Copy)]
pub(crate) struct SlotView {
    /// Its place in set 0.
    pub(crate) place: u32,
    /// Whether it is a uniform buffer's, which starts at the slot's address, or a storage one's.
    pub(crate) uniform: bool,
    /// Where the slot's bind offset goes ([`Interface::view_words`]).
    pub(crate) word: Option<Place>,
}

/// A kernel's [`Interface::slots`], of its `buffers`, `fields` and `views` and the masks of its
/// uniform ones, `uniforms`: one entry a slot, at most the table's, through the last the kernel
/// uses.
pub(crate) fn slot_uses(
    buffers: &[(u32, Access)],
    fields: &[Field],
    views: &[(u32, bool)],
    uniforms: &[(u32, u64)],
) -> Box<[SlotUse]> {
    /// The entry of `slot`; none of one past Metal's table, where nothing moves alone
    /// (`crate::past`).
    fn entry(slots: &mut Vec<SlotUse>, slot: u32) -> Option<&mut SlotUse> {
        if slot >= BUFFER_SLOTS {
            return None;
        }
        let at = slot as usize;
        if slots.len() <= at {
            slots.resize(at + 1, SlotUse::default());
        }
        slots.get_mut(at)
    }
    let mut slots = Vec::new();
    for &(slot, access) in buffers {
        if let Some(slot) = entry(&mut slots, slot) {
            slot.writes |= access.writes();
        }
    }
    for field in fields {
        let (slot, mask) = match field.value {
            FieldValue::BufferAddress { slot, mask } | FieldValue::BindOffset { slot, mask } => {
                (slot, mask)
            }
            FieldValue::BufferBounds(slot) => (slot, 0),
            _ => continue,
        };
        let Some(slot) = entry(&mut slots, slot) else {
            continue;
        };
        slot.mask |= mask;
        let once = match field.value {
            FieldValue::BufferAddress { .. } => slot.address.replace(field.place),
            FieldValue::BufferBounds(_) => slot.bounds.replace(field.place),
            _ => None,
        };
        debug_assert!(
            once.is_none(),
            "a slot's address and bounds are one field each"
        );
    }
    let words = words_of(views, fields);
    for ((place, &(slot, uniform)), word) in (0..).zip(views).zip(words) {
        if let Some(slot) = entry(&mut slots, slot) {
            let view = SlotView {
                place,
                uniform,
                word,
            };
            let once = slot.view.replace(view);
            debug_assert!(once.is_none(), "a slot has one view");
        }
    }
    for &(slot, mask) in uniforms {
        if let Some(slot) = entry(&mut slots, slot) {
            slot.mask |= mask;
        }
    }
    slots.into_boxed_slice()
}

/// The device's tables whose addresses are among `values`, the values of a function's or a state's
/// pushed words: a bit each (`IndexTable::bit`).
pub(crate) fn tables_of(values: impl Iterator<Item = FieldValue>) -> u8 {
    values.fold(0, |tables, value| match value {
        FieldValue::TexelSwizzles => tables | IndexTable::TexelSwizzles.bit(),
        FieldValue::HandleLevels => tables | IndexTable::HandleLevels.bit(),
        FieldValue::HandleWords => tables | IndexTable::HandleWords.bit(),
        _ => tables,
    })
}

/// Those of `fields` a dispatch looks at a bound texture for before it runs: a bicubic sample's
/// word, whose texture may be refused, and the levels and the run of level elements, of a slot's
/// texture and of those it may reach through a handle.
pub(crate) fn of_textures(fields: &[Field]) -> Vec<Field> {
    let asks = |field: &&Field| {
        matches!(
            field.value,
            FieldValue::BicubicTexels(_)
                | FieldValue::TextureLevels(_)
                | FieldValue::TextureLevelBase(_)
                | FieldValue::TextureWordBase(_)
                | FieldValue::HandleLevels
                | FieldValue::HandleWords
        )
    };
    fields.iter().filter(asks).copied().collect()
}

/// The refusal of a kernel that reads what the compute encoder does not supply, of `kind`.
pub(crate) fn gap(kind: KernelInputKind) -> Error {
    Error::Unsupported(Gap::KernelInput { kind })
}

/// The buffer slot of each binding of set 0 among `sets`, a kernel's whose module states
/// `RuntimeFact::RobustStorageBuffers`, in binding order: each binding one storage buffer of a
/// kernel buffer slot, within the device's set 0 (`crate::arrays::buffer_bindings`). None where a
/// binding is anything else.
fn kernel_views(sets: &[DescriptorSetLayout]) -> Option<Vec<(u32, bool)>> {
    let Some(set) = sets.iter().find(|set| set.set == 0) else {
        return Some(Vec::new());
    };
    (set.bindings.iter().enumerate())
        .map(|(at, binding)| {
            let ty: vk::DescriptorType = binding.ty.into();
            // A uniform buffer at its place past the storage bindings, on a device that binds
            // constant-space arguments so (`crate::arrays::buffer_bindings`).
            let (place, uniform) = match ty {
                vk::DescriptorType::STORAGE_BUFFER => (binding.binding, false),
                vk::DescriptorType::UNIFORM_BUFFER => {
                    (binding.binding.checked_sub(KERNEL_BUFFER_BINDINGS)?, true)
                }
                _ => return None,
            };
            match binding.source {
                BindingSource::Buffer(SlotRef {
                    stage: Stage::Kernel,
                    class: SlotClass::Buffer,
                    index,
                }) if index < BUFFER_SLOTS
                    && place as usize == at
                    && place < KERNEL_BUFFER_BINDINGS
                    && binding.count == 1 =>
                {
                    Some((index, uniform))
                }
                _ => None,
            }
        })
        .collect()
}

/// The robustness of every kernel's pipeline on `core`'s device: on a device whose kernels bind
/// their buffer arguments as storage buffers of set 0 (`DeviceProfile::binds_kernel_buffers`),
/// robust buffer access 2 for storage buffers, which contains each binding at its buffer's bytes
/// (`crate::bound`: a read past them reads zero, and a write there is dropped), and for uniform
/// buffers too on a device whose kernels read constant-space arguments through them
/// ([`Core::constant_views`]), and the device's own behaviour for the rest; None
/// elsewhere. A kernel that reads no storage buffer is made with it too, which changes nothing it
/// reaches.
pub(crate) fn kernel_robustness(
    core: &Core,
) -> Option<vk::PipelineRobustnessCreateInfoEXT<'static>> {
    let profile = core.translator.profile();
    let robust = vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2;
    (profile.binds_kernel_buffers()).then(|| {
        let info = vk::PipelineRobustnessCreateInfoEXT::default().storage_buffers(robust);
        match core.constant_views {
            true => info.uniform_buffers(robust),
            false => info,
        }
    })
}

/// Whether `set` of a pipeline's layout is the device's: set 1 the device's texture and sampler
/// arrays (those of them its functions read), set 2 the second-plane array
/// ([`SECOND_PLANE_SET`], `crate::arrays`), set 3 the input attachments, binding `c` colour `c`'s
/// below [`IN_PLACE_COLORS`] ([`INPUT_ATTACHMENT_SET`]), any other set empty. A pipeline with set
/// 2 is made with the device's second layout ([`reads_second_planes`], `Core::planes_layout`), and
/// one with set 3 with its layout of the input attachments ([`reads_input_attachments`],
/// `Core::inputs_layout`), which only a device without the attachment feedback loop holds: a
/// content of a pipeline whose fragment function reads one is lowered only there
/// (`VariantKey::input_attachments`).
pub(crate) fn of_the_device(set: &DescriptorSetLayout) -> bool {
    match set.set {
        1 => set.bindings.iter().all(|binding| {
            let ty: vk::DescriptorType = binding.ty.into();
            binding.source == BindingSource::IdentityArray
                && BINDINGS.contains(&(binding.binding, ty, binding.count))
        }),
        SECOND_PLANE_SET => set.bindings.iter().all(|binding| {
            let ty: vk::DescriptorType = binding.ty.into();
            binding.source == BindingSource::IdentityArray
                && (binding.binding, ty, binding.count)
                    == (0, vk::DescriptorType::SAMPLED_IMAGE, crate::floor::TEXTURES)
        }),
        INPUT_ATTACHMENT_SET => set.bindings.iter().all(|binding| {
            let ty: vk::DescriptorType = binding.ty.into();
            binding.source == BindingSource::InputAttachment(binding.binding)
                && binding.binding < IN_PLACE_COLORS
                && (ty, binding.count) == (vk::DescriptorType::INPUT_ATTACHMENT, 1)
        }),
        _ => set.bindings.is_empty(),
    }
}

/// Whether a pipeline of `sets` reads set 3, the input attachments, which only a fragment function
/// lowered under `VariantKey::input_attachments` declares, where it reads a colour attachment at
/// its own pixel (`StageInterface::in_place_colors`, `StageInterface::in_place_textures`): such a
/// pipeline is made with the device's layout of them (`Core::inputs_layout`), and a draw of it
/// binds its pass's set 3 first (`crate::render_pass`).
pub(crate) fn reads_input_attachments(sets: &[DescriptorSetLayout]) -> bool {
    (sets.iter()).any(|set| set.set == INPUT_ATTACHMENT_SET && !set.bindings.is_empty())
}

/// Whether a pipeline of `sets` reads set 1, the device's texture and sampler arrays
/// (`crate::arrays`): a compute pipeline that does has it bound with it
/// (`Building::bind_compute`). A render pass's first pipeline has it bound whether or not it does.
pub(crate) fn reads_arrays(sets: &[DescriptorSetLayout]) -> bool {
    (sets.iter()).any(|set| set.set == 1 && !set.bindings.is_empty())
}

/// Whether a pipeline of `sets` reads set 2, the second-plane array, which only a function lowered
/// for a texture of a format Metal holds in two planes declares (`LoweringInputs::two_plane_slots`,
/// `LoweringInputs::two_plane_handles`): such a pipeline is made with the device's second layout
/// (`Core::planes_layout`), and each command buffer binds set 2 before its first one
/// (`Building::bind_planes`).
pub(crate) fn reads_second_planes(sets: &[DescriptorSetLayout]) -> bool {
    (sets.iter()).any(|set| set.set == SECOND_PLANE_SET && !set.bindings.is_empty())
}

/// What a dispatch or a draw writes for `field`, where it is of one slot's binding alone, and the
/// slot's stage; `mask` gives the alignment a stage's module takes a buffer slot's address to have
/// ([`FieldValue::BufferAddress`]). `None` for any other field.
pub(crate) fn slot_value(
    field: PushField,
    mask: impl FnOnce(Stage, u32) -> u64,
) -> Option<(Stage, FieldValue)> {
    let (slot, class, value): (SlotRef, SlotClass, fn(u32) -> FieldValue) = match field {
        PushField::SlotGuestBase(slot) => {
            let (stage, slot, class) = (slot.stage, slot.index, slot.class);
            let value = match class {
                SlotClass::Buffer => FieldValue::BufferAddress {
                    slot,
                    mask: mask(stage, slot),
                },
                SlotClass::Texture => FieldValue::TextureId(slot),
                SlotClass::Sampler => FieldValue::SamplerId(slot),
            };
            return Some((stage, value));
        }
        PushField::SlotBounds(slot) => (slot, SlotClass::Buffer, FieldValue::BufferBounds),
        PushField::TextureIntegerChannels(slot) => {
            (slot, SlotClass::Texture, FieldValue::IntegerChannels)
        }
        PushField::BicubicTexels(slot) => (slot, SlotClass::Texture, FieldValue::BicubicTexels),
        PushField::TextureLevels(slot) => (slot, SlotClass::Texture, FieldValue::TextureLevels),
        PushField::TextureSize(slot) => (slot, SlotClass::Texture, FieldValue::TextureSize),
        PushField::TextureLevelBase(slot) => {
            (slot, SlotClass::Texture, FieldValue::TextureLevelBase)
        }
        PushField::TextureWordBase(slot) => (slot, SlotClass::Texture, FieldValue::TextureWordBase),
        PushField::TexelBufferMemory(slot) => {
            (slot, SlotClass::Texture, FieldValue::TexelBufferMemory)
        }
        _ => return None,
    };
    (slot.class == class).then(|| (slot.stage, value(slot.index)))
}

/// The hazard table's access of a texture slot a function samples, reads, writes, or several.
pub(crate) fn texture_access(used: TextureAccess) -> Access {
    match (used.sample || used.read, used.write) {
        (_, false) => Access::Read,
        (false, true) => Access::Write,
        (true, true) => Access::ReadWrite,
    }
}

/// The usage asked of the texture bound at a texture slot a function uses: `ShaderRead` for a
/// `sample` or `read` slot, whatever the function does there (a size query alone included),
/// `ShaderWrite` for a `write` or `read_write` slot (`TextureSlot::storage`), and both for one it
/// reads, a texture atomic included. Metal's validation stops a dispatch or a draw whose texture
/// lacks it (measured on an Apple M3 Max, macOS 27.0.1), as [`Refusal::TextureUsageAtSlot`] does.
/// Metal's validation asks both at every `read_write` slot, by the declared access, one the
/// function only writes or only asks the size of included; here such a slot asks `ShaderWrite`
/// alone, as its write reaches the texture through its storage element alone, so a texture of
/// `ShaderWrite` alone runs there, as plain Metal runs it.
pub(crate) fn slot_usage(slot: &TextureSlot) -> TextureUsage {
    match (slot.storage, slot.access.read) {
        (false, _) => TextureUsage::SHADER_READ,
        (true, false) => TextureUsage::SHADER_WRITE,
        (true, true) => TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
    }
}

/// The usage the texture at slot `slot` takes beside [`slot_usage`]'s where a function whose pushed
/// words are `fields` updates its `ulong` texels: `ShaderAtomic`, which alone gives a texture the
/// 64-bit views a texture atomic reaches them through. A texture buffer's are updated in its buffer's
/// memory and ask none, as Metal takes them.
pub(crate) fn updates(fields: impl Iterator<Item = FieldValue>, slot: u32) -> TextureUsage {
    let mut held =
        fields.filter(|field| matches!(field, FieldValue::TextureWordBase(of) if *of == slot));
    match held.next() {
        Some(_) => TextureUsage::SHADER_ATOMIC,
        None => TextureUsage::empty(),
    }
}

/// Texture slot `index`'s bit where `slot` samples, gathers or reads `float` texels through a
/// sampled image, which a content maps from an extended-range texture's codes
/// (`Kinds::maps`); else 0.
pub(crate) fn extended_slot(index: u32, slot: &TextureSlot) -> u128 {
    let reads = slot.access.sample || slot.access.read;
    let maps = reads && !slot.storage && slot.sampled_type == SampledType::Float;
    u128::from(maps) << index
}

/// The hazard table's access of a slot a function reads, writes, or both.
pub(crate) fn access(used: AccessSet) -> Access {
    match (used.read, used.write) {
        (_, false) => Access::Read,
        (false, true) => Access::Write,
        (true, true) => Access::ReadWrite,
    }
}

impl ComputePipelineState {
    /// The words of the state's whole-grid module, where it is at the stage bound: for the device
    /// tests that check what a kernel declares.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn module_words(&self) -> Option<Vec<u32>> {
        match &self.inner.compiled.whole.code {
            Code::Module(words) => Some(words.to_vec()),
            Code::Heavy(_) => None,
        }
    }

    /// No Metal counterpart: the consumer's tag for the state, which a lost device's fault report
    /// names it by among the states a command buffer set
    /// ([`RecentCommandBuffer`](crate::RecentCommandBuffer)), read as an encoder sets the state;
    /// 0 until given. Metal's nearest is the state's `label`, a string its descriptor gives, which
    /// names it to tools. A tag changes no behaviour: it is only reported. Clones share it.
    pub fn set_tag(&self, tag: u64) {
        self.inner.tag.store(tag, Relaxed);
    }

    /// No Metal counterpart: the tag [`ComputePipelineState::set_tag`] last gave the state, or any
    /// of its clones, 0 until given. Metal's nearest is reading the state's `label`. A read
    /// changes nothing.
    pub fn tag(&self) -> u64 {
        self.inner.tag.load(Relaxed)
    }

    /// No Metal counterpart: makes the state's main `VkPipeline` on the calling thread, through
    /// the device's pipeline cache, once the state's creation has answered. Metal compiles a
    /// compute state whole when the state is made. Here the creation does everything up to the
    /// driver's create (every lowering, every refusal and Metal's own errors, and the samplers'
    /// numbering) and answers, and this call runs the driver's create, so a consumer can answer the
    /// program before the driver's compile ends and let that compile overlap the program's own
    /// work. The runtime starts no thread for it: the consumer calls it on a thread of its own
    /// after it has answered.
    ///
    /// The main pipeline is the one whose key the descriptor holds: a tiling kernel's tiles', an
    /// image-only kernel's square workgroups', or an observing kernel's two at the descriptor's
    /// `requiredThreadsPerThreadgroup` or its declared bound of threads where the kernel takes no
    /// threadgroup memory length from the encoder, its plain module's and its
    /// partial-threadgroups variant's
    /// ([`new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state)). A state with
    /// none makes nothing here. A kernel past the stage bound makes its main pipeline at the
    /// creation, so that the stage bound's refusal is the creation's, and makes nothing here.
    /// A state made with `supportIndirectCommandBuffers` whose kernel's private memory passes
    /// 16 KiB makes here the main pipeline of its commands too, where its descriptor holds one.
    ///
    /// A call while a texture of a kind that asks a content of its own of a function that reaches it
    /// through a handle lives in the state's program
    /// ([`Device::for_program`](crate::Device::for_program)), of a state whose kernel does, makes
    /// that content and its main pipeline and not the state's own, which no dispatch of the program
    /// runs while the texture lives. Once it is gone the dispatches stay with the content made
    /// ([`Metrics::kept_asking_runs`](crate::Metrics::kept_asking_runs)) until a later call, or a
    /// dispatch that needs the state's own, makes that.
    ///
    /// It returns at once where the pipeline is made, or another thread is making it, so a
    /// second call does not make it again. A call while a texture of `BGRA10_XR` or
    /// `BGR10_XR`, or a view of `RGB10A8_2P_XR10` without its second plane, that shaders may read
    /// lives makes also the second content of a state made while none lived whose kernel samples or
    /// reads a `float` texture at a slot or through a handle, and its main pipeline, as
    /// [`RenderPipelineState::finish_pipeline`](crate::RenderPipelineState::finish_pipeline)
    /// says. A dispatch that needs the pipeline first waits for the make in
    /// flight, or makes it itself where none is: a first-use wait
    /// ([`Metrics::first_use_unfinished_waits`](crate::Metrics::first_use_unfinished_waits)),
    /// after which it records what it records with the pipeline made here. So a state this is
    /// never called for runs as one it was called for, its first dispatch making the pipeline.
    ///
    /// Counted as [`Metrics::finished_pipelines`](crate::Metrics::finished_pipelines), with their
    /// time.
    ///
    /// Err: [`Error::Vulkan`] where the driver's create failed, which Metal would have answered
    /// at the creation (Vulkan lets it fail for exhausted host or device memory, or with
    /// `VK_ERROR_UNKNOWN` or `VK_ERROR_VALIDATION_FAILED`), counted in
    /// [`Metrics::failed_finishes`](crate::Metrics::failed_finishes): the pipeline is not kept,
    /// the first dispatch that needs it makes it again, and that dispatch answers the driver's
    /// error where that make fails too.
    pub fn finish_pipeline(&self) -> Result<(), Error> {
        let compiled = &self.inner.compiled;
        let asked = self.inner.asked_now()?;
        asked
            .as_ref()
            .map_or(compiled, |(_, asked)| asked)
            .finish()?;
        let interface = &compiled.whole.interface;
        // The commands of a kernel with a private arena run in rounds, on pipelines no dispatch of
        // the encoder makes.
        if self.support_indirect_command_buffers() && interface.private_arena.is_some() {
            if let Some(commands) = self.inner.commands_content(false)? {
                commands.finish()?;
            }
        }
        let reads = interface.extended_slots != 0 || interface.handle_float_images;
        let maps = self.inner.extended() || asked.is_some_and(|(kinds, _)| kinds.maps());
        if maps || !reads || !self.inner.program.extended(true) {
            return Ok(());
        }
        match self.inner.extended_content(false)? {
            Some(content) => content.finish(),
            None => Ok(()),
        }
    }

    /// Makes ahead, on the calling thread, what a dispatch of this state makes at its first use,
    /// so that the dispatch finds it made. Metal has no counterpart: this is a hook for a
    /// consumer's pre-pass. Metal compiles a compute state whole when the state is made. The
    /// state's make here lowers the kernel's whole module, whose main pipeline
    /// [`finish_pipeline`](Self::finish_pipeline) makes; but a kernel's `VkPipeline` depends on the
    /// threadgroup size and the threadgroup memory lengths, which arrive with the dispatch, and so
    /// does the need of the kernel's variants:
    /// - an observing kernel's partial-threadgroups variant, for a `dispatchThreads` grid that is
    ///   not whole threadgroups;
    /// - the emulated-SIMD-group variant of a kernel that runs only whole SIMD groups, for a
    ///   threadgroup that is not whole groups;
    /// - the partial-threadgroups variant on emulated SIMD groups, for such a grid of such
    ///   threadgroups.
    ///
    /// The first call here or dispatch that needs one lowers it, once, through the cache
    /// directory, on its calling thread, and a thread that needs it meanwhile waits for that one;
    /// of a state that declares its threadgroup size
    /// ([`Device::new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state)), the
    /// make lowers the first two where that size needs them. A dispatch's lowering is counted in
    /// [`Metrics::translations_at_encode`](crate::Metrics::translations_at_encode), which a
    /// pre-pass that calls this for every dispatch keeps at 0. A consumer that reads a command
    /// buffer's dispatches before it encodes them may call this for each, in their order, on
    /// threads of its own; the runtime starts none.
    ///
    /// `dispatch` and `threads_per_threadgroup` are the dispatch's own arguments, as the program
    /// passed them to [`dispatch_threads`](crate::ComputeCommandEncoder::dispatch_threads),
    /// [`dispatch_threadgroups`](crate::ComputeCommandEncoder::dispatch_threadgroups) or
    /// [`dispatch_threadgroups_with_indirect_buffer`](crate::ComputeCommandEncoder::dispatch_threadgroups_with_indirect_buffer);
    /// `threadgroup_memory_lengths` is what
    /// [`set_threadgroup_memory_length`](crate::ComputeCommandEncoder::set_threadgroup_memory_length)
    /// set on the encoder before it, as (index, length) pairs, each index once, an index not
    /// listed at 0; `imageblock_size` is what
    /// [`set_imageblock_size`](crate::ComputeCommandEncoder::set_imageblock_size) set on it before
    /// the dispatch, `[1, 1]` where it set none, which only a kernel that reaches an explicit
    /// imageblock reads.
    ///
    /// It decides what the dispatch runs as the dispatch decides it, then makes the `VkPipeline`
    /// of the dispatch's module, workgroup size, threadgroup memory lengths, imageblock size and
    /// grid tiles. It returns at once where that is made, or another thread is making it: a
    /// dispatch that needs it then waits for that thread alone. Past the stage bound, where a make
    /// compiles nothing and may be refused, it waits for the other thread's and answers as that
    /// one does. It makes nothing where the
    /// dispatch would refuse its threadgroup size, its variant or its threadgroup memory, where
    /// the encoder would refuse the imageblock size of a kernel that reaches one, or where it
    /// records nothing (a grid with no threads, a kernel that writes no memory), and it reports
    /// no other error than a kernel's past the stage bound: every other is the dispatch's own.
    /// What the dispatch checks of the encoder's bindings is not checked here. A make that failed
    /// is made again by the next call or dispatch that needs it.
    ///
    /// Counted as [`Metrics::made_ahead_variants`](crate::Metrics::made_ahead_variants).
    ///
    /// It answers whether a variant of the state's kernel was lowered during the call, by it or by
    /// another thread: [`precision_notes`](Self::precision_notes) may then answer more than before.
    /// False where every module the dispatch runs was lowered already.
    ///
    /// Err: the refusal the dispatch would meet of a kernel past the stage bound:
    /// [`Error::StageUnfilled`], whose request the consumer's helper fills before the dispatch is
    /// encoded ([`Device::fill_stage`](crate::Device::fill_stage)), or [`Gap::StageSize`]. The
    /// call may have lowered a variant before it met the bound, so a consumer that reads the notes
    /// again reads them after such an answer too.
    pub fn prepare_dispatch(
        &self,
        dispatch: Dispatch,
        threads_per_threadgroup: [u32; 3],
        threadgroup_memory_lengths: &[(u32, u32)],
        imageblock_size: [u32; 2],
    ) -> Result<bool, Error> {
        let compiled = &self.inner.compiled;
        let made = || compiled.variants_made().count();
        let before = made();
        let size = threads_per_threadgroup;
        let set = Sizes {
            lengths: threadgroup_memory_lengths,
            imageblock: imageblock_size,
        };
        let Some((kernel, module, local, lengths, counted)) =
            compiled.dispatched(dispatch, size, set, Need::Prepare(self.inner.descriptor()))
        else {
            return Ok(made() > before);
        };
        let core = &compiled.core;
        let variant = compiled.dispatch_key(module, local, lengths, counted);
        match kernel.make_ahead(core, variant, VariantStart::Ahead) {
            Ok(Some(nanos)) => core.counters.made_ahead(nanos),
            Err(error) if past_stage_bound(&error) => return Err(error),
            Ok(None) | Err(_) => {}
        }
        Ok(made() > before)
    }

    /// No Metal counterpart: a hook for a consumer's pre-pass, beside
    /// [`prepare_dispatch`](Self::prepare_dispatch), with its arguments. The key of the
    /// `VkPipeline` the dispatch runs, decided as the dispatch and `prepare_dispatch` decide it:
    /// dispatches whose keys are equal run one `VkPipeline`, so a pre-pass that calls
    /// `prepare_dispatch` once for each key it has not met makes each pipeline once. What the
    /// decision does not read does not change the key: the size of an observing kernel's grid
    /// beyond whether its last threadgroups are partial, or a tiling kernel's direct grid and
    /// threadgroup size.
    ///
    /// With the key, whether its `VkPipeline` is made, so a pre-pass can leave a made one alone:
    /// read from the kernel's first eight variants with no lock, and past them under the short
    /// lock of the kernel's list, which no make holds while the driver compiles. It may answer
    /// false for a key whose make ends after the read, and never answers true for a key not
    /// made. That bit is no answer of Metal's and moves as makes end and as a module evicts a
    /// variant past the 64 it keeps: a state's main pipeline reads false until its
    /// [`finish_pipeline`](Self::finish_pipeline), a `prepare_dispatch` call or a dispatch has
    /// made it. The key does not move.
    ///
    /// None where the dispatch would refuse its threadgroup size, its variant or its threadgroup
    /// memory, where the encoder would refuse the imageblock size of a kernel that reaches one, or
    /// where it records nothing (a grid with no threads, a kernel that writes no memory): where
    /// `prepare_dispatch` makes nothing whatever was made before. It makes nothing and allocates
    /// nothing where it answers a key.
    ///
    /// A key's module is the whole one, the tiles, the emulated-SIMD-group one, or for a ragged
    /// grid the partial-threadgroups one, on emulated SIMD groups or not: the threadgroup size
    /// decides which of those two runs, so they share no key. Before the variant a dispatch runs
    /// is lowered ([`prepare_dispatch`](Self::prepare_dispatch)), the key is the one it has after,
    /// and reads not made. The variant's own refusal, and the bytes it adds to the threadgroup
    /// memory (a vote word, the emulated SIMD groups' scratch), are not known then: it may answer
    /// a key for a dispatch the lowered variant refuses, for which `prepare_dispatch` makes
    /// nothing. The key moves where those bytes leave no room to round a threadgroup memory length
    /// up to 512 bytes, as they do only for lengths that near the device's limit.
    pub fn dispatch_variant(
        &self,
        dispatch: Dispatch,
        threads_per_threadgroup: [u32; 3],
        threadgroup_memory_lengths: &[(u32, u32)],
        imageblock_size: [u32; 2],
    ) -> Option<(DispatchVariant, bool)> {
        let compiled = &self.inner.compiled;
        let size = threads_per_threadgroup;
        let set = Sizes {
            lengths: threadgroup_memory_lengths,
            imageblock: imageblock_size,
        };
        let (kernel, module, local, lengths, counted) =
            compiled.dispatched(dispatch, size, set, Need::Key)?;
        let variant = compiled.dispatch_key(module, local, lengths, counted);
        Some((variant, kernel.is_made(&variant)))
    }

    /// `maxTotalThreadsPerThreadgroup`: the translator's answer for the device, which is Metal's
    /// limit or less where the device holds fewer threads in a workgroup; for a descriptor with
    /// `requiredThreadsPerThreadgroup`, that size's threads, as Metal answers. A dispatch of
    /// another size within it runs at the size it gives, where Metal's validation stops it.
    pub fn max_total_threads_per_threadgroup(&self) -> u32 {
        self.inner.compiled.whole.interface.max_total_threads
    }

    /// `staticThreadgroupMemoryLength`: the bytes of the kernel's statically sized threadgroup
    /// memory, as Metal reports them, rounded up to a multiple of 16 (the translator's
    /// `ComputePipelineMetalInfo::static_threadgroup_memory_length`). The threadgroup memory the
    /// runtime adds beside it (an emulated SIMD group's scratch, a vote word) is no part of
    /// Metal's, and is not counted.
    pub fn static_threadgroup_memory_length(&self) -> u32 {
        self.inner.compiled.answers.static_threadgroup_memory_length
    }

    /// `threadExecutionWidth`: 32 on every device, Metal's answer on Apple's GPUs (the
    /// translator's `ComputePipelineMetalInfo::thread_execution_width`). A kernel that observes
    /// its SIMD group runs it 32 wide on every device, and one that does not observe it cannot
    /// tell its width.
    pub fn thread_execution_width(&self) -> u32 {
        self.inner.compiled.answers.thread_execution_width
    }

    /// `imageblockMemoryLengthForDimensions:`: 0 for a kernel that declares no imageblock, as
    /// Metal answers, whatever the dimensions.
    ///
    /// Err: [`Gap::ImageblockLength`] for a kernel that declares an imageblock, or whose compile
    /// kept no reflection to tell: Metal's rule for its length is not measured (the conformance
    /// recording `pipeline-facts-compute-imageblock` answers one extent of one kernel).
    pub fn imageblock_memory_length_for_dimensions(
        &self,
        _dimensions: [u32; 3],
    ) -> Result<u64, Error> {
        match self.inner.compiled.answers.imageblock {
            Some(false) => Ok(0),
            Some(true) | None => Err(Error::Unsupported(Gap::ImageblockLength)),
        }
    }

    /// `requiredThreadsPerThreadgroup`: the descriptor's size, `[0, 0, 0]` where it set none, as
    /// Metal answers (the conformance recordings `pipeline-facts-compute-plain` and
    /// `pipeline-facts-compute-described`, an Apple M3 Max under macOS 27.0.1).
    pub fn required_threads_per_threadgroup(&self) -> [u32; 3] {
        self.inner.compiled.answers.required_threads_per_threadgroup
    }

    /// `allocatedSize` (`MTLAllocation`, which Metal's compute pipeline state adopts): the bytes
    /// of the kernel's translated SPIR-V, the module its interface is read from, taken as a number
    /// when the state's content is made. It is our code's size, not the driver's compiled binary,
    /// which the runtime does not measure, so it differs from Metal's answer. No variant of the
    /// kernel counts, whether lowered with the state or at a dispatch, so the answer
    /// never changes once a state is made, and the states of one content answer one size.
    pub fn allocated_size(&self) -> u64 {
        self.inner.compiled.answers.allocated_size
    }

    /// `supportIndirectCommandBuffers`: what its descriptor said. Such a state dispatches as any
    /// other, and runs the commands of an indirect command buffer
    /// ([`ComputeCommandEncoder::execute_commands_in_buffer`](crate::ComputeCommandEncoder::execute_commands_in_buffer)).
    pub fn support_indirect_command_buffers(&self) -> bool {
        self.inner.command.is_some()
    }

    /// `gpuResourceID`: what a program writes into an argument buffer's `compute_pipeline_state`
    /// member for a kernel to give commands of an indirect command buffer
    /// (`compute_command::set_compute_pipeline_state`). A number that no other state made for
    /// indirect command buffers has in the process, a [`RenderPipelineState`](crate::RenderPipelineState)
    /// among them; 0 for a state made without `supportIndirectCommandBuffers`, which no command
    /// takes.
    ///
    /// A command whose state a kernel sets runs under a state whose ID was asked for before its
    /// execution was encoded. As with Metal, the program keeps the state until the
    /// command buffers that run it have completed. A state made again in a later process has
    /// another ID, unless the consumer gives it the one it had
    /// ([`set_gpu_resource_id`](Self::set_gpu_resource_id)).
    pub fn gpu_resource_id(&self) -> u64 {
        self.name();
        u64::from(self.command_word())
    }

    /// No Metal counterpart: gives the state `id` as its
    /// [`gpu_resource_id`](Self::gpu_resource_id), one granted for it
    /// ([`Device::grant_pipeline_state_ids`](crate::Device::grant_pipeline_state_ids)): the number
    /// a program's bytes hold of the state this is made again for. It counts as asked for from
    /// now, so a kernel's commands run under the state.
    ///
    /// Err: [`Refusal::PipelineStateId`] of
    /// [`PipelineStateIdCause::Unflagged`](crate::PipelineStateIdCause::Unflagged) for a state made
    /// without `supportIndirectCommandBuffers`, whose ID is 0, and of
    /// [`PipelineStateIdCause::Numbered`](crate::PipelineStateIdCause::Numbered) for one that has a
    /// number: it was given one, its ID was asked for, or a command was given it. The state is as it
    /// was, and the answer holds `id`, still granted.
    pub fn set_gpu_resource_id(&self, id: PipelineStateId) -> Result<(), PipelineStateIdRefused> {
        state_ids::give(self.inner.command.as_ref(), id)?;
        self.name();
        Ok(())
    }

    /// Notes that the program has the state's ID, once.
    fn name(&self) {
        let inner = &self.inner;
        if let (Some(_), Some(indirect)) = (&inner.command, &inner.core().indirect) {
            inner
                .named
                .get_or_init(|| indirect.named_states.add(&self.inner));
        }
    }

    /// The word a command's record names it by (`IndirectDispatchLayout::state`); 0 for a state
    /// made without `supportIndirectCommandBuffers`.
    pub(crate) fn command_word(&self) -> u32 {
        self.inner.command.as_ref().map_or(0, StateId::word)
    }

    /// No Metal counterpart: bitmasks `(used, writable)` of buffer slots (`0..31`) that dispatches
    /// with this pipeline may read or write. Returns `u32::MAX` for the corresponding mask when the
    /// kernel reads or writes through an unbound address (`reads_unbound`, `writes_unbound`). Bit 31
    /// stands for every slot past Metal's table together, which a kernel of OpenCL mode of 29 or
    /// more buffer arguments has: set where the kernel reaches one of them
    /// ([`buffer_accesses`](Self::buffer_accesses) names each).
    pub fn buffer_masks(&self) -> (u32, u32) {
        let interface = &self.inner.compiled.whole.interface;
        let mut used = 0u32;
        let mut writable = 0u32;
        for &(slot, access) in &interface.buffers {
            let bit = 1 << slot.min(BUFFER_SLOTS);
            used |= bit;
            if access.writes() {
                writable |= bit;
            }
        }
        if interface.writes_unbound {
            writable = u32::MAX;
        }
        if interface.reads_unbound || interface.writes_unbound {
            used = u32::MAX;
        }
        (used, writable)
    }

    /// No Metal counterpart as such: each texture slot the kernel uses, by index, ascending, with
    /// the access a dispatch of the state marks in its encoder's hazards for the texture bound
    /// there, read from the same interface: `ReadOnly` where the kernel samples, reads or only
    /// queries it, `WriteOnly` where it writes it and does not read it, `ReadWrite` where it does
    /// both (an atomic does both). It is what the kernel's operations do, not the argument's
    /// `access::` qualifier: a `read_write` slot the kernel only writes is `WriteOnly`. A texture
    /// an argument buffer, a heap or a resource ID reaches is in no slot. Metal's counterpart is
    /// reflection's `MTLBinding.access` of a texture binding, the declared access; the consumer
    /// builds reflection itself.
    pub fn texture_accesses(&self) -> Vec<(u32, BindingAccess)> {
        let interface = &self.inner.compiled.whole.interface;
        (interface.textures.iter())
            .map(|&(slot, access)| (slot, access.binding()))
            .collect()
    }

    /// No Metal counterpart as such: each buffer slot the kernel uses, by index, ascending, with
    /// the access a dispatch of the state marks in its encoder's hazards for the buffer bound
    /// there, read from the same interface: `WriteOnly` where the kernel writes the buffer and
    /// does not read it, `ReadWrite` where it does both (an atomic does both, and so does a store
    /// of part of a word, which reads the word), `ReadOnly` otherwise. It is what the kernel's
    /// operations do, not the argument's declaration: a `device` buffer the kernel only writes is
    /// `WriteOnly`. A slot not answered as written is written by no dispatch of the state; one
    /// answered `WriteOnly` may be read too by a dispatch that binds its buffer below its
    /// argument's alignment, where a store merges part of a word. A buffer an argument buffer, a
    /// heap or an address reaches is in no slot ([`writes_unbound`](Self::writes_unbound)), and so
    /// is a function table. Metal's counterpart is reflection's `MTLBinding.access` of a buffer
    /// binding, the declared access, which is `ReadOnly` for a `constant` or `const device`
    /// buffer and `ReadWrite` for a `device` one; the consumer builds reflection itself.
    pub fn buffer_accesses(&self) -> Vec<(u32, BindingAccess)> {
        let interface = &self.inner.compiled.whole.interface;
        (interface.buffers.iter())
            .map(|&(slot, access)| (slot, access.binding()))
            .collect()
    }

    /// No Metal counterpart: whether the kernel may write memory through something other than its
    /// bound slots: an argument buffer's buffer or texture, an address, a resource ID, or an
    /// indirect command buffer it encodes; a call the translator cannot see into counts. False is
    /// proven, for every dispatch of the state. A dispatch of a state that answers true makes
    /// [`CommandBuffer::writes_unbound`](crate::CommandBuffer::writes_unbound) true, by this same
    /// fact. Metal asks the program to declare such resources (`useResource:usage:`, `useHeap:`)
    /// and answers nothing of the kernel.
    pub fn writes_unbound(&self) -> bool {
        self.inner.compiled.whole.interface.writes_unbound
    }

    /// No Metal counterpart: the buffer slots whose address the kernel may keep past a dispatch, a
    /// bit a slot, by the index the slot is bound at (in OpenCL mode an argument's own plus 3): it
    /// turns a pointer into the buffer into an integer, stores one as a value into device or
    /// threadgroup memory, encodes one into an indirect command, or hands one to an operation that
    /// may keep it. A clear bit is proven for every dispatch of the state: the kernel only reads
    /// and writes through the slot's pointer, compares it, or holds it in its own private memory.
    /// Slots of index 32 or more, which only a kernel of OpenCL mode has, have no bit of their own:
    /// one of them may be kept only where every bit is set, so any other answer proves that none
    /// is. So a consumer that moves a buffer to another address (a restore whose driver gives an
    /// import no address back) knows which of its bound buffers no dispatch left an address of
    /// behind. A slot the kernel does not use is clear.
    ///
    /// It answers for the buffers bound at the slots alone: a buffer an argument buffer, a heap or
    /// an address reaches is in no slot ([`writes_unbound`](Self::writes_unbound) says whether one
    /// may be written).
    ///
    /// `u32::MAX` where it is not proven: for a kernel the consumer compiled, of which the state
    /// has no function to read, and where the translator does not analyze the kernel (its deadline,
    /// or an allocation the host refused), which the next call asks again.
    ///
    /// The state's first call decodes, specializes and analyzes the kernel's AIR on the calling
    /// thread, which costs about half of what compiling the kernel does; every later one answers
    /// what it found. Any number of threads may ask at once, of one state or of several, and no
    /// lock of the runtime is held while the AIR is read. Ask it where the caller holds no lock of
    /// its own that a commit needs. It lowers nothing, and no kept translation holds the answer, so
    /// a state made from one kept by an earlier build answers alike.
    pub fn kept_addresses(&self) -> u32 {
        let Some((descriptor, _)) = &self.inner.source else {
            return u32::MAX;
        };
        let inputs = descriptor.lowering_inputs();
        kept_addresses(
            &self.inner.kept_addresses,
            self.inner.core(),
            (&descriptor.kernel, &inputs),
            TranslatorCall::Kernel,
        )
    }

    /// No Metal counterpart: where the kernel's answers may differ from Metal's on this device,
    /// fixed per operation by the translator, for every module of the state's content lowered so
    /// far: its whole one, and each variant a dispatch, a
    /// [`prepare_dispatch`](Self::prepare_dispatch) call or the state's make lowered. So the list
    /// may grow, never shrink, when a variant is lowered: one may carry a note its whole module does
    /// not, as a partial-threadgroups variant carries [`PrecisionNote::DeviceReconvergence`] on a
    /// device without maximal reconvergence. `prepare_dispatch` answers whether one was lowered,
    /// and a dispatch's is counted in
    /// [`Metrics::translations_at_encode`](crate::Metrics::translations_at_encode). Metal's answers
    /// are its own GPU's. [`PrecisionNote::SwizzledOpaqueBlackBorder`] is among them where the
    /// kernel samples through a constexpr sampler whose address mode reads an opaque-black border (decided by
    /// the sampler's own constants, as
    /// [`SamplerState::precision_note`](crate::SamplerState::precision_note) is by its
    /// descriptor). [`PrecisionNote::DevicePackConversion`] is among them where its kernel is a
    /// function that writes a texture slot (`access::write` or `access::read_write`): an 8-bit
    /// sRGB texture, or a `BGR10_XR` or `BGRA10_XR` one, bound there is written through its
    /// storage alias by the state's variant, which encodes by the device's conversion. The note is
    /// fixed at creation, from its kernel's slots, and never decided at dispatch.
    pub fn precision_notes(&self) -> Vec<PrecisionNote> {
        let compiled = &self.inner.compiled;
        let mut notes = compiled.notes.clone();
        let interface = &compiled.whole.interface;
        let written = (interface.textures.iter()).any(|&(_, access)| access.writes());
        if written && self.inner.source.is_some() {
            notes.push(PrecisionNote::DevicePackConversion);
        }
        notes.extend(compiled.variants_made().flat_map(|(_, more)| more));
        notes.sort_unstable();
        notes.dedup();
        notes
    }

    /// For the device tests: a state of a hand-made kernel and its interface, run at each
    /// dispatch's own threadgroup size.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn for_test(
        device: &crate::Device,
        words: &[u32],
        interface: Interface,
    ) -> Result<ComputePipelineState, Error> {
        let core = Arc::clone(device.core());
        let whole = Kernel {
            code: Code::Module(words.into()),
            entry: c"main",
            interface,
            origin: Origin::unnamed(),
            uses: None,
            variants: Variants::default(),
        };
        let answers = Answers::default();
        let compiled = Compiled::new(core, whole, Form::Sized, (Vec::new(), answers));
        Ok(ComputePipelineState {
            inner: Arc::new(PipelineInner {
                kept_by: crate::kept::KeptBy::default(),
                compiled: Arc::new(compiled),
                tag: AtomicU64::new(0),
                numbered: Numbered::default(),
                command: None,
                named: OnceLock::new(),
                commands: Made::default(),
                source: None,
                taken: Mutex::new(LastUsed::new(MEMO_ENTRIES)),
                program: Arc::clone(device.program()),
                asked: Made::default(),
                extended: Made::default(),
                kept_addresses: OnceLock::new(),
            }),
        })
    }

    /// Whether `self` and `other` are one state object: the pointer equality of two
    /// `MTLComputePipelineState` objects. Clones are one state; two states made of one descriptor are
    /// two. A number a program keeps for a state may name another once the state is freed; this
    /// compares two states that live, so its answer cannot be wrong that way.
    pub fn is(&self, other: &ComputePipelineState) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl PipelineInner {
    pub(crate) fn core(&self) -> &Arc<Core> {
        &self.compiled.core
    }

    /// The device and the program of a state made from this one.
    pub(crate) fn maker(&self) -> (&Arc<Core>, &Arc<Program>) {
        (self.core(), &self.program)
    }

    /// The state's descriptor, where its kernel is a function.
    pub(crate) fn descriptor(&self) -> Option<&ComputePipelineDescriptor> {
        self.source.as_ref().map(|(descriptor, _)| descriptor)
    }

    /// The content of the state's kernel for what a dispatch binds, `made_for`: the one the state
    /// took for it among its last two (`taken`), else the one the device's map of
    /// contents holds under the state's key with it, else lowered now and kept there; the
    /// state keeps either among its last two, so the map's bound decides only for a third. It
    /// numbers the state's samplers, as it lowers the same function. `None` for a kernel the
    /// consumer compiled, which has no function to lower it from. A lookup of the map counts in
    /// [`Metrics::content_lookups_at_encode`](crate::Metrics). A make, at the dispatch that needs
    /// it, counts in
    /// [`Metrics::translations_at_encode`](crate::Metrics), and one for 4:2:2 textures in
    /// [`Metrics::chroma_contents`](crate::Metrics) too, for textures held in two planes in
    /// [`Metrics::two_plane_contents`](crate::Metrics), and for texture rows in
    /// [`Metrics::rows_contents`](crate::Metrics) with its time.
    ///
    /// Err: the translator's errors of its lowering, as the state's creation reports them;
    /// [`Gap::KernelInput`] of a constexpr sampler where it samples one the state's module does
    /// not.
    pub(crate) fn variant(&self, made_for: &MadeFor) -> Option<Result<Arc<Compiled>, Error>> {
        self.source.as_ref()?;
        if *made_for == MadeFor::of(Chroma::EXTENDED) {
            return self.extended_content(true).transpose();
        }
        let own = MadeFor {
            records: true,
            ..MadeFor::of(Chroma::own(self.extended()))
        };
        if *made_for == own {
            return self.commands_content(true).transpose();
        }
        if made_for.chroma.of_handles() && *made_for == MadeFor::of(made_for.chroma) {
            let kinds = made_for.chroma.kinds;
            match self.asked_content(kinds, true) {
                Ok(Some(compiled)) => return Some(Ok(compiled)),
                Ok(None) => {}
                Err(error) => return Some(Err(error)),
            }
        }
        let found = lock(&self.taken).find(|taken| taken == made_for);
        if let Some(compiled) = found {
            return Some(Ok(compiled));
        }
        let made = self.content(made_for, true).transpose()?;
        Some(made.map(|compiled| {
            let (compiled, _gone) = lock(&self.taken).keep(made_for.clone(), compiled);
            compiled
        }))
    }

    /// The state's first content for what its kernel reaches through a handle alone, made here for
    /// `kinds` where it has none, a dispatch's where `encode`, a caller that finds another thread
    /// making it waiting for that one; `None` where it is for others. The state keeps its source.
    ///
    /// Err: as [`variant`](Self::variant); the next caller then makes it again.
    fn asked_content(&self, kinds: Kinds, encode: bool) -> Result<Option<Arc<Compiled>>, Error> {
        let (held, compiled) = self.asked.ensure(|| {
            let made = self.content(&MadeFor::of(Chroma::handles(kinds)), encode)?;
            Ok::<_, Error>((kinds, made.expect("a state with its source")))
        })?;
        Ok((*held == kinds).then(|| Arc::clone(compiled)))
    }

    /// The content that what lives in the state's program now asks of its kernel, which reaches it
    /// through a handle, and what it is for: none where the state's own reads it.
    ///
    /// Err: as [`variant`](Self::variant).
    fn asked_now(&self) -> Result<Option<(Kinds, Arc<Compiled>)>, Error> {
        let interface = &self.compiled.whole.interface;
        let border =
            constexprs_read_a_border(self.core().translator.profile(), &interface.constexprs);
        let through = interface.through_handles().at_border(border);
        let reached = Kinds::reached(&self.program, through, false);
        let own = Chroma::own(self.extended());
        if self.source.is_none() || reached.reads_under(own.kinds, false) {
            return Ok(None);
        }
        let kinds = reached.extended(reached.maps() || self.extended());
        let made = match Chroma::handles(kinds) == Chroma::EXTENDED {
            true => self.extended_content(false)?,
            false => match self.asked_content(kinds, false)? {
                Some(compiled) => Some(compiled),
                None => self.content(&MadeFor::of(Chroma::handles(kinds)), false)?,
            },
        };
        Ok(made.map(|made| (kinds, made)))
    }

    /// What the content is for that a dispatch runs in place of the one for `wanted`, made for what
    /// the kernel reaches through a handle alone: one the state holds that reads the same textures as
    /// Metal does, if for others too. In place of the state's own, only while that one's main
    /// pipeline is not made, which the dispatch would else wait for.
    pub(crate) fn serving(&self, wanted: Chroma) -> Option<Chroma> {
        let asked = self.asked.get().map(|&(kinds, _)| Chroma::handles(kinds));
        let extended = (self.extended.get()).map(|_| Chroma::EXTENDED);
        if asked.is_none() && extended.is_none() {
            return None;
        }
        let own = wanted == Chroma::own(self.extended());
        if !(own || wanted.of_handles()) || own && self.compiled.is_finished() {
            return None;
        }
        (extended.into_iter().chain(asked)).find(|held| wanted.kinds.reads_under(held.kinds, true))
    }

    /// The state's content for commands of an indirect command buffer: its kernel, reading what a
    /// command states in its record. Made with the state, and here where that failed, counted as a
    /// dispatch's where `encode`. `None` for a kernel the consumer compiled.
    ///
    /// Err: as [`variant`](Self::variant); the next caller then makes it again.
    pub(crate) fn commands_content(&self, encode: bool) -> Result<Option<Arc<Compiled>>, Error> {
        let made_for = MadeFor {
            records: true,
            ..MadeFor::of(Chroma::own(self.extended()))
        };
        let make = || self.content(&made_for, encode);
        self.commands.ensure(make).cloned()
    }

    /// Whether the state's own content maps an extended-range texture's codes (`Kinds::maps`): it
    /// was made while such a texture lived, or the consumer compiled its kernel
    /// ([`Program::extended`]).
    pub(crate) fn extended(&self) -> bool {
        (self.source.as_ref()).is_none_or(|(_, key)| key.made_for.chroma.kinds.maps())
    }

    /// The state's content with that map, where its own has none: made here, a dispatch's where
    /// `encode`, where neither a dispatch nor a
    /// [`finish_pipeline`](ComputePipelineState::finish_pipeline) made it yet, a caller that finds
    /// another thread making it waiting for that one. The state holds it from then on. `None` for a
    /// kernel the consumer compiled.
    ///
    /// Err: as [`variant`](Self::variant); the next caller then makes it again.
    fn extended_content(&self, encode: bool) -> Result<Option<Arc<Compiled>>, Error> {
        let make = || self.content(&MadeFor::of(Chroma::EXTENDED), encode);
        self.extended.ensure(make).cloned()
    }

    /// The content of the state's kernel for `made_for` ([`variant`](Self::variant)): the one the
    /// device's map holds, else one made now and kept there, counted as a dispatch's where `encode`,
    /// and, where it holds the map of extended-range textures and the state's own does not, in
    /// [`Metrics::extended_contents`](crate::Metrics). `None` for a kernel the consumer compiled.
    fn content(&self, made_for: &MadeFor, encode: bool) -> Result<Option<Arc<Compiled>>, Error> {
        let (core, chroma) = (self.core(), made_for.chroma);
        let Some((descriptor, key)) = &self.source else {
            return Ok(None);
        };
        let key = KernelKey {
            made_for: made_for.clone(),
            ..key.clone()
        };
        if encode {
            core.counters.count(Metric::ContentLookupsAtEncode);
        }
        if let Some(compiled) = core.kernels.find(&key) {
            return Ok(Some(compiled));
        }
        let began = host_time();
        if chroma.four_two_two() {
            core.counters.count(Metric::ChromaContents);
        }
        if chroma.two_plane() {
            core.counters.count(Metric::TwoPlaneContents);
        }
        let made = Compiled::of(core, descriptor, made_for).and_then(|compiled| {
            match covers(&self.compiled.whole.interface, &compiled.whole.interface) {
                true => Ok(core.kernels.keep(key, Arc::new(compiled), &core.counters)),
                false => Err(gap(KernelInputKind::ConstexprSampler)),
            }
        });
        let took = host_time().saturating_sub(began);
        if encode {
            (core.counters).translation_at_encode(took);
        }
        if chroma.kinds.maps() && !self.extended() {
            core.counters.extended_content(took);
        }
        if made_for.rows {
            core.counters.rows_content(took);
        }
        made.map(Some)
    }
}

impl Compiled {
    /// The kernel's own threadgroup memory: Metal's `staticThreadgroupMemoryLength` of the
    /// content ([`ComputePipelineState::static_threadgroup_memory_length`]), which a refusal of
    /// its threadgroup memory names.
    pub(crate) fn static_length(&self) -> u32 {
        self.answers.static_threadgroup_memory_length
    }

    /// Makes the content's main pipelines on the calling thread where they are neither made nor
    /// being made ([`ComputePipelineState::finish_pipeline`]), each counted as made. Err: the
    /// first make's that failed, the call counted as failed.
    fn finish(&self) -> Result<(), Error> {
        let core = &self.core;
        for (kernel, variant) in self.ahead().filter(|(kernel, _)| !kernel.is_heavy()) {
            match kernel.make_ahead(core, variant, VariantStart::Finish) {
                Ok(Some(nanos)) => core.counters.finished(nanos),
                Ok(None) => {}
                Err(error) => {
                    core.counters.count(Metric::FailedFinishes);
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Whether its main pipelines, where it has them, are made.
    fn is_finished(&self) -> bool {
        if self.finished.load(Relaxed) {
            return true;
        }
        let made = (self.ahead()).all(|(kernel, variant)| kernel.is_made(&variant));
        if made {
            self.finished.store(true, Relaxed);
        }
        made
    }

    /// The content's variant whose module `module` is, where it is lowered: none for its own.
    pub(crate) fn variant(&self, module: Module) -> Option<&Lowered> {
        let (lazy, _) = self.later.as_ref()?.of(module)?;
        lazy.get()
    }

    /// The content's functions, how its kernel uses its buffers, and the last driver calls that
    /// made pipelines of each of its modules, for a loss ([`crate::HeldPipeline`]).
    pub(crate) fn held(&self) -> Held {
        let whole = &self.whole.origin;
        let later = self.variants_made().map(|(kernel, _)| &kernel.origin);
        let creations = std::iter::once(whole).chain(later);
        (
            whole.functions,
            self.whole.uses,
            creations.flat_map(Origin::creations).collect(),
        )
    }

    /// The modules of the variants lowered so far, each with the translator's notes of it.
    pub(crate) fn variants_made(&self) -> impl Iterator<Item = (&Kernel, &[PrecisionNote])> {
        [Module::Partial, Module::Emulated, Module::EmulatedPartial]
            .into_iter()
            .filter_map(move |module| match self.variant(module)? {
                Lowered::Made(kernel, notes) => Some((&**kernel, &notes[..])),
                Lowered::Refused(_) | Lowered::Translation(_) | Lowered::Unsupplied(_) => None,
            })
    }

    /// Lowers the content's variant whose module `module` is, where no caller lowered it before
    /// and `need` lowers one: once, a caller that finds another thread making it waiting for that
    /// one. A dispatch's is counted ([`Metrics::translations_at_encode`](crate::Metrics)). Its
    /// lowering is the translator's bounded one, as at a state's make, kept in the cache directory
    /// as every lowering is.
    ///
    /// Err: a passing error ([`passes`]) of the lowering, of which nothing is kept: the next need
    /// makes it again. Any other is the variant's ([`Lowered`]).
    fn lower(&self, module: Module, need: Need<'_>) -> Result<(), Error> {
        let (descriptor, dispatch) = match need {
            Need::Key => return Ok(()),
            Need::Prepare(descriptor) => (descriptor, false),
            Need::Dispatch(descriptor) => (descriptor, true),
        };
        let Some((later, descriptor)) = self.later.as_ref().zip(descriptor) else {
            return Ok(());
        };
        let (Some((lazy, variant)), StageSource::Function(function)) =
            (later.of(module), &descriptor.kernel)
        else {
            return Ok(());
        };
        let lowered = lazy.ensure(|| {
            let core = &self.core;
            let began = host_time();
            let inputs = later.plain.kernel_variant(variant);
            let lowered = lower_variant(core, descriptor, function, &inputs, &self.whole.interface);
            if dispatch {
                (core.counters).translation_at_encode(host_time().saturating_sub(began));
            }
            match lowered {
                Lowered::Translation(error) if passes(&error) => Err(Error::translation(error)),
                lowered => Ok(lowered),
            }
        });
        lowered.map(drop)
    }

    /// The kernel of the content's variant whose module `module` is, lowered now where it is not
    /// yet ([`Compiled::lower`]). `None` for a key's reader alone ([`Need::Key`]), of a variant
    /// not lowered yet.
    ///
    /// Err: `refused` of why where the content has no such variant (as the translator's other
    /// refusals), the state that needs it has no function to lower it from, or the translator
    /// refused it ([`Lowered::Refused`]); [`Error::Translation`] where its lowering or compile
    /// failed otherwise; [`Gap::KernelInput`] where it reads what the encoder does not supply.
    pub(crate) fn variant_kernel(
        &self,
        module: Module,
        need: Need<'_>,
        refused: impl FnOnce(VariantRefusal) -> Error,
    ) -> Result<Option<&Kernel>, Error> {
        self.lower(module, need)?;
        match self.variant(module) {
            Some(lowered) => lowered.kernel(refused).map(Some),
            None if matches!(need, Need::Key) && self.later.is_some() => Ok(None),
            None => Err(refused(VariantRefusal::Translator)),
        }
    }

    /// The kernel whose module a dispatch of `module` runs, where the content has it made: the
    /// content's own for its whole module and its tiles, else its variant's.
    fn kernel_of(&self, module: Module) -> Option<&Kernel> {
        if matches!(module, Module::Whole | Module::Tiles) {
            return Some(&self.whole);
        }
        match self.variant(module)? {
            Lowered::Made(kernel, _) => Some(&**kernel),
            Lowered::Refused(_) | Lowered::Translation(_) | Lowered::Unsupplied(_) => None,
        }
    }

    /// The content's main pipelines' kernels and keys, where it has them ([`Compiled::main`],
    /// [`Compiled::ragged`]).
    fn ahead(&self) -> impl Iterator<Item = (&Kernel, DispatchVariant)> {
        [self.main, self.ragged]
            .into_iter()
            .flatten()
            .filter_map(|variant| Some((self.kernel_of(variant.module)?, variant)))
    }

    /// Where a first use of `variant` waits ([`FirstUse`]): a main pipeline's
    /// ([`FirstUse::Unfinished`]), or a variant's no state of the content has run.
    pub(crate) fn first_use(&self, variant: DispatchVariant) -> FirstUse {
        match self.main == Some(variant) || self.ragged == Some(variant) {
            true => FirstUse::Unfinished,
            false => FirstUse::Variant,
        }
    }

    /// The key of the dispatches that run `module` at workgroup size `local` with threadgroup
    /// memory `lengths`, their threadgroups counted by the GPU alone where `counted`: its
    /// [`DispatchVariant`]. An observing kernel's ragged grids have one
    /// module there, [`Module::Partial`], whether the size runs that variant or it on emulated
    /// SIMD groups: the size decides which, so no two pipelines share a key, and a key read before
    /// the variant is lowered, which alone says which sizes it runs, is the key read after.
    pub(crate) fn dispatch_key(
        &self,
        module: Module,
        local: [u32; 3],
        lengths: Lengths,
        counted: bool,
    ) -> DispatchVariant {
        DispatchVariant {
            content: self.id,
            module: module.keyed(),
            local,
            lengths,
            counted,
        }
    }

    /// What a dispatch of `dispatch` at threadgroup size `size`, with the encoder's threadgroup
    /// memory lengths and imageblock size `set`, runs, decided as the dispatch decides it: its
    /// kernel, its module, its workgroup size, its kernel's threadgroup memory lengths and
    /// imageblock size, and whether it runs in rounds ([`Constant::CountedGroups`]). None where the
    /// dispatch refuses its threadgroup size, its variant or its threadgroup memory, where the
    /// encoder refuses the imageblock size of a kernel that reaches one, or where it records
    /// nothing (a grid with no threads, a kernel that writes no memory).
    fn dispatched(
        &self,
        dispatch: Dispatch,
        size: [u32; 3],
        set: Sizes<'_>,
        need: Need<'_>,
    ) -> Option<(&Kernel, Module, [u32; 3], Lengths, bool)> {
        let interface = &self.whole.interface;
        if size_checked(interface, size).is_err() || !interface.has_effects {
            return None;
        }
        if interface.imageblock.is_some() && imageblock_checked(set.imageblock).is_err() {
            return None;
        }
        let direct = dispatch.direct(size);
        if direct.is_some_and(|direct| direct.groups.contains(&0)) {
            return None;
        }
        let max = self.core.limits.max_shared_memory;
        let (choice, module, kernel) = decide(self, direct, size, need).ok()?;
        let lengths =
            threadgroup_memory(kernel, set, choice.local, (self.static_length(), max)).ok()?;
        let counted = kernel.interface.private_arena.is_some() && direct.is_none();
        Some((kernel, module, choice.local, lengths, counted))
    }
}

impl Lowered {
    /// Releases the module, where there is one.
    fn release(&mut self, core: &Core) {
        if let Lowered::Made(kernel, _) = self {
            kernel.release(core);
        }
    }

    /// The module, or the error a need of the variant reports: `refused` of why for the
    /// translator's refusal alone, so no other failure reads as the variant's gap.
    pub(crate) fn kernel(
        &self,
        refused: impl FnOnce(VariantRefusal) -> Error,
    ) -> Result<&Kernel, Error> {
        match self {
            Lowered::Made(kernel, _) => Ok(&**kernel),
            &Lowered::Refused(why) => Err(refused(why)),
            Lowered::Translation(error) => Err(Error::translation(error.clone())),
            &Lowered::Unsupplied(kind) => Err(gap(kind)),
        }
    }
}

impl Kernel {
    /// The translator's `pipeline` as a module of the device, with its interface: its words,
    /// kept for each make's own shader module, of a state of `descriptor`, its make begun at
    /// `began`. Err: what the kernel reads that the compute
    /// encoder does not supply.
    fn new(
        core: &Core,
        pipeline: ComputePipeline,
        (descriptor, began): (&ComputePipelineDescriptor, u64),
    ) -> Result<Kernel, KernelInputKind> {
        let window = core.translator.profile().push_window();
        let required = descriptor.required_threads_per_threadgroup;
        let interface = interface(&pipeline, required, window)?;
        // Set 2 is in a pipeline's layout only on a device that holds its layout, whose profile
        // makes such a texture.
        if interface.planes && core.planes_layout.is_none() {
            return Err(KernelInputKind::DescriptorSet);
        }
        let uses = HeldKernel {
            buffers: pipeline.buffers,
            bound: !interface.views.is_empty(),
        };
        let stage = pipeline.stage;
        let heavy = Heavy::of(&stage);
        let code = match heavy {
            Some(heavy) => Code::Heavy(heavy),
            None => Code::Module(stage.spirv),
        };
        Ok(Kernel {
            code,
            entry: stage.entry_point,
            interface,
            origin: Origin::kernel(&descriptor.kernel, began),
            uses: Some(uses),
            variants: Variants::default(),
        })
    }

    /// Whether the kernel is past the stage bound: each of its `VkPipeline`s is made from its
    /// helper's cache data alone ([`Code::Heavy`]).
    fn is_heavy(&self) -> bool {
        matches!(self.code, Code::Heavy(_))
    }

    /// The `VkPipeline` of `variant`, made now where it is not yet: the calling thread waits for
    /// it, a first-use wait at `site` ([`Compiled::first_use`]), so what is recorded never
    /// depends on when a compile finishes. Where another thread is making it, the call waits for
    /// that make, also a first-use wait counted in that make's [`VariantMake::waits`], and makes
    /// it itself where that one failed. One of the kernel's first [`VARIANT_CELLS`] variants is
    /// found with no lock and no hold; one past them `hold` takes for the dispatch's command
    /// buffer, under the kernel's lock. With it the variant's words twin, made in the same make.
    pub(crate) fn pipeline(
        &self,
        core: &Core,
        variant: DispatchVariant,
        site: impl Fn() -> FirstUse,
        mut hold: impl FnMut(&Arc<Listed>),
    ) -> Result<Twins, Error> {
        let variants = &self.variants;
        let key = &variant;
        if let Ok(pipeline) = variants.in_cells(key) {
            return Ok(pipeline);
        }
        crate::submit::hand_over();
        let began = host_time();
        let waited = |core: &Core| {
            let ended = host_time();
            (core.counters).first_use_wait(site(), ended.saturating_sub(began));
            (core.counters).pipeline_waited(&self.origin, began, ended);
        };
        let mut more = lock(&variants.more);
        let mut waits = false;
        loop {
            if let Some(pipeline) = variants.dispatched(&mut more, key, &mut hold) {
                if waits {
                    waited(core);
                }
                return Ok(pipeline);
            }
            let Some(at) = more.pending(key) else {
                break;
            };
            if !waits {
                let making = &mut more.pending[at];
                making.waits = making.waits.saturating_add(1);
                making.first_wait = match making.first_wait {
                    0 => began,
                    first => first.min(began),
                };
            }
            waits = true;
            more = (variants.ended.wait(more)).unwrap_or_else(PoisonError::into_inner);
        }
        let start = VariantStart::FirstUse;
        let pipeline = self.make_pending(core, more, variant, start, Some(began), &mut hold)?;
        waited(core);
        Ok(pipeline)
    }

    /// [`pipeline`](Self::pipeline) of the variant of `content` that runs `module` at workgroup size
    /// `local`, in rounds where `counted`, for a kernel that takes no threadgroup memory argument
    /// and no imageblock, whose variants differ in nothing else: where one of its cells holds it
    /// and its threadgroup takes at most `max` bytes of memory. `None` elsewhere: its whole key
    /// looks it up.
    #[inline]
    pub(crate) fn bare_in_cells(
        &self,
        (content, module, local, counted): (u64, Module, [u32; 3], bool),
        max: u32,
    ) -> Option<Twins> {
        let interface = &self.interface;
        let bare = interface.threadgroups.is_empty() && interface.imageblock.is_none();
        if !bare || interface.memory.bytes(&[], 0, total_count(local)) > u64::from(max) {
            return None;
        }
        (self.variants.cells.iter())
            .map_while(OnceLock::get)
            .find(|(key, _)| {
                (key.content, key.module, key.local, key.counted)
                    == (content, module, local, counted)
            })
            .map(|&(_, pipeline)| pipeline)
    }

    /// Whether the variant `key` is made: read from its cell with no lock, and past the cells under
    /// the list's lock, which no make holds while it compiles. False for a make that ends after
    /// the read.
    fn is_made(&self, key: &DispatchVariant) -> bool {
        let variants = &self.variants;
        match variants.in_cells(key) {
            Ok(_) => true,
            Err(false) => false,
            Err(true) => variants.made(&lock(&variants.more), key).is_some(),
        }
    }

    /// A make of `variant` ahead of its dispatches, started by `start`: none where it is made or a
    /// thread is making it; else made on the calling thread, and its nanoseconds where it was
    /// made, or the make's error. Past the stage bound a thread making it is waited for, as that
    /// make compiles nothing, and one that failed is made again here: the caller answers its
    /// refusal too.
    pub(crate) fn make_ahead(
        &self,
        core: &Core,
        variant: DispatchVariant,
        start: VariantStart,
    ) -> Result<Option<u64>, Error> {
        let variants = &self.variants;
        let key = &variant;
        if variants.in_cells(key).is_ok() {
            return Ok(None);
        }
        let mut more = lock(&variants.more);
        loop {
            if variants.made(&more, key).is_some() {
                return Ok(None);
            }
            match more.pending(key) {
                None => break,
                Some(_) if !self.is_heavy() => return Ok(None),
                Some(_) => {
                    more = (variants.ended.wait(more)).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
        let began = host_time();
        self.make_pending(core, more, variant, start, None, &mut |_: &Arc<Listed>| {})?;
        Ok(Some(host_time().saturating_sub(began)))
    }

    /// Makes `variant`, which `more`, the lock held, shows neither made nor pending, started by
    /// `start`: entered as pending, with the first-use wait that began at `wait` where a dispatch
    /// makes it, made with the lock released, kept, held by `hold` where it is listed, and kept in
    /// the device's counters ([`Counters::variant_makes`](crate::Counters::variant_makes)).
    fn make_pending(
        &self,
        core: &Core,
        mut more: MutexGuard<'_, More>,
        variant: DispatchVariant,
        start: VariantStart,
        wait: Option<u64>,
        hold: &mut impl FnMut(&Arc<Listed>),
    ) -> Result<Twins, Error> {
        more.pending.push(Making {
            variant,
            waits: u32::from(wait.is_some()),
            first_wait: wait.unwrap_or(0),
        });
        drop(more);
        let mut pending = Pending {
            variants: &self.variants,
            core,
            variant,
            start,
            began: host_time(),
            made: None,
            hold,
        };
        let plain = self.make(core, &variant, false)?;
        // The words twin, in the same make: a dispatch that binds a texture buffer held as words
        // makes no pipeline its plain twin would not. Past the stage bound one fill gives both
        // (`crate::stage`).
        let words = match self.interface.words {
            Some(_) => {
                let began = host_time();
                match self.make(core, &variant, true) {
                    Ok(words) => {
                        core.counters
                            .word_pipeline(host_time().saturating_sub(began));
                        words
                    }
                    Err(error) => {
                        core.reaper.give(Job::Free(Free::Pipeline(plain)));
                        return Err(error);
                    }
                }
            }
            None => vk::Pipeline::null(),
        };
        let pipeline = Twins { plain, words };
        pending.made = Some(pipeline);
        Ok(pipeline)
    }

    /// Whether a dispatch runs the words twin, and why, `held` answering whether a texture slot holds a
    /// texture buffer held as words: where the kernel declares `SpecKey::TexelBufferWords`
    /// ([`Interface::words`]), such a texture at a texture buffer slot it declares, or, where it
    /// reaches a texture buffer through a handle, a live texture buffer held as words in
    /// `program` ([`Lives::WordBuffer`]) or a heap the
    /// encoder declared (`heaps`): the handle is read as the dispatch runs, and may name one made in
    /// the heap's memory after the dispatch was encoded. A texture `use_resource` declares lives
    /// already, and the gauge counts it.
    pub(crate) fn binds_words(
        &self,
        program: &Program,
        heaps: bool,
        held: impl Fn(u32) -> bool,
    ) -> WordsRun {
        let Some(reach) = &self.interface.words else {
            return WordsRun::Plain;
        };
        let bound = reach.slots.iter().any(|&slot| held(slot));
        WordsRun::of(program, bound, reach.handles, heaps)
    }

    /// The ids of the kernel's specialization constants and their values for `variant`, 4 bytes
    /// each, in order: its words twin's where `words`.
    fn specialization(&self, variant: &DispatchVariant, words: bool) -> (Vec<u32>, Vec<u8>) {
        let constants = &self.interface.constants;
        let ids: Vec<u32> = constants.iter().map(|&(id, _)| id).collect();
        let threadgroup = threadgroup_constants(variant.local);
        let values: Vec<u8> = constants
            .iter()
            .map(|&(_, set)| match set {
                // Each value is a size of the threadgroup's, a count of its threads or 0 or 1.
                Constant::Threadgroup(key) => (threadgroup.iter())
                    .find(|&&(k, _)| k == key)
                    .map_or(0, |&(_, value)| u32::try_from(value).unwrap_or(u32::MAX)),
                Constant::ThreadgroupLength(at) => variant.lengths.as_slice()[at],
                Constant::Imageblock(axis) => variant.lengths.imageblock[axis],
                Constant::MultiRegion => u32::from(variant.module == Module::Tiles),
                Constant::TexelWords => u32::from(words),
                Constant::TextureRows => 1,
                Constant::CountedGroups => u32::from(variant.counted),
            })
            .flat_map(u32::to_ne_bytes)
            .collect();
        (ids, values)
    }

    /// What the create of a `VkPipeline` specialized by `ids` and `data` gives its stage.
    fn create<'a>(&'a self, ids: &'a [u32], data: &'a [u8]) -> Create<'a> {
        Create {
            entry: self.entry,
            flags: self.interface.stage_flags,
            subgroup: self.interface.required_subgroup_size,
            planes: self.interface.planes,
            size: Size::of(self.interface.views.len()),
            ids,
            data,
        }
    }

    /// For the device tests: the bytes of the module the kernel keeps.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn module_bytes(&self) -> u64 {
        size_of_val(self.code.words()) as u64
    }

    /// For the device tests: the words a create of `variant` makes its shader module of.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn driver_words(&self, variant: &DispatchVariant) -> Result<Vec<u32>, Error> {
        let (ids, data) = self.specialization(variant, false);
        self.create(&ids, &data).specialize(self.code.words())
    }

    /// The key of the `VkPipeline` of the kernel's `words` in the device's pipeline cache: every
    /// state its create names beside them, but for the robustness, which is the device's.
    fn key(&self, words: &[u32]) -> Option<Key> {
        let interface = &self.interface;
        let size = interface.required_subgroup_size.unwrap_or(0);
        let states = u64::from(interface.stage_flags.as_raw()) << 32 | u64::from(size);
        let layout = Size::of(interface.views.len()).word(interface.planes);
        Some(Key::of(words).and(states).and(u64::from(layout)))
    }

    /// The `VkPipeline` of `variant`, its words twin's where `twin`.
    fn make(
        &self,
        core: &Core,
        variant: &DispatchVariant,
        twin: bool,
    ) -> Result<vk::Pipeline, Error> {
        let (ids, data) = self.specialization(variant, twin);
        let stage = self.create(&ids, &data);
        let words = stage.specialize(self.code.words())?;
        // The translator pins a size only for a stage the device lists in
        // `requiredSubgroupSizeStages`, and the encoder dispatches such a kernel only in whole
        // subgroups of it, so its full-subgroups flag holds.
        let mut required = self.interface.required_subgroup_size.map(|size| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(size)
        });
        // The pipeline's one create, of `module` through `cache` with `flags`, chaining
        // `feedback` (`timed_creation`). The module holds the variant's values as literals
        // (`Create::specialize`), so the create names no specialization.
        let mut create =
            |module: vk::ShaderModule,
             cache: vk::PipelineCache,
             flags: vk::PipelineCreateFlags,
             feedback: &mut vk::PipelineCreationFeedbackCreateInfo<'_>| {
                let mut stage = vk::PipelineShaderStageCreateInfo::default()
                    .flags(self.interface.stage_flags)
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(self.entry);
                if let Some(required) = &mut required {
                    stage = stage.push_next(required);
                }
                let mut info = vk::ComputePipelineCreateInfo::default()
                    .flags(flags)
                    .stage(stage)
                    .layout(core.kernel_layout(
                        Size::of(self.interface.views.len()),
                        self.interface.planes,
                    ));
                let mut robustness = kernel_robustness(core);
                if let Some(robustness) = &mut robustness {
                    info = info.push_next(robustness);
                }
                let info = info.push_next(feedback);
                // SAFETY: the module, the layout and the cache are the device's; the robustness is
                // the `pipelineRobustness` feature's, which device creation enabled where the
                // profile binds a kernel's buffers; the feedback is Vulkan 1.3's.
                unsafe { core.device.create_compute_pipelines(cache, &[info], None) }
            };
        match &self.code {
            Code::Module(_) => {
                let info = vk::ShaderModuleCreateInfo::default().code(&words);
                // SAFETY: the words are the translator's SPIR-V with its specialization constants
                // fixed, for the features device creation enabled.
                let module = unsafe { core.device.create_shader_module(&info, None) }
                    .map_err(Error::vulkan("vkCreateShaderModule"))?;
                let call = "vkCreateComputePipelines";
                let key = self.key(&words);
                let made = made_through_cache(core, &self.origin, key, call, |cache, feedback| {
                    create(module, cache, vk::PipelineCreateFlags::empty(), feedback)
                });
                // SAFETY: the module is the device's, and the create that used it has returned; a
                // module may be destroyed while pipelines made of it are in use.
                unsafe { core.device.destroy_shader_module(module, None) };
                made
            }
            Code::Heavy(heavy) => {
                // The cache is made of the pipeline's entry alone, and the module of the
                // kernel's words for this create alone.
                let of = (&stage, &self.origin);
                // The other pipeline of the variant's make, where the module has a words twin.
                let (ids, data) = self.specialization(variant, !twin);
                let other = self.create(&ids, &data);
                let pair = self.interface.words.as_ref().map(|_| match twin {
                    false => [&stage, &other],
                    true => [&other, &stage],
                });
                crate::stage::made(core, heavy, of, pair, words, |cache, module, feedback| {
                    let flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
                    create(module, cache, flags, feedback)
                })
            }
        }
    }

    /// Gives its `VkPipeline`s to the reaper, and its constant data's memory back.
    fn release(&mut self, core: &Core) {
        for pipeline in self.variants.drain() {
            give_back(core, pipeline);
        }
        if let Some(constants) = &mut self.interface.constant_data {
            constants.release(core);
        }
    }
}

impl Drop for PipelineInner {
    fn drop(&mut self) {
        self.numbered.release(&self.compiled.core);
    }
}

impl Drop for Compiled {
    fn drop(&mut self) {
        // No state holds it, so no command buffer that used it is left: each kept its state until
        // it retired.
        self.core.counters.fall(Gauge::Kernels);
        self.whole.release(&self.core);
        let Some(later) = &mut self.later else {
            return;
        };
        for lazy in [
            &mut later.partial,
            &mut later.emulated,
            &mut later.emulated_partial,
        ] {
            if let Some(lowered) = lazy.get_mut() {
                lowered.release(&self.core);
            }
        }
    }
}

impl crate::kept::Uncount for ComputePipelineState {
    unsafe fn uncounted(&self) -> std::mem::ManuallyDrop<ComputePipelineState> {
        // SAFETY: the caller keeps the state alive past the copy's last use.
        let inner = unsafe { crate::kept::Uncount::uncounted(&self.inner) };
        std::mem::ManuallyDrop::new(ComputePipelineState {
            inner: std::mem::ManuallyDrop::into_inner(inner),
        })
    }
}

impl crate::kept::Handle for ComputePipelineState {
    /// The state itself: it holds no handle of the device.
    type Kept = ComputePipelineState;

    fn object(&self) -> &ComputePipelineState {
        self
    }

    fn address_of(object: &ComputePipelineState) -> usize {
        Arc::as_ptr(&object.inner) as *const () as usize
    }

    fn kept_by(object: &ComputePipelineState) -> Option<&crate::kept::KeptBy> {
        Some(&object.inner.kept_by)
    }
}

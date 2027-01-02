//! Compute command encoders: their binding state, their dispatches, and where barriers go.

use crate::alias::{Placement, Touch};
use crate::arena;
use crate::away::{self, Away};
use crate::bound::{null, Descriptor, Likeness, Size};
use crate::buffer::{Buffer, BufferInner, BufferObject};
use crate::command::{Again, Building, CommandBuffer, Owed};
use crate::command_dispatch::{self, CommandRun};
use crate::constants::Constants;
use crate::counters::{Gauge, Metric};
use crate::declared::{self, declared_through, Declared, DeclaredResources};
use crate::device::Core;
use crate::error::{
    ChromaPairsGap, Error, Gap, Limit, PartialThreadgroupsSite, Refusal, TwoPlaneGap,
};
use crate::fence::Fence;
use crate::floor;
use crate::function_table::VisibleFunctionTable;
use crate::hazard::{Access, Dependency, Hazards, Marked, OVER};
use crate::index_tables::{self, IndexTables};
use crate::indirect::IndirectCommandBuffer;
use crate::indirect::UNCHECKED_BOUNDS;
use crate::kept::{Handle, Lent, Loan, Uncounted};
use crate::kernel_map::{codes_live, Aliases, Chroma, Kinds, MadeFor, SlotForm};
use crate::memory::BlockId;
use crate::over::{self, Reached, Sides, Span, Through};
use crate::past::{Past, Slots, KERNEL_BUFFER_SLOTS};
use crate::pipeline::{
    address_word, Compiled, ComputePipelineState, Field, FieldValue, Form, Interface, Kernel, Need,
    Place, SlotUse, VariantRefusal, WordsRun, PUSH_STAGES, SQUARE,
};
use crate::program::Program;
use crate::record::Reach;
use crate::render::TABLES;
use crate::ring::CHUNK;
use crate::sampler::SamplerState;
use crate::tables::{Bound, Tables};
use crate::texture::{live_padded_plane, LevelViews, Region, Texture, TextureInner, TextureObject};
use ash::vk;
use metal2vulkan::device::DeviceProfile;
use metal2vulkan::metal::TextureUsage;
use metal2vulkan::pipeline::{
    grid_tile, nonuniform_region_bytes, region_bytes, total_count, Stage, XrSrgbState,
    DEEP_THREADGROUP, GRID_TILE_THREADS,
};
use std::ops::BitOr;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// Metal's count of buffer argument table entries per stage.
pub(crate) const BUFFER_SLOTS: u32 = 31;
/// Metal's count of texture argument table entries per stage.
pub(crate) const TEXTURE_SLOTS: u32 = 128;
/// Metal's count of sampler argument table entries per stage.
pub(crate) const SAMPLER_SLOTS: u32 = 16;

/// `MTLDispatchType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchType {
    /// `MTLDispatchTypeSerial`: each dispatch runs after the ones before it that it depends on;
    /// the runtime places a barrier at each hazard.
    Serial,
    /// `MTLDispatchTypeConcurrent`: dispatches may run at once; barriers go only where
    /// [`ComputeCommandEncoder::memory_barrier`] asks for one.
    Concurrent,
}

/// `MTLResourceUsage`: an option set of [`READ`](Self::READ), [`WRITE`](Self::WRITE) and
/// [`SAMPLE`](Self::SAMPLE), combined with `|`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceUsage(u32);

impl ResourceUsage {
    /// `MTLResourceUsageRead`.
    pub const READ: ResourceUsage = ResourceUsage(1);
    /// `MTLResourceUsageWrite`.
    pub const WRITE: ResourceUsage = ResourceUsage(2);
    /// `MTLResourceUsageSample`: a read, for hazards.
    pub const SAMPLE: ResourceUsage = ResourceUsage(4);

    /// The access the usage declares, or None for no usage.
    pub(crate) fn access(self) -> Option<Access> {
        let reads = self.0 & (Self::READ.0 | Self::SAMPLE.0) != 0;
        let writes = self.0 & Self::WRITE.0 != 0;
        match (reads, writes) {
            (true, true) => Some(Access::ReadWrite),
            (false, true) => Some(Access::Write),
            (true, false) => Some(Access::Read),
            (false, false) => None,
        }
    }
}

impl BitOr for ResourceUsage {
    type Output = ResourceUsage;

    fn bitor(self, other: ResourceUsage) -> ResourceUsage {
        ResourceUsage(self.0 | other.0)
    }
}

/// `MTLResource`, for [`ComputeCommandEncoder::use_resource`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub enum Resource<'a> {
    /// An `MTLBuffer`.
    Buffer(&'a Buffer),
    /// An `MTLTexture`.
    Texture(&'a Texture),
    /// An `MTLIndirectCommandBuffer`: its records, which a function reaches through its
    /// `gpuResourceID` ([`IndirectCommandBuffer::gpu_resource_id`]).
    IndirectCommandBuffer(&'a IndirectCommandBuffer),
}

/// The stride a slot keeps of an `attributeStride` argument: its low 32 bits, as Metal's fetch
/// reads it, so `MTLAttributeStrideStatic` (`u64::MAX`) is `2^32 - 1`.
pub(crate) fn attribute_stride(stride: u64) -> u32 {
    stride as u32
}

/// [`Refusal::TextureUsageAtSlot`] where `texture` is bound at texture slot `index`, which a
/// function of `stage` uses, and lacks the usage `asked` that the function's access there asks
/// (`crate::pipeline::slot_usage`), a read of a render target it has an element for aside
/// (`TextureObject::uses`). A dispatch and a draw
/// check each texture their functions' slots reach before they record anything.
pub(crate) fn check_usage(
    stage: Stage,
    index: u32,
    asked: TextureUsage,
    texture: &Arc<TextureInner>,
) -> Result<(), Error> {
    match texture.uses().contains(asked) {
        true => Ok(()),
        false => Err(usage_refused(stage, index, texture)),
    }
}

/// [`Refusal::TextureUsageAtSlot`] of `texture`, bound at texture slot `index` of `stage`.
pub(crate) fn usage_refused(stage: Stage, index: u32, texture: &Arc<TextureInner>) -> Error {
    Error::Refused(Refusal::TextureUsageAtSlot {
        stage,
        index,
        usage: texture.metal_usage(),
    })
}

/// [`Gap::SwizzledReadWrite`] where `texture`, bound at texture slot `slot`, which a function that
/// is not lowered for it reads as storage, is swizzled.
pub(crate) fn check_read_write(slot: u32, texture: &Arc<TextureInner>) -> Result<(), Error> {
    match texture.storage_swizzle() {
        None => Ok(()),
        Some(_) => Err(Error::Unsupported(Gap::SwizzledReadWrite { slot })),
    }
}

/// [`Gap::StorageElement`] where `texture`, bound at texture slot `slot`, which a function reads as
/// storage, is held as the two planes a slot's write alone reaches
/// (`TextureInner::stored_plane`).
pub(crate) fn check_read_planes(slot: u32, texture: &Arc<TextureInner>) -> Result<(), Error> {
    match texture.stored_plane().and(texture.storage_gap(false, true)) {
        None => Ok(()),
        Some(gap) => Err(gap.refused(Some(slot))),
    }
}

/// [`Gap::BicubicTexels`] where `texture`, bound at texture slot `slot`, which a function samples
/// bicubically, is of a format the filter's treatment is not known for.
pub(crate) fn check_bicubic(slot: u32, texture: &Arc<TextureInner>) -> Result<(), Error> {
    match texture.bicubic_texels() {
        Some(_) => Ok(()),
        None => Err(Error::Unsupported(Gap::BicubicTexels {
            slot,
            pixel_format: texture.descriptor().pixel_format,
        })),
    }
}

/// [`Refusal::BufferOffsetAlignment`] where `buffer`, bound at `offset` to buffer argument
/// `slot`, is at an address (its `gpuAddress` plus the offset) that is not a multiple of the
/// alignment the module takes the argument to have, `mask + 1` (`FieldValue::BufferAddress`'s
/// mask). A dispatch and a draw check each buffer their functions reach before they record
/// anything.
pub(crate) fn check_alignment(
    slot: u32,
    mask: u64,
    buffer: &Arc<BufferInner>,
    offset: u64,
) -> Result<(), Error> {
    if buffer.gpu_address().wrapping_add(offset) & mask != 0 {
        return Err(Error::Refused(Refusal::BufferOffsetAlignment {
            index: slot,
            offset,
            alignment: mask + 1,
        }));
    }
    Ok(())
}

/// The grid of a dispatch.
#[derive(Clone, Copy)]
pub(crate) enum Grid<'a> {
    /// A direct dispatch's grid ([`Direct`]).
    Direct(Direct),
    /// The arguments' buffer and offset.
    Indirect(&'a Buffer, u64),
    /// Commands of an indirect command buffer, each of its record's grid
    /// (`crate::command_dispatch`).
    Commands(&'a CommandRun<'a>),
}

/// The grid of a compute dispatch as Metal's dispatch call takes it, for
/// [`ComputePipelineState::prepare_dispatch`], which decides what the dispatch runs as the
/// dispatch itself does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// `dispatchThreads:threadsPerThreadgroup:`'s threads per grid
    /// ([`ComputeCommandEncoder::dispatch_threads`]).
    Threads([u32; 3]),
    /// `dispatchThreadgroups:threadsPerThreadgroup:`'s threadgroups per grid
    /// ([`ComputeCommandEncoder::dispatch_threadgroups`]).
    Threadgroups([u32; 3]),
    /// `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`,
    /// whose grid the GPU reads
    /// ([`ComputeCommandEncoder::dispatch_threadgroups_with_indirect_buffer`]).
    Indirect,
}

impl Dispatch {
    /// The direct grid of this dispatch at threadgroup size `size`, as its encoder call forms it;
    /// none for an indirect one.
    pub(crate) fn direct(self, size: [u32; 3]) -> Option<Direct> {
        match self {
            Dispatch::Threadgroups(groups) => Some(Direct::of_threadgroups(groups, size)),
            Dispatch::Threads(threads) => Some(Direct::of_threads(threads, size)),
            Dispatch::Indirect => None,
        }
    }

    /// No Metal counterpart: whether this dispatch at threadgroup size `threads_per_threadgroup`
    /// ends in a partial threadgroup along some axis, as its encoder call forms its grid and
    /// [`ComputePipelineState::prepare_dispatch`] decides it: a `dispatchThreads` grid whose
    /// threads along an axis are not a multiple of the threadgroup's, which Metal runs with
    /// partial threadgroups at the grid's edge. A kernel that observes its threadgroup partition
    /// runs such a grid on its partial-threadgroups variant, and every other grid on its whole
    /// module. A threadgroup dispatch, and an indirect one, never ends in one.
    pub fn partial_threadgroups(self, threads_per_threadgroup: [u32; 3]) -> bool {
        self.direct(threads_per_threadgroup)
            .is_some_and(|direct| direct.ragged)
    }
}

impl Direct {
    /// `dispatchThreadgroups:`'s grid of `groups` at threadgroup size `size`: its threads, each
    /// axis's product saturating, and no partial threadgroup.
    pub(crate) fn of_threadgroups(groups: [u32; 3], size: [u32; 3]) -> Direct {
        Direct {
            groups,
            threads: std::array::from_fn(|axis| groups[axis].saturating_mul(size[axis])),
            ragged: false,
        }
    }

    /// `dispatchThreads:`'s grid of `threads` at threadgroup size `size`: the threadgroups they
    /// fill, and whether the last along some axis is partial.
    pub(crate) fn of_threads(threads: [u32; 3], size: [u32; 3]) -> Direct {
        // The whole threadgroups along each axis, and the threads left past them.
        let over: [_; 3] = std::array::from_fn(|axis| {
            let size = size[axis].max(1);
            (threads[axis] / size, threads[axis] % size)
        });
        Direct {
            groups: std::array::from_fn(|axis| over[axis].0 + u32::from(over[axis].1 != 0)),
            threads,
            ragged: over.iter().any(|&(_, left)| left != 0),
        }
    }
}

/// What one `vkCmdDispatch*` launches.
pub(crate) enum Launch {
    /// Workgroups.
    Direct([u32; 3]),
    /// The arguments' buffer and offset.
    Indirect(vk::Buffer, u64),
}

/// What an execution takes of the encoder that leaves it for the commit (`crate::deferred`,
/// [`ComputeCommandEncoder::left`]).
pub(crate) struct Left {
    /// The pipeline state, for commands that inherit it.
    pub(crate) state: Option<ComputePipelineState>,
    /// What it bound, for commands that inherit it: borrowed from what the command buffer keeps.
    bound: Option<Box<Bindings>>,
    /// A heap was declared.
    heaps: bool,
    /// What it takes of the declarations.
    declared: DeclaredResources,
}

/// `MTLComputeCommandEncoder`: records each dispatch into its command buffer at once.
///
/// What a dispatch touches is its pipeline's bound slots, with the access the translator states
/// for each, and the resources declared by [`use_resource`](Self::use_resource); the indirect
/// arguments' buffer is a read. A serial encoder places one global memory barrier before a
/// dispatch that reads or writes a resource written since the last barrier, or writes one read
/// since it; a pipeline that reads through an address outside its slots conflicts with any write
/// since the last barrier, and one that writes so conflicts with everything and owes a barrier
/// before the next dispatch. A concurrent encoder places a barrier only at
/// [`memory_barrier`](Self::memory_barrier). Every resource takes part, whatever its tracking
/// mode, as serial dispatch is serial order in Metal. An encoder that wrote anything owes one
/// barrier at its end, which the next command, or the segment's own end, records. A barrier
/// between dispatches orders the dispatches after it after the dispatches before it, and reaches
/// nothing else, as nothing else in the command buffer touches memory; it orders indirect
/// argument reads only where the dispatch after it is indirect, and an indirect dispatch after a
/// write no barrier since has ordered before them gets one that does.
///
/// Parameters: a dispatch's parameter block (bound addresses plus offsets, `set_bytes` addresses
/// and grid values) is pushed as push constants up to 128 bytes; a longer one is written into the
/// parameter ring and its address is pushed.
///
/// Owned: one thread encodes at a time. Dropping it ends it, as
/// [`end_encoding`](Self::end_encoding) does.
pub struct ComputeCommandEncoder {
    pub(crate) command_buffer: CommandBuffer,
    /// The device, borrowed from the recording's own handle in `building` with no count of its
    /// own: every use is while the encoder is open, and so while `building` holds that handle.
    core: Uncounted<Core>,
    /// The program of the command buffer's queue, borrowed as the core is: what the encoder's
    /// dispatches may reach through a handle (`crate::program`).
    program: Uncounted<Program>,
    /// What the command buffer records, held while the encoder is open.
    building: Option<Box<Building>>,
    pub(crate) serial: bool,
    /// The state set, borrowed from what the command buffer keeps (`crate::kept`).
    pub(crate) pipeline: Option<Lent<ComputePipelineState>>,
    /// The argument tables (`crate::tables`), of which the kernel's is the first.
    tables: Loan<[Tables; TABLES]>,
    /// What is bound at buffer indices past the table, which a kernel of OpenCL mode alone reads.
    past: Past,
    /// The images the encoder's dispatches moved so, which its end moves home.
    away: Away,
    /// Threadgroup memory lengths by index, as set.
    threadgroup_lengths: Vec<(u32, u32)>,
    /// The imageblock size set ([`ComputeCommandEncoder::set_imageblock_size`]): 1 by 1 until a
    /// call sets one, the size Metal's dispatches of an encoder that never sets one run.
    imageblock: [u32; 2],
    /// `use_resource` declarations.
    declared: DeclaredResources,
    /// Another encoder has made what its resources ask of its commands
    /// ([`goes_on_for`](Self::goes_on_for)).
    prepared: bool,
    /// A heap was declared ([`ComputeCommandEncoder::use_heap`]): a handle a dispatch reads may
    /// name a texture made in it after the dispatch is encoded (`Kernel::binds_words`).
    pub(crate) heaps: bool,
    /// The module, workgroup size and `VkPipeline` of the last dispatch, while the state, the
    /// threadgroup memory lengths and the imageblock size are unchanged.
    pub(crate) last: Option<Last>,
    /// The words twin of the last dispatch's variant (`pipeline::Twins`), whichever of the two it
    /// ran.
    twin: vk::Pipeline,
    /// The parameters being filled, in the room the command buffer's encoders before took for
    /// theirs.
    parameters: Loan<Parameters>,
    /// Whether a dispatch of the encoder wrote anything.
    wrote: bool,
    /// A buffer bound, or an indirect dispatch's, lies over bytes of one a dispatch used before it
    /// ([`BufferObject::used`]).
    over: bool,
    /// What a dispatch of the pipeline state reaches of the bound resources.
    facts: DispatchFacts,
    /// The stage-in region set ([`ComputeCommandEncoder::set_stage_in_region`],
    /// [`ComputeCommandEncoder::set_stage_in_region_with_indirect_buffer`]), all zeros before.
    stage_in_region: StageIn,
}

/// What an encoder binds for an execution it leaves (`crate::deferred`), borrowed from what its
/// command buffer keeps.
pub(crate) struct Bindings {
    table: Tables,
    /// Past the table.
    past: Slots,
}

/// A compute encoder's stage-in region, which a kernel reads at its address: six `u32`s, the
/// origin and then the size.
enum StageIn {
    /// A region the encoder set, or the zeros of one that set none, in no memory the GPU reads yet.
    Words(Region),
    /// One in the ring, or in a buffer the encoder named: its address.
    At(u64),
}

impl StageIn {
    /// The region's address, its words written into `building`'s ring by the first dispatch that
    /// reads them.
    fn address(&mut self, building: &mut Building) -> Result<u64, Error> {
        match *self {
            StageIn::At(address) => Ok(address),
            StageIn::Words(Region { origin, size }) => {
                let words = [origin, size].map(|three| three.map(u32::to_le_bytes));
                let bytes = words.as_flattened().as_flattened();
                let address = building.write_ring_constant(bytes)?.address;
                *self = StageIn::At(address);
                Ok(address)
            }
        }
    }
}

/// What a dispatch of the encoder's pipeline state reaches of its bound resources and
/// declarations, worked out at the first dispatch after either changes and kept until the next
/// change: whether its buffers are aligned as its kernel takes them, whether it reaches a Managed
/// buffer's device copy or writes a texture over one, and whether it writes memory the host may
/// read. A dispatch after no change runs none of the scans.
///
/// A change is the encoder's own call: a pipeline state set, or a buffer, bytes or a texture bound,
/// or a resource declared. A bound buffer moved to another offset changes how its slot is aligned
/// alone, which the bind looks at: where the modules that run take the buffer there too, the facts
/// stay. Nothing outside the encoder changes what a fact holds: each is of the objects bound (a
/// buffer's device copy and storage, a texture's
/// storage) and of the kernel, which do not change, but one. A render target sampled though its
/// usage does not ask it loses that read as another texture is placed over it in its heap, so a
/// dispatch asks it of each such texture bound (`crate::away`). What else can change outside the
/// encoder between two dispatches, a Managed buffer's textures over its device copy and the textures
/// over a buffer in images of their own that live, each dispatch looks at again where a fact says it
/// may matter.
#[derive(Default)]
struct DispatchFacts {
    /// A dispatch looked for them since the last change: where none did, they are the default's, and
    /// another change leaves them so.
    looked: bool,
    /// The facts hold: the bound buffers are aligned as the state's kernels take them, those that
    /// moved since the facts were found among them.
    aligned: bool,
    /// The module whose kernel the facts below are of, while they hold.
    module: Option<Module>,
    /// A buffer the kernel reaches has a device copy, a texture it writes is over one, or a
    /// texture it reads is in place over one.
    managed: bool,
    /// A texture the kernel reads or writes is over a device copy in an image of its own.
    images: bool,
    /// The count (`Building::managed_turn`) at which a dispatch last looked at those: while it
    /// stands, the next has nothing to look for.
    turn: Option<u32>,
    /// A write the host may read once the command buffer completes: to a Shared buffer or a
    /// texture over one, bound or declared, or through an address outside the dispatch's
    /// resources.
    host: bool,
    /// A buffer moved since finds the facts again, wherever it lies: one is bound where the state's
    /// own module does not take it, which its variant does (`LoweringInputs::word_bound_buffers`,
    /// `LoweringInputs::storage_constant_buffers`), and another variant may take the moved one; or
    /// one is bound past Metal's table (`crate::past`).
    fixed: bool,
    /// The nil buffer's address where a buffer argument the kernels reach is bound to nothing
    /// (`Ring::nil`), else 0, and the zero range's where the kernels check a load (`Ring::zero`),
    /// else 0, found with the alignments.
    nil: Owns,
    /// A texture slot the kernel writes is bound to a view through the storage usage its image
    /// took for the view's format alone ([`TextureObject::extended_view`]), found with the
    /// alignments.
    extended: bool,
    /// The kernel's push carries a storage texture's level count or first level element
    /// ([`FieldValue::TextureLevels`], [`FieldValue::TextureLevelBase`]), found with the
    /// alignments.
    levels: bool,
    /// The state's variant the dispatch runs, where a texture slot its kernel writes, or reads
    /// through `access::read_write`, is bound to a texture written through its storage alias
    /// ([`TextureObject::alias`]), or a buffer slot at a multiple of 4 below its argument's
    /// alignment ([`check_alignments`]), found with the alignments.
    variant: Option<Arc<Compiled>>,
    /// Where the kernel reads a 4:2:2 texture or one held in two planes, which the variant is
    /// lowered for ([`Chroma`]): its slots bound to one, found with the alignments, and whether
    /// it may reach one through a handle while one lives in its queue's program, which each dispatch
    /// looks at again.
    chroma: Chroma,
    /// An extended-range texture is at a slot the kernel samples or reads, and the variant maps no
    /// border (`Kinds::has_borders`): a sampler bound that reads one asks another. Found with the
    /// alignments.
    borderless: bool,
    /// No sampler the kernel samples through at a slot, and no constexpr one, reads a border
    /// (`Handles::borders`, false until it is looked at), found with the alignments.
    edgeless: bool,
    /// The texture slots that take the rows of their textures (`crate::texture::TexelRows`), found
    /// with the alignments ([`ComputeCommandEncoder::rows_slots`]): the content that runs is
    /// lowered for them, and each pushes its texture's word.
    rows: u128,
    /// The texture slots the kernel reaches whose textures each dispatch looks at again, found with
    /// the alignments: those with rows whose images it uses, over a Managed buffer's device copy,
    /// which it marks for their copies in ([`Building::imaged_managed`]), and those it moves out of
    /// their home layout, whose read another texture placed over them takes away (`crate::away`).
    again: u128,
    /// The parameters the last dispatch filled ([`Parameters`]) hold the module's fields of the
    /// state and the argument tables as they are: a sampler, a `set_bytes` copy or a stride set
    /// since, which change none of the facts above, clears it alone. They hold while this does.
    filled: bool,
    /// The buffer slots (bit `i` slot `i`) that moved since, to another offset or to another
    /// buffer, each of which the next dispatch looks at once, where it writes what the slot gives
    /// over what the parameters hold of it ([`Parameters::refill`]).
    refill: u32,
    /// Those of them that hold another buffer, of the memory the last was of
    /// ([`Kind`]), so the facts above are its too.
    replaced: u32,
    /// Whether a direct dispatch by these facts may take
    /// [`ComputeCommandEncoder::dispatch_again`]: the module's kernel and what is bound ask nothing
    /// of each dispatch but what that does ([`ComputeCommandEncoder::plain`]). `None` until a
    /// dispatch finds the facts kept, which asks once for as long as they are.
    plain: Option<bool>,
}

/// What a dispatch's facts hold of a bound buffer's memory: whether it has a device copy, and
/// whether the host reads what a kernel writes there ([`DispatchFacts::managed`],
/// [`DispatchFacts::host`]).
type Kind = (bool, bool);

/// The [`Kind`] of `buffer`.
fn kind(buffer: &impl BufferObject) -> Kind {
    (buffer.held().1.is_some(), buffer.is_shared())
}

impl DispatchFacts {
    /// The next dispatch finds the facts again, and fills its parameters whole.
    fn find_again(&mut self) {
        (self.aligned, self.filled) = (false, false);
    }
}

/// Which of its state's modules a dispatch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Module {
    /// The state's whole module.
    Whole,
    /// The whole module of a kernel that runs its grid in tiles, at `MultiRegion` 1.
    Tiles,
    /// An observing kernel's partial-threadgroups variant.
    Partial,
    /// The emulated-SIMD-group variant.
    Emulated,
    /// An observing kernel's partial-threadgroups variant on emulated SIMD groups, for a ragged
    /// grid at a threadgroup that is not whole SIMD groups of its partial-threadgroups variant.
    EmulatedPartial,
}

impl Module {
    /// The module a pipeline's key names it by ([`Compiled::dispatch_key`]).
    #[inline]
    pub(crate) fn keyed(self) -> Module {
        match self {
            Module::EmulatedPartial => Module::Partial,
            module => module,
        }
    }
}

/// The last dispatch's module and workgroup size, and its `VkPipeline`.
#[derive(Clone, Copy)]
pub(crate) struct Last {
    /// The content whose module it is: the state's, or its variant's.
    content: u64,
    module: Module,
    local: [u32; 3],
    /// It is the module's words twin (`pipeline::Twins`).
    words: bool,
    /// It runs its threadgroups in rounds (`pipeline::Constant::CountedGroups`).
    counted: bool,
    pipeline: vk::Pipeline,
}

/// A direct dispatch's grid: Metal's threadgroups, its threads, and whether the last threadgroup
/// along some axis is partial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Direct {
    pub(crate) groups: [u32; 3],
    pub(crate) threads: [u32; 3],
    pub(crate) ragged: bool,
}

/// What runs a dispatch ([`choose`]): which of the state's modules, its workgroup size, the
/// threadgroup size its regions carry, and for a direct dispatch Metal's grid, the workgroups, and whether the last along some axis is partial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
    pub(crate) module: Module,
    pub(crate) local: [u32; 3],
    pub(crate) nominal: [u32; 3],
    pub(crate) direct: Option<([u32; 3], [u32; 3], bool)>,
}

/// How a state of `form` runs a dispatch of threadgroup size `size`, direct over `direct` or
/// indirect, the same on every device:
/// - indirect: the whole module at its own size;
/// - an image-only kernel ([`Form::Square`]): the whole module at `MultiRegion` 0 in workgroups
///   of [`SQUARE`] over a grid one deep, and of its [`image_tile`] over a deeper one, the region
///   carrying them, flagged where they do not divide the grid;
/// - a tiling kernel ([`Form::Tiled`]): its tiles, workgroups of `GRID_TILE_THREADS`, each one
///   `grid_tile` tile of the grid, which its region carries;
/// - an observing kernel ([`Form::Sized`]): its own size, a ragged grid on its
///   partial-threadgroups variant.
///
/// A size deeper than `DEEP_THREADGROUP` runs as one row of its threads (`DeepThreadgroup`,
/// [`Constant::Threadgroup`](crate::pipeline::Constant::Threadgroup)), so every workgroup is
/// within the floor's `maxComputeWorkGroupSize`.
pub(crate) fn choose(form: &Form, direct: Option<Direct>, size: [u32; 3]) -> Choice {
    let Some(direct) = direct else {
        return Choice {
            module: Module::Whole,
            local: size,
            nominal: size,
            direct: None,
        };
    };
    let Direct {
        groups,
        threads,
        ragged,
    } = direct;
    let over = |shape: [u32; 3]| {
        let groups = std::array::from_fn(|axis| threads[axis].div_ceil(shape[axis]));
        let ragged = (0..3).any(|axis| !threads[axis].is_multiple_of(shape[axis]));
        Some((threads, groups, ragged))
    };
    let whole = |shape: [u32; 3]| Choice {
        module: Module::Whole,
        local: shape,
        nominal: shape,
        direct: over(shape),
    };
    match form {
        Form::Square if threads[2] == 1 => whole(SQUARE),
        Form::Square => whole(image_tile(threads, size)),
        Form::Tiled => tiles(threads),
        Form::Sized => Choice {
            module: match ragged {
                false => Module::Whole,
                true => Module::Partial,
            },
            local: size,
            nominal: size,
            direct: Some((threads, groups, ragged)),
        },
    }
}

/// How a tiling kernel ([`Form::Tiled`]) runs a grid of `threads`: in one module and one workgroup
/// size whatever the grid, whose tile, tiles and partial tiles alone are its own.
#[inline]
fn tiles(threads: [u32; 3]) -> Choice {
    let tile = grid_tile(threads);
    // A tile's sides are powers of two.
    let partly: [u32; 3] = std::array::from_fn(|axis| threads[axis] & (tile[axis] - 1));
    let groups = std::array::from_fn(|axis| {
        (threads[axis] >> tile[axis].trailing_zeros()) + u32::from(partly[axis] != 0)
    });
    Choice {
        module: Module::Tiles,
        local: [GRID_TILE_THREADS, 1, 1],
        nominal: tile,
        direct: Some((threads, groups, partly != [0; 3])),
    }
}

/// The tile an image-only kernel's grid of `threads`, more than one deep, runs in at threadgroup
/// size `size` ([`Form::Square`]): sides `2^a, 2^b, 2^c` with `a + b + c = 8`, so that one
/// workgroup of [`GRID_TILE_THREADS`] is one tile. Of every such tile it is the first in one total
/// order: the fewest threads launched, `∏ ⌈threads_i / side_i⌉ · side_i`; then the fewest tiles
/// partly past the grid; then the depth nearest the threadgroup's, `|2^c − size[2]|` smallest,
/// the shallower of two as near; then the most square in `x` and `y`, `|a − b|` smallest; then
/// the wider. A pure function of the grid and the threadgroup size: threadgroups of 8x8x4 over a
/// grid that 8x8x4 tiles divide run in 8x8x4, and threadgroups one deep in 16x16x1 where 16x16x1
/// tiles divide the grid. Each tile is one of 45, a `VkPipeline` of the state's each.
pub(crate) fn image_tile(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    // A tile count is at most the product of the extents' next powers of two, so nearly every
    // grid's fits in one word.
    let bits: u32 = (threads.iter())
        .map(|n| u32::BITS - n.saturating_sub(1).leading_zeros())
        .sum();
    let best = match bits < u64::BITS {
        true => fewest_launched(threads, size[2], u64::MAX),
        false => fewest_launched(threads, size[2], u128::MAX),
    };
    best.map(|k| 1 << k)
}

/// The logarithms of the sides of [`image_tile`]'s tile for a grid of `threads` at threadgroups
/// `depth` deep, every tile's count taken in `N`, whose largest value is `most` and which holds
/// each. The tiles `2^c` deep launch at least `⌈z / 2^c⌉ · ⌈x·y / 2^(8 - c)⌉` tiles, so the depth
/// that may launch the fewest is tried first and one whose bound exceeds the fewest yet is passed
/// over, as is a tile that launches more.
fn fewest_launched<N>(threads: [u32; 3], depth: u32, most: N) -> [u32; 3]
where
    N: Copy + Ord + From<u64> + std::ops::Mul<Output = N> + std::ops::Sub<Output = N>,
{
    const BITS: u32 = GRID_TILE_THREADS.trailing_zeros();
    let [x, y, z] = threads.map(u64::from);
    // The tiles of side `2^k` an extent of `n` takes, and those of them it fills.
    let counts = |n: u64, k: u32| ((n + (1 << k) - 1) >> k, n >> k);
    // Each depth's bound, the first of the least ahead of the rest.
    let bounds: [(N, u32); BITS as usize + 1] = std::array::from_fn(|c| {
        let c = c as u32;
        let least = N::from(counts(z, c).0) * N::from(counts(x * y, BITS - c).0);
        (least, c)
    });
    let first = bounds.into_iter().min();
    let depth = u64::from(depth.max(1));
    let mut best = ([0; 3], (most, most, u64::MAX, u32::MAX, u32::MAX, u32::MAX));
    let others = bounds.into_iter().filter(|&bound| Some(bound) != first);
    for (bound, c) in first.into_iter().chain(others) {
        if bound > best.1 .0 {
            continue;
        }
        let (rest, (tz, wz)) = (BITS - c, counts(z, c));
        let near = (1u64 << c).abs_diff(depth);
        for b in 0..=rest {
            let a = rest - b;
            let ((tx, wx), (ty, wy)) = (counts(x, a), counts(y, b));
            let tiles = N::from(tx * ty) * N::from(tz);
            if tiles > best.1 .0 {
                continue;
            }
            let partly = tiles - N::from(wx * wy) * N::from(wz);
            let key = (tiles, partly, near, c, a.abs_diff(b), b);
            if key < best.1 {
                best = ([a, b, c], key);
            }
        }
    }
    best.0
}

// A workgroup one deep at most `DEEP_THREADGROUP`, or one row of at most Metal's 1,024
// threads, is within the floor's sizes.
const _: () = assert!(
    DEEP_THREADGROUP <= floor::WORKGROUP_SIZE[2]
        && floor::WORKGROUP_INVOCATIONS <= floor::WORKGROUP_SIZE[0]
);

impl CommandBuffer {
    /// `computeCommandEncoderWithDispatchType:`; `computeCommandEncoder` is this call with
    /// [`DispatchType::Serial`].
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`] while another encoder of the command
    /// buffer is open.
    pub fn compute_command_encoder(
        &self,
        dispatch_type: DispatchType,
    ) -> Result<ComputeCommandEncoder, Error> {
        let mut building = self.open_encoder()?;
        building.settle_pass();
        building.shadow_levels = None;
        building.count(Metric::Passes);
        if dispatch_type == DispatchType::Concurrent {
            // Its dispatches take no barrier among themselves, so whatever earlier encoders read
            // or wrote is ordered before its first dispatch.
            building.owe_if_touched();
        }
        Ok(ComputeCommandEncoder::over(
            self,
            building,
            dispatch_type == DispatchType::Serial,
        ))
    }
}

impl ComputeCommandEncoder {
    /// An encoder, `serial` or concurrent, that records into `building`, of `command_buffer`, which
    /// is open.
    // Inlined: a program's encoder is made and ended with no call between.
    #[inline(always)]
    pub(crate) fn over(
        command_buffer: &CommandBuffer,
        mut building: Box<Building>,
        serial: bool,
    ) -> ComputeCommandEncoder {
        // SAFETY: the encoder holds `building`, whose device handle keeps the core, until it ends;
        // nothing uses the borrow after that.
        let core = unsafe { Uncounted::of(building.device.core()) };
        // SAFETY: as above.
        let program = unsafe { Uncounted::of(building.device.program()) };
        let kept = building.gpu_kept();
        let tables = Loan::new(kept.tables.take().unwrap_or_default());
        let parameters = Loan::new(kept.parameters.take().unwrap_or_default());
        ComputeCommandEncoder {
            command_buffer: command_buffer.clone(),
            core,
            program,
            building: Some(building),
            serial,
            pipeline: None,
            tables,
            past: Past::default(),
            away: Away::default(),
            threadgroup_lengths: Vec::new(),
            imageblock: [1, 1],
            declared: DeclaredResources::default(),
            prepared: false,
            heaps: false,
            last: None,
            twin: vk::Pipeline::null(),
            parameters,
            wrote: false,
            over: false,
            facts: DispatchFacts::default(),
            stage_in_region: StageIn::Words(Region::default()),
        }
    }

    pub(crate) fn building(&mut self) -> &mut Building {
        recording(&mut self.building)
    }

    /// What an execution it leaves takes of it; its state and what it binds where the commands inherit
    /// those.
    pub(crate) fn left(&self, [state, buffers]: [bool; 2]) -> Left {
        // Every field is named, with no `..`: the runtime does not compile with a new one until it is
        // said here whether such an execution takes it.
        let ComputeCommandEncoder {
            pipeline,
            heaps,
            declared,
            // The late encoder is one of the same command buffer.
            command_buffer: _,
            core: _,
            program: _,
            building: _,
            // What it binds, for commands that inherit it (`bindings`).
            tables: _,
            past: _,
            // The commands have threadgroup memory, an imageblock and a stage-in region of their own.
            threadgroup_lengths: _,
            imageblock: _,
            stage_in_region: _,
            // No execution is left while an image is away ([`may_defer`](Self::may_defer)), and one
            // that goes on for this one does without them ([`goes_on_for`](Self::goes_on_for)).
            away: _,
            prepared: _,
            // Everything before the execution and behind it waits at its segment's barriers.
            serial: _,
            wrote: _,
            over: _,
            // Found again as each command is recorded.
            last: _,
            twin: _,
            parameters: _,
            facts: _,
        } = self;
        Left {
            state: (pipeline.as_deref().cloned()).filter(|_| state),
            bound: buffers.then(|| self.bindings()),
            heaps: *heaps,
            declared: declared.left(),
        }
    }

    /// Runs what comes as the encoder that `left` is of would, and no other.
    ///
    /// Err: as [`set_compute_pipeline_state`](Self::set_compute_pipeline_state).
    pub(crate) fn go_on_as(&mut self, left: &Left) -> Result<(), Error> {
        self.heaps = left.heaps;
        self.declared = DeclaredResources::again(left.declared.each.clone(), &left.declared);
        self.changed();
        if let Some(bound) = &left.bound {
            self.bind_again(bound);
        }
        self.pipeline = None;
        match &left.state {
            Some(state) => self.set_compute_pipeline_state(state),
            None => Ok(()),
        }
    }

    /// Runs what comes as the encoder that `left` is of would, one of `before`'s command buffer, but
    /// for the state, which each command names; this one's own keeps what it declared and bound.
    pub(crate) fn go_on_beside(&mut self, left: &Left, before: &mut Building) {
        self.heaps = left.heaps;
        self.declared = left.declared.carried(recording(&mut self.building));
        self.changed();
        if let Some(bound) = &left.bound {
            self.bind_of(bound, before);
        }
    }

    /// What the encoder binds, for an execution it leaves (`crate::deferred`).
    fn bindings(&self) -> Box<Bindings> {
        Box::new(Bindings {
            table: self.table().clone(),
            past: self.past.slots().cloned().unwrap_or_default(),
        })
    }

    /// Binds what `bound`, bindings of another encoder of its command buffer, binds, and nothing
    /// else.
    fn bind_again(&mut self, bound: &Bindings) {
        self.tables[0] = bound.table.clone();
        self.past = Past::of(&bound.past, Bound::clone);
        self.changed();
    }

    /// Binds what `bound`, bindings of an encoder of `before`'s command buffer, binds; the encoder's
    /// own command buffer keeps it, the bytes in `before`'s part of the ring among it.
    fn bind_of(&mut self, bound: &Bindings, before: &mut Building) {
        let building = recording(&mut self.building);
        // SAFETY: the table is of the encoder of `building`'s command buffer, and `before`'s keeps
        // what `bound` borrows.
        let mut bytes = unsafe { self.tables[0].carry(&bound.table, building) };
        self.past = Past::of(&bound.past, |slot| {
            bytes |= matches!(slot, Bound::Bytes(..));
            // SAFETY: as above.
            unsafe { slot.lent_by(building) }
        });
        building.carry(before, bytes);
        self.changed();
    }

    /// Goes on for `from`, an encoder of another command buffer, which has made what the resources
    /// its declarations and tables name ask before the commands that this one records
    /// ([`prepare`](Self::prepare)): this one makes only what is a segment's own.
    pub(crate) fn goes_on_for(&mut self, from: &ComputeCommandEncoder) {
        let building = recording(&mut self.building);
        self.declared = from.declared.carried(building);
        self.prepared = true;
        self.changed();
    }

    /// The kernel's argument table.
    fn table(&self) -> &Tables {
        &self.tables[0]
    }

    /// The pipeline state, a binding or a declaration changed: the next dispatch finds its facts
    /// again.
    pub(crate) fn changed(&mut self) {
        if self.facts.looked {
            self.facts = DispatchFacts::default();
        }
    }

    /// `setComputePipelineState:`. The command buffer keeps the state until it retires.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's state.
    pub fn set_compute_pipeline_state(
        &mut self,
        state: &ComputePipelineState,
    ) -> Result<(), Error> {
        if !Arc::ptr_eq(state.inner.core(), self.building().device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if self.pipeline.as_ref().is_some_and(|set| set.is(state)) {
            return Ok(());
        }
        (self.command_buffer).bound(state.inner.tag.load(Relaxed), false);
        // SAFETY: the encoder holds the borrow, and it ends before its command buffer commits.
        self.pipeline = Some(unsafe { self.building().lend_pipeline(state) });
        self.last = None;
        self.changed();
        Ok(())
    }

    /// `setBuffer:offset:atIndex:` (`setBuffers:offsets:withRange:` is a loop of it). `None`
    /// unbinds the slot. An index of 31 or more, past Metal's table, is a slot only a kernel of
    /// OpenCL mode reads (`ComputePipelineDescriptor::open_cl_mode_enabled`), whose reflection
    /// names it. The command buffer keeps the buffer, and so its block, until it retires.
    /// The slot's stride is 0, as
    /// [`set_buffer_with_attribute_stride`](Self::set_buffer_with_attribute_stride) says.
    ///
    /// Err: [`Refusal::BufferIndex`] for an index of 1,027 or more; [`Refusal::OtherDevice`] for
    /// another device's buffer.
    pub fn set_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.bind_buffer(buffer, offset, 0, index)
    }

    /// `setBuffer:offset:attributeStride:atIndex:` (`setBuffers:offsets:attributeStrides:withRange:`
    /// is a loop of it): `buffer` bound as [`set_buffer`](Self::set_buffer) binds it, with
    /// `stride`, at which a kernel's `[[stage_in]]` layout of `MTLBufferLayoutStrideDynamic` whose
    /// buffer index is `index` fetches its elements, pushed at each later dispatch. The slot keeps
    /// the stride's low 32 bits, as Metal's fetch reads it: a stride past 32 bits reads as its
    /// remainder modulo 2^32, and `MTLAttributeStrideStatic` (`u64::MAX`) as 2^32 - 1, which reads
    /// the element at the bind offset and zeros past it. A layout of a fixed stride reads its own,
    /// whatever the bind's, as Metal's does.
    ///
    /// Metal documents no answer for a plain bind of a slot a dynamic layout reads
    /// (`setBuffer:offset:atIndex:`, `setBufferOffset:atIndex:` or `setBytes:length:atIndex:`).
    /// The runtime reads a stride of 0 there, as an M3 Max on macOS 27.0.1 did: every element is
    /// the one at the bind offset, and a plain bind clears the stride an earlier bind of the slot
    /// set.
    ///
    /// Err: as [`set_buffer`](Self::set_buffer).
    pub fn set_buffer_with_attribute_stride(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.bind_buffer(buffer, offset, stride, index)
    }

    /// Binds `buffer` at `offset` with `stride` at slot `index`
    /// ([`set_buffer_with_attribute_stride`](Self::set_buffer_with_attribute_stride)).
    fn bind_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        if index >= BUFFER_SLOTS {
            return self.bind_buffer_past(buffer, offset, stride, index);
        }
        let slot = index as usize;
        // Whether the slot held a buffer of the same memory, whose facts are this one's, and stride.
        let mut same = (false, false);
        let bound = match buffer {
            Some(buffer) => {
                if let Bound::Buffer {
                    buffer: held,
                    stride: kept,
                    ..
                } = &self.table().buffers[slot]
                {
                    if held.address() == buffer.address() {
                        self.move_buffer(slot, offset, stride);
                        return Ok(());
                    }
                    // Where a dispatch looked for no facts since the last change, none are to keep.
                    let looked = self.facts.looked && kind(&**held) == kind(buffer);
                    same = (looked, *kept == stride);
                }
                let building = self.building();
                if !buffer.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                // SAFETY: the encoder's slot holds the borrow, and it ends before its command
                // buffer commits.
                let lent = unsafe { building.lend_buffer(buffer) };
                if buffer.used() {
                    self.over = true;
                }
                Bound::Buffer {
                    buffer: lent,
                    offset,
                    stride,
                }
            }
            None if matches!(self.table().buffers[slot], Bound::Empty) => return Ok(()),
            None => Bound::Empty,
        };
        self.tables[0].set_buffer(slot, bound);
        match same {
            (true, stride) => {
                self.facts.filled &= stride;
                self.slot_moved(slot, true);
            }
            _ => self.changed(),
        }
        Ok(())
    }

    /// [`bind_buffer`](Self::bind_buffer) at a slot past Metal's table, which a kernel of OpenCL
    /// mode takes. The next dispatch finds its facts and writes its parameters again.
    #[cold]
    #[inline(never)]
    fn bind_buffer_past(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        past_table(index)?;
        let bound = match buffer {
            Some(buffer) => {
                let building = self.building();
                if !buffer.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                // SAFETY: the encoder's slot holds the borrow, and it ends before its command
                // buffer commits.
                let lent = unsafe { building.lend_buffer(buffer) };
                if buffer.used() {
                    self.over = true;
                }
                Bound::Buffer {
                    buffer: lent,
                    offset,
                    stride,
                }
            }
            None => Bound::Empty,
        };
        self.past.set(index, bound);
        self.changed();
        Ok(())
    }

    /// Moves the buffer bound at slot `slot` to `offset`, with `stride`. Returns whether one is
    /// bound there.
    fn move_buffer(&mut self, slot: usize, offset: u64, stride: u64) -> bool {
        let Bound::Buffer {
            offset: bound,
            stride: kept,
            ..
        } = &mut self.tables[0].buffers[slot]
        else {
            return false;
        };
        // The slot's stride is a word of the push window alone; its offset is its alignment too.
        if *kept != stride {
            *kept = stride;
            self.facts.filled = false;
        }
        if *bound != offset {
            *bound = offset;
            self.slot_moved(slot, false);
        }
        true
    }

    /// Slot `slot` holds its buffer at another offset, or, `replaced`, another of the last one's
    /// [`Kind`]. The facts stay where the modules that run take the buffer there. So whether they
    /// take every buffer that moved is known before a dispatch notes or writes anything of one.
    ///
    /// The slot keeps the buffer and the offset it was given, never the answer of a kernel: only
    /// the facts a dispatch found of the state now set are held or dropped here, and another state
    /// drops them whatever was bound before it ([`changed`](Self::changed)), so its first dispatch
    /// asks every slot of its own modules.
    #[inline(always)]
    fn slot_moved(&mut self, slot: usize, replaced: bool) {
        self.facts.refill |= 1 << slot;
        self.facts.replaced |= u32::from(replaced) << slot;
        if self.facts.aligned && (self.facts.fixed || !self.taken(slot)) {
            self.facts.find_again();
        }
    }

    /// Whether the state's own module, and the variant that runs in its place, take the buffer of
    /// slot `slot` where it is bound ([`takes`]).
    #[inline(always)]
    fn taken(&self, slot: usize) -> bool {
        let Bound::Buffer { buffer, offset, .. } = &self.table().buffers[slot] else {
            return false;
        };
        let taken = |compiled: &Compiled| {
            (compiled.whole.interface.slots.get(slot))
                .is_none_or(|used| takes(used, buffer, *offset, &self.core.bases))
        };
        (self.pipeline.as_ref()).is_some_and(|pipeline| taken(&pipeline.inner.compiled))
            && self.facts.variant.as_deref().is_none_or(taken)
    }

    /// `setVisibleFunctionTable:atBufferIndex:` (`setVisibleFunctionTables:withBufferRange:` is a
    /// loop of it): the table takes buffer argument `index`, which a kernel's
    /// `visible_function_table` argument there reads, as a buffer bound there would. `None`
    /// unbinds the slot, which then reads as a null table. The command buffer keeps the table's
    /// words until it retires.
    ///
    /// Err: as [`set_buffer`](Self::set_buffer).
    pub fn set_visible_function_table(
        &mut self,
        table: Option<&VisibleFunctionTable>,
        index: u32,
    ) -> Result<(), Error> {
        let device = &self.building().device;
        let words = table.map(|table| Buffer::of(Arc::clone(&table.words), device.clone()));
        self.set_buffer(words.as_ref(), 0, index)
    }

    /// `setTexture:atIndex:` (`setTextures:withRange:` is a loop of it). `None` unbinds the slot.
    /// A dispatch pushes the texture's `gpuResourceID` for each texture slot its kernel reads,
    /// and the channel widths an integer write saturates to where its kernel takes them. The
    /// command buffer keeps the texture until it retires.
    ///
    /// Err, binding nothing: [`Refusal::TextureArgumentIndex`] for an index of 128 or more;
    /// [`Refusal::OtherDevice`] for another device's texture; [`Refusal::TextureWithoutIndex`]
    /// for a texture shaders reach through its views alone. A texture whose usage lacks what the
    /// kernel's access at the slot asks binds, as Metal's does, and the dispatch is
    /// [`Refusal::TextureUsageAtSlot`]. A texture of `Memoryless` storage binds, and a dispatch
    /// whose kernel uses its slot answers `Ok`, records nothing and fails the command buffer with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource), as
    /// plain Metal's does.
    pub fn set_texture(&mut self, texture: Option<&Texture>, index: u32) -> Result<(), Error> {
        if index >= TEXTURE_SLOTS {
            return Err(Error::Refused(Refusal::TextureArgumentIndex { index }));
        }
        let held = &self.table().textures[index as usize];
        if held.as_ref().map(Lent::address) == texture.map(Handle::address) {
            return Ok(());
        }
        let lent = match texture {
            Some(texture) => {
                let building = self.building();
                if !texture.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                if texture.views_alone() {
                    return Err(Error::Refused(Refusal::TextureWithoutIndex { index }));
                }
                // SAFETY: the encoder's slot holds the borrow, and it ends before its command
                // buffer commits.
                let lent = unsafe { building.lend_slot_texture(texture) };
                if texture.used() {
                    self.over = true;
                }
                Some(lent)
            }
            None => None,
        };
        let odd = lent.as_deref().is_some_and(|texture| !texture.plain());
        self.tables[0].set_texture(index, lent, odd);
        self.changed();
        Ok(())
    }

    /// `setSamplerState:atIndex:` (`setSamplerStates:withRange:` is a loop of it). `None`
    /// unbinds the slot. A dispatch pushes the state's `gpuResourceID` for each sampler slot its
    /// kernel samples through. The command buffer keeps the state until it retires.
    ///
    /// Err: [`Refusal::SamplerArgumentIndex`] for an index of 16 or more;
    /// [`Refusal::OtherDevice`] for another device's state.
    pub fn set_sampler_state(
        &mut self,
        sampler: Option<&SamplerState>,
        index: u32,
    ) -> Result<(), Error> {
        self.bind_sampler(sampler, None, index)
    }

    /// `setSamplerState:lodMinClamp:lodMaxClamp:atIndex:`
    /// (`setSamplerStates:lodMinClamps:lodMaxClamps:withRange:` is a loop of it): the state bound
    /// as [`set_sampler_state`](Self::set_sampler_state) binds it, sampling with these clamps in
    /// place of its own, as Metal's bind does: a lower bound above the upper reads every sample at
    /// the upper's level, as the clamps `(max, max)`, and a NaN bound, which Metal documents no
    /// answer for, binds the state as it is. Where the clamps read alike with the state's own, the
    /// state itself is bound; otherwise the slot takes the state's variant of them, the state's
    /// descriptor with these clamps, whose device samplers come from the device's shared ones and
    /// whose `gpuResourceID`, at a variant element of set 1's sampler arrays, the slot pushes. The
    /// state keeps its 16 most recently bound variants for later binds.
    ///
    /// Err, binding nothing: as [`set_sampler_state`](Self::set_sampler_state);
    /// [`Limit::DeviceSamplers`] and [`Error::Vulkan`] as
    /// [`Device::new_sampler_state`](crate::Device::new_sampler_state)'s device samplers;
    /// [`Limit::LodClampVariants`] where every variant element is held.
    pub fn set_sampler_state_with_lod_clamps(
        &mut self,
        sampler: Option<&SamplerState>,
        lod_min_clamp: f32,
        lod_max_clamp: f32,
        index: u32,
    ) -> Result<(), Error> {
        self.bind_sampler(sampler, Some((lod_min_clamp, lod_max_clamp)), index)
    }

    /// Binds `sampler` at slot `index`, sampling with the LOD clamps `clamps` where it is `Some`
    /// ([`set_sampler_state_with_lod_clamps`](Self::set_sampler_state_with_lod_clamps)).
    fn bind_sampler(
        &mut self,
        sampler: Option<&SamplerState>,
        clamps: Option<(f32, f32)>,
        index: u32,
    ) -> Result<(), Error> {
        let building = recording(&mut self.building);
        if (self.tables[0].bind_sampler(building, index, sampler, clamps)?).is_none() {
            return Ok(());
        }
        self.facts.filled = false;
        // The content that runs filters a `BGR10_XR_sRGB` texture's texels as the samplers that
        // were bound ask: another state takes another content.
        if self.facts.chroma.kinds.samples() {
            self.resample();
        }
        if (self.facts.borderless || self.facts.edgeless) && self.samples_a_border(index) {
            self.facts.edgeless = false;
            if self.facts.borderless {
                self.facts.find_again();
            }
        }
        Ok(())
    }

    /// Whether the sampler bound at slot `index` reads a border.
    fn samples_a_border(&self, index: u32) -> bool {
        (self.tables[0].samplers.get(index as usize))
            .and_then(Option::as_ref)
            .is_some_and(|sampler| sampler.reads_border())
    }

    /// Whether the kernel of `interface` may sample a border: a sampler bound at a slot it samples
    /// through reads one, or a constexpr sampler of its own does.
    fn reads_a_border(&self, table: &Tables, interface: &Interface) -> bool {
        let bound = interface.fields.iter().any(|field| match field.value {
            FieldValue::SamplerId(slot) => (table.samplers.get(slot as usize))
                .and_then(Option::as_ref)
                .is_some_and(|sampler| sampler.reads_border()),
            _ => false,
        });
        let profile = self.core.translator.profile();
        bound || crate::sampler::constexprs_read_a_border(profile, &interface.constexprs)
    }

    /// Decides the content again where the samplers bound ask another filter of the
    /// `BGR10_XR_sRGB` textures bound than the content that runs holds.
    #[cold]
    fn resample(&mut self) {
        let Some(variant) = &self.facts.variant else {
            return;
        };
        let held = self.facts.chroma;
        if self.xr_srgb_state(held.srgb(0), &variant.whole.interface) != held.kinds.state(0) {
            self.facts.find_again();
        }
    }

    /// The state the `BGR10_XR_sRGB` textures bound at the texture slots `slots` of the kernel of
    /// `interface` are sampled under (`LoweringInputs::xr_srgb_state`).
    fn xr_srgb_state(&self, slots: u128, interface: &Interface) -> XrSrgbState {
        let table = self.table();
        crate::kernel_map::xr_srgb_state(
            slots,
            |slot| table.texture(slot),
            interface
                .fields
                .iter()
                .filter_map(|field| match field.value {
                    FieldValue::SamplerId(slot) => {
                        Some(table.samplers.get(slot as usize).and_then(Option::as_ref))
                    }
                    _ => None,
                }),
            !interface.constexprs.is_empty(),
        )
    }

    /// `setStageInRegion:`: the region a kernel's `[[grid_origin]]` and `[[grid_size]]` read and
    /// its `[[stage_in]]` attributes of a thread-position step fetch by, at every later dispatch of
    /// the encoder. The first of those whose kernel reads it writes its 24 bytes into the ring, and
    /// each pushes their address. Such an attribute's element is the region's origin plus the thread's position on the step's axis
    /// over the step rate, clamped to the region's size less 1 (a size of 0 clamps nothing); an
    /// indexed step's is the origin plus the index its index buffer holds at that clamped quotient.
    /// A thread past the region, whose fetch Metal leaves undefined, so reads the region's last
    /// element. An encoder that set none has a region of zeros, as Metal's has (an Apple M3 Max, the
    /// recordings of `stage-in-region-unset` and `stage-in-region-reads`): the thread's own element,
    /// clamped to nothing, and `[[grid_origin]]` and `[[grid_size]]` of 0.
    pub fn set_stage_in_region(&mut self, region: Region) {
        self.stage_in_region = StageIn::Words(region);
    }

    /// `setStageInRegionWithIndirectBuffer:indirectBufferOffset:`: a stage-in region the GPU
    /// reads from `buffer` at `offset`, in `MTLStageInRegionIndirectArguments`' layout: the origin's
    /// three 32-bit words, then the size's. Each later dispatch whose kernel reads the region
    /// ([`set_stage_in_region`](Self::set_stage_in_region) says what does) reads the words the buffer
    /// holds as it runs, those an earlier dispatch wrote included. The buffer is read by every later
    /// dispatch of the encoder, as [`use_resource`](Self::use_resource) declares it: the command
    /// buffer keeps it, and one that writes it is ordered before those behind it.
    ///
    /// Metal reads the region before the dispatch's first thread runs, and the runtime's threads
    /// read it themselves: a kernel that writes the region its own dispatch reads is a known gap of
    /// docs/runtime/COMPUTE-PIPELINE-GAPS.md.
    ///
    /// Err, and the encoder's region stays the one it had: [`Refusal::OtherDevice`];
    /// [`Refusal::IndirectOffset`] for an offset not a multiple of 4;
    /// [`Refusal::IndirectArgumentsPastEnd`] for one without 24 bytes after it in the buffer;
    /// [`Refusal::ArgumentPlace`] for a region at a byte of the buffer's block's allocation that is
    /// not a multiple of 4, as a buffer placed at such a byte has.
    pub fn set_stage_in_region_with_indirect_buffer(
        &mut self,
        buffer: &Buffer,
        offset: u64,
    ) -> Result<(), Error> {
        check_arguments(&self.core, buffer, offset, 24)?;
        self.use_resource(Resource::Buffer(buffer), ResourceUsage::READ)?;
        self.stage_in_region = StageIn::At(buffer.gpu_address() + offset);
        Ok(())
    }

    /// `setBufferOffset:atIndex:`. The slot's stride is 0, as
    /// [`set_buffer_with_attribute_stride`](Self::set_buffer_with_attribute_stride) says.
    ///
    /// Err: [`Refusal::BufferIndex`] for an index of 1,027 or more; [`Refusal::NoBufferAtIndex`]
    /// where no buffer is bound there.
    pub fn set_buffer_offset(&mut self, offset: u64, index: u32) -> Result<(), Error> {
        self.offset_buffer(offset, 0, index)
    }

    /// `setBufferOffset:attributeStride:atIndex:`: the buffer bound at `index` moved to `offset`,
    /// as [`set_buffer_offset`](Self::set_buffer_offset) moves it, with `stride` in place of the
    /// slot's, kept as
    /// [`set_buffer_with_attribute_stride`](Self::set_buffer_with_attribute_stride) keeps it.
    ///
    /// Err: as [`set_buffer_offset`](Self::set_buffer_offset).
    pub fn set_buffer_offset_with_attribute_stride(
        &mut self,
        offset: u64,
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.offset_buffer(offset, stride, index)
    }

    /// Moves the buffer bound at slot `index` to `offset`, with `stride`
    /// ([`set_buffer_offset_with_attribute_stride`](Self::set_buffer_offset_with_attribute_stride)).
    fn offset_buffer(&mut self, offset: u64, stride: u64, index: u32) -> Result<(), Error> {
        if index >= BUFFER_SLOTS {
            return self.offset_buffer_past(offset, stride, index);
        }
        match self.move_buffer(index as usize, offset, stride) {
            true => Ok(()),
            false => Err(Error::Refused(Refusal::NoBufferAtIndex { index })),
        }
    }

    /// [`offset_buffer`](Self::offset_buffer) at a slot past Metal's table.
    #[cold]
    #[inline(never)]
    fn offset_buffer_past(&mut self, offset: u64, stride: u64, index: u32) -> Result<(), Error> {
        past_table(index)?;
        let mut moved = self.past.get(index).cloned().unwrap_or_default();
        let Bound::Buffer {
            offset: bound,
            stride: kept,
            ..
        } = &mut moved
        else {
            return Err(Error::Refused(Refusal::NoBufferAtIndex { index }));
        };
        (*bound, *kept) = (offset, stride);
        self.past.set(index, moved);
        self.changed();
        Ok(())
    }

    /// `setBytes:length:atIndex:`: the bytes are copied into the parameter ring now, as Metal
    /// copies them, and the slot's address is the copy's. The slot's stride is 0, as
    /// [`set_buffer_with_attribute_stride`](Self::set_buffer_with_attribute_stride) says. Metal
    /// documents the call for data under 4 KB, and an Apple M3 Max ends the process from 32 KiB on;
    /// here any length a buffer can have is taken: data longer than one ring chunk (64 KiB) takes
    /// a block of the ring's memory type of its own, allocated in the call (counted in
    /// [`Metrics::ring_block_allocations`](crate::Metrics::ring_block_allocations)) and freed by
    /// the block-maker thread once the command buffer retired.
    ///
    /// Err: [`Refusal::BufferIndex`] for an index of 1,027 or more; [`Refusal::BufferTooLong`] for
    /// data longer than a buffer ([`MAX_BUFFER_LENGTH`](crate::MAX_BUFFER_LENGTH));
    /// [`Limit::BlockLen`] for data longer than the device's longest block;
    /// [`Limit::MemoryAllocations`] where the ring's next block, or the data's own, would take the
    /// device past its allocation count; [`Error::Vulkan`] where the ring cannot grow.
    pub fn set_bytes(&mut self, bytes: &[u8], index: u32) -> Result<(), Error> {
        self.bind_bytes(bytes, 0, index)
    }

    /// `setBytes:length:attributeStride:atIndex:`: the bytes copied and bound as
    /// [`set_bytes`](Self::set_bytes) copies and binds them, with `stride`, kept as
    /// [`set_buffer_with_attribute_stride`](Self::set_buffer_with_attribute_stride) keeps it.
    ///
    /// Err: as [`set_bytes`](Self::set_bytes).
    pub fn set_bytes_with_attribute_stride(
        &mut self,
        bytes: &[u8],
        stride: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.bind_bytes(bytes, stride, index)
    }

    /// Copies `bytes` and binds the copy with `stride` at slot `index`
    /// ([`set_bytes_with_attribute_stride`](Self::set_bytes_with_attribute_stride)).
    fn bind_bytes(&mut self, bytes: &[u8], stride: u64, index: u32) -> Result<(), Error> {
        if index >= BUFFER_SLOTS {
            return self.bind_bytes_past(bytes, stride, index);
        }
        let slot = index as usize;
        let length = bytes_length(bytes)?;
        // At the ring's alignment, which a storage buffer of set 0 over the copy starts at
        // (`crate::bound`), or at the constant copies', which a uniform buffer of set 0 starts
        // at; with its tail zeroed up to its bound (`Bases::copy_bound`), and past it up to the
        // uniform view's robustness alignment where it may take one.
        let placed = self.building().write_ring_constant(bytes)?;
        // Bytes are aligned, of no Managed or Shared buffer: a dispatch's facts change where the
        // slot held a buffer, or as the copy's views change.
        let changes = match self.table().buffers[slot] {
            Bound::Bytes(_, held, _) => {
                (self.core.bases).copy_changes_facts(held, bytes.len() as u64)
            }
            _ => true,
        };
        if changes {
            self.changed();
        }
        self.tables[0].set_buffer(slot, Bound::Bytes(placed, length, stride));
        self.facts.filled = false;
        Ok(())
    }

    /// [`bind_bytes`](Self::bind_bytes) at a slot past Metal's table.
    #[cold]
    #[inline(never)]
    fn bind_bytes_past(&mut self, bytes: &[u8], stride: u64, index: u32) -> Result<(), Error> {
        past_table(index)?;
        let length = bytes_length(bytes)?;
        let placed = self.building().write_ring_constant(bytes)?;
        self.past.set(index, Bound::Bytes(placed, length, stride));
        self.changed();
        Ok(())
    }

    /// `setThreadgroupMemoryLength:atIndex:`: a specialization constant of the pipeline. A dispatch
    /// counts it rounded up to a multiple of 16 bytes, as Metal takes the length only in multiples
    /// of 16, and gives the kernel the next multiple of 512 where the device's threadgroup memory
    /// has room for every length so rounded: lengths 16 and 512 run one pipeline.
    /// docs/runtime/COMPUTE-ENCODERS.md say why.
    ///
    /// Err: [`Refusal::BufferIndex`] for an index of 31 or more.
    pub fn set_threadgroup_memory_length(&mut self, length: u32, index: u32) -> Result<(), Error> {
        self.slot(index)?;
        match self
            .threadgroup_lengths
            .iter_mut()
            .find(|(set, _)| *set == index)
        {
            // The length the last dispatch's pipeline was found with.
            Some((_, set)) if *set == length => return Ok(()),
            Some((_, set)) => *set = length,
            None => self.threadgroup_lengths.push((index, length)),
        }
        self.last = None;
        Ok(())
    }

    /// `setImageblockWidth:height:`: the size of the explicit imageblock each threadgroup of a
    /// later dispatch takes, `width` by `height` cells of its kernel's layout in its threadgroup
    /// memory, which [`Limit::ThreadgroupMemory`] counts with the threadgroup memory lengths. An
    /// encoder that never calls it runs 1 by 1, as Metal's does; a dispatch of a kernel that
    /// reaches no imageblock does not read it. The size is a specialization constant of the
    /// pipeline, as a threadgroup memory length is: a kernel's first dispatch at a size it has
    /// not run makes its `VkPipeline` and waits for it
    /// ([`Metrics::first_use_variant_waits`](crate::Metrics::first_use_variant_waits)), where
    /// Metal's makes nothing.
    ///
    /// Err: [`Refusal::ImageblockSize`] for a width or a height that is not a power of two, or
    /// more than 1024 cells.
    pub fn set_imageblock_size(&mut self, width: u32, height: u32) -> Result<(), Error> {
        imageblock_checked([width, height])?;
        if self.imageblock != [width, height] {
            self.imageblock = [width, height];
            self.last = None;
        }
        Ok(())
    }

    /// `useResource:usage:` (`useResources:count:usage:` is a loop of it): the resource joins every
    /// later dispatch's accesses. The command buffer keeps the buffer or the texture until it
    /// retires.
    ///
    /// A `R10UnormX6` or `RG10UnormX12` texture a kernel reaches through its resource ID is read
    /// and written as Metal's only where the ID holds the texture's word
    /// ([`Texture::gpu_resource_id`](crate::Texture::gpu_resource_id), docs/RESOURCE-ID.md): the
    /// kernel finds the format there. An ID that holds the index alone names no format, so the
    /// kernel reaches the texture's unsigned image as a `float` one, which Vulkan leaves
    /// undefined; the runtime does not see the ID, and refuses nothing.
    ///
    /// A usage that writes a texture, or a view of one, made for shader writes with no storage
    /// element (not a multisampled one, which Metal's shaders only read) makes every later dispatch of the encoder whose kernel may reach a texture through
    /// its storage image beyond its bound slots (an argument buffer's `access::write` or
    /// `access::read_write` texture, a resource ID) [`Gap::StorageElement`], with no slot: Metal
    /// writes such a texture there, and the runtime would drop the writes. A kernel with no such
    /// access dispatches. [`use_heap`](Self::use_heap) declares no write and finds nothing.
    ///
    /// An indirect command buffer's records are kept and declare no access, as a heap's block
    /// ([`use_heap`](Self::use_heap)): a kernel reaches them through an address outside its
    /// slots, which orders against every write since the last barrier. One declared with a usage
    /// that writes takes what the encoder's kernels encode of its commands that no command's record
    /// holds, a dispatch's threadgroup size and a draw's primitive type among it, for every
    /// execution encoded after it. A kernel that copies commands
    /// (`compute_command::copy_command`, `render_command::copy_command`) copies what the commands of
    /// every buffer the encoder declares hold of it, whatever the usage: declare the buffers it
    /// copies from.
    ///
    /// A texture of `Memoryless` storage, of any usage, declares nothing, answers `Ok`, and fails
    /// the command buffer with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource), as
    /// plain Metal's `useResource:` of one does.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's resource; for an
    /// indirect command buffer, as [`dispatch_threadgroups`](Self::dispatch_threadgroups) of what a
    /// kernel the encoder dispatched before encodes.
    pub fn use_resource(
        &mut self,
        resource: Resource<'_>,
        usage: ResourceUsage,
    ) -> Result<(), Error> {
        if let Resource::IndirectCommandBuffer(commands) = resource {
            let building = recording(&mut self.building);
            let written = self.declared.commands_written();
            match usage.access().is_some_and(|access| access.writes()) {
                true => written.declare(building, commands)?,
                false => written.declare_read(building, commands)?,
            }
        }
        let building = recording(&mut self.building);
        // SAFETY: the encoder's declarations hold the borrow, and they end before its command
        // buffer commits.
        let Some(added) = (unsafe { self.declared.add(building, resource, usage) })? else {
            return Ok(());
        };
        let older = self.declared.add_older(resource, added.resource.1);
        // A declaration that adds nothing to those made leaves the next dispatch's facts as they
        // are.
        if added.changed || older {
            self.changed();
        }
        Ok(())
    }

    /// `useHeap:` (`useHeaps:count:` is a loop of it), for the heap whose memory is block `heap`:
    /// a [`HeapRange`](crate::HeapRange)'s block, or the block a placement heap's buffers sit in.
    /// The command buffer keeps the block until it retires, as it keeps a buffer, and so its
    /// block, for [`use_resource`](Self::use_resource), so a heap the consumer gives back while the work
    /// runs stays valid under it. Metal states no retention for `useHeap:`; keeping is the safe
    /// reading. It declares no access of its resources but the reads below: a dispatch touches its bound slots and the `use_resource`
    /// declarations, and a kernel that reaches a heap's resources through addresses outside its
    /// slots already orders against every write since the last barrier, and every dispatch that
    /// writes after it before the next barrier orders against it. It is a read of each texture
    /// of the heap placed over another resource's bytes and not yet moved from the undefined
    /// layout it is made in (`crate::alias`), which a kernel may reach next through an address:
    /// its move goes here, after every earlier command of the command buffer that read the bytes
    /// it may change. It is a declared read, too, of each texture made before it over a buffer
    /// placed in the heap ([`Device::new_heap_buffer`](crate::Device::new_heap_buffer)) that takes
    /// copies of the buffer's bytes, one in an image of its own
    /// ([`Buffer::new_texture`](crate::Buffer::new_texture)) or a tiled one, so the dispatches after
    /// it find the bytes there.
    ///
    /// Err: [`Error::NoSuchBlock`] for a number no handle names.
    pub fn use_heap(&mut self, heap: BlockId) -> Result<(), Error> {
        let building = self.building();
        let block = building.device.block(heap)?;
        building.keep_block(&block);
        building.declare_heap(heap)?;
        self.heaps = true;
        let building = recording(&mut self.building);
        // SAFETY: as in `use_resource`.
        if unsafe { self.declared.add_heap(building, heap) }.0 {
            self.changed();
        }
        Ok(())
    }

    /// `memoryBarrierWithScope:` and `memoryBarrierWithResources:count:`: one global memory
    /// barrier either way, before the next dispatch.
    pub fn memory_barrier(&mut self) {
        self.building().owe(Owed::Other);
    }

    /// `updateFence:`: encoders that wait on `fence` after this one, of any queue, see what this
    /// encoder and the ones before it wrote. It records nothing ([`Fence`]): its barrier at the
    /// end already reaches every command submitted after it.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's fence.
    pub fn update_fence(&mut self, fence: &Fence) -> Result<(), Error> {
        fence.check(&self.core)?;
        self.building().fences().update(fence);
        Ok(())
    }

    /// `waitForFence:`: this encoder sees what the encoders up to each update of `fence`
    /// submitted before it wrote, of any queue. It records nothing ([`Fence`]): the barrier at the
    /// end of each already orders them.
    ///
    /// Err: as [`update_fence`](Self::update_fence).
    pub fn wait_for_fence(&mut self, fence: &Fence) -> Result<(), Error> {
        fence.check(&self.core)?;
        self.building().fences().wait(fence);
        Ok(())
    }

    /// `barrierAfterQueueStages:beforeStages:`, which takes no stages here: the encoder's later
    /// dispatches run after the queue's work encoded before the encoder, whatever its stages. It
    /// records nothing, as the runtime orders every encoder after that work already, all stages
    /// after all stages. An encoder that wrote owes one global barrier at its end, which the next
    /// command records ([`end_encoding`](Self::end_encoding)); a `Serial` encoder's dispatch takes
    /// one where it reads or writes what was written since the last, or writes what was read (the
    /// sets carry across the command buffer's encoders), and a `Concurrent` encoder begins with
    /// one where anything was read or written since the last; a render pass ends with one,
    /// recorded or owed to the next command, and so does each blit command that reads or writes
    /// memory; and each of the command buffer's Vulkan command buffers ends with one, so the work
    /// of earlier command buffers, of this queue or another (each goes to the device's one
    /// `VkQueue`), runs before it. Metal's stage masks narrow the wait; this one never waits for
    /// less.
    pub fn barrier_after_queue_stages(&mut self) {}

    /// `dispatchThreadgroups:threadsPerThreadgroup:`.
    ///
    /// A count above the device's `maxComputeWorkGroupCount` is split into dispatches within it,
    /// each reading Metal's whole grid from its region.
    ///
    /// A kernel that writes no memory (`PipelineInterface::writes_memory`) has no effect a program
    /// can observe: once the threadgroup size and the bound buffers' alignment are checked, its
    /// dispatch, direct or indirect, records nothing, binds nothing and reads no indirect buffer
    /// ([`Metrics::dispatches_without_effects`](crate::Metrics::dispatches_without_effects)).
    ///
    /// A threadgroup that is not whole subgroups of a kernel whose tier runs only whole ones (32
    /// threads where each SIMD group is a 32-lane cluster of a 64-lane subgroup included) runs
    /// the kernel's emulated-SIMD-group module, which its state's make lowered.
    ///
    /// Err: [`Refusal::NoPipeline`]; [`Refusal::ThreadgroupSize`] past Metal's limit for the
    /// kernel; [`Limit::ThreadgroupThreads`] within it and past this device's;
    /// [`Refusal::BufferOffsetAlignment`] for a buffer the kernel reaches bound off the alignment
    /// its function holds it to, which nothing records (a function kernel's argument of 8 or 16
    /// bound at a multiple of 4 runs on its kernel's variant that holds it to 4);
    /// [`Gap::SwizzledReadWrite`]; [`Gap::OpenClLineTexture`]; [`Refusal::TextureUsageAtSlot`]
    /// for a texture the kernel's slot reaches whose usage lacks what the kernel's access there
    /// asks; [`Gap::BicubicTexels`];
    /// [`Limit::LevelElements`] where no run of level elements holds a texture of several levels
    /// the kernel writes or reads at a level other than the constant 0;
    /// [`Limit::ThreadgroupMemory`], the imageblock's cells at the size
    /// [`set_imageblock_size`](Self::set_imageblock_size) set counted with the lengths;
    /// [`Limit::DispatchPieces`] for a grid cut into more than 1,048,576 on this device;
    /// [`Gap::PartialSimdgroups`] for a threadgroup that is not whole SIMD groups of a kernel
    /// whose tier needs them and that has no emulated module; [`Limit::MemoryAllocations`] where the parameter ring needs a block past the device's
    /// allocation count; [`Error::Vulkan`] where the pipeline's compile, the ring or recording
    /// fails.
    pub fn dispatch_threadgroups(
        &mut self,
        threadgroups_per_grid: [u32; 3],
        threads_per_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let grid = Direct::of_threadgroups(threadgroups_per_grid, threads_per_threadgroup);
        self.dispatch_direct(grid, threads_per_threadgroup)
    }

    /// `dispatchThreads:threadsPerThreadgroup:`: the threadgroups the grid's threads fill, the
    /// last along an axis running only the threads left, with the grid's extent a parameter of
    /// the kernel. A kernel that observes its threadgroup partition runs a grid that is not a
    /// whole number of threadgroups on its partial-threadgroups variant, and a whole one on its
    /// plain module, as it runs [`dispatch_threadgroups`](Self::dispatch_threadgroups).
    ///
    /// Err: as [`dispatch_threadgroups`](Self::dispatch_threadgroups);
    /// [`Gap::PartialThreadgroups`] for such a grid of a kernel whose partial-threadgroups
    /// variant the translator refused, or at a threadgroup that is not whole subgroups of a kernel
    /// whose tier runs only whole ones.
    pub fn dispatch_threads(
        &mut self,
        threads_per_grid: [u32; 3],
        threads_per_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        let grid = Direct::of_threads(threads_per_grid, threads_per_threadgroup);
        self.dispatch_direct(grid, threads_per_threadgroup)
    }

    /// `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`:
    /// `vkCmdDispatchIndirect` on the buffer, which counts as a read. The GPU reads the counts;
    /// the runtime never does, so a count above the device's limit is not refused (a known gap).
    ///
    /// Err: as [`dispatch_threadgroups`](Self::dispatch_threadgroups); [`Refusal::OtherDevice`];
    /// [`Refusal::IndirectOffset`] for an offset not a multiple of 4;
    /// [`Refusal::IndirectArgumentsPastEnd`] for one without 12 bytes after it in the buffer;
    /// [`Refusal::ArgumentPlace`] for arguments at a byte of the buffer's block's allocation that
    /// is not a multiple of 4, as a buffer placed at such a byte has.
    pub fn dispatch_threadgroups_with_indirect_buffer(
        &mut self,
        buffer: &Buffer,
        offset: u64,
        threads_per_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        check_arguments(self.building().device.core(), buffer, offset, 12)?;
        self.dispatch::<false>(Grid::Indirect(buffer, offset), threads_per_threadgroup)
    }

    /// For the device tests: the slots of the encoder's argument table that hold something, and
    /// where the tables lie.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn tables_for_test(&self) -> (usize, usize) {
        let tables: &[Tables; TABLES] = &self.tables;
        (
            self.table().bound() + self.past.slots().map_or(0, Slots::len),
            std::ptr::from_ref(tables) as usize,
        )
    }

    /// `endEncoding`: an encoder that wrote anything owes one barrier, which the next command or
    /// the segment's end records.
    pub fn end_encoding(mut self) {
        self.end();
    }

    fn end(&mut self) {
        if let Some(building) = self.ended() {
            self.command_buffer.close_encoder(building);
        }
    }

    /// Ends the encoder, of the executions left (`crate::deferred`), and answers what it recorded
    /// into. The end of each one's segment ordered what it wrote.
    pub(crate) fn into_building(mut self) -> Box<Building> {
        self.wrote = false;
        self.ended().expect("an open encoder")
    }

    /// Ends the encoder. What it recorded into, `None` where it had ended.
    // Inlined: a program's encoder is made and ended with no call between.
    #[inline(always)]
    fn ended(&mut self) -> Option<Box<Building>> {
        let mut building = self.building.take()?;
        if self.wrote {
            building.owe(Owed::EncoderEnd);
        }
        // The images its dispatches sampled go home. The segment that moved them records
        // still, but where a later dispatch began another and the device had no memory for it:
        // that dispatch answered the error, and nothing can record here either.
        let back: Vec<_> = self.away.back().collect();
        let _ = building.move_images(&back);
        self.tables[0].clear();
        if !self.past.is_empty() {
            self.past.clear();
        }
        // SAFETY: an encoder ends once, `building` taken above, and uses neither after it.
        let (tables, parameters) =
            unsafe { (self.tables.give_back(), self.parameters.give_back()) };
        let kept = building.gpu_kept();
        (kept.tables, kept.parameters) = (Some(tables), Some(parameters));
        Some(building)
    }

    /// The slot of buffer index `index`.
    fn slot(&self, index: u32) -> Result<usize, Error> {
        if index < BUFFER_SLOTS {
            Ok(index as usize)
        } else {
            Err(Error::Refused(Refusal::BufferIndex { index }))
        }
    }

    /// Whether an execution may be recorded at the commit (`crate::deferred`): nothing the encoder
    /// declared, or bound where its commands use that (`bound`), orders them against others or moves
    /// an image for them, but as the end of a segment does.
    pub(crate) fn may_defer(&mut self, bound: bool) -> bool {
        let declared = &self.declared;
        let table = !bound || self.table().samples_away == 0;
        let plain = table
            && !declared.samples_away
            && declared.unstored_write.is_none()
            && self.away.back().next().is_none();
        let copies = self.core.counters.live(Gauge::ManagedOvers) > 0;
        let building = recording(&mut self.building);
        plain && !copies && !building.aliased() && !building.copies_over()
    }

    /// Dispatches `grid` at threadgroup size `size`: by the last dispatch's facts alone where it
    /// can ([`dispatch_again`](Self::dispatch_again)), else whole.
    // Inlined: its two callers each build the grid, and a call of its own would copy it once more.
    #[inline(always)]
    fn dispatch_direct(&mut self, grid: Direct, size: [u32; 3]) -> Result<(), Error> {
        if self.facts.filled {
            if self.facts.plain.is_none() {
                self.facts.plain = Some(self.plain());
            }
            if self.facts.plain == Some(true) && self.dispatch_again(&grid, size)? {
                return Ok(());
            }
        }
        self.dispatch::<false>(Grid::Direct(grid), size)
    }

    /// Dispatches `grid` at threadgroup size `size`: where `COMMANDS`, it is commands of an
    /// indirect command buffer, each of the run, whose content reads its command's record. A
    /// function of its own, so that no other dispatch asks which it is.
    pub(crate) fn dispatch<const COMMANDS: bool>(
        &mut self,
        grid: Grid<'_>,
        size: [u32; 3],
    ) -> Result<(), Error> {
        let Some(pipeline) = &self.pipeline else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let commands = match grid {
            Grid::Commands(commands) if COMMANDS => Some(commands),
            _ => None,
        };
        let table = (commands.and_then(|commands| commands.table)).unwrap_or(&self.tables[0]);
        let state = &pipeline.inner;
        let inner = &state.compiled;
        let max = inner.whole.interface.max_total_threads;
        size_checked(&inner.whole.interface, size)?;
        // A kernel that uses a texture slot holding a texture of `Memoryless` storage: plain
        // Metal fails the command buffer, and the dispatch records nothing.
        if table.memoryless != 0
            && (inner.whole.interface.usages.iter())
                .any(|&(slot, _)| table.memoryless >> slot & 1 == 1)
        {
            recording(&mut self.building).invalid_resource();
            return Ok(());
        }
        // A kernel that may reach a 4:2:2 texture through a handle runs its content for one while
        // one lives in its queue's program, and so for a texture held in two planes, one of
        // `BGR10_XR_sRGB`, one of another extended-range format and, where it may write one too, a
        // padded 10-bit plane: a change of any decides the content again, but for the last
        // extended-range one's end, as a draw's does. One that may write a texture through a handle
        // runs its content for one written through its storage alias once one is declared written.
        let interface = &inner.whole.interface;
        // One that may read a texture buffer through a handle looks its swizzle up while one that has
        // one lives.
        let handles = (interface.through_handles()).at_border(!self.facts.edgeless);
        let mut kinds = Kinds::default();
        // Whether the content that runs asks for more than lives (`Metrics::kept_asking_runs`).
        let mut kept = false;
        if handles.any() {
            let aliased = self.declared.alias_write.is_some();
            kinds = Kinds::reached(&self.program, handles, aliased);
            if !kinds.reads_under(self.facts.chroma.kinds, false) {
                let asked = Chroma::handles(kinds.extended(kinds.maps() || state.extended()));
                kept = state.serving(asked) == Some(self.facts.chroma);
                if !kept {
                    self.facts.find_again();
                }
            }
        }
        // Every module of a state is the same function, with the same arguments and alignments,
        // so the whole module answers this check and the next, once after each change, and the
        // module that runs answers for itself below, where it is another; a buffer bound at a
        // multiple of 4 below its argument's alignment is the variant's below.
        if !COMMANDS && !self.facts.aligned {
            if let Some(facts) = facts_without_textures(&self.core, table, state)? {
                self.facts = DispatchFacts {
                    fixed: !self.past.is_empty(),
                    ..facts
                };
            }
        }
        if !self.facts.aligned {
            // The content that runs is chosen again, so the facts of its module, and with them
            // what the last dispatch left, are found again below.
            (self.facts.looked, self.facts.module, self.facts.plain) = (true, None, None);
            let (nil, words) = check_alignments(&self.core, table, &inner.whole.interface, true)?;
            self.facts.nil = nil;
            let interface = &inner.whole.interface;
            // Each texture the kernel's slots reach, of the usage its access there asks.
            for (slot, usage) in asked(table, interface, &interface.usages) {
                if let Some(texture) = table.texture(slot) {
                    check_usage(Stage::Kernel, slot, usage, texture)?;
                }
            }
            // A 1D texture bound for a kernel of OpenCL mode, which reads each 1D image as the 2D
            // texture Apple's OpenCL binds for it and never a 1D one.
            if interface.open_cl_mode {
                for &(slot, _) in &interface.textures {
                    if let Some(texture) = table.texture(slot) {
                        let line = matches!(
                            texture.descriptor().texture_type,
                            crate::TextureType::Type1D | crate::TextureType::Type1DArray
                        );
                        if line {
                            return Err(Error::Unsupported(Gap::OpenClLineTexture { slot }));
                        }
                    }
                }
            }
            // A bicubic sample's texture, of a format the filter's treatment is known for.
            for field in &interface.texture_fields {
                if let FieldValue::BicubicTexels(slot) = field.value {
                    if let Some(texture) = table.texture(slot) {
                        check_bicubic(slot, texture)?;
                    }
                }
            }
            // What the kernel's content depends on in the textures bound, in one walk:
            // - the texture slots the kernel writes, or reads as storage, that are bound to a
            //   texture written through its storage alias, which its variant declares as the alias
            //   and converts at, or that it reads as storage where the device reads the texture's
            //   format under a declaration of a format alone, which its variant makes, or where the
            //   texture is swizzled, whose swizzle its variant applies; with the first's gap, where
            //   the state has no variant;
            let mut aliases = Vec::new();
            let mut first = None;
            // - the texture slots bound to a 4:2:2 texture, to one held in two planes or to one of
            //   `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, which only a content lowered for it reads as Metal's texels;
            let (mut slots, mut planes) = (0u128, 0u128);
            let mut undecoded = None;
            // - whether the content maps an extended-range texture's codes: the state's own does,
            //   or a slot the kernel reads as `float` is bound to one, or it may reach one through a
            //   handle while one lives. A kernel the consumer compiled holds the map;
            let mut extended = state.extended() || kinds.maps();
            // - whether a slot it writes is bound to a view through its image's extended usage;
            let mut extended_view = false;
            // - the first slot bound to a texture buffer that reads through a swizzle, which the
            //   content looks up;
            let mut swizzled = None;
            // - whether one held in two planes is of an `_sRGB` format;
            let mut srgb_planes = false;
            // - whether one the kernel samples or reads is of an extended-range format, whose
            //   border the content maps where a sampler reads one;
            let mut codes = false;
            // - and the slots whose textures have rows and lie over a Managed buffer's device copy.
            let mut managed_rows = 0u128;
            for (slot, access) in asked(table, interface, &interface.textures) {
                let Some(texture) = table.texture(slot) else {
                    continue;
                };
                let read = interface.storage_reads.contains(&slot);
                if read {
                    check_read_planes(slot, texture)?;
                }
                if access != Access::Read || read {
                    let alias = (texture.alias()).or(texture.read_form().filter(|_| read));
                    let form = SlotForm {
                        slot,
                        alias: alias.map(|alias| alias.form),
                        swizzle: texture.storage_swizzle().filter(|_| read),
                    };
                    if form.swizzle.is_some() {
                        first.get_or_insert(Error::Unsupported(Gap::SwizzledReadWrite { slot }));
                    }
                    if form.alias.is_some() || form.swizzle.is_some() {
                        aliases.push(form);
                    }
                    if alias.is_some() {
                        first = first.or_else(|| {
                            (texture.storage_gap(true, read)).map(|gap| gap.refused(Some(slot)))
                        });
                    } else {
                        // Its format's own answers, for the writes and reads declared without a
                        // format.
                        let formatless = interface.formatless.contains(&slot);
                        let writes = formatless && access.writes();
                        let gap = texture.storage_gap(writes, formatless && read);
                        if let Some(gap) = gap.filter(|_| read || !texture.discards_writes()) {
                            return Err(gap.refused(Some(slot)));
                        }
                    }
                } else if let Some(codes) = texture.sampled_codes() {
                    aliases.push(SlotForm {
                        slot,
                        alias: Some(codes),
                        swizzle: None,
                    });
                    first.get_or_insert_with(|| texture.conversion_gap());
                } else if texture.texel_swizzle().is_some() {
                    swizzled = swizzled.or(Some(slot));
                }
                let srgb = texture.xr_srgb();
                undecoded = undecoded.or(srgb.then(|| texture.descriptor().pixel_format));
                slots |= u128::from(srgb || texture.chroma_pairs()) << slot;
                planes |= u128::from(srgb || texture.two_plane()) << slot;
                srgb_planes |= texture.srgb_planes();
                if interface.extended_slots >> slot & 1 == 1 {
                    extended |= texture.codes();
                    codes |= texture.blends_codes();
                }
                extended_view |= access.writes() && texture.extended_view();
                let managed = texture.texel_rows().is_some() && texture.managed_over().is_some();
                managed_rows |= u128::from(managed) << slot;
            }
            let reads = || self.reads_a_border(table, interface);
            let program = &*self.program;
            let (borders, border) = handles.borders(program, codes, || codes_live(program), reads);
            let kinds = (kinds.srgb_planes(srgb_planes))
                .texels(swizzled.is_some())
                .borders(borders);
            let mut chroma = Chroma {
                slots: [slots, 0],
                planes: [planes, 0],
                kinds: match slots & planes {
                    0 => kinds.extended(extended),
                    both => {
                        let state = self.xr_srgb_state(both, interface);
                        let states = [state, XrSrgbState::default()];
                        kinds.sampled(states).extended(extended)
                    }
                },
            };
            self.facts.borderless = codes && !borders;
            self.facts.edgeless = !border;
            // The variant of those slots and of the buffers bound at a multiple of 4 below their
            // argument's alignment, which holds each to what its accesses need, as it checks. A
            // kernel the consumer compiled has none: its own module refuses such a buffer, and a
            // 4:2:2 texture it would read. The constant-space slots whose bound buffer no uniform
            // range holds, which the variant reaches through storage buffers
            // (`LoweringInputs::storage_constant_buffers`), but those bound below their argument's
            // alignment, which the variant reaches at their addresses.
            // The content that runs commands reaches every buffer at its address, held to 4 bytes.
            let constants = match commands {
                None => storage_constants(table, interface, self.core.bases) & !words,
                Some(_) => 0,
            };
            let words = if commands.is_some() { 0 } else { words };
            let off_place = words | constants != 0;
            let words = u64::from(words) | u64::from(constants) << 32;
            // The texture slots that take their textures' rows, which the content lowered for
            // texture rows reads, writes and sizes.
            let rows = self.rows_slots(interface);
            // Alone with what a handle reaches, a content the state holds already may serve.
            let alone = (words, rows) == (0, 0) && first.is_none() && commands.is_none();
            if let Some(held) = (alone && handles.any())
                .then(|| state.serving(chroma))
                .flatten()
            {
                kept = held != chroma;
                chroma = held;
            }
            self.facts.chroma = chroma;
            let made_for = MadeFor {
                words,
                aliases: Aliases {
                    slots: [first.as_ref().map_or(Vec::new(), |_| aliases), Vec::new()],
                },
                rows: rows != 0,
                records: commands.is_some(),
                ..MadeFor::of(chroma)
            };
            let other = chroma != Chroma::own(state.extended());
            let lowered = first.is_some() || words != 0 || other || rows != 0;
            self.facts.variant = match lowered || commands.is_some() {
                false => None,
                true => match state.variant(&made_for) {
                    Some(variant) => {
                        let variant = variant?;
                        check_alignments(&self.core, table, &variant.whole.interface, false)?;
                        Some(variant)
                    }
                    None if commands.is_some() => return Err(command_dispatch::unflagged()),
                    None => {
                        check_alignments(&self.core, table, interface, false)?;
                        if chroma.four_two_two() {
                            return Err(Error::Unsupported(Gap::ChromaPairsUse {
                                cause: ChromaPairsGap::CompiledFunction,
                            }));
                        }
                        if let Some(pixel_format) = (kinds.padded())
                            .then(|| live_padded_plane(&self.program))
                            .flatten()
                        {
                            return Err(crate::texture::unconverted(pixel_format));
                        }
                        if chroma.two_plane() {
                            return Err(Error::Unsupported(Gap::TwoPlaneUse {
                                cause: TwoPlaneGap::CompiledFunction,
                            }));
                        }
                        if chroma.xr_srgb() {
                            return Err(crate::texture::undecoded_xr_srgb(undecoded));
                        }
                        if let (true, Some(gap)) = (kinds.aliased(), self.declared.alias_write) {
                            return Err(gap.refused(None));
                        }
                        if kinds.has_texels() {
                            return Err(crate::texture::unswizzled(swizzled));
                        }
                        match first {
                            Some(error) => return Err(error),
                            None => None,
                        }
                    }
                },
            };
            // A texture declared written with no storage element, which the kernel may reach
            // through its storage image beyond its slots.
            if let (true, Some(gap)) = (interface.unbound_storage, self.declared.unstored_write) {
                return Err(gap.refused(None));
            }
            // The run of level elements of each texture the kernel writes or reads at a level
            // other than the constant 0, or through its storage alias, which the push of the
            // content that runs names.
            let ran = (self.facts.variant.as_deref()).map_or(interface, |v| &v.whole.interface);
            // A content lowered for texture rows runs where `rows` holds a slot: each of its
            // rows-capable slots pushes its word, which names the rows where the slot takes them.
            self.facts.rows = match &self.facts.variant {
                Some(variant) if rows != 0 => rows & variant.whole.interface.rows,
                _ => 0,
            };
            // The slots each dispatch looks at again: whose textures have rows but whose images the
            // kernel uses, over a Managed buffer's device copy, which their binding did not mark
            // (`Building::lend_slot_texture`), and whose textures it samples out of their home
            // layout.
            let away = match table.samples_away {
                0 => 0,
                held => (interface.textures.iter())
                    .fold(0, |slots, &(slot, _)| slots | held & 1 << slot),
            };
            self.facts.again = (managed_rows | away) & !self.facts.rows;
            let mut levels = false;
            for field in &ran.texture_fields {
                match field.value {
                    FieldValue::TextureLevelBase(slot) => {
                        if let Some(texture) = table.texture(slot) {
                            let read = interface.storage_reads.contains(&slot);
                            texture.hold_levels(LevelViews::Own, read, slot)?;
                        }
                        levels = true;
                    }
                    FieldValue::TextureWordBase(slot) => {
                        if let Some(texture) = table.texture(slot) {
                            texture.hold_levels(LevelViews::Words, false, slot)?;
                        }
                        levels = true;
                    }
                    FieldValue::TextureLevels(_) => levels = true,
                    // Those of each texture it may reach through a handle: declared, or bound where
                    // a choice takes a slot's beside an argument buffer's.
                    FieldValue::HandleLevels | FieldValue::HandleWords => {
                        let views = match field.value {
                            FieldValue::HandleWords => LevelViews::Words,
                            _ => LevelViews::Own,
                        };
                        self.declared.name_levels(views)?;
                        for &(slot, _) in &ran.usages {
                            if let Some(texture) = table.texture(slot) {
                                texture.name_levels(views)?;
                            }
                        }
                    }
                    _ => {}
                }
            }
            self.facts.levels = levels;
            self.facts.extended = extended_view;
            // A variant's content runs in place of the state's, kept by the command buffer.
            if let Some(variant) = &self.facts.variant {
                recording(&mut self.building).hold_content(variant);
            }
            self.facts.aligned = true;
            self.facts.fixed = off_place || !self.past.is_empty();
        }
        let variant = self.facts.variant.as_deref();
        let prepared = COMMANDS && self.prepared;
        if self.facts.again != 0 && !prepared {
            let building = recording(&mut self.building);
            textures_again(building, table, interface, self.facts.again)?;
        }
        let inner: &Compiled = variant.unwrap_or(inner);
        let core = &*self.core;
        let named = &core.arrays.tables;
        let limits = &core.limits;
        // A kernel that writes no memory has no effect a program can observe: once checked as
        // Metal checks it, the dispatch records nothing, binds nothing and reads no indirect
        // buffer.
        if !inner.whole.interface.has_effects {
            recording(&mut self.building).count(Metric::DispatchesWithoutEffects);
            return Ok(());
        }
        if kept {
            recording(&mut self.building).count(Metric::KeptAskingRuns);
        }
        // A dispatch of a content lowered for a 4:2:2 texture, or for one held in two planes.
        if variant.is_some() && self.facts.chroma.four_two_two() {
            recording(&mut self.building).count(Metric::ChromaLaunches);
        }
        if variant.is_some() && self.facts.chroma.two_plane() {
            recording(&mut self.building).count(Metric::TwoPlaneLaunches);
        }
        if let Grid::Indirect(buffer, _) = &grid {
            recording(&mut self.building).keep(buffer);
            if buffer.used() {
                self.over = true;
            }
        }
        let direct = match &grid {
            &Grid::Direct(direct) => Some(direct),
            Grid::Indirect(..) | Grid::Commands(_) => None,
        };
        // No thread runs: nothing is recorded, so a zero grid stays the kernel's mark of an
        // indirect dispatch.
        if direct.is_some_and(|direct| direct.groups.contains(&0)) {
            return Ok(());
        }
        let set = match commands {
            None => Sizes {
                lengths: &self.threadgroup_lengths,
                imageblock: self.imageblock,
            },
            Some(commands) => Sizes {
                lengths: &commands.dispatched.lengths,
                imageblock: commands.dispatched.imageblock,
            },
        };
        let need = Need::Dispatch(state.descriptor());
        let (choice, module, kernel) = match commands {
            None => decide(inner, direct, size, need)?,
            Some(commands) => decide_of(inner, commands.choose(&inner.form)?, size, need)?,
        };
        let Choice {
            local,
            nominal,
            direct,
            ..
        } = choice;
        let ragged = match commands {
            None => direct.is_some_and(|(_, _, ragged)| ragged),
            Some(commands) => commands.dispatched.ragged,
        };
        // A count past the device's limit on an axis is split, and so is one whose slots of the
        // private arena pass its budget (`crate::arena`): each piece starts at its first
        // threadgroup in Metal's grid, which its region carries. Counted before anything is marked.
        let invocations = || local.iter().map(|&n| u64::from(n)).product::<u64>();
        let mut limit = limits.max_group_count;
        let mut split = false;
        if let Some((_, groups, _)) = direct {
            if let Some(slot_bytes) = kernel.interface.private_arena {
                let budget = core.arena_budget();
                limit = arena::piece((groups, limit), invocations(), slot_bytes, budget);
            }
            split = pieces(groups, limit)? > 1;
        }
        // The module's words twin where a texture buffer held as words is bound where it reaches
        // one, and both where only a heap may come to hold one and the grid is stated.
        let run = kernel.binds_words(&self.program, self.heaps, |slot| {
            table.texture(slot).is_some_and(|t| t.held_as_words())
        });
        let words = run.twin(direct.is_some());
        let counted = direct.is_none() && kernel.interface.private_arena.is_some();
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        if words {
            core.counters.ran_twin();
        }
        // Commands of a run of none ([`prepare`](Self::prepare)) dispatch nothing.
        let prepares = commands.is_some_and(CommandRun::is_empty);
        let vk_pipeline = match self.last {
            _ if prepares => vk::Pipeline::null(),
            Some(last)
                if (
                    last.content,
                    last.module,
                    last.local,
                    last.words,
                    last.counted,
                ) == (inner.id, module, local, words, counted) =>
            {
                last.pipeline
            }
            _ => {
                let key = (inner.id, module.keyed(), local, counted);
                let twins = match kernel.bare_in_cells(key, limits.max_shared_memory) {
                    Some(twins) => twins,
                    None => {
                        let lengths = threadgroup_memory(
                            kernel,
                            set,
                            local,
                            (inner.static_length(), limits.max_shared_memory),
                        )?;
                        let variant = inner.dispatch_key(module, local, lengths, counted);
                        // A variant past the kernel's cells is held by the command buffer from
                        // its first dispatch, so no make evicts it while the command buffer is
                        // not retired.
                        let site = || inner.first_use(variant);
                        kernel.pipeline(core, variant, site, |listed| {
                            recording(&mut self.building).hold_variant(listed)
                        })?
                    }
                };
                self.twin = twins.of(true);
                twins.of(words)
            }
        };
        let mut twin = vk::Pipeline::null();
        if run == WordsRun::Heap {
            let building = recording(&mut self.building);
            building.count(Metric::HeapWordRuns);
            match words {
                true => building.count(Metric::TestedWordRuns),
                false => twin = self.twin,
            }
        }
        self.last = (!prepares).then_some(Last {
            content: inner.id,
            module,
            local,
            words,
            counted,
            pipeline: vk_pipeline,
        });
        let interface = &kernel.interface;
        if self.facts.module != Some(module) {
            // The data of the module that runs, each module's being its own (`crate::constants`).
            if let Some(constants) = &interface.constant_data {
                constants.hold(core)?;
            }
            // The nil buffer and the zero range where the module that runs reads them, which the
            // facts hold for the state's own module: each is one address, whichever asked.
            if !std::ptr::eq(interface, &state.compiled.whole.interface) {
                let ((nil, zero), _) = check_alignments(core, table, interface, false)?;
                let held = &mut self.facts.nil;
                *held = (held.0.max(nil), held.1.max(zero));
            }
            if interface.reaches_commands && !prepared {
                // What it encodes of commands that no record holds goes to each buffer it may
                // write, once for the facts: a buffer declared later takes it as it is.
                if !interface.encodes.is_empty() {
                    let building = recording(&mut self.building);
                    let written = self.declared.commands_written();
                    written.encode(building, &interface.encodes)?;
                }
                if interface.copies_dispatches {
                    let building = recording(&mut self.building);
                    self.declared.commands_written().copies(building)?;
                }
                if interface.copies_commands {
                    let building = recording(&mut self.building);
                    self.declared.commands_written().copies_draws(building)?;
                }
            }
            // Whether its bound slots reach a device copy or write Shared memory, and what they
            // write of either, once for the facts: the bindings are the same until they change,
            // which finds the facts again (`crate::coherence`, `crate::capture`).
            let building = recording(&mut self.building);
            let mut declared = &self.declared;
            if let Some(past) = self.past.reached() {
                past.declare(interface, declared, building)?;
                declared = &past.declared;
            }
            let (mut managed, mut images) = (declared.managed, false);
            let mut host = interface.writes_unbound || declared.host_write;
            for &(slot, access) in &interface.buffers {
                if let Some(buffer) = table.buffer(slot) {
                    managed |= buffer.held().1.is_some();
                    if access.writes() {
                        host |= buffer.is_shared();
                        building.wrote_buffer(buffer);
                    }
                }
            }
            for (through, access) in textures_through(table, self.facts.rows, interface) {
                managed |= over::is_managed(through, access);
                images |= over::managed_image(through);
                if access.writes() {
                    host |= over::is_shared(through);
                    building.wrote(through);
                }
            }
            (self.facts.managed, self.facts.host) = (managed, host);
            (self.facts.images, self.facts.turn) = (images, None);
            self.facts.module = Some(module);
            self.facts.filled = false;
            building.again = Again::default();
            // What the kernel may reach past its bound slots, once for the facts: the state is
            // the same until it changes, which finds the facts again, and an encoder records into
            // one command buffer (`CommandBuffer::reads_unbound`, `writes_unbound`).
            if interface.reads_unbound {
                building.note_reads_unbound();
            }
            if interface.writes_unbound {
                building.note_writes_unbound();
            }
            self.facts.plain = None;
        }
        if self.facts.refill != 0 {
            let moved = (self.facts.refill, self.facts.replaced);
            (self.facts.refill, self.facts.replaced) = (0, 0);
            if moved.1 != 0 {
                self.facts.turn = None;
            }
            let building = recording(&mut self.building);
            match self.facts.filled {
                true => {
                    let bound = (table, &core.bases);
                    (self.parameters).refill(building, interface, bound, moved);
                }
                false => building.replaced(table, interface, moved.1),
            }
        }
        let stage_in = match interface.stage_in_region {
            true => (self.stage_in_region).address(recording(&mut self.building))?,
            false => 0,
        };
        // A dispatch that reaches a buffer past the table reads the declarations with it
        // (`crate::past`), as one whose kernel reaches them all.
        let (past, declared) = match self.past.reached() {
            Some(past) => (Some(&past.slots), &mut past.declared),
            None => (None, &mut self.declared),
        };
        // The first commands of an execution alone wait for what was written before it.
        let waits = commands.is_none_or(CommandRun::waits);
        let accesses = Accesses::<COMMANDS> {
            table,
            declared: &declared.each,
            rows: self.facts.rows,
            indirect: match grid {
                Grid::Indirect(buffer, _) => Some((
                    [buffer.id(), buffer.tracked_id()],
                    buffer.older(),
                    buffer.span(),
                    BufferObject::object(buffer).placement(),
                )),
                Grid::Direct(_) | Grid::Commands(_) => None,
            },
            over: self.over,
            past: past.is_some(),
        };
        let (wrote, turned) = {
            let building = recording(&mut self.building);
            // The dispatch's segment marks what it does and takes the copies back owed to it, in
            // a new one past a signal.
            building.open_segment()?;
            // A kernel that may reach a resource no encoder call named holds every release
            // committed after this command buffer until it retires.
            if interface.reaches_unbound {
                building.reaches_unbound();
            }
            // Heap textures it writes that an alias's write left stale move from undefined first
            // (`crate::alias`).
            if building.aliased() && !prepared {
                building.move_images(&self.away.met())?;
                let apart = &mut declared.apart;
                building.places_past(apart, accesses.declared, |declared| {
                    accesses.places(interface, declared)
                })?;
            }
            // Textures over a buffer in an image of their own take their copies first
            // (`crate::over`): looked for where one is bound or declared, or such an image is
            // ahead of its buffer, and among the buffers it reaches only in the last, every one
            // taken back where the kernel reaches memory outside its resources.
            let unbound = interface.reads_unbound || interface.writes_unbound;
            let ahead = building.overs_ahead();
            let bound = table.copied != 0 || declared.copied;
            let looks = building.copies_over() && (bound || ahead);
            #[cfg(debug_assertions)]
            assert!(
                looks
                    || !accesses.overs(interface, false, false).any(|(reached, _)| {
                        matches!(reached, Reached::Texture(t) if over::copied(t))
                    }),
                "a dispatch that looks for no copy over a buffer reaches a texture that takes one"
            );
            if looks {
                let reached = accesses.overs(interface, unbound || ahead, false);
                building.overs_before(reached, unbound)?;
            }
            // An indirect dispatch's arguments are read from a Managed buffer's device copy, so
            // they take the copies back of textures over it first, as a binding of it does.
            if let Grid::Indirect(buffer, _) = &grid {
                if buffer.managed_overs().is_some() {
                    let mut sides = Sides::default();
                    building.managed_reach(*buffer, Access::Read, &mut sides.backs);
                    building.managed_sides(sides)?;
                }
            }
            // While no texture over a Managed buffer's device copy in an image of its own lives,
            // none owes a copy.
            let images = (self.facts.images || declared.images)
                && self.facts.turn != Some(building.managed_turn);
            let managed = (self.facts.managed || images) && !prepared;
            if managed && core.counters.live(Gauge::ManagedOvers) > 0 {
                self.facts.turn = Some(building.managed_turn);
                // A slot that reaches a Managed buffer's device copy, by the buffer, by a texture in
                // place over it or by a texture's rows, takes the copies back of the textures over it
                // first, and one that writes it owes them their copies in; one that writes such a
                // texture's image owes its copy back (`crate::over::ManagedOvers`). So does a
                // resource declared, as the kernel reaches those past its slots.
                let through = through(table, self.facts.rows, interface);
                let beyond = [
                    interface.reads_unbound || past.is_some(),
                    interface.writes_unbound || past.is_some(),
                    interface.writes_handles,
                ];
                let declared = declared_through(accesses.declared, beyond);
                let sides = building.managed_before(through.chain(declared));
                building.managed_sides(sides)?;
            }
            // The images it samples out of their home layout move first (`crate::away`).
            if (table.samples_away != 0 || declared.samples_away) && !prepared {
                let rows = self.facts.rows;
                sampled_away(
                    building,
                    &mut self.away,
                    (table, interface, rows),
                    accesses.declared,
                )?;
            }
            if !self.facts.filled {
                building.again.views = Likeness::Unknown;
            }
            let wrote = building.dispatch_hazards(self.serial, waits, interface, &accesses)?;
            building.overs_dispatched(interface, &accesses);
            // Marked after the hazards' barrier, which may have split the recording at a signal:
            // the mark is the dispatch's own segment's.
            if self.facts.host {
                building.wrote_host();
            }
            (wrote, building.unordered().turned())
        };
        self.wrote |= wrote;
        if let Some(commands) = commands.filter(|_| prepares) {
            commands.wrote(interface.writes_unbound);
            return Ok(());
        }
        let region = |base, threads, ragged| match ragged {
            true => nonuniform_region_bytes(base, threads, nominal),
            false => region_bytes(base, threads, nominal),
        };
        let refused = || Error::Refused(Refusal::ThreadgroupSize { size, max });
        let ids = &state.numbered.ids;
        // Where a slot's set-0 descriptor starts (`view`).
        let align = core.bases;
        let recorded = match (direct, grid) {
            (Some((threads, groups, ragged)), _) if !COMMANDS => {
                let arena = match interface.private_arena {
                    None => None,
                    Some(slot_bytes) => {
                        let piece = limit.iter().map(|&n| u64::from(n)).product::<u64>();
                        let need = piece * invocations() * u64::from(slot_bytes);
                        Some(slots(&self.core, recording(&mut self.building), need)?)
                    }
                };
                let mut first = true;
                let mut at = Some([0u32; 3]);
                while let Some(base) = at {
                    let count =
                        std::array::from_fn(|axis| limit[axis].min(groups[axis] - base[axis]));
                    let Some(region) = region(base, threads, ragged) else {
                        return Err(refused());
                    };
                    let address = arena.map_or(0, |(address, _)| address);
                    let regions = (&region, stage_in, [address, 0]);
                    self.parameters.fill(
                        (interface, self.facts.filled),
                        (table, (self.facts.nil, named), align, self.facts.rows),
                        past,
                        ids,
                        regions,
                    );
                    self.facts.filled = true;
                    let building = recording(&mut self.building);
                    // The piece reuses the slots the commands before it may have used:
                    // all but the first in a block the dispatch took new, which nothing
                    // reached before.
                    if let Some((_, fresh)) = arena {
                        if !(first && fresh) {
                            building.owe(Owed::ArenaPiece);
                        }
                        building.count(Metric::PrivateArenaPieces);
                    }
                    first = false;
                    let pipeline = (vk_pipeline, interface.arrays, interface.planes);
                    match twin == vk::Pipeline::null() {
                        true => building.record_dispatch(
                            core,
                            pipeline,
                            &mut self.parameters,
                            &Launch::Direct(count),
                        )?,
                        false => building.record_either(
                            core,
                            pipeline,
                            twin,
                            &mut self.parameters,
                            count,
                        )?,
                    }
                    at = match split {
                        true => next_piece(base, limit, groups),
                        false => None,
                    };
                }
                // The barriers before its pieces started the hazard sets again, and its later
                // pieces come after them: what the dispatch touches goes back in the sets.
                if arena.is_some() {
                    recording(&mut self.building).mark_dispatch(interface, &accesses);
                }
                Ok(())
            }
            (None, Grid::Indirect(buffer, offset)) if !COMMANDS => {
                let Some(region) = region([0; 3], [0; 3], false) else {
                    return Err(refused());
                };
                let (reached, at) = buffer.device_range();
                let mut launch = Launch::Indirect(reached, at + offset);
                let mut own = [0; 2];
                if let Some(slot_bytes) = interface.private_arena {
                    let building = recording(&mut self.building);
                    let (groups, address, fresh) =
                        counted_slots(&self.core, building, invocations(), slot_bytes)?;
                    if !fresh {
                        building.owe(Owed::ArenaPiece);
                    }
                    building.count(Metric::PrivateArenaPieces);
                    launch = Launch::Direct([groups, 1, 1]);
                    own = [address, BufferObject::gpu_address(buffer) + offset];
                }
                let regions = (&region, stage_in, own);
                let facts = (table, (self.facts.nil, named), align, self.facts.rows);
                self.parameters
                    .fill((interface, self.facts.filled), facts, past, ids, regions);
                self.facts.filled = true;
                let building = recording(&mut self.building);
                let pipeline = (vk_pipeline, interface.arrays, interface.planes);
                building.record_dispatch(core, pipeline, &mut self.parameters, &launch)?;
                // As behind a direct one's pieces.
                if interface.private_arena.is_some() {
                    building.mark_dispatch(interface, &accesses);
                }
                Ok(())
            }
            (None, Grid::Commands(commands)) if COMMANDS => {
                let building = recording(&mut self.building);
                let mut arena = (interface.private_arena)
                    .map(|slot_bytes| {
                        counted_slots(&self.core, building, invocations(), slot_bytes)
                    })
                    .transpose()?;
                let own = arena.map_or([0; 2], |(_, address, _)| [address, 0]);
                self.parameters.fill(
                    (interface, false),
                    (table, (self.facts.nil, named), align, self.facts.rows),
                    past,
                    ids,
                    (&[0; 32], 0, own),
                );
                self.parameters.command_fields(interface, commands);
                let pipeline = (vk_pipeline, interface.arrays, interface.planes);
                for (record, mut launch, counts) in commands.launches() {
                    self.parameters.command_record(interface, [record, counts]);
                    // Each reuses the slots of those before it, as a direct dispatch's pieces do.
                    if let Some((groups, _, fresh)) = &mut arena {
                        if !std::mem::take(fresh) {
                            building.owe(Owed::ArenaPiece);
                        }
                        building.count(Metric::PrivateArenaPieces);
                        launch = Launch::Direct([*groups, 1, 1]);
                    }
                    building.record_dispatch(core, pipeline, &mut self.parameters, &launch)?;
                }
                if arena.is_some() {
                    building.mark_dispatch(interface, &accesses);
                }
                Ok(())
            }
            _ => return Ok(()),
        };
        // What it records of its own ahead of its last piece may have taken the barrier behind the
        // turn, and that piece writes after it.
        if turned {
            recording(&mut self.building).unordered().turn();
        }
        if let Some(commands) = commands {
            commands.wrote(interface.writes_unbound);
        } else if recorded.is_ok() && self.serial && interface.writes_unbound {
            // A write through an address outside its resources conflicts with everything after
            // it: the barrier is owed once the dispatch is recorded, to the next command.
            recording(&mut self.building).owe(Owed::Unbound);
        }
        if recorded.is_ok() && matches!(module, Module::Emulated | Module::EmulatedPartial) {
            recording(&mut self.building).count(Metric::EmulatedSimdgroupDispatches);
        }
        if recorded.is_ok() && matches!(module, Module::Partial | Module::EmulatedPartial) {
            recording(&mut self.building).count(match ragged {
                true => Metric::PartialVariantRaggedGrids,
                false => Metric::PartialVariantWholeGrids,
            });
        }
        if recorded.is_ok() && self.facts.extended {
            recording(&mut self.building).count(Metric::ExtendedViewDispatches);
        }
        if recorded.is_ok() && self.facts.levels {
            recording(&mut self.building).count(Metric::LevelFieldCommands);
        }
        if recorded.is_ok() && self.facts.rows != 0 {
            recording(&mut self.building).count(Metric::RowsDispatches);
        }
        recorded
    }

    /// Whether a dispatch of the module the facts are of asks nothing that
    /// [`dispatch_again`](Self::dispatch_again) leaves to the whole [`dispatch`](Self::dispatch):
    /// it runs the state's own content, whole or in tiles, with no words twin, no private arena, no
    /// stage-in region and no ring block, so the grid's region alone is its own; it writes nothing
    /// through an address outside its resources and reaches no texture a live texture elsewhere
    /// decides the content for; and nothing bound or declared is looked at again at each dispatch:
    /// no `Memoryless` texture, none sampled out of its home layout, no device copy, no rows. All
    /// of it is the kernel's, or changes with the facts alone.
    fn plain(&self) -> bool {
        let (Some(pipeline), facts, table) = (&self.pipeline, &self.facts, self.table()) else {
            return false;
        };
        let interface = &pipeline.inner.compiled.whole.interface;
        let region = |field: &Field| {
            matches!(
                (field.value, field.place),
                (FieldValue::DispatchRegion, Place::Push(_))
            )
        };
        matches!(facts.module, Some(Module::Whole | Module::Tiles))
            && facts.variant.is_none()
            && !(facts.managed || facts.images || self.declared.images)
            && !(facts.extended || facts.levels)
            && (facts.rows | facts.again | table.memoryless | table.samples_away) == 0
            && !self.declared.samples_away
            && self.past.is_empty()
            && interface.has_effects
            && !interface.writes_unbound
            && !interface.through_handles().any()
            && interface.words.is_none()
            && interface.private_arena.is_none()
            && interface.block_len == 0
            && interface.own_fields.iter().all(region)
    }

    /// [`dispatch`](Self::dispatch) of `grid` at threadgroup size `size` by the encoder's last
    /// dispatch, whose facts are [`plain`](DispatchFacts::plain): only the grid, and buffers moved
    /// to other offsets or replaced by others of their memory, are new, and only what they change
    /// is worked out. It records what `dispatch` would, call for call.
    ///
    /// False where it leaves the dispatch to `dispatch`, with nothing recorded, counted or marked:
    /// at a grid of no threads, another module, a size whose pipeline is not in the kernel's cells
    /// or a grid past one `vkCmdDispatch`, where the segment opens, while a heap placement of the
    /// device takes part, where it may owe a copy of a texture over a buffer in an image of its
    /// own, and where `dispatch` refuses it but for its size.
    fn dispatch_again(&mut self, grid: &Direct, size: [u32; 3]) -> Result<bool, Error> {
        let Some(pipeline) = &self.pipeline else {
            return Ok(false);
        };
        let (state, core, table) = (&pipeline.inner, &*self.core, &self.tables[0]);
        let (inner, kernel) = (&state.compiled, &state.compiled.whole);
        let interface = &kernel.interface;
        debug_assert!(
            self.facts.aligned && self.plain(),
            "facts kept past a change"
        );
        size_checked(interface, size)?;
        let building = recording(&mut self.building);
        if grid.groups.contains(&0)
            || building.opens_command_buffer()
            || building.aliased()
            || (building.copies_over()
                && (table.copied != 0 || self.declared.copied || building.overs_ahead()))
        {
            return Ok(false);
        }
        let choice = chosen(&inner.form, Some(*grid), size);
        let (module, local) = (choice.module, choice.local);
        if self.facts.module != Some(module) {
            return Ok(false);
        }
        let last = (self.last)
            .filter(|last| (last.content, last.module, last.local) == (inner.id, module, local));
        // Threadgroups that are not whole SIMD groups run another module ([`decide_of`]). At the
        // last dispatch's size this one ran, and a tile is of as many threads whatever the grid,
        // so neither is asked again.
        if last.is_none() && module != Module::Tiles && short(interface, local).is_some() {
            return Ok(false);
        }
        #[cfg(debug_assertions)]
        {
            let need = Need::Dispatch(state.descriptor());
            let decided = decide(inner, Some(*grid), size, need).map(|(_, module, _)| module);
            assert!(
                matches!(decided, Ok(decided) if decided == module),
                "the module that runs is {decided:?}, not {module:?}"
            );
        }
        let Some((threads, groups, ragged)) = choice.direct else {
            return Ok(false);
        };
        let region = match ragged {
            true => nonuniform_region_bytes([0; 3], threads, choice.nominal),
            false => region_bytes([0; 3], threads, choice.nominal),
        };
        let most = core.limits.max_group_count;
        let (Some(region), true) = (region, (0..3).all(|axis| groups[axis] <= most[axis])) else {
            return Ok(false);
        };
        let vk_pipeline = match last {
            Some(last) => last.pipeline,
            None => {
                let key = (inner.id, module, local, false);
                let Some(twins) = kernel.bare_in_cells(key, core.limits.max_shared_memory) else {
                    return Ok(false);
                };
                twins.of(false)
            }
        };
        self.last = Some(Last {
            content: inner.id,
            module,
            local,
            words: false,
            counted: false,
            pipeline: vk_pipeline,
        });
        if self.facts.refill != 0 {
            let moved = (self.facts.refill, self.facts.replaced);
            (self.facts.refill, self.facts.replaced) = (0, 0);
            let bound = (table, &core.bases);
            (self.parameters).refill(building, interface, bound, moved);
        }
        let accesses = Accesses::<false> {
            table,
            declared: &self.declared.each,
            rows: 0,
            indirect: None,
            over: self.over,
            past: false,
        };
        self.wrote |= building.dispatch_hazards(self.serial, true, interface, &accesses)?;
        building.overs_dispatched(interface, &accesses);
        if self.facts.host {
            building.wrote_host();
        }
        for field in &interface.own_fields {
            self.parameters.put(field.place, &region);
        }
        #[cfg(debug_assertions)]
        self.parameters.check_kept(
            interface,
            (table, (self.facts.nil, &core.arrays.tables), core.bases, 0),
            None,
            &state.numbered.ids,
            (&region, 0, [0; 2]),
        );
        let pipeline = (vk_pipeline, interface.arrays, interface.planes);
        let launch = Launch::Direct(groups);
        building.record_dispatch(core, pipeline, &mut self.parameters, &launch)?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        DISPATCHED_AGAIN.set(DISPATCHED_AGAIN.get() + 1);
        Ok(true)
    }

    /// The texture slots of a kernel of `interface` that take the rows of their textures
    /// (`crate::texture::TexelRows`): each rows-capable slot (`TextureSlot::rows`) bound to a texture
    /// with rows whose use there they take (`TexelRows::takes`), but for a texture another slot the
    /// kernel reaches or a `use_resource` declaration names, a view of it included: one form per
    /// command per texture, as the copies over buffers track a texture by its image. A kernel that
    /// reaches textures through handles may reach, under `use_heap` alone, any texture of a heap,
    /// so none over a heap's buffer takes them there.
    // Inlined: both kinds of dispatch call it, and one caller alone would inline it.
    #[inline(always)]
    fn rows_slots(&self, interface: &Interface) -> u128 {
        if interface.rows & self.table().odd == 0 {
            return 0;
        }
        let texture = |slot: u32| self.table().texture(slot);
        let unnamed = self.heaps && interface.reaches_unbound;
        let mut taken = 0u128;
        for &(slot, access) in &interface.textures {
            let storage = interface.storage >> slot & 1 == 1;
            let takes = interface.rows >> slot & 1 == 1
                && (texture(slot).and_then(|t| t.texel_rows())).is_some_and(|(rows, buffer)| {
                    rows.takes(access, storage) && !(unnamed && buffer.heap().is_some())
                });
            taken |= u128::from(takes) << slot;
        }
        if taken == 0 {
            return 0;
        }
        // Whether a use outside the rows reaches the texture of `id`.
        let imaged = |id: u32| {
            (interface.textures.iter()).any(|&(slot, _)| {
                taken >> slot & 1 == 0 && texture(slot).is_some_and(|t| t.id() == id)
            }) || (self.declared.each.iter())
                .any(|(_, _, declared, ..)| declared.as_deref().is_some_and(|t| t.id() == id))
        };
        let mut rows = taken;
        for &(slot, _) in &interface.textures {
            if taken >> slot & 1 == 1 && texture(slot).is_some_and(|t| imaged(t.id())) {
                rows &= !(1u128 << slot);
            }
        }
        rows
    }
}

/// The address of a dispatch's slots of the private arena, `need` bytes of a block `building` keeps
/// (`crate::arena`), and whether the dispatch took the block new.
fn slots(core: &Arc<Core>, building: &mut Building, need: u64) -> Result<(u64, bool), Error> {
    let (block, fresh) = arena::take(core, need, core.arena_budget())?;
    building.keep_block(&block);
    building.count(Metric::PrivateArenaDispatches);
    Ok((block.memory.address, fresh))
}

/// The workgroups of `invocations` invocations each that share out the threadgroups counts the GPU
/// reads name, which the kernel reads at the address its dispatch pushes ([`arena::counted`]),
/// and, as [`slots`] answers, their slots of `slot_bytes` each.
fn counted_slots(
    core: &Arc<Core>,
    building: &mut Building,
    invocations: u64,
    slot_bytes: u32,
) -> Result<(u32, u64, bool), Error> {
    let max = core.limits.max_group_count[0];
    let groups = arena::counted(invocations, slot_bytes, core.arena_budget(), max);
    let need = u64::from(groups) * invocations * u64::from(slot_bytes);
    let (address, fresh) = slots(core, building, need)?;
    Ok((groups, address, fresh))
}

/// Metal's check of a dispatch's threadgroup `size` against a state's whole module `interface`,
/// then the device's.
pub(crate) fn size_checked(interface: &Interface, size: [u32; 3]) -> Result<(), Error> {
    let max = interface.max_total_threads;
    let total = total_count(size);
    if total == 0 || total > u64::from(interface.metal_max_total_threads) {
        return Err(Error::Refused(Refusal::ThreadgroupSize { size, max }));
    }
    if total > u64::from(max) {
        return Err(Error::Limit(Limit::ThreadgroupThreads { size, max }));
    }
    Ok(())
}

/// The first SIMD-group multiple of `interface`'s module that a workgroup of `local` is not whole
/// groups of.
pub(crate) fn short(interface: &Interface, local: [u32; 3]) -> Option<u32> {
    let threads = local.iter().map(|&axis| u64::from(axis)).product::<u64>();
    (interface.multiples.iter())
        .find(|&&multiple| !threads.is_multiple_of(u64::from(multiple.max(1))))
        .copied()
}

/// What a dispatch at threadgroup size `size`, direct over `direct` or indirect, of the content
/// `compiled` runs, decided once for the dispatch and for [`ComputePipelineState::prepare_dispatch`] (`need`): [`choose`]'s choice,
/// then its module: an observer's partial-threadgroups variant for a ragged grid, the emulated
/// variant for a threadgroup that is not whole groups of a module that runs only whole ones, and
/// for a ragged grid at a threadgroup that is not whole groups of the partial-threadgroups
/// variant, that variant on emulated SIMD groups, each lowered at the first such need
/// ([`Compiled::variant_kernel`]). An observer's whole grids, threadgroup dispatches and indirect
/// dispatches run its plain module.
pub(crate) fn decide<'a>(
    compiled: &'a Compiled,
    direct: Option<Direct>,
    size: [u32; 3],
    need: Need<'_>,
) -> Result<(Choice, Module, &'a Kernel), Error> {
    let choice = chosen(&compiled.form, direct, size);
    decide_of(compiled, choice, size, need)
}

/// [`choose`], each dispatch's first step.
#[inline(always)]
fn chosen(form: &Form, direct: Option<Direct>, size: [u32; 3]) -> Choice {
    match (form, direct) {
        // Nearly every dispatch: no choice but its tile, so none is handed over in memory.
        (Form::Tiled, Some(direct)) => tiles(direct.threads),
        _ => choose(form, direct, size),
    }
}

/// [`decide`]'s module and kernel of `choice`, of threadgroup size `size`.
// Inlined: each dispatch decides, and hands no choice over in memory.
#[inline(always)]
fn decide_of<'a>(
    compiled: &'a Compiled,
    choice: Choice,
    size: [u32; 3],
    need: Need<'_>,
) -> Result<(Choice, Module, &'a Kernel), Error> {
    let partial_threadgroups = |site: PartialThreadgroupsSite| {
        Error::Unsupported(Gap::PartialThreadgroups {
            threads_per_grid: choice.direct.map_or([0; 3], |(threads, ..)| threads),
            threads_per_threadgroup: size,
            site,
        })
    };
    let refused = |why: VariantRefusal| {
        partial_threadgroups(match why {
            VariantRefusal::Structure(cause) => PartialThreadgroupsSite::Structure { cause },
            VariantRefusal::Translator => PartialThreadgroupsSite::Translator,
        })
    };
    let whole = &compiled.whole;
    let kernel = match choice.module {
        Module::Partial => match compiled.variant_kernel(Module::Partial, need, refused)? {
            Some(partial) => partial,
            // Only the variant's lowering says which sizes it runs. A key's reader has the key of
            // both (`Compiled::dispatch_key`), and the whole module, which declares the
            // threadgroup arguments the key reads as they do and is never made under that key.
            None => return Ok((choice, Module::Partial, whole)),
        },
        _ => whole,
    };
    match short(&kernel.interface, choice.local) {
        None => Ok((choice, choice.module, kernel)),
        Some(width) if choice.module == Module::Partial => {
            let simd_groups = |_: VariantRefusal| {
                partial_threadgroups(PartialThreadgroupsSite::SimdGroups { width })
            };
            // For a key's reader of a variant not lowered yet, here and below, the module before
            // it stands in, as the whole one does above.
            let emulated = compiled.variant_kernel(Module::EmulatedPartial, need, simd_groups)?;
            Ok((choice, Module::EmulatedPartial, emulated.unwrap_or(kernel)))
        }
        Some(width) => {
            let partial_simdgroups = |_: VariantRefusal| {
                Error::Unsupported(Gap::PartialSimdgroups {
                    threads_per_threadgroup: size,
                    width,
                })
            };
            let emulated = compiled.variant_kernel(Module::Emulated, need, partial_simdgroups)?;
            Ok((choice, Module::Emulated, emulated.unwrap_or(kernel)))
        }
    }
}

/// What an encoder sets that sizes its dispatches' threadgroup memory: the threadgroup memory
/// lengths by index (`setThreadgroupMemoryLength:atIndex:`), and the imageblock size
/// (`setImageblockWidth:height:`).
#[derive(Clone, Copy)]
pub(crate) struct Sizes<'a> {
    pub(crate) lengths: &'a [(u32, u32)],
    pub(crate) imageblock: [u32; 2],
}

/// Metal's most cells of an imageblock (`setImageblockWidth:height:`), whatever the state.
const IMAGEBLOCK_CELLS: u64 = 1024;

/// An imageblock size as Metal's `setImageblockWidth:height:` takes it: each side a power of two,
/// at most [`IMAGEBLOCK_CELLS`] cells; else [`Refusal::ImageblockSize`].
pub(crate) fn imageblock_checked([width, height]: [u32; 2]) -> Result<(), Error> {
    let cells = u64::from(width) * u64::from(height);
    if width.is_power_of_two() && height.is_power_of_two() && cells <= IMAGEBLOCK_CELLS {
        Ok(())
    } else {
        Err(Error::Refused(Refusal::ImageblockSize { width, height }))
    }
}

/// What a kernel's `VkPipeline` specializes of its threadgroup memory beside its own: the lengths
/// of its threadgroup arguments, each rounded up as [`threadgroup_memory`] says, in the order of
/// `Interface::threadgroups`, held inline (a kernel takes at most [`BUFFER_SLOTS`], the indices
/// `setThreadgroupMemoryLength:atIndex:` takes, as its state's make refuses a module with more),
/// and its explicit imageblock's size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Lengths {
    words: [u32; BUFFER_SLOTS as usize],
    count: u8,
    /// The imageblock's width and height where the kernel reaches an explicit imageblock, else 0
    /// by 0: a kernel that reaches none has one pipeline whatever size the encoder set.
    pub(crate) imageblock: [u32; 2],
}

impl Lengths {
    /// `count` lengths of 0: a kernel's threadgroup arguments, none of which the encoder set.
    pub(crate) fn zeros(count: usize) -> Lengths {
        Lengths {
            words: [0; BUFFER_SLOTS as usize],
            count: count.min(BUFFER_SLOTS as usize) as u8,
            imageblock: [0; 2],
        }
    }

    /// One length for each threadgroup argument.
    pub(crate) fn as_slice(&self) -> &[u32] {
        &self.words[..usize::from(self.count)]
    }
}

/// The step a threadgroup memory length is rounded up to where the device's limit leaves room:
/// AMD's GFX7 to GFX12 hand a threadgroup its memory in steps of 512 bytes, which hide a program
/// whose kernel reaches a little past the length it sets (docs/runtime/COMPUTE-ENCODERS.md).
const THREADGROUP_STEP: u32 = 512;

/// The threadgroup memory lengths of `kernel`'s threadgroups, from the encoder's `set` (0 for an
/// index it set none at), with its imageblock's size where it reaches one. Each is rounded up to a
/// multiple of 16 bytes, as Metal takes one (`u32::MAX` past the largest, which no device takes),
/// and all are checked at workgroup `local` against the device's `max` bytes, the imageblock's
/// cells included; the refusal names the content's `static_length` ([`Compiled::static_length`]).
/// Then each is rounded up to a multiple of [`THREADGROUP_STEP`], where the sum of those is within
/// `max` too, else none is.
pub(crate) fn threadgroup_memory(
    kernel: &Kernel,
    set: Sizes<'_>,
    local: [u32; 3],
    (static_length, max): (u32, u32),
) -> Result<Lengths, Error> {
    let mut lengths = Lengths::default();
    for (word, &index) in (lengths.words.iter_mut()).zip(&kernel.interface.threadgroups) {
        let length = threadgroup_length(set.lengths, index);
        *word = length.checked_next_multiple_of(16).unwrap_or(u32::MAX);
        lengths.count += 1;
    }
    let imageblock = match kernel.interface.imageblock {
        Some(cell_bytes) => {
            lengths.imageblock = set.imageblock;
            let [width, height] = set.imageblock.map(u64::from);
            width * height * u64::from(cell_bytes)
        }
        None => 0,
    };
    let threads = local.iter().map(|&axis| u64::from(axis)).product::<u64>();
    let count = usize::from(lengths.count);
    let bytes = |lengths: &[u32]| (kernel.interface.memory).bytes(lengths, imageblock, threads);
    stepped_lengths(&mut lengths.words[..count], bytes, max).map_err(|length| {
        Error::Limit(Limit::ThreadgroupMemory {
            length,
            max,
            static_length,
        })
    })?;
    Ok(lengths)
}

/// `lengths`, a threadgroup's memory arguments as the encoder set them (at most [`BUFFER_SLOTS`]),
/// each rounded up to a multiple of 16 bytes, as Metal takes one (`u32::MAX` past the largest,
/// which no device takes), then to a multiple of [`THREADGROUP_STEP`] where `bytes`, what the
/// threadgroup's memory takes with them, is within `max` with those too.
///
/// Err: `bytes` of the multiples of 16, past `max`.
pub(crate) fn stepped_lengths(
    lengths: &mut [u32],
    bytes: impl Fn(&[u32]) -> u64,
    max: u32,
) -> Result<(), u64> {
    let up = |length: u32, step| length.checked_next_multiple_of(step).unwrap_or(u32::MAX);
    for length in &mut *lengths {
        *length = up(*length, 16);
    }
    let least = bytes(lengths);
    if least > u64::from(max) {
        return Err(least);
    }
    let mut stepped = [0; BUFFER_SLOTS as usize];
    let stepped = &mut stepped[..lengths.len()];
    for (stepped, length) in stepped.iter_mut().zip(&*lengths) {
        *stepped = up(*length, THREADGROUP_STEP);
    }
    if !lengths.is_empty() && bytes(stepped) <= u64::from(max) {
        lengths.copy_from_slice(stepped);
    }
    Ok(())
}

/// The length `set` gives threadgroup memory index `index`, 0 where it gives none.
pub(crate) fn threadgroup_length(set: &[(u32, u32)], index: u32) -> u32 {
    (set.iter())
        .find(|(at, _)| *at == index)
        .map_or(0, |(_, length)| *length)
}

/// The recording an open encoder holds.
pub(crate) fn recording(building: &mut Option<Box<Building>>) -> &mut Building {
    building
        .as_deref_mut()
        .expect("an encoder holds its command buffer's recording until it ends")
}

/// An indirect command's `bytes` of arguments `offset` into `buffer`: `core`'s, at a multiple of 4
/// of the buffer and of its block's allocation, and inside the buffer.
pub(crate) fn check_arguments(
    core: &Arc<Core>,
    buffer: &Buffer,
    offset: u64,
    bytes: u64,
) -> Result<(), Error> {
    if !buffer.is_of(core) {
        return Err(Error::Refused(Refusal::OtherDevice));
    }
    let length = buffer.length();
    if offset % 4 != 0 {
        return Err(Error::Refused(Refusal::IndirectOffset { offset, length }));
    }
    if offset.checked_add(bytes).is_none_or(|end| end > length) {
        return Err(Error::Refused(Refusal::IndirectArgumentsPastEnd {
            offset,
            length,
            needed: bytes,
        }));
    }
    buffer.argument_place(offset, 4)?;
    Ok(())
}

/// The addresses of the runtime's own memory a launch's parameters hold, each 0 where they hold
/// none: the nil buffer's (`Ring::nil`) and the zero range's (`Ring::zero`).
type Owns = (u64, u64);

/// What a launch's parameters are filled from: its tables, the runtime's own memory they name, the
/// device's tables among it (`crate::index_tables`), how its bases are placed, and the slots that
/// take their textures' rows.
type Sources<'a> = (&'a Tables, (Owns, &'a IndexTables), Bases, u128);

/// [`check_alignment`] of each buffer bound in `slots` that `interface` reaches, its uniform views'
/// by their masks (`Interface::uniform_masks`), the nil buffer's address where one it reaches is
/// bound to nothing (`Ring::nil`), else 0, the zero range's where it checks a load (`Ring::zero`),
/// else 0; the device's tables it looks one up in are made.
/// A `set_bytes` copy is at a multiple of 16 in the ring, which every mask divides, and so is the
/// nil buffer. Where `words`, a buffer whose argument's alignment is 8 or 16, bound at a multiple of
/// 4 below it, is not refused: the mask of those slots, bit `i` slot `i`, which plain Metal runs,
/// each element at its own address (`LoweringInputs::word_bound_buffers`).
fn check_alignments(
    core: &Core,
    table: &Tables,
    interface: &Interface,
    words: bool,
) -> Result<(Owns, u32), Error> {
    let (mut nil, mut zero, mut bound) = (0, 0, 0);
    let mut check = |slot: u32, mask: u64| -> Result<(), Error> {
        match table.buffers.get(slot as usize) {
            Some(Bound::Buffer { buffer, offset, .. }) => {
                let at = buffer.gpu_address().wrapping_add(*offset);
                if at & mask == 0 {
                    return Ok(());
                }
                if words && mask > 3 && at & 3 == 0 {
                    bound |= 1 << slot;
                } else {
                    check_alignment(slot, mask, buffer, *offset)?;
                }
            }
            Some(Bound::Bytes(..)) => {}
            Some(Bound::Empty) | None => nil = core.ring.nil(core)?,
        }
        Ok(())
    };
    // A slot of set 0's, a storage view's pushed bind offset or a uniform view's mask: its
    // address is checked as a pushed one's, and nothing bound there is a null descriptor.
    let set0 = |slot: u32| table.buffer(slot).is_some();
    for field in &interface.fields {
        match field.value {
            FieldValue::BufferAddress { slot, mask } => check(slot, mask)?,
            FieldValue::BindOffset { slot, mask } if set0(slot) => check(slot, mask)?,
            FieldValue::ZeroAddress => zero = core.ring.zero(core)?,
            _ => {}
        }
    }
    for &(slot, mask) in &interface.uniform_masks {
        if set0(slot) {
            check(slot, mask)?;
        }
    }
    if interface.tables != 0 {
        index_tables::hold(core, interface.tables)?;
    }
    Ok(((nil, zero), bound))
}

/// The length of `set_bytes` data, which a shader reaches as it reaches a buffer argument's bytes:
/// at most [`MAX_BUFFER_LENGTH`](crate::MAX_BUFFER_LENGTH), so it fits a `u32`.
///
/// Err: [`Refusal::BufferTooLong`].
pub(crate) fn bytes_length(bytes: &[u8]) -> Result<u32, Error> {
    let length = bytes.len() as u64;
    match u32::try_from(length) {
        Ok(length) if u64::from(length) <= crate::MAX_BUFFER_LENGTH => Ok(length),
        _ => Err(Error::Refused(Refusal::BufferTooLong {
            length,
            max: crate::MAX_BUFFER_LENGTH,
        })),
    }
}

/// A slot's [`FieldValue::BufferBounds`] for a buffer of `length` bytes bound at `offset`: the
/// bytes before the bind offset, then the length, each a `u32`. No buffer is longer than
/// [`MAX_BUFFER_LENGTH`](crate::MAX_BUFFER_LENGTH), 2 GiB, so the length fits. An offset past it is
/// past every buffer, and the shader's check, a sum in `u32`, is exact for none: 0 and 0, as where
/// nothing is bound, which no checked access passes.
pub(crate) fn bounds(length: u64, offset: u64) -> [u8; 8] {
    if offset > crate::MAX_BUFFER_LENGTH {
        return [0; 8];
    }
    let word = |v: u64| u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes();
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&word(offset));
    bytes[4..].copy_from_slice(&word(length));
    bytes
}

/// The most pieces one dispatch records. Every count of threadgroups along one axis is within it: at
/// Vulkan's least `maxComputeWorkGroupCount`, 65,535, the most 32 bits hold is 65,537 pieces. So is
/// a grid whose slots of the private arena leave one threadgroup a piece, up to 2^20 of them.
const MOST_PIECES: u64 = 1 << 20;

/// How many pieces of at most `limit` threadgroups along each axis a grid of `groups` runs in, each
/// a `vkCmdDispatch` its call records.
///
/// Err: [`Limit::DispatchPieces`] for more than [`MOST_PIECES`], every one of which the
/// call would record.
pub(crate) fn pieces(groups: [u32; 3], limit: [u32; 3]) -> Result<u64, Error> {
    if (0..3).all(|axis| groups[axis] <= limit[axis]) {
        return Ok(1);
    }
    let pieces = total_count([0, 1, 2].map(|axis| groups[axis].div_ceil(limit[axis])));
    if pieces > MOST_PIECES {
        return Err(Error::Limit(Limit::DispatchPieces {
            groups,
            pieces,
            max: MOST_PIECES,
        }));
    }
    Ok(pieces)
}

/// [`Refusal::BufferIndex`] where buffer index `index` is past every slot a kernel takes
/// ([`KERNEL_BUFFER_SLOTS`]).
fn past_table(index: u32) -> Result<(), Error> {
    match index < KERNEL_BUFFER_SLOTS {
        true => Ok(()),
        false => Err(Error::Refused(Refusal::BufferIndex { index })),
    }
}

/// The first threadgroup of the piece after the one at `base` of a grid of `groups` split into
/// pieces of at most `limit`, along x, then y, then z; None after the last.
#[inline]
pub(crate) fn next_piece(
    mut base: [u32; 3],
    limit: [u32; 3],
    groups: [u32; 3],
) -> Option<[u32; 3]> {
    for axis in 0..3 {
        // No sum: a start and a limit may pass 32 bits together.
        if groups[axis] - base[axis] > limit[axis] {
            base[axis] += limit[axis];
            return Some(base);
        }
        base[axis] = 0;
    }
    None
}

impl Parameters {
    /// Fills the push window and the ring block of one launch of `kernel` with `table`, the
    /// encoder's argument table, whose regions are `region`, the `DispatchRegion` push field's
    /// bytes, and `stage_in`, the address of the stage-in region, 0 for a kernel that does not read
    /// it, and whose state gave its numbered samplers `sampler_ids`.
    /// The block's address is written by [`Building::record_dispatch`] once the block is in the
    /// ring. A buffer argument bound to nothing takes `nil`, the nil buffer's address, and bounds
    /// of 0 and 0; the zero range's address is `zero`, the swizzle table's `texels` and the level
    /// table's `levels`. The texture slots of `rows` push their textures' rows' words
    /// ([`FieldValue::TextureRows`]).
    ///
    /// Every buffer address is a multiple of the alignment the module takes it to have, which the
    /// dispatch checked first ([`check_alignments`], which gave `nil`).
    ///
    /// Where they are `filled`, with the interface's fields of the same tables, those of a slot moved
    /// since written over ([`refill`](Self::refill)), only the fields each dispatch gives values of
    /// its own are written ([`Interface::own_fields`]), and the block goes into the ring again only
    /// where one of those is in it.
    fn fill(
        &mut self,
        (interface, filled): (&Interface, bool),
        facts: Sources<'_>,
        past: Option<&Slots>,
        sampler_ids: &[u32],
        regions: (&[u8; 32], u64, [u64; 2]),
    ) {
        if filled {
            self.write(
                &interface.own_fields,
                interface,
                facts,
                sampler_ids,
                regions,
            );
            #[cfg(debug_assertions)]
            self.check_kept(interface, facts, past, sampler_ids, regions);
            return;
        }
        let (table, _, align, _) = facts;
        self.push.clear();
        self.push
            .resize(interface.push_len.next_multiple_of(4) as usize, 0);
        self.block.clear();
        self.block.resize(interface.block_len as usize, 0);
        self.views.clear();
        // Each view with its slot's bind offset, which the same look at the buffer gives.
        for (&(slot, uniform), word) in interface.views.iter().zip(&interface.view_words) {
            let (descriptor, offset) = view(table, slot, align, uniform);
            self.views.push(descriptor);
            let (bytes, at) = match *word {
                None => continue,
                Some(Place::Push(at)) => (&mut self.push, at as usize),
                Some(Place::Block(at)) => (&mut self.block, at as usize),
            };
            bytes[at..at + 4].copy_from_slice(&offset.to_le_bytes());
        }
        #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
        for (&(slot, _), word) in interface.views.iter().zip(&interface.view_words) {
            wrote_slot(1, slot);
            if word.is_some() {
                wrote_slot(0, slot);
            }
        }
        self.block_address = (interface.block_len > 0).then_some(interface.block_address);
        self.write(
            &interface.other_fields,
            interface,
            facts,
            sampler_ids,
            regions,
        );
        if let Some(past) = past {
            past.fill(
                interface,
                |length| align.copy_bound(length),
                |place, word| {
                    let (bytes, at) = match *place {
                        Place::Push(at) => (&mut self.push, at as usize),
                        Place::Block(at) => (&mut self.block, at as usize),
                    };
                    bytes[at..at + 8].copy_from_slice(&word);
                },
            );
        }
    }

    /// Takes the buffers of the slots `moved` (bit `i` slot `i`) of `table` for a dispatch of a
    /// kernel of `interface`, each looked at once: its address, its bounds and its bind offset go
    /// over those the last dispatch filled, and its descriptor where it is another buffer, as those
    /// of the slots `replaced`, among them, are, or its view starts at the slot's address, as a
    /// uniform one does. A storage view of a slot at another offset stays, its bind offset a word.
    /// Another buffer the kernel writes counts as written by `building`'s commands, whose hazard
    /// sets do not hold it with the rest yet ([`Again::moved`](crate::command::Again::moved)).
    ///
    /// The modules that run take each where it is bound, which its bind asked
    /// ([`ComputeCommandEncoder::slot_moved`]), so no dispatch leaves the rest of a walk undone.
    #[inline(never)]
    fn refill(
        &mut self,
        building: &mut Building,
        interface: &Interface,
        (table, bases): (&Tables, &Bases),
        (moved, replaced): (u32, u32),
    ) {
        let mut left = moved;
        while left != 0 {
            let slot = left.trailing_zeros();
            left &= left - 1;
            let Some(taken) = interface.slots.get(slot as usize) else {
                // Nor does the kernel use a slot past it.
                break;
            };
            let Bound::Buffer { buffer, offset, .. } = &table.buffers[slot as usize] else {
                debug_assert!(false, "a slot that moved holds a buffer");
                continue;
            };
            let replaced = replaced >> slot & 1 == 1;
            if replaced && taken.writes {
                building.wrote_buffer(&**buffer);
            }
            if let Some(place) = taken.address {
                let word = address_word(buffer.gpu_address().wrapping_add(*offset));
                self.refill_at(interface, place, &word.to_le_bytes());
            }
            if let Some(place) = taken.bounds {
                self.refill_at(interface, place, &bounds(buffer.length(), *offset));
            }
            #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
            if taken.address.is_some() || taken.bounds.is_some() {
                wrote_slot(0, slot);
            }
            let Some(set0) = taken.view else {
                continue;
            };
            let (descriptor, word) = buffer_view(buffer, *offset, bases, set0.uniform);
            if replaced || set0.uniform {
                // The same buffer bound again, or another and it again, makes none other.
                let held = &mut self.views[set0.place as usize];
                if *held != descriptor {
                    *held = descriptor;
                    building.again.views.changed();
                }
                #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
                wrote_slot(1, slot);
            }
            if let Some(place) = set0.word {
                self.refill_at(interface, place, &word.to_le_bytes());
                #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
                wrote_slot(0, slot);
            }
        }
        building.again.moved |= replaced;
    }

    /// Writes `word`, of a slot that moved, at `place`: where that is in the block, the block goes
    /// into the ring again.
    #[inline(always)]
    fn refill_at(&mut self, interface: &Interface, place: Place, word: &[u8]) {
        if matches!(place, Place::Block(_)) {
            self.block_address = Some(interface.block_address);
        }
        self.put(place, word);
    }

    /// For the checks of an unoptimised build: that the parameters kept from the last dispatch are
    /// those a whole fill gives, but for the block's address in the ring.
    #[cfg(debug_assertions)]
    fn check_kept(
        &self,
        interface: &Interface,
        facts: Sources<'_>,
        past: Option<&Slots>,
        sampler_ids: &[u32],
        regions: (&[u8; 32], u64, [u64; 2]),
    ) {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        let wrote = WROTE_SLOTS.get();
        let mut whole = Parameters::default();
        whole.fill((interface, false), facts, past, sampler_ids, regions);
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        WROTE_SLOTS.set(wrote);
        if interface.block_len > 0 {
            let at = interface.block_address as usize;
            whole.push[at..at + 8].copy_from_slice(&self.push[at..at + 8]);
        }
        assert!(
            (&whole.push, &whole.block, &whole.views) == (&self.push, &self.block, &self.views),
            "a dispatch's parameters, kept from the last one"
        );
    }

    /// Writes the fields of `interface`'s that every command of `commands` gives one value, over
    /// those the argument table gave.
    fn command_fields(&mut self, interface: &Interface, commands: &CommandRun<'_>) {
        for field in &interface.fields {
            match field.value {
                FieldValue::IndirectLayout => self.put(field.place, &commands.word.to_le_bytes()),
                FieldValue::BufferBounds(slot) if commands.binds(slot) => {
                    self.put(field.place, &UNCHECKED_BOUNDS);
                }
                FieldValue::StageInStride(slot) if commands.binds(slot) => {
                    self.put(field.place, &commands.stride(slot).to_le_bytes());
                }
                _ => {}
            }
        }
    }

    /// Writes the addresses of a command's record and of its dispatch's counts, which the fields of
    /// `interface`'s that name them take.
    fn command_record(&mut self, interface: &Interface, [record, counts]: [u64; 2]) {
        for field in &interface.fields {
            match field.value {
                FieldValue::IndirectRecords => self.put(field.place, &record.to_le_bytes()),
                FieldValue::GroupCounts => self.put(field.place, &counts.to_le_bytes()),
                _ => {}
            }
        }
        if interface.block_len > 0 {
            self.block_address = Some(interface.block_address);
        }
    }

    /// Writes `word` at `place`.
    fn put(&mut self, place: Place, word: &[u8]) {
        let (bytes, at) = match place {
            Place::Push(at) => (&mut self.push, at as usize),
            Place::Block(at) => (&mut self.block, at as usize),
        };
        bytes[at..at + word.len()].copy_from_slice(word);
    }

    /// Writes `fields`, of `interface`'s, each at its place.
    fn write(
        &mut self,
        fields: &[Field],
        interface: &Interface,
        (table, ((nil, zero), named), align, rows): Sources<'_>,
        sampler_ids: &[u32],
        (region, stage_in, [arena, counts]): (&[u8; 32], u64, [u64; 2]),
    ) {
        for field in fields {
            #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
            if let FieldValue::BufferAddress { slot, .. }
            | FieldValue::BindOffset { slot, .. }
            | FieldValue::BufferBounds(slot) = field.value
            {
                wrote_slot(0, slot);
            }
            let (bytes, at) = match field.place {
                Place::Push(offset) => (&mut self.push, offset as usize),
                Place::Block(offset) => {
                    self.block_address = Some(interface.block_address);
                    (&mut self.block, offset as usize)
                }
            };
            match field.value {
                FieldValue::BufferAddress { slot, .. } => {
                    let word = address_word(table.address(slot, nil));
                    bytes[at..at + 8].copy_from_slice(&word.to_le_bytes());
                }
                // A storage view's: a uniform view pushes no word.
                FieldValue::BindOffset { slot, .. } => {
                    let word = view(table, slot, align, false).1;
                    bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
                FieldValue::BufferBounds(slot) => {
                    let bounds = match table.buffers.get(slot as usize) {
                        Some(Bound::Bytes(_, length, _)) => {
                            bounds(align.copy_bound(u64::from(*length)), 0)
                        }
                        _ => table.bounds(slot),
                    };
                    bytes[at..at + 8].copy_from_slice(&bounds);
                }
                FieldValue::ZeroAddress => bytes[at..at + 8].copy_from_slice(&zero.to_le_bytes()),
                // What few functions read.
                FieldValue::TexelSwizzles
                | FieldValue::HandleLevels
                | FieldValue::HandleWords
                | FieldValue::TextureLevelBase(_)
                | FieldValue::TextureWordBase(_)
                | FieldValue::TexelBufferMemory(_) => {
                    let read = |slot| interface.storage_reads.contains(&slot);
                    table.write_seldom(named, field.value, read, &mut bytes[at..]);
                }
                FieldValue::TextureId(slot) => {
                    let id = match table.texture(slot) {
                        Some(texture) => texture.gpu_resource_id().to_bits(),
                        _ => 0,
                    };
                    bytes[at..at + 8].copy_from_slice(&id.to_le_bytes());
                }
                FieldValue::SamplerId(slot) => {
                    let id = table.sampler_id(slot);
                    bytes[at..at + 8].copy_from_slice(&id.to_le_bytes());
                }
                FieldValue::IntegerChannels(slot) => {
                    let word = table.integer_channels(slot);
                    bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
                FieldValue::BicubicTexels(slot) => {
                    let word = table.bicubic_texels(slot);
                    bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
                FieldValue::TextureLevels(slot) => {
                    let count = table.level_count(slot);
                    bytes[at..at + 4].copy_from_slice(&count.to_le_bytes());
                }
                FieldValue::TextureSize(slot) => {
                    let size = table.texture_size(slot);
                    bytes[at..at + 4].copy_from_slice(&size.to_le_bytes());
                }
                FieldValue::ConstexprSampler(place) => {
                    let index = sampler_ids.get(place).copied().unwrap_or(0);
                    bytes[at..at + 4].copy_from_slice(&index.to_le_bytes());
                }
                FieldValue::DispatchRegion => bytes[at..at + 32].copy_from_slice(region),
                FieldValue::PrivateArena => bytes[at..at + 8].copy_from_slice(&arena.to_le_bytes()),
                FieldValue::GroupCounts => bytes[at..at + 8].copy_from_slice(&counts.to_le_bytes()),
                FieldValue::ConstantData => {
                    let address = (interface.constant_data.as_ref()).map_or(0, Constants::address);
                    bytes[at..at + 8].copy_from_slice(&address.to_le_bytes());
                }
                FieldValue::StageInRegion => {
                    bytes[at..at + 8].copy_from_slice(&stage_in.to_le_bytes());
                }
                FieldValue::StageInStride(slot) => {
                    let stride = attribute_stride(table.stride(slot));
                    bytes[at..at + 4].copy_from_slice(&stride.to_le_bytes());
                }
                // A slot that takes its texture's rows pushes their word; any other pushes 0, and
                // reaches its texture's image.
                FieldValue::TextureRows(slot) => {
                    let word = match table.texture(slot) {
                        Some(texture) if rows >> slot & 1 == 1 => {
                            texture.texel_rows().map_or([0; 2], |(rows, _)| rows.word)
                        }
                        _ => [0; 2],
                    };
                    bytes[at..at + 4].copy_from_slice(&word[0].to_le_bytes());
                    bytes[at + 4..at + 8].copy_from_slice(&word[1].to_le_bytes());
                }
                // A command's, which its run writes ([`Self::command_fields`]).
                FieldValue::IndirectRecords | FieldValue::IndirectLayout => {}
                // A compute content has none of these (`pipeline::interface`).
                FieldValue::Word(_)
                | FieldValue::VertexStride(_)
                | FieldValue::TessellationFactors
                | FieldValue::TessellationFactorStride
                | FieldValue::TessellationFactorScale
                | FieldValue::CommandFactorScale
                | FieldValue::PatchControlPoints
                | FieldValue::PatchIndices
                | FieldValue::ControlPointIndices
                | FieldValue::AlphaTestReference
                | FieldValue::BlendColor
                | FieldValue::SamplePositions
                | FieldValue::FetchedColor(_)
                | FieldValue::FetchedPlane(_)
                | FieldValue::RenderTargetArrayLength
                | FieldValue::ViewportCount
                | FieldValue::DepthRangeFold
                | FieldValue::ViewportFold
                | FieldValue::ViewportFolds
                | FieldValue::IndirectRange
                | FieldValue::IndirectSequence
                | FieldValue::IndirectBase
                | FieldValue::CommandStrides
                | FieldValue::CommandHeader => {}
            }
        }
    }
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl ComputeCommandEncoder {
    /// The push bytes the encoder's last dispatch filled, which `tests::bicubic` reads its
    /// fields' words from.
    pub(crate) fn pushed(&self) -> &[u8] {
        &self.parameters.push
    }

    /// The parameter block's bytes the encoder's last dispatch filled, which `tests::bicubic`
    /// reads the words of its fields past the push window from.
    pub(crate) fn blocked(&self) -> &[u8] {
        &self.parameters.block
    }

    /// Whether the encoder holds the facts its last dispatch found for its next one: it does where
    /// each setter since set the value it replaced, moved a bound buffer's offset or put another
    /// buffer of the same memory at a slot, whose slots the next dispatch looks at, which
    /// `tests::push_window` reads.
    pub(crate) fn facts_held(&self) -> bool {
        self.facts.aligned
    }

    /// Whether the encoder's next dispatch may take its last one's pipeline with no look at the
    /// kernel's variants (`tests::push_window`).
    pub(crate) fn variant_held(&self) -> bool {
        self.last.is_some()
    }

    /// Drops all the encoder keeps for its next dispatch from its last, as a changed binding does
    /// (`tests::repeats`).
    pub(crate) fn forget(&mut self) {
        self.changed();
    }

    /// Whether the encoder's next dispatch may find its parameters filled by its last
    /// (`tests::repeats`).
    pub(crate) fn keeps(&self) -> bool {
        self.facts.filled && self.facts.refill == 0
    }
}

/// A dispatch's parameters: the push window's bytes, the ring block's with where its address
/// goes in the window, and the descriptors of set 0's bindings (`crate::bound`). They stay for the
/// next dispatch, which fills them again only where the encoder changed what they are of
/// ([`DispatchFacts::filled`]), and their room for the command buffer's next encoder, and from a
/// retired command buffer to the queue's next (`crate::kept::ByKind::parameters`), whose first
/// dispatch fills them anew.
#[derive(Default)]
pub(crate) struct Parameters {
    push: Vec<u8>,
    block: Vec<u8>,
    /// Where the block's address goes in the window, while the ring does not hold the block's
    /// bytes at the address there.
    block_address: Option<u32>,
    views: Vec<Descriptor>,
}

#[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
thread_local! {
    /// The buffer slots (bit `i` slot `i`) of which this thread's dispatches wrote a word, and those
    /// whose descriptors they made, since a test last took them (`tests::compute`).
    pub(crate) static WROTE_SLOTS: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
thread_local! {
    /// How many dispatches of this thread's encoders went by their last one's facts
    /// ([`ComputeCommandEncoder::dispatch_again`]).
    pub(crate) static DISPATCHED_AGAIN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Adds buffer slot `slot` to entry `of` of [`WROTE_SLOTS`].
#[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
fn wrote_slot(of: usize, slot: u32) {
    let mut slots = WROTE_SLOTS.get();
    slots[of] |= 1u32.checked_shl(slot).unwrap_or(0);
    WROTE_SLOTS.set(slots);
}

/// The descriptor of buffer slot `slot` of `slots` as a storage buffer of set 0 (`crate::bound`),
/// and the slot's bind offset word, the bytes from the descriptor's first byte to the slot's
/// address, for a device whose buffer base alignment (`DeviceProfile::buffer_base_alignment`, a
/// power of two) is `align`:
///
/// - a buffer: the `VkBuffer` shaders reach it through, from its first byte there rounded down
///   to `align`, through its last byte, with its first byte's distance from that start plus the
///   bind offset. A buffer's first byte in that `VkBuffer` is where the placement put it, which
///   may be any byte of a buffer over memory the consumer brought; every `VkBuffer` of the device
///   starts at a multiple of 16 in the Metal address space (its memory requirements' alignment
///   on every lab driver: 16, 64 or 256), so the descriptor's bytes are congruent to their Metal
///   addresses modulo 16, as a view's `uvec4` and `uvec2` units take them. Every other placement
///   keeps the start on `align` by construction, so the descriptor's first byte is the buffer's
///   own: a buffer placed as `Device::heap_buffer_size_and_align` answers starts at a multiple of
///   256 of its block (`HEAP_BUFFER_ALIGNMENT`, no less than any device's `align`), and a block at
///   a multiple of 64 KiB of its allocation (`Device::take_block`). Only a buffer at another byte
///   of memory the consumer brought (a no-copy buffer) has bytes before it in its descriptor, up
///   to `align - 1`, that memory's own. Past its end the device's
///   `robustStorageBufferAccessSizeAlignment` rounds the range up (up to 3 bytes past a length
///   off 4 where it is 4): the block's bytes past the buffer, padding before the next buffer at a
///   multiple of 256 that no zeroing of the buffer reaches, which hold zero or the same device's
///   earlier bytes (a device's blocks are ranges of its own allocations), never another device's;
/// - a `set_bytes` copy: its bytes, from its own first byte, whose device address is a multiple
///   of `align` and whose offset in the ring's buffer is a multiple of the device's
///   `minStorageBufferOffsetAlignment` (`crate::ring`), through its bound ([`Bases::copy_bound`]),
///   with 0. The bytes past its end up to the bound are the copy's tail, which the ring zeroes
///   ([`crate::ring::Writes::write_constant`]): the copy's own, zero until a kernel writes them,
///   never an earlier command buffer's;
/// - nothing bound, or a buffer or a copy of no bytes: a null descriptor, with 0.
///
/// A uniform view (`uniform`, `DeviceProfile::binds_constant_buffers`) starts at the slot's
/// address, with no word: a buffer's descriptor runs from its bind address through the word its
/// last byte lies in ([`view_bytes`]; a null descriptor where the bind offset is at or past its
/// end), and a `set_bytes` copy's is as above, through its bound, at the uniform base alignment
/// (`DeviceProfile::uniform_base_alignment`, at most
/// `metal2vulkan::device::CONSTANT_COPY_ALIGNMENT`), its tail zeroed past its bound up to the next
/// multiple of the device's `robustUniformBufferAccessSizeAlignment`
/// ([`crate::ring::Writes::write_constant`]). A buffer bound at an address off that alignment,
/// whose range from there would pass `maxUniformBufferRange`, or that lies in memory of a length
/// off that alignment runs the variant that reaches it through a storage view
/// ([`storage_constants`]).
fn view(table: &Tables, slot: u32, bases: Bases, uniform: bool) -> (Descriptor, u32) {
    match table.buffers.get(slot as usize) {
        Some(Bound::Buffer { buffer, offset, .. }) => buffer_view(buffer, *offset, &bases, uniform),
        Some(Bound::Bytes(placed, length, _)) if *length > 0 => {
            let align = match uniform {
                true => bases.uniform,
                false => bases.storage,
            };
            debug_assert!(placed.address % align == 0);
            let bound = bases.copy_bound(u64::from(*length));
            ((placed.buffer, placed.offset, bound, uniform), 0)
        }
        _ => (null(uniform), 0),
    }
}

/// [`view`]'s descriptor and word of `buffer` bound at `offset`.
#[inline(always)]
fn buffer_view(
    buffer: &Arc<BufferInner>,
    offset: u64,
    bases: &Bases,
    uniform: bool,
) -> (Descriptor, u32) {
    let length = buffer.length();
    // A storage view starts at the buffer's first byte, and a uniform one at the bind offset.
    let from = if uniform { offset } else { 0 };
    if length <= from {
        return (null(uniform), 0);
    }
    let (reached, at) = buffer.device_range();
    if uniform {
        debug_assert!((at + offset).is_multiple_of(bases.uniform));
        return ((reached, at + offset, view_bytes(length - offset), true), 0);
    }
    let start = at & !(bases.storage - 1);
    let ahead = at - start;
    // A buffer is at most 2 GiB long, and its bind offset within it.
    let word = u32::try_from(ahead + offset).unwrap_or(u32::MAX);
    ((reached, start, ahead + length, false), word)
}

/// The alignments and limits a dispatch's set-0 descriptors are made at ([`view`]), the device's
/// ([`Core::bases`]). Each alignment is a power of two, as Vulkan states its limit.
#[derive(Clone, Copy)]
pub(crate) struct Bases {
    /// The buffer base alignment (`DeviceProfile::buffer_base_alignment`), the ring's.
    pub(crate) storage: u64,
    /// The uniform base alignment (`DeviceProfile::uniform_base_alignment`).
    pub(crate) uniform: u64,
    /// `maxUniformBufferRange`.
    pub(crate) range: u64,
    /// `robustUniformBufferAccessSizeAlignment`, at least 1.
    pub(crate) granule: u64,
    /// What a `set_bytes` copy's bound is a multiple of (`crate::ring::copy_unit`).
    pub(crate) unit: u64,
}

impl Bases {
    /// Those of a device of `profile`, whose ring keeps its writes at `storage`.
    pub(crate) fn of(profile: &DeviceProfile, storage: u64) -> Bases {
        let limits = profile.limits();
        let bases = Bases {
            storage,
            uniform: profile.uniform_base_alignment(),
            range: u64::from(limits.max_uniform_buffer_range),
            granule: limits.robust_uniform_buffer_access_size_alignment.max(1),
            unit: crate::ring::copy_unit(profile),
        };
        debug_assert!(
            ([bases.storage, bases.uniform, bases.granule, bases.unit].iter())
                .all(|align| align.is_power_of_two()),
            "Vulkan's alignments are powers of two"
        );
        bases
    }

    /// The bound of a `set_bytes` copy of `length` bytes: its length rounded up to a multiple of
    /// the copy unit (`crate::ring::copy_unit`), the range of each view of it ([`view`]) and what
    /// a kernel at its address checks it against (`FieldValue::BufferBounds`). The ring zeroes the
    /// copy's tail up to it ([`crate::ring::Writes::write_constant`]).
    pub(crate) fn copy_bound(&self, length: u64) -> u64 {
        rounded_up(length, self.unit)
    }

    /// [`copy_bound`](Self::copy_bound) rounded up to the device's
    /// `robustUniformBufferAccessSizeAlignment`: what a uniform view of the copy reads.
    pub(crate) fn padded_bound(&self, length: u64) -> u64 {
        rounded_up(self.copy_bound(length), self.granule)
    }

    /// A uniform view holds a `set_bytes` copy of `length` bytes: its bound rounded up to the
    /// device's `robustUniformBufferAccessSizeAlignment`, to which the ring zeroes its tail, is
    /// within `maxUniformBufferRange` and a ring chunk. A dispatch reaches a copy no uniform view
    /// holds through a storage view ([`storage_constants`]).
    fn holds_copy(&self, length: u64) -> bool {
        self.padded_bound(length) <= self.range.min(CHUNK)
    }

    /// A `set_bytes` copy of `length` bytes into a slot that held a copy of `held` bytes changes
    /// the dispatch's facts where a uniform view holds one of the two and not the other
    /// ([`holds_copy`](Self::holds_copy)): the next dispatch decides its storage views again.
    pub(crate) fn copy_changes_facts(&self, held: u32, length: u64) -> bool {
        self.holds_copy(u64::from(held)) != self.holds_copy(length)
    }
}

/// `length`, at most a buffer's, rounded up to a multiple of `align`, a power of two.
fn rounded_up(length: u64, align: u64) -> u64 {
    (length + (align - 1)) & !(align - 1)
}

/// The range of a uniform view of a buffer's last `length` bytes: `length` rounded up to a whole
/// word. The kernel reads a field of 16 or 8 bits from its word, and a device whose
/// `robustUniformBufferAccessSizeAlignment` is below 4 reads zero for a word that ends past the
/// range. The view starts at a multiple of 16 in memory whose length is a multiple of 64
/// ([`storage_constants`]), so the word lies within that memory.
fn view_bytes(length: u64) -> u64 {
    rounded_up(length, 4)
}

/// The slots `interface` reaches through uniform views (`DeviceProfile::binds_constant_buffers`)
/// that `slots` binds where no uniform view holds them, bit `i` slot `i`: a buffer bound at an
/// address that is not a multiple of the uniform base alignment, at which no uniform descriptor
/// starts, whose range from its bind address passes `maxUniformBufferRange`, or that lies in
/// memory whose length is not a multiple of `metal2vulkan::device::CONSTANT_COPY_ALIGNMENT`
/// ([`BufferObject::unpadded`]); a `set_bytes` copy whose bound ([`Bases::copy_bound`]) rounded up
/// to the device's `robustUniformBufferAccessSizeAlignment` passes that range or a ring chunk.
/// Their dispatch runs the variant that reaches them through storage views
/// (`LoweringInputs::storage_constant_buffers`).
fn storage_constants(table: &Tables, interface: &Interface, bases: Bases) -> u32 {
    let mut mask = 0;
    for &(slot, uniform) in &interface.views {
        let held = !uniform
            || match table.buffers.get(slot as usize) {
                Some(Bound::Buffer { buffer, offset, .. }) => {
                    uniform_view_holds(buffer, *offset, &bases)
                }
                Some(Bound::Bytes(_, length, _)) => bases.holds_copy(u64::from(*length)),
                _ => true,
            };
        if !held {
            mask |= 1 << slot;
        }
    }
    mask
}

/// Whether a uniform view holds `buffer` bound at `offset`, as [`storage_constants`] says: any
/// does one bound at its end or past it, whose descriptor is null.
#[inline(always)]
fn uniform_view_holds(buffer: &Arc<BufferInner>, offset: u64, bases: &Bases) -> bool {
    if buffer.length() <= offset {
        return true;
    }
    let (_, at) = buffer.device_range();
    (at + offset) & (bases.uniform - 1) == 0
        && view_bytes(buffer.length() - offset) <= bases.range
        && !buffer.unpadded()
}

/// Whether a module takes `buffer` bound at `offset` at a slot it uses as `slot` says: at a
/// multiple of the alignment it takes the address to have ([`check_alignments`]), and, where it
/// reads the slot through a uniform view, where one holds it ([`uniform_view_holds`]).
#[inline(always)]
fn takes(slot: &SlotUse, buffer: &Arc<BufferInner>, offset: u64, bases: &Bases) -> bool {
    buffer.gpu_address().wrapping_add(offset) & slot.mask == 0
        && (!slot.view.is_some_and(|view| view.uniform)
            || uniform_view_holds(buffer, offset, bases))
}

/// The facts of a dispatch of `state` over `slots` where its kernel can reach no texture
/// ([`Interface::reaches_textures`]) and its own content takes each buffer as it is bound: what
/// [`ComputeCommandEncoder::dispatch`] finds of such a kernel, with no walk of textures. None
/// elsewhere.
///
/// Err: as [`check_alignments`].
fn facts_without_textures(
    core: &Core,
    table: &Tables,
    state: &crate::pipeline::PipelineInner,
) -> Result<Option<DispatchFacts>, Error> {
    let interface = &state.compiled.whole.interface;
    if interface.reaches_textures {
        return Ok(None);
    }
    let (nil, words) = check_alignments(core, table, interface, true)?;
    if words != 0 || storage_constants(table, interface, core.bases) != 0 {
        return Ok(None);
    }
    Ok(Some(DispatchFacts {
        looked: true,
        aligned: true,
        nil,
        chroma: Chroma::own(state.extended()),
        ..DispatchFacts::default()
    }))
}

impl Drop for ComputeCommandEncoder {
    fn drop(&mut self) {
        self.end();
    }
}

/// An indirect dispatch's buffer, which it reads its counts from: its own id and its id in the
/// hazard sets, the older ones it lies over, its memory, and its placement where it lies in a
/// heap.
type Arguments<'a> = ([u32; 2], &'a [u32], Span, Option<&'a Arc<Placement>>);

/// Those of `slots`, texture slots of a kernel of `interface`, whose textures in `table` a dispatch
/// asks more of than their IDs: one the kernel writes or reads as storage, or one bound to a
/// texture that is not plain ([`Tables`]' `odd`). A plain texture at any other slot has the usage a
/// read asks, lies over no buffer, and is read by every content alike.
fn asked<'a, T: Copy>(
    table: &Tables,
    interface: &Interface,
    slots: &'a [(u32, T)],
) -> impl Iterator<Item = (u32, T)> + 'a {
    let mask = table.odd | interface.storage;
    #[cfg(debug_assertions)]
    for &(slot, _) in slots.iter().filter(|&&(slot, _)| mask >> slot & 1 == 0) {
        assert!(
            table.texture(slot).is_none_or(asks_nothing),
            "a texture at slot {slot} not marked as one a dispatch asks more of"
        );
    }
    let slots = if mask == 0 { &[] } else { slots };
    (slots.iter().copied()).filter(move |&(slot, _)| mask >> slot & 1 == 1)
}

/// For the checks of an unoptimised build: whether no question a dispatch asks of a texture a
/// kernel only samples or reads ([`asked`]) has another answer for `texture` than for any plain one.
#[cfg(debug_assertions)]
fn asks_nothing(texture: &Arc<TextureInner>) -> bool {
    texture.uses().contains(TextureUsage::SHADER_READ)
        && texture.sampled_codes().is_none()
        && !(texture.xr_srgb() || texture.chroma_pairs() || texture.two_plane() || texture.codes())
        && texture.over_buffer().is_none()
}

/// What a dispatch of a kernel of `interface` reaches through its argument table `table`, with its
/// access: every buffer, and the textures of [`textures_through`].
fn through<'a>(
    table: &'a Tables,
    rows: u128,
    interface: &'a Interface,
) -> impl Iterator<Item = (Through<'a>, Access)> + Clone + 'a {
    let buffers = (interface.buffers.iter())
        .filter_map(move |&(slot, access)| Some((Through::Buffer(table.buffer(slot)?), access)));
    buffers.chain(textures_through(table, rows, interface))
}

/// The textures a dispatch of a kernel of `interface` reaches through its argument table `table`,
/// with its access, those of the slots `rows` (bit `i` slot `i`) by their rows
/// (`DispatchFacts::rows`): every one, or none where the dispatch asks no more than an ID of any
/// ([`asked`]): it writes none then, and none lies over a buffer.
fn textures_through<'a>(
    table: &'a Tables,
    rows: u128,
    interface: &'a Interface,
) -> impl Iterator<Item = (Through<'a>, Access)> + Clone + 'a {
    let textures = match table.odd | interface.storage {
        0 => &[][..],
        _ => &interface.textures,
    };
    textures.iter().filter_map(move |&(slot, access)| {
        let texture = table.texture(slot)?;
        Some(match rows >> slot & 1 == 1 {
            true => (Through::Rows(texture), access),
            false => (Through::Texture(texture), access),
        })
    })
}

/// The texture slots `again` of `table`, which each dispatch of a kernel of `interface` looks at
/// ([`DispatchFacts::again`]).
///
/// Another texture placed over one since the facts were found takes away the read its usage does
/// not ask (`crate::away`): the one thing they hold that no call of the encoder changes. The images
/// over a Managed buffer's device copy the kernel uses of textures with rows take the copies in
/// their events owe them (`crate::over::ManagedOvers`).
// Out of line: nearly no dispatch calls it, and its registers are the dispatch's.
#[cold]
#[inline(never)]
fn textures_again(
    building: &mut Building,
    table: &Tables,
    interface: &Interface,
    mut again: u128,
) -> Result<(), Error> {
    if again & table.samples_away != 0 {
        for (slot, usage) in asked(table, interface, &interface.usages) {
            if let Some(texture) = table.texture(slot) {
                check_usage(Stage::Kernel, slot, usage, texture)?;
            }
        }
    }
    while again != 0 {
        let slot = again.trailing_zeros();
        again &= again - 1;
        if let Some(texture) = table.texture(slot) {
            building.imaged_managed(texture);
        }
    }
    Ok(())
}

/// The images a dispatch of a kernel of `interface` samples out of their home layout move first
/// (`crate::away`): of the textures at the slots of `table` but those that take rows (`rows`), and
/// of those declared read.
// Out of line, as `textures_again`.
#[cold]
#[inline(never)]
fn sampled_away(
    building: &mut Building,
    away: &mut Away,
    (table, interface, rows): (&Tables, &Interface, u128),
    declared: &[Declared],
) -> Result<(), Error> {
    let mut owed = Vec::new();
    let moves = |slot: u32| table.samples_away >> slot & !(rows >> slot) & 1 == 1;
    let slots =
        (interface.textures.iter()).filter(|&&(slot, access)| moves(slot) && access.reads());
    for &(slot, _) in slots {
        // Another thread placed a texture over it since `textures_again` asked it.
        if let Some(texture) = table.texture(slot) {
            if !away.owes(texture, &mut owed) {
                return Err(usage_refused(Stage::Kernel, slot, texture));
            }
        }
    }
    let reads = (declared.iter()).filter(|(_, access, ..)| access.reads());
    for texture in reads.filter_map(|(_, _, texture, ..)| texture.as_deref()) {
        away.owes(texture, &mut owed);
    }
    building.move_images(&away::barriers(&owed))?;
    away.moved(owed);
    Ok(())
}

/// What a dispatch touches besides its pipeline's own facts, or, where `COMMANDS`, commands of an
/// indirect command buffer ([`ComputeCommandEncoder::dispatch`]): a type of its own, so that the
/// walks of the one stay inlined beside those of the other.
pub(crate) struct Accesses<'a, const COMMANDS: bool> {
    table: &'a Tables,
    declared: &'a [Declared],
    /// The texture slots that take their textures' rows (`DispatchFacts::rows`): each reaches its
    /// texture's bytes in the buffer, as a buffer slot does, and not its image.
    rows: u128,
    /// An indirect dispatch's buffer.
    indirect: Option<Arguments<'a>>,
    /// Whether a bound buffer or the indirect dispatch's may lie over an older one's bytes.
    over: bool,
    /// The declarations hold buffers bound past Metal's table (`crate::past`), which the kernel
    /// reaches by their addresses.
    past: bool,
}

impl<const COMMANDS: bool> Accesses<'_, COMMANDS> {
    /// Each resource the dispatch of a kernel of `interface` touches, with its access, by its id
    /// in the hazard sets ([`Buffer::tracked_id`], [`Texture::tracked_id`]: a heap's resources
    /// take the heap's) and its own as bytes ([`Buffer::id`], [`Texture::hazard_id`]), the two
    /// equal but for a resource that takes a shared id. A declaration of a buffer over an older
    /// one's bytes names the older one too, by its id and [`OVER`]; the slots' are
    /// [`older`](Self::older)'s.
    #[cfg(debug_assertions)]
    pub(crate) fn each<'b>(
        &'b self,
        interface: &'b Interface,
    ) -> impl Iterator<Item = ([u32; 2], Access)> + 'b {
        self.buffers(interface).chain(self.others(interface))
    }

    /// What the dispatch marks: [`each`](Self::each), and the [`older`](Self::older) buffers where
    /// it looks for them.
    #[cfg(debug_assertions)]
    fn marks<'b>(
        &'b self,
        interface: &'b Interface,
    ) -> impl Iterator<Item = ([u32; 2], Access)> + 'b {
        let older = self.over.then(|| self.older(interface));
        self.each(interface).chain(older.into_iter().flatten())
    }

    /// The buffer slots' of [`each`](Self::each), which a dispatch walks in a loop of their own:
    /// they are most of what it touches.
    #[inline(always)]
    fn buffers<'b>(
        &'b self,
        interface: &'b Interface,
    ) -> impl Iterator<Item = ([u32; 2], Access)> + 'b {
        (interface.buffers.iter()).filter_map(move |&(slot, access)| {
            let buffer = self.table.buffer(slot)?;
            Some(([buffer.tracked_id(), buffer.id()], access))
        })
    }

    /// The buffers of the slots `moved` (bit `i` slot `i`) that the kernel reaches.
    #[inline(always)]
    fn moved<'b>(
        &'b self,
        interface: &'b Interface,
        moved: u32,
    ) -> impl Iterator<Item = (&'b Arc<BufferInner>, Access)> + 'b {
        (interface.buffers.iter())
            .filter(move |&&(slot, _)| moved.wrapping_shr(slot) & 1 == 1)
            .filter_map(move |&(slot, access)| Some((self.table.buffer(slot)?, access)))
    }

    /// The rest of [`each`](Self::each).
    fn others<'b>(
        &'b self,
        interface: &'b Interface,
    ) -> impl Iterator<Item = ([u32; 2], Access)> + 'b {
        let textures = interface
            .textures
            .iter()
            .filter_map(move |&(slot, access)| {
                let texture = self.table.texture(slot)?;
                match (self.rows >> slot & 1 == 1, texture.texel_rows()) {
                    (true, Some((_, buffer))) => Some(([buffer.tracked_id(), buffer.id()], access)),
                    _ => Some(([texture.tracked_id(), texture.hazard_id()], access)),
                }
            });
        textures
            .chain(
                self.declared
                    .iter()
                    .map(move |&([own, tracked], access, ..)| ([tracked, own], access)),
            )
            .chain((self.indirect).map(|([own, tracked], ..)| ([tracked, own], Access::Read)))
    }

    /// The older buffers the slots' buffers and an indirect dispatch's arguments lie over, by id
    /// and [`OVER`], with the dispatch's access of each: none where not [`over`](Self::over), which
    /// a dispatch asks once.
    fn older<'b>(
        &'b self,
        interface: &'b Interface,
    ) -> impl Iterator<Item = ([u32; 2], Access)> + 'b {
        let slots = (interface.buffers.iter())
            .filter_map(move |&(slot, access)| Some((self.table.buffer(slot)?.older(), access)));
        let textures = (interface.textures.iter()).filter_map(move |&(slot, access)| {
            let texture = self.table.texture(slot)?;
            match (self.rows >> slot & 1 == 1, texture.texel_rows()) {
                (true, Some((_, buffer))) => Some((buffer.older(), access)),
                _ => Some((texture.older(), access)),
            }
        });
        let indirect = (self.indirect).map(|(_, older, ..)| (older, Access::Read));
        slots
            .chain(textures)
            .chain(indirect)
            .flat_map(|(older, access)| older.iter().map(move |&id| ([id, OVER], access)))
    }

    /// Adds what the dispatch depends on through the [`older`](Self::older) buffers.
    #[cold]
    #[inline(never)]
    fn depend_on_older(&self, interface: &Interface, hazards: &Hazards, depends: &mut Depends) {
        for ([id, _], access) in self.older(interface) {
            depends.on(hazards.dependency(id, access));
        }
    }

    /// Marks the [`older`](Self::older) buffers as reached through one over them.
    #[cold]
    #[inline(never)]
    fn mark_older(&self, interface: &Interface, hazards: &mut Hazards) {
        for ([id, _], access) in self.older(interface) {
            hazards.mark_over(id, access);
        }
    }

    /// Each resource the dispatch of a kernel of `interface` reaches, as the copies over buffers
    /// read it (`crate::over`), in [`each`](Self::each)'s order: the buffers among them where
    /// `buffers`, and every texture; with `written`, those it writes alone.
    pub(crate) fn overs<'b>(
        &'b self,
        interface: &'b Interface,
        buffers: bool,
        written: bool,
    ) -> impl Iterator<Item = (Reached<'b>, Access)> + 'b {
        let kept = move |access: Access| !written || access.writes();
        let storage = interface.writes_handles;
        let slots = (interface.buffers.iter())
            .filter(move |&&(_, access)| buffers && kept(access))
            .filter_map(move |&(slot, access)| {
                let buffer = self.table.buffer(slot)?;
                Some((Reached::Buffer(buffer.span()), access))
            });
        let textures = (interface.textures.iter())
            .filter(move |&&(_, access)| kept(access))
            .filter_map(move |&(slot, access)| {
                let texture = self.table.texture(slot)?;
                match (self.rows >> slot & 1 == 1, texture.texel_rows()) {
                    (true, Some((rows, _))) => Some((Reached::Buffer(rows.span), access)),
                    _ => Some((Reached::Texture(texture), access)),
                }
            });
        let indirect = (self.indirect)
            .filter(|_| buffers && !written)
            .map(|(.., span, _)| (Reached::Buffer(span), Access::Read));
        (slots.chain(textures))
            .chain(declared::overs(self.declared, buffers, (written, storage)))
            .chain(indirect)
    }

    /// Each heap placement the dispatch of a kernel of `interface` touches through its slots, the
    /// declarations `declared` and an indirect one's arguments, with its access: `None` for a
    /// resource in no heap (`crate::alias`).
    pub(crate) fn places<'b>(
        &'b self,
        interface: &'b Interface,
        declared: &'b [Declared],
    ) -> impl Iterator<Item = (Option<&'b Arc<Placement>>, Touch)> + 'b {
        let slots = (interface.buffers.iter()).filter_map(move |&(slot, access)| {
            let buffer = self.table.buffer(slot)?;
            Some((BufferObject::object(buffer).placement(), access.into()))
        });
        let textures = (interface.textures.iter()).filter_map(move |&(slot, access)| {
            let texture = self.table.texture(slot)?;
            match (self.rows >> slot & 1 == 1, texture.texel_rows()) {
                (true, Some((_, buffer))) => {
                    Some((BufferObject::object(buffer).placement(), access.into()))
                }
                _ => Some((TextureObject::object(texture).placement(), access.into())),
            }
        });
        // A command of an indirect command buffer holds its buffers in its record, by address.
        let addresses = COMMANDS || interface.writes_unbound || self.past;
        let declared = declared::places(declared, (interface.writes_handles, addresses));
        let indirect = (self.indirect).map(|(.., place)| (place, Access::Read.into()));
        slots.chain(textures).chain(declared).chain(indirect)
    }

    /// Gives `to` each access of a resource that takes a shared id, of those [`each`](Self::each)
    /// gives, by that id, with the resource's bytes in the memory the id's resources share: a heap
    /// placement's, `None` for an exported surface's planes. True at once where `to`
    /// answers true. A walk of its own, so [`each`](Self::each) stays inlined where every dispatch
    /// runs it.
    fn shared(
        &self,
        interface: &Interface,
        to: &mut dyn FnMut(u32, Option<[u64; 2]>, Access) -> bool,
    ) -> bool {
        let mut one = |tracked: u32, own: u32, place: Option<&Arc<Placement>>, access: Access| {
            tracked != own && own != OVER && to(tracked, place.map(|place| place.bytes()), access)
        };
        for &(slot, access) in &interface.buffers {
            if let Some(buffer) = self.table.buffer(slot) {
                let place = BufferObject::object(buffer).placement();
                if one(buffer.tracked_id(), buffer.id(), place, access) {
                    return true;
                }
            }
        }
        for &(slot, access) in &interface.textures {
            let Some(texture) = self.table.texture(slot) else {
                continue;
            };
            let found = match (self.rows >> slot & 1 == 1, texture.texel_rows()) {
                (true, Some((_, buffer))) => {
                    let place = BufferObject::object(buffer).placement();
                    one(buffer.tracked_id(), buffer.id(), place, access)
                }
                _ => {
                    let place = TextureObject::object(texture).placement();
                    one(texture.tracked_id(), texture.hazard_id(), place, access)
                }
            };
            if found {
                return true;
            }
        }
        for ([own, tracked], access, .., place) in self.declared {
            if one(*tracked, *own, place.as_deref(), *access) {
                return true;
            }
        }
        (self.indirect)
            .is_some_and(|([own, tracked], .., place)| one(tracked, own, place, Access::Read))
    }

    /// Whether an access of a resource that takes a shared id conflicts in `hazards` with one
    /// whose bytes meet its.
    #[cold]
    #[inline(never)]
    fn meets(&self, interface: &Interface, hazards: &Hazards) -> bool {
        self.shared(interface, &mut |id, bytes, access| {
            hazards.meets(id, bytes, access)
        })
    }

    /// Adds the bytes of each access of a resource that takes a shared id to `hazards`.
    #[cold]
    #[inline(never)]
    fn mark_bytes(&self, interface: &Interface, hazards: &mut Hazards) {
        self.shared(interface, &mut |id, bytes, access| {
            hazards.mark_bytes(id, bytes, access);
            false
        });
    }
}

/// What a dispatch's marks in the hazard sets say of it ([`Building::mark_dispatch`]).
#[derive(Default)]
struct Marks {
    /// It writes a resource by an id of its own.
    writes: bool,
    /// It writes one that takes a shared id.
    shares: bool,
    /// It touches one that takes a shared id.
    shared: bool,
}

impl Marks {
    /// Marks `access` of a resource in `hazards`, by its ids there ([`Accesses::each`]).
    #[inline(always)]
    fn add(&mut self, hazards: &mut Hazards, [tracked, own]: [u32; 2], access: Access) {
        if own == tracked {
            self.writes |= access.writes();
        } else if own == OVER {
            // The buffer that names it is among the accesses itself.
            hazards.mark_over(tracked, access);
            return;
        } else {
            self.shared = true;
            self.shares |= access.writes();
        }
        hazards.mark(tracked, access);
    }
}

/// What a dispatch depends on in the hazard sets, where Metal orders it after what they hold.
#[derive(Default)]
struct Depends {
    /// It reads or writes a resource written, which takes no shared id, or whose bytes were written
    /// through a buffer over them.
    write: bool,
    /// It writes one only read so.
    read: bool,
    /// It conflicts through a shared id ([`HeapId`](crate::hazard::HeapId)): with a use of the same
    /// resource, of another of its heap whose bytes meet, or of its exported surface.
    shared: bool,
}

impl Depends {
    /// Adds what one access depends on, by the id of a resource that shares it with none.
    fn on(&mut self, found: Option<Dependency>) {
        match found {
            Some(Dependency::Write) => self.write = true,
            Some(Dependency::Read) => self.read = true,
            None => {}
        }
    }

    /// Adds what `access` of a resource depends on in `hazards`, by its ids there
    /// ([`Accesses::each`]); `overlaid` is [`Hazards::overlaid`].
    #[inline(always)]
    fn on_access(
        &mut self,
        hazards: &Hazards,
        overlaid: bool,
        [tracked, own]: [u32; 2],
        access: Access,
    ) {
        let found = hazards.dependency(tracked, access);
        if own == tracked || own == OVER {
            self.on(found);
        } else {
            self.shared |= found.is_some();
        }
        // What was done to its bytes through a buffer over them that a dispatch used later, which
        // names it too.
        if overlaid && own != OVER {
            self.on(hazards.over_dependency(tracked, access));
        }
    }

    fn any(&self) -> bool {
        self.write || self.read || self.shared
    }

    /// The source the dispatch's barrier counts in: its own dependency on a write or on a read
    /// where it has one, and otherwise the first of its other causes in the buckets' order.
    fn source(&self, owed: Option<Owed>, args: bool, unbound: bool) -> Metric {
        if self.write {
            Metric::DispatchAfterWriteBarriers
        } else if self.read {
            Metric::DispatchWriteAfterReadBarriers
        } else if owed == Some(Owed::EncoderEnd) {
            Metric::DispatchEncoderEndBarriers
        } else if owed == Some(Owed::PassEnd) {
            Metric::DispatchPassEndBarriers
        } else if args {
            Metric::DispatchIndirectBarriers
        } else if unbound || owed == Some(Owed::Unbound) {
            Metric::DispatchUnboundBarriers
        } else if owed == Some(Owed::ArenaPiece) {
            Metric::DispatchArenaPieceBarriers
        } else if self.shared {
            Metric::DispatchHeapBarriers
        } else {
            Metric::DispatchOtherBarriers
        }
    }
}

impl Building {
    /// A dispatch of a kernel of `interface` finds other buffers at the slots `replaced` of `table`
    /// than the last one did, of memory the last ones' facts are true of: what it writes of them, and
    /// that they are not in the sets with the rest ([`Again::moved`](crate::command::Again::moved)).
    #[inline(never)]
    fn replaced(&mut self, table: &Tables, interface: &Interface, replaced: u32) {
        for &(slot, access) in &interface.buffers {
            if replaced.wrapping_shr(slot) & 1 == 1 && access.writes() {
                if let Some(buffer) = table.buffer(slot) {
                    self.wrote_buffer(buffer);
                }
            }
        }
        self.again.moved |= replaced;
    }

    /// Places a dispatch's barrier where it needs one, and adds what it touches to the sets.
    /// True where the dispatch writes.
    ///
    /// The barrier, one whatever its causes, is counted in one bucket of
    /// [`Metrics::dispatch_hazard_barriers`](crate::Metrics::dispatch_hazard_barriers)
    /// ([`Depends::source`]).
    ///
    /// [`Again::marked`] is the sets as the encoder's last dispatch left them, of the same accesses
    /// but for an indirect dispatch's arguments and the slots that hold another buffer since
    /// ([`Again::moved`]), or none. Where the sets are so still and no slot does, they hold
    /// every access of this dispatch, so its marks would change nothing, and where it writes a
    /// resource it names, it depends on that write: neither walk of its resources runs. Where
    /// every such resource takes a shared id, both run if the sets hold more than its marks: a
    /// write of a resource it reads may be among them, which its barrier would count by. After its
    /// barrier, sets that held its marks alone would hold the same again, and stay. A dispatch with
    /// other buffers asks what it depends on of all it touches, and marks those buffers alone where
    /// no barrier came between ([`mark_moved`](Self::mark_moved)).
    ///
    /// The records of `COMMANDS` are arguments no resource names, and those that do not wait
    /// (`waits`) order after nothing the encoder dispatched before them.
    ///
    /// One that may write either of two textures over the same bytes has every write of memory
    /// named by its barrier, and by the first one after it ([`Unordered::turn`]).
    ///
    /// [`Unordered::turn`]: crate::unordered::Unordered::turn
    fn dispatch_hazards<const COMMANDS: bool>(
        &mut self,
        serial: bool,
        waits: bool,
        interface: &Interface,
        accesses: &Accesses<'_, COMMANDS>,
    ) -> Result<bool, Error> {
        if !self.takes_turn() {
            return self.dispatch_barrier(serial, waits, interface, accesses);
        }
        self.unordered().turn();
        let wrote = self.dispatch_barrier(serial, waits, interface, accesses);
        self.unordered().turn();
        wrote
    }

    /// [`dispatch_hazards`](Self::dispatch_hazards), of a dispatch whose turn is noted.
    #[inline]
    fn dispatch_barrier<const COMMANDS: bool>(
        &mut self,
        serial: bool,
        waits: bool,
        interface: &Interface,
        accesses: &Accesses<'_, COMMANDS>,
    ) -> Result<bool, Error> {
        let serial = serial && (!COMMANDS || waits);
        let indirect = COMMANDS || accesses.indirect.is_some();
        let reach = Reach::Dispatches { indirect };
        let command = self.current()?;
        let owed = self.owed();
        let (marked, moved) = (self.again.marked, self.again.moved);
        let hazards = self.hazards();
        // In either kind of encoder: the barriers since a write of the arguments may have left
        // indirect argument reads out.
        let args = match COMMANDS {
            true => waits && hazards.unnamed_arguments_unordered(),
            false => (accesses.indirect).is_some_and(|([_, tracked], older, ..)| {
                hazards.arguments_unordered(tracked, older)
            }),
        };
        // Metal orders the dispatch after what the sets hold in a serial encoder, and after what
        // an owed barrier orders in either kind.
        let ordered = serial || owed.is_some();
        let again = marked.filter(|marked| moved == 0 && !indirect && marked.holds(hazards));
        #[cfg(debug_assertions)]
        if let Some(again) = again {
            assert!(
                hazards.hold(accesses.marks(interface), again.alone()),
                "a dispatch's accesses, marked by the one before it"
            );
        }
        if !ordered && !indirect {
            return Ok(match again {
                Some(again) => again.wrote,
                None => self.mark_moved(interface, accesses),
            });
        }
        // A read through an address outside every resource may have been of anything: it orders
        // after every write before it and before every write after it.
        let unbound = |hazards: &Hazards, writes: bool| {
            ordered
                && ((interface.reads_unbound && hazards.wrote())
                    || (interface.writes_unbound && hazards.touched())
                    || (writes && hazards.read_wild()))
        };
        let known = |again: &Marked| again.writes || (again.shares && again.alone());
        if let Some(again) = again.filter(known) {
            let depends = Depends {
                write: again.writes,
                read: false,
                shared: again.shares,
            };
            let source = depends.source(owed, false, unbound(hazards, true));
            let arguments = self.barrier(command, reach, source);
            // Sets left as they are hold its writes as arguments unordered still, which those
            // it makes behind the barrier are.
            if !again.alone() {
                self.hazards().restart(arguments);
                self.mark_dispatch(interface, accesses);
            }
            return Ok(again.wrote);
        }
        let mut depends = Depends::default();
        let mut writes = false;
        // Sets nothing was marked in since their last barrier hold nothing to depend on.
        if ordered && hazards.touched() {
            let overlaid = hazards.overlaid();
            for (ids, access) in accesses.buffers(interface) {
                writes |= access.writes();
                depends.on_access(hazards, overlaid, ids, access);
            }
            for (ids, access) in accesses.others(interface) {
                writes |= access.writes();
                depends.on_access(hazards, overlaid, ids, access);
            }
            if accesses.over {
                accesses.depend_on_older(interface, hazards, &mut depends);
            }
        }
        // Resources of one heap that lie apart in it share an id and no byte. Beside another
        // dependency the answer would change neither the barrier nor its source.
        if depends.shared && !depends.write && !depends.read {
            depends.shared = accesses.meets(interface, hazards);
        }
        let unbound = unbound(hazards, writes);
        let conflict = serial && (depends.any() || unbound);
        if owed.is_some() || conflict || args {
            let source = depends.source(owed, args, unbound);
            let arguments = self.barrier(command, reach, source);
            self.hazards().restart(arguments);
            return Ok(self.mark_dispatch(interface, accesses));
        }
        Ok(self.mark_moved(interface, accesses))
    }

    /// [`mark_dispatch`](Self::mark_dispatch), of the slots alone that hold another buffer since
    /// the encoder's last dispatch ([`Again::moved`](crate::command::Again::moved)) where the sets
    /// are as its marks left them, no barrier since: they hold every other access of this one.
    ///
    /// Not where either writes a resource that takes a shared id: which of the two a dispatch
    /// writes by ([`Marked::writes`], [`Marked::shares`]) is known of all its slots.
    fn mark_moved<const COMMANDS: bool>(
        &mut self,
        interface: &Interface,
        accesses: &Accesses<'_, COMMANDS>,
    ) -> bool {
        let (left, moved) = (self.again.marked, self.again.moved);
        let hazards = self.hazards();
        let left = left.filter(|left| {
            !COMMANDS && accesses.indirect.is_none() && !left.shares && left.holds(hazards)
        });
        let Some(left) = left else {
            return self.mark_dispatch(interface, accesses);
        };
        let mut marks = Marks::default();
        for (buffer, access) in accesses.moved(interface, moved) {
            let ids = [buffer.tracked_id(), buffer.id()];
            marks.add(hazards, ids, access);
            if ids[0] != ids[1] {
                let place = BufferObject::object(buffer).placement();
                hazards.mark_bytes(ids[0], place.map(|place| place.bytes()), access);
            }
            if accesses.over {
                for &id in buffer.older() {
                    hazards.mark_over(id, access);
                }
            }
        }
        if marks.shares {
            return self.mark_dispatch(interface, accesses);
        }
        let wrote = left.wrote | marks.writes;
        let alone = left.alone() && moved == 0;
        #[cfg(debug_assertions)]
        assert!(
            hazards.hold(accesses.marks(interface), alone),
            "a dispatch's accesses, marked by the one before it and by the slots that changed"
        );
        self.again.marked = Some(hazards.marked(alone, [left.writes | marks.writes, false], wrote));
        wrote
    }

    /// After a dispatch's hazards: what it writes for the textures over a buffer in an image of
    /// their own (`crate::over`), the buffers moved since the encoder's last dispatch alone where
    /// the segment holds the rest.
    // Inlined: both ways of a dispatch call it, and a caller alone would inline it.
    #[inline(always)]
    fn overs_dispatched<const COMMANDS: bool>(
        &mut self,
        interface: &Interface,
        accesses: &Accesses<'_, COMMANDS>,
    ) {
        let moved = self.again.moved;
        if moved != 0 {
            self.overs_moved(
                (accesses.moved(interface, moved))
                    .map(|(buffer, access)| (Reached::Buffer(buffer.span()), access)),
            );
            self.again.moved = 0;
        }
        self.overs_after_again(
            || accesses.overs(interface, true, true),
            interface.writes_unbound,
        );
    }

    /// Adds what a dispatch of a kernel of `interface` touches to the hazard sets, which the
    /// encoder's next dispatch may find so ([`Again::marked`]). True where it writes.
    fn mark_dispatch<const COMMANDS: bool>(
        &mut self,
        interface: &Interface,
        accesses: &Accesses<'_, COMMANDS>,
    ) -> bool {
        // Every buffer marked was looked up at its first use, which this asserts of each.
        #[cfg(debug_assertions)]
        accesses.older(interface).for_each(drop);
        let hazards = self.hazards();
        // An indirect dispatch marks its arguments too, which the next need not read.
        let alone = !hazards.touched() && !COMMANDS && accesses.indirect.is_none();
        let mut marks = Marks::default();
        for (ids, access) in accesses.buffers(interface) {
            marks.add(hazards, ids, access);
        }
        for (ids, access) in accesses.others(interface) {
            marks.add(hazards, ids, access);
        }
        let Marks {
            writes,
            shares,
            shared,
        } = marks;
        if accesses.over {
            accesses.mark_older(interface, hazards);
        }
        if shared {
            accesses.mark_bytes(interface, hazards);
        }
        let mut wrote = writes || shares;
        if interface.reads_unbound {
            hazards.mark_wild_read();
        }
        if interface.writes_unbound {
            hazards.mark_wild_write();
            wrote = true;
        }
        self.again.marked = Some(hazards.marked(alone, [writes, shares], wrote));
        wrote
    }

    /// [`record_dispatch`](Self::record_dispatch) of `groups` of `pipeline`, a kernel's plain one,
    /// and one of `twin`, its words twin, one of which its submission leaves to run
    /// (`crate::either`).
    #[cold]
    #[inline(never)]
    fn record_either(
        &mut self,
        core: &Core,
        pipeline: (vk::Pipeline, bool, bool),
        twin: vk::Pipeline,
        parameters: &mut Parameters,
        groups: [u32; 3],
    ) -> Result<(), Error> {
        let either = self.either(&groups, 0)?;
        let [plain, words] = either.placed();
        // The twin's dispatch goes with what the plain one's Vulkan command buffer has bound.
        self.room_for_indirect(2)?;
        let launch = Launch::Indirect(plain.buffer, plain.offset);
        self.record_dispatch(core, pipeline, parameters, &launch)?;
        let command = self.indirect_command()?;
        // SAFETY: as the dispatch recorded: the twin is a pipeline of the same layout and interface,
        // so it takes the sets and the window bound; its arguments lie in the ring.
        unsafe {
            self.bind_compute(
                core,
                command,
                (twin, Size::of(parameters.views.len()), pipeline.1),
            );
            (core.device).cmd_dispatch_indirect(command, words.buffer, words.offset);
        }
        self.keep_either(either);
        Ok(())
    }

    /// Binds `pipeline` where it is not bound, set 1 where `arrays` (its layout's, the texture and
    /// sampler arrays) and set 2 where `planes` (the second-plane array) and the command buffer has
    /// not, writes the parameters' ring block and
    /// its address, pushes the window, and records the dispatch, on `core`, the recording's
    /// device.
    fn record_dispatch(
        &mut self,
        core: &Core,
        (pipeline, arrays, planes): (vk::Pipeline, bool, bool),
        parameters: &mut Parameters,
        launch: &Launch,
    ) -> Result<(), Error> {
        let device = &core.device;
        if let Some(at) = parameters.block_address {
            let address = self.write_ring(&parameters.block)?;
            let at = at as usize;
            parameters.push[at..at + 8].copy_from_slice(&address.to_le_bytes());
            parameters.block_address = None;
        }
        let Parameters { push, views, .. } = parameters;
        debug_assert!(push.len() <= core.translator.profile().push_window() as usize);
        let command = match launch {
            Launch::Direct(_) => self.command(Reach::Dispatches { indirect: false }),
            Launch::Indirect(..) => self.indirect_command(),
        }?;
        // SAFETY: the command buffer is the current segment's, recording outside any render pass;
        // the pipeline is the device's, of its layout, and the window lies in the layout's one
        // push range, of `PUSH_STAGES`; every buffer a view names is bound in the encoder's slots,
        // which the command buffer keeps, or is the ring's.
        unsafe {
            if self.bound != Some(pipeline) {
                self.bind_compute(core, command, (pipeline, Size::of(views.len()), arrays));
            }
            if planes {
                self.bind_planes(core, command, vk::PipelineBindPoint::COMPUTE)?;
            }
            match views.is_empty() {
                true => self.count(Metric::AddressDispatches),
                false => self.bind_views(core, command, views)?,
            }
            if !push.is_empty() && self.push_needed(push) {
                device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, push);
            }
            match *launch {
                Launch::Direct(groups) => {
                    device.cmd_dispatch(command, groups[0], groups[1], groups[2]);
                }
                Launch::Indirect(buffer, offset) => {
                    device.cmd_dispatch_indirect(command, buffer, offset);
                }
            }
        }
        Ok(())
    }
}

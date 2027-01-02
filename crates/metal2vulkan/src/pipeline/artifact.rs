//! Pipeline artifacts: what `compile_*_pipeline` returns.
//!
//! Artifacts are immutable plain data; SPIR-V words sit behind an `Arc`, so clones are cheap. Every
//! module is valid for the profile it was compiled against, under exactly `requirements`. Encoding
//! for disk caches is `cache::PipelineArtifact`, not serde.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::sync::Arc;

use crate::cache::{Hash256, PipelineKey};
use crate::device::requirements::Requirements;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::graphics::GraphicsState;
use crate::pipeline::interface::PipelineInterface;
use crate::pipeline::layout::PipelineLayout;
use crate::pipeline::sym::SpecKey;
use crate::pipeline::vertex::VertexInputState;
use crate::vk;

/// A compiled render pipeline.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPipeline {
    pub key: PipelineKey,
    /// The fingerprint of the profile it was compiled for: a cache load checks it.
    pub profile: Hash256,
    /// Vertex, then fragment when rasterization is enabled. A post-tessellation vertex function's
    /// pipeline has the synthesized vertex and tessellation control stages, then its evaluation
    /// stage, then the fragment stage.
    pub stages: Vec<StageModule>,
    pub layout: PipelineLayout,
    pub vertex_input: VertexInputState,
    pub graphics: GraphicsState,
    pub dependencies: Vec<RuntimeDependency>,
    pub interface: PipelineInterface,
    /// Everything the modules need from the device (a superset of the enable set).
    pub requirements: Requirements,
}

impl RenderPipeline {
    /// The bytes this pipeline keeps live: its own storage, its stages' and its dependencies',
    /// and each stage's SPIR-V words, constant data, entry point, specialization constants,
    /// notes and attachment lists.
    ///
    /// This is what a bounded memo of compiled pipelines weighs an entry by where the entry is
    /// held rather than encoded. A memo that also stores the pipeline on disk has the encoding's
    /// length already and weighs by that; one that does not has this, which is the same quantity
    /// measured on the live object, so an entry is weighed the same whichever way it was kept and
    /// the memo's byte bound holds either way. Words a stage shares with another holder are
    /// counted here, as its encoding counts them.
    ///
    /// A floor rather than an exact total. The SPIR-V spans three orders of magnitude between
    /// pipelines and every word of it is counted; the layout, the vertex input, the graphics
    /// state, the interface, the requirements and each stage's strategy census are counted at
    /// their own sizes and their nested maps are not walked, so the figure is low by an amount
    /// bounded by Metal's slot and attachment counts, which no module can grow.
    pub fn footprint(&self) -> u64 {
        let stages: u64 = self.stages.iter().map(stage_footprint).sum();
        size_of::<RenderPipeline>() as u64
            + vector_bytes::<StageModule>(self.stages.capacity())
            + vector_bytes::<RuntimeDependency>(self.dependencies.capacity())
            + stages
    }
}

/// The heap bytes of a vector of `T` at `capacity`.
fn vector_bytes<T>(capacity: usize) -> u64 {
    capacity as u64 * size_of::<T>() as u64
}

/// The bytes `stage` keeps live beside its own storage, which its pipeline's `stages` vector
/// holds ([`RenderPipeline::footprint`]).
fn stage_footprint(stage: &StageModule) -> u64 {
    vector_bytes::<u32>(stage.spirv.len())
        + stage
            .constant_data
            .as_ref()
            .map_or(0, ConstantData::footprint)
        + vector_bytes::<SpecConstant>(stage.specialization.constants.capacity())
        + vector_bytes::<PrecisionNote>(stage.precision_notes.capacity())
        + vector_bytes::<u32>(
            stage.rounded_colors.capacity()
                + stage.own_pixel_textures.capacity()
                + stage.in_place_colors.capacity()
                + stage.in_place_textures.capacity(),
        )
}

/// A stage's constant data ([`StageModule::constant_data`]): its bytes, and where in them a constant
/// holds the address of another, which is known once the consumer has placed them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConstantData {
    pub(crate) bytes: Arc<[u8]>,
    pub(crate) addresses: Arc<[u32]>,
}

impl ConstantData {
    pub(crate) fn new(bytes: Arc<[u8]>, addresses: Arc<[u32]>) -> ConstantData {
        ConstantData { bytes, addresses }
    }

    /// How many bytes there are, a multiple of 16.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The bytes to write at `address`, a multiple of 16: the same for every address where no
    /// constant holds another's.
    pub fn at(&self, address: u64) -> Cow<'_, [u8]> {
        if self.addresses.is_empty() {
            return Cow::Borrowed(&self.bytes);
        }
        let mut bytes = self.bytes.to_vec();
        for &at in self.addresses.iter() {
            let word = (bytes.get_mut(at as usize..)).and_then(|rest| rest.first_chunk_mut::<8>());
            if let Some(word) = word {
                *word = u64::from_le_bytes(*word)
                    .wrapping_add(address)
                    .to_le_bytes();
            }
        }
        Cow::Owned(bytes)
    }

    fn footprint(&self) -> u64 {
        self.bytes.len() as u64 + vector_bytes::<u32>(self.addresses.len())
    }
}

/// A compiled compute pipeline.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputePipeline {
    pub key: PipelineKey,
    /// The fingerprint of the profile it was compiled for: a cache load checks it.
    pub profile: Hash256,
    pub stage: StageModule,
    pub layout: PipelineLayout,
    pub dependencies: Vec<RuntimeDependency>,
    pub interface: PipelineInterface,
    /// Answers for Metal's per-pipeline compute queries.
    pub metal_info: ComputePipelineMetalInfo,
    pub requirements: Requirements,
    /// How the kernel uses the buffers of its slots, for a report of a run that went wrong: it
    /// describes the kernel's AIR, and nothing about how to run the pipeline.
    /// [`content_digest`](Self::content_digest) leaves it out.
    pub buffers: KernelBuffers,
}

impl ComputePipeline {
    /// The bytes this pipeline keeps live: its own storage, its dependencies', and its stage's
    /// SPIR-V words, constant data, entry point, specialization constants, notes and attachment
    /// lists, counted as [`RenderPipeline::footprint`] counts a render pipeline's: what a bounded
    /// memo weighs an entry by where the entry is held rather than encoded. A floor, as that is:
    /// the layout, the interface and the requirements are counted at their own sizes.
    pub fn footprint(&self) -> u64 {
        size_of::<ComputePipeline>() as u64
            + vector_bytes::<RuntimeDependency>(self.dependencies.capacity())
            + stage_footprint(&self.stage)
    }
}

/// One stage's final SPIR-V and the facts the consumer needs to create its shader stage.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageModule {
    pub stage: vk::ShaderStage,
    /// The entry point name, one for every module.
    pub entry_point: &'static CStr,
    /// SPIR-V 1.5 words, relocated for this pipeline.
    pub spirv: Arc<[u32]>,
    /// The specialization constants with their defaults. A kernel's defaults are placeholders (a
    /// local size of 1): create each compute `VkPipeline` with the values its dispatch gives
    /// the constants' keys, never from this stage's defaults.
    pub specialization: SpecializationLayout,
    /// `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`, when the tier pins a size.
    pub required_subgroup_size: Option<u32>,
    /// Stage create flags (`REQUIRE_FULL_SUBGROUPS`). These flags at the default specialization's
    /// local size of 1 are invalid usage
    /// (`VUID-VkPipelineShaderStageCreateInfo-flags-02759`, or `-pNext-02757` with a required
    /// subgroup size).
    pub stage_flags: vk::PipelineShaderStageCreateFlags,
    /// Where the output deliberately differs from exact Metal semantics.
    pub precision_notes: Vec<PrecisionNote>,
    /// Which lowering strategies produced the module (coverage gate).
    pub strategies: StrategyCensus,
    /// The color attachments whose float writes this fragment stage rounds in the shader
    /// (`StageIo::rounded_colors`), sorted: a half-float attachment of a pipeline under
    /// `TextureWriteRoundingMode::NearestEven`, whose rounding no device's conversion gives. Each
    /// such write costs the stage's instructions per channel; empty for every other stage.
    pub rounded_colors: Vec<u32>,
    /// The texture slots this fragment stage reads only at the fragment's own pixel, sorted
    /// (`StageInterface::own_pixel_textures`): a draw's reads of such a slot lie inside the
    /// rectangle bounding its scissors, a pixel wider each way for its helper invocations, on a
    /// framebuffer below `2^24` pixels a side. Empty for every other stage.
    pub own_pixel_textures: Vec<u32>,
    /// The colour attachments this fragment stage reads in place where the pushed word says so,
    /// sorted (`StageInterface::in_place_colors`). Empty for every other stage.
    pub in_place_colors: Vec<u32>,
    /// The own-pixel texture slots this fragment stage reads in place where the slot's in-place
    /// word says so, sorted (`StageInterface::in_place_textures`). Empty for every other stage.
    pub in_place_textures: Vec<u32>,
    /// The private memory a thread of the stage keeps, in bytes
    /// (`StageInterface::private_bytes`): what `PrecisionNote::FunctionStorageAssumed`'s
    /// announcement names. 0 for a stage the link makes itself.
    pub private_bytes: u64,
    /// The stage's constant data, a multiple of 16 bytes, where the module holds none of it: the
    /// program-scope constants of a function that has 4 KiB of them or more, or a constant one
    /// pointer may name where it may also hold an address loaded from memory, or constants that hold
    /// the addresses of others. The consumer keeps the bytes in memory nothing writes, for as long as
    /// the pipeline runs, and pushes the stage their address (`PushField::ConstantDataAddress`).
    /// `None` for a stage with no such field.
    pub constant_data: Option<ConstantData>,
    /// What [`spirv`](Self::spirv) contains: its functions, blocks, instructions, structured
    /// constructs and loops.
    pub stats: ModuleStats,
}

impl StageModule {
    /// The SPIR-V as little-endian bytes, for consumers that take a byte slice.
    pub fn spirv_bytes(&self) -> Vec<u8> {
        self.spirv.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// What one translated module contains: the counts the finalize verifier takes of it on every
/// translation, in every build.
///
/// They are the module [`StageModule::spirv`] holds: the verifier counts the module it checked,
/// and serialization and relocation assign literals without adding or removing an instruction.
/// [`CompiledFunction::module_stats`](crate::library::CompiledFunction::module_stats) states the
/// same counts for a function compiled on its own, which its linked stage repeats.
///
/// A caller reads them to watch the size of what it hands a driver: a larger module costs more to
/// compile on the drivers measured. Canonicalization inlines every direct call before the module
/// is emitted, so the counts are the whole program's, not one function's.
///
/// How closely [`blocks`](Self::blocks) stands for the program a driver compiles depends on
/// [`functions`](Self::functions). A driver inlines before it charges, so a module of few
/// functions is one whose blocks are the program's; a module that calls a many-block function from
/// many sites holds a program far larger than its own blocks, and the two cases read alike in
/// `blocks` alone.
///
/// The counts compare one module against the next of the same shader, not one shader against
/// another. Measured cost per block differed several-fold between a synthetic module and a real
/// workload, so a per-block figure taken from one shader predicts nothing for the next;
/// [`instructions`](Self::instructions) is the second number for that reason.
///
/// [`blocks`](Self::blocks) alone does not say whose blocks they are. Translation adds blocks of
/// its own (inlining, and the structurizer's layout of control flow as SPIR-V requires), and the
/// input has blocks of its own, and a count that has risen can be either.
/// [`loops`](Self::loops) and [`constructs`](Self::constructs) separate them: the structurizer
/// makes no loop the input does not have, so a `blocks` that rises while `loops` holds still is
/// translation's own work or a changed shape of the same control flow, not new control flow in the
/// shader. The AIR side of that comparison is the caller's own, through `metal2vulkan-air`: for
/// the counts the input itself holds, before inlining, decode it and count the blocks of each
/// function's body (`metal2vulkan_air::decode`, then each `ir::Function`'s `body`); for the ones
/// canonicalization produced, walk the entry
/// [`DeviceProfile::specialized_entry`](crate::device::DeviceProfile::specialized_entry) gives,
/// which is that AIR specialized and canonicalized.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ModuleStats {
    /// Functions: the entry point, and the ones canonicalization and lowering left beside it.
    /// A module of few functions is one whose [`blocks`](Self::blocks) stand for the whole
    /// program a driver compiles.
    pub functions: u32,
    /// Basic blocks, over every function the module holds.
    pub blocks: u32,
    /// Blocks reachable from their function's entry, never above [`blocks`](Self::blocks). It is
    /// below it by the merge blocks SPIR-V requires a construct to declare that no path reaches —
    /// both arms of a conditional inside a loop leaving the construct, say — which the module
    /// terminates with `OpUnreachable`. A bound, not a lever: the difference is blocks the driver
    /// still reads and no invocation runs.
    pub reachable_blocks: u32,
    /// Instructions, phis and terminators. It moved with [`blocks`](Self::blocks) in every
    /// module measured, and is cheaper to reason about.
    pub instructions: u64,
    /// Structured constructs: selection, switch and loop headers.
    pub constructs: u32,
    /// Loops. The structurizer makes none of its own, so this is the input's own loop count.
    pub loops: u32,
    /// The entry's weight as the stage bound weighs it: its instructions with each call counted
    /// as its callee's body, as a driver inlines every call, and each subgroup instruction as 64
    /// instructions, after the repeated regions are rolled. A stage that weighs more
    /// than [`COMPILED_STAGE_WEIGHT`](crate::pipeline::COMPILED_STAGE_WEIGHT) is one whose
    /// creation may take the host's memory: `metal2vulkan-runtime` compiles it only in a helper
    /// process the consumer caps. 0 for a stage the link makes itself.
    #[cfg_attr(feature = "serde", serde(default))]
    pub entry_weight: u64,
}

/// How a kernel uses the buffers of its slots (`[[buffer(n)]]`, an element of an array of buffers
/// among them), counted once as it is compiled, over the function after inlining and
/// specialization. A buffer no instruction uses counts nowhere. Zero for a pipeline of another
/// kind of function.
///
/// The counts are of the instructions there are, not of what a run does: one behind a branch
/// counts, and [`reloaded`](Self::reloaded) is about the order of instructions, not about addresses.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct KernelBuffers {
    /// The buffers it reads and never writes.
    pub read_only: u32,
    /// The buffers it writes, those it also reads among them.
    pub written: u32,
    /// Of [`written`](Self::written), those with a load that can run after a store to the same
    /// buffer in one invocation: later in a block, in a block after it, or in a loop's next turn.
    pub reloaded: u32,
    /// It also uses memory through a pointer it loads from memory or makes from an integer (an
    /// argument buffer's, say), which none of the counts holds.
    pub loaded_pointers: bool,
}

/// The specialization constants a module declares.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpecializationLayout {
    /// In `SpecId` order.
    pub constants: Vec<SpecConstant>,
}

/// One specialization constant: its link-assigned id, meaning, size, and default.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpecConstant {
    pub id: u32,
    pub key: SpecKey,
    /// Size in bytes (4 for every key today).
    pub size: u32,
    /// The value the module uses when the consumer does not specialize it, as its low bytes.
    pub default: u64,
}

/// A runtime fact the pipeline depends on.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeDependency {
    pub fact: RuntimeFact,
}

impl RuntimeDependency {
    /// The dependency on `fact`.
    pub fn new(fact: RuntimeFact) -> RuntimeDependency {
        RuntimeDependency { fact }
    }
}

/// Answers to Metal's per-pipeline compute queries.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ComputePipelineMetalInfo {
    /// `maxComputeWorkGroupInvocations`, further limited in the flattened tiers, by emulated
    /// simdgroups' scratch, by the function's own maximum and by the descriptor's (a compute or
    /// tile descriptor's `max_total_threads_per_threadgroup`). A tile pipeline's
    /// (`Device::compile_tile_pipeline`) is at most 1024, the 32x32 tile threadgroup, and is the
    /// largest threadgroup of even sides within those limits, as Metal rounds it. A descriptor's
    /// `required_threads_per_threadgroup` does not change it. Metal's state answers that size's
    /// threads instead, and so does `metal2vulkan-runtime`'s.
    pub max_total_threads_per_threadgroup: u32,
    /// `maxTotalThreadsPerThreadgroup` on Apple's GPUs, before this device's limits: the least
    /// of 1024, the function's own maximum and the descriptor's (a compute pipeline answers a
    /// descriptor's limit as given, on an M3 Max and an M4), and a tile pipeline's
    /// rounded down to the largest threadgroup of even sides within it. A dispatch whose
    /// threadgroup is past it runs nothing, as plain Metal's does; one within it but past
    /// [`max_total_threads_per_threadgroup`](Self::max_total_threads_per_threadgroup) is this
    /// device's gap, refused typed. Apple's answer below 1024 for a kernel whose registers do not
    /// fit is not modeled.
    pub metal_max_total_threads_per_threadgroup: u32,
    /// Always 32.
    pub thread_execution_width: u32,
    /// Bytes of statically sized threadgroup memory: the static part of Metal's own layout
    /// (`KernelFacts::static_threadgroup_bytes`), as Metal reports it: rounded up to a multiple of
    /// 16 bytes. The threadgroup memory of
    /// ours beside it, an emulated simdgroup's scratch and the arena's minimum or a predicated
    /// walk's vote word, is not counted: the consumer counts it in each dispatch's total and
    /// refuses a threadgroup whose `[[threadgroup(n)]]` lengths fit beside this length and not
    /// beside it (`ThreadgroupMemorySize`, the device's gap).
    pub static_threadgroup_memory_length: u32,
    /// Echoed from the descriptor.
    pub support_indirect_command_buffers: bool,
}

/// A documented difference from exact Metal semantics that the output accepts. Each variant says
/// what differs. docs/PRECISION-NOTES.md, has its conditions, measurements and bounds under its
/// code ([`PrecisionNote::code`]). Validation derives each observation's comparison class from
/// these, never by hand; where it derives no tolerance from a note, a difference stays a mismatch
/// for review.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PrecisionNote {
    /// Widened half fma rounds twice.
    F16FmaDoubleRounding,
    /// A sample the module takes by gradients of its own, which carry its `bias`: it may pick
    /// another mip level and another anisotropic footprint than Metal's. Recorded for derivatives
    /// hoisted out of a per-fragment texture choice, for a bias that may pass the device's
    /// `maxSamplerLodBias` or that an anisotropic sampler applies to its footprint's minor axis
    /// alone, and, without `maintenance8`, for an implicit-level sample with a run-time texel
    /// offset.
    GradFromBias,
    /// A transcendental within Apple's stated bound rather than Metal's bits: the device's
    /// precision, for a call no other note bounds. Where the device's compiler takes one math mode
    /// for the whole entry, a precise function may answer a number for a NaN operand.
    DeviceTranscendentals,
    /// A float reduction whose association order can differ from Metal's: a `float` or `double`
    /// simdgroup sum or product, any float prefix sum or product, and the multiply-adds of
    /// simdgroup matrices. A `half` simdgroup sum or product takes Metal's measured order and
    /// records nothing.
    ReductionOrder,
    /// `float` denormals follow the device's own float controls, where Metal's answer at the
    /// denormal boundary is per operation: it flushes before rounding on some and keeps a denormal
    /// on others. Recorded where the module leaves an operation's denormals to the device. A lane
    /// may differ only where both answers lie at or below the smallest normal of its format.
    DeviceDenormals,
    /// A pixel-coordinate sampler's coordinate, divided by the texture's level-0 size, goes to the
    /// device's normalized sampler, which reads it in its own arithmetic. Within a few units in the
    /// last place of the edge of a linear filter's pair of texels, a gather's block or a step of
    /// the filter's weight, it may read the neighbouring one, where Metal reads the coordinate as
    /// given. A nearest sample reads Metal's texel and records nothing.
    PixelSamplerScaling,
    /// Float division, remainder, square root, fused multiply-add and dot products within Vulkan's
    /// precision bounds (2.5 units in the last place for a division, a possibly unfused `Fma`)
    /// rather than correctly rounded. Also a depth range or a viewport folded into a vertex
    /// function's position, and a fragment function's own blend into a 32-bit float attachment,
    /// which round where Metal's fixed function does not. And OpenCL C's maths functions that
    /// Metal's shading language has not (`erf`, `cbrt`, `pown` and their like), which the module
    /// computes within OpenCL C's bound.
    DeviceArithmetic,
    /// An operation that must keep signed zeros, infinities and NaNs runs without
    /// `SignedZeroInfNanPreserve`, which the device does not support at its width. A zero may take
    /// either sign there, and a NaN test and a NaN or infinite result are the device's own.
    DeviceSignedZeroInfNan,
    /// A ray intersection traversed by the device's ray query: the hit distance and the
    /// barycentrics are the device's arithmetic, and the conventions no reading of Metal has
    /// settled are the translation's.
    DeviceRayIntersection,
    /// Float arithmetic whose AIR lets a compiler group or fuse it with a neighbouring operation
    /// (`contract` or `reassoc` on both, or an `llvm.fmuladd`). The device's compiler groups by its
    /// own choice, or the module keeps the AIR's order, where Metal's compiler takes its own. The
    /// roundings differ, by any amount relative to the result where a sum of mixed signs is grouped
    /// otherwise.
    FastMathRewrites,
    /// A tessellation pipeline's vertex order: Metal's clockwise output winding is declared
    /// `VertexOrderCcw` and its counter-clockwise one `VertexOrderCw`, under Vulkan's default
    /// upper-left domain origin. On a driver that maps them otherwise, every generated triangle's
    /// facing would be reversed.
    TessellationWinding,
    /// A tessellation pipeline's factors at the edges of Metal's stated rules: a subnormal edge
    /// factor is positive and does not cull, where a device's flush to zero would cull the patch,
    /// and a NaN inside factor takes the lower end of the level's range.
    TessellationFactorEdgeCases,
    /// A tessellation pipeline with `tessellationFactorScaleEnabled` multiplies each factor by the
    /// encoder's scale rounded to `half`, exactly in `float`, after the cull. How Metal rounds a
    /// fractional partition's product is not read.
    TessellationFactorScale,
    /// A tessellation pipeline whose factor step function is per instance reads instance `i`'s
    /// factors at `i · instanceStride`, `i` counting the draw's base instance as `[[instance_id]]`
    /// does. Whether Metal's step counts from the base instance is not read; a base instance of 0
    /// is exact.
    TessellationFactorInstance,
    /// A tessellation pipeline of a fractional partition drawn through the device's tessellation
    /// stages. Vulkan leaves where a fractional spacing places its vertices to the implementation,
    /// where Metal's tessellator places them by its own rule.
    TessellationFractionalSpacing,
    /// An 8-bit float converts to an integer from the format's documented value with Metal's
    /// saturating rule, where Metal on an Apple M3 extends the carrier byte as an integer, the same
    /// for every format. The widening to a float records nothing: Metal does not compile it there.
    Fp8Value,
    /// A fragment function of a multisampled pipeline reads a value Metal reads at the pixel's
    /// center (a centroid varying, `[[position]]`'s z or w, `[[point_coord]]`,
    /// `[[barycentric_coord]]`) where Vulkan evaluates it at a position of the implementation's
    /// within the fragment. It differs from Metal's by at most its change over half the pixel's
    /// diagonal, a centroid varying by its change across the covered area.
    MultisamplePosition,
    /// A filter the module emulates by fetches sums its taps in the device's `f32` arithmetic,
    /// where Metal's sampler has fixed-point weights and sums of its own: Metal's bicubic filter on
    /// every format, an extended-range texture's linear filters, and a 4:2:2 texture's linear
    /// sample. The footprint, the addressing, the level and the clamps are Metal's. A lane may
    /// differ by a few steps of the format's grid, and by 1/64 of the two levels' difference under
    /// a linear mip filter.
    BicubicFilterArithmetic,
    /// A `float` NaN's bit pattern is the device's, where Metal answers `0x7fc00000` for its float
    /// arithmetic and functions. Recorded for a `float` operation that can produce a NaN and is
    /// left to the device, and for a NaN the device converts: a 16-bit float texel's read, a
    /// texture write or color output in a half or small float format, and a vertex attribute
    /// narrower than 32 bits.
    DeviceNanEncoding,
    /// The device compares a depth texture's texels. Vulkan gives a depth image no value outside
    /// `[0, 1]` without `VK_EXT_depth_range_unrestricted`, which no runtime enables, where Metal's
    /// `Depth32Float` holds any `float`: a comparison with such a texel can differ, and one within
    /// `[0, 1]` is exact.
    RestrictedDepthRange,
    /// An explicit-gradient sample of a cube texture takes Metal's footprint in the form Vulkan's
    /// rule reads. The level is the device's logarithm of the footprint and, if anisotropic, the
    /// taps are the device's, so a level or blend near a boundary can differ from Metal's.
    CubeGradientFootprint,
    /// A texture access or a color input with a `half` result is the device's `float` texel rounded
    /// to nearest even, where Metal converts the texel by the bound format: within one `half` ulp
    /// of Metal's, but a 32-bit float texel past `±65504`, which Metal saturates in a sample, is
    /// the infinity of its sign.
    HalfTexelConversion,
    /// A `half` or `float` texel of an sRGB format is the device's decode, or the module's decode
    /// of the codes (a storage alias, a texture buffer held as words, `BGR10_XR_sRGB`) by the
    /// device's division and `Pow`, where Metal decodes through its twelve-bit table and filters
    /// the decoded steps. An 8-bit code read within a third of a code of Metal's value where
    /// measured; a filter of `BGR10_XR_sRGB` codes of unlike texels can lie far from it.
    SrgbTexelDecode,
    /// A vertex, fragment, object or mesh function keeps more private memory than the floor, 16 KiB
    /// a thread, up to the 192 KiB Metal was measured to hold (`device::function_storage`). Vulkan states no
    /// amount a driver holds: past it a driver can answer wrongly or hang the GPU with no error.
    FunctionStorageAssumed,
    /// A fragment function runs a non-quad simdgroup operation before a discard, in a shape where
    /// Metal's placement of it is not known. The module keeps the operation ahead of the discard
    /// and counts a quad the discard drops whole, which Metal's may leave out.
    QuadsCountedBeforeDiscard,
    /// A texel offset on a repeating or mirrored axis, in a bicubic filter. Metal drops it by the
    /// base-level size of the texture a view was made from, and the module reads the bound view's, so
    /// on some views it keeps an offset Metal drops and reads the footprint one offset away.
    ViewBaseTexelOffset,
    /// A color the device converts to a format's codes or small floats: a fragment function's
    /// output or blend, a storage texture's write, and the runtime's clears, fills and stores of
    /// planes. Near a tie between two codes the device may store the other one, where Metal rounds
    /// a unorm channel's exact product to nearest, a tie up, and an sRGB one by its twelve-bit
    /// table. A blend is bounded per device alone (docs/PRECISION-NOTES.md has the figures). An
    /// integer past a channel's range too, which Metal stores as the channel's nearest value and
    /// Vulkan leaves undefined.
    DeviceColorConversion,
    /// A fragment function reads a varying the device interpolates. Vulkan states no precision for
    /// interpolation, and every device measured but MoltenVK rounds most lanes otherwise than
    /// Metal, up to about `3e-4` apart on lavapipe and `1.5e-4` elsewhere.
    DeviceInterpolation,
    /// A fragment function runs a quad or simdgroup operation. A device may shade a triangle it
    /// clips as several triangles, so a quad on a seam between them runs once per piece, with the
    /// other piece's pixels as helper invocations, where Metal shades the quad once. Metal permits
    /// a partly occupied quad.
    QuadsSplitByClipping,
    /// A fragment function's simdgroup operation, its `[[thread_index_in_simdgroup]]`, or a helper
    /// query beside a discard: it runs over the pixels the device's rasterizer packs into a
    /// subgroup, which are others than an Apple GPU packs into a simdgroup. Metal does not fix
    /// which pixels share one, so the answer is one its API allows. A subgroup of fewer than 32
    /// lanes runs as a partly occupied simdgroup.
    FragmentSimdgroupGrouping,
    /// A blended write into a half-float color channel under
    /// `TextureWriteRoundingMode::NearestEven`: Metal rounds the blend's result to nearest even,
    /// and the device's blend by its own rounding, so a value off the `half` grid may store the
    /// neighbouring `half`.
    BlendedWriteRounding,
    /// A blend into an attachment held with its channels rotated (`ARGB8Unorm`), but for a minimum,
    /// a maximum and factors of zero and one. A device may compute color and alpha factors apart,
    /// and the rotation moves Metal's blue into the image's alpha, so a channel may store one code
    /// apart from Metal's.
    RotatedBlendRounding,
    /// The sampler resource IDs of a pipeline state whose linked visible functions bring constexpr
    /// samplers may be other than Metal's, which numbers them in an order the pipeline's inputs do
    /// not decide. Only the IDs of sampler states made while such a state lives can differ; no
    /// shader value does.
    LinkedSamplerNumbering,
    /// [`PrecisionNote::PixelSamplerScaling`] through an argument buffer's sampler: whether an
    /// access takes it only the bound state decides, so every access through a sampler whose word
    /// the compile cannot read records it. A nearest sampler of one level reads Metal's texel, but
    /// at a negative subnormal coordinate, which the device's `floor` reads.
    ArgumentPixelSamplerScaling,
    /// A `half` color output that reaches a blend, or a conversion, Metal makes otherwise: without
    /// fast math Metal blends it in `half` arithmetic, or as a multiply-add of the `half` in
    /// `float`, where the device's blend adds in `float` and rounds once; with no math mode named
    /// Metal may keep the output's last operation at `float`. A blended channel may differ by up to
    /// 2.5 units in the last place of a `half` at the largest operand's magnitude, or 1 or 2 codes
    /// of a normalized format.
    HalfOutputPrecision,
    /// A vertex or mesh function writes a point size on a device whose `pointSizeRange` ends below
    /// Metal's largest point, 511 pixels
    /// ([`Limits::max_point_size`](crate::device::Limits::max_point_size)): a point between the two
    /// draws as large as the device's bound, smaller than on Metal.
    DevicePointSize,
    /// A multisampled pipeline's fragment function reads `[[sample_mask]]`, or a centroid varying
    /// once per pixel. Apple's GPU draws a triangle that extends past the viewport as pieces, and a
    /// pixel on their shared edge may run once per piece, each reading its piece's coverage, where
    /// the device gives the coverage by the whole primitive or by pieces of its own.
    ClippedCoverageSplit,
    /// A multisampled pipeline's fragment function that reads `[[sample_mask]]` and, on Metal, runs
    /// once per covered sample: here it runs once per pixel and its body once per covered sample.
    /// Every sample Metal writes is written, but with the last pass's outputs, so a sample differs
    /// where the passes compute different outputs.
    LoopedSampleOutputs,
    /// A `half` color output of a fast-math module. Metal's compiler folds the attachment's blend
    /// and conversion into the function and groups them per pipeline, where the device blends the
    /// output's `half`. Under a blend a value lies within three units in the last place of a `half`
    /// of Metal's at the largest operand's magnitude; without one, the attachment's code may be one
    /// apart.
    HalfOutputFastMathBlend,
    /// A sample, gather, comparison or level query by the device's own sampler: its filter,
    /// footprint, level, anisotropy, decode and comparison, a cube's face at a tie and a subnormal
    /// coordinate's reading are the device's. A linear filter of a 2D texture of one level lies
    /// within about 1/255 of Metal's in any channel on the devices measured, 1.8/255 of an sRGB
    /// one; the rest is not measured. A constant texel offset is added, as Metal's documentation has
    /// it, on a repeating or mirrored axis of 3, 5, 6 or 7 texels too, where Apple's GPUs drop it.
    DeviceSampling,
    /// A `float` or `half` math-library function by the device's own instruction: within Vulkan's
    /// precision table for it, where Metal promises 4 to 6 units in the last place precise and its
    /// fast-math table fast. The special operands of `fabs`, `sign`, `fract` and the fast
    /// functions, and a `half` result's signed zero, are the instruction's.
    NativeTranscendentals,
    /// A `float` or `half` division, or Metal's fast division or reciprocal, by the device's
    /// `OpFDiv`: within 2.5 units in the last place, where Metal's precise division is correctly
    /// rounded. A `half` one is the `float` quotient of the widened operands rounded to `half`.
    NativeDivision,
    /// A fused multiply-add by the device's `Fma`, which Vulkan lets round the product and then the
    /// sum, where Metal rounds once. A result lies within half a unit in the last place of the
    /// product plus half a unit of the result, in its own format, but where the unfused product
    /// overflows and Metal's fused result is finite.
    NativeFma,
    /// A read, sample or gather with a `float` result, or a `float` color input, takes the device's
    /// own conversion of the texel's codes: a normalized code within one `f32` ulp of Metal's
    /// correctly rounded quotient, or within 0.18 of a code where the device widens a 5- or 6-bit
    /// channel, or 0.015 a 10-bit one, by replicating its bits. A float texel's NaN is the device's
    /// encoding, and a gathered or sampled denormal may be a zero.
    DeviceTexelConversion,
    /// A vertex attribute of a normalized format by fixed-function vertex input, or of a 16-bit one
    /// by the shader's product: within one `f32` ulp of Metal's correctly rounded quotient, or one
    /// `half` ulp of a 16-bit format read as `half`. lavapipe's per-instance fetch reads the most
    /// negative signed code unclamped, where Metal reads -1.
    DeviceVertexConversion,
    /// A `half` value rounded, widened or narrowed by the device's 16-bit conversion, or computed
    /// by its 16-bit instructions. Vulkan leaves the rounding's direction and 16-bit denormals to a
    /// device without the 16-bit float controls, and a driver's compiler may fold the conversion
    /// away or fuse it even with them. A result lies within one unit in the last place of the
    /// `half`, or is the unrounded `float` where the conversion is folded, which compounds across
    /// operations.
    NativeHalfConversion,
    /// A `half` result computed in `float` and rounded by the device's `OpQuantizeToF16`, on a
    /// device without `shaderFloat16`: within one unit in the last place of the `half`, but a value
    /// below the smallest normal `half` may round to a zero of either sign, and one from 65504 up
    /// to 65520 to infinity. An integer's `half` rounds exactly.
    NativeHalfQuantize,
    /// A NaN's sign and payload are the device's: an operation's NaN result, a `half` NaN widened
    /// from its bits or narrowed to them, and a signalling NaN constant the module moves. Metal
    /// answers its canonical NaN, or keeps an operand's bits (`fneg`, `fabs`, a `half` `fract`, a
    /// stored `half`). A NaN is a NaN on both.
    NativeNanEncoding,
    /// A minimum, maximum, clamp, `saturate` or `median3` by the device's `NMin`, `NMax` or
    /// `NClamp`, and a float simdgroup or quad minimum or maximum. The result is one of the
    /// operands, Metal's but at three ties: the bits of two NaNs, `+0` beside `-0`, and an `f32`
    /// denormal beside a zero or a denormal.
    NativeMinMax,
    /// Metal's `dot` on `float` and `half` by the device's `OpDot` rather than Metal's fused chain
    /// of its products. A `float` one of `n` lanes lies within `(3n - 1) * 2^-24 * sum |a_i * b_i|`
    /// of Metal's; docs/PRECISION-NOTES.md states the `half` bounds.
    NativeDot,
    /// Metal's `mix(x, y, t)` on `float` and `half` by the device's `FMix` rather than `fma(t, y,
    /// fma(-t, x, x))`. A `float` one lies within `2^-21 * (|x * (1 - t)| + |y * t|)` of Metal's;
    /// docs/PRECISION-NOTES.md states the `half` bounds.
    NativeMix,
    /// `air.pack` and `air.unpack` of a normalized format, and the module's own conversions of
    /// formats Vulkan lacks (extended-range, padded 10-bit, bfloat, an sRGB format through its
    /// codes), by the device's pack instructions, multiply and `Pow`. A packed code lies within one
    /// of Metal's and an unpacked value within 2.5 units in the last place; a NaN may store any
    /// code where the entry does not keep NaNs.
    DevicePackConversion,
    /// A tessellation pipeline drawn through the device's tessellation stages. The domain points
    /// are Metal's; the order of a patch's triangles, each one's first corner and the triangles
    /// that join its rings are the device's. So a flat varying, a value interpolated across another
    /// triangulation and the order of blending within a patch may differ.
    TessellationTriangleOrder,
    /// A branch whose arms hold a quad or simdgroup operation that would answer over the branch's
    /// whole block if Metal's compiler speculated the arms, in a shape no measurement covers (a loop
    /// of a literal trip count that a `break` leaves is one). The branch keeps the AIR's lanes, so
    /// that operation may answer over the lanes that take the arm where Metal's answers over the
    /// block's.
    UnmeasuredGroupSpeculation,
    /// An extended-range texture's fragment sample at an implicit level or with explicit gradients,
    /// whose texels the shader reads: it takes Vulkan's level of detail and then Metal's level
    /// rule. Metal's level of detail from derivatives is not measured, so the sample may read
    /// another level or filter than Metal's near a boundary.
    DeviceSampleLevel,
    /// Alpha-to-coverage under `TextureWriteRoundingMode::NearestEven` with a half-float attachment
    /// 0: Metal stores the rounded alpha and covers by the alpha before rounding, and here both
    /// read the rounded one. A fragment whose alpha lies within half a `half` step of a coverage
    /// threshold may cover one sample more or fewer.
    CoverageReadsRoundedAlpha,
    /// Alpha-to-coverage by the device's own algorithm, which Vulkan does not specify, where
    /// Metal's is an ordered dither of the pixel's position. A pixel may cover other samples than
    /// on Metal: within one sample on lavapipe, the device measured, and at one sample a whole
    /// fragment stored or dropped.
    DeviceAlphaCoverage,
    /// `interpolate_at_offset`, which Metal evaluates at the offset as given, at any distance and
    /// on no grid. The device reads at the offset clamped to its interpolation range and rounded to
    /// its `subPixelInterpolationOffsetBits`: within half a step of Metal's inside the range, and
    /// at the range's nearer end past it.
    DeviceInterpolationOffset,
    /// A perspective input read at a sample or an offset. A device may answer with the pixel
    /// center's value extrapolated along the quad's coarse derivatives, as RADV does, where Metal
    /// interpolates in perspective at the location. The read is off by the input's curvature across
    /// the distance; a no-perspective input is exact and records nothing.
    ExtrapolatedInterpolation,
    /// A framebuffer fetch that Vulkan orders between draws alone, where Metal orders it within a
    /// draw too, in primitive order. Overlapping fragments of one draw may read the texel from
    /// before the draw, so a read-modify-write may lose an application; a draw whose primitives do
    /// not overlap is exact. It is recorded for the reads the consumer can order as well.
    UnorderedFetchWithinDraw,
    /// A private logic operation through Vulkan's `logicOp`
    /// ([`GraphicsState::logic_op`](crate::pipeline::GraphicsState::logic_op)) into a 10-bit or
    /// signed normalized attachment. Vulkan operates on the channel's own codes, where Metal widens
    /// 10-bit codes to 16 bits and reads a signed channel's lowest code as the one above it. The
    /// stored code may differ, by a distance nothing bounds.
    NativeLogicOperation,
    /// A sampler state's `lodBias` the device's samplers cannot add as it is
    /// ([`DeviceLodBias`](crate::metal::sampler::DeviceLodBias)): past the device's
    /// `maxSamplerLodBias` they add that limit, and a NaN or, where the portability subset
    /// withholds the bias, any bias they add as none. A sample may read another level than Metal's.
    /// The sampler state carries it. A stage carries it for a fragment's sample with a `bias` the
    /// run states through a sampler without a bias of its own: the device stops that one at its
    /// limit too, where Metal adds the whole of it.
    CappedLodBias,
    /// A simdgroup or quad operation, or a barrier whose lanes depend on reconvergence, on a device
    /// without maximal reconvergence. After divergent control flow the device decides which lanes
    /// run it together, where Metal's lanes reconverge maximally, so it may see other lanes active
    /// than Metal's.
    DeviceReconvergence,
    /// A single-sampled signed normalized color attachment. Metal's pass, once it draws, stores a
    /// channel's minimum code as the code above it, of the same value, in every texel of each 32 by
    /// 32 tile a draw reaches; the device's pass keeps the bytes its draws do not write.
    SnormMinimumKept,
    /// A draw of triangles under a depth bias: the slope measure, and a fixed-point depth's unit,
    /// are the device's. Apple states neither, and Metal biases a `Depth16Unorm` depth by a rule of
    /// its own. The runtime's render encoder carries it.
    DeviceDepthBias,
    /// A depth test or write of a 32-bit float depth: a driver may compare a denormal depth as
    /// zero, or below zero for a negative one, and may store one as zero, where Metal keeps it and
    /// compares it by its value. The runtime's depth-stencil state carries it.
    DepthDenormals,
    /// `generateMipmapsForTexture:` of a filterable format: each level is the device's linear
    /// filter of the one above, its blit. Metal filters bilinearly at the same scaled centres by
    /// Apple's datapath, whose answers differ between Apple's own GPUs. The runtime's blit encoder
    /// carries it.
    DeviceFilteredMipmaps,
    /// A multisample color resolve by Vulkan's `AVERAGE`, which leaves the average's rounding and
    /// the sRGB conversion to the device; or, of a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` attachment,
    /// by the runtime's own draw, which averages the decoded values in `float`. A normalized channel lies within one code of Metal's and
    /// an sRGB one within two on the devices measured; a float channel may differ in its last bits.
    /// The runtime's render pass carries it.
    DeviceRoundedResolve,
    /// A block-compressed texture's texels are the device's decode of its blocks, where Metal
    /// interpolates a block's endpoints with 6-bit weights. Its blocks' bytes, copies and sizes are
    /// Metal's. The runtime's texture carries it.
    CompressedTexelDecode,
    /// A single-sampled `RGB9E5Float` color attachment. Metal's pass, once it draws, stores a word
    /// whose largest mantissa is below 256 normalized, the same value under a smaller exponent, in
    /// every texel of each tile a draw reaches; the device's pass keeps the words its draws do not
    /// write.
    SharedExponentKept,
    /// A sampler that reads an opaque-black border. Through a view whose component mapping is not
    /// the identity, on a device without `borderColorSwizzleFromImage`, Vulkan leaves the border
    /// texel undefined, where Metal reads the border colour through the swizzle. The sampler alone
    /// decides it.
    SwizzledOpaqueBlackBorder,
    /// A draw of lines, a mesh function's among them, covers the pixels of Vulkan's Bresenham rule,
    /// where Metal covers the pixels whose diamond a line exits. A fragment may lie up to one pixel
    /// apart, and the count differ by one. A line wider or narrower than one pixel, which Metal draws
    /// as the parallelogram of its width, covers a whole number of pixels across, at least one and at
    /// most the widest of the device's `lineWidthRange`, or one without `wideLines`. At more than one
    /// sample a pixel, where Metal covers the samples inside that parallelogram, and under alpha to
    /// coverage or alpha to one, the line covers the device's default rule's. The runtime's draw of
    /// lines carries it.
    DeviceLineRasterization,
    /// A fragment function that writes memory, in a multisampled pipeline, runs as many times per
    /// pixel as the device runs it, so its writes, and what it derives from them, repeat as often.
    /// An Apple M3 Max runs such a function once per covered sample; documented Metal names no
    /// count.
    DeviceFragmentRuns,
    /// A visibility result's count of samples is the device's occlusion query's, precise for
    /// `Counting`; a `Boolean` one is no count, and nonzero where a sample passed. Vulkan
    /// lets a device drop killed fragments, or count a sample once per color output, where Metal
    /// documents the samples that passed the depth and stencil tests. The runtime's render encoder
    /// carries it.
    DeviceOcclusionCount,
    /// A vertex function's simdgroup or quad operation, a post-tessellation one's included, runs
    /// over the vertices the device packs into a subgroup, in its lane order. Metal's shading language defines these functions for kernel
    /// and fragment functions alone, and an Apple M3 Max groups 32 consecutive vertices.
    VertexSimdgroupGrouping,
    /// An upload of bytes into a 32-bit float depth. Metal keeps every `float` bit for bit; Vulkan
    /// takes none outside `[0, 1]` into a depth aspect, so such a texel is the device's, and so is
    /// every later read or comparison of it. A value within `[0, 1]` is exact but for a denormal or
    /// `-0.0`. The runtime's texture carries it.
    RestrictedDepthUpload,
    /// A fragment function that writes `[[stencil]]`, no color and no memory on a device without
    /// `VK_EXT_shader_stencil_export`, whose draws store the values behind them. Under three kinds
    /// of depth-stencil state, fragments of one draw that overlap may leave the bits of two, or
    /// lose a change between them: `Replace` as the stencil or the depth test fails; any change of
    /// the bits a `Replace` writes but `Replace` and `Zero` as a fragment passes; and faces that
    /// replace other bits, or one that zeroes some of those the other replaces, under a depth test
    /// that writes. Every other draw is exact, and so is one that covers each sample once.
    StencilOutputOverlap,
    /// A `half` held at 16 bits on a device that offers no 16-bit `DenormPreserve`: an operation, a
    /// rounding, a read or a write may take a `half` denormal as the zero of its sign, where Metal
    /// keeps it.
    DeviceHalfDenormals,
    /// A copy of bytes into a multisample texture's 16-bit depth, which the runtime draws in as
    /// `(c + 1/4) / 65535`. A device that rounds to nearest or toward zero stores Metal's code `c`;
    /// Vulkan also allows `c + 1`. A runtime's save and restore of 16- and 24-bit depths carries it
    /// too.
    RoundedSampleDepthCopy,
    /// A blend into an extended-range attachment, by the shader in `float` or by the device on the
    /// image's codes. Each draw rounds the result to a code, where Metal blends `half` values and
    /// its tile keeps them through the pass. A draw stores Metal's code or one beside it where the
    /// source lies in the code range, and up to 4 codes apart in `BGR10_XR_sRGB`. A NaN channel may
    /// store any code.
    ExtendedRangeBlend,
    /// A blend of [`PrecisionNote::ExtendedRangeBlend`] whose source term, or a destination factor
    /// from a second output, can leave `[0, 1]`, where Vulkan clamps it. Such a source stores a
    /// code up to 770 from Metal's under the worst factors. A fade by a blend color outside
    /// `[0, 1]`, which Vulkan clamps too, stores a code up to 439 from Metal's.
    ExtendedRangeBlendWindow,
    /// A linearly filtered sample of a texture held as its planes: the device filters each plane
    /// and the module converts the filtered codes, where Metal filters its own converted texels. A
    /// nearest sample and a read are Metal's. The bounds, by format and surface, are
    /// docs/PRECISION-NOTES.md's: up to 0.33 of the range over noise, 0.03 over a smooth gradient.
    PlaneSampleConversion,
    /// A fragment function reads an extended-range attachment: it decodes the stored code and
    /// rounds it to `half`, where Metal's tile holds the `half` each draw wrote until the store.
    /// After a draw or a clear of the same pass a channel reads within half a code of Metal's;
    /// after a load it reads Metal's value. Of a padded 10-bit attachment that tile's `half` is
    /// not clamped, so a value outside `[0, 1]` written in the pass reads `0` or `1`.
    ExtendedRangeFetch,
    /// A color input read in place through the attachment's tile image, whose value Vulkan leaves
    /// undefined in a helper invocation on some devices. A derivative of it, or an implicit-level
    /// sample at a coordinate computed from it, may differ from Metal's at a primitive's edge.
    UndefinedFetchInHelpers,
    /// The levels past the first of a tiled texture of an integer format or `RGB9E5Float`, which
    /// Metal's GPUs each make their own way. The runtime makes an integer format's from the
    /// bottom-right texel of each 2x2, one Mac GPU's answer, and `RGB9E5Float`'s zero. The
    /// runtime's buffer carries it.
    GpuDefinedTiledLevels,
    /// A `BGR10_XR` blend by the source's alpha writes the format's two padding bits as zeros, as
    /// Apple documents them, where Metal's store on an Apple M3 Max writes ones. No read of the
    /// format sees them, only the texture's bytes.
    ExtendedRangeDocumentedPadding,
    /// A thread or threadgroup pointer converted to an integer, or a threadgroup pointer kept in
    /// memory threads share, is its offset in the thread's or the threadgroup's own memory, where
    /// Metal's is an address of its own. The round trip, equality, distances inside one object, an
    /// object's alignment and null's 0 are Metal's; the number is not.
    ThreadPointerBits,
}

impl PrecisionNote {
    /// The note's stable code, `metal2vulkan-degrade-` and the note's name in kebab case
    /// (`NativeFma` is `metal2vulkan-degrade-native-fma`): the name `docs/PRECISION-NOTES.md` of
    /// degrade notices gives it, and the one a caller announces it by. `metal2vulkan-runtime`
    /// records each state's notes at the state's creation and announces none itself.
    pub const fn code(self) -> &'static str {
        match self {
            PrecisionNote::F16FmaDoubleRounding => "metal2vulkan-degrade-f16-fma-double-rounding",
            PrecisionNote::GradFromBias => "metal2vulkan-degrade-grad-from-bias",
            PrecisionNote::DeviceTranscendentals => "metal2vulkan-degrade-device-transcendentals",
            PrecisionNote::ReductionOrder => "metal2vulkan-degrade-reduction-order",
            PrecisionNote::DeviceDenormals => "metal2vulkan-degrade-device-denormals",
            PrecisionNote::PixelSamplerScaling => "metal2vulkan-degrade-pixel-sampler-scaling",
            PrecisionNote::DeviceArithmetic => "metal2vulkan-degrade-device-arithmetic",
            PrecisionNote::DeviceSignedZeroInfNan => {
                "metal2vulkan-degrade-device-signed-zero-inf-nan"
            }
            PrecisionNote::DeviceRayIntersection => "metal2vulkan-degrade-device-ray-intersection",
            PrecisionNote::FastMathRewrites => "metal2vulkan-degrade-fast-math-rewrites",
            PrecisionNote::TessellationWinding => "metal2vulkan-degrade-tessellation-winding",
            PrecisionNote::TessellationFactorEdgeCases => {
                "metal2vulkan-degrade-tessellation-factor-edge-cases"
            }
            PrecisionNote::TessellationFactorScale => {
                "metal2vulkan-degrade-tessellation-factor-scale"
            }
            PrecisionNote::TessellationFactorInstance => {
                "metal2vulkan-degrade-tessellation-factor-instance"
            }
            PrecisionNote::TessellationFractionalSpacing => {
                "metal2vulkan-degrade-tessellation-fractional-spacing"
            }
            PrecisionNote::Fp8Value => "metal2vulkan-degrade-fp8-value",
            PrecisionNote::MultisamplePosition => "metal2vulkan-degrade-multisample-position",
            PrecisionNote::BicubicFilterArithmetic => {
                "metal2vulkan-degrade-bicubic-filter-arithmetic"
            }
            PrecisionNote::DeviceNanEncoding => "metal2vulkan-degrade-device-nan-encoding",
            PrecisionNote::RestrictedDepthRange => "metal2vulkan-degrade-restricted-depth-range",
            PrecisionNote::CubeGradientFootprint => "metal2vulkan-degrade-cube-gradient-footprint",
            PrecisionNote::HalfTexelConversion => "metal2vulkan-degrade-half-texel-conversion",
            PrecisionNote::SrgbTexelDecode => "metal2vulkan-degrade-srgb-texel-decode",
            PrecisionNote::FunctionStorageAssumed => {
                "metal2vulkan-degrade-function-storage-assumed"
            }
            PrecisionNote::QuadsCountedBeforeDiscard => {
                "metal2vulkan-degrade-quads-counted-before-discard"
            }
            PrecisionNote::ViewBaseTexelOffset => "metal2vulkan-degrade-view-base-texel-offset",
            PrecisionNote::DeviceColorConversion => "metal2vulkan-degrade-device-color-conversion",
            PrecisionNote::DeviceInterpolation => "metal2vulkan-degrade-device-interpolation",
            PrecisionNote::QuadsSplitByClipping => "metal2vulkan-degrade-quads-split-by-clipping",
            PrecisionNote::FragmentSimdgroupGrouping => {
                "metal2vulkan-degrade-fragment-simdgroup-grouping"
            }
            PrecisionNote::BlendedWriteRounding => "metal2vulkan-degrade-blended-write-rounding",
            PrecisionNote::RotatedBlendRounding => "metal2vulkan-degrade-rotated-blend-rounding",
            PrecisionNote::LinkedSamplerNumbering => {
                "metal2vulkan-degrade-linked-sampler-numbering"
            }
            PrecisionNote::ArgumentPixelSamplerScaling => {
                "metal2vulkan-degrade-argument-pixel-sampler-scaling"
            }
            PrecisionNote::HalfOutputPrecision => "metal2vulkan-degrade-half-output-precision",
            PrecisionNote::DevicePointSize => "metal2vulkan-degrade-device-point-size",
            PrecisionNote::ClippedCoverageSplit => "metal2vulkan-degrade-clipped-coverage-split",
            PrecisionNote::LoopedSampleOutputs => "metal2vulkan-degrade-looped-sample-outputs",
            PrecisionNote::HalfOutputFastMathBlend => {
                "metal2vulkan-degrade-half-output-fast-math-blend"
            }
            PrecisionNote::DeviceSampling => "metal2vulkan-degrade-device-sampling",
            PrecisionNote::NativeTranscendentals => "metal2vulkan-degrade-native-transcendentals",
            PrecisionNote::NativeDivision => "metal2vulkan-degrade-native-division",
            PrecisionNote::NativeFma => "metal2vulkan-degrade-native-fma",
            PrecisionNote::DeviceTexelConversion => "metal2vulkan-degrade-device-texel-conversion",
            PrecisionNote::DeviceVertexConversion => {
                "metal2vulkan-degrade-device-vertex-conversion"
            }
            PrecisionNote::NativeHalfConversion => "metal2vulkan-degrade-native-half-conversion",
            PrecisionNote::NativeHalfQuantize => "metal2vulkan-degrade-native-half-quantize",
            PrecisionNote::NativeNanEncoding => "metal2vulkan-degrade-native-nan-encoding",
            PrecisionNote::NativeMinMax => "metal2vulkan-degrade-native-min-max",
            PrecisionNote::NativeDot => "metal2vulkan-degrade-native-dot",
            PrecisionNote::NativeMix => "metal2vulkan-degrade-native-mix",
            PrecisionNote::DevicePackConversion => "metal2vulkan-degrade-device-pack-conversion",
            PrecisionNote::TessellationTriangleOrder => {
                "metal2vulkan-degrade-tessellation-triangle-order"
            }
            PrecisionNote::UnmeasuredGroupSpeculation => {
                "metal2vulkan-degrade-unmeasured-group-speculation"
            }
            PrecisionNote::DeviceSampleLevel => "metal2vulkan-degrade-device-sample-level",
            PrecisionNote::CoverageReadsRoundedAlpha => {
                "metal2vulkan-degrade-coverage-reads-rounded-alpha"
            }
            PrecisionNote::DeviceAlphaCoverage => "metal2vulkan-degrade-device-alpha-coverage",
            PrecisionNote::DeviceInterpolationOffset => {
                "metal2vulkan-degrade-device-interpolation-offset"
            }
            PrecisionNote::ExtrapolatedInterpolation => {
                "metal2vulkan-degrade-extrapolated-interpolation"
            }
            PrecisionNote::UnorderedFetchWithinDraw => {
                "metal2vulkan-degrade-unordered-fetch-within-draw"
            }
            PrecisionNote::NativeLogicOperation => "metal2vulkan-degrade-native-logic-operation",
            PrecisionNote::CappedLodBias => "metal2vulkan-degrade-capped-lod-bias",
            PrecisionNote::DeviceReconvergence => "metal2vulkan-degrade-device-reconvergence",
            PrecisionNote::SnormMinimumKept => "metal2vulkan-degrade-snorm-minimum-kept",
            PrecisionNote::DeviceDepthBias => "metal2vulkan-degrade-device-depth-bias",
            PrecisionNote::DepthDenormals => "metal2vulkan-degrade-depth-denormals",
            PrecisionNote::DeviceFilteredMipmaps => "metal2vulkan-degrade-device-filtered-mipmaps",
            PrecisionNote::DeviceRoundedResolve => "metal2vulkan-degrade-device-rounded-resolve",
            PrecisionNote::CompressedTexelDecode => "metal2vulkan-degrade-compressed-texel-decode",
            PrecisionNote::SharedExponentKept => "metal2vulkan-degrade-shared-exponent-kept",
            PrecisionNote::SwizzledOpaqueBlackBorder => {
                "metal2vulkan-degrade-swizzled-opaque-black-border"
            }
            PrecisionNote::DeviceLineRasterization => {
                "metal2vulkan-degrade-device-line-rasterization"
            }
            PrecisionNote::DeviceFragmentRuns => "metal2vulkan-degrade-device-fragment-runs",
            PrecisionNote::DeviceOcclusionCount => "metal2vulkan-degrade-device-occlusion-count",
            PrecisionNote::VertexSimdgroupGrouping => {
                "metal2vulkan-degrade-vertex-simdgroup-grouping"
            }
            PrecisionNote::RestrictedDepthUpload => "metal2vulkan-degrade-restricted-depth-upload",
            PrecisionNote::StencilOutputOverlap => "metal2vulkan-degrade-stencil-output-overlap",
            PrecisionNote::DeviceHalfDenormals => "metal2vulkan-degrade-device-half-denormals",
            PrecisionNote::RoundedSampleDepthCopy => {
                "metal2vulkan-degrade-rounded-sample-depth-copy"
            }
            PrecisionNote::ExtendedRangeBlend => "metal2vulkan-degrade-extended-range-blend",
            PrecisionNote::ExtendedRangeBlendWindow => {
                "metal2vulkan-degrade-extended-range-blend-window"
            }
            PrecisionNote::PlaneSampleConversion => "metal2vulkan-degrade-plane-sample-conversion",
            PrecisionNote::ExtendedRangeFetch => "metal2vulkan-degrade-extended-range-fetch",
            PrecisionNote::UndefinedFetchInHelpers => {
                "metal2vulkan-degrade-undefined-fetch-in-helpers"
            }
            PrecisionNote::GpuDefinedTiledLevels => "metal2vulkan-degrade-gpu-defined-tiled-levels",
            PrecisionNote::ThreadPointerBits => "metal2vulkan-degrade-thread-pointer-bits",
            PrecisionNote::ExtendedRangeDocumentedPadding => {
                "metal2vulkan-degrade-extended-range-documented-padding"
            }
        }
    }
}

/// Which lowering strategies a module used, with their word costs.
///
/// Keys name `Strategy` variants (`Family::Variant`) for reporting only; translation never reads
/// them.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StrategyCensus {
    pub entries: BTreeMap<String, StrategyUse>,
}

/// How often a strategy was selected and the words it emitted.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StrategyUse {
    pub uses: u32,
    pub words: u64,
}

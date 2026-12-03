//! Render pipeline states: the translator's render pipeline of a descriptor's content, its shader
//! modules, and its `VkPipeline`s, one for each topology class drawn.
//!
//! What a state compiles is its content, never the state: the translator's key of its descriptor
//! (`Device::queried_render_descriptor_key`: every field of the descriptor, each function by its AIR,
//! entry, constant values, linked functions and dynamic libraries, with the device's profile and
//! the translator's semantics version), which reads no function, as a compute state's key reads
//! none. Every state of one content shares one [`RenderCompiled`]: the translation, its shader
//! modules and their `VkPipeline`s. The device's one map of contents (`kernel_map`), which compute
//! states use too, holds each content's, so a state of a content the map holds costs the key and a
//! lookup. A content the map does not hold is decoded, keyed for its compile
//! (`Device::render_variant_key`) and lowered, and its record, the keys of its two lowerings, is
//! kept in the cache directory under the descriptor's key (`crate::cache`): a device after it on
//! the directory reads the record and the two lowerings in place of decoding, keying and lowering
//! the content. The cost of keying on the descriptor: two descriptors that differ only in a field
//! their compile does not read are two contents, each compiled.
//!
//! What a `VkPipeline` bakes is what Vulkan 1.3 cannot leave dynamic: the content, the topology
//! class (point, line or triangle) of the draws it serves, the encoder's depth clip mode and
//! triangle fill mode, and whether its pass sets sample positions ([`Raster`]). Everything Metal
//! sets on the encoder that Vulkan 1.3 makes dynamic without a feature is dynamic state: the
//! viewports and scissors with their count, cull mode, front face, the primitive topology within
//! its class and primitive restart, the depth test, write and compare, the stencil test,
//! operations, masks and reference, depth bias and blend constants; a pass's sample positions are
//! the dynamic state of the pipelines made for them. Vertex buffer strides are the descriptor's,
//! so the content's: they are baked, and a layout whose stride is set per bind
//! (`MTLBufferLayoutStrideDynamic`), which the replay streams' never are, is refused. A draw under
//! the depth clip mode `Clamp` or the triangle fill mode `Lines` takes a `VkPipeline` of its class
//! made for that raster state, by the first such draw of the content, which waits for it, as a
//! draw of a class not made yet does: Metal sets both per encoder and compiles nothing for them.
//! The fill mode is a triangle's alone, in Metal and in Vulkan, so the line and point classes take
//! the clip mode alone. A draw in a pass that sets sample positions of its own takes a `VkPipeline`
//! of its class made for custom locations the same way, one that serves every set of positions.
//!
//! What a draw supplies is the content's [`Draws`]: each function's slots with their accesses,
//! its push fields (addresses, resource IDs and indices of the slots, in the floor's one push
//! range, the fragment function's after the vertex function's), and the vertex buffers its
//! fixed-function vertex input reads. A state numbers its functions' samplers as a compute state
//! numbers its kernel's, the vertex function's first.
//!
//! A descriptor names no topology class unless it sets `inputPrimitiveTopology`, and the replay
//! streams' never do, while nearly every content draws only triangles (527 of the 537 contents
//! gb and b2 draw). So the triangle class's `VkPipeline` is the content's main one, which Metal
//! compiles with the state, and so is the line or the point class's where the descriptor names
//! that class; otherwise each comes with the draws, made by the first draw of lines or of points,
//! as only a draw gives the class (one `VkPipeline` for several classes would need a dynamic
//! topology across classes, which Vulkan 1.3 does not give). The cost: a content drawn only as
//! lines or points makes a triangle `VkPipeline` it never uses (8 contents of the 537). The state's
//! make does everything up to the driver's create of the main ones and answers; the consumer's
//! [`RenderPipelineState::finish_pipeline`] call makes them after, on a thread of its own, or else
//! the first draw that needs each, which waits for it ([`Main`]).
//!
//! A point's size is the `PointSize` the vertex module writes: the function's `[[point_size]]`,
//! at most Metal's 511 pixels, or 1.0 for a function without one, which the device draws with
//! `largePoints` (Floor), clamped to its `pointSizeRange` (`PrecisionNote::DevicePointSize` where
//! the range ends below 511). Metal draws a point of a function without a size only under the point
//! class; under any other class it rasterizes nothing and runs the vertex function all the same,
//! so the encoder draws such points behind an empty scissor.
//!
//! A line is drawn by Bresenham's rule, which is Metal's (`bresenhamLines`, Floor): the line
//! class's `VkPipeline` chains `VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT`, except under alpha to
//! coverage or alpha to one, which the mode does not take, where the device's default rule draws
//! it. Either way its pixels are the device's, within Vulkan's allowance of the diamond-exit rule,
//! which a draw of lines records (`RenderCommandEncoder::LINE_NOTE`).
//!
//! A content whose vertex function is post-tessellation draws patches alone, so its one
//! `VkPipeline` is the patch class's, its main one: the translator's synthesized vertex and
//! control stages, the function as the evaluation stage, and a `PATCH_LIST` of one control point
//! per patch. Its control stage reads each patch's factors through their address, which a draw
//! pushes ([`FieldValue::TessellationFactors`]), and through the addresses a draw pushes for them
//! its patch indices ([`FieldValue::PatchIndices`]) and, under a control-point index type, its
//! control points' indices ([`FieldValue::ControlPointIndices`]); the evaluation stage reaches
//! its control points' and patches' buffers through their pushed addresses, at the strides of the
//! descriptor's layouts ([`FieldValue::Word`]). A per-instance factor step function and an enabled
//! factor scale, which the replay streams' states never use, are refused
//! ([`RenderPipelineKind::Tessellation`]).

use crate::cache::{self, Lowerings};
use crate::counters::{Counters, FirstUse, Gauge, Metric};
use crate::depth_stencil::EVERY_FRAGMENT;
use crate::device::{lock, Core};
use crate::encoder::{BUFFER_SLOTS, TEXTURE_SLOTS};
use crate::error::{DrawInputCause, Error, Gap, Refusal, RenderPipelineKind, StageGap};
use crate::hazard::Access;
use crate::kernel_map::KernelKey;
use crate::pass::Pass;
use crate::pipeline::{
    access, loaded, lower, made_through_cache, number_samplers, of_the_device, slot_usage,
    texture_access, translating, FieldValue, Numbered,
};
use crate::reaper::{Free, Job};
use crate::ring::CHUNK;
use crate::sampler::constexpr_notes;
use crate::times::host_time;
use ash::vk;
use metal2vulkan::cache::{Hash256, VariantKey};
use metal2vulkan::device::EnabledCaps;
use metal2vulkan::metal::{
    BindingAccess, PrimitiveTopologyClass, TessellationControlPointIndexType, TextureUsage,
};
use metal2vulkan::pipeline::{
    specialize, BufferKind, CombinedSampler, MeshPipelineDescriptor, NumberedSampler,
    PrecisionNote, PushField, PushLoc, RenderPipeline, RenderPipelineDescriptor,
    RenderPipelineKeys, RuntimeFact, SamplerRef, SlotClass, SlotInterface, SlotRef, SpecKey, Stage,
    StageEntries, StageSource, VertexStride,
};
use metal2vulkan::Budget;
use sha2::{Digest, Sha256};
use std::ffi::CString;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

#[path = "render_mesh.rs"]
mod mesh;
use mesh::MeshShape;

/// `MTLRenderPipelineState`.
///
/// A cheap handle: clones share one state. A command buffer that draws with it keeps it until it
/// retires. States of one content (the functions, their constant values and linked functions, and
/// the descriptor's fields that change the compile) share its translation and `VkPipeline`s, so a
/// guest that makes one state many times compiles it once; each numbers its own samplers. It
/// answers no `gpuResourceID`, which Metal's state has (`MTLRenderPipelineState.gpuResourceID`).
#[derive(Clone)]
pub struct RenderPipelineState {
    pub(crate) inner: Arc<RenderInner>,
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
impl RenderPipelineState {
    /// For the tests: the vertex function and the fragment function the state keeps, none for a
    /// stage the consumer compiled or none.
    pub(crate) fn kept_functions(&self) -> [Option<&metal2vulkan::library::Function>; 2] {
        fn function(stage: Option<&StageSource>) -> Option<&metal2vulkan::library::Function> {
            match stage {
                Some(StageSource::Function(f)) => Some(&f.function),
                _ => None,
            }
        }
        let descriptor = &self.inner.descriptor;
        [
            function(Some(&descriptor.vertex)),
            function(descriptor.fragment.as_ref()),
        ]
    }

    /// For the tests: the bytes the state keeps of its vertex function's library and of its
    /// fragment function's: the whole library where it lives, the function's own module where it
    /// does not, 0 for a stage the consumer compiled or none.
    pub(crate) fn kept_library_bytes(&self) -> [usize; 2] {
        self.kept_functions().map(|f| {
            f.map_or(0, |f| {
                (f.library()).map_or(f.bitcode().len(), |library| library.bytes().len())
            })
        })
    }
}

pub(crate) struct RenderInner {
    /// What the state's content compiles to, shared with every state of that content.
    pub(crate) compiled: Arc<RenderCompiled>,
    /// The samplers the state numbers and the indices the consumer gave them.
    pub(crate) numbered: Numbered,
    /// The descriptor the state was made of, whose functions keep their library: the content of
    /// a pass that lacks colours past its last colour attachment, or that fetches a 2D array
    /// attachment, is made of it ([`RenderPipelineState::for_pass`]).
    descriptor: RenderPipelineDescriptor,
    pub(crate) mesh: Option<(MeshPipelineDescriptor, MeshShape)>,
}

/// The vertex function's index in a draw's tables, and the fragment function's.
pub(crate) const VERTEX: usize = 0;
pub(crate) const FRAGMENT: usize = 1;
pub(crate) const OBJECT: usize = 2;
pub(crate) const MESH: usize = 3;
pub(crate) const RENDER_STAGES: usize = 4;

/// Where a draw's field goes: a byte offset of the push range, or of a function's parameter block
/// ([`VERTEX`] or [`FRAGMENT`]'s), which a draw writes into the parameter ring.
#[derive(Clone, Copy)]
pub(crate) enum DrawPlace {
    Push(u32),
    Block(usize, u32),
}

/// The push fields and fixed-function bindings that depend on a buffer slot's offset.
#[derive(Clone, Copy)]
pub(crate) enum OffsetUse {
    Address { at: usize, mask: u64 },
    Bounds(usize),
    Vertex(usize),
}

const OFFSET_SLOTS: usize = RENDER_STAGES * BUFFER_SLOTS as usize;

/// A flat index into the offset uses, grouped by stage and buffer slot.
pub(crate) struct OffsetLayout {
    starts: [usize; OFFSET_SLOTS + 1],
    uses: Vec<OffsetUse>,
    writable: [u32; RENDER_STAGES],
}

impl OffsetLayout {
    pub(crate) fn new(
        fields: &[(DrawPlace, usize, FieldValue)],
        bindings: &[(u32, u32)],
        buffers: &[(usize, u32, Access)],
    ) -> Self {
        let mut uses: Vec<_> = fields
            .iter()
            .filter_map(|&(place, table, value)| {
                let DrawPlace::Push(at) = place else {
                    return None;
                };
                let (slot, used) = match value {
                    FieldValue::BufferAddress { slot, mask } => (
                        slot,
                        OffsetUse::Address {
                            at: at as usize,
                            mask,
                        },
                    ),
                    FieldValue::BufferBounds(slot) => (slot, OffsetUse::Bounds(at as usize)),
                    _ => return None,
                };
                (slot < BUFFER_SLOTS).then_some((Self::index(table, slot), used))
            })
            .chain(
                bindings
                    .iter()
                    .enumerate()
                    .filter_map(|(binding, &(_, slot))| {
                        (slot < BUFFER_SLOTS)
                            .then_some((Self::index(VERTEX, slot), OffsetUse::Vertex(binding)))
                    }),
            )
            .collect();
        uses.sort_unstable_by_key(|&(slot, _)| slot);
        let mut starts = [0; OFFSET_SLOTS + 1];
        for &(slot, _) in &uses {
            starts[slot + 1] += 1;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut writable = [0; RENDER_STAGES];
        for &(table, slot, access) in buffers {
            if access.writes() && slot < BUFFER_SLOTS {
                writable[table] |= 1 << slot;
            }
        }
        Self {
            starts,
            uses: uses.into_iter().map(|(_, used)| used).collect(),
            writable,
        }
    }

    fn index(table: usize, slot: u32) -> usize {
        table * BUFFER_SLOTS as usize + slot as usize
    }

    pub(crate) fn uses(&self, table: usize, slot: u32) -> &[OffsetUse] {
        let index = Self::index(table, slot);
        &self.uses[self.starts[index]..self.starts[index + 1]]
    }

    pub(crate) fn writes(&self, dirty: [u32; RENDER_STAGES]) -> bool {
        dirty
            .into_iter()
            .zip(self.writable)
            .any(|(dirty, writable)| dirty & writable != 0)
    }
}

/// What a draw of a content supplies, from the translator.
pub(crate) struct Draws {
    /// The object entry's partial threadgroups have a complete predicated barrier walk.
    pub(crate) partial_object: bool,
    /// The object's grid uses its record and DrawIndex across native pieces.
    pub(crate) folded_object: bool,
    /// Full native subgroups require these flattened object/mesh local multiples.
    pub(crate) mesh_multiples: [u32; 2],
    /// Each buffer slot a function uses: its function ([`VERTEX`] or [`FRAGMENT`]), its index and
    /// its access.
    pub(crate) buffers: Vec<(usize, u32, Access)>,
    /// Each texture slot a function uses, likewise.
    pub(crate) textures: Vec<(usize, u32, Access)>,
    /// Each texture buffer slot a function uses, with its function: where a texture buffer held as
    /// words is bound at one, a draw of a content with a words twin runs it
    /// ([`RenderCompiled::binds_words`]).
    pub(crate) texel_buffers: Vec<(usize, u32)>,
    /// Each texture slot a function uses, with its function and the usage Metal asks of the
    /// texture bound there (`crate::pipeline::slot_usage`).
    pub(crate) usages: Vec<(usize, u32, TextureUsage)>,
    /// Each texture slot a function reads through its storage image (`TextureSlot::storage`, a
    /// `read_write` slot it reads), with its function, which takes no swizzle: a swizzled texture
    /// bound there is `Gap::SwizzledReadWrite`.
    pub(crate) storage_reads: Vec<(usize, u32)>,
    /// Each texture slot whose storage image a function declares without a format, with its
    /// function (`crate::pipeline::Interface`'s `formatless`).
    pub(crate) formatless: Vec<(usize, u32)>,
    /// The fragment function's texture slots it reads only at the fragment's own pixel
    /// (`StageModule::own_pixel_textures`), sorted: what a draw copies of an attachment it reads
    /// through one on a device without the attachment feedback loop (`crate::shadow`).
    pub(crate) own_pixel: Vec<u32>,
    /// The colour attachments the fragment function reads at its own pixel (`[[color(n)]]`)
    /// through the element a draw pushes for each (`PushField::FetchedColor`), sorted: each an
    /// attachment read of the pass through its texture's second element, ordered after every
    /// earlier draw of the pass (`crate::render_encoder`).
    pub(crate) fetched: Vec<u32>,
    /// The colours of `fetched` the fragment function reads through an element holding a 2D
    /// array view, at its layer 0 (`LoweringInputs::arrayed_fetches`), bit `i` colour `i`: a
    /// content's for a pass whose fetched attachments are 2D array textures
    /// ([`RenderPipelineState::for_pass`]), 0 for every other content.
    pub(crate) arrays: u8,
    /// Each texture slot a function samples through a bicubic constexpr sampler, with its
    /// function: the slots whose `PushField::BicubicTexels` a draw writes from the bound texture,
    /// and whose texture a draw's checks refuse where the filter's treatment of its format is not
    /// established (`Gap::BicubicTexels`). Empty for every other content.
    pub(crate) bicubic: Vec<(usize, u32)>,
    /// Each texture slot a function writes or reads at a level other than the constant 0, with its
    /// function: the slots whose `PushField::TextureLevelBase` a draw writes, the first element
    /// of the bound texture's run of level elements, which a draw's checks hold first. Empty for
    /// every other content.
    pub(crate) levels: Vec<(usize, u32)>,
    /// Each fixed-function vertex binding: its binding and the vertex buffer index it reads.
    pub(crate) bindings: Vec<(u32, u32)>,
    /// Whether a function reads through an address that is not one of its slots.
    pub(crate) reads_unbound: bool,
    /// Whether a function writes through an address that is not one of its slots.
    pub(crate) writes_unbound: bool,
    /// Whether a function may reach a texture through its storage image through something other
    /// than its slots (`PipelineInterface::unbound_storage_textures`): an argument buffer's
    /// `access::write` or `access::read_write` texture, a resource ID.
    pub(crate) unbound_storage: bool,
    /// Whether a function writes memory (`PipelineInterface::writes_memory`).
    pub(crate) writes_memory: bool,
    /// The bytes of the push range the functions read, from 0.
    pub(crate) push_len: u32,
    /// Each field: where it goes, the tables it reads, and its value.
    pub(crate) fields: Vec<(DrawPlace, usize, FieldValue)>,
    /// Offset-dependent push fields and vertex bindings of a draw with no spilled block.
    pub(crate) offsets: Option<Box<OffsetLayout>>,
    /// Each function's parameter block, where its fields spill past its share of the push range:
    /// its length, and the push offset of its address (`PushField::ArgumentTableAddress`).
    pub(crate) blocks: [Option<(u32, u32)>; RENDER_STAGES],
    /// Whether a draw must be at base instance 0: a binding has a divisor other than 1 and the
    /// device does not report `supportsNonZeroFirstInstance` (VUID-vkCmdDraw-pNext-09461).
    pub(crate) first_instance_zero: bool,
    /// Whether the vertex function is post-tessellation: the content draws patches alone, through
    /// its patch-class `VkPipeline`, and reads the encoder's tessellation factor buffer.
    pub(crate) patches: bool,
    /// A post-tessellation vertex function's control-point index type
    /// (`tessellationControlPointIndexType`), `None` for any other function: other than `None`,
    /// the content draws indexed patches alone, whose control stage reads each control point's
    /// index at the address a draw pushes ([`FieldValue::ControlPointIndices`]); `None`, plain
    /// patches alone.
    pub(crate) control_point_index_type: TessellationControlPointIndexType,
    /// Whether the vertex function writes `[[viewport_array_index]]`
    /// (`GraphicsState::writes_viewport_index`): its primitives reach every viewport the encoder
    /// set, where any other function's reach viewport 0.
    pub(crate) selects_viewport: bool,
    /// The push offset of the bit the fragment function keeps its fragments for
    /// (`PushField::StencilBit`), where its stencil output is drawn by bits
    /// (`RuntimeFact::StencilBitDraws`): each draw takes the draws of
    /// [`BitDraws`](crate::depth_stencil::BitDraws), each pushing its bit there.
    pub(crate) stencil_bit: Option<u32>,
}

impl Draws {
    /// Whether a function of the content can read a texture, so that a draw may hand it an
    /// attachment of its pass to read other than as one: a texture slot a function reads, at any
    /// stage, a colour attachment the fragment function fetches (`fetched`), or a read beyond its
    /// slots (`reads_unbound`: an argument buffer's texture, a resource ID), which the structure
    /// cannot settle.
    pub(crate) fn reads_textures(&self) -> bool {
        (self.textures.iter()).any(|&(_, _, access)| access.reads())
            || !self.fetched.is_empty()
            || self.reads_unbound
    }
}

/// The state Vulkan 1.3 lets a draw set, which every render `VkPipeline` takes as dynamic.
const DYNAMIC: [vk::DynamicState; 17] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::BLEND_CONSTANTS,
];

/// What one render pipeline content compiles to, shared by every state of it and held by the
/// device's map of contents until the map forgets it.
pub(crate) struct RenderCompiled {
    /// Metal's mesh-stage query answers, absent for a vertex pipeline.
    mesh_info: Option<metal2vulkan::pipeline::MeshPipelineMetalInfo>,
    core: Arc<Core>,
    /// Each stage's module (its specialization constants fixed), entry point and stage.
    stages: Vec<Module>,
    /// The fixed-function state every `VkPipeline` of the content takes.
    fixed: Fixed,
    /// The create flags every `VkPipeline` of the content takes: the attachment feedback loop's
    /// colour flag (`VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT`) where device
    /// creation enabled the loop (`Core::feedback_loop`) and a function of the content can read a
    /// texture ([`Draws::reads_textures`]), none otherwise. A state is made before any draw binds
    /// its textures, and which texture a draw binds decides whether it reads an attachment of its
    /// pass, so every pipeline of a content that can read one takes it from its make, and no draw
    /// makes a pipeline for the loop; a draw that reads none is valid with it. A content that can
    /// read no texture never reads an attachment other than as one.
    pub(crate) flags: vk::PipelineCreateFlags,
    /// The content's `VkPipeline`s of [`stages`](Self::stages).
    cells: Cells,
    /// The line or the point class's list topology, where the descriptor names that class
    /// (`inputPrimitiveTopology`): its `VkPipeline` at the default raster state is a main one too
    /// ([`Cells::named`]).
    named: Option<vk::PrimitiveTopology>,
    /// The words twin, where a stage declares `SpecKey::TexelBufferWords`.
    words: Option<Box<RenderWords>>,
    /// Whether a draw of points rasterizes them: the vertex function writes `[[point_size]]`, or
    /// the descriptor names the point class, under which Metal draws a point of a function that
    /// writes no size 1 pixel wide (the module writes `PointSize` 1.0). Under any other class
    /// Metal rasterizes no point of such a function and runs its vertex function all the same
    /// (`metal2vulkan::pipeline::GraphicsState::writes_point_size`).
    rasterizes_points: bool,
    /// Whether the fragment module interpolates an input at a sample
    /// (`metal2vulkan::pipeline::GraphicsState::interpolates_at_sample`), which Vulkan does not
    /// take in a pipeline that rasterizes at custom sample locations
    /// (`VUID-VkGraphicsPipelineCreateInfo-sampleLocationsEnable-01524`).
    interpolates_at_sample: bool,
    /// The translator's notes of where the pipeline's answers may differ from Metal's, and its
    /// functions' constexpr samplers' (`constexpr_notes`).
    notes: Vec<PrecisionNote>,
    /// The translator's content digest of the pipeline (`RenderPipeline::content_digest`).
    digest: Hash256,
    /// Metal's `allocatedSize` of the content: the bytes of its stages' translated SPIR-V,
    /// summed, taken from the translation (no module is kept for it).
    allocated_size: u64,
    /// What a draw supplies.
    pub(crate) draws: Draws,
    /// The samplers a state numbers, the vertex function's then the fragment function's, each in
    /// Metal's order, and each constexpr sampler a function samples through, by its place there,
    /// with its use.
    numbered: Vec<NumberedSampler>,
    constexprs: Vec<(usize, CombinedSampler)>,
    /// Metal's `imageblockSampleLength` of the content: its color attachments' texels as Metal
    /// packs them (`metal::format::imageblock_sample_length`); `None` where a color format has no
    /// measured place in Metal's record.
    imageblock_sample: Option<u32>,
    /// The descriptor's `rasterSampleCount`.
    samples: u32,
    /// The descriptor's `supportIndirectCommandBuffers`.
    indirect: bool,
    /// The content's number, which no other content of the process takes: the key of its
    /// executions' shapes (`crate::indirect`), which outlive no content they name.
    pub(crate) id: u64,
}

/// What the render encoder sets that a `VkPipeline` bakes: `setDepthClipMode:` and
/// `setTriangleFillMode:`, in `VkPipelineRasterizationStateCreateInfo`, which only
/// `VK_EXT_extended_dynamic_state3` makes dynamic, and the floor does not require it, and whether
/// its pass sets sample positions, which only a pipeline made with `sampleLocationsEnable` takes.
/// The default is Metal's, `Clip` and `Fill`, at the default positions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Raster {
    /// `MTLDepthClipModeClamp`: `depthClampEnable`.
    pub(crate) clamp: bool,
    /// `MTLTriangleFillModeLines`: `polygonMode` `LINE`.
    pub(crate) lines: bool,
    /// The pass rasterizes at positions of its own (`crate::positions`): the pipeline chains
    /// `VkPipelineSampleLocationsStateCreateInfoEXT` with `sampleLocationsEnable`, the locations
    /// its dynamic state (`VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT`), which the encoder records
    /// before the pass's first draw.
    pub(crate) positions: bool,
}

/// A render content's `VkPipeline`s of one set of stage modules: its plain modules' or its words
/// twin's ([`RenderWords`]).
#[derive(Default)]
struct Cells {
    /// The main `VkPipeline`: the triangle class's, or a post-tessellation vertex function's patch
    /// class's, its only class, at the default [`Raster`].
    primary: Main,
    /// The named class's `VkPipeline` at the default raster state, a main one too, where the
    /// descriptor names the line or the point class ([`RenderCompiled::named`]).
    named: Main,
    /// The other `VkPipeline`s, each by its class's list topology and its raster state, each made
    /// by the first draw that takes it: the line and the point class's at the default raster state
    /// where the descriptor names neither, and those under other raster states. At most 15: the
    /// triangle or patch class's seven other raster states, and four of each other class.
    later: Mutex<Vec<(vk::PrimitiveTopology, Raster, vk::Pipeline)>>,
}

impl Cells {
    /// Every `VkPipeline` made: a main one no call or draw made, or whose make failed, is none.
    fn made(&mut self) -> Vec<vk::Pipeline> {
        let later = self.later.get_mut().unwrap_or_else(|e| e.into_inner());
        (self.primary.get().into_iter())
            .chain(self.named.get())
            .chain(later.iter().map(|&(.., pipeline)| pipeline))
            .collect()
    }
}

/// A render content's words twin: each stage's module specialized with
/// `SpecKey::TexelBufferWords` true, whose `VkPipeline`s a draw that binds a texture buffer held
/// as words where a function reaches it runs, each made in the same make as the plain one of its
/// class and raster state, counted ([`Gauges::word_pipelines`](crate::Gauges::word_pipelines)).
struct RenderWords {
    stages: Vec<Module>,
    cells: Cells,
    /// A stage reaches a texture buffer through a handle (an argument buffer's texture), which no
    /// slot names.
    handles: bool,
}

/// One of a content's main `VkPipeline`s ([`Cells::primary`], [`Cells::named`]): made by a state's [`RenderPipelineState::finish_pipeline`] call,
/// or by the first draw that needs it, which waits for a make in flight. It is made by one thread
/// at a time; a make that failed keeps nothing, and the next call or draw makes it again.
#[derive(Default)]
pub(crate) struct Main {
    /// The pipeline once made, which a draw reads with no lock.
    made: OnceLock<vk::Pipeline>,
    /// Whether a thread is making it.
    making: Mutex<bool>,
    /// Signalled when a make ends, made or failed: a draw waiting for it looks again.
    ended: Condvar,
}

/// A make of a [`Main`] in flight: when it ends, made or not, panicking included, the cell is no
/// longer being made, and the draws waiting for it wake.
struct Making<'a>(&'a Main);

impl Drop for Making<'_> {
    fn drop(&mut self) {
        *lock(&self.0.making) = false;
        self.0.ended.notify_all();
    }
}

impl Main {
    /// The pipeline, where it is made.
    fn get(&self) -> Option<vk::Pipeline> {
        self.made.get().copied()
    }

    /// Makes the pipeline with `make` on the calling thread, where it is neither made nor being
    /// made: its nanoseconds where this made it, none where it did not need to, or the make's
    /// error, which keeps nothing.
    pub(crate) fn make_ahead(
        &self,
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<Option<u64>, Error> {
        if self.made.get().is_some() {
            return Ok(None);
        }
        let mut making = lock(&self.making);
        if *making || self.made.get().is_some() {
            return Ok(None);
        }
        *making = true;
        drop(making);
        let began = host_time();
        self.make(make)?;
        Ok(Some(host_time().saturating_sub(began)))
    }

    /// The pipeline: read with no lock where it is made; else waited for where another thread is
    /// making it, and made with `make` on the calling thread where none is or that make failed. A
    /// call that did not find it made is a first-use wait ([`FirstUse::Unfinished`]).
    pub(crate) fn pipeline(
        &self,
        counters: &Counters,
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<vk::Pipeline, Error> {
        if let Some(pipeline) = self.get() {
            return Ok(pipeline);
        }
        let began = host_time();
        let mut making = lock(&self.making);
        while *making {
            making = (self.ended.wait(making)).unwrap_or_else(PoisonError::into_inner);
        }
        let made = self.get();
        if made.is_none() {
            *making = true;
        }
        drop(making);
        let pipeline = match made {
            Some(pipeline) => pipeline,
            None => self.make(make)?,
        };
        counters.first_use_wait(FirstUse::Unfinished, host_time().saturating_sub(began));
        Ok(pipeline)
    }

    /// Runs `make`, the cell marked as being made by the caller, and keeps what it made.
    fn make(
        &self,
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<vk::Pipeline, Error> {
        let _making = Making(self);
        let pipeline = make()?;
        // Only the thread that marked the cell sets it, and it was empty when marked.
        let _ = self.made.set(pipeline);
        Ok(pipeline)
    }
}

/// The next content's [`RenderCompiled::id`].
static CONTENT_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One stage's shader module and what a `VkPipeline` of it takes.
pub(crate) struct Module {
    pub(crate) module: vk::ShaderModule,
    pub(crate) entry: CString,
    pub(crate) stage: vk::ShaderStageFlags,
    pub(crate) flags: vk::PipelineShaderStageCreateFlags,
    /// The subgroup size the translator pins for the stage (`StageModule::required_subgroup_size`:
    /// Metal's 32, on a device that lists the stage in `requiredSubgroupSizeStages`), which its
    /// SIMD-group operations are lowered for; `None` where it pins none.
    pub(crate) subgroup_size: Option<u32>,
}

/// Each of `stages`' required subgroup size as Vulkan chains it
/// (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`), where the translator pins one.
pub(crate) fn subgroup_sizes(
    stages: &[Module],
) -> Vec<Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>> {
    (stages.iter())
        .map(|stage| {
            (stage.subgroup_size).map(|size| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(size)
            })
        })
        .collect()
}

/// The create info of each of `stages`, with its required subgroup size of `subgroups`
/// ([`subgroup_sizes`]) chained where it has one. A stage's module holds its specialization
/// constants fixed ([`specialize`]), so no create info takes a specialization.
pub(crate) fn stage_infos<'a>(
    stages: &'a [Module],
    subgroups: &'a mut [Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>],
) -> Vec<vk::PipelineShaderStageCreateInfo<'a>> {
    (stages.iter())
        .zip(subgroups.iter_mut())
        .map(|(stage, subgroup)| {
            let info = vk::PipelineShaderStageCreateInfo::default()
                .flags(stage.flags)
                .stage(stage.stage)
                .module(stage.module)
                .name(&stage.entry);
            match subgroup {
                Some(subgroup) => info.push_next(subgroup),
                None => info,
            }
        })
        .collect()
}

/// The fixed-function state of a content's `VkPipeline`s, as Vulkan takes it: the descriptor's
/// vertex layout, attachments, blending, sample count and private sample mask, as the translator
/// states them.
struct Fixed {
    bindings: Vec<vk::VertexInputBindingDescription>,
    /// Each instance-rate binding's divisor other than 1, a per-instance step rate the translator
    /// states only where device creation enabled the step-rate feature.
    divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR>,
    attributes: Vec<vk::VertexInputAttributeDescription>,
    discard: bool,
    samples: vk::SampleCountFlags,
    alpha_to_coverage: bool,
    /// `alphaToOneEnabled`, the device's own (`alphaToOne`, which device creation enables where
    /// the device reports it; the translator refuses the state on a device without it).
    alpha_to_one: bool,
    /// The descriptor's private sample mask and sample coverage as one mask of the samples the
    /// draws write (`GraphicsState::sample_mask`), Vulkan's `pSampleMask`; `None` where it keeps
    /// every sample or the fragment function applies it itself.
    sample_mask: Option<u32>,
    blends: Vec<vk::PipelineColorBlendAttachmentState>,
    /// The logic operation the translator states (private render state), the device's own
    /// (`logicOp`, which the floor requires); `None` with the operation off, or copy or no-op,
    /// which the attachments' states already draw.
    logic_op: Option<vk::LogicOp>,
    /// Each colour attachment's format by Metal index, `UNDEFINED` for an absent one.
    colors: Vec<vk::Format>,
    /// A patch list's control points per patch (`patchControlPoints`), 0 but for a
    /// post-tessellation vertex function's content.
    patch_control_points: u32,
    /// The depth and the stencil attachment's formats, `UNDEFINED` for none.
    depth: vk::Format,
    stencil: vk::Format,
}

impl crate::Device {
    /// `newRenderPipelineStateWithDescriptor:error:`, without reflection.
    ///
    /// A state's content is its descriptor: its functions with their constant values and linked
    /// functions, and every field. Every state of one content shares its translation, its shader
    /// modules and their `VkPipeline`s: a state of a content the device holds (the last 1,024
    /// contents used, compute and render together) costs the translator's key of the descriptor,
    /// which reads no function, and a lookup. For a
    /// content the device does not hold, the translator lowers each function on the calling
    /// thread, which waits for it, within its 20-second budget per lowering, and its shader
    /// modules are made here. The call answers before the driver's create of the content's main
    /// `VkPipeline`s, the triangle class's, and the line or the point class's where the
    /// descriptor's `inputPrimitiveTopology` names that class, which the consumer's
    /// [`finish_pipeline`](RenderPipelineState::finish_pipeline) call makes after it, on a thread
    /// of its own, or else the first draw that needs each; any other class's comes with the draws.
    /// Where the device has a cache directory ([`DeviceOptions::pipeline_cache_dir`]), a lowering
    /// a device made before is read from it in place of lowering again, and each `VkPipeline` is
    /// made through the pipeline data kept for it there; a content a device made before is read
    /// by its record there, kept under the translator's key of the descriptor, which names its two
    /// lowerings, so its functions are neither decoded nor specialized
    /// ([`Metrics::render_records_read`](crate::Metrics::render_records_read)). The
    /// `completionHandler:` forms are not built (no replay stream calls them).
    ///
    /// [`DeviceOptions::pipeline_cache_dir`]: crate::DeviceOptions::pipeline_cache_dir
    ///
    /// Built: one vertex and at most one fragment function, colour attachments of any format the
    /// translator maps for the device, a depth and a stencil attachment of a format the device
    /// renders depth or stencil in (its format query, through the translator's mapping; another
    /// is the translator's refusal), the raster sample count with the private sample mask and
    /// sample coverage, the private logic operation, and every blend state, write mask and
    /// vertex descriptor of static strides Vulkan's fixed-function state takes with
    /// what device creation enables; what else the translator states is refused at the creation,
    /// by kind.
    ///
    /// The state numbers samplers as Metal's pipeline creation does
    /// (`PipelineInterface::numbered_samplers`), as
    /// [`new_compute_pipeline_state`](Self::new_compute_pipeline_state) numbers a kernel's: once
    /// the functions are lowered, `sampler_ids` takes the vertex function's, then the fragment
    /// function's, each in Metal's order, and answers the sampler index the consumer gives each.
    /// Each constexpr sampler a function samples through takes the device sampler of each use it
    /// has at its index before the call returns, and every draw pushes the index.
    ///
    /// Err: [`Error::Translation`], the translator's typed refusal or a descriptor Metal refuses,
    /// naming the vertex and the fragment function;
    /// [`Gap::RenderPipeline`] for what the runtime does not build, naming it;
    /// [`Refusal::PointSizeTopology`] for a vertex function that writes `[[point_size]]` under
    /// the line or the triangle class; [`Refusal::SamplerIds`] where `sampler_ids` answers another
    /// count; [`Refusal::IndicesNotGranted`] for a constexpr sampler's index;
    /// [`Limit::DeviceSamplers`](crate::Limit::DeviceSamplers); [`Error::Vulkan`] where a shader
    /// module cannot be made.
    pub fn new_render_pipeline_state(
        &self,
        descriptor: &RenderPipelineDescriptor,
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<RenderPipelineState, Error> {
        let stages = std::iter::once(&descriptor.vertex).chain(&descriptor.fragment);
        (self.render_pipeline_state(descriptor, (0, 0, [0; RENDER_STAGES], false), sampler_ids))
            .map_err(|error| error.of_stages(stages))
    }

    /// [`new_render_pipeline_state`](Self::new_render_pipeline_state), its translator's error
    /// naming no function; with `arrays` (bit `i` colour `i`), the content whose fragment
    /// function fetches those colours through an element holding a 2D array view
    /// (`LoweringInputs::arrayed_fetches`), and with `words` (bit `i` the vertex function's buffer
    /// slot `i`, bit `32 + i` the fragment function's), the content that holds those slots to
    /// what their accesses need (`LoweringInputs::word_bound_buffers`), and with `srgb` (bit `i`
    /// of its first the vertex function's texture slot `i`, of its second the fragment
    /// function's), the content that encodes each write at those slots, which hold an 8-bit sRGB
    /// texture's UNORM twin (`LoweringInputs::srgb_storage`). The device's map of contents keeps
    /// each under the descriptor's key with them, and the cache directory neither reads nor keeps
    /// such a content's record (the record is the descriptor's own content's). Where `encode`,
    /// the caller is a render encoder's, and a content made here counts in
    /// [`Metrics::translations_at_encode`](crate::Metrics).
    fn render_pipeline_state(
        &self,
        descriptor: &RenderPipelineDescriptor,
        (arrays, words, srgb, encode): (u8, u128, [u128; RENDER_STAGES], bool),
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<RenderPipelineState, Error> {
        refuse(descriptor)?;
        let core = self.core();
        let key = KernelKey {
            mesh: None,
            pipeline: core.translator.queried_render_descriptor_key(descriptor),
            required: None,
            srgb,
            words,
            arrays,
        };
        let compiled = match core.kernels.find_render(&key) {
            Some(compiled) => compiled,
            None => {
                let began = host_time();
                let made = (|| -> Result<Arc<RenderCompiled>, Error> {
                    let budget = Budget::standard();
                    let content = key.pipeline.digest();
                    // A content for a pass's 2D arrays or for its draws' bindings has no record of
                    // its own.
                    let own = (arrays, words, srgb) == (0, 0, [0; RENDER_STAGES]);
                    let record = match own {
                        true => recorded(core, descriptor, content),
                        false => None,
                    };
                    let lowered = match record {
                        Some(lowered) => lowered,
                        None => {
                            let entries = &core.entries;
                            let mut keys = translating(core, || {
                                (core.translator).render_variant_key(
                                    descriptor,
                                    &VariantKey::new(),
                                    &budget,
                                    entries,
                                )
                            })
                            .map_err(Error::translation)?;
                            let word_bound = |stage, first: u32| {
                                (0..BUFFER_SLOTS)
                                    .filter(|&index| words >> (first + index) & 1 == 1)
                                    .map(|index| SlotRef {
                                        stage,
                                        class: SlotClass::Buffer,
                                        index,
                                    })
                                    .collect()
                            };
                            let encoded = |stage, slots: u128| {
                                (0..TEXTURE_SLOTS)
                                    .filter(|&index| slots >> index & 1 == 1)
                                    .map(|index| SlotRef {
                                        stage,
                                        class: SlotClass::Texture,
                                        index,
                                    })
                                    .collect()
                            };
                            if let Some(inputs) = keys.vertex_inputs.as_mut() {
                                inputs.word_bound_buffers = word_bound(Stage::Vertex, 0);
                                inputs.srgb_storage = encoded(Stage::Vertex, srgb[0]);
                            }
                            if let Some(inputs) = keys.fragment_inputs.as_mut() {
                                inputs.arrayed_fetches =
                                    (0..8).filter(|&color| arrays >> color & 1 == 1).collect();
                                inputs.word_bound_buffers = word_bound(Stage::Fragment, 32);
                                inputs.srgb_storage = encoded(Stage::Fragment, srgb[1]);
                            }
                            let lowered = lower_stages(core, descriptor, &keys, &budget, entries);
                            core.note_entries();
                            let (lowered, lowerings) = lowered?;
                            if own {
                                cache::keep_record(core, content, &lowerings);
                            }
                            lowered
                        }
                    };
                    let compiled = RenderCompiled::of(core, &lowered, arrays, &budget)?;
                    Ok((core.kernels).keep_render(key, Arc::new(compiled), &core.counters))
                })();
                if encode {
                    (core.counters).translation_at_encode(host_time().saturating_sub(began));
                }
                made?
            }
        };
        let numbered = number_samplers(
            core,
            compiled.numbered.clone(),
            &compiled.constexprs,
            sampler_ids,
            constexpr_unstated,
        )?;
        Ok(RenderPipelineState {
            inner: Arc::new(RenderInner {
                compiled,
                numbered,
                descriptor: descriptor.clone(),
                mesh: None,
            }),
        })
    }
}

/// Whether a content's lines are drawn by the device's default rule rather than Bresenham's:
/// its state enables alpha to coverage or alpha to one, which Vulkan's Bresenham mode does not
/// take (`VUID-VkGraphicsPipelineCreateInfo-lineRasterizationMode-02766`).
fn lines_by_device_rule(fixed: &Fixed) -> bool {
    fixed.alpha_to_coverage || fixed.alpha_to_one
}

/// The samplers a state of a content numbers and the constexpr samplers its functions sample
/// through ([`RenderCompiled::numbered`]).
type Numbering = (Vec<NumberedSampler>, Vec<(usize, CombinedSampler)>);

/// [`Gap::RenderPipeline`] of [`RenderPipelineKind::DrawInput`] for `cause`.
fn draw_input(cause: DrawInputCause) -> Error {
    Error::Unsupported(Gap::RenderPipeline {
        kind: RenderPipelineKind::DrawInput { cause },
    })
}

/// [`draw_input`] of a constexpr sampler whose use the translator states no device sampler for.
fn constexpr_unstated() -> Error {
    draw_input(DrawInputCause::ConstexprSampler)
}

/// The samplers a state of `pipeline` numbers and the constexpr samplers its functions sample
/// through ([`RenderCompiled::numbered`]), and what a draw of it supplies, its fragment function
/// fetching the colours of `arrays` through elements holding 2D array views ([`Draws::arrays`]).
///
/// Err: [`Gap::RenderPipeline`] of [`RenderPipelineKind::DrawInput`] for a pipeline that reads
/// what a draw does not supply, its [`DrawInputCause`] naming what: a function table, a pointer or
/// handle translation table, a parameter block longer than a ring chunk, push bytes past the
/// device's push `window` (`DeviceProfile::push_window`), a push field or bind-time fact the
/// encoder does not fill, or an unnormalized constexpr sampler.
fn draws(
    pipeline: &RenderPipeline,
    (nonzero_first_instance, window): (bool, u32),
    arrays: u8,
) -> Result<(Draws, Numbering), Error> {
    let translated = &pipeline.interface;
    let unsupplied = [
        (
            translated.needs_pointer_translation,
            DrawInputCause::PointerTranslation,
        ),
        (
            translated.needs_handle_translation,
            DrawInputCause::HandleTranslation,
        ),
        (
            !pipeline.layout.sets.iter().all(of_the_device),
            DrawInputCause::DescriptorSet,
        ),
    ];
    if let Some(&(_, cause)) = unsupplied.iter().find(|(reads, _)| *reads) {
        return Err(draw_input(cause));
    }
    let table = |stage| match stage {
        Stage::Vertex => Ok(VERTEX),
        Stage::Fragment => Ok(FRAGMENT),
        Stage::Object => Ok(OBJECT),
        Stage::Mesh => Ok(MESH),
        _ => Err(draw_input(DrawInputCause::Stage)),
    };
    // The slot's address, rounded down to a multiple of its argument's alignment.
    let mut aligned = Vec::new();
    for dependency in &pipeline.dependencies {
        match dependency.fact {
            RuntimeFact::AddressAlignment {
                slot:
                    SlotRef {
                        stage,
                        class: SlotClass::Buffer,
                        index,
                    },
                align,
            } if align.is_power_of_two() => {
                aligned.push((table(stage)?, index, u64::from(align) - 1))
            }
            RuntimeFact::DeviceAddresses { .. } => {}
            // The draw's base vertex and base instance: under the floor's `shaderDrawParameters`
            // the `BaseVertex` and `BaseInstance` built-ins, which are the draw's own Vulkan
            // parameters. The push field the translator places without the feature is a push
            // field the encoder does not fill, refused below.
            RuntimeFact::BaseVertexInstance => {}
            RuntimeFact::ThreadsPerThreadgroup
            | RuntimeFact::LocalSizeLimits
            | RuntimeFact::DispatchGrid
            | RuntimeFact::IndirectGroupCount
            | RuntimeFact::PartialObjectThreadgroups => {}
            // The translator's arena already includes the barrier walk's vote word;
            // static storage is checked at compile time, dynamic storage below.
            RuntimeFact::PredicationVote => {}
            // The object's dynamic arena is checked before its shader modules are
            // specialized, including the wrapper and payload, in `from_pipeline`.
            RuntimeFact::ObjectThreadgroupArena { .. } => {}
            RuntimeFact::FoldedGroups if pipeline.mesh_info.is_some() => {}
            // Each task/mesh module's flags and pinned/varying size supply its
            // own multiple, checked by `for_mesh_threads` before a native draw.
            RuntimeFact::LocalSizeConstraint { .. } if pipeline.mesh_info.is_some() => {}
            RuntimeFact::ThreadgroupMemoryLength { index }
                if index < crate::encoder::BUFFER_SLOTS => {}
            // The rasterization sample count (`get_num_samples()`, the mask of a sample index):
            // the `SpecKey::SampleCount` constant, which the state's creation sets to its
            // `rasterSampleCount`, the count of every pass it draws in (`renders_into`).
            RuntimeFact::SampleCount => {}
            // The vertex amplification count (`[[amplification_count]]`): the
            // `SpecKey::AmplificationCount` constant, which the state's creation sets to 1, the
            // count of every draw of it: the runtime makes no state whose
            // `maxVertexAmplificationCount` is above 1 (`RenderPipelineKind::VertexAmplification`),
            // and its render encoder sets no count, so each draw has Metal's default.
            RuntimeFact::AmplificationCount => {}
            // The pulled attributes and their layouts' strides of a post-tessellation function and
            // of a state made for indirect command buffers, which pulls every attribute: the
            // content's own descriptor, whose projection link checked. A stride set per bind is
            // refused at its push field below.
            RuntimeFact::VertexFetch { .. } | RuntimeFact::VertexBufferStride { .. } => {}
            // A colour attachment the fragment function reads, through the element its push field
            // names (`FieldValue::FetchedColor`); one read through an input attachment or a storage
            // image is a descriptor, which the translator refuses under the identity domains.
            RuntimeFact::FramebufferFetch { .. } => {}
            // A vertex function's `[[render_target_array_index]]`, in its one form: the variant
            // that writes `Layer`, which reads the pass's length from its push field
            // (`FieldValue::RenderTargetArrayLength`). The variant that writes none renders every
            // index into the pass's first layer, so a draw of it in a layered pass is not
            // supplied.
            RuntimeFact::RenderTargetArrayLength {
                layer_dropped: false,
            } => {}
            // A vertex function's `[[viewport_array_index]]`, which stores `ViewportIndex` 0 at or
            // past the encoder's viewport count, read from its push field
            // (`FieldValue::ViewportCount`).
            RuntimeFact::ViewportCount => {}
            // A fragment function's stencil output on a device without stencil export, which each
            // draw takes by bits through its push field (`Draws::stencil_bit`).
            RuntimeFact::StencilBitDraws => {}
            // `RuntimeFact` is non-exhaustive: a fact this match does not name is one a draw does
            // not supply, and the refusal names it.
            fact => {
                return Err(draw_input(DrawInputCause::RuntimeFact {
                    fact: fact.name(),
                }));
            }
        }
    }
    let mut buffers = Vec::new();
    let mut textures = Vec::new();
    let mut texel_buffers = Vec::new();
    let mut usages = Vec::new();
    let mut storage_reads = Vec::new();
    let mut formatless = Vec::new();
    for (slot, used) in &translated.slots {
        let at = table(slot.stage)?;
        match (slot.class, used) {
            (SlotClass::Buffer, SlotInterface::Buffer(buffer))
                if buffer.kind == BufferKind::Buffer =>
            {
                buffers.push((at, slot.index, access(buffer.access)));
            }
            (SlotClass::Texture, SlotInterface::Texture(texture)) => {
                textures.push((at, slot.index, texture_access(texture.access)));
                usages.push((at, slot.index, slot_usage(texture)));
                if texture.texture_type == metal2vulkan::metal::TextureType::TextureBuffer {
                    texel_buffers.push((at, slot.index));
                }
                if texture.storage && texture.access.read {
                    storage_reads.push((at, slot.index));
                }
                if texture.storage && !texture.declared_format {
                    formatless.push((at, slot.index));
                }
            }
            (SlotClass::Sampler, SlotInterface::Sampler(_)) => {}
            _ => return Err(draw_input(DrawInputCause::Slot)),
        }
    }
    // The samplers a state numbers: the vertex function's, then the fragment function's.
    let mut numbered = Vec::new();
    let mut firsts = [0; RENDER_STAGES];
    for (stage, samplers) in &translated.numbered_samplers {
        firsts[table(*stage)?] = numbered.len();
        numbered.extend(samplers.iter().copied());
    }
    let mut constexprs = Vec::new();
    let mut fields = Vec::new();
    let mut fetched = Vec::new();
    let mut bicubic = Vec::new();
    let mut levels = Vec::new();
    let mut push_len = 0;
    let mut blocks = [None; RENDER_STAGES];
    let mut stencil_bit = None;
    for placement in &translated.push {
        let at = table(placement.stage)?;
        if let Some((offset, size)) = placement.push_range {
            push_len = push_len.max(offset + size);
        }
        let mut address = None;
        for placed in &placement.fields {
            let offset = match placed.loc {
                PushLoc::Push { offset } => DrawPlace::Push(offset),
                PushLoc::ArgumentTable { offset } => DrawPlace::Block(at, offset),
                _ => return Err(draw_input(DrawInputCause::PushField)),
            };
            let value = match placed.field {
                // The function's parameter block's address, which a draw writes once the block is
                // in the ring.
                PushField::ArgumentTableAddress => match offset {
                    DrawPlace::Push(pushed) => {
                        address = Some(pushed);
                        continue;
                    }
                    DrawPlace::Block(..) => {
                        return Err(draw_input(DrawInputCause::ArgumentBlockAddress));
                    }
                },
                PushField::SlotGuestBase(SlotRef {
                    stage,
                    class,
                    index,
                }) => {
                    let of = table(stage)?;
                    let value = match class {
                        SlotClass::Buffer => FieldValue::BufferAddress {
                            slot: index,
                            mask: (aligned.iter())
                                .find(|&&(table, slot, _)| table == of && slot == index)
                                .map_or(0, |&(_, _, mask)| mask),
                        },
                        SlotClass::Texture => FieldValue::TextureId(index),
                        SlotClass::Sampler => FieldValue::SamplerId(index),
                    };
                    fields.push((offset, of, value));
                    continue;
                }
                PushField::TextureIntegerChannels(SlotRef {
                    stage,
                    class: SlotClass::Texture,
                    index,
                }) => {
                    fields.push((offset, table(stage)?, FieldValue::IntegerChannels(index)));
                    continue;
                }
                // How Metal's bicubic filter treats the bound texture's texels, the word a
                // dispatch writes for its kernel's slot (`FieldValue::BicubicTexels`).
                PushField::BicubicTexels(SlotRef {
                    stage,
                    class: SlotClass::Texture,
                    index,
                }) => {
                    let of = table(stage)?;
                    fields.push((offset, of, FieldValue::BicubicTexels(index)));
                    bicubic.push((of, index));
                    continue;
                }
                // The bound texture's level count, and the first element of the run that holds
                // its levels, the words a dispatch writes for its kernel's slot.
                PushField::TextureLevels(SlotRef {
                    stage,
                    class: SlotClass::Texture,
                    index,
                }) => {
                    fields.push((offset, table(stage)?, FieldValue::TextureLevels(index)));
                    continue;
                }
                PushField::TextureLevelBase(SlotRef {
                    stage,
                    class: SlotClass::Texture,
                    index,
                }) => {
                    let of = table(stage)?;
                    fields.push((offset, of, FieldValue::TextureLevelBase(index)));
                    levels.push((of, index));
                    continue;
                }
                PushField::ConstexprSampler(sampler) => {
                    let SamplerRef::Constexpr(words) = sampler.sampler else {
                        return Err(draw_input(DrawInputCause::ConstexprSampler));
                    };
                    let first = firsts[at];
                    let place = (numbered[first..].iter())
                        .position(|&n| n == NumberedSampler::Constexpr(words))
                        .ok_or_else(|| draw_input(DrawInputCause::ConstexprSampler))?
                        + first;
                    if sampler.unnormalized {
                        return Err(draw_input(DrawInputCause::UnnormalizedSampler));
                    }
                    constexprs.push((place, sampler));
                    FieldValue::ConstexprSampler(place)
                }
                // A pulled layout's stride, the descriptor's: one the content fixes. A stride set
                // per bind (`MTLBufferLayoutStrideDynamic`) is a push field the encoder does not
                // fill, nor a command's token.
                PushField::VertexBufferStride(layout) => {
                    let stride = (pipeline.vertex_input.pulled.iter())
                        .find(|pulled| pulled.buffer_index == layout)
                        .map(|pulled| pulled.stride);
                    match stride {
                        Some(VertexStride::Static(stride)) => FieldValue::Word(stride),
                        Some(_) => return Err(draw_input(DrawInputCause::DynamicStride)),
                        None => return Err(draw_input(DrawInputCause::PushField)),
                    }
                }
                PushField::SlotBounds(SlotRef {
                    stage,
                    class: SlotClass::Buffer,
                    index,
                }) => {
                    fields.push((offset, table(stage)?, FieldValue::BufferBounds(index)));
                    continue;
                }
                PushField::DispatchRegion => FieldValue::DispatchRegion,
                PushField::ReplayRegionAddress if at == OBJECT => FieldValue::MeshRegionAddress,
                PushField::ZeroAddress => FieldValue::ZeroAddress,
                PushField::TessellationFactorAddress => FieldValue::TessellationFactors,
                PushField::PatchIndexAddress => FieldValue::PatchIndices,
                PushField::ControlPointIndexAddress => FieldValue::ControlPointIndices,
                // The encoder's reference, which a fragment function under the private alpha test
                // compares its color 0's alpha with.
                PushField::AlphaTestReference => FieldValue::AlphaTestReference,
                // The element a fragment function reads a colour attachment through, which the
                // draw pushes for the pass's attachment there.
                PushField::FetchedColor { color, .. } if at == FRAGMENT => {
                    fetched.push(color);
                    FieldValue::FetchedColor(color)
                }
                // The pass's length, below which the vertex function's index selects its layer.
                PushField::RenderTargetArrayLength if at == VERTEX => {
                    FieldValue::RenderTargetArrayLength
                }
                // The encoder's viewport count, below which the vertex function's index selects
                // its viewport.
                PushField::ViewportCount if at == VERTEX => FieldValue::ViewportCount,
                // The execution range and the command a vertex function of a state made for
                // indirect command buffers reads (`crate::indirect`).
                PushField::IndirectRange if at == VERTEX => FieldValue::IndirectRange,
                PushField::IndirectSequence if at == VERTEX => FieldValue::IndirectSequence,
                PushField::IndirectBase if at == VERTEX => FieldValue::IndirectBase,
                // The bit a fragment function whose stencil output is drawn by bits keeps its
                // fragments for: every fragment, but in a draw's bit draws, which write their own
                // bit over it. One in the parameter block is not supplied.
                PushField::StencilBit if at == FRAGMENT => match offset {
                    DrawPlace::Push(pushed) => {
                        stencil_bit = Some(pushed);
                        FieldValue::Word(EVERY_FRAGMENT)
                    }
                    DrawPlace::Block(..) => return Err(draw_input(DrawInputCause::PushField)),
                },
                _ => return Err(draw_input(DrawInputCause::PushField)),
            };
            fields.push((offset, at, value));
        }
        // The block, where there is one, is in one ring chunk, and its address in the range. A
        // placement with none leaves its table's: the address form's control stage states its
        // fields as a second placement of the vertex stage's, after the vertex function's.
        match (placement.argument_table_size, address) {
            (0, None) => {}
            (len @ 1.., Some(_)) if u64::from(len) > CHUNK => {
                return Err(draw_input(DrawInputCause::ArgumentBlock));
            }
            (len @ 1.., Some(address)) if blocks[at].is_none() => blocks[at] = Some((len, address)),
            _ => return Err(draw_input(DrawInputCause::ArgumentBlockAddress)),
        }
    }
    if push_len > window {
        return Err(draw_input(DrawInputCause::PushBytes));
    }
    let bindings = (pipeline.vertex_input.bindings.iter())
        .map(|binding| (binding.binding, binding.buffer_index))
        .collect::<Vec<_>>();
    let divided = (pipeline.vertex_input.bindings.iter()).any(|binding| binding.divisor != 1);
    // Only a fragment stage states them.
    let mut own_pixel: Vec<u32> = (pipeline.stages.iter())
        .flat_map(|stage| stage.own_pixel_textures.iter().copied())
        .collect();
    own_pixel.sort_unstable();
    own_pixel.dedup();
    fetched.sort_unstable();
    fetched.dedup();
    let offsets = (blocks == [None; RENDER_STAGES])
        .then(|| Box::new(OffsetLayout::new(&fields, &bindings, &buffers)));
    let draws = Draws {
        partial_object: pipeline
            .dependencies
            .iter()
            .any(|d| matches!(d.fact, RuntimeFact::PartialObjectThreadgroups)),
        folded_object: pipeline
            .dependencies
            .iter()
            .any(|d| matches!(d.fact, RuntimeFact::FoldedGroups)),
        mesh_multiples: [1; 2],
        buffers,
        textures,
        texel_buffers,
        usages,
        storage_reads,
        formatless,
        own_pixel,
        fetched,
        arrays,
        bicubic,
        levels,
        bindings,
        reads_unbound: translated.reads_unbound_resources,
        writes_unbound: translated.writes_unbound_resources,
        unbound_storage: translated.unbound_storage_textures,
        writes_memory: translated.writes_memory,
        push_len,
        fields,
        offsets,
        blocks,
        first_instance_zero: divided && !nonzero_first_instance,
        patches: pipeline.graphics.tessellation.is_some(),
        control_point_index_type: (pipeline.graphics.tessellation.as_ref())
            .map_or(TessellationControlPointIndexType::None, |t| {
                t.control_point_index_type
            }),
        selects_viewport: pipeline.graphics.writes_viewport_index,
        stencil_bit,
    };
    Ok((draws, (numbered, constexprs)))
}

/// What the descriptor asks that the runtime does not build. Its tessellation state is not
/// among them: Metal reads it only for a post-tessellation vertex function, and ignores it for any
/// other, as the translator does; the translation states such a function (`unbuilt`).
fn refuse(d: &RenderPipelineDescriptor) -> Result<(), Error> {
    let kind = if !(d.raster_sample_count.is_power_of_two() && d.raster_sample_count <= 64) {
        RenderPipelineKind::SampleCount
    } else if d.max_vertex_amplification_count != 1 {
        RenderPipelineKind::VertexAmplification
    } else {
        return Ok(());
    };
    Err(Error::Unsupported(Gap::RenderPipeline { kind }))
}

/// What the translator's pipeline states that the runtime does not build, where it states one;
/// `enabled` is what device creation enabled.
fn unbuilt(pipeline: &RenderPipeline, enabled: &EnabledCaps) -> Option<RenderPipelineKind> {
    use metal2vulkan::vk::ShaderStage;
    let g = &pipeline.graphics;
    let requirements = &pipeline.requirements;
    // A tessellation state the control stage reads beside the factors' address: the instance
    // stride of a per-instance step function, or the scale.
    let pushes =
        |field| (pipeline.interface.push.iter()).any(|p| p.fields.iter().any(|f| f.field == field));
    let tessellated = pushes(PushField::TessellationFactorInstanceStride)
        || pushes(PushField::TessellationFactorScale);
    // A post-tessellation function's pipeline: its synthesized vertex and control stages, and the
    // function's evaluation stage.
    let stages: &[ShaderStage] = match g.tessellation {
        Some(_) => &[
            ShaderStage::VERTEX,
            ShaderStage::TESSELLATION_CONTROL,
            ShaderStage::TESSELLATION_EVALUATION,
            ShaderStage::FRAGMENT,
        ],
        None if pipeline
            .stages
            .iter()
            .any(|s| s.stage == ShaderStage::MESH_EXT) =>
        {
            &[
                ShaderStage::TASK_EXT,
                ShaderStage::MESH_EXT,
                ShaderStage::FRAGMENT,
            ]
        }
        None => &[ShaderStage::VERTEX, ShaderStage::FRAGMENT],
    };
    let synthesized = g.line_band.is_some()
        || (pipeline.stages.iter()).any(|stage| !stages.contains(&stage.stage));
    let unenabled = !(requirements.features).is_subset(&enabled.features)
        || !(requirements.extensions).is_subset(&enabled.extensions);
    let separate = matches!(
        (g.depth_format, g.stencil_format),
        (Some(depth), Some(stencil)) if depth != stencil
    );
    Some(if separate {
        RenderPipelineKind::DepthStencilFormats
    } else if tessellated {
        RenderPipelineKind::Tessellation
    } else if synthesized {
        RenderPipelineKind::SynthesizedStages
    } else if !(g.dynamic_states.iter()).all(|state| DYNAMIC.contains(&dynamic(*state))) {
        RenderPipelineKind::DynamicState
    } else if unenabled {
        RenderPipelineKind::DeviceFeature
    } else {
        return None;
    })
}

/// The ash form of a translator dynamic state, as the pipeline holds it: the viewport and the
/// scissor are the with-count states, which set them with their count, as a pipeline holds no
/// state in both forms (VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-04132 and -04133).
fn dynamic(state: metal2vulkan::vk::DynamicState) -> vk::DynamicState {
    match vk::DynamicState::from_raw(state.as_raw()) {
        vk::DynamicState::VIEWPORT => vk::DynamicState::VIEWPORT_WITH_COUNT,
        vk::DynamicState::SCISSOR => vk::DynamicState::SCISSOR_WITH_COUNT,
        other => other,
    }
}

impl Fixed {
    /// The fixed-function state the translator states for `pipeline`.
    fn of(pipeline: &RenderPipeline) -> Fixed {
        let g = &pipeline.graphics;
        let bindings = (pipeline.vertex_input.bindings.iter())
            .map(|binding| vk::VertexInputBindingDescription {
                binding: binding.binding,
                // A stride set per bind is dynamic state (`VERTEX_INPUT_BINDING_STRIDE`).
                stride: match binding.stride {
                    VertexStride::Static(stride) => stride,
                    VertexStride::PerBind => 0,
                },
                input_rate: vk::VertexInputRate::from_raw(binding.input_rate.as_raw()),
            })
            .collect();
        let divisors = (pipeline.vertex_input.bindings.iter())
            .filter(|binding| binding.divisor != 1)
            .map(|binding| vk::VertexInputBindingDivisorDescriptionKHR {
                binding: binding.binding,
                divisor: binding.divisor,
            })
            .collect();
        let attributes = (pipeline.vertex_input.attributes.iter())
            .map(|attribute| vk::VertexInputAttributeDescription {
                location: attribute.location,
                binding: attribute.binding,
                format: vk::Format::from_raw(attribute.format.as_raw()),
                offset: attribute.offset,
            })
            .collect();
        let factor =
            |factor: metal2vulkan::vk::BlendFactor| vk::BlendFactor::from_raw(factor.as_raw());
        let op = |op: metal2vulkan::vk::BlendOp| vk::BlendOp::from_raw(op.as_raw());
        let blends = (g.color_blend_attachments().into_iter())
            .map(|(mask, blend)| {
                let state = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::from_raw(mask.as_raw()));
                match blend {
                    Some(blend) => state
                        .blend_enable(true)
                        .src_color_blend_factor(factor(blend.src_color))
                        .dst_color_blend_factor(factor(blend.dst_color))
                        .color_blend_op(op(blend.color_op))
                        .src_alpha_blend_factor(factor(blend.src_alpha))
                        .dst_alpha_blend_factor(factor(blend.dst_alpha))
                        .alpha_blend_op(op(blend.alpha_op)),
                    None => state,
                }
            })
            .collect();
        let colors = (g.color_attachments.iter())
            .map(|attachment| {
                attachment
                    .as_ref()
                    .map_or(vk::Format::UNDEFINED, |attachment| {
                        vk::Format::from_raw(attachment.format.as_raw())
                    })
            })
            .collect();
        let format = |format: Option<metal2vulkan::vk::Format>| {
            format.map_or(vk::Format::UNDEFINED, |format| {
                vk::Format::from_raw(format.as_raw())
            })
        };
        Fixed {
            bindings,
            divisors,
            attributes,
            patch_control_points: g.tessellation.map_or(0, |t| t.patch_control_points),
            discard: g.rasterizer_discard,
            samples: vk::SampleCountFlags::from_raw(g.rasterization_samples.as_raw()),
            alpha_to_coverage: g.alpha_to_coverage,
            alpha_to_one: g.alpha_to_one,
            sample_mask: g.sample_mask,
            blends,
            logic_op: (g.logic_op).map(|op| vk::LogicOp::from_raw(op.as_raw())),
            colors,
            depth: format(g.depth_format),
            stencil: format(g.stencil_format),
        }
    }
}

/// `descriptor` with each `Function` stage lowered under `keys` through the cache directory
/// ([`lower`]), and the keys of the lowerings, which the content's record keeps
/// ([`cache::keep_record`]).
fn lower_stages(
    core: &Core,
    descriptor: &RenderPipelineDescriptor,
    keys: &RenderPipelineKeys,
    budget: &Budget,
    entries: &StageEntries,
) -> Result<(RenderPipelineDescriptor, Lowerings), Error> {
    let mut lowered = descriptor.clone();
    let mut lowerings = Lowerings {
        vertex: None,
        fragment: None,
    };
    if let (StageSource::Function(function), Some(inputs)) =
        (&descriptor.vertex, &keys.vertex_inputs)
    {
        let function = lower(core, function, inputs, budget, entries);
        let function = function.map_err(Error::translation)?;
        lowerings.vertex = Some(*function.key().digest());
        lowered.vertex = StageSource::Compiled(function);
    }
    // The keys' fragment inputs start its push fields at the vertex function's end, in the
    // floor's one range.
    if let (Some(StageSource::Function(function)), Some(inputs)) =
        (&descriptor.fragment, &keys.fragment_inputs)
    {
        let function = lower(core, function, inputs, budget, entries);
        let function = function.map_err(Error::translation)?;
        lowerings.fragment = Some(*function.key().digest());
        lowered.fragment = Some(StageSource::Compiled(function));
    }
    Ok((lowered, lowerings))
}

/// `descriptor` with each `Function` stage the lowering its content's record names, where the
/// cache directory holds the record of `content`, the descriptor's key, and every lowering it
/// names (the key holds each stage's kind, so the record names a lowering for each `Function`
/// stage the compile lowered, as [`lower_stages`] kept them): read with no decode or
/// specialization of a function, counted
/// ([`Metrics::render_records_read`](crate::Metrics::render_records_read), each lowering in
/// `translations_loaded`). None where it holds no record, and the content takes the path of a
/// content with no record; a record that names a lowering the directory no longer holds is
/// counted ([`Metrics::render_records_stale`](crate::Metrics::render_records_stale)).
fn recorded(
    core: &Core,
    descriptor: &RenderPipelineDescriptor,
    content: &Hash256,
) -> Option<RenderPipelineDescriptor> {
    let lowerings = core.caches.record(content)?;
    let read = |key: Option<Hash256>| key.map(|key| loaded(core, &key));
    let (vertex, fragment) = (read(lowerings.vertex), read(lowerings.fragment));
    if matches!(vertex, Some(None)) || matches!(fragment, Some(None)) {
        core.counters.count(Metric::RenderRecordsStale);
        return None;
    }
    let mut lowered = descriptor.clone();
    if let Some(Some(vertex)) = vertex {
        lowered.vertex = StageSource::Compiled(vertex);
        core.counters.count(Metric::TranslationsLoaded);
    }
    if let Some(Some(fragment)) = fragment {
        lowered.fragment = Some(StageSource::Compiled(fragment));
        core.counters.count(Metric::TranslationsLoaded);
    }
    core.counters.count(Metric::RenderRecordsRead);
    Some(lowered)
}

impl RenderCompiled {
    /// The translation of `lowered`, a descriptor whose `Function` stages are lowered
    /// ([`lower_stages`], [`recorded`]), its fragment function fetching the colours of `arrays`
    /// through elements holding 2D array views ([`Draws::arrays`]), with its shader modules and no
    /// `VkPipeline` made.
    fn of(
        core: &Arc<Core>,
        lowered: &RenderPipelineDescriptor,
        arrays: u8,
        budget: &Budget,
    ) -> Result<RenderCompiled, Error> {
        let translator = &core.translator;
        let pipeline = translating(core, || translator.compile_render_pipeline(lowered, budget))
            .map_err(Error::translation)?;
        Self::from_pipeline(core, lowered, pipeline, arrays, None)
    }

    fn from_pipeline(
        core: &Arc<Core>,
        lowered: &RenderPipelineDescriptor,
        pipeline: RenderPipeline,
        arrays: u8,
        mesh_threads: Option<&MeshShape>,
    ) -> Result<RenderCompiled, Error> {
        let translator = &core.translator;
        if let Some(shape) = mesh_threads {
            for dependency in &pipeline.dependencies {
                if let RuntimeFact::ObjectThreadgroupArena {
                    static_bytes,
                    payload,
                } = dependency.fact
                {
                    let lengths: Vec<u32> = pipeline
                        .stages
                        .iter()
                        .filter(|s| s.stage == metal2vulkan::vk::ShaderStage::TASK_EXT)
                        .flat_map(|s| &s.specialization.constants)
                        .filter_map(|c| match c.key {
                            SpecKey::TgLength(index) => Some(shape.length(index)),
                            _ => None,
                        })
                        .collect();
                    metal2vulkan::pipeline::check_object_threadgroup_memory(
                        translator.profile(),
                        static_bytes,
                        payload,
                        &lengths,
                    )
                    .map_err(Error::translation)?;
                }
            }
        }
        // Metal makes no pipeline of a vertex function that writes `[[point_size]]` under the line
        // or the triangle class.
        let class = lowered.input_primitive_topology;
        if pipeline.graphics.writes_point_size
            && matches!(
                class,
                PrimitiveTopologyClass::Line | PrimitiveTopologyClass::Triangle
            )
        {
            return Err(Error::Refused(Refusal::PointSizeTopology { class }));
        }
        if let Some(kind) = unbuilt(&pipeline, translator.profile().enabled()) {
            return Err(Error::Unsupported(Gap::RenderPipeline { kind }));
        }
        // No helper compiles a render stage: one past the kernels' bound compiles here, counted,
        // and one past the render stages' own bound is refused.
        let heaviest = (pipeline.stages.iter())
            .map(|stage| stage.stats.entry_weight)
            .max();
        if let Some(weight) = heaviest.filter(|&weight| weight > crate::stage::bound()) {
            core.counters.render_past_kernel_bound(weight);
        }
        if let Some(weight) = heaviest.filter(|&weight| weight > crate::stage::RENDER_STAGE_WEIGHT)
        {
            return Err(Error::Unsupported(Gap::StageSize {
                weight,
                cause: StageGap::RenderStage,
            }));
        }
        let nonzero_first_instance = translator
            .profile()
            .limits()
            .supports_non_zero_first_instance;
        let window = translator.profile().push_window();
        let (mut draws, (numbered, constexprs)) =
            draws(&pipeline, (nonzero_first_instance, window), arrays)?;
        if mesh_threads.is_some() {
            for stage in &pipeline.stages {
                let at = match stage.stage {
                    metal2vulkan::vk::ShaderStage::TASK_EXT => 0,
                    metal2vulkan::vk::ShaderStage::MESH_EXT => 1,
                    _ => continue,
                };
                let flags =
                    vk::PipelineShaderStageCreateFlags::from_raw(stage.stage_flags.as_raw());
                if flags.contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS) {
                    let model = translator.profile().subgroups();
                    draws.mesh_multiples[at] = stage
                        .required_subgroup_size
                        .unwrap_or_else(|| {
                            if flags.contains(
                                vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE,
                            ) {
                                model.pinnable_sizes().max
                            } else {
                                model.kernel.api_size
                            }
                        })
                        .max(1);
                }
            }
        }
        let samples = lowered.raster_sample_count;
        let mut stages = Vec::new();
        let mut notes: Vec<_> = constexpr_notes(translator.profile(), &constexprs).collect();
        // Where a stage declares `SpecKey::TexelBufferWords`, whether one reaches a texture buffer
        // through a handle: the content's words twin is made beside it.
        let mut handles = None;
        for stage in &pipeline.stages {
            for constant in &stage.specialization.constants {
                if let SpecKey::TexelBufferWords { handles: h, .. } = constant.key {
                    handles = Some(handles.unwrap_or(false) | h);
                }
            }
            match stage_module(core, stage, samples, false, mesh_threads) {
                Ok(module) => stages.push(module),
                Err(error) => {
                    release(core, &stages);
                    return Err(error);
                }
            }
            notes.extend(stage.precision_notes.iter().copied());
        }
        // The words twin's modules: each stage's specialized with the constant true.
        let words = match handles {
            Some(handles) => {
                core.counters.count(Metric::WordContents);
                let mut twin = Vec::new();
                for stage in &pipeline.stages {
                    match stage_module(core, stage, samples, true, mesh_threads) {
                        Ok(module) => twin.push(module),
                        Err(error) => {
                            release(core, &stages);
                            release(core, &twin);
                            return Err(error);
                        }
                    }
                }
                Some(Box::new(RenderWords {
                    stages: twin,
                    cells: Cells::default(),
                    handles,
                }))
            }
            None => None,
        };
        notes.sort_unstable();
        notes.dedup();
        core.counters.rise(Gauge::RenderContents);
        // A state whose fragment function reaches an imageblock is not made (`unbuilt`), so its
        // sample is its colors alone.
        let colors = (lowered.color_attachments).map(|color| color.map(|c| c.pixel_format));
        let imageblock_sample = metal2vulkan::metal::format::imageblock_sample_length(&colors);
        // A descriptor that names the line or the point class (`inputPrimitiveTopology`) gives
        // that class's key: its `VkPipeline` is a main one too, made as the primary class's is.
        let named = match (draws.patches, lowered.input_primitive_topology) {
            (false, PrimitiveTopologyClass::Line) => Some(vk::PrimitiveTopology::LINE_LIST),
            (false, PrimitiveTopologyClass::Point) => Some(vk::PrimitiveTopology::POINT_LIST),
            _ => None,
        };
        Ok(RenderCompiled {
            mesh_info: pipeline.mesh_info,
            core: Arc::clone(core),
            stages,
            fixed: Fixed::of(&pipeline),
            flags: match core.feedback_loop && draws.reads_textures() {
                true => vk::PipelineCreateFlags::COLOR_ATTACHMENT_FEEDBACK_LOOP_EXT,
                false => vk::PipelineCreateFlags::empty(),
            },
            cells: Cells::default(),
            named,
            words,
            rasterizes_points: pipeline.graphics.writes_point_size
                || lowered.input_primitive_topology == PrimitiveTopologyClass::Point,
            interpolates_at_sample: pipeline.graphics.interpolates_at_sample,
            notes,
            digest: pipeline.content_digest(),
            allocated_size: (pipeline.stages.iter())
                .map(|stage| size_of_val(&*stage.spirv) as u64)
                .sum(),
            draws,
            numbered,
            constexprs,
            imageblock_sample,
            samples,
            indirect: lowered.support_indirect_command_buffers,
            id: CONTENT_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        })
    }

    /// Makes the content's main `VkPipeline`s on the calling thread where they are neither made
    /// nor being made ([`RenderPipelineState::finish_pipeline`]): the primary class's, then the
    /// named class's, each counted as made, both tried where the first fails. Err: the first
    /// make's error, the call counted as failed.
    fn finish(&self) -> Result<(), Error> {
        let cells = &self.cells;
        let primary = (
            self.class(vk::PrimitiveTopology::TRIANGLE_LIST),
            &cells.primary,
        );
        let named = self.named.map(|list| (list, &cells.named));
        let mut failed = None;
        for (class, main) in std::iter::once(primary).chain(named) {
            match main.make_ahead(|| self.make_twinned(class, Raster::default())) {
                Ok(Some(nanos)) => self.core.counters.finished(nanos),
                Ok(None) => {}
                Err(error) => failed = failed.or(Some(error)),
            }
        }
        match failed {
            Some(error) => {
                self.core.counters.finish_failed();
                Err(error)
            }
            None => Ok(()),
        }
    }

    /// The list topology of `topology`'s class, which its `VkPipeline` is made with: a
    /// post-tessellation vertex function's content draws the patch class alone.
    fn class(&self, topology: vk::PrimitiveTopology) -> vk::PrimitiveTopology {
        use vk::PrimitiveTopology as T;
        match (self.draws.patches, topology) {
            (true, _) => T::PATCH_LIST,
            (false, T::LINE_LIST | T::LINE_STRIP) => T::LINE_LIST,
            (false, T::POINT_LIST) => T::POINT_LIST,
            (false, _) => T::TRIANGLE_LIST,
        }
    }

    /// Whether a draw of points rasterizes them (`rasterizes_points`): else the encoder draws them
    /// behind an empty scissor, its vertex function run.
    pub(crate) fn rasterizes_points(&self) -> bool {
        self.rasterizes_points
    }

    /// Whether the content's `VkPipeline`s discard every primitive (Metal's rasterization
    /// disabled): a dynamic state each bind sets.
    pub(crate) fn discards(&self) -> bool {
        self.fixed.discard
    }

    /// The `VkPipeline` of the content for draws of `topology`'s class, a point, line or triangle
    /// one, or for a post-tessellation vertex function's content the patch one, which the encoder
    /// draws alone with it, under `raster`, whose fill mode a line or point class does not take:
    /// one not made yet is made by its first draw, which waits for it, or for the make in flight
    /// of a main one, a first-use wait ([`Metrics::first_use_waits`](crate::Metrics::first_use_waits)),
    /// counted as a main pipeline's before its `finish_pipeline` made it, as the line or point
    /// class's at the default raster state, and as a raster state's otherwise.
    ///
    /// Err: [`Gap::Draw`] of [`DrawKind::SamplePositions`](crate::DrawKind::SamplePositions)
    /// where `raster` sets sample positions and the fragment module interpolates at a sample;
    /// [`Error::Vulkan`] where the pipeline cannot be made.
    pub(crate) fn pipeline(
        &self,
        topology: vk::PrimitiveTopology,
        raster: Raster,
        words: bool,
    ) -> Result<vk::Pipeline, Error> {
        use vk::PrimitiveTopology as T;
        if raster.positions && self.interpolates_at_sample {
            return Err(Error::Unsupported(Gap::Draw {
                kind: crate::DrawKind::SamplePositions,
            }));
        }
        let class = self.class(topology);
        let polygons = matches!(class, T::TRIANGLE_LIST | T::PATCH_LIST);
        let raster = Raster {
            clamp: raster.clamp,
            lines: raster.lines && polygons,
            positions: raster.positions,
        };
        let plain = self.found(&self.cells, (class, raster), || {
            self.make_twinned(class, raster)
        })?;
        match (words, &self.words) {
            (true, Some(twin)) => self.found(&twin.cells, (class, raster), || {
                self.make_twin(twin, class, raster)
            }),
            _ => Ok(plain),
        }
    }

    /// Whether a draw with `tables` bound runs the words twin: where a stage declares
    /// `SpecKey::TexelBufferWords`, a texture buffer held as words bound at a texture buffer slot
    /// a function declares, or, where one reaches a texture buffer through a handle, a live texture
    /// buffer held as words on the device
    /// ([`Gauges::word_texture_buffers`](crate::Gauges::word_texture_buffers)). `held` answers
    /// whether a function's slot holds such a texture.
    pub(crate) fn binds_words(&self, held: impl Fn(usize, u32) -> bool) -> bool {
        let Some(twin) = &self.words else {
            return false;
        };
        (self.draws.texel_buffers.iter()).any(|&(table, slot)| held(table, slot))
            || twin.handles && self.core.counters.live(Gauge::WordTextureBuffers) > 0
    }

    /// The `VkPipeline` of `cells` for `class` under `raster`, made by `make` where it is not:
    /// a main one by [`Main::pipeline`], another by the first draw that takes it, a first-use
    /// wait, as [`RenderCompiled::pipeline`] counts them.
    fn found(
        &self,
        cells: &Cells,
        (class, raster): (vk::PrimitiveTopology, Raster),
        make: impl FnOnce() -> Result<vk::Pipeline, Error>,
    ) -> Result<vk::Pipeline, Error> {
        use vk::PrimitiveTopology as T;
        let polygons = matches!(class, T::TRIANGLE_LIST | T::PATCH_LIST);
        let counters = &self.core.counters;
        if polygons && raster == Raster::default() {
            return (cells.primary).pipeline(counters, make);
        }
        if self.named == Some(class) && raster == Raster::default() {
            return (cells.named).pipeline(counters, make);
        }
        let mut later = lock(&cells.later);
        if let Some(&(.., made)) = (later.iter()).find(|&&(c, r, _)| (c, r) == (class, raster)) {
            return Ok(made);
        }
        let began = host_time();
        let made = make()?;
        later.push((class, raster, made));
        let site = match (class, raster == Raster::default()) {
            (T::LINE_LIST, true) => FirstUse::Lines,
            (T::POINT_LIST, true) => FirstUse::Points,
            _ => FirstUse::Raster,
        };
        counters.first_use_wait(site, host_time().saturating_sub(began));
        Ok(made)
    }

    /// For the device tests: the create flags of each `VkPipeline` the content has made, its main
    /// ones first.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn made_flags(&self) -> Vec<vk::PipelineCreateFlags> {
        let cells = &self.cells;
        let made = usize::from(cells.primary.get().is_some())
            + usize::from(cells.named.get().is_some())
            + lock(&cells.later).len();
        vec![self.flags; made]
    }

    /// The plain `VkPipeline` of `class` under `raster`, and, where the content has a words twin,
    /// the twin's of the same class and raster state in the same make, kept in its cells: a draw
    /// that binds a texture buffer held as words then makes nothing its plain pipeline's draw
    /// would not. The twin's make is counted
    /// ([`Metrics::word_pipelines_created`](crate::Metrics::word_pipelines_created)); where it
    /// fails, the plain one is given back and the error answered.
    fn make_twinned(
        &self,
        class: vk::PrimitiveTopology,
        raster: Raster,
    ) -> Result<vk::Pipeline, Error> {
        let plain = self.make(&self.stages, class, raster)?;
        let Some(twin) = &self.words else {
            return Ok(plain);
        };
        let make = || self.make_twin(twin, class, raster);
        let cells = &twin.cells;
        let made = match (class, raster == Raster::default()) {
            (vk::PrimitiveTopology::TRIANGLE_LIST | vk::PrimitiveTopology::PATCH_LIST, true) => {
                cells.primary.make_ahead(make).map(drop)
            }
            (class, true) if self.named == Some(class) => cells.named.make_ahead(make).map(drop),
            _ => {
                let mut later = lock(&cells.later);
                match (later.iter()).any(|&(c, r, _)| (c, r) == (class, raster)) {
                    true => Ok(()),
                    false => make().map(|made| later.push((class, raster, made))),
                }
            }
        };
        match made {
            Ok(()) => Ok(plain),
            Err(error) => {
                (self.core.reaper).give(Job::Free(Free::Pipeline(plain)));
                Err(error)
            }
        }
    }

    /// Whether the content's `VkPipeline`s render into `pass`'s attachments: its colour formats are
    /// the pass's colour attachments', by index, an absent one where the pass has none, its
    /// depth and stencil formats the pass's depth and stencil attachments', or none without one,
    /// and its raster sample count the attachments'.
    pub(crate) fn renders_into(&self, pass: &Pass) -> bool {
        let fixed = &self.fixed;
        let format = |t: Option<&crate::pass::Target>| {
            t.map_or(vk::Format::UNDEFINED, |t| t.attachment.format)
        };
        fixed.colors.len() == pass.colors.len()
            && (fixed.colors.iter().zip(&pass.colors)).all(|(&f, t)| f == format(t.as_ref()))
            && fixed.depth == format(pass.depth.as_ref())
            && fixed.stencil == format(pass.stencil.as_ref())
            && fixed.samples == pass.samples
    }

    /// The colours of the content `pass` has no attachment for, one bit an index, where the
    /// content renders into the pass but for them and each lies past the pass's last colour
    /// attachment: its colour formats up to the pass's last colour attachment are the pass's, its
    /// depth and stencil formats and its raster sample count too, and it names a colour past
    /// them. `None` otherwise, a colour it names before the pass's last colour attachment that the
    /// pass leaves unset among them: there plain Metal writes the next colour's value into the
    /// attachment after the unset one (`pass-pipeline-color-unattached-between`, an Apple M3 Max
    /// under macOS 27.0.1, job m3-max-75934), a draw [`DrawKind::AttachmentFormats`] refuses.
    ///
    /// [`DrawKind::AttachmentFormats`]: crate::DrawKind::AttachmentFormats
    pub(crate) fn lacked_past(&self, pass: &Pass) -> Option<u8> {
        let fixed = &self.fixed;
        let format = |t: Option<&crate::pass::Target>| {
            t.map_or(vk::Format::UNDEFINED, |t| t.attachment.format)
        };
        let (within, past) = fixed.colors.split_at_checked(pass.colors.len())?;
        let renders = (within.iter().zip(&pass.colors)).all(|(&f, t)| f == format(t.as_ref()))
            && fixed.depth == format(pass.depth.as_ref())
            && fixed.stencil == format(pass.stencil.as_ref())
            && fixed.samples == pass.samples;
        let lacked = (past.iter().enumerate())
            .filter(|(_, &f)| f != vk::Format::UNDEFINED)
            .fold(0u8, |bits, (at, _)| bits | 1 << (pass.colors.len() + at));
        (renders && lacked != 0).then_some(lacked)
    }

    /// The colours the content's fragment function fetches (`[[color(n)]]`) whose attachment in
    /// `pass` is a 2D array texture, a multisampled one included, bit `i` colour `i`: those its
    /// content for the pass fetches through elements holding 2D array views
    /// ([`RenderPipelineState::for_pass`]). 0 for a content that fetches none.
    pub(crate) fn arrayed_fetches(&self, pass: &Pass) -> u8 {
        (self.draws.fetched.iter())
            .filter(|&&color| {
                (pass.colors.get(color as usize))
                    .and_then(Option::as_ref)
                    .is_some_and(|target| {
                        matches!(
                            target.texture.descriptor().texture_type,
                            crate::TextureType::Type2DArray
                                | crate::TextureType::Type2DMultisampleArray
                        )
                    })
            })
            .fold(0, |bits, &color| bits | 1 << color)
    }

    /// The words twin's `VkPipeline` of `class` under `raster`, counted live and made
    /// ([`Metrics::word_pipelines_created`](crate::Metrics::word_pipelines_created)).
    fn make_twin(
        &self,
        twin: &RenderWords,
        class: vk::PrimitiveTopology,
        raster: Raster,
    ) -> Result<vk::Pipeline, Error> {
        let began = host_time();
        let made = self.make(&twin.stages, class, raster)?;
        self.core
            .counters
            .word_pipeline(host_time().saturating_sub(began));
        self.core.counters.rise(Gauge::WordPipelines);
        Ok(made)
    }

    /// A `VkPipeline` of the content for draws of the class of `topology`, a list topology, under
    /// `raster`, made through the device's pipeline data, rendering dynamically into the
    /// descriptor's attachment formats. A draw sets its own topology within the class as dynamic
    /// state. A patch list takes the translator's control points per patch.
    fn make(
        &self,
        stages: &[Module],
        topology: vk::PrimitiveTopology,
        raster: Raster,
    ) -> Result<vk::Pipeline, Error> {
        let core = &self.core;
        let fixed = &self.fixed;
        // A stage at the subgroup size the translator pins, as a kernel's is: one it pins none for
        // runs at the device's own size.
        let mut subgroups = subgroup_sizes(stages);
        let stages = stage_infos(stages, &mut subgroups);
        let mut divided = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
            .vertex_binding_divisors(&fixed.divisors);
        let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&fixed.bindings)
            .vertex_attribute_descriptions(&fixed.attributes);
        // The divisor structure has at least one divisor where it is chained.
        if !fixed.divisors.is_empty() {
            vertex_input = vertex_input.push_next(&mut divided);
        }
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        let tessellation = vk::PipelineTessellationStateCreateInfo::default()
            .patch_control_points(fixed.patch_control_points);
        // The draw sets its viewports and scissors with their count (`VIEWPORT_WITH_COUNT`).
        let viewport = vk::PipelineViewportStateCreateInfo::default();
        // `Clamp` keeps what lies past the near and far planes and clamps its depth to the
        // viewport's range, as Vulkan's depth clamp does (`depthClamp`, Floor); `Lines` draws each
        // triangle's edges as lines 1 pixel wide (`fillModeNonSolid`, which the encoder asks of
        // the device before it sets the mode).
        let polygon_mode = match raster.lines {
            true => vk::PolygonMode::LINE,
            false => vk::PolygonMode::FILL,
        };
        let mut rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(raster.clamp)
            .polygon_mode(polygon_mode)
            .rasterizer_discard_enable(fixed.discard)
            .line_width(1.0);
        // Lines, of the line class or a triangle's edges under `Lines`, draw by Bresenham's rule,
        // Metal's (`bresenhamLines`, Floor), except under alpha to coverage or alpha to one, which
        // Vulkan's Bresenham mode does not take
        // (`VUID-VkGraphicsPipelineCreateInfo-lineRasterizationMode-02766`; the runtime enables no
        // sample shading, the third it names): such a state draws its lines by the device's
        // default rule (`lines_by_device_rule`). Either way a draw of lines records
        // `RenderCommandEncoder::LINE_NOTE`.
        let mut line = vk::PipelineRasterizationLineStateCreateInfoEXT::default()
            .line_rasterization_mode(vk::LineRasterizationModeEXT::BRESENHAM);
        let draws_lines = topology == vk::PrimitiveTopology::LINE_LIST || raster.lines;
        if draws_lines && !lines_by_device_rule(fixed) {
            rasterization = rasterization.push_next(&mut line);
        }
        // The private sample mask, which the translator states (`GraphicsState::sample_mask`)
        // where Vulkan's mask keeps the samples Metal's keeps. Its one word is the first 32
        // samples'; Vulkan's
        // `pSampleMask` "has a length equal to ⌈rasterizationSamples / 32⌉ words", and a second
        // keeps every sample past them.
        let words = fixed.sample_mask.map(|mask| [mask, u32::MAX]);
        let count = fixed.samples.as_raw().div_ceil(32) as usize;
        let mut multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(fixed.samples)
            .alpha_to_coverage_enable(fixed.alpha_to_coverage)
            .alpha_to_one_enable(fixed.alpha_to_one);
        if let Some(words) = &words {
            multisample = multisample.sample_mask(&words[..count.min(words.len())]);
        }
        // A pass's own positions: the locations are dynamic state, so the ones given here, each
        // sample at the pixel's centre, are ignored, and the structure is valid all the same (the
        // pass's count is one of the device's `sampleLocationSampleCounts`, `crate::positions`).
        let centre = vk::SampleLocationEXT { x: 0.5, y: 0.5 };
        let centres = vec![centre; fixed.samples.as_raw() as usize];
        let mut locations = vk::PipelineSampleLocationsStateCreateInfoEXT::default()
            .sample_locations_enable(true)
            .sample_locations_info(
                vk::SampleLocationsInfoEXT::default()
                    .sample_locations_per_pixel(fixed.samples)
                    .sample_location_grid_size(vk::Extent2D {
                        width: 1,
                        height: 1,
                    })
                    .sample_locations(&centres),
            );
        if raster.positions {
            multisample = multisample.push_next(&mut locations);
        }
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        let mut blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&fixed.blends);
        if let Some(op) = fixed.logic_op {
            blend = blend.logic_op_enable(true).logic_op(op);
        }
        // A state without rasterization takes its discard as dynamic state, which the encoder sets
        // at each bind: a static discard would leave the fragment shader and output state out of
        // the pipeline, its attachment formats and the dynamic depth, stencil and blend state above
        // with them, which every draw records and its pass renders into.
        let mesh = self
            .stages
            .iter()
            .any(|s| s.stage == vk::ShaderStageFlags::MESH_EXT);
        let states: Vec<vk::DynamicState> = (DYNAMIC.iter().copied())
            .filter(|s| {
                !mesh
                    || !matches!(
                        *s,
                        vk::DynamicState::PRIMITIVE_TOPOLOGY
                            | vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                    )
            })
            .chain(
                fixed
                    .discard
                    .then_some(vk::DynamicState::RASTERIZER_DISCARD_ENABLE),
            )
            .chain(
                raster
                    .positions
                    .then_some(vk::DynamicState::SAMPLE_LOCATIONS_EXT),
            )
            .collect();
        let dynamic_states = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&fixed.colors)
            .depth_attachment_format(fixed.depth)
            .stencil_attachment_format(fixed.stencil);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(self.flags)
            .push_next(&mut rendering)
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic_states)
            .layout(core.layout);
        if topology == vk::PrimitiveTopology::PATCH_LIST {
            info = info.tessellation_state(&tessellation);
        }
        if self
            .stages
            .iter()
            .any(|s| s.stage == vk::ShaderStageFlags::MESH_EXT)
        {
            // VUID: a mesh pipeline has neither vertex input nor input assembly.
            info.p_vertex_input_state = std::ptr::null();
            info.p_input_assembly_state = std::ptr::null();
        }
        made_through_cache(core, "vkCreateGraphicsPipelines", |cache| {
            // SAFETY: the modules, the layout and the cache are the device's; each module holds
            // its constants fixed; the formats are the attachments' the translator maps for the
            // device, for the features device creation enabled.
            unsafe { core.device.create_graphics_pipelines(cache, &[info], None) }
        })
    }
}

/// The module of `stage`, its specialization constants fixed at the content's values: the
/// descriptor's raster `samples`, and `SpecKey::TexelBufferWords` true for the words twin
/// (`words`), so the driver is handed no specialization, as a kernel's module is.
///
/// Err: [`RenderPipelineKind::Specialization`] for a constant a draw does not set;
/// [`RenderPipelineKind::SynthesizedStages`] for an entry point a C string cannot name; the
/// translator's error of the specialization; [`Error::Vulkan`] where the module's create fails.
fn stage_module(
    core: &Core,
    stage: &metal2vulkan::pipeline::StageModule,
    samples: u32,
    words: bool,
    mesh_threads: Option<&MeshShape>,
) -> Result<Module, Error> {
    let mut values = Vec::new();
    for constant in &stage.specialization.constants {
        let value: u32 = match (constant.key, constant.size) {
            (SpecKey::LocalSize(axis), 4) if mesh_threads.is_some() => {
                mesh_threads.unwrap().groups[1][axis as usize]
            }
            (SpecKey::FlatLocalSize, 4) if mesh_threads.is_some() => {
                mesh_threads.unwrap().groups[1].iter().product()
            }
            (SpecKey::ObjectLocalSize(axis), 4) if mesh_threads.is_some() => {
                mesh_threads.unwrap().groups[0][axis as usize]
            }
            (SpecKey::ObjectFlatLocalSize, 4) if mesh_threads.is_some() => {
                mesh_threads.unwrap().groups[0].iter().product()
            }
            (SpecKey::TgLength(index), 4) if mesh_threads.is_some() => {
                mesh_threads.unwrap().length(index)
            }
            (SpecKey::MultiRegion, 4) if mesh_threads.is_some() => 0,
            (SpecKey::ObjectMultiRegion, 4) if mesh_threads.is_some() => 1,
            (SpecKey::SampleCount, 4) => samples,
            (SpecKey::AmplificationCount, 4) => 1,
            (SpecKey::TexelBufferWords { .. }, 4) => u32::from(words),
            _ => {
                return Err(Error::Unsupported(Gap::RenderPipeline {
                    kind: RenderPipelineKind::Specialization,
                }));
            }
        };
        values.push((constant.id, u64::from(value)));
    }
    let words = specialize(&stage.spirv, &values).map_err(Error::translation)?;
    // The translator's entry points hold no NUL; one that did would name no entry point.
    let Ok(entry) = CString::new(stage.entry_point.as_str()) else {
        return Err(Error::Unsupported(Gap::RenderPipeline {
            kind: RenderPipelineKind::SynthesizedStages,
        }));
    };
    let flags = vk::PipelineShaderStageCreateFlags::from_raw(stage.stage_flags.as_raw());
    let kind = vk::ShaderStageFlags::from_raw(stage.stage.as_raw());
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: the words are the translator's SPIR-V with its constants fixed, valid where the
    // translator's are, for the features device creation enabled.
    let module = unsafe { core.device.create_shader_module(&info, None) }
        .map_err(Error::vulkan("vkCreateShaderModule"))?;
    Ok(Module {
        module,
        entry,
        stage: kind,
        flags,
        subgroup_size: stage.required_subgroup_size,
    })
}

/// Gives `stages`' modules to the reaper: a creation that failed after making them.
fn release(core: &Core, stages: &[Module]) {
    for stage in stages {
        core.reaper
            .give(Job::Free(Free::ShaderModule(stage.module)));
    }
}

#[cfg(test)]
thread_local! {
    /// The calls of [`RenderPipelineState::for_pass`] on this thread, each of which takes the
    /// translator's key of a descriptor and a lookup of the device's map of contents, which a test
    /// reads.
    pub(crate) static FOR_PASS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl RenderPipelineState {
    /// The state of this state's content for `pass`: of its descriptor with the colours of
    /// `lacked` (one bit an index) unset, for a pass that has no attachment for them
    /// ([`RenderCompiled::lacked_past`]), the fragment function storing those colours nowhere as
    /// for any descriptor that leaves them unset; and with the colours of `arrays` (one bit an
    /// index) fetched through elements holding 2D array views, at their layer 0, for a pass whose
    /// attachments of those colours are 2D array textures ([`RenderCompiled::arrayed_fetches`]),
    /// as `LoweringInputs::arrayed_fetches` lowers them. A content of its own, which the device's
    /// map of contents holds as any content, and which the calling thread makes where the device
    /// holds none, its functions lowered again. Its samplers are numbered at this state's
    /// indices; its `VkPipeline` is made by the first draw (a first-use wait,
    /// `Metrics::first_use_unfinished_waits`).
    ///
    /// Err: as [`new_render_pipeline_state`](crate::Device::new_render_pipeline_state);
    /// [`DrawKind::AttachmentFormats`](crate::DrawKind::AttachmentFormats) where that content
    /// numbers other samplers or does not render into `pass`.
    pub(crate) fn for_pass(
        &self,
        device: &crate::Device,
        (lacked, arrays): (u8, u8),
        pass: &Pass,
    ) -> Result<RenderPipelineState, Error> {
        #[cfg(test)]
        FOR_PASS.with(|calls| calls.set(calls.get() + 1));
        let refused = || {
            Error::Unsupported(Gap::Draw {
                kind: crate::DrawKind::AttachmentFormats,
            })
        };
        let mut descriptor = self.inner.descriptor.clone();
        for (at, color) in descriptor.color_attachments.iter_mut().enumerate() {
            if lacked & 1 << at != 0 {
                *color = None;
            }
        }
        let numbered = (&self.inner.compiled.numbered, &self.inner.numbered.ids);
        let sampler_ids = |samplers: &[NumberedSampler]| match samplers == numbered.0.as_slice() {
            true => Ok(numbered.1.clone()),
            false => Err(refused()),
        };
        let state = match &self.inner.mesh {
            Some((mesh, shape)) => {
                let mut mesh = mesh.clone();
                mesh.color_attachments = descriptor.color_attachments;
                device.mesh_render_pipeline_state(
                    &mesh,
                    shape.clone(),
                    (arrays, 0, [0; RENDER_STAGES]),
                    sampler_ids,
                )
            }
            None => device.render_pipeline_state(
                &descriptor,
                (arrays, 0, [0; RENDER_STAGES], true),
                sampler_ids,
            ),
        }?;
        match state.inner.compiled.renders_into(pass) {
            true => Ok(state),
            false => Err(refused()),
        }
    }

    /// Whether the state lowers each function from its AIR, the vertex function's then the
    /// fragment function's: not a function the consumer compiled, which has no function to lower
    /// again, nor a fragment function the descriptor does not set.
    pub(crate) fn lowered_stages(&self) -> [bool; RENDER_STAGES] {
        let d = &self.inner.descriptor;
        match &self.inner.mesh {
            Some((mesh, _)) => [
                false,
                matches!(mesh.fragment, Some(StageSource::Function(_))),
                matches!(mesh.object, Some(StageSource::Function(_))),
                matches!(mesh.mesh, StageSource::Function(_)),
            ],
            None => [
                matches!(d.vertex, StageSource::Function(_)),
                matches!(d.fragment, Some(StageSource::Function(_))),
                false,
                false,
            ],
        }
    }

    /// The buffer slots a content for its draws' bindings can hold to 4
    /// ([`for_draws`](Self::for_draws)): bit `i` the vertex function's slot `i`, bit `32 + i` the
    /// fragment function's, of each function the state lowers from its AIR
    /// ([`lowered_stages`](Self::lowered_stages)). None of a function the consumer compiled: its
    /// own module's checks refuse such a bind.
    pub(crate) fn word_slots(&self) -> u128 {
        let all = (1u128 << BUFFER_SLOTS) - 1;
        self.lowered_stages()
            .into_iter()
            .enumerate()
            .fold(0, |mask, (table, lowered)| {
                mask | if lowered { all << (32 * table) } else { 0 }
            })
    }

    /// The state of this state's content for draws whose buffer slots of `words` (bit `i` the
    /// vertex function's slot `i`, bit `32 + i` the fragment function's) are bound at a multiple
    /// of 4 below their argument's alignment, 8 or 16, and whose texture slots of `srgb` (bit `i`
    /// of its first the vertex function's slot `i`, of its second the fragment function's), each
    /// written and not read there, hold an 8-bit sRGB texture's UNORM twin: its functions lowered
    /// again with those buffer slots held to what their accesses need, 4, or 8 where a 64-bit
    /// atomic may reach one (`LoweringInputs::word_bound_buffers`), each element read and written
    /// at its own address, as plain Metal draws (Metal's API validation stops the bind), and with
    /// each write at those texture slots encoded by the Metal Shading Language's sRGB transfer
    /// through the device's conversion (`LoweringInputs::srgb_storage`), as Metal stores a write
    /// to an sRGB texture. A content of its own, which the device's map of contents holds as any
    /// content, and which the calling thread makes where the device holds none. Its samplers are
    /// numbered at this state's indices; its `VkPipeline` is made by its first draw (a first-use
    /// wait, `Metrics::first_use_unfinished_waits`).
    ///
    /// Err: as [`new_render_pipeline_state`](crate::Device::new_render_pipeline_state);
    /// [`Gap::KernelInput`] of a constexpr sampler where that content numbers other samplers.
    pub(crate) fn for_draws(
        &self,
        device: &crate::Device,
        (words, srgb): (u128, [u128; RENDER_STAGES]),
    ) -> Result<RenderPipelineState, Error> {
        let numbered = (&self.inner.compiled.numbered, &self.inner.numbered.ids);
        let arrays = self.inner.compiled.draws.arrays;
        let descriptor = &self.inner.descriptor;
        let sampler_ids = |samplers: &[NumberedSampler]| match samplers == numbered.0.as_slice() {
            true => Ok(numbered.1.clone()),
            false => Err(draw_input(DrawInputCause::ConstexprSampler)),
        };
        match &self.inner.mesh {
            Some((mesh, shape)) => device.mesh_render_pipeline_state(
                mesh,
                shape.clone(),
                (arrays, words, srgb),
                sampler_ids,
            ),
            None => {
                device.render_pipeline_state(descriptor, (arrays, words, srgb, true), sampler_ids)
            }
        }
    }

    /// No Metal counterpart: makes the state's main `VkPipeline`s on the calling thread, through
    /// the device's pipeline cache, once the state's creation has answered. Metal compiles a
    /// render state when the state is made. Here the creation does everything up to the driver's
    /// create (the lowerings, every refusal and Metal's own errors, the shader modules and the
    /// samplers' numbering) and answers, and this call runs the driver's create, so a consumer
    /// can answer the program before the driver's compile ends and let that compile overlap the
    /// program's own work. The runtime starts no thread for it: the consumer calls it on a thread
    /// of its own after it has answered.
    ///
    /// The main pipelines are the triangle class's (a post-tessellation vertex function's patch
    /// class's, its only class) and, where the descriptor's `inputPrimitiveTopology` names the
    /// line or the point class, that class's, each at the default depth clip and fill modes. Each
    /// is made where it is neither made nor being made, so a second call makes nothing. A draw
    /// that needs one first waits for the make in flight, or makes it itself where none is: a
    /// first-use wait
    /// ([`Metrics::first_use_unfinished_waits`](crate::Metrics::first_use_unfinished_waits)),
    /// after which it records what it records with the pipeline made here. So a state this is
    /// never called for draws as one it was called for, its first draw making the pipeline.
    ///
    /// Counted as [`Metrics::finished_pipelines`](crate::Metrics::finished_pipelines), with their
    /// time.
    ///
    /// Err: [`Error::Vulkan`] where a driver's create failed, which Metal would have answered at
    /// the creation (Vulkan lets it fail for exhausted host or device memory, or with
    /// `VK_ERROR_UNKNOWN` or `VK_ERROR_VALIDATION_FAILED`), counted in
    /// [`Metrics::failed_finishes`](crate::Metrics::failed_finishes), the other main pipeline
    /// still made: the failed one is not kept, the first draw that needs it makes it again, and
    /// that draw answers the driver's error where that make fails too.
    pub fn finish_pipeline(&self) -> Result<(), Error> {
        self.inner.compiled.finish()
    }

    /// No Metal counterpart: the translator's notes of where this pipeline's answers may differ
    /// from Metal's, of its modules ([`PrecisionNote`]), and
    /// [`PrecisionNote::SwizzledOpaqueBlackBorder`] where a function samples through a constexpr
    /// sampler whose address mode reads an opaque-black border (decided by the sampler's own
    /// constants, as [`SamplerState::precision_note`](crate::SamplerState::precision_note) is by
    /// its descriptor); [`PrecisionNote::DevicePackConversion`] where a function the state lowers
    /// from its AIR writes a texture slot it does not read: an 8-bit sRGB texture bound there is
    /// written through the state's sRGB variant, which encodes by the device's conversion. The
    /// note is fixed at creation, from its functions' slots, and never decided at a draw. Empty
    /// where they match. A draw's lines carry their own note
    /// ([`RenderCommandEncoder::LINE_NOTE`](crate::RenderCommandEncoder::LINE_NOTE)).
    pub fn precision_notes(&self) -> Vec<PrecisionNote> {
        let compiled = &self.inner.compiled;
        let mut notes = compiled.notes.clone();
        let draws = &compiled.draws;
        let lowered = self.lowered_stages();
        let written = (draws.textures.iter()).any(|&(table, slot, access)| {
            lowered[table] && access.writes() && !draws.storage_reads.contains(&(table, slot))
        });
        if written {
            notes.push(PrecisionNote::DevicePackConversion);
            notes.sort_unstable();
            notes.dedup();
        }
        notes
    }

    /// No Metal counterpart: the translator's content digest of the state's pipeline
    /// ([`RenderPipeline::content_digest`]). It covers each stage's module (its SPIR-V words and
    /// everything else the translator states of it), the layout, the vertex input, the
    /// fixed-function state, the interface, the runtime dependencies, the requirements and the
    /// variant bits, and no version of either crate: two builds that translate the state's content
    /// to the same pipeline answer one digest, and one SPIR-V word changed answers another. The
    /// states of one content answer one digest; the samplers' numbering, each state's own, is not
    /// in it. Computed once per content, when its translation is made.
    pub fn content_digest(&self) -> Hash256 {
        self.inner.compiled.digest
    }

    /// `allocatedSize` (`MTLAllocation`, which Metal's render pipeline state adopts): the bytes of
    /// the translated SPIR-V of the state's stages, summed, taken as a number when the state's
    /// content is made. It is our code's size, not the driver's compiled binary, which the
    /// runtime does not measure, so it differs from Metal's answer. A content the runtime makes
    /// later for a draw's pass, one that lacks some of the state's colours or fetches a 2D array
    /// attachment, does not count, so the answer never changes once a state is made, and the
    /// states of one content answer one size.
    pub fn allocated_size(&self) -> u64 {
        self.inner.compiled.allocated_size
    }

    /// No Metal counterpart as such: each texture slot `stage`'s function uses
    /// ([`Stage::Vertex`] or [`Stage::Fragment`]; none for another stage), by index, ascending,
    /// with the access a draw of the state marks in its encoder's hazards for the texture bound
    /// there, read from the same interface, as
    /// [`ComputePipelineState::texture_accesses`](crate::ComputePipelineState::texture_accesses)
    /// answers a kernel's: what the function's operations do, not the argument's `access::`
    /// qualifier. Metal's counterpart is reflection's `MTLBinding.access` of a texture binding in
    /// `vertexBindings` or `fragmentBindings`, the declared access; the consumer builds
    /// reflection itself.
    pub fn texture_accesses(&self, stage: Stage) -> Vec<(u32, BindingAccess)> {
        let table = match stage {
            Stage::Vertex => VERTEX,
            Stage::Fragment => FRAGMENT,
            Stage::Object => OBJECT,
            Stage::Mesh => MESH,
            _ => return Vec::new(),
        };
        (self.inner.compiled.draws.textures.iter())
            .filter(|&&(at, _, _)| at == table)
            .map(|&(_, slot, access)| (slot, access.binding()))
            .collect()
    }

    /// `imageblockSampleLength`: the bytes of one sample of the state's imageblock, its color
    /// attachments' texels as Metal packs them, each set format's in index order at its
    /// component's alignment, depth and stencil excluded
    /// (`metal2vulkan::metal::format::imageblock_sample_length`, measured on an M3 Max and an M4).
    /// A state whose fragment function reaches an imageblock is not made
    /// ([`Gap::RenderPipeline`] of kind `Imageblock`), so no explicit imageblock adds to it.
    ///
    /// Err: [`Gap::ImageblockLength`] for a color format that has no measured place in Metal's
    /// record (no direct Vulkan format, or no whole-byte component or packed word).
    pub fn imageblock_sample_length(&self) -> Result<u32, Error> {
        (self.inner.compiled.imageblock_sample).ok_or(Error::Unsupported(Gap::ImageblockLength))
    }

    /// `imageblockMemoryLengthForDimensions:`: the sample length
    /// ([`RenderPipelineState::imageblock_sample_length`]) times the dimensions' width and height
    /// and the state's raster sample count, the depth ignored, none rounded (measured on an M3 Max
    /// and an M4).
    ///
    /// Err: as [`RenderPipelineState::imageblock_sample_length`].
    pub fn imageblock_memory_length_for_dimensions(
        &self,
        dimensions: [u32; 3],
    ) -> Result<u64, Error> {
        let [width, height, _] = dimensions.map(u64::from);
        let samples = u64::from(self.inner.compiled.samples);
        let sample = u64::from(self.imageblock_sample_length()?);
        Ok(sample
            .saturating_mul(width)
            .saturating_mul(height)
            .saturating_mul(samples))
    }

    /// `supportIndirectCommandBuffers`: the descriptor's. A state made with it pulls every vertex
    /// attribute its vertex function reads, and its vertex function tests its command against an
    /// execution's range, which a direct draw pushes as every command
    /// ([`RenderCommandEncoder::execute_commands_in_buffer`](crate::RenderCommandEncoder::execute_commands_in_buffer)).
    pub fn support_indirect_command_buffers(&self) -> bool {
        self.inner.compiled.indirect
    }

    /// Whether two handles are one state.
    pub(crate) fn is(&self, other: &RenderPipelineState) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Whether `core` is the device this state was made on.
    pub(crate) fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.inner.compiled.core, core)
    }
}

impl Drop for RenderInner {
    fn drop(&mut self) {
        self.numbered.release(&self.compiled.core);
    }
}

impl Drop for RenderCompiled {
    fn drop(&mut self) {
        // No state holds it, so no command buffer that used it is left: each kept its state until
        // it retired.
        self.core.counters.fall(Gauge::RenderContents);
        // Only what was made: a main pipeline no call or draw made, or whose make failed, is none.
        for pipeline in self.cells.made() {
            (self.core.reaper).give(Job::Free(Free::Pipeline(pipeline)));
        }
        release(&self.core, &self.stages);
        if let Some(twin) = &mut self.words {
            for pipeline in twin.cells.made() {
                self.core.counters.fall(Gauge::WordPipelines);
                (self.core.reaper).give(Job::Free(Free::Pipeline(pipeline)));
            }
            release(&self.core, &twin.stages);
        }
    }
}

impl crate::kept::Uncount for RenderPipelineState {
    unsafe fn uncounted(&self) -> std::mem::ManuallyDrop<RenderPipelineState> {
        // SAFETY: the caller keeps the state alive past the copy's last use.
        let inner = unsafe { crate::kept::Uncount::uncounted(&self.inner) };
        std::mem::ManuallyDrop::new(RenderPipelineState {
            inner: std::mem::ManuallyDrop::into_inner(inner),
        })
    }
}

impl crate::kept::Handle for RenderPipelineState {
    /// The state itself: it holds no handle of the device.
    type Kept = RenderPipelineState;

    fn object(&self) -> &RenderPipelineState {
        self
    }

    fn address_of(object: &RenderPipelineState) -> usize {
        Arc::as_ptr(&object.inner) as *const () as usize
    }
}

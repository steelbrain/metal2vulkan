//! `LoweringInputs`: the public, canonical projection of a function's lowering inputs.
//!
//! These are the only per-function inputs besides the function, its constant values, and the
//! profile: the vertex-fetch projection, storage-image choices, whether a kernel's simdgroups are
//! emulated for dispatches with a partial simdgroup, whether a vertex function's `Layer` output is
//! dropped for a pass of one layer, a kernel's stage-input descriptor, the read-only slots Profile
//! F's per-stage storage-buffer fallback keeps as storage views, a fragment function's
//! signed-integer color attachments, the texture slots bound in an sRGB format whose raw codes the
//! function reads, the texture slots and
//! handles that may hold a 4:2:2 texture, and how a fragment
//! function's color outputs reach attachments whose formats convert them. Local size is never one.
//! Every field is part of the `FunctionCompileKey`.

use std::collections::{BTreeMap, BTreeSet};

use crate::metal;
use crate::metal::resource_word::TextureWord;
use crate::metal::sampler::SamplerWord;
use crate::pipeline::descriptor::{
    StageInputDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
};
use crate::pipeline::sym::{SampledType, SlotRef, VaryingKey};
use crate::vk;

/// The state a function's `BGR10_XR_sRGB` textures at slots are sampled under, which picks the filter
/// of their decoded texels it holds (`LoweringInputs::xr_srgb_state`). The default says nothing of
/// it, and holds of every state: the function then holds the filter of any.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct XrSrgbState {
    /// Every such texture reads a channel in each color lane and 1 in alpha, as one of no swizzle
    /// does.
    pub channels: bool,
    /// Every such texture holds one mip level.
    pub one_level: bool,
    /// What the samplers bound at the function's sampler slots have in common.
    pub samplers: XrSrgbSamplers,
}

/// What the samplers at a function's sampler slots have in common ([`XrSrgbState`]). A constexpr
/// sampler is not among them: the function states it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum XrSrgbSamplers {
    /// Nothing is said of them.
    #[default]
    Any,
    /// Each that filters is isotropic, minifies and magnifies linearly, addresses the plane by no
    /// border, and has no mip filter where a texture holds more than one level; and every texture
    /// reads its channels ([`XrSrgbState::channels`]).
    Common,
    /// None filters: each filter of each is nearest, or it is anisotropic, whose sample keeps the
    /// device's filter (`PrecisionNote::SrgbTexelDecode`).
    Unfiltered,
}

impl XrSrgbState {
    /// The state of `textures`, each the word of its resource ID and its mip levels: every texture
    /// of the format bound at a slot of the function; and of `samplers`, the word of the resource
    /// ID of every sampler bound at a sampler slot of it (0 for none bound).
    pub fn of(
        textures: impl IntoIterator<Item = (TextureWord, u32)>,
        samplers: impl IntoIterator<Item = SamplerWord>,
    ) -> XrSrgbState {
        use crate::lower::sampler::xr_srgb::{common_word, decodes};
        let (mut channels, mut one_level) = (true, true);
        for (TextureWord(word), levels) in textures {
            channels &= crate::lower::texture::extended_unorm::reads_channels(word);
            one_level &= levels == 1;
        }
        let mut state = XrSrgbSamplers::Unfiltered;
        for SamplerWord(word) in samplers {
            if decodes(word) {
                state = match channels && common_word(word, one_level) {
                    true => state.min(XrSrgbSamplers::Common),
                    false => XrSrgbSamplers::Any,
                };
            }
        }
        XrSrgbState {
            channels,
            one_level,
            samplers: state,
        }
    }
}

/// Per-function lowering inputs, public projection.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LoweringInputs {
    /// How each vertex attribute is fetched; `None` for non-vertex functions.
    pub vertex_fetch: Option<VertexFetchProjection>,
    /// The representation chosen for each storage texture slot whose format is a variant. A slot
    /// whose choice converts (a class other than `Identity`, `StorageImageChoice::x_channel`) or
    /// views another format (`StorageImageChoice::alias`), and a storage slot of `extended_range`,
    /// holds the bound texture through a view of the texture's storage alias, which it reads from
    /// the run of set 1's storage array its `PushField::TextureLevelBase` names, whatever its
    /// levels, and never at the element the texture's resource ID holds: the runtime places that
    /// view in the run alone (an 8-bit sRGB texture's UNORM twin, `RGB9E5Float`'s `R32_UINT`,
    /// `BGRA8Unorm`'s `R8G8B8A8_UNORM` where the device does not store the format).
    #[cfg_attr(feature = "serde", serde(with = "crate::pipeline::serde_pairs"))]
    pub storage_images: BTreeMap<SlotRef, StorageImageChoice>,
    /// A kernel's simdgroups run in the emulated tier whatever tier the profile's subgroups give
    /// them (`VariantKey::emulated_simdgroups`): the variant a dispatch with a partial simdgroup
    /// runs on. A kernel compiled under it depends on `RuntimeFact::EmulatedSimdgroups`. Only a
    /// kernel has simdgroups this emulates; a vertex or fragment function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub emulated_simdgroups: bool,
    /// A kernel's stage-input descriptor (`MTLComputePipelineDescriptor.stageInputDescriptor`): how
    /// each `[[stage_in]]` attribute is fetched from its buffer. A kernel reading a stage-in
    /// attribute needs it (`NeedsInput(StageInputDescriptor)` without it);
    /// `Device::compile_compute_pipeline` compiles a `Function` kernel under the pipeline's, and
    /// a kernel compiled on its own for such a pipeline compiles under the same descriptor. The
    /// key takes it canonicalized ([`StageInputDescriptor::canonical`]); any other function
    /// compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub stage_input: Option<StageInputDescriptor>,
    /// The color attachments a fragment function writes that its render pipeline gives a
    /// signed-integer pixel format (`MTLRenderPipelineColorAttachmentDescriptor.pixelFormat`). A
    /// 32-bit integer color output to one is declared `int`, because Vulkan writes a signed-integer
    /// attachment only from a signed output; every other integer output is declared `uint`. Under
    /// the identity domains it also holds the signed-integer attachments the function reads
    /// (`[[color(n)]]`), whose integer
    /// read fetches the attachment's own view through an `int` image (`PushField::FetchedColor`).
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage, and a fragment
    /// compiled on its own for such a pipeline compiles under the same set; any other function
    /// compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub signed_color_attachments: BTreeSet<u32>,
    /// A tile function's color attachments, the pixel format of each by color index
    /// (`MTLTileRenderPipelineDescriptor.colorAttachments[n].pixelFormat`). `Some` compiles a
    /// kernel as a tile function, whose implicit imageblock holds those attachments' pixels;
    /// `Device::compile_tile_pipeline` sets it, and a tile function compiled on its own for such a
    /// pipeline compiles under the same map. `None` for every other function: a kernel that reaches
    /// the implicit imageblock then is `NeedsInput(TileAttachments)`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub tile_attachments: Option<BTreeMap<u32, metal::PixelFormat>>,
    /// The fragment function's render pipeline rasterizes more than one sample (`rasterSampleCount`
    /// above 1 with rasterization on). Metal reads `[[position]]` and center-sampled varyings at
    /// the pixel center in every invocation, so under it a fragment function reads `[[position]]`'s
    /// x and y as `floor(FragCoord.xy) + 0.5`, and each center-sampled varying through
    /// `InterpolateAtOffset` at offset 0 on a device with interpolation functions whose offset
    /// reads from the center (`VkProperty::InterpolateAtOffsetCentered`): the pixel center whatever
    /// samples its invocation shades (`StageIo::{multisampled, varyings_at_pixel}`). A function
    /// that reads its color attachments reads each one's multisampled image at its `SampleId`,
    /// running once per covered sample, as
    /// Metal does. `Device::compile_render_pipeline` sets it for a `Function` fragment stage, and a
    /// fragment compiled on its own for such a pipeline compiles under it: link refuses one
    /// compiled without it whose sample-rate invocations would read either elsewhere, or that reads
    /// its color attachments, as `NeedsInput(Multisampled)`, and one compiled under it that reads
    /// its color attachments into a pipeline of one sample likewise. Any other function compiles as
    /// without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub multisampled: bool,
    /// The fragment function's render pipeline has a vertex function that writes
    /// `[[viewport_array_index]]`. That function stores `ViewportIndex` as 0 for an index at or
    /// past the draw's viewport count, where Metal draws through viewport 0 and its fragment
    /// function still reads the index as written, so it also writes the index to a flat varying
    /// (`IoRole::ViewportIndex`). Under this field a fragment function reads its
    /// `[[viewport_array_index]]` from that varying; without it, from `ViewportIndex` (0 when no
    /// stage writes the index; a constant 0 on a device that cannot declare it,
    /// `StageIo::zero_indices`). `Device::compile_render_pipeline` sets it for a `Function`
    /// fragment stage that reads `[[viewport_array_index]]` under such a vertex function, and a
    /// fragment compiled on its own for such a pipeline compiles under it: link refuses a
    /// fragment function compiled for the other kind of vertex function as
    /// `NeedsInput(ViewportIndex)`. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub viewport_index_varying: bool,
    /// A stage's `maxCallStackDepth` when it is not Metal's default, 1 (`None`): it sizes the
    /// call stack of the stage's recursion through visible functions. A pipeline compiles each
    /// `Function` stage under its own: a compute kernel under
    /// `ComputePipelineDescriptor::max_call_stack_depth`, a tile function under
    /// `TileRenderPipelineDescriptor::max_call_stack_depth`, and a render pipeline's vertex and
    /// fragment functions under `RenderPipelineDescriptor::max_vertex_call_stack_depth` and
    /// `max_fragment_call_stack_depth`. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub max_call_stack_depth: Option<u32>,
    /// The kernel is the kernel of a compute pipeline of OpenCL mode
    /// (`ComputePipelineDescriptor::open_cl_mode_enabled`): it takes Metal's three hidden buffers
    /// at indices 0 to 2, each of its arguments bound at a buffer index sits 3 past its own, and
    /// OpenCL C's work-item functions read the dispatch's values (`air::canon::opencl`).
    /// `Device::compile_compute_pipeline` compiles a `Function` kernel under the pipeline's, and a
    /// kernel compiled on its own for such a pipeline compiles under it too: the pipeline refuses
    /// a kernel compiled under the other mode (`InvalidDescriptor(OpenClMode)`). Any other
    /// function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub open_cl_mode: bool,
    /// The kernel runs its dispatch's grid flat (`VariantKey::flat_grid`): the dispatch is any
    /// number of threadgroups of the variant's local size, whose invocations count the grid's
    /// threads in order (`x` fastest) from the `threads_per_grid` of the 32-byte region record at
    /// `PushField::ReplayRegionAddress`, each taking the thread position it counts to and returning
    /// early past the grid's last thread. So one variant runs every grid and threadgroup size of
    /// its pipeline, which only a kernel that does not observe its threadgroup partition
    /// (`KernelFacts::partition_oblivious`) allows: it reads no dispatch builtin but
    /// `thread_position_in_grid` and `threads_per_grid`. Any other function is
    /// `Unsupported{GpuEncodedIndirectCommands, NotRepresentable}` under it, but a kernel that
    /// observes its partition through its simdgroups alone under
    /// [`call_threadgroups`](Self::call_threadgroups). The kernel binds as any other, and a
    /// preprocess writes the record beside its dispatch's group counts. The identity domains refuse it
    /// (`Unsupported{IdentityDomains}`). It needs device addresses, and refuses a
    /// stage-input region, a tile function and `emulated_simdgroups`
    /// (`Unsupported{GpuEncodedIndirectCommands, NotImplemented}`). Its tangled instructions take
    /// the profile's reconvergence mode even where the plain module's are reached together, as
    /// a partial-threadgroups variant's do ([`partial_threadgroups`](Self::partial_threadgroups)):
    /// its invocations past the grid return before the body, and SPIR-V reconverges only over
    /// all invocations, those that returned included (SPIR-V 1.6 section 2.2.5, "Dynamic
    /// Instance"); so on a device without maximal reconvergence it records
    /// `Reconvergence::ImplementationDefined` and `PrecisionNote::DeviceReconvergence`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub flat_grid: bool,
    /// With [`flat_grid`](Self::flat_grid), the dispatch's threadgroups are the call's
    /// (`VariantKey::call_threadgroups`): the grid is one row along `x`, in threadgroups of the
    /// variant's local size, one row along `x` too, so workgroup `w`, counted `x` fastest, is
    /// Metal's threadgroup `w`, and its invocations count its threads in the order of its
    /// simdgroups' lanes (`lin`, the flattened tiers' subgroups). A kernel that observes its
    /// partition through its simdgroups alone (`KernelFacts::partition_simdgroups`) then computes
    /// what Metal's dispatch computes, and may read `thread_index_in_simdgroup`,
    /// `thread_index_in_quadgroup` and `threads_per_simdgroup` besides the grid's builtins. The
    /// invocations past the grid's last thread return before the body, so its simdgroup
    /// operations and barriers run on the live lanes of the last simdgroup, Metal's partial one;
    /// a module that would hold a workgroup barrier (a simdgroup barrier or fence emitted at
    /// workgroup scope, in a tier whose subgroup is not the simdgroup) is
    /// `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`, and so is the input without
    /// `flat_grid`. The caller states the dispatch's shape: nothing in
    /// the module checks it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub call_threadgroups: bool,
    /// The fragment function's render pipeline has a vertex function that writes
    /// `[[render_target_array_index]]`. That function stores `Layer` as 0 for an index at or past
    /// the render pass's `renderTargetArrayLength`, where Metal renders the pass's first layer, and
    /// its variant for a pass of one layer writes no `Layer`, while Metal's fragment function reads
    /// the index as written in both; so in every variant it also writes the index to a flat varying
    /// (`IoRole::RenderTargetArrayIndex`). Under this field a fragment function reads its
    /// `[[render_target_array_index]]` from that varying; without it, from `Layer` (0 when no stage
    /// writes the index; a constant 0 on a device that cannot declare it,
    /// `StageIo::zero_indices`). `Device::compile_render_pipeline` sets it for a `Function`
    /// fragment stage that reads `[[render_target_array_index]]` under such a vertex function,
    /// and a fragment compiled on its own for such a pipeline compiles under it: link refuses a
    /// fragment function compiled for the other kind of vertex function as
    /// `NeedsInput(RenderTargetArrayIndex)`. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub render_target_array_index_varying: bool,
    /// The function's render pipeline carries Metal's `[[primitive_id]]` from its vertex function
    /// to its fragment function through a flat `uint` varying (`IoRole::PrimitiveId`), which a
    /// fragment function reads as its `[[primitive_id]]`: on a device that cannot declare a
    /// fragment `PrimitiveId` (neither `geometryShader` nor `tessellationShader`), and behind a
    /// post-tessellation vertex function on every device.
    ///
    /// Under this field a vertex function writes the varying. A plain one writes it at each
    /// return: `(VertexIndex - first) / n` in wrapping `u32` arithmetic, `first` the draw's first
    /// vertex (Vulkan's base vertex of a draw without indices, read as `[[base_vertex]]` is) and
    /// `n` its vertices per primitive, `PushField::VerticesPerPrimitive` (3 for a triangle list,
    /// 2 for a line list, 1 for a strip or points). A primitive's flat inputs read its provoking
    /// vertex, its first in a pipeline of Vulkan's default provoking vertex, at stream position
    /// `n · i` of a list's primitive `i` and `i` of a strip's, so every fragment reads its
    /// primitive's index in its instance, Metal's
    /// `[[primitive_id]]` (Metal probes on the M3 Max, macOS 27.0.1). A post-tessellation vertex
    /// function writes the patch's position in its draw there (`lower::tessellation`), patch
    /// start included, in every instance, with or without a patch index buffer, where Vulkan's
    /// `PrimitiveId` counts the draw's patches from 0 in each instance.
    ///
    /// A fragment function reads `[[primitive_id]]` from the varying under this field, as it does
    /// without it on a device that cannot declare a fragment `PrimitiveId`.
    /// `Device::compile_render_pipeline` sets it for a `Function` vertex stage whose pipeline's
    /// fragment function reads `[[primitive_id]]`, on a device that cannot declare it and for a
    /// post-tessellation vertex function. Link refuses a vertex function compiled without it
    /// behind a fragment function that reads the varying, and a fragment function that reads
    /// Vulkan's `PrimitiveId` behind a vertex function that writes the varying, as
    /// `NeedsInput(PrimitiveId)`. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub primitive_id_varying: bool,
    /// Under `primitive_id_varying`, the de-indexed form of an indexed draw of this index type
    /// (`VariantKey::primitive_id_indices`): the draw runs `index count` vertices from vertex 0
    /// without indices, so its stream position `p = VertexIndex` is the position the primitive
    /// ID divides, `(VertexIndex - 0) / n`. The vertex reads its raw index at
    /// `PushField::CaptureIndexAddress + p · size` and runs `raw + base vertex` from
    /// `PushField::CaptureLayout` `[0, index count, base instance, base vertex]`: `[[vertex_id]]`,
    /// `[[base_vertex]]` and every per-vertex attribute, all pulled, read that vertex. Refused
    /// `NotImplemented(PrimitiveId)`: a vertex function that writes device memory, which would run
    /// once per index rather than once per vertex Metal shades, and a hand-built projection
    /// that fetches an attribute in fixed function; on a device without device addresses it
    /// needs them. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub primitive_id_indices: Option<crate::metal::IndexType>,
    /// The draw lists Metal's private quads or quad strip as two triangles a quad, the quad's
    /// triangles adjacent (`VariantKey::quad_primitive_ids`): a fragment function's
    /// `[[primitive_id]]` read from Vulkan's `PrimitiveId` is that value shifted right by one, the
    /// quad's, as Metal counts one primitive a quad. The function's pipeline states it
    /// (`RuntimeFact::QuadPrimitiveIds`). Any other function, and one that reads the primitive
    /// ID's varying (`primitive_id_varying`), compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub quad_primitive_ids: bool,
    /// The draw is the list a consumer writes for one of Metal's private primitive types (a line
    /// loop, a triangle fan, quads, a quad strip), drawn without indices in the pulled list form
    /// (`VariantKey::private_list`): `list length` vertices from vertex `first`, Vulkan's first
    /// vertex (read as the primitive ID's `first` is: the `BaseVertex` builtin with
    /// `shaderDrawParameters`, lane 0 of `PushField::BaseVertexInstance` without). The vertex at
    /// `VertexIndex` reads its raw index, a `u32`, at `PushField::CaptureIndexAddress +
    /// 4 · VertexIndex`, and Metal's base vertex at `PushField::CaptureIndexAddress + 4 · (first -
    /// 1)`, the word before the list's first; it runs `raw + base vertex` (wrapping as `u32`s),
    /// which `[[vertex_id]]` and every per-vertex attribute, all pulled, read, and
    /// `[[base_vertex]]` reads that word. So each list position runs the vertex function once,
    /// as Metal runs it for these types (once per vertex of its list: Metal probes on the M3 Max,
    /// macOS 27.0.1), whatever vertex reuse the device does, and any `u32` vertex start or base
    /// vertex is drawn: a vertex function that writes memory, or the primitive ID's varying
    /// (`primitive_id_varying`, its `(VertexIndex - first) / n` the list primitive's), runs as
    /// Metal's. Refused on a device without device addresses (`Feature::PrivatePrimitives`). The
    /// function's pipeline states it (`RuntimeFact::PrivateList`). Any other function compiles
    /// as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub private_list: bool,
    /// The function's render pipeline state is made for indirect command buffers
    /// (`supportIndirectCommandBuffers`): a vertex function reads the execution range at
    /// `PushField::IndirectRange` and its command, `PushField::IndirectSequence` plus
    /// `PushField::IndirectBase`, in its first block, and an invocation of a command outside the
    /// range (`command - location >= length`, in `u32`) stores its `[[position]]` as `(2, 2, 2,
    /// 1)`, outside every clip volume, and returns before the body, so its command draws nothing
    /// and writes no memory. A direct draw of the state is pushed a range of every command.
    /// `Device::compile_render_pipeline` sets it for a `Function` vertex stage of a descriptor that
    /// sets the flag, whose vertex function then pulls every attribute it reads. Any other function
    /// compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub indirect_range: bool,
    /// The function finds what an indirect command states in the command's own record
    /// (`VariantKey::indirect_records`, `IndirectDrawLayout`), for a consumer that runs an
    /// execution as multi-draws over the records: the record of command `DrawIndex` plus
    /// `PushField::IndirectBase` past `PushField::IndirectRecords`, as `PushField::IndirectLayout` says. A buffer slot the command
    /// binds itself is at the record's word, any other at its pushed one. A vertex function reads
    /// the index of an indexed command from the index buffer the record names, and its
    /// `[[vertex_id]]`, `[[instance_id]]`, `[[base_vertex]]` and `[[base_instance]]` are the
    /// command's; it stores the command's index for its fragment function
    /// (`IoRole::IndirectCommand`), tests it against the range [`indirect_range`](Self::indirect_range) reads, and pushes no
    /// `PushField::IndirectSequence`. A direct draw is pushed a layout word of 0 and the address of
    /// a record of zeros, and reads its own slots and builtins.
    /// `Device::compile_render_variant` sets it for the vertex function, and for a fragment
    /// function with buffer arguments behind one compiled under it. Needs `shaderDrawParameters`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub indirect_records: bool,
    /// The function's render pipeline draws each vertex amplification as a draw of its own
    /// (`VariantKey::amplification_draws`), where Vulkan multiview cannot draw the encoder's
    /// mappings as Metal renders them. Under it a vertex or fragment function reads its
    /// `[[amplification_id]]` from `PushField::AmplificationId`, which the binder writes before
    /// each of those draws, not from `ViewIndex`. A vertex function adds the amplification's render
    /// target slice offset (`PushField::AmplificationLayerOffset`) to the slice index it writes (0
    /// where it writes none) and stores `Layer` as that sum where it is below the pass's length and
    /// 0 where it is not, only under [`AmplificationDraws::layered`]; it adds the viewport offset
    /// (`PushField::AmplificationViewportOffset`) to its viewport index and stores `ViewportIndex`
    /// as that sum below the draw's viewport count and 0 at or past it, where it writes an index of
    /// its own or under [`AmplificationDraws::viewports`]. On a device without `multiViewport` it
    /// stores no viewport at all. The raw index varyings it writes hold the sums. A fragment
    /// function reads its `[[render_target_array_index]]` and `[[viewport_array_index]]` from those
    /// varyings where its vertex function writes the index (`render_target_array_index_varying`,
    /// `viewport_index_varying`), and otherwise as the offsets themselves, from the push fields.
    /// The vertex function states `RuntimeFact::AmplificationDraws`. Any other function compiles as
    /// without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub amplification_draws: Option<AmplificationDraws>,
    /// How each color attachment the fragment function writes takes each channel of its float
    /// output (red, green, blue, alpha; `None` for a channel the format lacks), where the
    /// attachment's format converts it (a normalized, sRGB or small float format) or blends it in
    /// the shader, as far as that changes the function's words: a half-float channel's rule under
    /// `TextureWriteRoundingMode::NearestEven` ([`ChannelWrite::FloatNearestEven`]), which the
    /// function rounds itself, a 32-bit float shader-blended channel
    /// ([`ChannelWrite::FloatBlend`]), which reads the destination through its ordered input
    /// attachment and computes the blend in the fragment shader, and [`ChannelWrite::Device`] for
    /// every other channel, which the device's conversion stores as the function writes it. So
    /// pipelines that differ only in those other rules compile one fragment function once: a sweep
    /// of blend states over it, and formats whose writes lower to the same words (`BGRA8Unorm` and
    /// `RGBA16Float` at Metal's default rounding). The notes of each pipeline's own conversions
    /// (`PrecisionNote::DeviceColorConversion`, `PrecisionNote::BlendedWriteRounding`,
    /// `PrecisionNote::DeviceNanEncoding`) are its linked fragment stage's, which link derives from
    /// Metal's rules for its attachments, not the function's.
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage from the
    /// pipeline's color attachments, blend states and alpha-to-coverage, and a fragment compiled
    /// on its own for such a pipeline compiles under the same map: link refuses one compiled under
    /// another as `NeedsInput(ColorWrites)`. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub color_writes: BTreeMap<u32, [Option<ChannelWrite>; 4]>,
    /// The varyings the fragment function's mesh render pipeline's mesh function writes per
    /// primitive: its primitive data (`IoRole::PrimitiveVarying`) and its raw render target slice
    /// and viewport indices (`IoRole::RenderTargetArrayIndex`, `IoRole::ViewportIndex`). A
    /// fragment function reads an input of such a key per primitive (`PerPrimitiveEXT`, flat,
    /// whatever interpolation it states: the value is the primitive's), and lists it among
    /// `StageIo::primitive_inputs`. `Device::compile_mesh_pipeline` sets it for a `Function`
    /// fragment stage from the pipeline's mesh function, and a fragment compiled on its own for
    /// such a pipeline compiles under the same keys: link refuses one compiled for another
    /// pipeline as `NeedsInput(PrimitiveVaryings)`. Empty for a render pipeline's fragment
    /// function and for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub primitive_varyings: BTreeSet<VaryingKey>,
    /// The fragment function's stage inputs (their user varying keys) that its render pipeline's
    /// vertex function writes no output of and that Metal's linking drops: no instruction the
    /// linking keeps reads them, with every rule it keeps beyond Metal on, and their values,
    /// followed forward, reach no kept output, effect, branch condition or memory
    /// (`reflection`'s module `linked`). Metal makes such a pipeline; Vulkan requires every
    /// fragment input the vertex stage declares as an output, so the function declares no input for
    /// them and reads each as zero, which reaches nothing kept. `Device::compile_render_pipeline`
    /// sets it for a `Function` fragment stage from the pipeline's vertex function and color
    /// attachments; empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub absent_varyings: BTreeSet<VaryingKey>,
    /// The kernel runs a threadgroup dispatch whose group counts are GPU data
    /// (`dispatchThreadgroupsWithIndirectBuffer:`) as one Vulkan dispatch within the device's
    /// group-count limits, whatever the counts (`VariantKey::folded_groups`): Vulkan workgroup
    /// `(wx, wy, wz)` of a dispatch of `(nx, ny, nz)` workgroups is Metal's threadgroup number `(wz
    /// · ny + wy) · nx + wx`, counted over Metal's group counts `x` fastest, in 64 bits. The group
    /// counts are `threads_per_grid / threads_per_threadgroup` of the 32-byte region record at
    /// `PushField::ReplayRegionAddress` (the `DispatchRegion` value: base 0, the packed threadgroup
    /// size, and `threads_per_grid`), which a preprocess writes beside the dispatch's group counts,
    /// and every grid builtin reads its region from that record (`MultiRegion` 1). A workgroup past
    /// Metal's last threadgroup returns before the body, as a whole. So a kernel that observes its
    /// threadgroup partition runs any group counts on one variant of the call's threadgroup size.
    /// It needs device addresses, and refuses a stage-input region, a tile function and
    /// `flat_grid` (`Unsupported{GpuEncodedIndirectCommands, NotImplemented}`). An object
    /// function is folded whatever this says, its one grid form: it reads its draw's group counts
    /// at its `PushField::GroupCountsAddress` and the rest of its region from its own
    /// `PushField::DispatchRegion`, and its draws run its grid in pieces within the task stage's
    /// limits. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub folded_groups: bool,
    /// The kernel runs a `dispatchThreads` grid that is not a whole number of threadgroups in the
    /// threadgroups its threads fill, rounded up, each at the call's threadgroup size `L`
    /// (`VariantKey::partial_threadgroups`; `lower::dispatch`'s partial threadgroups): where its
    /// `DispatchRegion` carries `lower::dispatch::NONUNIFORM`, the last threadgroup along an axis
    /// answers Metal's partial threadgroup, `min(L, threads_per_grid − position · L)` threads per
    /// axis, as `threads_per_threadgroup`, in its simdgroup and quadgroup counts and in its
    /// threads' positions, and its invocations past them run none of the body (they return before
    /// it, or, in a body that holds a workgroup barrier, walk it predicated to each barrier), so
    /// its simdgroup operations run on the live lanes, Metal's partial simdgroup. Every lane read
    /// ballots its live lanes (`simd::partly_live`). On emulated simdgroups (the input
    /// `emulated_simdgroups`, or the profile's tier) the
    /// invocations past Metal's threads walk to each exchange too, and the exchanges take Metal's
    /// threads as the threadgroup's (`simd::workgroup`). An imageblock slice write every
    /// invocation shares (`texture::cooperative`) is written by Metal's threads, among them, every
    /// cell of the slice: a cell no thread of Metal's stored holds zero, as the threadgroup's
    /// memory starts, which is what the M3 Max recorded for Metal's partial threadgroup (probe
    /// `imageblock_slice_past_the_grid`). It declares `MultiRegion` and reads the
    /// region whatever builtins it reads, and states `RuntimeFact::PartialThreadgroups`. A tile
    /// function, compute derivatives,
    /// `flat_grid` and `folded_groups` are `Unsupported{PartialThreadgroups,
    /// NotImplemented}`, and a body whose uniform barriers' vote word its workgroup memory cannot
    /// hold is `Unsupported{PartialThreadgroups}` needing the `Limit` of
    /// `maxComputeSharedMemorySize` the word passes, each naming its cause
    /// (`PartialThreadgroupsCause`). Any other function compiles as without it,
    /// but for its reconvergence: its tangled instructions take the profile's mode even where
    /// the plain module's are reached together, since its invocations past the grid return before
    /// the body and SPIR-V reconverges only over all invocations, those that returned included
    /// (SPIR-V 1.6 section 2.2.5, "Dynamic Instance"); so on a device without maximal
    /// reconvergence it records `Reconvergence::ImplementationDefined` and
    /// `PrecisionNote::DeviceReconvergence` where the plain module may record `Guaranteed` and
    /// none.
    #[cfg_attr(feature = "serde", serde(default))]
    pub partial_threadgroups: bool,
    /// Texture slots bound in one of Apple's extended-range formats
    /// (`VariantKey::extended_range`): each such slot is declared as an image of the format's raw
    /// unsigned texels (`metal::format::ExtendedRange::raw_format`), whose reads decode Metal's
    /// values and whose writes encode them. The identity arrays also hold the sampled
    /// unsigned image of a single-level 2D `R10Unorm_X6` or `RG10Unorm_X12` slot.
    /// A runtime sampler reads level zero of such a plane for every mip filter.
    #[cfg_attr(
        feature = "serde",
        serde(default, with = "crate::pipeline::serde_pairs")
    )]
    pub extended_range: BTreeMap<SlotRef, metal::format::ExtendedRange>,
    /// The color attachments the fragment function's render pipeline gives one of Apple's
    /// extended-range formats, by color index ([`ExtendedRangeColor`]): each such attachment
    /// holds the format's raw texels (`metal::format::ExtendedRange::raw_format`), so the
    /// function writes it through an output variable of the raw format's unsigned components and
    /// stores the texel Metal stores for its `float` or `half` output (a `float` rounded to `half`
    /// first, nearest even, then encoded as a kernel write encodes it). A dual-source second
    /// output to such an attachment is `NotImplemented(Format)`. `Device::compile_render_pipeline`
    /// sets it for a `Function` fragment stage from the pipeline's color attachments, and a
    /// fragment compiled on its own for such a pipeline compiles under the same map: link refuses
    /// one compiled under another as `NeedsInput(ColorWrites)`. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub extended_range_colors: BTreeMap<u32, ExtendedRangeColor>,
    /// The color attachments the fragment function's pipeline gives either `BGR10_XR` format or
    /// `BGRA10_XR`, by color index ([`ExtendedUnormColor`]): each such attachment's image holds
    /// the UNORM codes of the format's bits (`metal::format::FormatEmulation::ExtendedRangeUnorm`),
    /// so the function writes it through a `float` output variable of four components, each
    /// channel the code Metal stores for its `float` or `half` output over the code's maximum
    /// (red and blue exchanged, `BGR10_XR`'s alpha 1). The function corrects the source for
    /// a Vulkan blend of linear codes or computes the blend on decoded values
    /// (`lower::stage_io::extended_unorm_color`). `Device::compile_render_pipeline` sets it for a
    /// `Function` fragment stage from the pipeline's color attachments, and link refuses a
    /// fragment compiled under another map as `NeedsInput(ColorWrites)`. Empty for any other
    /// function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub extended_unorm_colors: BTreeMap<u32, ExtendedUnormColor>,
    /// The color attachments the device renders through a word view
    /// (`metal::format::WordAttachment`), by color index: an attachment the pipeline writes
    /// unblended (or blended with factors one and zero, added), under a write mask of all of the
    /// format's channels or none, and that is not attachment 0 under alpha-to-coverage, of a format
    /// the device samples but does not render (one written under a mask of some of its channels
    /// takes the format's own attachment). The function writes such an attachment
    /// through an output variable of the word's unsigned integer, the word Metal stores for its
    /// `float` or `half` output (`ChannelWrite::HalfUnorm`'s rule per channel); a dual-source
    /// second output there is stored nowhere, as Metal's unblended write reads none, and a color
    /// input of one is `NotImplemented(Format)`. `Device::compile_render_pipeline` sets it for a
    /// `Function` fragment stage from the pipeline's color attachments, and link refuses a fragment
    /// compiled under another map as `NeedsInput(ColorWrites)`. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub word_colors: BTreeMap<u32, metal::format::WordAttachment>,
    /// Color attachments of the pass the fragment function's render pipeline has no pixel
    /// format for, the pass's pixel format of each by color index
    /// (`VariantKey::zeroed_colors`): plain Metal stores zero bytes into each at every sample a
    /// draw covers (Metal probes). The function writes zero to each, through an output variable of
    /// the format's numeric class at that color, at every return; the pipeline compiled under the
    /// key gives each attachment that format, written whole and unblended. What the function
    /// writes to such a color itself is stored nowhere, as plain Metal stores the zero there all
    /// the same (a Metal probe); a function that reads such a color is `NotImplemented`
    /// (unmeasured). Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub zeroed_colors: BTreeMap<u32, metal::PixelFormat>,
    /// Color attachments the fragment function's render pipeline has a pixel format for and the
    /// pass has none, by color index (`VariantKey::dropped_colors`): plain Metal drops what the
    /// function writes there (a Metal probe). The function keeps no output variable at each, its
    /// writes stored nowhere, so the pipeline writes no location without a color attachment of its
    /// subpass. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub dropped_colors: BTreeSet<u32>,
    /// The bytes of each cell of a tile function's explicit imageblock standing alone that its
    /// render pass keeps, fewer than the cell holds (`VariantKey::kept_imageblock_bytes`): plain
    /// Metal keeps the block's words below the pass's imageblock sample length rounded up to 8,
    /// and reads every other word as zero and drops its writes, the dispatch's own included
    /// (Metal probes). The function reads each word of a cell past these bytes as zero and writes
    /// it nowhere, whatever the access (a whole number of words). A function without such an
    /// imageblock is not lowered under it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub kept_imageblock_bytes: Option<u32>,
    /// The fragment function clamps the depth it writes to the draw's depth clamp range itself
    /// (`VariantKey::depth_clamp_range`): it reads the range's `[low, high]` from
    /// `PushField::DepthClampRange` (two `f32`s' bits) and stores its depth output as Metal does in
    /// depth clamp mode through that range, whatever the device's own clamp: a value with the sign
    /// bit set as +0 and one past 1 up to +inf as 1, then clamped to the range, but a negative NaN
    /// as 0 (a Metal probe, an M3 Max and an M4 alike). It states `RuntimeFact::DepthClampRange`.
    /// The variant a draw in depth clamp mode through a range above 0 runs, whose Vulkan depth
    /// clamp holds 0; a function that writes no depth, or any other function, compiles as without
    /// it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub depth_clamp_range: bool,
    /// The fragment function's triangles are drawn with Metal's last vertex first
    /// (`VariantKey::rotated_weights`): a triangle Metal draws as `(a, b, c)` is drawn as
    /// `(c, a, b)`, so that a first-vertex device takes its flat inputs from Metal's provoking
    /// vertex under Apple's `setProvokingVertexMode:` 1. Its `[[barycentric_coord]]` reads take
    /// Metal's weights back from the drawn triangle's first two, `(x, y)`: `y` (Metal's first,
    /// bit for bit), `1 - (x + y)`, and `1 - (y + (1 - (x + y)))`, which are Metal's second and
    /// third but for rounding (Metal probes on the Apple M3 Max, macOS 27.0.1). It states
    /// `RuntimeFact::RotatedWeights`. A function that reads no weights, or any other function,
    /// compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub rotated_weights: bool,
    /// Colors the fragment function's render pipeline has no attachment for, by color index:
    /// plain Metal discards what the function writes there. The function keeps no output variable
    /// at each it writes, its writes stored nowhere, so the pipeline writes no location without a
    /// color attachment (`StageIo::unattached_colors`). `Device::compile_render_pipeline` sets it
    /// for a `Function` fragment stage to the colors it writes without an attachment, but color 0
    /// under alpha to coverage, whose alpha the coverage reads; a fragment compiled on its own for
    /// such a pipeline may compile under the same set, and link refuses one whose stored-nowhere
    /// colors include an attachment of the pipeline, or color 0 under alpha to coverage
    /// (`NeedsInput(ColorWrites)`). Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unattached_colors: BTreeSet<u32>,
    /// The render pipeline's private sample mask, its bits below the pipeline's sample count,
    /// ANDed with its private sample coverage's, by the window pixel's place in its 2x2 quad
    /// (index `(x & 1) | (y & 1) << 1`), which the fragment function applies itself: each return
    /// ANDs the pixel's into the function's `[[sample_mask]]` output, or writes it as that output
    /// where the function writes none (`StageIo::sample_mask`). Metal applies both after the
    /// function runs, so the function still runs for the masked samples and reads the unmasked
    /// coverage, and under `[[early_fragment_tests]]` they keep only the colors.
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage of a pipeline
    /// whose masks drop a sample, where they differ between the places of a quad, or where the
    /// function writes memory, reads `[[sample_mask]]` or declares `[[early_fragment_tests]]`;
    /// the pipeline then has no Vulkan sample mask. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub sample_mask: Option<[u32; 4]>,
    /// The render pipeline's private alpha test (`alphaTestEnabled`, `alphaTestFunction`), which
    /// the fragment function runs itself after its body: each return kills the invocation unless
    /// its color 0's alpha passes the comparison against the encoder's reference
    /// (`PushField::AlphaTestReference`), both as Metal compares them, 8-bit unorm codes
    /// (`StageIo::alpha_test`). `Device::compile_render_pipeline` sets it for a `Function`
    /// fragment stage of a pipeline with the test on, for every function but `Always`, which
    /// tests nothing. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub alpha_test: Option<crate::metal::CompareFunction>,
    /// The render pipeline's private `fragmentDepthCompareClampMask`: a fragment function's depth
    /// comparison through `[[sampler(s)]]` where bit `s` is set, or through a constexpr sampler
    /// where bit 31 is, clamps its reference to `[0, 1]`, a NaN taken as 0, before comparing, as
    /// Metal's does (`StageIo::depth_compares`); one through an argument buffer's sampler is
    /// refused under a mask other than 0. `Device::compile_render_pipeline` sets it for a
    /// `Function` fragment stage. Any other function compiles as with 0.
    #[cfg_attr(feature = "serde", serde(default))]
    pub depth_compare_clamp_mask: u32,
    /// The color attachments the fragment function's render pipeline gives a format held with
    /// its channels rotated (`metal::format::rotated_channels`, `ARGB8Unorm`), by color index:
    /// each such attachment's image holds Metal's alpha, red, green and blue in its red, green,
    /// blue and alpha, so the function writes each `float` or `half` output to it, of either
    /// dual-source index, rotated (`metal::format::to_rotated_image`), after Metal's conversion
    /// of its channels (`color_writes`). An attachment whose image holds Metal's alpha in red
    /// (`metal::format::alpha_in_red`, `A8Unorm` in `R8_UNORM`) is listed too: the rotation's red
    /// is Metal's alpha (and `alpha_in_red_colors` names it). An output of fewer than four lanes
    /// there is
    /// `NotImplemented(Format)`. `Device::compile_render_pipeline` sets it for a `Function`
    /// fragment stage from the pipeline's color attachments, and a fragment compiled on its own for
    /// such a pipeline compiles under the same set: link refuses one compiled under another as
    /// `NeedsInput(ColorWrites)`. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub rotated_colors: BTreeSet<u32>,
    /// The color attachments of `rotated_colors` whose image holds Metal's alpha in red
    /// (`metal::format::alpha_in_red`: `A8Unorm` in `R8_UNORM`), by color index. An output to one
    /// holds Metal's alpha in the image's alpha lane as well as its red (the image keeps only the
    /// red), so alpha to coverage through attachment 0 reads Metal's alpha as Metal's does; a
    /// color input (`[[color(n)]]`) of one reads the image's red as Metal's alpha, `(0, 0, 0, r)`,
    /// as Metal reads an `A8Unorm` attachment (probe `a8`'s uses on an M3 Max under macOS
    /// 27.0.1), through the input attachment.
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage from the
    /// pipeline's color attachments, and link refuses a fragment compiled under another set as
    /// `NeedsInput(ColorWrites)`. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub alpha_in_red_colors: BTreeSet<u32>,
    /// The second output (`[[color(n), index(1)]]`) the fragment function writes for an
    /// attachment of `rotated_colors` whose blend reads a value no channel of the image holds where
    /// Vulkan's factors read it (Metal's source alpha in a color factor), by color index: per
    /// channel of the image, what the output holds there ([`FactorLane`]), which link's blend
    /// reads through Vulkan's `SRC1` factors (`pipeline::rotated_blend`). The function writes it
    /// beside its first output to the attachment, in place of any second output of its own there,
    /// which Metal's blend then does not read; without a first output there it writes neither.
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage from the
    /// pipeline's color attachments, and link refuses a fragment compiled under another map as
    /// `NeedsInput(ColorWrites)`. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub rotated_factors: BTreeMap<u32, [FactorLane; 4]>,
    /// A tile function's pipeline sets `threadgroupSizeMatchesTileSize`
    /// (`MTLTileRenderPipelineDescriptor`). Metal then answers the pass's tile as the function's
    /// threadgroup, whatever threads per tile the dispatch runs: its threads per threadgroup,
    /// simdgroups and quadgroups per threadgroup, and their `dispatch_` forms are the tile's, its
    /// position in the grid is `threadgroup · tile + position in threadgroup`, its threads per grid
    /// the tiles times the tile, and its thread index in the threadgroup `simdgroup · 32 + lane`
    /// (its quadgroups four consecutive of those). Under it a tile function reads those from the
    /// region's nominal threadgroup, which the binder sets to the tile, and states
    /// `RuntimeFact::TileThreadgroup` with `tile_sized`. `Device::compile_tile_pipeline` sets it
    /// from the descriptor, and a tile function compiled on its own for such a pipeline compiles
    /// under it: the pipeline refuses one compiled under the other as
    /// `InvalidDescriptor(TileThreadgroupSize)`. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub threadgroup_size_matches_tile_size: bool,
    /// The attachments of `rotated_colors` whose blend is not exact by construction, by color
    /// index (`pipeline::rotated_blend`): Vulkan's factors store Metal's channels rotated, which a
    /// blend may round one code apart from Metal's (up to 1,767 of 65,536 tie-heavy texels on
    /// Apple's in our probe's sweep), and the function records
    /// `PrecisionNote::RotatedBlendRounding`. An attachment blended under a minimum or a maximum,
    /// or by Vulkan factors that are all `ZERO` or `ONE`, or not blended, is not listed.
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage from the
    /// pipeline's color attachments, and link refuses a fragment compiled under another set as
    /// `NeedsInput(ColorWrites)`. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub rotated_blends: BTreeSet<u32>,
    /// The render pipeline's `textureWriteRoundingMode` (Apple SPI), for a fragment function's
    /// texture writes that Metal's mode 2 stores otherwise than its default (a `float` texel into a
    /// half-float, `RG11B10Float` or `RGB9E5Float` texture, a `half` texel into one of the latter
    /// two). Under `NearestEven` a half-float or `RG11B10Float` channel is the device's
    /// conversion (`PrecisionNote::DeviceColorConversion`), and an `RGB9E5Float` word, which the
    /// module computes, is Metal's mode-2 word. The function records the mode it compiled such
    /// writes under (`StageIo::texture_write_rounding`), and link refuses one compiled under the
    /// other mode as `NeedsInput(ColorWrites)`. `Device::compile_render_pipeline` sets it for a
    /// `Function` fragment stage from the descriptor. Any other function, and a fragment function
    /// that writes no such texel, compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub texture_write_rounding: metal::TextureWriteRoundingMode,
    /// The `float` and `half` varyings the fragment function reads interpolated (`center`,
    /// `centroid` or `sample`, with or without perspective) whose keys its render pipeline's
    /// vertex function writes the same value at every vertex of a primitive
    /// (`StageIo::uniform_outputs`). The function reads each flat, from the provoking vertex, as
    /// Metal's interpolation returns such a value: a zero or subnormal as `+0`, an infinity as the
    /// largest finite value of its sign, and a NaN as `+FLT_MAX`; every other value exactly
    /// (measured on the M3 Max in every qualifier). It lists them among
    /// `StageIo::uniform_inputs`. `Device::compile_render_pipeline` sets it for a `Function`
    /// fragment stage from the pipeline's vertex function, and a fragment compiled on its own for
    /// such a pipeline compiles under the same keys: link refuses one compiled under a key its
    /// pipeline's vertex function does not write so (`NeedsInput(UniformVaryings)`). Empty for
    /// any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub uniform_varyings: BTreeSet<VaryingKey>,
    /// The user varyings a vertex function whose module states
    /// `agx.allow_mismatched_component_counts` as 1 (`StageIo::mismatched_component_counts`)
    /// writes at fewer components than its render pipeline's fragment function reads them, each
    /// with the count the fragment function reads, of the same scalar type: the function declares
    /// each such output at that count, its own lanes first and 0 in every lane past them, and
    /// lists it so among its `StageIo::outputs`, so the two match. Metal makes that pipeline, and
    /// its input reads values past the output's lanes that are no constant (measured on an Apple
    /// M3 Max under macOS 27.0.1): Metal defines none, so the 0 there emulates nothing
    /// (docs/API.md, Accepted differences). `Device::compile_render_pipeline` and
    /// `Device::render_variant_key` set it for a `Function` vertex stage behind a `Function`
    /// fragment stage, from the two specialized entries' types; behind a vertex function compiled
    /// without it, link answers such a pipeline `Unsupported{UnmatchedVarying, NotImplemented}`.
    /// Empty for any other function.
    #[cfg_attr(
        feature = "serde",
        serde(default, with = "crate::pipeline::serde_pairs")
    )]
    pub widened_varyings: BTreeMap<VaryingKey, u8>,
    /// The attributes, by Metal attribute index, that the vertex function fetches in fixed
    /// function from layouts its vertex descriptor steps per instance, which every vertex of one
    /// instance (so of one primitive) reads alike; set only where one of them makes a varying the
    /// function writes the same at every vertex of a primitive (`StageIo::uniform_outputs`).
    /// A pulled attribute's step is in its `VertexFetch::Pulled` already. The function lists
    /// them as `StageIo::instanced_attributes`, and link refuses it behind a descriptor that
    /// steps one of them per vertex (`InvalidDescriptor(VertexAttribute)`, as for another
    /// projection). Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub instanced_attributes: BTreeSet<u32>,
    /// The payload bytes of the object or mesh function's mesh render pipeline: for a mesh
    /// function, its object function's payload arena (`StageInterface::payload`), where it is
    /// larger than the mesh function's own; for an object function, and a mesh function without
    /// one, the descriptor's `payloadMemoryLength`, where it is larger than the function's payload
    /// type. Metal sizes a pipeline's payload by the type the object function declares
    /// (`payloadMemoryLength` 0, the descriptor's default) or by that length, and a mesh function
    /// may read its payload past the type it declares itself, within that; so the function's
    /// payload arena holds these bytes, read as its own (`lower::mesh::payload_extent`, measured on
    /// the M3 Max under macOS 27.0.1). `Device::compile_mesh_pipeline` sets it for a `Function`
    /// object and mesh stage, and a function compiled on its own for such a pipeline compiles
    /// under the same bytes: link refuses a mesh function whose arena is smaller than its object
    /// function's as `NeedsInput(ObjectPayload)`. `None` for a function whose own arena holds the
    /// bytes, and for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub object_payload: Option<u32>,
    /// The function's render pipeline draws a rasterization-rate-mapped pass's regions several
    /// at a time (`VariantKey::region_viewports`): each region one draw of a
    /// `vkCmdDrawMultiEXT` or `vkCmdDrawMultiIndexedEXT`, its viewport and scissor at the draw's
    /// index among the command's. Under it a vertex function stores `ViewportIndex` as its
    /// `DrawIndex`, "the zero-based index of the draw"
    /// within such a command (the specification's `DrawIndex`), which selects "the viewport
    /// transform, scissor rectangle, and exclusive scissor rectangle" (its `ViewportIndex`); the
    /// index is the same at every vertex of a draw, so of a primitive. It needs the device to
    /// store `ViewportIndex` from a vertex function (`shaderOutputViewportIndex`), to read
    /// `DrawIndex` (`shaderDrawParameters`) and to take several viewports (`multiViewport`):
    /// `Unsupported(RasterizationRateMap)` names them otherwise. A
    /// function that writes its own `[[viewport_array_index]]` or
    /// `[[render_target_array_index]]`, one compiled under `amplification_draws`, and a
    /// post-tessellation vertex function, is
    /// `NotImplemented(RasterizationRateMap)` under it: the
    /// runtime draws those region by region. The vertex function states
    /// `RuntimeFact::RegionViewports`. A fragment function compiled under it (behind such a vertex
    /// function, where it reads `[[viewport_array_index]]`) reads 0 there, the index Metal's reads
    /// behind a vertex function that writes none. Any other stage compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub region_viewports: bool,
    /// The vertex function folds the draw's viewport depth range into its position
    /// (`VariantKey::depth_range_fold`): the variant a draw that reads the depth (into a depth
    /// attachment, or of a fragment function that reads `[[position]]`'s z or w) runs through a
    /// viewport depth range past `[0, 1]`, which Metal takes and Vulkan does not. Under it the
    /// function stores its position's z as `znear * w + (zfar - znear) * z`, `[znear,
    /// zfar - znear]` read from `PushField::DepthRangeFold`, and stores `z` and `w - z`, of the z
    /// it returned, as two clip distances after its own: the consumer draws it with the
    /// viewport's depths `[0, 1]` and depth clamping enabled, so Metal's clip volume
    /// `0 <= z <= w` clips it, a fragment function reads Metal's `[[position]].z`, and the depth
    /// stored and tested is that clamped to `[0, 1]`, as Metal's (an Apple M3 Max). It states
    /// `RuntimeFact::DepthRangeFold`. The two clip distances count against `maxClipDistances`
    /// and `maxCombinedClipAndCullDistances` with the function's own (`Unsupported` with
    /// `Feature::ClipDistance` past them). It reads one range: a consumer runs a function that
    /// writes `[[viewport_array_index]]` under it only where every viewport set has that range.
    /// A function that stores no position compiles as without it; so does any other stage.
    #[cfg_attr(feature = "serde", serde(default))]
    pub depth_range_fold: bool,
    /// The vertex function folds the map of the draw's viewport into its position
    /// (`VariantKey::viewport_fold`): the variant a draw runs through a viewport Metal takes and
    /// Vulkan does not, of a negative width or an extent past every target. Under it the function
    /// stores its position's x and y as `sx * x + tx * w` and `sy * y + ty * w`, `[sx, tx, sy,
    /// ty]` read from `PushField::ViewportFold`, and its z and w as it returned them: the consumer
    /// draws it through a viewport Vulkan takes, with the scale and offset that carry clip space
    /// from the one to the other. It states `RuntimeFact::ViewportFold`. It reads one map, as
    /// [`depth_range_fold`](Self::depth_range_fold) reads one range: a consumer runs a function
    /// that writes `[[viewport_array_index]]` under it only where every viewport set has that map.
    /// A function that stores no position compiles as without it; so does any other stage.
    #[cfg_attr(feature = "serde", serde(default))]
    pub viewport_fold: bool,
    /// Where a fragment function's push fields start on `Device::from_queries`' profile, whose
    /// render pipeline pushes one range `[0, W)` for both stages, `W` the device's push window
    /// ([`DeviceProfile::push_window`](crate::device::DeviceProfile::push_window), 256 or 128):
    /// its vertex function's fields first, from 0 (from 24 for a post-tessellation function, past
    /// the control stage's range), then the fragment function's from this offset, the vertex
    /// function's push end
    /// ([`CompiledFunction::fragment_push_base`](crate::library::CompiledFunction::fragment_push_base)).
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage from the vertex
    /// function it compiled, and `Device::render_pipeline_key` hands it out in the fragment
    /// function's inputs from the vertex function's plan; a fragment compiled on its own for such a
    /// pipeline compiles under the same offset, and link refuses a fragment whose fields start
    /// below the vertex function's push end. A fragment function whose fields do not fit in
    /// `[push_base, W)` pushes its parameter block's address at `push_base` rounded up to 8 (the
    /// address's alignment) and spills the rest into the block, as a kernel spills past its window;
    /// the vertex function's window ends at `W - 8`, so the address always fits. On any other
    /// profile, and for any other function, it is 0.
    #[cfg_attr(feature = "serde", serde(default))]
    pub push_base: u32,
    /// Buffer slots bound where their address is a multiple of 4 and not of their argument's
    /// alignment (`air.arg_type_align_size`, 8 or 16), which Metal's API validation refuses and
    /// plain Metal runs, each element at its own address (`probes/misaligned_buffer_binds.m` in
    /// the conformance crate). Under the identity domains each such device-address slot states
    /// `RuntimeFact::AddressAlignment` as its argument's alignment up to what its accesses need,
    /// 4, or 8 where a 64-bit atomic may reach it, and its accesses from its address claim no
    /// more `Aligned` than that. A slot of alignment 4 or less, or that is no device-address slot
    /// held to its alignment, is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub word_bound_buffers: BTreeSet<SlotRef>,
    /// Whether a kernel reads its constant-space buffer arguments through uniform buffers of set
    /// 0 where the device binds them so (`DeviceProfile::binds_constant_buffers`): each one the
    /// kernel only reads, in units of 32 bits or wider, with no ordered or atomic access, that no
    /// visible-function table reaches, and that every access reaches at a translation-time
    /// constant offset at or past the argument's address. Such a uniform view's descriptor starts
    /// at the bind address, so the kernel pushes no `PushField::SlotBindOffset` for it and reads it
    /// at constant offsets. A binder that asks for it runs, for a dispatch that binds such an
    /// argument where no uniform range holds it (an address off the uniform base alignment
    /// included), the kernel lowered again with that slot in
    /// [`storage_constant_buffers`](Self::storage_constant_buffers), which needs the function. False
    /// (the default): every bound buffer argument is a storage buffer.
    #[cfg_attr(feature = "serde", serde(default))]
    pub uniform_constant_buffers: bool,
    /// Constant-space buffer slots of a kernel that reads them through uniform buffers
    /// ([`uniform_constant_buffers`](Self::uniform_constant_buffers)) that it reaches through
    /// storage buffers instead, as every other bound slot: the dispatch binds there a buffer whose
    /// descriptor no uniform range holds (at an address off `DeviceProfile::uniform_base_alignment`,
    /// with its range from there past `maxUniformBufferRange`, or in memory whose length is not a
    /// multiple of `CONSTANT_COPY_ALIGNMENT`). A slot that is no such uniform slot is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub storage_constant_buffers: BTreeSet<SlotRef>,
    /// Colour attachments a fragment function reads (`[[color(n)]]`) under the identity domains
    /// through an element holding a 2D array view whose first layer is the slice the pass renders
    /// (`PushField::FetchedColor`), as a 2D array texture's (a multisampled one in a multisampled
    /// pipeline) is where the pass renders its first slice, one layer. The function fetches such
    /// an element as an arrayed image at layer 0, as it fetches any other as a 2D image; a colour
    /// it does not read is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub arrayed_fetches: BTreeSet<u32>,
    /// Texture slots bound to a texture of `GBGR422` or `BGRG422`, whose image holds the texture's
    /// bytes as `R8G8_UNORM` (`metal::format::FormatEmulation::ChromaPairs`): each read, sample
    /// and gather of a `float` 2D sampled image at such a slot under the identity domains takes
    /// Metal's decoded texels instead of the image's own (`lower::texture::chroma`), the format
    /// read from the slot's resource ID. A linear sample so records
    /// `PrecisionNote::BicubicFilterArithmetic`. A slot of another image type or access is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub chroma_pairs: BTreeSet<SlotRef>,
    /// The function may reach a texture of `GBGR422` or `BGRG422` through a handle (an argument
    /// buffer's texture, a resource ID): under the identity domains each texture handle it loads
    /// carries whether its texture is of such a format, and each read, sample and gather of a
    /// `float` 2D sampled image through a handle takes Metal's decoded texels where it is, as
    /// [`chroma_pairs`](Self::chroma_pairs) does at a slot. A function that reaches no such image
    /// through a handle (`StageInterface::handle_float_images`) compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub chroma_handles: bool,
    /// Texture slots bound to a texture of a format Metal holds in two planes (the formats
    /// `metal::format::plane_formats` holds as their planes, `RGB10A8_2P_XR10`), each plane an
    /// image: its first the element of the sampled-image array at the texture's index, its second
    /// the element there of set 2's array ([`SECOND_PLANE_SET`](crate::pipeline::SECOND_PLANE_SET)).
    /// At such a slot under the identity domains, where the slot's resource ID's word names a
    /// format held as its planes, each read, sample, gather and pixel fetch of a `float` 2D sampled
    /// image takes Metal's texels from both planes, converted by the surface's range and matrix,
    /// which the word holds, or the codes themselves (`lower::texture::planes`); a sample through a
    /// sampler that may filter linearly records `PrecisionNote::PlaneSampleConversion`. A bicubic
    /// sample of a `float` 2D colour texture at such a slot is refused
    /// (`Feature::TwoPlaneBicubic`). A slot of another image type or access is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub two_plane_slots: BTreeSet<SlotRef>,
    /// The function may reach a texture of a format Metal holds in two planes through a handle (an
    /// argument buffer's texture, a resource ID), as [`two_plane_slots`](Self::two_plane_slots)
    /// names one at a slot: under the identity domains each texture handle it loads carries
    /// whether its texture is held as its planes, with its format's shape and the surface's range
    /// and matrix, and each read, sample, gather and pixel fetch of a `float` 2D sampled image
    /// through a handle takes Metal's texels where it is; a bicubic sample through a handle is
    /// refused (`Feature::TwoPlaneBicubic`). A function that reaches no
    /// such image through a handle (`StageInterface::handle_float_images`) compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub two_plane_handles: bool,
    /// Texture slots bound to a texture of `BGR10_XR_sRGB`, whose image holds `BGR10_XR`'s codes
    /// (`metal::format::FormatEmulation::ExtendedRangeUnorm`): under the identity domains each read,
    /// sample and gather of a `float` or `half` sampled colour image at such a slot takes its mapped
    /// colours through the signed sRGB transfer where the slot's resource ID's word names the format
    /// (`lower::texture::extended_unorm`). A filtered sample of a 2D or 2D array texture there takes
    /// a filter of the decoded texels in a function of at most 16 of them
    /// ([`xr_srgb_state`](Self::xr_srgb_state)); any other decodes the device's filter of the codes
    /// (`PrecisionNote::SrgbTexelDecode`). A function lowered
    /// without the slot holds no transfer and reads such a texture's raw UNORM fields. A slot of
    /// another image type or access is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub xr_srgb_slots: BTreeSet<SlotRef>,
    /// The state the textures of [`xr_srgb_slots`](Self::xr_srgb_slots) are sampled under at every
    /// draw or dispatch of the function: which filter of their decoded texels it holds
    /// ([`XrSrgbState::of`] answers it of what is bound). A function bound with another state than
    /// it was lowered for filters wrongly; the default holds of every state. Read only where
    /// `xr_srgb_slots` names a slot.
    #[cfg_attr(feature = "serde", serde(default))]
    pub xr_srgb_state: XrSrgbState,
    /// The function may reach a texture of `BGR10_XR_sRGB` through a handle (an argument buffer's
    /// texture, a resource ID), as [`xr_srgb_slots`](Self::xr_srgb_slots) names one at a slot: under
    /// the identity domains each texture handle it loads carries whether its texture is of the
    /// format, and each such read, sample and gather through a handle takes the transfer where it
    /// is, a sample after the device's filter of the codes. A function that reaches no such image
    /// through a handle (`StageInterface::handle_float_images`) compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub xr_srgb_handles: bool,
    /// Whether the function may reach a linear padded 10-bit plane (`R10Unorm_X6` or
    /// `RG10Unorm_X12`, one level, unswizzled) through a handle (an argument buffer's texture, a
    /// resource ID): its `float` and `half` reads, samples, gathers and writes of plain 2D textures
    /// through handles take the plane's codes where the handle's word names one of the two formats
    /// (`docs/RESOURCE-ID.md`), through the unsigned image at the same index, and decode or encode
    /// them. A runtime sets it for a function that makes such an access
    /// (`StageInterface::handle_float_images`, `StageInterface::handle_float_writes`) while such a
    /// texture lives; a function that makes none compiles as without it. A sample takes its
    /// sampler's filters by fetches (`PrecisionNote::BicubicFilterArithmetic`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub padded_handles: bool,
    /// No texture slot of the function, but those [`two_plane_slots`](Self::two_plane_slots) and
    /// [`xr_srgb_slots`](Self::xr_srgb_slots) name, is bound to a texture of an extended-range
    /// format held as the UNORM codes of its bits (`BGR10_XR`, `BGRA10_XR` and
    /// `RGB10A8_2P_XR10`, `metal::format::FormatEmulation::ExtendedRangeUnorm`). A read, sample or
    /// gather of a `float` or `half` sampled colour image maps such a texture's fields to Metal's
    /// values at every slot, by the slot's resource ID's word, where the function is lowered
    /// without this (`lower::texture::extended_unorm`); under it the slots it speaks for hand back
    /// the device's texel with no such arithmetic, and a texture of such a format bound at one
    /// reads as its raw UNORM fields. [`no_extended_handles`](Self::no_extended_handles) speaks for
    /// the textures reached through a handle.
    #[cfg_attr(feature = "serde", serde(default))]
    pub no_extended_slots: bool,
    /// No texture the function reaches through a handle (an argument buffer's texture, a resource
    /// ID) is of an extended-range format held as the UNORM codes of its bits, as
    /// [`no_extended_slots`](Self::no_extended_slots) says of its slots: such a texture's
    /// sample, gather or read as `float` is the device's texel with no map. Under
    /// [`two_plane_handles`](Self::two_plane_handles) or [`xr_srgb_handles`](Self::xr_srgb_handles)
    /// it changes nothing: such a function maps every one.
    #[cfg_attr(feature = "serde", serde(default))]
    pub no_extended_handles: bool,
    /// The colour attachments a fragment function's render pass object takes as input attachments
    /// of their own index (`VariantKey::input_attachments`), each with the numeric class its image
    /// reads as: those below [`IN_PLACE_COLORS`](crate::pipeline::IN_PLACE_COLORS) whose image is
    /// of the pixel format's own class (no word attachment, no extended-range format held raw, no
    /// YCbCr format). Both planes of `RGB10A8_2P_XR10` below the bound are float inputs.
    /// A colour fetch needing alpha without the feedback loop requires both and reads
    /// alpha directly from the second input. A texture slot cannot select either plane.
    /// Under it:
    ///
    /// - a `[[color(n)]]` read of such a colour through a 2D element (not one of
    ///   [`arrayed_fetches`](Self::arrayed_fetches)) tests bit 31 of its pushed word
    ///   (`PushField::FetchedColor`): set, it reads colour `n`'s input attachment, at the
    ///   invocation's sample in a multisampled pipeline; clear, its element as without it;
    /// - a texture slot the function reads only at the fragment's own pixel
    ///   (`StageInterface::own_pixel_textures`), of a class such a colour has, tests bit 31 of
    ///   its resource ID's low word: set, each texel read reads the input attachment of the colour
    ///   bits 24-26 name; set or clear, the slot's element is at the word's bits 0-23
    ///   (`docs/RESOURCE-ID.md`, the in-place word).
    ///
    /// The interface names both (`StageInterface::in_place_colors`,
    /// `StageInterface::in_place_textures`), and each colour it reads so is binding `c` of
    /// [`INPUT_ATTACHMENT_SET`](crate::pipeline::INPUT_ATTACHMENT_SET), of input attachment index
    /// `c`. Any other stage, and a colour past the bound, ignores it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub input_attachments: BTreeMap<u32, SampledType>,
    /// Whether the colours of `input_attachments` are read through their tile images
    /// (`SPV_EXT_shader_tile_image`): each a `TileImageEXT` variable at `Location(c)` that a
    /// coherent `OpColorAttachmentReadEXT` reads, where without it each is an input attachment.
    /// Only `[[color(n)]]` reads take it: a texture slot read at its own pixel keeps its element
    /// (`VariantKey::tile_image_attachments`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub tile_image_attachments: bool,
    /// Lower each rows-capable texture slot's reads, writes and size queries
    /// (`TextureSlot::rows`), and each read and write of a 2D texture through a handle where the
    /// function writes no texture through a handle in a way only the texture's image serves
    /// (`StageInterface::handle_image_writes`), with a second form beside the image's: the
    /// texture as rows of its buffer, under the stage's `SpecKey::TextureRows`
    /// (`lower::texture::rows`). Where that constant is false, as it is by default, the rows arms
    /// are dead code at pipeline creation and the module answers as the one compiled without this
    /// input; a function with no such access compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub texture_rows: bool,
}

/// How a fragment function writes a color attachment of either `BGR10_XR` format or `BGRA10_XR`
/// (`LoweringInputs::extended_unorm_colors`), whose image holds the UNORM codes of the format's
/// bits: unblended, each channel is the code Metal stores for the output (a `float` output
/// rounded to `half` first, nearest even, then encoded as a kernel write encodes it) over the
/// code's maximum, which the device's conversion stores as that code. Where the pipeline blends
/// there, the output is clamped first as Metal's blend clamps its source; under a blend that stores
/// the source as it is its codes are written so. The function blends in linear light for
/// `BGR10_XR_sRGB`, for a linear XR blend needing an unavailable second output, and for
/// `BGRA10_XR` equations outside Vulkan's blend of codes. It fetches and decodes the
/// destination as needed. A blend that needs a constant or a second Metal source is refused.
/// Where Vulkan blends the codes, it takes a
/// source factor of one, and the function writes the value that makes that blend Metal's blend of
/// the values: the source term Metal's source factor gives, less the offset the destination factor
/// weighs (`lower::stage_io::extended_unorm_color`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExtendedUnormColor {
    /// The attachment's format: either `BGR10_XR` format, `BGRA10_XR` or `RGB10A8_2P_XR10`.
    pub pixel_format: metal::PixelFormat,
    /// Metal's blend at the attachment, its placeholders resolved; `None` where the pipeline
    /// does not blend there.
    pub blend: Option<ExtendedUnormBlend>,
    /// The Vulkan color attachment of an `RGB10A8_2P_XR10` attachment's alpha plane
    /// (`metal::format::second_plane_attachments`), where the function writes Metal's alpha
    /// through an output variable of its own beside the color plane's
    /// (`lower::stage_io::extended_unorm_color`): `None` for every other format.
    #[cfg_attr(feature = "serde", serde(default))]
    pub plane: Option<u32>,
}

impl ExtendedUnormColor {
    /// The unblended write of an attachment of `pixel_format`.
    pub fn new(pixel_format: metal::PixelFormat) -> ExtendedUnormColor {
        ExtendedUnormColor {
            pixel_format,
            blend: None,
            plane: None,
        }
    }

    /// This write with its alpha plane at Vulkan's color attachment `plane`
    /// ([`ExtendedUnormColor::plane`]).
    pub fn with_plane(self, plane: u32) -> ExtendedUnormColor {
        ExtendedUnormColor {
            plane: Some(plane),
            ..self
        }
    }

    /// This write under the blend `blend`.
    pub fn with_blend(self, blend: ExtendedUnormBlend) -> ExtendedUnormColor {
        ExtendedUnormColor {
            blend: Some(blend),
            ..self
        }
    }
}

/// Metal's blend at an extended UNORM color attachment
/// ([`ExtendedUnormColor::blend`]): its factors and operations with Metal's placeholders
/// resolved. For a shader blend of either `BGR10_XR` format on attachment zero, the pipeline
/// folds alpha to one into the RGB factors before the function plans its destination read.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExtendedUnormBlend {
    /// `sourceRGBBlendFactor`.
    pub source_rgb: metal::BlendFactor,
    /// `destinationRGBBlendFactor`.
    pub destination_rgb: metal::BlendFactor,
    /// `rgbBlendOperation`.
    pub rgb_operation: metal::BlendOperation,
    /// `sourceAlphaBlendFactor`.
    pub source_alpha: metal::BlendFactor,
    /// `destinationAlphaBlendFactor`.
    pub destination_alpha: metal::BlendFactor,
    /// `alphaBlendOperation`.
    pub alpha_operation: metal::BlendOperation,
}

impl ExtendedUnormBlend {
    /// The blend of color attachment `c`, its placeholders resolved
    /// (`ColorAttachmentDescriptor::specialized`).
    pub fn of(c: &crate::pipeline::ColorAttachmentDescriptor) -> ExtendedUnormBlend {
        let c = c.specialized();
        ExtendedUnormBlend {
            source_rgb: c.source_rgb_blend_factor,
            destination_rgb: c.destination_rgb_blend_factor,
            rgb_operation: c.rgb_blend_operation,
            source_alpha: c.source_alpha_blend_factor,
            destination_alpha: c.destination_alpha_blend_factor,
            alpha_operation: c.alpha_blend_operation,
        }
    }

    /// Whether this blend stores its source as it is at an attachment of `pf`: one and zero,
    /// added, for the color, and for the alpha of `BGRA10_XR` (`BGR10_XR` stores no alpha, and
    /// `RGB10A8_2P_XR10` its alpha in its alpha plane, [`stores_alpha`](Self::stores_alpha)).
    pub(crate) fn stores_source(&self, pf: metal::PixelFormat) -> bool {
        use metal::{BlendFactor as F, BlendOperation as O};
        let identity = |src, dst, op| (src, dst, op) == (F::One, F::Zero, O::Add);
        identity(self.source_rgb, self.destination_rgb, self.rgb_operation)
            && (pf != metal::PixelFormat::BGRA10XR || self.stores_alpha())
    }

    /// Whether this blend's alpha stores its source as it is: one and zero, added.
    pub(crate) fn stores_alpha(&self) -> bool {
        use metal::{BlendFactor as F, BlendOperation as O};
        (
            self.source_alpha,
            self.destination_alpha,
            self.alpha_operation,
        ) == (F::One, F::Zero, O::Add)
    }
}

/// One channel of the second output a fragment function writes for an attachment held with its
/// channels rotated (`LoweringInputs::rotated_factors`): a constant, or a channel of its first
/// output to the attachment as the function returns it, so the blend reads the very value
/// Metal's blend reads.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FactorLane {
    /// `0`.
    Zero,
    /// `1`.
    One,
    /// The first output's channel: Metal's red, green, blue or alpha (0 to 3).
    Output(u8),
}

/// How a fragment function writes a color attachment of one of Apple's extended-range formats
/// (`LoweringInputs::extended_range_colors`), as Metal stores its output there (measured on an
/// Apple M3 Max and an M4): a `float` output is rounded to `half` (nearest
/// even), a `half` one is taken as it is, and the value is stored as a kernel write stores it.
/// Metal blends a padded form's output unclamped. Blending into an extended-range format
/// held raw with an sRGB transfer is not implemented (`lower::fragment::fetch::codes_round_the_tile`).
/// Both `BGR10_XR` formats, `BGRA10_XR` and `RGB10A8_2P_XR10` use
/// `LoweringInputs::extended_unorm_colors`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExtendedRangeColor {
    /// The attachment's format.
    pub form: metal::format::ExtendedRange,
    /// The pipeline enables blending at the attachment: the fragment function computes a padded
    /// form's blend over an ordered read of the attachment (`lower::fragment`). A blend into a
    /// bfloat attachment is Metal's pipeline error (`InvalidDescriptor(ColorAttachment)`), and one
    /// into an `_sRGB` twin of Apple's extended-range forms is not implemented
    /// (`Unsupported(Format)`).
    pub blended: bool,
    /// A bfloat attachment of a pipeline whose `textureWriteRoundingMode` is
    /// `metal::TextureWriteRoundingMode::NearestEven`: a `float` output rounds to `half` to
    /// nearest even, where at the default mode it rounds toward zero, a finite value past 65504
    /// saturating there. False for every other form, whose store is measured at the default mode
    /// alone: an extended-range form's `float` output rounds to nearest even, a padded one's toward
    /// zero.
    pub nearest_even: bool,
}

impl ExtendedRangeColor {
    /// The write of an attachment of `form`, blended where `blended`, at the default
    /// `textureWriteRoundingMode`.
    pub fn new(form: metal::format::ExtendedRange, blended: bool) -> ExtendedRangeColor {
        ExtendedRangeColor {
            form,
            blended,
            nearest_even: false,
        }
    }

    /// This write in a pipeline of `textureWriteRoundingMode` `rounding`: `nearest_even` where
    /// the form is a bfloat one and `rounding` is `NearestEven`.
    pub fn with_rounding(self, rounding: metal::TextureWriteRoundingMode) -> ExtendedRangeColor {
        ExtendedRangeColor {
            nearest_even: self.form.bfloat()
                && rounding == metal::TextureWriteRoundingMode::NearestEven,
            ..self
        }
    }
}

/// Metal's conversion of a fragment function's float output into one channel of a color
/// attachment (probes on an Apple M3 Max and an M4, every code's exact value and every tie with two
/// `f32` steps either side).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChannelWrite {
    /// A unorm channel of `bits` bits: the value clamped to `[0, 1]` (a NaN 0) times
    /// `2^bits - 1`, the exact product rounded to nearest.
    Unorm {
        /// The channel's bits.
        bits: u8,
    },
    /// A snorm channel of `bits` bits: the value clamped to `[-1, 1]` times `2^(bits-1) - 1`,
    /// the exact product rounded to nearest. A NaN is 0, or -1.0 where the attachment blends
    /// with factors one and zero (`blended`).
    Snorm {
        /// The channel's bits.
        bits: u8,
        /// The attachment blends (with factors one and zero).
        blended: bool,
    },
    /// An 8-bit sRGB channel: the value clamped to `[0, 1]` (a NaN 0) times 4095, the exact
    /// product rounded to nearest, encoded by Metal's twelve-bit thresholds.
    Srgb,
    /// A floating-point channel of a five-bit exponent (bias 15) and `mantissa` fraction bits:
    /// a half (`mantissa` 10, `signed`) or one of `RG11B10Float`'s unsigned 11- and 10-bit
    /// floats (6 and 5). The value rounded toward zero, a finite value past the largest to the
    /// largest, an infinity kept, a NaN to the quiet NaN (`0x7e00`, `0x7e0`, `0x3f0`); where
    /// unsigned, a negative value (an infinity included) to 0.
    FloatTowardZero {
        /// The channel's fraction bits.
        mantissa: u8,
        /// The channel has a sign bit.
        signed: bool,
    },
    /// The device converts the channel: a near-equivalent a render pipeline's fragment stage
    /// records as `PrecisionNote::DeviceColorConversion`.
    Device,
    /// A floating-point channel as [`ChannelWrite::FloatTowardZero`]'s, rounded to nearest even:
    /// a finite value from the midpoint past the largest up to infinity, an infinity kept, a NaN
    /// to the quiet NaN; where unsigned, a negative value to 0. A render pipeline's half-float
    /// channel under `TextureWriteRoundingMode::NearestEven`, and the red, green and blue of a
    /// two-plane YCbCr attachment a pass renders through its image of `half`s at either mode
    /// (`metal::format::ycbcr_renders`).
    FloatNearestEven {
        /// The channel's fraction bits.
        mantissa: u8,
        /// The channel has a sign bit.
        signed: bool,
    },
    /// A floating-point channel as [`ChannelWrite::FloatNearestEven`]'s whose blend Metal rounds
    /// to nearest even after blending (a render pipeline's half-float channel under
    /// `TextureWriteRoundingMode::NearestEven` that blends with factors other than one and zero),
    /// which only the device's blend can compute here: the device converts its result by its own
    /// rounding, a near-equivalent a render pipeline's fragment stage records as
    /// `PrecisionNote::BlendedWriteRounding`.
    BlendedNearestEven {
        /// The channel's fraction bits.
        mantissa: u8,
        /// The channel has a sign bit.
        signed: bool,
    },
    /// Blend a 32-bit float channel in the fragment shader over an ordered in-place read where
    /// the format lacks `COLOR_ATTACHMENT_BLEND`.
    FloatBlend {
        /// Source blend factor for this channel.
        source: metal::BlendFactor,
        /// Destination blend factor for this channel.
        destination: metal::BlendFactor,
        /// Blend operation for this channel.
        operation: metal::BlendOperation,
        /// Whether the target format stores an alpha channel (`RGBA32Float`).
        has_alpha: bool,
    },
    /// A unorm channel of `bits` bits of a packed 16-bit format (`B5G6R5Unorm`, `A1BGR5Unorm`,
    /// `ABGR4Unorm`, `BGR5A1Unorm`): the value rounded to a half first (to nearest even, a
    /// finite value from 65520 up to infinity), then as [`ChannelWrite::Unorm`]'s: clamped to
    /// `[0, 1]` (a NaN 0) times `2^bits - 1`, the exact product rounded to nearest even. A Clear
    /// load action of these formats converts so too.
    HalfUnorm {
        /// The channel's bits.
        bits: u8,
    },
}

impl ChannelWrite {
    pub(crate) fn is_float_blend(self) -> bool {
        matches!(self, Self::FloatBlend { .. })
    }
}

/// What a vertex function compiled for draws of one amplification each writes beyond its own
/// outputs (`LoweringInputs::amplification_draws`, `VariantKey::amplification_draws`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AmplificationDraws {
    /// The render pass has at least two layers (`renderTargetArrayLength` above 1): the vertex
    /// function writes `Layer`, its own slice index plus the amplification's offset, 0 at or past
    /// the pass's length. In a pass of one layer every amplification renders it, and no `Layer`
    /// is written.
    pub layered: bool,
    /// A view mapping offsets the viewport: a vertex function that writes no viewport index of
    /// its own writes `ViewportIndex` as the amplification's offset, 0 at or past the draw's
    /// viewport count. One that writes its own adds the offset whatever this says.
    pub viewports: bool,
}

impl AmplificationDraws {
    /// The draws of a pass of more than one layer (`layered`) under mappings that offset the
    /// viewport (`viewports`).
    pub fn new(layered: bool, viewports: bool) -> AmplificationDraws {
        AmplificationDraws { layered, viewports }
    }
}

impl LoweringInputs {
    /// No inputs: fixed-function vertex fetch, no variants.
    pub fn new() -> LoweringInputs {
        LoweringInputs::default()
    }

    /// The inputs of a kernel's `variant`, where these are its plain module's: a compute
    /// pipeline's [`lowering_inputs`](crate::pipeline::ComputePipelineDescriptor::lowering_inputs)
    /// narrowed to the attributes its kernel reads
    /// ([`Device::kernel_inputs_read`](crate::device::Device::kernel_inputs_read)). These inputs
    /// as they are for [`KernelVariant::Plain`]; with
    /// [`partial_threadgroups`](Self::partial_threadgroups) for
    /// [`KernelVariant::PartialThreadgroups`], with
    /// [`emulated_simdgroups`](Self::emulated_simdgroups) for
    /// [`KernelVariant::EmulatedSimdgroups`], and with both for
    /// [`KernelVariant::EmulatedPartialThreadgroups`]. A consumer that lowers a kernel's variants
    /// itself builds each one's inputs here, so two consumers of one device lower one module per
    /// variant.
    pub fn kernel_variant(&self, variant: KernelVariant) -> LoweringInputs {
        let mut inputs = self.clone();
        match variant {
            KernelVariant::Plain => {}
            KernelVariant::PartialThreadgroups => inputs.partial_threadgroups = true,
            KernelVariant::EmulatedSimdgroups => inputs.emulated_simdgroups = true,
            KernelVariant::EmulatedPartialThreadgroups => {
                inputs.partial_threadgroups = true;
                inputs.emulated_simdgroups = true;
            }
        }
        inputs
    }
}

/// One of the modules a compute pipeline's kernel is lowered to
/// ([`LoweringInputs::kernel_variant`]): its plain module, and the variants a dispatch that the
/// plain module does not run as Metal runs it takes instead.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KernelVariant {
    /// The plain module: a whole number of threadgroups, each of whole SIMD groups where the
    /// profile's subgroups give them.
    Plain,
    /// The partial-threadgroups variant ([`LoweringInputs::partial_threadgroups`]): a
    /// `dispatchThreads` grid that is not a whole number of threadgroups, or a kernel that does
    /// not observe its threadgroup partition in tiles of its grid.
    PartialThreadgroups,
    /// The emulated-SIMD-group variant ([`LoweringInputs::emulated_simdgroups`]): a threadgroup
    /// that ends in a partial SIMD group.
    EmulatedSimdgroups,
    /// The partial-threadgroups variant on emulated SIMD groups (both
    /// [`LoweringInputs::partial_threadgroups`] and [`LoweringInputs::emulated_simdgroups`]): a
    /// `dispatchThreads` grid that is not a whole number of threadgroups, at a threadgroup that
    /// ends in a partial SIMD group of a kernel whose partial-threadgroups variant runs only whole
    /// ones.
    EmulatedPartialThreadgroups,
}

impl KernelVariant {
    /// Every variant, the plain module first.
    pub const ALL: [KernelVariant; 4] = [
        KernelVariant::Plain,
        KernelVariant::PartialThreadgroups,
        KernelVariant::EmulatedSimdgroups,
        KernelVariant::EmulatedPartialThreadgroups,
    ];
}

/// How a storage image is declared and viewed for one bound pixel format.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StorageImageChoice {
    /// The format the shader declares (`Unknown` for formatless `Identity` choices, so every such
    /// format of one numeric type shares one key).
    pub vk_format: vk::Format,
    pub class: StorageImageClass,
    /// The mutable-format alias view, when the bound format is not itself storage-capable.
    pub alias: Option<AliasView>,
    /// The numeric type of the bound format's components, kept where the choice declares no
    /// format (`vk_format` `Unknown`): a function whose texels at the slot take that type and
    /// nothing else states it depends on it (`RuntimeFact::StorageTextureNumericType`). `None` when
    /// `vk_format` names the format, whose own numeric type it is.
    #[cfg_attr(feature = "serde", serde(default))]
    pub numeric: Option<SampledType>,
    /// The bound format is one of Apple's RGBX formats (`metal::format::x_channel`), held in its
    /// RGBA twin: after the class's conversion, a read's alpha is 1 (`1.0`, or the integer 1) and
    /// a write stores its green in the fourth channel, Metal's X field.
    #[cfg_attr(feature = "serde", serde(default))]
    pub x_channel: bool,
}

impl StorageImageChoice {
    /// A choice with no alias view, no separate numeric type and no RGBX conversion.
    pub fn new(vk_format: vk::Format, class: StorageImageClass) -> StorageImageChoice {
        StorageImageChoice {
            vk_format,
            class,
            alias: None,
            numeric: None,
            x_channel: false,
        }
    }

    /// Whether a slot under the choice holds the bound texture through a view of its storage
    /// alias: the choice converts the slot's texels (a class other than
    /// [`StorageImageClass::Identity`], [`x_channel`](Self::x_channel)) or views another format
    /// ([`alias`](Self::alias)). Under the identity domains such a slot reads that view from the
    /// run of set 1's storage array its `PushField::TextureLevelBase` names, never at the element
    /// the texture's resource ID holds (`LoweringInputs::storage_images`).
    pub fn through_alias(&self) -> bool {
        self.class != StorageImageClass::Identity || self.x_channel || self.alias.is_some()
    }
}

/// What the shader does around a storage image access.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StorageImageClass {
    /// The bound format is storage-capable; no conversion.
    Identity,
    /// A bgra8 image viewed as rgba8, or a bgr10a2 image as rgb10a2: the shader exchanges red and
    /// blue.
    SwizzleBgra,
    /// An sRGB image viewed as its UNORM alias: the shader encodes and decodes sRGB by the MSL
    /// transfer through the device's `Pow` (`PrecisionNote::DevicePackConversion` for a write,
    /// `PrecisionNote::SrgbTexelDecode` for a read), where Metal takes its twelve-bit tables.
    SrgbEncode,
    /// A `BGRA8Unorm_sRGB` image viewed as `R8G8B8A8_UNORM`, on a device that cannot declare its
    /// `B8G8R8A8_UNORM` twin (a format without a SPIR-V image format, so it needs the device's
    /// without-format access): the shader encodes and decodes sRGB as [`SrgbEncode`] does and
    /// exchanges red and blue as [`SwizzleBgra`] does.
    ///
    /// [`SrgbEncode`]: StorageImageClass::SrgbEncode
    /// [`SwizzleBgra`]: StorageImageClass::SwizzleBgra
    SrgbEncodeBgra,
    /// An `ARGB8Unorm` image (alpha in byte 0, then red, green, and blue) viewed as
    /// `R8G8B8A8_UNORM`: the shader rotates the channels, and the device converts a written
    /// value.
    RotateArgb,
    /// An `A8Unorm` texture held in `R8_UNORM` (`metal::format::FormatEmulation::AlphaInRed`):
    /// a read is the byte as alpha, `(0, 0, 0, r)`, and a write stores the texel's alpha, as
    /// Metal's do (probe `a8`, an M3 Max under macOS 27.0.1: kernel writes of `float` and `half`
    /// texels and `read_write` access).
    AlphaInRed,
    /// An `RGB9E5Float` image a slot writes, and may read, viewed through its `R32_UINT` alias, on
    /// every device (one that stores the format rounds each mantissa half up, as Vulkan's
    /// conversion states, where Metal truncates it): the shader writes each texel as the word Metal
    /// stores, and a read decodes the word exactly (each channel `m · 2^(e - 24)`, alpha 1).
    /// Metal's word (an Apple M3 Max under macOS 27.0.1: kernel writes of `float` and `half`
    /// texels, both accesses): each red, green and blue channel clamped to `[0, 65408]` (a NaN or a
    /// negative value 0), the exponent `e = max(⌊log2 m⌋, -16) + 16` of the largest clamped channel
    /// `m` (0 where all are 0), and each mantissa the clamped channel times `2^(24 - e)` truncated.
    /// The slot is declared `R32ui`; it takes no atomic.
    SharedExponentBits,
}

/// The alias view of a storage image created with `MUTABLE_FORMAT`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AliasView {
    /// The format of the bound image; the view uses the choice's `vk_format`.
    pub image_format: vk::Format,
}

impl AliasView {
    /// The alias of an image of `image_format`.
    pub fn new(image_format: vk::Format) -> AliasView {
        AliasView { image_format }
    }
}

/// How each vertex attribute of a vertex function is fetched. Everything else about vertex input is
/// link-time `VertexInputState`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VertexFetchProjection {
    /// By Metal attribute index.
    pub attributes: BTreeMap<u32, VertexFetch>,
}

impl VertexFetchProjection {
    /// No attributes.
    pub fn new() -> VertexFetchProjection {
        VertexFetchProjection::default()
    }
}

/// How one vertex attribute is fetched.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VertexFetch {
    /// Fixed-function vertex input. The attribute's whole format is link-time state
    /// (`VertexInputState`): no instruction of the module names it, so every format the device
    /// fetches in fixed function shares one module. What the device's conversion of the format
    /// may answer otherwise than Metal's fetch (a normalized format's quotient, a narrow float's
    /// NaN) is noted where the render pipeline links, on its vertex stage
    /// (`PrecisionNote::DeviceVertexConversion`, `PrecisionNote::DeviceNanEncoding`).
    FixedFunction,
    /// Fixed-function vertex input of an unnormalized signed-integer format, into a variable
    /// declared `int`: Vulkan's numeric-type match lets a `SINT` format feed a signed variable
    /// only, and the device sign-extends each component as Metal's fetch does. The module reads
    /// the variable's bits by `OpBitcast`. Taken under the identity domains, where the pulled
    /// fetch is not; elsewhere such an attribute is pulled and sign-extended in the shader.
    SignedFixedFunction,
    /// Fetched in the shader from a buffer, decoding this Metal format.
    ///
    /// Everything that changes the fetch code is here: the source buffer, the attribute's
    /// offset in an element, and the step. The layout's stride is not: the shader reads it from
    /// `PushField::VertexBufferStride(buffer_index)`. Build it with [`VertexFetch::pulled`],
    /// which canonicalizes the step rate.
    Pulled {
        format: metal::VertexFormat,
        /// The Metal buffer index the attribute's layout reads.
        buffer_index: u32,
        /// The attribute's byte offset in an element.
        offset: u32,
        step_function: metal::VertexStepFunction,
        /// The instance step rate for `PerInstance`; 1 for `PerVertex` and 0 for `Constant`,
        /// whose fetch does not depend on it.
        step_rate: u32,
    },
}

impl VertexFetch {
    /// The pulled fetch of attribute `attr` from layout `layout`, with the step rate
    /// canonicalized (equal fetch code gives an equal key).
    pub fn pulled(
        attr: &VertexAttributeDescriptor,
        layout: &VertexBufferLayoutDescriptor,
    ) -> VertexFetch {
        let step_rate = match layout.step_function {
            metal::VertexStepFunction::PerVertex => 1,
            metal::VertexStepFunction::Constant => 0,
            _ => layout.step_rate,
        };
        VertexFetch::Pulled {
            format: attr.format,
            buffer_index: attr.buffer_index,
            offset: attr.offset,
            step_function: layout.step_function,
            step_rate,
        }
    }
}

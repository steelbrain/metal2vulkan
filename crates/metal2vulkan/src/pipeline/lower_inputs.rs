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
use crate::metal::format::{YCbCrMatrix, YCbCrRange};
use crate::metal::resource_word::TextureWord;
use crate::metal::sampler::SamplerWord;
use crate::metal::VertexStepFunction;
use crate::pipeline::descriptor::{
    StageInputDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
};
use crate::pipeline::sym::{SampledType, SlotRef, VaryingKey};
use crate::vk;

/// The state a function's `BGR10_XR_sRGB` and `BGRA10_XR_sRGB` textures at slots are sampled under, which picks the filter
/// of their decoded texels it holds (`LoweringInputs::xr_srgb_state`). The default says nothing of
/// it, and holds of every state: the function then holds the filter of any.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct XrSrgbState {
    /// Every such texture is of `BGR10_XR_sRGB` and reads a channel in each color lane and 1 in
    /// alpha, as one of no swizzle does.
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
    /// runs on. Only a kernel has simdgroups this emulates; a vertex or fragment function compiles
    /// as without it.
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
    /// Under this field a post-tessellation vertex function writes the varying: the patch's
    /// position in its draw (`lower::tessellation`), patch start included, in every instance, with
    /// or without a patch index buffer, where Vulkan's `PrimitiveId` counts the draw's patches
    /// from 0 in each instance. A plain vertex function is refused under it
    /// (`NotImplemented(PrimitiveId)`).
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
    /// The buffers whose attributes the vertex function fetches at the stride its command's record
    /// holds (`IndirectDrawLayout::vertex_stride`, found by `PushField::CommandStrides`) where the
    /// command binds them itself, and at `PushField::VertexBufferStride` elsewhere: those of a
    /// layout of `MTLBufferLayoutStrideDynamic`, stepped by vertex or by instance, in a pipeline
    /// made for indirect command buffers. `Device::compile_render_pipeline` sets it beside
    /// [`indirect_range`](Self::indirect_range). Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub command_strides: BTreeSet<u32>,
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
    ///
    /// A kernel compiled under it is one that a command of an indirect command buffer dispatches
    /// (`IndirectDispatchLayout`), pushed its own command's record at `PushField::IndirectRecords`
    /// with `PushField::IndirectLayout`: a buffer slot the command binds itself is at the record's
    /// word, any other at its pushed one, each reached by its address and held to a multiple of 4;
    /// and its dispatch's region and its stage-in region are the record's, with no
    /// `PushField::DispatchRegion` and no `PushField::StageInRegionAddress`. `metal2vulkan-runtime` sets
    /// it for the kernel of a compute pipeline state an execution runs, and never for a direct
    /// dispatch's.
    #[cfg_attr(feature = "serde", serde(default))]
    pub indirect_records: bool,
    /// The object, mesh or fragment function of a mesh render pipeline made for indirect command
    /// buffers reads what its command states from the command's own record
    /// (`IndirectMeshLayout`), pushed at `PushField::IndirectRecords` with
    /// `PushField::IndirectLayout`: a buffer slot the command binds itself is at the record's word,
    /// any other at its pushed one, and an object or mesh function's region is the record's, with
    /// no `PushField::DispatchRegion`. A direct draw is pushed a record of its own and a layout
    /// word of 0. `Device::compile_mesh_pipeline` sets it for each `Function` stage of a
    /// descriptor with `support_indirect_command_buffers`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub mesh_records: bool,
    /// How each color attachment of the fragment function's render pipeline holds what the function
    /// writes there, by color index ([`HeldColor`]): an attachment the function writes as its
    /// output is, with no rule, has no entry. So pipelines that differ only in what changes no word
    /// of the function compile it once: a sweep of blend states over it, and formats whose writes
    /// lower to the same words (`BGRA8Unorm` and `RGBA16Float` at Metal's default rounding).
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage from the
    /// pipeline's color attachments, blend states, rounding mode and alpha-to-coverage, and a
    /// fragment compiled on its own for such a pipeline compiles under the same map: link refuses
    /// one compiled under another as `NeedsInput(ColorWrites)`. Empty for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub held_colors: BTreeMap<u32, HeldColor>,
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
    /// `emulated_simdgroups`, or the profile's tier) the invocations past Metal's threads walk to
    /// each exchange too, and the exchanges take Metal's threads as the threadgroup's
    /// (`simd::workgroup`). An imageblock slice write every invocation shares
    /// (`texture::cooperative`) is written by Metal's threads, among them, every cell of the slice:
    /// a cell no thread of Metal's stored holds zero, as the threadgroup's memory starts, which is
    /// what the M3 Max recorded for Metal's partial threadgroup (probe
    /// `imageblock_slice_past_the_grid`). It declares `MultiRegion` and reads the region whatever
    /// builtins it reads. A tile function and an object function are
    /// `Unsupported{PartialThreadgroups, NotImplemented}`, and a body whose uniform barriers' vote
    /// word its workgroup memory cannot hold is `Unsupported{PartialThreadgroups}` needing the
    /// `Limit` of `maxComputeSharedMemorySize` the word passes, each naming its cause
    /// (`PartialThreadgroupsCause`). Any other function compiles as without it, but for its
    /// reconvergence: its tangled instructions take the profile's mode even where the plain
    /// module's are reached together, since its invocations past the grid return before the body
    /// and SPIR-V reconverges only over all invocations, those that returned included (SPIR-V 1.6
    /// section 2.2.5, "Dynamic Instance"); so on a device without maximal reconvergence it records
    /// `PrecisionNote::DeviceReconvergence` where the plain module may record none.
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
    /// `access::read_write` texture slots bound to a texture that reads through a swizzle (one made
    /// with it, or a view's), each with that swizzle. Vulkan gives a storage image no component
    /// mapping, so the function applies it: each read of such a slot takes its channels from the
    /// texel's as the swizzle names them, after the conversion of its format, the texel past the
    /// texture's edge among them, as a read of a sampled image takes the view's mapping. A write
    /// stores its texel as given and an atomic updates and answers red, neither through the
    /// swizzle. A slot of another access is ignored, and one whose texture a merge with an argument
    /// buffer's reads is refused.
    #[cfg_attr(
        feature = "serde",
        serde(default, with = "crate::pipeline::serde_pairs")
    )]
    pub storage_swizzles: BTreeMap<SlotRef, metal::TextureSwizzleChannels>,
    /// Whether a texture buffer the function reads, at a texture slot or through a handle, may read
    /// through a swizzle (one made with it, or a view's). A texel-buffer view has no component
    /// mapping and a texture buffer's resource ID says nothing of its swizzle, so each read of an
    /// `access::read` texture buffer takes its channels as the texture buffer's entry of a table
    /// names them, the texel past its width and a border texel among them: one `u32` an index of
    /// a texture's resource ID, [`TexelSwizzle`](crate::metal::resource_word::TexelSwizzle), at
    /// the device address the consumer pushes (`PushField::TexelSwizzles`). A consumer sets it for
    /// a function that reads a texture buffer bound with one, or that may reach one through a
    /// handle (`StageInterface::handle_texel_reads`) while one lives. A function that reads no
    /// texture buffer so compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub texel_swizzles: bool,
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
    /// The color location a fragment function that writes `[[stencil]]` on a device without
    /// `VK_EXT_shader_stencil_export` writes the value to (`RuntimeFact::StencilValues`), one its
    /// render pipeline has no attachment at. `None` takes the first past 0 that the function writes
    /// no color at. `Device::compile_render_pipeline` takes the first past the pipeline's
    /// attachments and their second planes, 1 at the least, or, where those reach the eighth, the
    /// first gap between them past 0, else, for a function that writes no color, the last it does
    /// not read, and names it here where that is another: location 0 is where alpha to coverage and
    /// a second source are read. Link refuses a pipeline with an attachment there, but of a
    /// function that writes no color, whose draws leave the attachments as they are. Any other
    /// function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub stencil_color: Option<u32>,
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
    /// The fragment function's render pipeline sets `alphaToOneEnabled`, and Vulkan's
    /// `alphaToOneEnable`, which replaces the alpha lane of the function's output 0, would not give
    /// Metal's answer (`color_writes::opaque_color`): color 0 is an extended-range format, whose
    /// codes the function stores, a word attachment with an alpha field ([`ColorForm::Word`]), or an
    /// attachment that holds Metal's alpha in another lane ([`ColorForm::Rotated`]). The function takes
    /// its first output's alpha to color 0 as one ahead of its own conversions, rotation and
    /// blend. Alpha to coverage and the private alpha test read the alpha it returned.
    /// `Device::compile_render_pipeline` sets it for a `Function` fragment stage, and link refuses
    /// a fragment compiled otherwise as `NeedsInput(ColorWrites)`. False for any other function.
    #[cfg_attr(feature = "serde", serde(default))]
    pub opaque_color: bool,
    /// A tile function's pipeline sets `threadgroupSizeMatchesTileSize`
    /// (`MTLTileRenderPipelineDescriptor`). Metal then answers the pass's tile as the function's
    /// threadgroup, whatever threads per tile the dispatch runs: its threads per threadgroup,
    /// simdgroups and quadgroups per threadgroup, and their `dispatch_` forms are the tile's, its
    /// position in the grid is `threadgroup · tile + position in threadgroup`, its threads per grid
    /// the tiles times the tile, and its thread index in the threadgroup `simdgroup · 32 + lane`
    /// (its quadgroups four consecutive of those). Under it a tile function reads those from the
    /// region's nominal threadgroup, which the consumer sets to the tile, and states
    /// `RuntimeFact::TileThreadgroup` with `tile_sized`. `Device::compile_tile_pipeline` sets it
    /// from the descriptor, and a tile function compiled on its own for such a pipeline compiles
    /// under it: the pipeline refuses one compiled under the other as
    /// `InvalidDescriptor(TileThreadgroupSize)`. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub threadgroup_size_matches_tile_size: bool,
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
    /// (docs/ACCEPTED-DIFFERENCES.md). `Device::compile_render_pipeline` and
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
    /// The mesh function's pipeline has no fragment function that reads `[[primitive_id]]`: the
    /// function writes no `PrimitiveId`, neither its primitives' slots nor its own
    /// `set_primitive_id`, whose words would count against the device's mesh output memory
    /// (`maxMeshOutputMemorySize`) and be read by nothing. `Device::compile_mesh_pipeline` sets it
    /// for a `Function` mesh stage. Link refuses a function compiled under it behind a fragment
    /// function that reads `[[primitive_id]]`, as `NeedsInput(PrimitiveId)`; one compiled without
    /// it draws with any. Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unread_primitive_id: bool,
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
    /// `[[render_target_array_index]]`, and a post-tessellation vertex function, is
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
    /// function stores its position's z as `znear * w + (zfar - znear) * z`, `[znear, zfar -
    /// znear]` read from `PushField::DepthRangeFold`, and stores `z` and `w - z`, of the z it
    /// returned, as two clip distances after its own, or 0 for both under Metal's `Clamp` depth
    /// clip mode, by the field's third word: the consumer draws it with the viewport's
    /// depths `[0, 1]`, or for `Clamp` the range's part in it, and depth clamping enabled, so
    /// Metal's clip volume `0 <= z <= w` clips it, a
    /// fragment function reads Metal's `[[position]].z`, and the depth stored and tested is that
    /// clamped to `[0, 1]`, as Metal's (an Apple M3 Max). The two clip distances count against
    /// `maxClipDistances` and `maxCombinedClipAndCullDistances` with the function's own
    /// (`Unsupported` with `Feature::ClipDistance` past them). A function that writes
    /// `[[viewport_array_index]]` reads the range of the viewport it selects, from
    /// `PushField::ViewportFolds`. A function that stores no position compiles as without it; so
    /// does any other stage.
    #[cfg_attr(feature = "serde", serde(default))]
    pub depth_range_fold: bool,
    /// The vertex function folds the map of the draw's viewport into its position
    /// (`VariantKey::viewport_fold`): the variant a draw runs through a viewport Metal takes and
    /// Vulkan does not, of a negative width or an extent past every target. Under it the function
    /// stores its position's x and y as `sx * x + tx * w` and `sy * y + ty * w`, `[sx, tx, sy, ty]`
    /// read from `PushField::ViewportFold`, and its z and w as it returned them: the consumer draws
    /// it through a viewport Vulkan takes, with the scale and offset that carry clip space from the
    /// one to the other. A function that writes `[[viewport_array_index]]` reads the map of the
    /// viewport it selects, from `PushField::ViewportFolds`. A function that stores no position
    /// compiles as without it; so does any other stage.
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
    /// Whether a kernel on a device that binds its buffers
    /// (`DeviceProfile::binds_kernel_buffers`) holds a buffer argument's bind address to the
    /// alignment its loads and stores of 8 or 16 bytes state where that is wider than the
    /// argument's own (4 or 8): a `float *` read through a `float4 *`. Such an access is then one
    /// of 16 bytes, not four of a word, and the slot's `RuntimeFact::AddressAlignment` is that
    /// wider alignment. A bind address Metal takes may miss it, at a multiple of 4: a consumer that
    /// asks for this runs, for a dispatch that binds one so, the kernel lowered again with that
    /// slot in [`word_bound_buffers`](Self::word_bound_buffers), which needs the function. False
    /// (the default), and for every other function: each address is held to its argument's
    /// alignment.
    #[cfg_attr(feature = "serde", serde(default))]
    pub stated_alignments: bool,
    /// Whether a kernel reads its constant-space buffer arguments through uniform buffers of set
    /// 0 where the device binds them so (`DeviceProfile::binds_constant_buffers`): each one the
    /// kernel only reads, in units of 32 bits or wider, with no ordered or atomic access, that no
    /// visible-function table reaches, and that every access reaches at a translation-time
    /// constant offset at or past the argument's address. Such a uniform view's descriptor starts
    /// at the bind address, so the kernel pushes no `PushField::SlotBindOffset` for it and reads it
    /// at constant offsets. A consumer that asks for it runs, for a dispatch that binds such an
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
    /// pipeline) is where the pass renders its slices from the first. The function fetches such
    /// an element as an arrayed image at the layer the fragment renders (Vulkan's `Layer`), as it
    /// fetches any other as a 2D image; a colour it does not read is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub arrayed_fetches: BTreeSet<u32>,
    /// Colour attachments a fragment function reads (`[[color(n)]]`) under the identity domains
    /// through an element holding a 3D view of the level the pass renders depth planes of, whose
    /// first the consumer pushes beside the element: the word's (`PushField::FetchedColor`) bits
    /// 0-17 are the element, and its bits 18-30 the plane. The function fetches such an element at
    /// that plane and the fragment's layer past it (Vulkan's `Layer`); a colour it does not read,
    /// and one of a multisampled pipeline, is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub volume_fetches: BTreeSet<u32>,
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
    /// sampler that may filter linearly records `PrecisionNote::PlaneSampleConversion`, and a
    /// bicubic one sums Metal's texels (`PrecisionNote::BicubicFilterArithmetic`). A slot of another image type or access is ignored.
    #[cfg_attr(feature = "serde", serde(default))]
    pub two_plane_slots: BTreeSet<SlotRef>,
    /// The function may reach a texture of a format Metal holds in two planes through a handle (an
    /// argument buffer's texture, a resource ID), as [`two_plane_slots`](Self::two_plane_slots)
    /// names one at a slot: under the identity domains each texture handle it loads carries
    /// whether its texture is held as its planes, with its format's shape and the surface's range
    /// and matrix, and each read, sample, gather and pixel fetch of a `float` 2D sampled image
    /// through a handle takes Metal's texels where it is; a bicubic sample through a handle is
    /// refused (`Feature::SamplerBicubicFilter`). A function that reaches no
    /// such image through a handle (`StageInterface::handle_float_images`) compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub two_plane_handles: bool,
    /// A texture of [`two_plane_slots`](Self::two_plane_slots), or one the function may reach
    /// under [`two_plane_handles`](Self::two_plane_handles), may be of an `_sRGB` two-plane format
    /// (the twins `metal::format::plane_formats` holds as their planes: 4:2:0, 4:2:2 and 4:4:4, of
    /// 8 and of 10 bits, unpacked), whose texels are the converted colours through the sRGB curve:
    /// each access that reads a two-plane texture's texels tells such a format too and decodes it,
    /// and a sample that may filter linearly filters four of its decoded texels. Without it such a
    /// texture reads as one held in one plane, and without either of the two it changes nothing.
    #[cfg_attr(feature = "serde", serde(default))]
    pub two_plane_srgb: bool,
    /// Texture slots bound to a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, whose image holds
    /// the linear twin's codes
    /// (`metal::format::FormatEmulation::ExtendedRangeUnorm`): under the identity domains each read,
    /// sample and gather of a `float` or `half` sampled colour image at such a slot takes its mapped
    /// colours through the signed sRGB transfer where the slot's resource ID's word names one
    /// (`lower::texture::extended_unorm`). A filtered sample of a 2D or 2D array texture there takes
    /// a filter of the decoded texels in a function of at most 16 of them
    /// ([`xr_srgb_state`](Self::xr_srgb_state)); any other decodes the device's filter of the codes
    /// (`PrecisionNote::SrgbTexelDecode`). A function lowered
    /// without the slot holds no transfer and leaves it out of such a texture's reads. A slot of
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
    /// The function may reach a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` through a handle (an argument buffer's
    /// texture, a resource ID), as [`xr_srgb_slots`](Self::xr_srgb_slots) names one at a slot: under
    /// the identity domains each texture handle it loads carries whether its texture is of either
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
    /// Whether the function may write, through a handle, a texture whose storage element is a view
    /// of its format's storage alias: a format whose storage choice converts or views another
    /// (`metal::format::storage_image_choice`, [`StorageImageChoice::through_alias`]), or one held as
    /// the UNORM codes of its bits (`metal::format::ExtendedRange::of_codes`). Its `float` and
    /// `half` writes through handles then store each texel as a slot under
    /// [`storage_images`](Self::storage_images) or [`extended_range`](Self::extended_range) does,
    /// where the handle's word names such a format (`docs/RESOURCE-ID.md`). A consumer sets it for a
    /// function that makes such a write (`StageInterface::handle_float_writes`) where the program
    /// declares one of such a texture; a function that makes none compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub alias_handles: bool,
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
    /// Whether the function's samples and gathers map the border a sampler reads past the edge of a
    /// texture whose fields it maps ([`no_extended_slots`](Self::no_extended_slots),
    /// [`xr_srgb_slots`](Self::xr_srgb_slots), [`no_extended_handles`](Self::no_extended_handles)
    /// and [`xr_srgb_handles`](Self::xr_srgb_handles) say which): the device blends its border
    /// colour's 0 or 1 in as a code, where Metal blends the colour's value. Under it such a sample
    /// takes a second value through the sampler of another border colour
    /// (`SamplerUse::with_other_border`), whose difference is the border's weight
    /// (`lower::sampler::border`). A consumer sets it for a function whose texture of such a format
    /// a sampler that reads its border may sample; without it that border reads as the device's
    /// code.
    #[cfg_attr(feature = "serde", serde(default))]
    pub extended_borders: bool,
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
    ///   [`arrayed_fetches`](Self::arrayed_fetches) or
    ///   [`volume_fetches`](Self::volume_fetches)) tests bit 31 of its pushed word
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
    /// (`TextureSlot::rows`) with a second form beside the image's: the
    /// texture as rows of its buffer, under the stage's `SpecKey::TextureRows`
    /// (`lower::texture::rows`). Where that constant is false, as it is by default, the rows arms
    /// are dead code at pipeline creation and the module answers as the one compiled without this
    /// input; a function with no such access compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub texture_rows: bool,
    /// The function draws in a pass whose samples lie where the pass puts them
    /// (`setSamplePositions:count:`), which the consumer pushes (`PushField::SamplePositions`): a
    /// fragment function that interpolates at a sample (`interpolate_at_sample`, or a
    /// sample-qualified varying read in the loop over its covered samples) then reads at the
    /// sample's pushed position through `InterpolateAtOffset`, where without this it names the
    /// sample through `InterpolateAtSample`, which Vulkan forbids in a pipeline drawn at custom
    /// sample locations (`VUID-VkGraphicsPipelineCreateInfo-sampleLocationsEnable-01524`,
    /// [`GraphicsState::interpolates_at_sample`](crate::pipeline::GraphicsState::interpolates_at_sample)).
    /// Any other function compiles as without it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub placed_samples: bool,
}

/// How a render pipeline's color attachment holds what its fragment function writes there
/// (`LoweringInputs::held_colors`), as far as it changes the function's words.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeldColor {
    /// The rule of each channel of a float output (red, green, blue, alpha) the function rounds or
    /// blends itself: a half-float channel's under `TextureWriteRoundingMode::NearestEven`
    /// ([`ChannelWrite::FloatNearestEven`]), a two-plane YCbCr attachment's red, green and blue
    /// (the same, or [`ChannelWrite::HalfTowardZero`]), and a 32-bit float shader-blended channel's
    /// ([`ChannelWrite::FloatBlend`]), which reads the destination through its ordered input
    /// attachment. `None` for every other channel, which the function writes as computed. The notes
    /// of a pipeline's own conversions (`PrecisionNote::DeviceColorConversion`,
    /// `PrecisionNote::BlendedWriteRounding`, `PrecisionNote::DeviceNanEncoding`) are its linked
    /// fragment stage's, which link derives from Metal's rules for its attachments.
    pub rules: [Option<ChannelWrite>; 4],
    /// What the attachment's image holds of the output.
    pub form: ColorForm,
    /// The second output (`[[color(n), index(1)]]`) the function writes for a
    /// [`ColorForm::Rotated`] or [`ColorForm::Unorm`] attachment whose blend reads a value no
    /// channel of the image holds where Vulkan's factors read it (Metal's source alpha in a color
    /// factor): per channel of the image, what the output holds there ([`FactorLane`]), which
    /// link's blend reads through Vulkan's `SRC1` factors (`pipeline::rotated_blend`). The function
    /// writes it beside its first output to the attachment, in place of any second output of its
    /// own there, which Metal's blend then does not read; without a first output there it writes
    /// neither.
    pub factors: Option<[FactorLane; 4]>,
    /// The blend the function computes itself (`lower::stage_io::function_blend`): at a
    /// [`ColorForm::Rotated`] or [`ColorForm::XChannel`] attachment whose Vulkan blend would read
    /// [`factors`](Self::factors), or a second output of the function's own, where the pipeline has
    /// no room for one, past color 0 or beside another attachment the function writes; at one whose
    /// equation no Vulkan state gives over the image; and at every [`ColorForm::Raw`] attachment of
    /// a padded format, whose words no device blends. Vulkan then blends nothing there.
    #[cfg_attr(feature = "serde", serde(default))]
    pub blend: Option<FunctionBlend>,
}

/// A blend a fragment function computes at an attachment whose image holds Metal's channels
/// rotated, an RGBX format's green in place of its alpha, or a padded format's words
/// ([`HeldColor::blend`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunctionBlend {
    /// Metal's blend at the attachment.
    pub equation: ExtendedUnormBlend,
    /// Metal's blend at the attachment takes its source, its second source and the blend color
    /// clamped to `[0, 1]`: one that holds normalized codes, but for a padded format's, whose tile
    /// is of `half`s and whose blend clamps none.
    pub normalized: bool,
}

/// What the image of a color attachment holds of the fragment function's output
/// ([`HeldColor::form`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ColorForm {
    /// The output's channels, each where Metal names it.
    #[default]
    Own,
    /// The raw texels of one of Apple's extended-range formats
    /// (`metal::format::ExtendedRange::raw_format`): the function writes it through an output
    /// variable of the raw format's unsigned components and stores the texel Metal stores for its
    /// `float` or `half` output (a `float` rounded to `half` first, nearest even, then encoded as a
    /// kernel write encodes it). A dual-source second output there is stored nowhere: an unblended
    /// write reads none, and a padded format's blend, which the function computes
    /// ([`HeldColor::blend`]), takes it as a value.
    Raw(ExtendedRangeColor),
    /// The UNORM codes of the bits of a `BGR10_XR` format, `BGRA10_XR` or `RGB10A8_2P_XR10`
    /// (`metal::format::FormatEmulation::ExtendedRangeUnorm`): the function writes it through a
    /// `float` output variable of four components, each channel the code Metal stores for its
    /// `float` or `half` output over the code's maximum (red and blue exchanged, `BGR10_XR`'s alpha
    /// 1). It corrects the source for a Vulkan blend of linear codes or computes the blend on
    /// decoded values (`lower::stage_io::extended_unorm_color`).
    Unorm(ExtendedUnormColor),
    /// A word the device renders in place of a format it samples but does not render
    /// (`metal::format::WordAttachment`): the pipeline writes the attachment unblended (or blended
    /// with factors one and zero, added), under a write mask of all of the format's channels or
    /// none, and it is not attachment 0 under alpha-to-coverage; one written under a mask of some
    /// of its channels takes the format's own attachment. The function writes it through an output
    /// variable of the word's unsigned integer, the word Metal stores for its `float` or `half`
    /// output (`ChannelWrite::HalfUnorm`'s rule per channel); a dual-source second output there is
    /// stored nowhere, and a color input of one is `NotImplemented(Format)`.
    Word(metal::format::WordAttachment),
    /// Metal's alpha, red, green and blue in the image's red, green, blue and alpha
    /// (`metal::format::rotated_channels`, `ARGB8Unorm`): the function writes each `float` or
    /// `half` output there, of either dual-source index, rotated
    /// (`metal::format::to_rotated_image`), after Metal's conversion of its channels. An output of
    /// fewer than four lanes there is `NotImplemented(Format)`.
    Rotated {
        /// The image holds Metal's alpha in red alone (`metal::format::alpha_in_red`, `A8Unorm` in
        /// `R8_UNORM`), which the rotation's red is. An output holds Metal's alpha in the image's
        /// alpha lane as well as its red (the image keeps only the red), so alpha to coverage
        /// through attachment 0 reads Metal's alpha as Metal's does; a color input (`[[color(n)]]`)
        /// reads the image's red as Metal's alpha, `(0, 0, 0, r)`, as Metal reads an `A8Unorm`
        /// attachment (probe `a8`'s uses on an M3 Max under macOS 27.0.1), through the input
        /// attachment.
        alpha_in_red: bool,
        /// The attachment's blend is not exact by construction (`pipeline::rotated_blend`):
        /// Vulkan's factors store Metal's channels rotated, which a blend may round one code apart
        /// from Metal's (up to 1,767 of 65,536 tie-heavy texels on Apple's in our probe's sweep),
        /// and the function records `PrecisionNote::RotatedBlendRounding`. False for an attachment
        /// blended under a minimum or a maximum, or by Vulkan factors that are all `ZERO` or `ONE`,
        /// or not blended.
        inexact: bool,
    },
    /// An RGBX attachment takes a four-component floating-point output. The primary output copies
    /// green to X. A blend that needs source alpha gets it separately through `HeldColor::factors`.
    XChannel,
}

impl ColorForm {
    /// Whether the attachment stores an alpha of the function's output, which its blend then
    /// computes: an RGBX one and a padded one of red, or of red and green, store none, and their
    /// blend reads one for it.
    pub(crate) fn stores_alpha(&self) -> bool {
        match self {
            ColorForm::XChannel => false,
            ColorForm::Raw(e) => e.form.channels().contains(metal::ColorWriteMask::ALPHA),
            ColorForm::Own
            | ColorForm::Unorm(_)
            | ColorForm::Word(_)
            | ColorForm::Rotated { .. } => true,
        }
    }
}

impl HeldColor {
    /// The extended-range write of a [`ColorForm::Raw`] attachment.
    pub fn raw(&self) -> Option<ExtendedRangeColor> {
        match self.form {
            ColorForm::Raw(e) => Some(e),
            _ => None,
        }
    }

    /// The write of a [`ColorForm::Unorm`] attachment.
    pub fn unorm(&self) -> Option<ExtendedUnormColor> {
        match self.form {
            ColorForm::Unorm(e) => Some(e),
            _ => None,
        }
    }

    /// The word of a [`ColorForm::Word`] attachment.
    pub fn word(&self) -> Option<metal::format::WordAttachment> {
        match self.form {
            ColorForm::Word(word) => Some(word),
            _ => None,
        }
    }

    /// Whether the fragment function blends a channel itself ([`ChannelWrite::FloatBlend`]).
    pub(crate) fn blends_float(&self) -> bool {
        self.rules.iter().flatten().any(|r| r.is_float_blend())
    }
}

/// How a fragment function writes a color attachment of either `BGR10_XR` format or `BGRA10_XR`
/// ([`ColorForm::Unorm`]), whose image holds the UNORM codes of the format's
/// bits: unblended, each channel is the code Metal stores for the output (a `float` output
/// rounded to `half` first, nearest even, then encoded as a kernel write encodes it) over the
/// code's maximum, which the device's conversion stores as that code. Where the pipeline blends
/// there, the output is clamped first as Metal's blend clamps its source; under a blend that stores
/// the source as it is its codes are written so. The function blends in linear light for
/// `BGR10_XR_sRGB`, for a linear XR blend needing an unavailable second output, and for
/// either linear format's equations outside Vulkan's blend of codes. It fetches and decodes the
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
/// resolved. Under alpha to one, color 0's factors are those of a source alpha of one
/// (`LoweringInputs::opaque_color`).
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
    /// Vulkan's blend of the codes takes the equations that fade by the pipeline's blend constants:
    /// the source times the blend color, or its alpha, and the destination times one minus it,
    /// added, or the two the other way round, of a `BGR10_XR` or `BGRA10_XR` attachment. False
    /// where the blend has none, and where another attachment of the pipeline needs the constants
    /// in another order ([`GraphicsState::blend_color_order`](crate::pipeline::GraphicsState)): the
    /// function then computes them.
    pub by_constants: bool,
    /// Vulkan's blend of the codes would read a factor from a second output of the function's,
    /// which the pipeline has no room for: the attachment is not color 0, or the function writes
    /// another one beside it. The function then computes the blend. False where the blend reads
    /// none.
    pub without_second_output: bool,
}

impl ExtendedUnormBlend {
    /// The blend of color attachment `c`, its placeholders resolved
    /// (`ColorAttachmentDescriptor::specialized`), as the only attachment of its pipeline.
    pub fn of(c: &crate::pipeline::ColorAttachmentDescriptor) -> ExtendedUnormBlend {
        let c = c.specialized();
        let mut blend = ExtendedUnormBlend {
            source_rgb: c.source_rgb_blend_factor,
            destination_rgb: c.destination_rgb_blend_factor,
            rgb_operation: c.rgb_blend_operation,
            source_alpha: c.source_alpha_blend_factor,
            destination_alpha: c.destination_alpha_blend_factor,
            alpha_operation: c.alpha_blend_operation,
            by_constants: false,
            without_second_output: false,
        };
        blend.by_constants = crate::pipeline::extended_blend::fades(c.pixel_format, &blend);
        blend
    }

    /// Whether this blend stores its source as it is at an attachment of `pf`: one and zero,
    /// added, for the color, and for the alpha of a `BGRA10_XR` format (`BGR10_XR` stores no alpha, and
    /// `RGB10A8_2P_XR10` its alpha in its alpha plane, [`stores_alpha`](Self::stores_alpha)).
    pub(crate) fn stores_source(&self, pf: metal::PixelFormat) -> bool {
        use metal::{BlendFactor as F, BlendOperation as O};
        let identity = |src, dst, op| (src, dst, op) == (F::One, F::Zero, O::Add);
        identity(self.source_rgb, self.destination_rgb, self.rgb_operation)
            && (!metal::format::ExtendedRange::alpha_codes(pf) || self.stores_alpha())
    }

    /// This blend with a color that stores its source as it is, its alpha's equation kept.
    pub(crate) fn of_alpha(self) -> ExtendedUnormBlend {
        ExtendedUnormBlend {
            source_rgb: metal::BlendFactor::One,
            destination_rgb: metal::BlendFactor::Zero,
            rgb_operation: metal::BlendOperation::Add,
            ..self
        }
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
/// channels rotated ([`HeldColor::factors`]): a constant, or a channel of its first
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
/// ([`ColorForm::Raw`]), as Metal stores its output there (measured on an
/// Apple M3 Max and an M4): a `float` output is rounded to `half` (nearest
/// even), a `half` one is taken as it is, and the value is stored as a kernel write stores it.
/// Metal blends a padded form's output unclamped. Blending into an extended-range format
/// held raw with an sRGB transfer is not implemented (`lower::fragment::fetch`).
/// Both `BGR10_XR` formats, `BGRA10_XR` and `RGB10A8_2P_XR10` use
/// [`ColorForm::Unorm`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExtendedRangeColor {
    /// The attachment's format.
    pub form: metal::format::ExtendedRange,
    /// The pipeline enables blending at the attachment, one of a form the function does not blend:
    /// a bfloat one, where that is Metal's pipeline error (`InvalidDescriptor(ColorAttachment)`), or
    /// an `_sRGB` twin of Apple's extended-range forms, not implemented (`Unsupported(Format)`). A
    /// padded form's blend is the function's ([`HeldColor::blend`]).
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
    /// The write of an attachment of `form`, whose pipeline enables blending there where
    /// `blended`, at the default `textureWriteRoundingMode`.
    pub fn new(form: metal::format::ExtendedRange, blended: bool) -> ExtendedRangeColor {
        ExtendedRangeColor {
            form,
            blended: blended && !form.padded(),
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
/// `f32` steps either side). [`HeldColor::rules`] holds the three the function computes itself,
/// [`ChannelWrite::FloatNearestEven`], [`ChannelWrite::HalfTowardZero`] and
/// [`ChannelWrite::FloatBlend`]. A channel of any other
/// rule is the device's to convert, and has none there.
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
    /// records as `PrecisionNote::DeviceColorConversion`. The function writes its output as
    /// computed, so `LoweringInputs::held_colors` has no entry that says so.
    Device,
    /// A floating-point channel as [`ChannelWrite::FloatTowardZero`]'s, rounded to nearest even:
    /// a finite value from the midpoint past the largest up to infinity, an infinity kept, a NaN
    /// to the quiet NaN; where unsigned, a negative value to 0. A render pipeline's half-float
    /// channel under `TextureWriteRoundingMode::NearestEven`, and the red, green and blue of a
    /// two-plane YCbCr attachment of 8-bit codes, or of an `_sRGB` twin, a pass renders through its
    /// image of `half`s at either mode (`metal::format::ycbcr_renders`).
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
    /// A half-float channel the function rounds toward zero itself, as
    /// [`ChannelWrite::FloatTowardZero`] states: the red, green and blue of a two-plane YCbCr
    /// attachment of 10-bit codes under Metal's default rounding mode, whose image of `half`s
    /// Metal's tile rounds so (`metal::format::ycbcr_renders`).
    HalfTowardZero,
}

impl ChannelWrite {
    pub(crate) fn is_float_blend(self) -> bool {
        matches!(self, Self::FloatBlend { .. })
    }
}

impl LoweringInputs {
    /// How color attachment `color` holds what the fragment function writes there: the default
    /// where [`held_colors`](Self::held_colors) has no entry.
    pub(crate) fn held(&self, color: u32) -> HeldColor {
        self.held_colors.get(&color).copied().unwrap_or_default()
    }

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
    /// A texture of a 4:4:4 two-plane format held as its planes (`metal::format::plane_formats`),
    /// at a 2D slot a function writes and never reads: the run of level elements the slot's
    /// `PushField::TextureLevelBase` names holds the luma plane's storage view and then the chroma
    /// plane's, and the shader writes each texel's luma code through the first and its Cb and Cr
    /// codes through the second, the codes [`PlaneStore`] names.
    Planes(PlaneStore),
}

/// The codes a write of a texture held as its two planes stores ([`StorageImageClass::Planes`]),
/// each written as its value over 255, which the device converts into the plane's code
/// (`PrecisionNote::DeviceColorConversion`). No Metal counterpart: the texture's pixel format and
/// its IOSurface say them.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PlaneStore {
    /// `RGB8_444_2P`: the texel's green is its luma code, its blue its Cb code and its red its Cr
    /// code.
    Codes,
    /// `YCBCR8_444_2P`: the texel's colour converted by the surface's range and matrix as Metal
    /// stores a pass's texel, in integers (`OwnKernel::YCbCrStore`).
    Converted(YCbCrRange, YCbCrMatrix),
    /// `YCBCR8_444_2P_sRGB`: the same of the colour encoded by Metal's sRGB curve.
    Encoded(YCbCrRange, YCbCrMatrix),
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

    /// The attributes fixed function fetches from a layout `desc` steps per instance or at a
    /// constant step, lowest first.
    pub(crate) fn stepped<'a>(
        &'a self,
        desc: &'a VertexDescriptor,
    ) -> impl Iterator<Item = u32> + 'a {
        let held = |f: &VertexFetch| {
            matches!(
                f,
                VertexFetch::FixedFunction | VertexFetch::SignedFixedFunction
            )
        };
        let fixed = self.attributes.iter().filter(move |(_, f)| held(f));
        fixed.map(|(a, _)| *a).filter(|a| {
            let layout = desc.attributes.get(a);
            layout
                .and_then(|attr| desc.layouts.get(&attr.buffer_index))
                .is_some_and(|l| {
                    matches!(
                        l.step_function,
                        VertexStepFunction::PerInstance | VertexStepFunction::Constant
                    )
                })
        })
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
    /// offset in an element, the step, and the layout's stride where the descriptor fixes it. One
    /// set per bind (`MTLBufferLayoutStrideDynamic`) the shader reads from
    /// `PushField::VertexBufferStride(buffer_index)`. Build it with [`VertexFetch::pulled`],
    /// which canonicalizes the step rate and the stride.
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
        /// The layout's stride where the descriptor fixes it, 0 for `Constant`, whose fetch does
        /// not depend on it; `None` for one set per bind.
        stride: Option<u32>,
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
            stride: match layout.step_function {
                metal::VertexStepFunction::Constant => Some(0),
                _ => layout.stride,
            },
        }
    }
}

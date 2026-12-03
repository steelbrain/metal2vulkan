//! `RuntimeFact` and `Mechanism`.
//!
//! `RuntimeFact` is the single dependency vocabulary: `select` emits facts, the planner supplies
//! their values, and `device::mechanism(fact, profile)` is a total function with one [`Mechanism`]
//! per (fact, profile).

use crate::pipeline::sym::SlotRef;

/// Translation-relevant state that Metal binds at pipeline or encode time.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RuntimeFact {
    /// Metal threads per threadgroup.
    ThreadsPerThreadgroup,
    /// Length of threadgroup-memory argument `index`.
    ThreadgroupMemoryLength { index: u32 },
    /// Every dispatch region's local size must be a multiple of this.
    LocalSizeConstraint { multiple: u32 },
    /// Local sizes are checked against the device's per-axis, total, and subgroup limits.
    LocalSizeLimits,
    /// Grid size and region base of a dispatch.
    DispatchGrid,
    /// GPU-written indirect group counts.
    IndirectGroupCount,
    /// Whether the slot is bound, for slots whose null-ness the shader observes.
    ResourcePresence { slot: SlotRef },
    /// Rasterization sample count.
    SampleCount,
    /// View shape of the texture bound to the slot (cube-as-2D-array).
    ImageViewShape { slot: SlotRef },
    /// How a vertex attribute is fetched (fixed-function or pulled, and the pulled format).
    VertexFetch { attr: u32 },
    /// Stride of a vertex buffer layout.
    VertexBufferStride { layout: u32 },
    /// Base vertex and base instance.
    BaseVertexInstance,
    /// The slot needs a device address (`BufferForm::Psb`).
    DeviceAddresses { slot: SlotRef },
    /// Framebuffer fetch of this color index.
    FramebufferFetch { color: u32 },
    /// The kernel's simdgroups are emulated through workgroup memory: beside its threadgroup arena
    /// it takes `bytes_per_simdgroup` for each of the `⌈N / 32⌉` simdgroups of a threadgroup of `N`
    /// threads, which every dispatch region must fit in `maxComputeSharedMemorySize`. `arena` is
    /// the static part of the threadgroup arena the module declares (`TgShape::static_bytes`),
    /// `None` when it declares none; a declared arena takes whole words and at least
    /// `MIN_ARENA_BYTES` (`lower::simd::workgroup::arena_bytes`).
    SimdgroupEmulation {
        bytes_per_simdgroup: u32,
        arena: Option<u32>,
    },
    /// The render encoder's vertex amplification count, which a stage reads as
    /// `[[amplification_count]]` (`SpecKey::AmplificationCount`).
    AmplificationCount,
    /// The kernel was compiled under `VariantKey::emulated_simdgroups`: its simdgroups run in the
    /// emulated tier whatever tier the profile's subgroups give them, so every threadgroup size
    /// runs, partial simdgroups included. Its plans state the variant.
    EmulatedSimdgroups,
    /// The compute encoder's imageblock size (`setImageblockWidth:height:`,
    /// `SpecKey::ImageblockWidth` and `SpecKey::ImageblockHeight`): the kernel's explicit
    /// imageblock takes `cell_bytes` of the threadgroup's Workgroup memory per pixel, after its
    /// threadgroup arena.
    ImageblockSize { cell_bytes: u32 },
    /// The vertex function writes `[[render_target_array_index]]`, which selects a slice only
    /// in a render pass whose `renderTargetArrayLength` is at least 2: it reads the length from
    /// `PushField::RenderTargetArrayLength`, which the binder writes per draw, and stores `Layer`
    /// as 0 for an index at or past it, where Metal renders the pass's first layer, so in a pass of
    /// at most one layer every index renders slice 0. `layer_dropped` states that it was compiled
    /// to draw one amplification at a time in a pass of one layer
    /// (`LoweringInputs::amplification_draws`, not layered), which writes no `Layer`.
    RenderTargetArrayLength { layer_dropped: bool },
    /// The kernel reads the compute encoder's stage-in region (`setStageInRegion:`): a
    /// `[[stage_in]]` attribute stepping by thread position clamps its element to the region and
    /// adds the region's origin, and `[[grid_origin]]`/`[[grid_size]]` read the region
    /// (`PushField::StageInRegion`).
    StageInRegion,
    /// The kernel fetches `[[stage_in]]` attributes from the buffer at Metal buffer index
    /// `layout` at the stride the encoder binds it with (`setBuffer:offset:attributeStride:
    /// atIndex:` and its forms), its stage-input layout being `MTLBufferLayoutStrideDynamic`: the
    /// binder writes the bound stride into `PushField::StageInStride`, or 0 for a buffer bound
    /// without one, as Metal reads it (`MTLAttributeStrideStatic` is its low 32 bits). A layout of a fixed stride reads its own, compiled in,
    /// whatever the bind's, and records nothing.
    StageInStride { layout: u32 },
    /// The kernel is a tile function (`Device::compile_tile_pipeline`): a dispatch covers the
    /// render pass's render area (`renderTargetWidth` and `renderTargetHeight`,
    /// `SpecKey::RenderAreaWidth` and `SpecKey::RenderAreaHeight`) in tiles of the pass's tile
    /// size, one threadgroup per tile, and stages the color attachments it reaches through the
    /// threadgroup's imageblock. A layered pass is not modeled.
    TileFunction,
    /// The tile function stages color attachment `color` as a storage image of pixel format
    /// `format` (`LoweringInputs::tile_attachments`): its texel conversions and declared image
    /// format are that format's. The binder views the attachment in that format's staging format
    /// (`WriteSource::TileAttachment`), and a tile pipeline whose descriptor gives the attachment
    /// another format is `InvalidDescriptor(ColorAttachment)`.
    TileAttachmentFormat {
        color: u32,
        format: crate::metal::PixelFormat,
    },
    /// The function's texels at the storage texture bound to the slot take the numeric type
    /// (signed or unsigned) of its pixel format, which nothing in the function states: an integer
    /// imageblock slice element spells no signedness, and no other operation on the slot names
    /// one. The type is the slot's `StorageImageChoice` input (`StorageImageChoice::numeric` where
    /// the choice declares no format), so the binder keys the slot's choice even where a formatless
    /// declaration would serve its format.
    StorageTextureNumericType { slot: SlotRef },
    /// The function reads the texture bound to the slot (a texture or texture buffer) under the
    /// in-shader read check and uses the texel's alpha: Metal's out-of-bounds read is the zero
    /// texel with the pixel format's missing alpha read as 1 (MSL 4.1 sections 2.9.1 and 6.13),
    /// so the shader takes that alpha from `SpecKey::OutOfBoundsAlpha`, which the binder sets from
    /// the bound texture's pixel format.
    OutOfBoundsAlpha { slot: SlotRef },
    /// The function reads the mipmap level count of the storage texture bound to the slot
    /// (`PushField::TextureLevels`): Metal's `get_num_mip_levels` on a `write` or `read_write`
    /// texture, which a storage image cannot query (`OpImageQueryLevels` needs a sampled image),
    /// and the bound of the slot's level views. The binder writes the bound texture's
    /// `mipmapLevelCount`, and 0 where it binds a neutral.
    StorageTextureLevels { slot: SlotRef },
    /// The slot's binding is an array of single-level storage views: element `i` views level `i` of
    /// the bound texture (all its layers), and every element past its last level the neutral of the
    /// declared type. A storage access reaches its view's base level only, so a read, write, or
    /// size query at a level other than the constant 0 indexes the array by the level. The array
    /// holds as many elements as a texture of the slot's type can have levels on the device; the
    /// binder refuses a texture with more.
    StorageTextureLevelViews { slot: SlotRef },
    /// The function observes the residency of its reads, samples, or gathers of the texture
    /// bound to the slot: bit 0 of their `{T, i8}` status word, MSL's
    /// `sparse_color::resident()`. Whether that texture is sparse is a fact of the bound texture
    /// (`MTLTexture.isSparse`, `bind::TextureFacts::sparse`). A texture that is not sparse is
    /// resident everywhere, and the status word Metal returns for it is compiled in, exact on
    /// every device. `sparse_arm`: the module also answers a sparse texture, with the device's
    /// sparse residency (`OpImageSparse*` and `OpImageSparseTexelsResident` under
    /// `shaderResourceResidency`), selected by `SpecKey::SparseTexture`. Without it a sparse
    /// texture at the slot is refused (`Unsupported`): naming
    /// `shaderResourceResidency` where the device lacks it, `NotImplemented` where one of the
    /// slot's accesses has no sparse form (a bicubic sample), and `NotRepresentable` where the
    /// function updates the slot atomically (`SparseTextureWrites`). A slot the function writes
    /// takes either arm, its writes dropped.
    ///
    /// `tile_map` (on every device): where the slot's type has a tile map (a single-sample 2D, 2D
    /// array or 3D color texture) and each observed access names its texels, the module answers a
    /// sparse texture from the slot's tile map instead (`ResourceKind::TileMap`,
    /// `pipeline::tile_map`), selected by the same `SpecKey::SparseTexture`: each access is the
    /// plain one, its residency the bits of the tiles it reads (for a sample or gather, the texels
    /// Metal's footprint rule counts), and a read of a texel that is not resident Metal's unmapped
    /// value, the out-of-bounds texel. At most one of `sparse_arm` and `tile_map` holds:
    /// `sparse_arm` only where the slot has no tile map. With neither, the binder refuses a sparse
    /// texture at the slot as above (an access the tile map does not answer on a device without
    /// `shaderResourceResidency`: a filtered sample or a gather outside Metal's measured rule, or a
    /// slot updated atomically).
    SparseTexture {
        slot: SlotRef,
        sparse_arm: bool,
        tile_map: bool,
    },
    /// The function reads the instance count of the instance acceleration structure bound at the
    /// buffer slot (`get_instance_count()`, `PushField::InstanceCount`): no Vulkan instruction
    /// reads a structure's instance count, and the consumer that built the Metal structure knows
    /// it, so the binder writes the count of the structure bound at the slot, and 0 for an unbound
    /// slot (the structure of no instances the binder stands in for one). A slot read only this way needs no acceleration-structure descriptor, so no ray
    /// tracing feature.
    AccelerationStructureInstanceCount { slot: SlotRef },
    /// The kernel's predicated walk votes in a workgroup word of its own
    /// (`lower::simd::divergent::VOTE_BYTES`, 4 bytes beside its threadgroup arena): it runs a
    /// workgroup barrier that part of the workgroup skips in the source in every invocation, and
    /// a loop holding one iterates while any invocation is still in it. The planner counts the word
    /// with the arena's static part and `[[threadgroup(n)]]` lengths against
    /// `maxComputeSharedMemorySize`, and the reflected static threadgroup length includes it. A
    /// kernel in the emulated tier votes in its scratch instead
    /// (`RuntimeFact::SimdgroupEmulation`).
    PredicationVote,
    /// The vertex function writes `[[viewport_array_index]]`, which selects a viewport only below
    /// the render encoder's viewport count (`setViewports:count:`): Metal draws a primitive whose
    /// index is at or past the count through viewport 0, so the function stores `ViewportIndex`
    /// as 0 there, reading the count from `PushField::ViewportCount`, which the consumer writes per
    /// draw.
    ViewportCount,
    /// The tile function aliases an explicit imageblock onto its implicit one
    /// (`air.alias_implicit_imageblock`), of `data_size` bytes (`air.imageblock_data_size`): a
    /// tile pipeline state's `imageblockSampleLength`, which Metal answers with that size
    /// whatever the attachments pack to (measured on an M3 Max and an M4). Nothing on the device
    /// depends on it.
    AliasedImageblock { data_size: u32 },
    /// The stage recurses through visible functions on a call stack sized for its pipeline's
    /// `maxCallStackDepth` for it, `depth` (`LoweringInputs::max_call_stack_depth`, at least 1):
    /// a compute or tile pipeline's, or a render pipeline's vertex or fragment depth. A
    /// `StageSource::Compiled` stage serves only a pipeline of that depth for it
    /// (`InvalidDescriptor(MaxCallStackDepth)` otherwise); a `Function` stage is compiled under
    /// its pipeline's. Nothing on the device reads it.
    CallStackDepth { depth: u32 },
    /// The kernel was compiled as the kernel of a compute pipeline of OpenCL mode
    /// (`LoweringInputs::open_cl_mode`): it takes the three hidden buffers at indices 0 to 2 and
    /// its own buffer-indexed arguments 3 past their indices. A `StageSource::Compiled` kernel
    /// serves only a pipeline of the mode it was compiled in (`InvalidDescriptor(OpenClMode)`
    /// otherwise); a `Function` kernel is compiled under its pipeline's. Nothing on the device
    /// reads it.
    OpenClMode,
    /// The kernel of OpenCL mode has a 1D image (an `image1d_t` or `image1d_array_t`, which the AIR
    /// declares `texture1d` or `texture1d_array`) at the slot, which it reads as the 2D texture of
    /// height 1, or the 2D array texture, Apple's OpenCL binds for it. A 1D or 1D array texture
    /// bound there instead, which Apple's OpenCL never binds, joins the plan's variant
    /// (`VariantKey::open_cl_lines`, `LoweringInputs::open_cl_lines`), under which the kernel
    /// declares the slot as that 1D texture and reads it: each read, sample and size query answers
    /// the 1D texture's values, of the layer an array access names, as a Radeon Pro 5300M (macOS
    /// 26.7.1) answers. Any other texture bound there leaves the variant. Under the identity
    /// domains a kernel states no such fact and has no such variant: it reads each 1D image as the
    /// 2D texture, and the consumer refuses a 1D texture bound for it, whose read Metal does not
    /// define (an M3 Max reads texel 0 at every coordinate, an Intel UHD Graphics 630 layer 0 of an
    /// array).
    OpenClLineTexture { slot: SlotRef },
    /// The kernel's only simdgroup semantics are the barriers its lockstep order took
    /// (`lower::simd::lockstep`), on a flattened tier, and they order only pairs whose threads meet
    /// where a simdgroup spans two rows of its threadgroup (`Lockstep::rows`). A dispatch region
    /// of one row runs on the planned pipeline whatever its width, without whole subgroups, where
    /// no pair meets; any other region keeps the tier's whole subgroups or emulated simdgroups.
    RowLockstep,
    /// The kernel was compiled under `VariantKey::flat_grid` (`LoweringInputs::flat_grid`): it
    /// runs any grid in threadgroups of its own size, reading the grid from the 32-byte region
    /// record at its `PushField::ReplayRegionAddress`, which a preprocess writes beside the
    /// dispatch's group counts. Its plans state the variant.
    FlatGrid,
    /// The kernel was compiled under `VariantKey::call_threadgroups`
    /// (`LoweringInputs::call_threadgroups`), with `FlatGrid`: it runs a one-row grid in the
    /// call's threadgroups of one row, its invocations counting their threads in its simdgroups'
    /// lane order. Its plans state the variant.
    CallThreadgroups,
    /// The tile function reads its threadgroup argument `index` (`[[threadgroup(index)]]`):
    /// memory of its tile that the render pass keeps across its tile dispatches, at the offset
    /// and in the tile memory the encoder sets (`setThreadgroupMemoryLength:offset:atIndex:` and
    /// the pass's `threadgroupMemoryLength`). The consumer
    /// specializes `SpecKey::TgOffset(index)`, `SpecKey::TileThreadgroupLength` and
    /// `SpecKey::TileGridWidth`, binds the pass's `SyntheticBinding::TileMemory`, and refuses an
    /// index the encoder did not set. A fragment
    /// function's threadgroup arguments are the same memory: its draws read and write it in the
    /// buffer, at its tile, which `SpecKey::ImageblockWidth` and `SpecKey::ImageblockHeight` (the
    /// pass's tile size) place.
    TileThreadgroupMemory { index: u32 },
    /// The function reads texture buffer slot `slot` (not as `ulong` texels), and applies the
    /// bound texture buffer's swizzle to each read under the slot's `SpecKey::TextureSwizzle`
    /// specialization: Metal returns each channel from the source the swizzle names, a missing
    /// channel and an out-of-bounds texel included (Apple M4 and M3 Max). The binder specializes
    /// it, and refuses a swizzled texture buffer at a slot whose stage reads texels without this
    /// fact, as `ulong` ones (`Unsupported { feature: TextureSwizzle }`); a slot only queried or
    /// written binds one. Under `LoweringInputs::swizzled_storage` the function states it too for a
    /// storage slot it reads or writes texels of: it applies the bound texture's swizzle to each
    /// read and undoes it on each write; and for an extended-range sampled slot of it, whose
    /// decoded texels its reads, samples and gathers swizzle, and a packed normalized sampled slot
    /// of it, whose converted texels they swizzle.
    TextureSwizzle { slot: SlotRef },
    /// The tile function declares an explicit imageblock that stands alone (no implicit one
    /// beside it, and not aliased onto one), of `data_size` bytes (`air.imageblock_data_size`)
    /// whose layout aligns to `alignment` (`air.arg_type_align_size`). Its cells are the render
    /// pass's imageblock storage (`SyntheticBinding::Imageblock`), which the consumer keeps for
    /// the pass: a dispatch whose plan writes `WriteSource::Imageblock` binds it, and the pass's
    /// dispatches share it by its bytes. With the color attachments it gives the tile pipeline state's
    /// `imageblockSampleLength` as a fragment function's explicit imageblock does (measured on an
    /// M4).
    TileImageblock { data_size: u32, alignment: u32 },
    /// The vertex function was compiled under `VariantKey::amplification_draws`
    /// (`LoweringInputs::amplification_draws` of these fields): its pipeline draws each vertex
    /// amplification as a draw of its own, amplification-major as Metal renders them (a Metal probe
    /// on the M3 Max and an M4), and reads the amplification and its view mapping's offsets from
    /// `PushField::AmplificationId`, `AmplificationLayerOffset` and `AmplificationViewportOffset`,
    /// which the binder writes before each of those draws. With `layered` it writes `Layer` (the
    /// pass has at least two layers), and with `viewports` it writes `ViewportIndex` where it
    /// writes no viewport index of its own (a mapping offsets the viewport). Its plans state the
    /// variant the shape's amplification asks for.
    AmplificationDraws { layered: bool, viewports: bool },
    /// The kernel was compiled under `VariantKey::folded_groups`
    /// (`LoweringInputs::folded_groups`): it runs a threadgroup dispatch of its own threadgroup
    /// size whose group counts it reads from the 32-byte region record at its
    /// `PushField::ReplayRegionAddress`, which a preprocess writes beside the dispatch's group
    /// counts, folded within the device's limits. Its plans state the variant.
    FoldedGroups,
    /// The vertex or fragment function was compiled under `VariantKey::replay_bindings`
    /// (`LoweringInputs::replay_bindings`): every buffer it reads is in the slot table at its
    /// stage's `PushField::RootTableAddress`, which a draw replay's preprocess writes per
    /// replayed command. Its plans state the variant.
    ReplayBindings,
    /// The vertex function was compiled under `VariantKey::merged_draws`
    /// (`LoweringInputs::merged_draws`): it runs a merged draw replay's corners, reading its
    /// command, vertex, instance and slot table from the header at its
    /// `PushField::MergedDrawAddress` (`bind::replay`'s `merged.rs`). Its plans state the variant.
    MergedDraws,
    /// The fragment function was compiled under `VariantKey::zeroed_colors`
    /// (`LoweringInputs::zeroed_colors`): it writes zero to color attachment `color`, of pixel
    /// format `format`, which its Metal pipeline lacks and the pass has, as plain Metal stores
    /// zero bytes there at every sample a draw covers.
    ZeroedColor {
        color: u32,
        format: crate::metal::PixelFormat,
    },
    /// The fragment function was compiled under `LoweringInputs::dropped_colors` holding
    /// `color`: it keeps no output at that color attachment, which the render pass lacks and
    /// whose writes plain Metal drops. A draw whose pass has the attachment takes the variant
    /// without it.
    DroppedColor { color: u32 },
    /// The fragment function was compiled under `VariantKey::depth_clamp_range`
    /// (`LoweringInputs::depth_clamp_range`) and writes its depth: it clamps that depth to the
    /// draw's depth clamp range itself, read from `PushField::DepthClampRange`, which the consumer
    /// writes, a negative NaN storing 0 as Metal's does.
    DepthClampRange,
    /// The fragment function was compiled under `VariantKey::rotated_weights`
    /// (`LoweringInputs::rotated_weights`) and reads `[[barycentric_coord]]`: it takes Metal's
    /// weights back from a triangle drawn with Metal's last vertex first.
    RotatedWeights,
    /// The function reads visible-function tables by their resource ids: the snapshot cannot hold
    /// a listed table whose words pass `maxStorageBufferRange`, so the plan of a shape whose tables
    /// may pass it
    /// (`FunctionTablesShape::bytes_class`) asks for the variant that reads every table's words
    /// through its device address (`VariantKey::addressed_function_tables`). `addressed` states
    /// that this compile is that variant.
    FunctionTableRange { addressed: bool },
    /// The tile function reads a builtin whose answer depends on its pipeline's
    /// `threadgroupSizeMatchesTileSize` (its threads per threadgroup, simdgroups or quadgroups
    /// per threadgroup or their `dispatch_` forms, its position in the grid, the threads per
    /// grid, or its thread or quadgroup index in the threadgroup), and was compiled under
    /// `tile_sized`, that flag (`LoweringInputs::threadgroup_size_matches_tile_size`). With
    /// `tile_sized` the consumer runs each dispatch with the pass's tile, its imageblock size,
    /// as Metal's threadgroup in every region (`MultiRegion` 1),
    /// the threads per tile its workgroups; a tile pipeline whose descriptor gives the flag the
    /// other value is `InvalidDescriptor(TileThreadgroupSize)`.
    TileThreadgroup { tile_sized: bool },
    /// An object function's `[[threadgroup(n)]]` arguments, whose lengths the render encoder sets
    /// (`setObjectThreadgroupMemoryLength:atIndex:`), each a `ThreadgroupMemoryLength`: the
    /// static part of its threadgroup arena (`memory::arena::TgShape::static_bytes`) and its
    /// payload's bytes (`lower::mesh::payload_extent`), beside which the binder places the
    /// lengths, each rounded up to 16, and checks the total against the object stage's workgroup
    /// memory limit (`lower::mesh::stage_workgroup_limit`).
    ObjectThreadgroupArena {
        static_bytes: u32,
        payload: Option<u32>,
    },
    /// The render pipeline was compiled under `VariantKey::quad_primitive_ids`, and its fragment
    /// function reads `[[primitive_id]]` from Vulkan's `PrimitiveId` shifted right by one
    /// (`LoweringInputs::quad_primitive_ids`): for a draw of Metal's private quads or quad strip,
    /// listed as two triangles a quad.
    QuadPrimitiveIds,
    /// The render pipeline was compiled under `VariantKey::private_list`, and its vertex function
    /// runs the consumer's list of one of Metal's private primitive types in the pulled list form
    /// (`LoweringInputs::private_list`): its index and Metal's base vertex read at
    /// `PushHole::CaptureIndexAddress`, each list position run once.
    PrivateList,
    /// The object function runs a partial threadgroup of a `drawMeshThreads` as Metal does
    /// (`lower::dispatch`'s partial object threadgroups): where its `DispatchRegion` (or a folded
    /// variant's region record) carries `lower::dispatch::NONUNIFORM`, it answers its
    /// threadgroup's threads, `min(L, threads_per_grid − position · L)` per axis, and its
    /// invocations past them run none of the body: they return before it, or, in a body that
    /// holds a workgroup barrier, walk it predicated, never live, to each barrier. Recorded for
    /// every object function but one whose barriers are uniform and whose predicated walk's vote
    /// word does not fit its workgroup memory; the binder refuses a draw that leaves a partial
    /// object threadgroup of that one (`NotImplemented(MeshShading)`).
    PartialObjectThreadgroups,
    /// The function reads the texture bound to the slot through a sampler whose addressing may
    /// read the border texel (Metal 4.1 `read(sampler s, ...)`): that texel is the border color in
    /// the bound pixel format's channels, through the texture's swizzle, which the shader takes from
    /// `SpecKey::BorderTexels`, which the binder sets from the bound texture.
    BorderTexels { slot: SlotRef },
    /// The render pipeline was compiled under `VariantKey::region_viewports`, and its vertex
    /// function stores `ViewportIndex` as `DrawIndex` (`LoweringInputs::region_viewports`): each
    /// draw of a multi-draw renders through the viewport and scissor at its index, the runtime's
    /// draw of a rasterization-rate-mapped pass's regions several at a time.
    RegionViewports,
    /// The kernel was compiled under `VariantKey::partial_threadgroups`
    /// (`LoweringInputs::partial_threadgroups`): where its `DispatchRegion` carries
    /// `lower::dispatch::NONUNIFORM`, its last threadgroup along an axis runs only Metal's
    /// partial threadgroup's threads, so a `dispatchThreads` grid that is not a whole number of
    /// threadgroups runs at the call's threadgroup size alone. Its plans state the variant, and
    /// plan such a dispatch so.
    PartialThreadgroups,
    /// Under the identity domains, the buffer slot's address, its buffer's `gpuAddress` plus the
    /// bind offset, is a multiple of `align` (2, 4, 8 or 16): its argument's alignment
    /// (`air.arg_type_align_size`, at most 16). Metal's API validation refuses a bind offset that
    /// is not a multiple of it ("must be a multiple of 4 but was set to 2" for a `uint *` argument,
    /// `probes/vector_access_placement.m` in the conformance crate), and the runtime refuses a
    /// dispatch at such an address. Where `align` is at least 4 the function reaches the slot from
    /// that address as it is: no access rounds it to a word, and an 8- or 16-byte access at an
    /// offset proven a multiple of its size is one `uvec2` or `uvec4`.
    AddressAlignment { slot: SlotRef, align: u32 },
    /// The kernel's partial-threadgroups variant (`RuntimeFact::PartialThreadgroups`) runs its
    /// grid in tiles: a kernel that does not observe its threadgroup partition, on a profile that
    /// tiles such a kernel's grid (`Device::from_queries`') under the identity domains. Where its
    /// region's `MultiRegion` is 1, its workgroup of `pipeline::GRID_TILE_THREADS` threads is one
    /// tile of the grid, whose power-of-two sides the region's nominal size gives
    /// (`pipeline::grid_tile`); where it is 0, the kernel runs at its pipeline's size. Under
    /// either, where the region is flagged `lower::dispatch::NONUNIFORM`, which a runtime sets for
    /// a grid its workgroups do not divide, an invocation past the region's grid returns before the
    /// body; an unflagged region runs no test of the grid's edge. Its plans run a `dispatchThreads`
    /// grid in such tiles, flagged where the tile does not divide it.
    GridTiles,
    /// The kernel's private memory past the floor every device holds
    /// (`device::function_storage::FLOOR`) lives in memory the runtime owns: a slot of
    /// `slot_bytes` (a multiple of 16) for each invocation of a dispatch, at the address it pushes
    /// (`PushField::PrivateArenaAddress`, which says which slot an invocation takes). A dispatch
    /// whose invocations' slots pass what the runtime keeps runs as several dispatches, each of
    /// them in its own slots' memory or ordered after the last one that used it. The kernel's own
    /// bytes decide it, never a device fact.
    PrivateArena { slot_bytes: u32 },
    /// The fragment function writes `[[stencil]]` on a profile without
    /// `VK_EXT_shader_stencil_export` (`FragmentCaps::stencil_export`): it stores no stencil
    /// reference, and keeps a fragment only where its output's low 8 bits hold the bit
    /// `PushField::StencilBit` names, every fragment at 8 or more. The consumer draws each draw of
    /// its pipeline first at 8, under the draw's own depth-stencil state but a reference of 0 on
    /// both faces; then at each bit `k` of the stencil write masks of the faces whose operations
    /// include `Replace`, under a reference of 255, each face's write mask cut to bit `k`, its
    /// `Replace` operations kept and its others `Keep`, and no depth write; and, where the state
    /// writes depth under a compare other than `Always` and `Never`, the first draw writes none
    /// and a last one at 8 writes it under stencil write masks of 0. Under a stencil compare of
    /// `Always` or `Never` on both faces that stores Metal's values, but where fragments of one
    /// draw meet at a sample (`PrecisionNote::StencilOutputOverlap`). The function writes no color
    /// and no memory, and its pipeline is no mesh pipeline and is not made for indirect command
    /// buffers, so each draw takes the repeats; anything else refuses the output
    /// (`Feature::StencilExport`).
    StencilBitDraws,
    /// The kernel reaches its buffer arguments through set 0's storage buffers
    /// (`DeviceProfile::binds_kernel_buffers`), whose accesses the module does not check: the
    /// consumer makes its pipeline with `VkPipelineRobustnessCreateInfo` naming robust buffer
    /// access 2 for storage buffers (its other members the device default), and binds each slot's
    /// buffer over that buffer alone, from its first byte rounded down to
    /// `max(minStorageBufferOffsetAlignment, 16)` through its last (`docs/API.md` section 5). A
    /// read outside the range then reads zero and a write there changes nothing.
    RobustStorageBuffers,
}

impl RuntimeFact {
    /// The fact's variant name, such as `"ImageblockSize"`: what a refusal names when the
    /// runtime does not supply the fact, without its fields.
    pub fn name(self) -> &'static str {
        match self {
            RuntimeFact::ThreadsPerThreadgroup => "ThreadsPerThreadgroup",
            RuntimeFact::ThreadgroupMemoryLength { .. } => "ThreadgroupMemoryLength",
            RuntimeFact::LocalSizeConstraint { .. } => "LocalSizeConstraint",
            RuntimeFact::LocalSizeLimits => "LocalSizeLimits",
            RuntimeFact::DispatchGrid => "DispatchGrid",
            RuntimeFact::IndirectGroupCount => "IndirectGroupCount",
            RuntimeFact::ResourcePresence { .. } => "ResourcePresence",
            RuntimeFact::SampleCount => "SampleCount",
            RuntimeFact::ImageViewShape { .. } => "ImageViewShape",
            RuntimeFact::VertexFetch { .. } => "VertexFetch",
            RuntimeFact::VertexBufferStride { .. } => "VertexBufferStride",
            RuntimeFact::BaseVertexInstance => "BaseVertexInstance",
            RuntimeFact::DeviceAddresses { .. } => "DeviceAddresses",
            RuntimeFact::FramebufferFetch { .. } => "FramebufferFetch",
            RuntimeFact::SimdgroupEmulation { .. } => "SimdgroupEmulation",
            RuntimeFact::AmplificationCount => "AmplificationCount",
            RuntimeFact::EmulatedSimdgroups => "EmulatedSimdgroups",
            RuntimeFact::ImageblockSize { .. } => "ImageblockSize",
            RuntimeFact::RenderTargetArrayLength { .. } => "RenderTargetArrayLength",
            RuntimeFact::StageInRegion => "StageInRegion",
            RuntimeFact::StageInStride { .. } => "StageInStride",
            RuntimeFact::TileFunction => "TileFunction",
            RuntimeFact::TileAttachmentFormat { .. } => "TileAttachmentFormat",
            RuntimeFact::StorageTextureNumericType { .. } => "StorageTextureNumericType",
            RuntimeFact::OutOfBoundsAlpha { .. } => "OutOfBoundsAlpha",
            RuntimeFact::StorageTextureLevels { .. } => "StorageTextureLevels",
            RuntimeFact::StorageTextureLevelViews { .. } => "StorageTextureLevelViews",
            RuntimeFact::SparseTexture { .. } => "SparseTexture",
            RuntimeFact::AccelerationStructureInstanceCount { .. } => {
                "AccelerationStructureInstanceCount"
            }
            RuntimeFact::PredicationVote => "PredicationVote",
            RuntimeFact::ViewportCount => "ViewportCount",
            RuntimeFact::AliasedImageblock { .. } => "AliasedImageblock",
            RuntimeFact::CallStackDepth { .. } => "CallStackDepth",
            RuntimeFact::OpenClMode => "OpenClMode",
            RuntimeFact::OpenClLineTexture { .. } => "OpenClLineTexture",
            RuntimeFact::RowLockstep => "RowLockstep",
            RuntimeFact::FlatGrid => "FlatGrid",
            RuntimeFact::CallThreadgroups => "CallThreadgroups",
            RuntimeFact::TileThreadgroupMemory { .. } => "TileThreadgroupMemory",
            RuntimeFact::TextureSwizzle { .. } => "TextureSwizzle",
            RuntimeFact::TileImageblock { .. } => "TileImageblock",
            RuntimeFact::AmplificationDraws { .. } => "AmplificationDraws",
            RuntimeFact::FoldedGroups => "FoldedGroups",
            RuntimeFact::ReplayBindings => "ReplayBindings",
            RuntimeFact::MergedDraws => "MergedDraws",
            RuntimeFact::ZeroedColor { .. } => "ZeroedColor",
            RuntimeFact::DroppedColor { .. } => "DroppedColor",
            RuntimeFact::DepthClampRange => "DepthClampRange",
            RuntimeFact::RotatedWeights => "RotatedWeights",
            RuntimeFact::FunctionTableRange { .. } => "FunctionTableRange",
            RuntimeFact::TileThreadgroup { .. } => "TileThreadgroup",
            RuntimeFact::ObjectThreadgroupArena { .. } => "ObjectThreadgroupArena",
            RuntimeFact::QuadPrimitiveIds => "QuadPrimitiveIds",
            RuntimeFact::PrivateList => "PrivateList",
            RuntimeFact::PartialObjectThreadgroups => "PartialObjectThreadgroups",
            RuntimeFact::BorderTexels { .. } => "BorderTexels",
            RuntimeFact::RegionViewports => "RegionViewports",
            RuntimeFact::PartialThreadgroups => "PartialThreadgroups",
            RuntimeFact::AddressAlignment { .. } => "AddressAlignment",
            RuntimeFact::GridTiles => "GridTiles",
            RuntimeFact::PrivateArena { .. } => "PrivateArena",
            RuntimeFact::StencilBitDraws => "StencilBitDraws",
            RuntimeFact::RobustStorageBuffers => "RobustStorageBuffers",
        }
    }
}

/// How a profile honors one runtime fact.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Mechanism {
    /// Same SPIR-V; the value is a specialization constant.
    Specialization,
    /// Different SPIR-V; a separate per-function compile (`LowerInputs`).
    Variant,
    /// A per-draw push-constant field.
    PushConstant,
    /// Vulkan dynamic state.
    DynamicState,
    /// Dynamic state for fixed-function vertex layouts, a push field for pulled ones.
    DynamicStateOrPushConstant,
    /// A Vulkan builtin (e.g. base vertex with `shaderDrawParameters`).
    Builtin,
    /// Checked by the planner; a violation is a `BindError`.
    PlanTimeCheck,
    /// Realized by the binder's view choice; no shader change.
    BinderView,
    /// Part of the `LowerInputs` key projection; the rest is link-time state.
    KeyProjection,
    /// `NumWorkgroups` for single-region dispatches, push fields for multi-region ones.
    RegionSelected,
    /// Graphics state plus the render-pass contract.
    RenderPassContract,
    /// Nothing is needed on this profile.
    None,
    /// Static pipeline state for fixed-function layouts (no dynamic stride on the profile), a
    /// push field for pulled ones.
    PipelineStateOrPushConstant,
    /// Static pipeline state the consumer states as it makes the pipeline
    /// (`VkPipelineRobustnessCreateInfo`).
    PipelineState,
}

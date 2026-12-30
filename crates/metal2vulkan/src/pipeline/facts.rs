//! [`RuntimeFact`]: what a consumer does for a pipeline at its creation or its draws and
//! dispatches that the pipeline's interface does not say. What the interface names (a push field, a
//! specialization constant, a descriptor, a built-in, a pulled attribute) is no fact beside it.

use crate::metal::PrimitiveType;
use crate::pipeline::sym::{SlotRef, Stage};

/// A need of a pipeline that none of its push fields, specialization constants, descriptors and
/// built-ins states.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RuntimeFact {
    /// Every dispatch region's local size must be a multiple of this.
    LocalSizeConstraint { multiple: u32 },
    /// View shape of the texture bound to the slot (cube-as-2D-array).
    ImageViewShape { slot: SlotRef },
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
    /// The compute encoder's imageblock size (`setImageblockWidth:height:`,
    /// `SpecKey::ImageblockWidth` and `SpecKey::ImageblockHeight`): the kernel's explicit
    /// imageblock takes `cell_bytes` of the threadgroup's Workgroup memory per pixel, after its
    /// threadgroup arena.
    ImageblockSize { cell_bytes: u32 },
    /// The kernel is a tile function (`Device::compile_tile_pipeline`): a dispatch covers the
    /// render pass's render area (`renderTargetWidth` and `renderTargetHeight`) in tiles of the
    /// pass's tile size, one threadgroup per tile. A layered pass is not modeled.
    TileFunction,
    /// The function's texels at the storage texture bound to the slot take the numeric type
    /// (signed or unsigned) of its pixel format, which nothing in the function states: an integer
    /// imageblock slice element spells no signedness, and no other operation on the slot names
    /// one. The type is the slot's `StorageImageChoice` input (`StorageImageChoice::numeric` where
    /// the choice declares no format), so the consumer keys the slot's choice even where a
    /// formatless declaration would serve its format.
    StorageTextureNumericType { slot: SlotRef },
    /// The function reads the instance count of the instance acceleration structure bound at the
    /// buffer slot (`get_instance_count()`, `PushField::InstanceCount`): no Vulkan instruction
    /// reads a structure's instance count, and the consumer that built the Metal structure knows
    /// it, so the consumer writes the count of the structure bound at the slot, and 0 for an
    /// unbound slot (the structure of no instances the consumer stands in for one). A slot read
    /// only this way needs no acceleration-structure descriptor, so no ray tracing feature.
    AccelerationStructureInstanceCount { slot: SlotRef },
    /// The kernel's predicated walk votes in a workgroup word of its own
    /// (`lower::simd::divergent::VOTE_BYTES`, 4 bytes beside its threadgroup arena): it runs a
    /// workgroup barrier that part of the workgroup skips in the source in every invocation, and
    /// a loop holding one iterates while any invocation is still in it. The consumer counts the
    /// word with the arena's static part and `[[threadgroup(n)]]` lengths against
    /// `maxComputeSharedMemorySize`, and the reflected static threadgroup length includes it. A
    /// kernel in the emulated tier votes in its scratch instead
    /// (`RuntimeFact::SimdgroupEmulation`), and one whose static arena leaves no room for the word
    /// in the arena's first, which it saves and restores: neither states this fact.
    PredicationVote,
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
    /// (`setObjectThreadgroupMemoryLength:atIndex:`), each a `SpecKey::TgLength`: the
    /// static part of its threadgroup arena (`memory::arena::TgShape::static_bytes`) and its
    /// payload's bytes (`lower::mesh::payload_extent`), beside which the consumer places the
    /// lengths, each rounded up to 16, and is to check the total, with the 12 bytes the entry keeps
    /// its mesh grid in, against `maxTaskSharedMemorySize`, and with the payload's too, whole words
    /// and 32 at least, against `maxTaskPayloadAndSharedMemorySize`
    /// (`lower::mesh::stage_workgroup_limit`).
    ObjectThreadgroupArena {
        static_bytes: u32,
        payload: Option<u32>,
    },
    /// The render pipeline was compiled under `VariantKey::region_viewports`, and its vertex
    /// function stores `ViewportIndex` as `DrawIndex` (`LoweringInputs::region_viewports`): each
    /// draw of a multi-draw renders through the viewport and scissor at its index, the runtime's
    /// draw of a rasterization-rate-mapped pass's regions several at a time.
    RegionViewports,
    /// Under the identity domains, the buffer slot's address, its buffer's `gpuAddress` plus the
    /// bind offset, is a multiple of `align` (2, 4, 8 or 16): its argument's alignment
    /// (`air.arg_type_align_size`, at most 16), or the wider one its accesses state
    /// (`LoweringInputs::stated_alignments`). Metal's API validation refuses a bind offset that is
    /// not a multiple of the argument's ("must be a multiple of 4 but was set to 2" for a `uint *`
    /// argument, `probes/vector_access_placement.m` in the conformance crate). The runtime runs a
    /// dispatch at an address off `align` but at a multiple of 4 through the function lowered for
    /// it (`LoweringInputs::word_bound_buffers`) and refuses any other. Where `align` is at least 4
    /// the function reaches the slot from that address as it is: no access rounds it to a word, and
    /// an 8- or 16-byte access at an offset proven a multiple of its size is one `uvec2` or `uvec4`.
    AddressAlignment { slot: SlotRef, align: u32 },
    /// The kernel's partial-threadgroups variant (`VariantKey::partial_threadgroups`) runs its
    /// grid in tiles: a kernel that does not observe its threadgroup partition, on a profile that
    /// tiles such a kernel's grid (`Device::from_queries`') under the identity domains. Where its
    /// region's `MultiRegion` is 1, its workgroup of `pipeline::GRID_TILE_THREADS` threads is one
    /// tile of the grid, whose power-of-two sides the region's nominal size gives
    /// (`pipeline::grid_tile`); where it is 0, the kernel runs at its pipeline's size. Under
    /// either, where the region is flagged `lower::dispatch::NONUNIFORM`, which a runtime sets for
    /// a grid its workgroups do not divide, an invocation past the region's grid returns before the
    /// body; an unflagged region runs no test of the grid's edge. A consumer runs a
    /// `dispatchThreads` grid in such tiles, flagged where the tile does not divide it.
    GridTiles,
    /// The kernel's private memory past the floor every device holds
    /// (`device::function_storage::FLOOR`) lives in memory the runtime owns: a slot of
    /// `slot_bytes` (a multiple of 16) for each invocation of a dispatch, at the address it pushes
    /// (`PushField::PrivateArenaAddress`, which says which slot an invocation takes). A dispatch
    /// whose invocations' slots pass what the runtime keeps runs as several dispatches, each of
    /// them in its own slots' memory or ordered after the last one that used it. A dispatch whose
    /// counts the GPU holds alone is one of `D` by 1 by 1 workgroups, `D` as many as the runtime
    /// keeps slots for and at most 65,535, that pushes the counts' address
    /// (`PushField::GroupCountsAddress`) on a pipeline whose `SpecKey::CountedGroups` is true:
    /// the kernel's workgroup `w` runs threadgroups `w`, `w + D`, `w + 2D` and on of those
    /// counts, up to 2^32 - 2^16 of them, each as Metal starts it. The kernel's own bytes decide
    /// it, never a device fact.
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
    /// buffers, so each draw takes the repeats; such a pipeline refuses the output
    /// (`Feature::StencilExport`), and any other function's is `StencilValues`.
    StencilBitDraws,
    /// The fragment function writes `[[stencil]]` on a profile without
    /// `VK_EXT_shader_stencil_export` (`FragmentCaps::stencil_export`), and runs once a draw: it
    /// writes a color or memory too, or its returns cannot kill a fragment (a body in a raster
    /// order group, a loop over its covered samples). It stores no stencil reference, and each
    /// fragment writes its output's low 8 bits to color location `color`, an `R8G8_UNORM`
    /// attachment of the pipeline (`GraphicsState::color_attachments`) that is none of Metal's
    /// (`LoweringInputs::stencil_color`): the bits its face's half of `PushField::StencilFaces`
    /// names in the first component, as a code of 0 to 255, and 1 in the second. Its alpha, which
    /// the attachment's blend takes as the source's weight, is 1 where that half says the face
    /// writes and else 0, so such a fragment leaves what the sample holds. The consumer renders
    /// each draw of the pipeline with an image of its own there, cleared to 0, under the draw's own
    /// depth-stencil state but `Keep` for each `Replace`; each sample then holds the value of the
    /// last fragment that passed its tests and whose face writes, in the order Vulkan gives a color
    /// attachment's writes, which is Metal's. Behind the draw it stores the values: for each sample
    /// whose second component is 1, the bits the faces replace. Under a stencil compare of `Always`
    /// on both faces, whose only change of the stencil is `Replace` as a fragment passes, of the
    /// same bits on each face that has it, beside a face that zeroes or keeps them, that stores
    /// Metal's values; no other state's is one value a sample. A pipeline made for indirect command
    /// buffers, one whose eight colors leave no location, one that blends two sources and one under
    /// a logic operation refuse the output (`Feature::StencilExport`).
    StencilValues { color: u32 },
    /// The kernel reaches its buffer arguments through set 0's storage buffers
    /// (`DeviceProfile::binds_kernel_buffers`), whose accesses the module does not check: the
    /// consumer makes its pipeline with `VkPipelineRobustnessCreateInfo` naming robust buffer
    /// access 2 for storage buffers (its other members the device default), and binds each slot's
    /// buffer over that buffer alone, from its first byte rounded down to
    /// `max(minStorageBufferOffsetAlignment, 16)` through its last (`docs/API.md` section 5). A
    /// read outside the range then reads zero and a write there changes nothing.
    RobustStorageBuffers,
    /// The function copies a render command onto another (`render_command::copy_command`): it
    /// copies the command's record, which holds no pipeline state. A consumer that keeps the
    /// states of the commands of buffers made without `inheritPipelineState` beside their records
    /// keeps the destination command's, where Metal copies the source's.
    CommandCopies,
    /// The kernel copies a compute command onto another (`compute_command::copy_command`): it
    /// copies the command's record, which holds the dispatch and the buffers. The consumer gives
    /// the destination command what it keeps of the source beside it: the threadgroup sizes and
    /// memory lengths, the barrier, and the pipeline states, of which the record's word
    /// (`IndirectDispatchLayout::state`) says which the command has.
    DispatchCopies,
    /// The kernel gives a command its pipeline state (`compute_command::set_compute_pipeline_state`):
    /// it writes the low 32 bits of the state's `gpuResourceID` in the command's record
    /// (`IndirectDispatchLayout::state`). Which state that is only the GPU knows: the consumer runs
    /// the commands the kernel may write once under each state whose ID it answered, each run the
    /// commands whose record holds its word.
    EncodedDispatchState,
    /// The function gives a render command its pipeline state
    /// (`render_command::set_render_pipeline_state`): it writes the low 32 bits of the state's
    /// `gpuResourceID` in the command's record (`IndirectDrawLayout::state`). Which state that is only
    /// the GPU knows.
    EncodedDrawState,
    /// The kernel encodes a dispatch (`compute_command::concurrent_dispatch_threadgroups`, or
    /// `concurrent_dispatch_threads` where `threads`) at a threadgroup size of `size`, one fact for
    /// each size it names as a constant, or of one it finds as it runs (`None`). A command's record
    /// holds its size, and the pipeline that runs it is made for one: the consumer joins these to
    /// what the CPU encoded of the commands the kernel may write, and runs each command under the
    /// pipeline of the size its record holds.
    EncodedDispatch {
        size: Option<[u32; 3]>,
        threads: bool,
    },
    /// The kernel sets a dispatch's threadgroup memory length
    /// (`compute_command::set_threadgroup_memory_length`): `length` at `index`, `None` for either
    /// it finds as it runs. No record holds one: the consumer makes the pipelines of the commands
    /// the kernel may write with at least that much.
    EncodedThreadgroupMemory {
        index: Option<u32>,
        length: Option<u32>,
    },
    /// The function encodes a draw of `primitive_type` into an indirect command buffer
    /// (`render_command::draw_primitives`, or where `indexed` `draw_indexed_primitives`): one it
    /// names as a constant, or none where it finds the type as it runs. A command's record holds a
    /// word for each type (`IndirectDrawLayout::draws`), and a pipeline draws one topology: the
    /// consumer joins these to the types the CPU gave the commands the function may write, and
    /// where there are several draws each command once under each, its count that type's word. An
    /// `indexed` draw of a strip restarts it at an index that the type of the index buffer the
    /// consumer binds names, and that buffer the command's record alone names: the consumer reads it
    /// there before it draws.
    EncodedDraw {
        primitive_type: Option<PrimitiveType>,
        indexed: bool,
    },
    /// The function encodes a mesh draw (`render_command::draw_mesh_threadgroups` or
    /// `draw_mesh_threads`) at a threadgroup size of `size` for `stage`, its object or its mesh
    /// function: one fact for each size it names as a constant, or of one it finds as it runs
    /// (`None`). A command's record holds its sizes, and the pipeline that draws it runs any its
    /// device does: the consumer refuses the others at the execution of the commands the function
    /// may write.
    EncodedMeshThreadgroup {
        stage: Stage,
        size: Option<[u32; 3]>,
    },
    /// The function sets a mesh draw's object threadgroup memory length
    /// (`render_command::set_object_threadgroup_memory_length`): `length` at `index`, `None` for
    /// either it finds as it runs. No record holds one: the consumer makes the pipelines of the
    /// commands the function may write with at least that much.
    EncodedObjectMemory {
        index: Option<u32>,
        length: Option<u32>,
    },
    /// The kernel sets a dispatch's barrier (`compute_command::set_barrier`). No record holds one:
    /// the consumer runs each command the kernel may write after the one before it.
    EncodedBarrier,
    /// The function sets a render command's barrier (`render_command::set_barrier`). No record holds
    /// one: the consumer draws each command the function may write after the one before it.
    EncodedDrawBarrier,
}

impl RuntimeFact {
    /// The fact's variant name, such as `"ImageblockSize"`: what a refusal names when the
    /// runtime does not supply the fact, without its fields.
    pub fn name(self) -> &'static str {
        match self {
            RuntimeFact::LocalSizeConstraint { .. } => "LocalSizeConstraint",
            RuntimeFact::ImageViewShape { .. } => "ImageViewShape",
            RuntimeFact::SimdgroupEmulation { .. } => "SimdgroupEmulation",
            RuntimeFact::ImageblockSize { .. } => "ImageblockSize",
            RuntimeFact::TileFunction => "TileFunction",
            RuntimeFact::StorageTextureNumericType { .. } => "StorageTextureNumericType",
            RuntimeFact::AccelerationStructureInstanceCount { .. } => {
                "AccelerationStructureInstanceCount"
            }
            RuntimeFact::PredicationVote => "PredicationVote",
            RuntimeFact::CallStackDepth { .. } => "CallStackDepth",
            RuntimeFact::OpenClMode => "OpenClMode",
            RuntimeFact::TileThreadgroup { .. } => "TileThreadgroup",
            RuntimeFact::ObjectThreadgroupArena { .. } => "ObjectThreadgroupArena",
            RuntimeFact::RegionViewports => "RegionViewports",
            RuntimeFact::AddressAlignment { .. } => "AddressAlignment",
            RuntimeFact::GridTiles => "GridTiles",
            RuntimeFact::PrivateArena { .. } => "PrivateArena",
            RuntimeFact::StencilBitDraws => "StencilBitDraws",
            RuntimeFact::StencilValues { .. } => "StencilValues",
            RuntimeFact::RobustStorageBuffers => "RobustStorageBuffers",
            RuntimeFact::CommandCopies => "CommandCopies",
            RuntimeFact::DispatchCopies => "DispatchCopies",
            RuntimeFact::EncodedDispatchState => "EncodedDispatchState",
            RuntimeFact::EncodedDrawState => "EncodedDrawState",
            RuntimeFact::EncodedDispatch { .. } => "EncodedDispatch",
            RuntimeFact::EncodedThreadgroupMemory { .. } => "EncodedThreadgroupMemory",
            RuntimeFact::EncodedDraw { .. } => "EncodedDraw",
            RuntimeFact::EncodedMeshThreadgroup { .. } => "EncodedMeshThreadgroup",
            RuntimeFact::EncodedObjectMemory { .. } => "EncodedObjectMemory",
            RuntimeFact::EncodedBarrier => "EncodedBarrier",
            RuntimeFact::EncodedDrawBarrier => "EncodedDrawBarrier",
        }
    }
}

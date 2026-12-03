//! `mechanism(fact, profile)`: how a profile honors each runtime fact.
//!
//! Total by construction: the match below names every [`RuntimeFact`] variant (no wildcard), and
//! each arm returns exactly one [`Mechanism`] from the fact and the profile alone.

use crate::device::profile::{BufferAccess, DeviceProfile};
use crate::pipeline::facts::{Mechanism, RuntimeFact};

/// The one mechanism by which `profile` honors `fact`.
pub fn mechanism(fact: &RuntimeFact, profile: &DeviceProfile) -> Mechanism {
    let f = profile.fields();
    match *fact {
        RuntimeFact::ThreadsPerThreadgroup => Mechanism::Specialization,
        // Arena layout is the exact sum of the Metal allocations, no sink.
        RuntimeFact::ThreadgroupMemoryLength { .. } => Mechanism::Specialization,
        RuntimeFact::LocalSizeConstraint { .. } => Mechanism::PlanTimeCheck,
        RuntimeFact::LocalSizeLimits => Mechanism::PlanTimeCheck,
        // NumWorkgroups for single-region dispatches, push fields for multi-region ones.
        RuntimeFact::DispatchGrid => Mechanism::RegionSelected,
        // GPU-written group counts are read where Metal wrote them.
        RuntimeFact::IndirectGroupCount => Mechanism::None,
        RuntimeFact::ResourcePresence { .. } => Mechanism::Specialization,
        RuntimeFact::SampleCount => Mechanism::Specialization,
        // Keyed by a per-slot StorageImageChoice, a separate per-function compile.
        RuntimeFact::StorageTextureNumericType { .. } => Mechanism::Variant,
        RuntimeFact::ImageViewShape { .. } => Mechanism::BinderView,
        RuntimeFact::VertexFetch { .. } => Mechanism::KeyProjection,
        RuntimeFact::VertexBufferStride { .. } => {
            if f.dynamic_vertex_stride {
                Mechanism::DynamicStateOrPushConstant
            } else {
                Mechanism::PipelineStateOrPushConstant
            }
        }
        RuntimeFact::BaseVertexInstance => {
            if f.draw_parameters {
                Mechanism::Builtin
            } else {
                Mechanism::PushConstant
            }
        }
        RuntimeFact::DeviceAddresses { .. } => Mechanism::PlanTimeCheck,
        RuntimeFact::FramebufferFetch { .. } => Mechanism::RenderPassContract,
        // The scratch's length is a specialization of the local size; the planner checks each
        // region's total against the limit.
        RuntimeFact::SimdgroupEmulation { .. } => Mechanism::PlanTimeCheck,
        // The count is fixed with the view mask a Vulkan pipeline is created for.
        RuntimeFact::AmplificationCount => Mechanism::Specialization,
        // A separate compile of the kernel, which a dispatch with a partial simdgroup asks for.
        RuntimeFact::EmulatedSimdgroups => Mechanism::Variant,
        // The imageblock's extent sizes its Workgroup region; the planner checks the total.
        RuntimeFact::ImageblockSize { .. } => Mechanism::Specialization,
        // A separate compile of the vertex function, which a pass of one layer asks for.
        RuntimeFact::RenderTargetArrayLength { .. } => Mechanism::Variant,
        // The binder writes the region's origin and size per dispatch and checks the axes whose
        // origin must be 0.
        RuntimeFact::StageInRegion => Mechanism::PushConstant,
        // The binder writes the bound stride per dispatch.
        RuntimeFact::StageInStride { .. } => Mechanism::PushConstant,
        // The render area is specialized; the planner refuses a layered pass.
        RuntimeFact::TileFunction => Mechanism::Specialization,
        // Compiled in under the function's key; the tile pipeline checks its descriptor.
        RuntimeFact::TileAttachmentFormat { .. } => Mechanism::KeyProjection,
        // The binder specializes the alpha from the bound texture's pixel format.
        RuntimeFact::OutOfBoundsAlpha { .. } => Mechanism::Specialization,
        RuntimeFact::BorderTexels { .. } => Mechanism::Specialization,
        // The binder writes the bound texture's level count per draw or dispatch.
        RuntimeFact::StorageTextureLevels { .. } => Mechanism::PushConstant,
        // The binder views each level of the bound texture at its element.
        RuntimeFact::StorageTextureLevelViews { .. } => Mechanism::BinderView,
        // The bound texture's sparseness selects the sparse form or the tile map where the module
        // has one; without either the planner refuses a sparse texture.
        RuntimeFact::SparseTexture {
            sparse_arm: true, ..
        }
        | RuntimeFact::SparseTexture { tile_map: true, .. } => Mechanism::Specialization,
        RuntimeFact::SparseTexture {
            sparse_arm: false,
            tile_map: false,
            ..
        } => Mechanism::PlanTimeCheck,
        // The binder writes the bound structure's instance count per dispatch or draw.
        RuntimeFact::AccelerationStructureInstanceCount { .. } => Mechanism::PushConstant,
        // The vote word is fixed in the module; the planner counts it against the limit.
        RuntimeFact::PredicationVote => Mechanism::PlanTimeCheck,
        // The binder pushes the bound format's class, which selects its conversion.
        // The binder writes the encoder's viewport count per draw.
        RuntimeFact::ViewportCount => Mechanism::PushConstant,
        // A Metal query's answer: nothing on the device reads it.
        RuntimeFact::AliasedImageblock { .. } => Mechanism::None,
        // The depth a kernel's call stack was sized for: the compile layer checks it against the
        // pipeline's; nothing on the device reads it.
        RuntimeFact::CallStackDepth { .. } => Mechanism::None,
        // The mode a kernel was compiled in: the compile layer checks it against the pipeline's;
        // nothing on the device reads it.
        RuntimeFact::OpenClMode => Mechanism::None,
        // Keyed by the slots of a kernel's 1D images bound to a 1D texture, which it reads so.
        RuntimeFact::OpenClLineTexture { .. } => Mechanism::Variant,
        // The binder's local-size rules read it: a one-row region of the planned pipeline.
        RuntimeFact::RowLockstep => Mechanism::PlanTimeCheck,
        // A pipeline compiled under the flat-grid variant; its plans state it.
        RuntimeFact::FlatGrid => Mechanism::Variant,
        RuntimeFact::CallThreadgroups => Mechanism::Variant,
        // The offsets and the tile memory are specialized; the pass binds its tile memory.
        RuntimeFact::TileThreadgroupMemory { .. } => Mechanism::Specialization,
        // The binder checks the object function's arena with the encoder's lengths, which it
        // specializes, against the object stage's workgroup memory limit.
        RuntimeFact::ObjectThreadgroupArena { .. } => Mechanism::PlanTimeCheck,
        // The binder specializes the bound texture buffer's swizzle, which the function applies
        // to its reads.
        RuntimeFact::TextureSwizzle { .. } => Mechanism::Specialization,
        // The consumer keeps the pass's imageblock storage and binds it to the dispatch.
        RuntimeFact::TileImageblock { .. } => Mechanism::RenderPassContract,
        // A separate compile of the pipeline, which an amplification multiview does not express
        // asks for; the binder writes each amplification's words before its draw.
        RuntimeFact::AmplificationDraws { .. } => Mechanism::Variant,
        // A pipeline compiled under the folded-groups variant; its plans state it.
        RuntimeFact::FoldedGroups => Mechanism::Variant,
        // A render pipeline compiled under the replay-bindings variant; its plans state it.
        RuntimeFact::ReplayBindings => Mechanism::Variant,
        // A render pipeline compiled under the merged-draws variant; its plans state it.
        RuntimeFact::MergedDraws => Mechanism::Variant,
        RuntimeFact::QuadPrimitiveIds => Mechanism::Variant,
        RuntimeFact::PrivateList => Mechanism::Variant,
        RuntimeFact::RegionViewports => Mechanism::Variant,
        // A kernel compiled under the partial-threadgroups variant; its plans state it.
        RuntimeFact::PartialThreadgroups => Mechanism::Variant,
        // The binder's regions carry the tile as the nominal size, under `MultiRegion` 1.
        RuntimeFact::GridTiles => Mechanism::RegionSelected,
        // The runtime pushes its arena's address, and sizes and orders the arena's slots by the
        // slot's bytes.
        RuntimeFact::PrivateArena { .. } => Mechanism::PushConstant,
        // The consumer draws each draw once and then once per stencil bit its state can replace,
        // pushing the bit for each.
        RuntimeFact::StencilBitDraws => Mechanism::PushConstant,
        // The pipeline's robustness, which the consumer states as it makes it.
        RuntimeFact::RobustStorageBuffers => Mechanism::PipelineState,
        // The runtime refuses a dispatch whose slot address is not a multiple of the alignment.
        RuntimeFact::AddressAlignment { .. } => Mechanism::PlanTimeCheck,
        // A separate compile of the pipeline, which a pass with colors the pipeline lacks asks
        // for.
        RuntimeFact::ZeroedColor { .. } | RuntimeFact::DroppedColor { .. } => Mechanism::Variant,
        // A separate compile of the fragment function, which a draw in depth clamp mode through
        // a range above 0 asks for.
        RuntimeFact::DepthClampRange => Mechanism::Variant,
        RuntimeFact::RotatedWeights => Mechanism::Variant,
        // A separate link of the mesh pipeline's synthesized vertex stage.
        // The binder's region flags a draw whose last object threadgroup along an axis is partial.
        RuntimeFact::PartialObjectThreadgroups => Mechanism::RegionSelected,
        // A separate compile that reads the tables' words through their device addresses, which
        // a shape whose tables may pass `maxStorageBufferRange` asks for; without device
        // addresses the binder refuses such a table where it binds it.
        RuntimeFact::FunctionTableRange { .. } => match f.buffer_access {
            BufferAccess::Addressed => Mechanism::Variant,
            BufferAccess::Floor => Mechanism::PlanTimeCheck,
        },
        // The binder's regions carry the tile as Metal's threadgroup; the tile pipeline checks its
        // descriptor's flag.
        RuntimeFact::TileThreadgroup { .. } => Mechanism::RegionSelected,
    }
}

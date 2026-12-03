//! `mechanism()` totality over every (fact, committed profile).

use super::profile::device;
use crate::device::mechanism::mechanism;
use crate::pipeline::facts::{Mechanism, RuntimeFact};
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};

/// One value of every `RuntimeFact` variant.
fn every_fact() -> Vec<RuntimeFact> {
    let slot = SlotRef {
        stage: Stage::Fragment,
        class: SlotClass::Texture,
        index: 3,
    };
    vec![
        RuntimeFact::ThreadsPerThreadgroup,
        RuntimeFact::ThreadgroupMemoryLength { index: 0 },
        RuntimeFact::LocalSizeConstraint { multiple: 32 },
        RuntimeFact::LocalSizeLimits,
        RuntimeFact::DispatchGrid,
        RuntimeFact::IndirectGroupCount,
        RuntimeFact::ResourcePresence { slot },
        RuntimeFact::SampleCount,
        RuntimeFact::ImageViewShape { slot },
        RuntimeFact::VertexFetch { attr: 1 },
        RuntimeFact::VertexBufferStride { layout: 0 },
        RuntimeFact::BaseVertexInstance,
        RuntimeFact::DeviceAddresses { slot },
        RuntimeFact::FramebufferFetch { color: 0 },
        RuntimeFact::SimdgroupEmulation {
            bytes_per_simdgroup: 128,
            arena: None,
        },
        RuntimeFact::AmplificationCount,
        RuntimeFact::EmulatedSimdgroups,
        RuntimeFact::ImageblockSize { cell_bytes: 16 },
        RuntimeFact::RenderTargetArrayLength {
            layer_dropped: false,
        },
        RuntimeFact::RenderTargetArrayLength {
            layer_dropped: true,
        },
        RuntimeFact::StageInRegion,
        RuntimeFact::StageInStride { layout: 2 },
        RuntimeFact::TileFunction,
        RuntimeFact::TileAttachmentFormat {
            color: 1,
            format: crate::metal::PixelFormat::R32Float,
        },
        RuntimeFact::StorageTextureNumericType { slot },
        RuntimeFact::OutOfBoundsAlpha { slot },
        RuntimeFact::BorderTexels { slot },
        RuntimeFact::StorageTextureLevels { slot },
        RuntimeFact::StorageTextureLevelViews { slot },
        RuntimeFact::SparseTexture {
            slot,
            sparse_arm: true,
            tile_map: false,
        },
        RuntimeFact::SparseTexture {
            slot,
            sparse_arm: false,
            tile_map: true,
        },
        RuntimeFact::SparseTexture {
            slot,
            sparse_arm: false,
            tile_map: false,
        },
        RuntimeFact::AccelerationStructureInstanceCount { slot },
        RuntimeFact::PredicationVote,
        RuntimeFact::ViewportCount,
        RuntimeFact::AliasedImageblock { data_size: 24 },
        RuntimeFact::CallStackDepth { depth: 8 },
        RuntimeFact::OpenClMode,
        RuntimeFact::OpenClLineTexture { slot },
        RuntimeFact::RowLockstep,
        RuntimeFact::AddressAlignment { slot, align: 16 },
        RuntimeFact::FlatGrid,
        RuntimeFact::CallThreadgroups,
        RuntimeFact::TileThreadgroupMemory { index: 1 },
        RuntimeFact::TextureSwizzle { slot },
        RuntimeFact::TileImageblock {
            data_size: 8,
            alignment: 4,
        },
        RuntimeFact::AmplificationDraws {
            layered: true,
            viewports: false,
        },
        RuntimeFact::FoldedGroups,
        RuntimeFact::ReplayBindings,
        RuntimeFact::MergedDraws,
        RuntimeFact::PartialObjectThreadgroups,
        RuntimeFact::QuadPrimitiveIds,
        RuntimeFact::RotatedWeights,
        RuntimeFact::PrivateList,
        RuntimeFact::RegionViewports,
        RuntimeFact::PartialThreadgroups,
        RuntimeFact::GridTiles,
        RuntimeFact::ZeroedColor {
            color: 1,
            format: crate::metal::PixelFormat::RGBA8Unorm,
        },
        RuntimeFact::DroppedColor { color: 1 },
        RuntimeFact::DepthClampRange,
        RuntimeFact::FunctionTableRange { addressed: false },
        RuntimeFact::TileThreadgroup { tile_sized: true },
        RuntimeFact::ObjectThreadgroupArena {
            static_bytes: 16,
            payload: Some(64),
        },
        RuntimeFact::ObjectThreadgroupArena {
            static_bytes: 0,
            payload: None,
        },
        RuntimeFact::PrivateArena { slot_bytes: 28_704 },
        RuntimeFact::StencilBitDraws,
        RuntimeFact::RobustStorageBuffers,
    ]
}

/// The variant index of a fact. Exhaustive without a wildcard, so a new variant fails to compile
/// here until `every_fact` and the table cover it.
fn variant(f: &RuntimeFact) -> usize {
    match f {
        RuntimeFact::ThreadsPerThreadgroup => 0,
        RuntimeFact::ThreadgroupMemoryLength { .. } => 1,
        RuntimeFact::LocalSizeConstraint { .. } => 2,
        RuntimeFact::LocalSizeLimits => 3,
        RuntimeFact::DispatchGrid => 4,
        RuntimeFact::IndirectGroupCount => 5,
        RuntimeFact::ResourcePresence { .. } => 6,
        RuntimeFact::SampleCount => 7,
        RuntimeFact::ImageViewShape { .. } => 8,
        RuntimeFact::VertexFetch { .. } => 9,
        RuntimeFact::VertexBufferStride { .. } => 10,
        RuntimeFact::BaseVertexInstance => 11,
        RuntimeFact::DeviceAddresses { .. } => 12,
        RuntimeFact::FramebufferFetch { .. } => 13,
        RuntimeFact::SimdgroupEmulation { .. } => 14,
        RuntimeFact::AmplificationCount => 15,
        RuntimeFact::EmulatedSimdgroups => 16,
        RuntimeFact::ImageblockSize { .. } => 17,
        RuntimeFact::RenderTargetArrayLength { .. } => 18,
        RuntimeFact::StageInRegion => 19,
        RuntimeFact::StageInStride { .. } => 20,
        RuntimeFact::RegionViewports => 21,
        RuntimeFact::TileFunction => 22,
        RuntimeFact::TileAttachmentFormat { .. } => 23,
        RuntimeFact::StorageTextureNumericType { .. } => 24,
        RuntimeFact::OutOfBoundsAlpha { .. } => 25,
        RuntimeFact::StorageTextureLevels { .. } => 26,
        RuntimeFact::StorageTextureLevelViews { .. } => 27,
        RuntimeFact::SparseTexture { .. } => 28,
        RuntimeFact::AccelerationStructureInstanceCount { .. } => 29,
        RuntimeFact::PredicationVote => 30,
        RuntimeFact::ViewportCount => 31,
        RuntimeFact::AliasedImageblock { .. } => 32,
        RuntimeFact::CallStackDepth { .. } => 33,
        RuntimeFact::FlatGrid => 34,
        RuntimeFact::TileThreadgroupMemory { .. } => 35,
        RuntimeFact::TextureSwizzle { .. } => 36,
        RuntimeFact::TileImageblock { .. } => 37,
        RuntimeFact::AmplificationDraws { .. } => 38,
        RuntimeFact::FoldedGroups => 40,
        RuntimeFact::ZeroedColor { .. } => 42,
        RuntimeFact::DroppedColor { .. } => 43,
        RuntimeFact::DepthClampRange => 44,
        RuntimeFact::FunctionTableRange { .. } => 45,
        RuntimeFact::TileThreadgroup { .. } => 47,
        RuntimeFact::ObjectThreadgroupArena { .. } => 55,
        RuntimeFact::ReplayBindings => 58,
        RuntimeFact::MergedDraws => 49,
        RuntimeFact::QuadPrimitiveIds => 41,
        RuntimeFact::RotatedWeights => 54,
        RuntimeFact::PrivateList => 56,
        RuntimeFact::PartialObjectThreadgroups => 59,
        RuntimeFact::OpenClMode => 61,
        RuntimeFact::RowLockstep => 62,
        RuntimeFact::BorderTexels { .. } => 46,
        RuntimeFact::CallThreadgroups => 60,
        RuntimeFact::PartialThreadgroups => 57,
        RuntimeFact::OpenClLineTexture { .. } => 50,
        RuntimeFact::AddressAlignment { .. } => 48,
        RuntimeFact::GridTiles => 39,
        RuntimeFact::PrivateArena { .. } => 51,
        RuntimeFact::StencilBitDraws => 52,
        RuntimeFact::RobustStorageBuffers => 53,
    }
}

#[test]
fn mechanism_is_total_over_every_fact_and_profile() {
    let facts = every_fact();
    let covered: std::collections::BTreeSet<usize> = facts.iter().map(variant).collect();
    assert_eq!(covered, (0..63).collect(), "every_fact misses a variant");
    for (stem, _) in super::committed_profiles() {
        let dev = device(&stem);
        let p = dev.profile();
        let f = p.fields();
        for fact in &facts {
            let m = mechanism(fact, p);
            // Deterministic: one mechanism per (fact, profile).
            assert_eq!(m, mechanism(fact, p));
            let expected = match fact {
                RuntimeFact::ThreadsPerThreadgroup
                | RuntimeFact::ThreadgroupMemoryLength { .. }
                | RuntimeFact::ResourcePresence { .. }
                | RuntimeFact::SampleCount
                | RuntimeFact::AmplificationCount
                | RuntimeFact::ImageblockSize { .. }
                | RuntimeFact::TileFunction
                | RuntimeFact::OutOfBoundsAlpha { .. }
                | RuntimeFact::BorderTexels { .. }
                | RuntimeFact::SparseTexture {
                    sparse_arm: true, ..
                }
                | RuntimeFact::SparseTexture { tile_map: true, .. }
                | RuntimeFact::TileThreadgroupMemory { .. }
                | RuntimeFact::TextureSwizzle { .. } => Mechanism::Specialization,
                RuntimeFact::LocalSizeConstraint { .. }
                | RuntimeFact::LocalSizeLimits
                | RuntimeFact::DeviceAddresses { .. }
                | RuntimeFact::SimdgroupEmulation { .. }
                | RuntimeFact::PredicationVote
                | RuntimeFact::SparseTexture {
                    sparse_arm: false,
                    tile_map: false,
                    ..
                }
                | RuntimeFact::ObjectThreadgroupArena { .. }
                | RuntimeFact::AddressAlignment { .. }
                | RuntimeFact::RowLockstep => Mechanism::PlanTimeCheck,
                RuntimeFact::DispatchGrid
                | RuntimeFact::TileThreadgroup { .. }
                | RuntimeFact::PartialObjectThreadgroups
                | RuntimeFact::GridTiles => Mechanism::RegionSelected,
                RuntimeFact::IndirectGroupCount => Mechanism::None,
                RuntimeFact::StorageTextureNumericType { .. }
                | RuntimeFact::EmulatedSimdgroups
                | RuntimeFact::RenderTargetArrayLength { .. }
                | RuntimeFact::FlatGrid
                | RuntimeFact::CallThreadgroups
                | RuntimeFact::PartialThreadgroups
                | RuntimeFact::AmplificationDraws { .. }
                | RuntimeFact::FoldedGroups
                | RuntimeFact::ReplayBindings
                | RuntimeFact::MergedDraws
                | RuntimeFact::QuadPrimitiveIds
                | RuntimeFact::PrivateList
                | RuntimeFact::RegionViewports
                | RuntimeFact::OpenClLineTexture { .. }
                | RuntimeFact::ZeroedColor { .. }
                | RuntimeFact::DroppedColor { .. }
                | RuntimeFact::DepthClampRange
                | RuntimeFact::RotatedWeights => Mechanism::Variant,
                RuntimeFact::ImageViewShape { .. }
                | RuntimeFact::StorageTextureLevelViews { .. } => Mechanism::BinderView,
                RuntimeFact::VertexFetch { .. } | RuntimeFact::TileAttachmentFormat { .. } => {
                    Mechanism::KeyProjection
                }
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
                RuntimeFact::FunctionTableRange { .. } => match f.buffer_access {
                    crate::device::profile::BufferAccess::Addressed => Mechanism::Variant,
                    _ => Mechanism::PlanTimeCheck,
                },
                RuntimeFact::FramebufferFetch { .. } | RuntimeFact::TileImageblock { .. } => {
                    Mechanism::RenderPassContract
                }
                RuntimeFact::StageInRegion
                | RuntimeFact::StageInStride { .. }
                | RuntimeFact::StorageTextureLevels { .. }
                | RuntimeFact::AccelerationStructureInstanceCount { .. }
                | RuntimeFact::ViewportCount
                | RuntimeFact::PrivateArena { .. }
                | RuntimeFact::StencilBitDraws => Mechanism::PushConstant,
                RuntimeFact::AliasedImageblock { .. } => Mechanism::None,
                RuntimeFact::RobustStorageBuffers => Mechanism::PipelineState,
                RuntimeFact::CallStackDepth { .. } | RuntimeFact::OpenClMode => Mechanism::None,
            };
            assert_eq!(m, expected, "{stem}: {fact:?}");
        }
    }
}

//! Vulkan capability vocabulary and the `Requirements` type.
//!
//! These enums name the subset of Vulkan the translator consumes: device features, extensions,
//! properties, limits, and format usages. They are the payload of `error::Capability` (what a
//! refusal says would make an input translatable) and of [`Requirements`] (what an emitted module
//! needs enabled). `spirv::requirements` derives `Requirements` values; `device` checks them
//! against a profile. Every enum is `#[non_exhaustive]`; a newly consumed item is a one-line
//! append.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::device::profile::Independence;
use crate::pipeline::sym::Stage;
use crate::vk;

/// A Vulkan device feature the translator can require, named after its `VkPhysicalDevice*Features`
/// member (core 1.0–1.3 structs and the extension structs this crate consumes).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VkFeature {
    // Robustness.
    RobustImageAccess,
    RobustImageAccess2,
    NullDescriptor,
    // Arithmetic widths.
    ShaderInt8,
    ShaderInt16,
    ShaderInt64,
    ShaderFloat16,
    ShaderFloat64,
    // Narrow storage.
    StorageBuffer8BitAccess,
    UniformAndStorageBuffer8BitAccess,
    StoragePushConstant8,
    StorageBuffer16BitAccess,
    UniformAndStorageBuffer16BitAccess,
    StoragePushConstant16,
    StorageInputOutput16,
    // Atomics.
    ShaderBufferInt64Atomics,
    ShaderSharedInt64Atomics,
    ShaderImageInt64Atomics,
    ShaderBufferFloat32Atomics,
    ShaderSharedFloat32Atomics,
    ShaderImageFloat32Atomics,
    // Memory model and addressing.
    BufferDeviceAddress,
    ScalarBlockLayout,
    UniformBufferStandardLayout,
    VulkanMemoryModel,
    VulkanMemoryModelDeviceScope,
    ShaderZeroInitializeWorkgroupMemory,
    // Stage stores.
    VertexPipelineStoresAndAtomics,
    FragmentStoresAndAtomics,
    // Stages and stage builtins.
    ShaderDrawParameters,
    GeometryShader,
    TessellationShader,
    SampleRateShading,
    DualSrcBlend,
    IndependentBlend,
    ShaderClipDistance,
    ShaderCullDistance,
    ShaderOutputLayer,
    ShaderOutputViewportIndex,
    Multiview,
    FragmentShaderBarycentric,
    FragmentShaderPixelInterlock,
    ShaderDemoteToHelperInvocation,
    ShaderTerminateInvocation,
    DynamicRenderingLocalRead,
    RasterizationOrderColorAttachmentAccess,
    VertexAttributeInstanceRateDivisor,
    DrawIndirectFirstInstance,
    MultiDrawIndirect,
    /// `drawIndirectCount` (Vulkan 1.2, or `VK_KHR_draw_indirect_count`): an indirect draw whose
    /// draw count is GPU data.
    DrawIndirectCount,
    DepthClamp,
    FillModeNonSolid,
    // Images and samplers.
    ImageCubeArray,
    ShaderImageGatherExtended,
    ShaderResourceMinLod,
    SamplerAnisotropy,
    SamplerMirrorClampToEdge,
    ShaderStorageImageMultisample,
    ShaderStorageImageExtendedFormats,
    ShaderStorageImageReadWithoutFormat,
    ShaderStorageImageWriteWithoutFormat,
    // Descriptor indexing.
    RuntimeDescriptorArray,
    DescriptorBindingPartiallyBound,
    DescriptorBindingSampledImageUpdateAfterBind,
    DescriptorBindingStorageImageUpdateAfterBind,
    DescriptorBindingUniformTexelBufferUpdateAfterBind,
    DescriptorBindingStorageTexelBufferUpdateAfterBind,
    ShaderSampledImageArrayNonUniformIndexing,
    ShaderStorageImageArrayNonUniformIndexing,
    ShaderStorageBufferArrayNonUniformIndexing,
    ShaderUniformTexelBufferArrayNonUniformIndexing,
    ShaderStorageTexelBufferArrayNonUniformIndexing,
    // Subgroups and convergence.
    SubgroupSizeControl,
    ComputeFullSubgroups,
    ShaderSubgroupExtendedTypes,
    ShaderMaximalReconvergence,
    ShaderSubgroupUniformControlFlow,
    // Pipeline construction.
    Maintenance4,
    Synchronization2,
    /// `VK_EXT_extended_dynamic_state` (core functionality without a feature bit in 1.3):
    /// dynamic vertex-buffer strides.
    ExtendedDynamicState,
    // Appended (requirement derivation needs them).
    ShaderUniformBufferArrayDynamicIndexing,
    ShaderSampledImageArrayDynamicIndexing,
    ShaderStorageBufferArrayDynamicIndexing,
    ShaderStorageImageArrayDynamicIndexing,
    ShaderUniformTexelBufferArrayDynamicIndexing,
    ShaderStorageTexelBufferArrayDynamicIndexing,
    ShaderInputAttachmentArrayDynamicIndexing,
    ShaderBufferFloat16Atomics,
    ShaderSharedFloat16Atomics,
    ShaderBufferFloat64Atomics,
    ShaderSharedFloat64Atomics,
    MultiViewport,
    // Appended.
    /// `VK_KHR_maintenance8`'s `maintenance8`: among others, the `Offset` image operand on
    /// `OpImageSample*` and `OpImageFetch` (VUID-RuntimeSpirv-Offset-10213).
    Maintenance8,
    // Appended.
    /// `VK_EXT_border_color_swizzle`'s `borderColorSwizzle`: defined opaque-black and custom
    /// border colors through an image view with a non-identity component mapping.
    BorderColorSwizzle,
    /// `VK_EXT_border_color_swizzle`'s `borderColorSwizzleFromImage`: the implementation applies
    /// the view's component mapping to the border color without a per-sampler mapping.
    BorderColorSwizzleFromImage,
    // Appended.
    /// `VK_KHR_ray_query`'s `rayQuery`: the `RayQueryKHR` capability.
    RayQuery,
    /// `VK_KHR_acceleration_structure`'s `accelerationStructure`: acceleration structures and
    /// their descriptors.
    AccelerationStructure,
    // Appended.
    /// `multiviewTessellationShader` (Vulkan 1.1): a multiview pipeline with tessellation stages.
    MultiviewTessellationShader,
    // Appended.
    /// `depthBiasClamp` (Vulkan 1.0): a nonzero `depthBiasClamp`, as Metal's `setDepthBias:` can
    /// state (`VUID-vkCmdSetDepthBias-depthBiasClamp-00790`).
    DepthBiasClamp,
    // `VkPhysicalDevicePortabilitySubsetFeaturesKHR` members. Each lifts a restriction
    // `VK_KHR_portability_subset` places on a device that lists it (and so enables it); a device
    // without the extension has none of them, so the core asks for one only on a portability
    // device.
    /// `constantAlphaColorBlendFactors`: `CONSTANT_ALPHA` or `ONE_MINUS_CONSTANT_ALPHA` as a
    /// color blend factor
    /// (`VUID-VkPipelineColorBlendAttachmentState-constantAlphaColorBlendFactors-04454`, `-04455`).
    ConstantAlphaColorBlendFactors,
    /// `vertexAttributeAccessBeyondStride`: a vertex attribute that ends past its binding's
    /// stride (`VUID-VkVertexInputAttributeDescription-vertexAttributeAccessBeyondStride-04457`).
    VertexAttributeAccessBeyondStride,
    /// `samplerMipLodBias`: a nonzero sampler `mipLodBias`
    /// (`VUID-VkSamplerCreateInfo-samplerMipLodBias-04467`).
    SamplerMipLodBias,
    /// `mutableComparisonSamplers`: a comparison sampler
    /// (`VUID-VkSamplerCreateInfo-mutableComparisonSamplers-04450`).
    MutableComparisonSamplers,
    // Appended.
    /// `shaderSampleRateInterpolationFunctions` (a portability-subset member): the
    /// `InterpolationFunction` capability and `GLSL.std.450`'s `InterpolateAt*`
    /// (`VUID-RuntimeSpirv-shaderSampleRateInterpolationFunctions-06325`).
    ShaderSampleRateInterpolationFunctions,
    // Appended.
    /// `maintenance5` (`VK_KHR_maintenance5`, core in 1.4): among others, a buffer view's usage
    /// narrowed by `VkBufferUsageFlags2CreateInfo` (`VkBufferViewCreateInfo`'s `pNext`). The
    /// vocabulary names it; nothing the translation emits requires it.
    Maintenance5,
    /// `occlusionQueryPrecise` (`VkPhysicalDeviceFeatures`, Vulkan 1.0): an occlusion query
    /// begun with `VK_QUERY_CONTROL_PRECISE_BIT` counts the samples that pass, where one without
    /// it may answer any nonzero count for some. Named for the runtime's counting visibility
    /// results; nothing the translation emits requires it.
    OcclusionQueryPrecise,
    // The render runtime's vocabulary: nothing the translation emits requires any of these.
    /// `multisampleArrayImage` (a `VkPhysicalDevicePortabilitySubsetFeaturesKHR` member): a
    /// multisampled image with more than one array layer
    /// (`VUID-VkImageCreateInfo-multisampleArrayImage-04460`), as Metal's
    /// `MTLTextureType2DMultisampleArray` is. Like every portability member, a device without
    /// `VK_KHR_portability_subset` has no such restriction.
    MultisampleArrayImage,
    /// `imageView2DOn3DImage` (a portability-subset member): a 3D image created
    /// `VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT`
    /// (`VUID-VkImageCreateInfo-imageView2DOn3DImage-04459`), so that a 2D view of one slice, as
    /// a render pass attachment on a slice of a Metal 3D texture needs, can be made.
    ImageView2DOn3DImage,
    /// `separateStencilMaskRef` (a portability-subset member): unequal front and back stencil
    /// references with culling off
    /// (`VUID-VkPipelineDepthStencilStateCreateInfo-separateStencilMaskRef-04453`), as Metal's
    /// `setStencilFrontReferenceValue:backReferenceValue:` can set.
    SeparateStencilMaskRef,
    /// `fullDrawIndexUint32` (`VkPhysicalDeviceFeatures`, Vulkan 1.0): an indexed draw may fetch
    /// any 32-bit index (`maxDrawIndexedIndexValue` is `2^32 - 1`); without it, only indices up to
    /// `maxDrawIndexedIndexValue`. Named for the runtime's index clamp.
    FullDrawIndexUint32,
    // Appended.
    /// `imageViewFormatSwizzle` (a portability-subset member): an image view whose component
    /// mapping is not the identity (`VUID-VkImageViewCreateInfo-imageViewFormatSwizzle-04465`),
    /// as a format read through a swizzled view (`metal::format`'s `SwizzledView`) and a Metal
    /// texture made with a swizzle need.
    ImageViewFormatSwizzle,
    // Appended.
    /// `VK_EXT_mesh_shader`'s `taskShader`: an object function (`TaskEXT`).
    TaskShader,
    /// `VK_EXT_mesh_shader`'s `meshShader`: a mesh function (`MeshEXT`), and a fragment function
    /// reading its primitive outputs (`PerPrimitiveEXT`).
    MeshShader,
    // Appended (residency part C).
    /// `descriptorBindingUpdateUnusedWhilePending` (Vulkan 1.2): a descriptor of a binding
    /// created `VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT` may be written while a
    /// command buffer that does not use it is pending, as the set-1 heap's arrays are where the
    /// profile has it (link): the runtime's device-wide heap writes a texture made while other
    /// command buffers run.
    DescriptorBindingUpdateUnusedWhilePending,
    // Appended.
    /// `VK_EXT_extended_dynamic_state2`'s `extendedDynamicState2` (core functionality without a
    /// feature bit in 1.3): among others, a dynamic primitive restart
    /// (`PRIMITIVE_RESTART_ENABLE`), which with [`VkFeature::ExtendedDynamicState`]'s dynamic
    /// topology lets one pipeline serve a class's list and strip topologies.
    ExtendedDynamicState2,
    // Appended.
    /// `VK_KHR_shader_quad_control`'s `shaderQuadControl`: a fragment entry's `RequireFullQuadsKHR`
    /// mode, under which every quad starts with its four invocations, helpers included, as Metal
    /// runs a fragment function's simdgroup and quad operations.
    ShaderQuadControl,
    // Appended.
    /// `shaderTessellationAndGeometryPointSize` (Vulkan 1.0): a geometry stage's `PointSize` (the
    /// `GeometryPointSize` capability). A geometry stage without it draws points of size 1.
    ShaderTessellationAndGeometryPointSize,
    // Appended.
    /// `VK_EXT_attachment_feedback_loop_layout`'s `attachmentFeedbackLoopLayout`: the layout
    /// `VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT`, the image usage
    /// `VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT` and the pipeline flag
    /// `VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT`, under which a draw samples a
    /// color attachment of its own subpass (a feedback loop).
    AttachmentFeedbackLoopLayout,
    // Appended.
    /// `logicOp` (Vulkan 1.0): `VkPipelineColorBlendStateCreateInfo::logicOpEnable`, a logical
    /// operation on the codes of each normalized and integer color attachment. A render pipeline
    /// whose private `logicOperation` the device applies requires it (`GraphicsState::logic_op`).
    LogicOp,
    // Appended.
    /// `alphaToOne` (Vulkan 1.0): `VkPipelineMultisampleStateCreateInfo::alphaToOneEnable`, which
    /// replaces the fragment's alpha with one before the blend reads it
    /// (`VUID-VkPipelineMultisampleStateCreateInfo-alphaToOneEnable-00785`). A render pipeline
    /// whose descriptor sets `alphaToOneEnabled` requires it (`GraphicsState::alpha_to_one`),
    /// except where its fragment function writes the one itself (`StageIo::opaque_color`).
    AlphaToOne,
    // Appended.
    /// `VK_EXT_line_rasterization`'s `bresenhamLines`: a pipeline whose rasterization state chains
    /// `VkPipelineRasterizationLineStateCreateInfoEXT` with
    /// `VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT`
    /// (`VUID-VkPipelineRasterizationLineStateCreateInfoKHR-lineRasterizationMode-02768`), under
    /// which a line covers the pixels whose diamond it exits, as Metal rasterizes a line. Without
    /// it a line takes the device's own default mode, which on a device whose `strictLines` is set
    /// covers every pixel the line's rectangle contains and so covers pixels Metal leaves
    /// untouched (`pipeline/graphics.rs`).
    BresenhamLines,
    // Appended.
    /// `pointPolygons` (a portability-subset member): `VK_POLYGON_MODE_POINT` with rasterization
    /// on (`VUID-VkPipelineRasterizationStateCreateInfo-pointPolygons-04458`), as the render
    /// encoder's `TriangleFillMode::Points` draws. Like every portability member, a device without
    /// `VK_KHR_portability_subset` has no such restriction.
    PointPolygons,
    // Appended.
    /// `pipelineRobustness` (`VK_EXT_pipeline_robustness`, core in 1.4): a pipeline states its own
    /// robustness (`VkPipelineRobustnessCreateInfo`) whatever the device enables. A kernel whose
    /// buffer arguments are bound as storage buffers is made with robust buffer access 2 for its
    /// storage buffers (`RuntimeFact::RobustStorageBuffers`).
    PipelineRobustness,
    // Appended.
    /// `VK_EXT_shader_tile_image`'s `shaderTileImageColorReadAccess`: a fragment function reads a
    /// colour attachment at its own pixel through its tile image (`OpColorAttachmentReadEXT`), in
    /// rasterization order (`LoweringInputs::tile_image_attachments`).
    ShaderTileImageColorReadAccess,
}

/// A Vulkan device extension the translator can require.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VkExtension {
    ExtRobustness2,
    ExtImageRobustness,
    ExtShaderAtomicFloat,
    ExtShaderAtomicFloat2,
    ExtShaderImageAtomicInt64,
    ExtShaderStencilExport,
    ExtShaderDemoteToHelperInvocation,
    ExtShaderViewportIndexLayer,
    ExtFragmentShaderInterlock,
    ExtSubgroupSizeControl,
    ExtRasterizationOrderAttachmentAccess,
    ExtVertexAttributeDivisor,
    ExtExternalMemoryHost,
    ExtExtendedDynamicState,
    ExtMutableDescriptorType,
    ExtDescriptorBuffer,
    ExtMeshShader,
    KhrShaderTerminateInvocation,
    KhrShaderMaximalReconvergence,
    KhrShaderSubgroupUniformControlFlow,
    KhrFragmentShaderBarycentric,
    KhrZeroInitializeWorkgroupMemory,
    KhrDynamicRenderingLocalRead,
    KhrVertexAttributeDivisor,
    KhrPushDescriptor,
    KhrMaintenance4,
    KhrSynchronization2,
    KhrShaderUntypedPointers,
    KhrCooperativeMatrix,
    KhrShaderBfloat16,
    KhrRayQuery,
    QcomTileShading,
    KhrMaintenance8,
    // Appended.
    /// `VK_KHR_maintenance5` (core in 1.4): among others, `VK_FORMAT_A8_UNORM`.
    KhrMaintenance5,
    /// `VK_EXT_texture_compression_astc_hdr` (core in 1.3): the ASTC `SFLOAT` formats.
    ExtTextureCompressionAstcHdr,
    /// `VK_IMG_format_pvrtc` (never promoted; deprecated): the PVRTC formats.
    ImgFormatPvrtc,
    /// `VK_EXT_border_color_swizzle`, which requires `VK_EXT_custom_border_color`.
    ExtBorderColorSwizzle,
    /// `VK_EXT_custom_border_color`.
    ExtCustomBorderColor,
    /// `VK_KHR_portability_subset`: a device that lists it must have it enabled.
    KhrPortabilitySubset,
    /// `VK_KHR_dynamic_rendering` (core in 1.3), which `VK_KHR_maintenance5` and
    /// `VK_KHR_dynamic_rendering_local_read` require below 1.3.
    KhrDynamicRendering,
    // Appended.
    /// `VK_KHR_acceleration_structure`, which `VK_KHR_ray_query` requires.
    KhrAccelerationStructure,
    /// `VK_KHR_deferred_host_operations`, which `VK_KHR_acceleration_structure` requires.
    KhrDeferredHostOperations,
    // Appended.
    /// `VK_EXT_depth_range_unrestricted` (never promoted): among others, a copy into a depth
    /// aspect keeps a value outside `[0, 1]`, which Metal's `Depth32Float` textures hold. No
    /// module requires it and the translator reads it nowhere: a module whose depth comparisons
    /// the device makes records `PrecisionNote::RestrictedDepthRange` on every device, and the
    /// consumer announces an upload into a depth image (`restricted-depth-upload`).
    ExtDepthRangeUnrestricted,
    // No module requires any of these.
    /// `VK_EXT_sample_locations` (never promoted, no feature member): programmable sample
    /// locations, as Metal's `setSamplePositions:count:` sets. The translator reads none of it.
    ExtSampleLocations,
    // Appended.
    /// `VK_EXT_extended_dynamic_state2` (core in 1.3): [`VkFeature::ExtendedDynamicState2`].
    ExtExtendedDynamicState2,
    // Appended.
    /// `VK_KHR_shader_quad_control` (never promoted): [`VkFeature::ShaderQuadControl`].
    KhrShaderQuadControl,
    // Appended.
    /// `VK_EXT_attachment_feedback_loop_layout` (never promoted):
    /// [`VkFeature::AttachmentFeedbackLoopLayout`].
    ExtAttachmentFeedbackLoopLayout,
    // Appended.
    /// `VK_KHR_format_feature_flags2` (core in 1.3, no feature member): with it a storage image or
    /// storage texel buffer is read or written through a declaration without a format where its
    /// format's own `STORAGE_READ_WITHOUT_FORMAT` / `STORAGE_WRITE_WITHOUT_FORMAT` bit says, on a
    /// device without `shaderStorageImageReadWithoutFormat` (or `Write`), as the SPIR-V
    /// capabilities `StorageImageReadWithoutFormat` and `StorageImageWriteWithoutFormat` allow.
    KhrFormatFeatureFlags2,
    // Appended.
    /// `VK_EXT_post_depth_coverage` (never promoted, no feature member): a fragment shader's
    /// `SampleMask` input read after the early depth and stencil tests, Metal's
    /// `[[sample_mask, post_depth_coverage]]`, which a device without it refuses
    /// (`Feature::PostDepthCoverage`).
    ExtPostDepthCoverage,
    // Appended.
    /// `VK_EXT_line_rasterization` (promoted to `VK_KHR_line_rasterization`, never core):
    /// [`VkFeature::BresenhamLines`].
    ExtLineRasterization,
    // Appended.
    /// `VK_EXT_4444_formats` (core in 1.3, no feature member):
    /// `VK_FORMAT_A4R4G4B4_UNORM_PACK16` and `VK_FORMAT_A4B4G4R4_UNORM_PACK16`, which hold
    /// `MTLPixelFormatBGRA4Unorm`'s word.
    Ext4444Formats,
    // Appended.
    /// `VK_EXT_pipeline_robustness` (core in 1.4): [`VkFeature::PipelineRobustness`].
    ExtPipelineRobustness,
    // Appended.
    /// `VK_EXT_shader_tile_image` (never promoted): [`VkFeature::ShaderTileImageColorReadAccess`].
    ExtShaderTileImage,
}

/// One subgroup operation class (`VkSubgroupFeatureFlagBits`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubgroupOp {
    Basic,
    Vote,
    Arithmetic,
    Ballot,
    Shuffle,
    ShuffleRelative,
    Clustered,
    Quad,
}

/// Floating-point width named by a float-controls property.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FloatWidth {
    F16,
    F32,
    F64,
}

/// A float-controls property class (`VkPhysicalDeviceFloatControlsProperties`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FloatControl {
    DenormPreserve,
    DenormFlushToZero,
    RoundingModeRte,
    RoundingModeRtz,
    SignedZeroInfNanPreserve,
}

/// A boolean device property the translator can depend on.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VkProperty {
    /// `subgroupSupportedStages` contains the stage.
    SubgroupStage(Stage),
    /// `subgroupSupportedStages` contains the tessellation evaluation stage, which runs a
    /// post-tessellation vertex function.
    SubgroupEvaluationStage,
    /// `subgroupSupportedOperations` contains the operation class.
    SubgroupOperation(SubgroupOp),
    /// `subgroupQuadOperationsInAllStages`.
    SubgroupQuadOperationsInAllStages,
    /// `requiredSubgroupSizeStages` contains the stage.
    RequiredSubgroupSizeStage(Stage),
    /// `requiredSubgroupSizeStages` contains the tessellation evaluation stage.
    RequiredSubgroupSizeEvaluationStage,
    /// A float-controls property for one width.
    FloatControl(FloatControl, FloatWidth),
    /// `denormBehaviorIndependence` is at least `32_BIT_ONLY`.
    DenormIndependence32BitOnly,
    /// `denormBehaviorIndependence` is `ALL`.
    DenormIndependenceAll,
    /// `roundingModeIndependence` is at least `32_BIT_ONLY`.
    RoundingIndependence32BitOnly,
    /// `roundingModeIndependence` is `ALL`.
    RoundingIndependenceAll,
    /// `framebufferColorSampleCounts` has this sample count: every float or fixed-point color
    /// attachment supports it.
    FramebufferColorSampleCount(u32),
    /// `framebufferIntegerColorSampleCounts` has this sample count.
    FramebufferIntegerColorSampleCount(u32),
    /// `framebufferDepthSampleCounts` has this sample count.
    FramebufferDepthSampleCount(u32),
    /// `framebufferStencilSampleCounts` has this sample count.
    FramebufferStencilSampleCount(u32),
    /// `framebufferNoAttachmentsSampleCounts` has this sample count.
    FramebufferNoAttachmentsSampleCount(u32),
    /// `GLSL.std.450 InterpolateAtOffset` reads at the pixel center plus its offset, as
    /// GLSL.std.450 states. No Vulkan query reports it: every device has it. A module that uses the
    /// instruction requires it.
    InterpolateAtOffsetCentered,
    /// A color attachment of this format takes this sample count
    /// (`FormatProperties::color_attachment_sample_counts`): a 2D, optimal-tiling image of the
    /// format with `COLOR_ATTACHMENT` usage has it among its `sampleCounts`. A device's
    /// `framebuffer*ColorSampleCounts` are the counts every format of a kind takes; one format
    /// may take more.
    ColorAttachmentSampleCount(vk::Format, u32),
    /// Native device sampling: the module hands its samples, gathers and comparisons to the
    /// device's own sampler. No Vulkan query reports it: every profile takes it. A module that
    /// leaves a sample to the device's sampler requires it and records
    /// [`PrecisionNote::DeviceSampling`](crate::pipeline::PrecisionNote::DeviceSampling).
    DeviceSampling,
}

/// A numeric device limit the translator checks (`VkPhysicalDeviceLimits` and extension
/// properties).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VkLimit {
    MaxComputeWorkGroupSize(u8),
    MaxComputeWorkGroupInvocations,
    MaxComputeSharedMemorySize,
    MinSubgroupSize,
    MaxSubgroupSize,
    MaxPushConstantsSize,
    MaxBoundDescriptorSets,
    MaxPerStageDescriptorSamplers,
    MaxPerStageDescriptorUniformBuffers,
    MaxPerStageDescriptorStorageBuffers,
    MaxPerStageDescriptorSampledImages,
    MaxPerStageDescriptorStorageImages,
    MaxPerStageResources,
    MaxDescriptorSetUniformBuffers,
    MaxDescriptorSetStorageBuffers,
    MaxDescriptorSetUpdateAfterBindSampledImages,
    MaxPerStageDescriptorUpdateAfterBindSampledImages,
    MaxPerStageUpdateAfterBindResources,
    MaxUpdateAfterBindDescriptorsInAllPools,
    MaxSamplerLodBias,
    MinTexelOffset,
    MaxTexelOffset,
    MinTexelGatherOffset,
    MaxTexelGatherOffset,
    MaxVertexInputAttributes,
    MaxVertexInputBindings,
    MaxVertexOutputComponents,
    MaxTessellationGenerationLevel,
    MaxTessellationEvaluationOutputComponents,
    MaxFragmentInputComponents,
    MaxFragmentOutputAttachments,
    MaxFragmentDualSrcAttachments,
    MaxColorAttachments,
    MaxClipDistances,
    MaxCullDistances,
    MaxCombinedClipAndCullDistances,
    MaxVertexAttribDivisor,
    /// `maxMultiviewViewCount` (Vulkan 1.1): the views of a multiview render pass instance, so
    /// the largest vertex amplification count a render pipeline may declare.
    MaxMultiviewViewCount,
    // Appended.
    MaxPerStageDescriptorAccelerationStructures,
    MaxDescriptorSetAccelerationStructures,
    // Appended.
    /// The Function storage a thread may hold, in bytes: the floor, 16 KiB, on every device, since
    /// no Vulkan property states it (a driver backs Function storage with scratch memory, and past
    /// what it holds can answer wrongly or hang with no error). The call stack of a recursion
    /// through visible functions is Function storage, and a stack past the limit is refused
    /// (`Unsupported{Recursion}` needing it). A render pipeline's function's refusal names 192
    /// KiB, the most Metal was measured to hold, which such a function may keep
    /// (`device::function_storage`).
    FunctionStorageBytesPerThread,
    /// `maxMeshOutputVertices` (`VkPhysicalDeviceMeshShaderPropertiesEXT`): the most vertices a
    /// mesh entry may declare (`OutputVertices`), a mesh type's `NV`.
    MaxMeshOutputVertices,
    /// `maxMeshOutputPrimitives`: the most primitives a mesh entry may declare
    /// (`OutputPrimitivesEXT`), a mesh type's `NP`.
    MaxMeshOutputPrimitives,
    /// `maxMeshOutputComponents`: the scalar components of a mesh entry's user outputs, per
    /// vertex and per primitive together.
    MaxMeshOutputComponents,
    /// `maxMeshOutputMemorySize`: the bytes of a mesh entry's outputs, 16 for each location its
    /// user outputs and its built-in outputs take, at each vertex it declares, and at each
    /// primitive for those written per primitive, each count rounded up to the device's
    /// granularity.
    MaxMeshOutputMemorySize,
    /// `maxMeshPayloadAndOutputMemorySize`: those bytes and the mesh function's payload.
    MaxMeshPayloadAndOutputMemorySize,
    /// `maxTaskSharedMemorySize`: the bytes of workgroup memory an object function's entry may
    /// declare, its threadgroup memory and its mesh grid.
    MaxTaskSharedMemorySize,
    /// `maxMeshSharedMemorySize`: the same for a mesh function's entry, its threadgroup memory and
    /// its primitive count.
    MaxMeshSharedMemorySize,
    /// `maxMeshOutputLayers`: one more than the largest `Layer` a mesh entry may write, so the
    /// layers of a pass a mesh function chooses its slice in.
    MaxMeshOutputLayers,
    /// `maxTaskPayloadSize`: the bytes of an object function's payload, as an object or a mesh
    /// entry declares it.
    MaxTaskPayloadSize,
    /// `maxTaskPayloadAndSharedMemorySize`: an object entry's payload and workgroup memory
    /// together.
    MaxTaskPayloadAndSharedMemorySize,
    /// `maxMeshPayloadAndSharedMemorySize`: a mesh entry's payload and workgroup memory together.
    MaxMeshPayloadAndSharedMemorySize,
}

/// What a format must support for a use (`VkFormatFeatureFlags2`: optimal-tiling features for
/// images, buffer features for vertex and texel buffers).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FormatUsage {
    VertexBuffer,
    UniformTexelBuffer,
    StorageTexelBuffer,
    StorageTexelBufferAtomic,
    SampledImage,
    SampledImageFilterLinear,
    SampledImageFilterMinmax,
    StorageImage,
    StorageImageAtomic,
    ColorAttachment,
    ColorAttachmentBlend,
    DepthStencilAttachment,
    /// A storage image of the format is read through an image declared without a format
    /// (`STORAGE_READ_WITHOUT_FORMAT` in its optimal-tiling features,
    /// `VUID-vkCmdDispatch-OpTypeImage-07028`).
    StorageImageReadWithoutFormat,
    /// A storage image of the format is written through an image declared without a format
    /// (`STORAGE_WRITE_WITHOUT_FORMAT` in its optimal-tiling features, `-07027`).
    StorageImageWriteWithoutFormat,
    /// A storage texel buffer of the format is read through an image declared without a format
    /// (`STORAGE_READ_WITHOUT_FORMAT` in its buffer features, `-07030`).
    StorageTexelBufferReadWithoutFormat,
    /// A storage texel buffer of the format is written through an image declared without a
    /// format (`STORAGE_WRITE_WITHOUT_FORMAT` in its buffer features, `-07029`).
    StorageTexelBufferWriteWithoutFormat,
}

/// A Vulkan API version (`major.minor`); the floor is 1.2 (charter).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ApiVersion {
    pub major: u32,
    pub minor: u32,
}

impl ApiVersion {
    /// Vulkan 1.2, the floor.
    pub const V1_2: ApiVersion = ApiVersion { major: 1, minor: 2 };
    /// Vulkan 1.3.
    pub const V1_3: ApiVersion = ApiVersion { major: 1, minor: 3 };
}

/// A SPIR-V capability an emitted module declares (`OpCapability`), as its raw SPIR-V grammar
/// value, the way [`vk`] carries Vulkan values: a newer grammar's value stays representable, and
/// no SPIR-V crate's type is part of this API. `Debug` prints the grammar name when this crate's
/// grammar knows the value.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct SpirvCapability(u32);

impl SpirvCapability {
    /// The capability with grammar value `raw`.
    pub const fn from_raw(raw: u32) -> SpirvCapability {
        SpirvCapability(raw)
    }

    /// The grammar value (the `OpCapability` operand).
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// The capability of the grammar the builder emits from.
    pub(crate) const fn of(c: crate::spv::Capability) -> SpirvCapability {
        SpirvCapability(c as u32)
    }

    /// The grammar's capability of this value, when the grammar names it.
    pub(crate) fn known(self) -> Option<crate::spv::Capability> {
        crate::spv::Capability::from_u32(self.0)
    }
}

impl fmt::Debug for SpirvCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.known() {
            Some(c) => fmt::Debug::fmt(&c, f),
            None => write!(f, "SpirvCapability({})", self.0),
        }
    }
}

/// A SPIR-V extension an emitted module can declare.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpirvExtension {
    KhrTerminateInvocation,
    ExtDemoteToHelperInvocation,
    ExtFragmentShaderInterlock,
    KhrFragmentShaderBarycentric,
    ExtShaderStencilExport,
    ExtShaderViewportIndexLayer,
    ExtShaderAtomicFloatAdd,
    ExtShaderAtomicFloatMinMax,
    ExtShaderImageInt64,
    KhrWorkgroupMemoryExplicitLayout,
    KhrSubgroupUniformControlFlow,
    KhrMaximalReconvergence,
    KhrFloatControls,
    KhrVulkanMemoryModel,
    KhrShaderDrawParameters,
    KhrPhysicalStorageBuffer,
    ExtDescriptorIndexing,
    ExtShaderAtomicFloat16Add,
    KhrSubgroupRotate,
    // Appended.
    KhrRayQuery,
    // Appended.
    KhrFma,
    // Appended.
    ExtMeshShader,
    // Appended.
    KhrQuadControl,
    // Appended.
    KhrPostDepthCoverage,
    // Appended.
    ExtFloat8,
    // Appended.
    ExtShaderTileImage,
}

/// The SPIR-V capabilities a module's [`Requirements`] list without the feature that enables them,
/// each with that feature: Vulkan also enables them by Vulkan 1.3 or by
/// `VK_KHR_format_feature_flags2`, which `DeviceProfile::check` and
/// `DeviceDescription::required_enables` resolve on the device
/// (`DeviceProfile::without_format_by_format_bits`).
pub(crate) const WITHOUT_FORMAT_CAPABILITIES: [(SpirvCapability, VkFeature); 2] = [
    (
        SpirvCapability::of(crate::spv::Capability::StorageImageReadWithoutFormat),
        VkFeature::ShaderStorageImageReadWithoutFormat,
    ),
    (
        SpirvCapability::of(crate::spv::Capability::StorageImageWriteWithoutFormat),
        VkFeature::ShaderStorageImageWriteWithoutFormat,
    ),
];

/// A shader-stage create flag a module can require (`VkPipelineShaderStageCreateFlags`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StageCreateFlag {
    RequireFullSubgroups,
    AllowVaryingSubgroupSize,
}

/// Everything an emitted module needs from the device.
///
/// A superset of the enable set: SPIR-V declarations, the Vulkan features, extensions, properties,
/// minimum limits, and format usages that enable them, and stage create flags.
///
/// A module's requirements are recorded when it is finalized, from two sources only: what the
/// module contains (its types, variables, builtins, execution modes, and instructions; no
/// lowering writes a capability or extension), and what its stage's subgroup policy needs, which
/// the SPIR-V does not state. A pinned subgroup size adds `subgroupSizeControl`, the stage in
/// `requiredSubgroupSizeStages`, and the size within `minSubgroupSize` and `maxSubgroupSize`; a
/// stage that needs full subgroups adds [`StageCreateFlag::RequireFullSubgroups`]. A pipeline's
/// requirements are the union of its stages', plus, for a render pipeline, what its fixed-function
/// state needs (dynamic states, blending, multisampling, sample counts, multiview, the measured
/// conversions of its vertex input).
///
/// The SPIR-V capabilities `StorageImageReadWithoutFormat` and `StorageImageWriteWithoutFormat`
/// are listed without a feature: Vulkan enables each by `shaderStorageImage{Read,Write}WithoutFormat`,
/// by Vulkan 1.3, or by `VK_KHR_format_feature_flags2` (under which each format's own
/// `STORAGE_{READ,WRITE}_WITHOUT_FORMAT` bit governs its access), and
/// [`DeviceProfile::check`](crate::device::DeviceProfile::check) and
/// [`DeviceDescription::required_enables`](crate::device::DeviceDescription::required_enables)
/// resolve it on the device: the feature where the device has it, else nothing at Vulkan 1.3, else
/// the extension.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Requirements {
    pub api_version: Option<ApiVersion>,
    pub spirv_capabilities: BTreeSet<SpirvCapability>,
    pub spirv_extensions: BTreeSet<SpirvExtension>,
    pub features: BTreeSet<VkFeature>,
    pub extensions: BTreeSet<VkExtension>,
    pub properties: BTreeSet<VkProperty>,
    /// The value each limit must accommodate: a `Max*` limit must be at least this, and a `Min*`
    /// limit (an alignment or a lower bound) at most this.
    pub limits: BTreeMap<VkLimit, u64>,
    pub formats: BTreeSet<(vk::Format, FormatUsage)>,
    pub stage_flags: BTreeSet<StageCreateFlag>,
    /// The denormal-mode independence the entry points' float-controls modes need
    /// (`denormBehaviorIndependence`, RuntimeSpirv VUIDs 06289-06292).
    pub denorm_independence: Independence,
    /// The rounding-mode independence needed (`roundingModeIndependence`).
    pub rounding_independence: Independence,
}

//! Vulkan's own names of the features and extensions the translator names.

use std::ffi::CStr;

use translator::device::{VkExtension, VkFeature};

/// Each extension with its name in Vulkan. A test holds that every name reads back as its extension
/// (`DeviceDescription::from_khronos_json`) and that every extension is here.
pub(crate) const EXTENSIONS: [(VkExtension, &CStr); 53] = [
    (VkExtension::ExtRobustness2, c"VK_EXT_robustness2"),
    (VkExtension::ExtImageRobustness, c"VK_EXT_image_robustness"),
    (
        VkExtension::ExtShaderAtomicFloat,
        c"VK_EXT_shader_atomic_float",
    ),
    (
        VkExtension::ExtShaderAtomicFloat2,
        c"VK_EXT_shader_atomic_float2",
    ),
    (
        VkExtension::ExtShaderImageAtomicInt64,
        c"VK_EXT_shader_image_atomic_int64",
    ),
    (
        VkExtension::ExtShaderStencilExport,
        c"VK_EXT_shader_stencil_export",
    ),
    (
        VkExtension::ExtShaderDemoteToHelperInvocation,
        c"VK_EXT_shader_demote_to_helper_invocation",
    ),
    (
        VkExtension::ExtShaderViewportIndexLayer,
        c"VK_EXT_shader_viewport_index_layer",
    ),
    (
        VkExtension::ExtFragmentShaderInterlock,
        c"VK_EXT_fragment_shader_interlock",
    ),
    (
        VkExtension::ExtSubgroupSizeControl,
        c"VK_EXT_subgroup_size_control",
    ),
    (
        VkExtension::ExtRasterizationOrderAttachmentAccess,
        c"VK_EXT_rasterization_order_attachment_access",
    ),
    (
        VkExtension::ExtVertexAttributeDivisor,
        c"VK_EXT_vertex_attribute_divisor",
    ),
    (
        VkExtension::ExtExternalMemoryHost,
        c"VK_EXT_external_memory_host",
    ),
    (
        VkExtension::ExtExtendedDynamicState,
        c"VK_EXT_extended_dynamic_state",
    ),
    (
        VkExtension::ExtMutableDescriptorType,
        c"VK_EXT_mutable_descriptor_type",
    ),
    (
        VkExtension::ExtDescriptorBuffer,
        c"VK_EXT_descriptor_buffer",
    ),
    (VkExtension::ExtMeshShader, c"VK_EXT_mesh_shader"),
    (
        VkExtension::KhrShaderTerminateInvocation,
        c"VK_KHR_shader_terminate_invocation",
    ),
    (
        VkExtension::KhrShaderMaximalReconvergence,
        c"VK_KHR_shader_maximal_reconvergence",
    ),
    (
        VkExtension::KhrShaderSubgroupUniformControlFlow,
        c"VK_KHR_shader_subgroup_uniform_control_flow",
    ),
    (
        VkExtension::KhrFragmentShaderBarycentric,
        c"VK_KHR_fragment_shader_barycentric",
    ),
    (
        VkExtension::KhrZeroInitializeWorkgroupMemory,
        c"VK_KHR_zero_initialize_workgroup_memory",
    ),
    (
        VkExtension::KhrDynamicRenderingLocalRead,
        c"VK_KHR_dynamic_rendering_local_read",
    ),
    (
        VkExtension::KhrVertexAttributeDivisor,
        c"VK_KHR_vertex_attribute_divisor",
    ),
    (VkExtension::KhrPushDescriptor, c"VK_KHR_push_descriptor"),
    (VkExtension::KhrMaintenance4, c"VK_KHR_maintenance4"),
    (VkExtension::KhrSynchronization2, c"VK_KHR_synchronization2"),
    (
        VkExtension::KhrShaderUntypedPointers,
        c"VK_KHR_shader_untyped_pointers",
    ),
    (
        VkExtension::KhrCooperativeMatrix,
        c"VK_KHR_cooperative_matrix",
    ),
    (VkExtension::KhrShaderBfloat16, c"VK_KHR_shader_bfloat16"),
    (VkExtension::KhrRayQuery, c"VK_KHR_ray_query"),
    (VkExtension::QcomTileShading, c"VK_QCOM_tile_shading"),
    (VkExtension::KhrMaintenance8, c"VK_KHR_maintenance8"),
    (VkExtension::KhrMaintenance5, c"VK_KHR_maintenance5"),
    (
        VkExtension::ExtTextureCompressionAstcHdr,
        c"VK_EXT_texture_compression_astc_hdr",
    ),
    (VkExtension::ImgFormatPvrtc, c"VK_IMG_format_pvrtc"),
    (
        VkExtension::ExtBorderColorSwizzle,
        c"VK_EXT_border_color_swizzle",
    ),
    (
        VkExtension::ExtCustomBorderColor,
        c"VK_EXT_custom_border_color",
    ),
    (
        VkExtension::KhrPortabilitySubset,
        c"VK_KHR_portability_subset",
    ),
    (
        VkExtension::KhrDynamicRendering,
        c"VK_KHR_dynamic_rendering",
    ),
    (
        VkExtension::KhrAccelerationStructure,
        c"VK_KHR_acceleration_structure",
    ),
    (
        VkExtension::KhrDeferredHostOperations,
        c"VK_KHR_deferred_host_operations",
    ),
    (
        VkExtension::ExtDepthRangeUnrestricted,
        c"VK_EXT_depth_range_unrestricted",
    ),
    (VkExtension::ExtSampleLocations, c"VK_EXT_sample_locations"),
    (
        VkExtension::ExtExtendedDynamicState2,
        c"VK_EXT_extended_dynamic_state2",
    ),
    (
        VkExtension::KhrShaderQuadControl,
        c"VK_KHR_shader_quad_control",
    ),
    (
        VkExtension::ExtAttachmentFeedbackLoopLayout,
        c"VK_EXT_attachment_feedback_loop_layout",
    ),
    (
        VkExtension::KhrFormatFeatureFlags2,
        c"VK_KHR_format_feature_flags2",
    ),
    (
        VkExtension::ExtPostDepthCoverage,
        c"VK_EXT_post_depth_coverage",
    ),
    (
        VkExtension::ExtLineRasterization,
        c"VK_EXT_line_rasterization",
    ),
    (VkExtension::Ext4444Formats, c"VK_EXT_4444_formats"),
    (
        VkExtension::ExtPipelineRobustness,
        c"VK_EXT_pipeline_robustness",
    ),
    (VkExtension::ExtShaderTileImage, c"VK_EXT_shader_tile_image"),
];

/// The second name of an extension that has two, which means the same enables.
pub(crate) const SECOND_NAMES: [(VkExtension, &CStr); 4] = [
    (VkExtension::ExtRobustness2, c"VK_KHR_robustness2"),
    (
        VkExtension::ExtRasterizationOrderAttachmentAccess,
        c"VK_ARM_rasterization_order_attachment_access",
    ),
    (
        VkExtension::ExtMutableDescriptorType,
        c"VK_VALVE_mutable_descriptor_type",
    ),
    (
        VkExtension::ExtLineRasterization,
        c"VK_KHR_line_rasterization",
    ),
];

/// The name of `extension`, `None` of one this crate has no name for yet.
pub(crate) fn extension_name(extension: VkExtension) -> Option<&'static CStr> {
    let named = EXTENSIONS.iter().find(|(of, _)| *of == extension);
    named.map(|(_, name)| *name)
}

/// The extension of `name`, by either of its names.
pub(crate) fn extension_of(name: &str) -> Option<VkExtension> {
    let all = EXTENSIONS.iter().chain(&SECOND_NAMES);
    let mut named = all.filter(|(_, of)| of.to_bytes() == name.as_bytes());
    named.next().map(|(extension, _)| *extension)
}

/// The name of `feature`: its member's in `VkPhysicalDevice*Features`, as the translator names each
/// after it.
pub(crate) fn feature_name(feature: VkFeature) -> String {
    let mut name = format!("{feature:?}");
    if let Some(first) = name.get_mut(..1) {
        first.make_ascii_lowercase();
    }
    name
}

/// The feature of `name`.
pub(crate) fn feature_of(name: &str) -> Option<VkFeature> {
    let mut all = VkFeature::ALL.iter().copied();
    all.find(|feature| feature_name(*feature) == name)
}

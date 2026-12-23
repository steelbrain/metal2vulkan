//! `DeviceDescription::query`: read one physical device through `ash`.
//!
//! The result is what the physical device **supports**. A description must record what the
//! consumer **enables** (`device::description`), so the consumer removes every feature and
//! extension it does not enable at `vkCreateDevice` before calling `Device::from_queries`.
//!
//! Which structures are chained follows the same exposure rule as the Khronos JSON reader
//! (`device::khronos`), at the **effective** API version `min(instance, device)` (the Vulkan
//! spec limits a physical device's core functionality to the instance's version): a core
//! `VkPhysicalDeviceVulkanXYFeatures` structure from effective version `X.Y`, and an extension structure when its extension is available or its promotion version is
//! reached, never both for one member (a structure the device does not expose is never chained,
//! which would be invalid usage). Every [`VkFeature`] has exactly one source, checked by an
//! exhaustive match.

use std::collections::BTreeSet;

use ash::vk as avk;

use crate::device::description::{
    AllocationLimits, DeviceDescription, FormatProperties, SubgroupProperties,
};
use crate::device::khronos::extension_from_name;
use crate::device::profile::{FloatControls, FloatWidthControls, Independence, Limits, MeshLimits};
use crate::device::requirements::{ApiVersion, VkFeature};
use crate::device::FormatSupport;
use crate::error::{Capability, DescriptorError, Error, Feature, Unsupported};
use crate::vk;

/// Whether a `VkBool32` is true.
fn on(b: avk::Bool32) -> bool {
    b != avk::FALSE
}

/// The device's available extensions and effective version, deciding which structures may be
/// chained.
struct Exposure {
    /// `min(instance apiVersion, device apiVersion)`.
    api: ApiVersion,
    extensions: BTreeSet<String>,
}

impl Exposure {
    fn core(&self, minor: u32) -> bool {
        self.api >= ApiVersion { major: 1, minor }
    }

    fn ext(&self, names: &[&str]) -> bool {
        names.iter().any(|n| self.extensions.contains(*n))
    }

    /// An extension structure promoted to core `1.minor`.
    fn promoted(&self, names: &[&str], minor: u32) -> bool {
        self.ext(names) || self.core(minor)
    }

    /// An extension structure whose members a structure of core `1.minor` holds, below it.
    fn before(&self, minor: u32, names: &[&str]) -> bool {
        !self.core(minor) && self.ext(names)
    }
}

/// `VkPhysicalDeviceMaintenance8FeaturesKHR`, which `ash 0.38` (Vulkan 1.3.281) predates, laid
/// out as the registry defines it (`vk.xml`: `sType`, `pNext`, `VkBool32 maintenance8`; extension
/// number 575, so its structure type is `1000000000 + 574 * 1000`). It extends
/// `VkPhysicalDeviceFeatures2`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Maintenance8Features {
    s_type: avk::StructureType,
    p_next: *mut std::ffi::c_void,
    maintenance8: avk::Bool32,
}

impl Default for Maintenance8Features {
    fn default() -> Self {
        Maintenance8Features {
            s_type: <Self as avk::TaggedStructure>::STRUCTURE_TYPE,
            p_next: std::ptr::null_mut(),
            maintenance8: avk::FALSE,
        }
    }
}

// SAFETY: the layout is the registry's `VkPhysicalDeviceMaintenance8FeaturesKHR`, which begins
// with `sType` and `pNext` as every chained structure must, and this is its structure type.
unsafe impl avk::TaggedStructure for Maintenance8Features {
    const STRUCTURE_TYPE: avk::StructureType = avk::StructureType::from_raw(1_000_574_000);
}

// SAFETY: the registry lists `VkPhysicalDeviceFeatures2` in the structure's `structextends`.
unsafe impl avk::ExtendsPhysicalDeviceFeatures2 for Maintenance8Features {}

/// Defines a chain of structures from one table: for each, its field, its type, and whether the
/// device `x` describes exposes it. The core structure and those of Vulkan 1.1 and 1.2 are always
/// read; a structure the device does not expose is not chained, and stays zeroed.
macro_rules! chain {
    (
        $(#[$doc:meta])*
        $chain:ident: $head:ident.$member:ident by $read:ident, $core:ident, $v11:ident, $v12:ident;
        $x:ident; $($field:ident: $ty:ty => $exposed:expr;)*
    ) => {
        $(#[$doc])*
        #[derive(Default)]
        struct $chain {
            core: avk::$core,
            v11: avk::$v11<'static>,
            v12: avk::$v12<'static>,
            $($field: $ty,)*
        }

        impl $chain {
            /// Reads the structures the device exposes.
            ///
            /// # Safety
            /// `pd` is a physical device of `instance`, and `x` holds its extensions and an
            /// effective version (`min(instance, device)`) of at least 1.2.
            unsafe fn query(
                instance: &ash::Instance,
                pd: avk::PhysicalDevice,
                $x: &Exposure,
            ) -> $chain {
                let mut c = $chain::default();
                c.core = {
                    let mut head = avk::$head::default()
                        .push_next(&mut c.v11)
                        .push_next(&mut c.v12);
                    $(if $exposed {
                        head = head.push_next(&mut c.$field);
                    })*
                    // SAFETY: the caller guarantees `pd` belongs to `instance` at version ≥ 1.2;
                    // every chained structure is exposed and lives until the call returns.
                    unsafe { instance.$read(pd, &mut head) };
                    head.$member
                };
                c
            }
        }
    };
}

chain! {
    /// Every feature structure the core reads.
    FeatureChain: PhysicalDeviceFeatures2.features by get_physical_device_features2,
        PhysicalDeviceFeatures, PhysicalDeviceVulkan11Features, PhysicalDeviceVulkan12Features;
    x;
    v13: avk::PhysicalDeviceVulkan13Features<'static> => x.core(3);
    // Promoted to 1.3: read only below 1.3.
    image_robustness: avk::PhysicalDeviceImageRobustnessFeatures<'static> =>
        x.before(3, &["VK_EXT_image_robustness"]);
    subgroup_size_control: avk::PhysicalDeviceSubgroupSizeControlFeatures<'static> =>
        x.before(3, &["VK_EXT_subgroup_size_control"]);
    demote: avk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'static> =>
        x.before(3, &["VK_EXT_shader_demote_to_helper_invocation"]);
    terminate: avk::PhysicalDeviceShaderTerminateInvocationFeatures<'static> =>
        x.before(3, &["VK_KHR_shader_terminate_invocation"]);
    zero_init: avk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures<'static> =>
        x.before(3, &["VK_KHR_zero_initialize_workgroup_memory"]);
    sync2: avk::PhysicalDeviceSynchronization2Features<'static> =>
        x.before(3, &["VK_KHR_synchronization2"]);
    maintenance4: avk::PhysicalDeviceMaintenance4Features<'static> =>
        x.before(3, &["VK_KHR_maintenance4"]);
    // Promoted to 1.4 (no `Vulkan14Features` in `ash 0.38`): read through their own structures.
    local_read: avk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR<'static> =>
        x.promoted(&["VK_KHR_dynamic_rendering_local_read"], 4);
    divisor: avk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR<'static> =>
        x.promoted(&["VK_KHR_vertex_attribute_divisor", "VK_EXT_vertex_attribute_divisor"], 4);
    maintenance5: avk::PhysicalDeviceMaintenance5FeaturesKHR<'static> =>
        x.promoted(&["VK_KHR_maintenance5"], 4);
    pipeline_robustness: avk::PhysicalDevicePipelineRobustnessFeaturesEXT<'static> =>
        x.promoted(&["VK_EXT_pipeline_robustness"], 4);
    // Extension-only.
    robustness2: avk::PhysicalDeviceRobustness2FeaturesEXT<'static> =>
        x.ext(&["VK_EXT_robustness2", "VK_KHR_robustness2"]);
    atomic_float: avk::PhysicalDeviceShaderAtomicFloatFeaturesEXT<'static> =>
        x.ext(&["VK_EXT_shader_atomic_float"]);
    atomic_float2: avk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT<'static> =>
        x.ext(&["VK_EXT_shader_atomic_float2"]);
    image_atomic_int64: avk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT<'static> =>
        x.ext(&["VK_EXT_shader_image_atomic_int64"]);
    maximal_reconvergence: avk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static> =>
        x.ext(&["VK_KHR_shader_maximal_reconvergence"]);
    quad_control: avk::PhysicalDeviceShaderQuadControlFeaturesKHR<'static> =>
        x.ext(&["VK_KHR_shader_quad_control"]);
    uniform_control_flow: avk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR<'static> =>
        x.ext(&["VK_KHR_shader_subgroup_uniform_control_flow"]);
    derivatives: avk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'static> =>
        x.ext(&["VK_KHR_compute_shader_derivatives", "VK_NV_compute_shader_derivatives"]);
    barycentric: avk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR<'static> =>
        x.ext(&["VK_KHR_fragment_shader_barycentric"]);
    interlock: avk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT<'static> =>
        x.ext(&["VK_EXT_fragment_shader_interlock"]);
    raster_order: avk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT<'static> =>
        x.ext(&[
            "VK_EXT_rasterization_order_attachment_access",
            "VK_ARM_rasterization_order_attachment_access",
        ]);
    dynamic_state: avk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'static> =>
        x.before(3, &["VK_EXT_extended_dynamic_state"]);
    dynamic_state2: avk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'static> =>
        x.before(3, &["VK_EXT_extended_dynamic_state2"]);
    feedback_loop: avk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'static> =>
        x.ext(&["VK_EXT_attachment_feedback_loop_layout"]);
    tile_image: avk::PhysicalDeviceShaderTileImageFeaturesEXT<'static> =>
        x.ext(&["VK_EXT_shader_tile_image"]);
    maintenance8: Maintenance8Features => x.ext(&["VK_KHR_maintenance8"]);
    border_color_swizzle: avk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'static> =>
        x.ext(&["VK_EXT_border_color_swizzle"]);
    line_rasterization: avk::PhysicalDeviceLineRasterizationFeaturesEXT<'static> =>
        x.ext(&["VK_EXT_line_rasterization", "VK_KHR_line_rasterization"]);
    ray_query: avk::PhysicalDeviceRayQueryFeaturesKHR<'static> => x.ext(&["VK_KHR_ray_query"]);
    acceleration_structure: avk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static> =>
        x.ext(&["VK_KHR_acceleration_structure"]);
    portability_subset: avk::PhysicalDevicePortabilitySubsetFeaturesKHR<'static> =>
        x.ext(&["VK_KHR_portability_subset"]);
    mesh_shader: avk::PhysicalDeviceMeshShaderFeaturesEXT<'static> =>
        x.ext(&["VK_EXT_mesh_shader"]);
}

/// The feature table: one source per [`VkFeature`]. The generated `match` has no wildcard, so
/// adding a `VkFeature` variant without a source here is a compile error.
macro_rules! feature_sources {
    ($c:ident, $x:ident; $($feature:ident => $source:expr;)*) => {
        /// Whether the device supports `feature`, from the queried structures.
        fn supports(feature: VkFeature, $c: &FeatureChain, $x: &Exposure) -> bool {
            match feature {
                $(VkFeature::$feature => $source,)*
            }
        }
    };
}

/// A 1.3 core member, or its pre-1.3 extension structure's member.
macro_rules! v13_or {
    ($c:ident . $member:ident, $ext:ident . $ext_member:ident) => {
        on($c.v13.$member) || on($c.$ext.$ext_member)
    };
}

feature_sources! { c, x;
    RobustImageAccess => v13_or!(c.robust_image_access, image_robustness.robust_image_access);
    RobustImageAccess2 => on(c.robustness2.robust_image_access2);
    NullDescriptor => on(c.robustness2.null_descriptor);
    ShaderInt8 => on(c.v12.shader_int8);
    ShaderInt16 => on(c.core.shader_int16);
    ShaderInt64 => on(c.core.shader_int64);
    ShaderFloat16 => on(c.v12.shader_float16);
    ShaderFloat64 => on(c.core.shader_float64);
    StorageBuffer8BitAccess => on(c.v12.storage_buffer8_bit_access);
    UniformAndStorageBuffer8BitAccess => on(c.v12.uniform_and_storage_buffer8_bit_access);
    StoragePushConstant8 => on(c.v12.storage_push_constant8);
    StorageBuffer16BitAccess => on(c.v11.storage_buffer16_bit_access);
    UniformAndStorageBuffer16BitAccess => on(c.v11.uniform_and_storage_buffer16_bit_access);
    StoragePushConstant16 => on(c.v11.storage_push_constant16);
    StorageInputOutput16 => on(c.v11.storage_input_output16);
    ShaderBufferInt64Atomics => on(c.v12.shader_buffer_int64_atomics);
    ShaderSharedInt64Atomics => on(c.v12.shader_shared_int64_atomics);
    ShaderImageInt64Atomics => on(c.image_atomic_int64.shader_image_int64_atomics);
    ShaderBufferFloat32Atomics => on(c.atomic_float.shader_buffer_float32_atomics);
    ShaderSharedFloat32Atomics => on(c.atomic_float.shader_shared_float32_atomics);
    ShaderImageFloat32Atomics => on(c.atomic_float.shader_image_float32_atomics);
    BufferDeviceAddress => on(c.v12.buffer_device_address);
    ScalarBlockLayout => on(c.v12.scalar_block_layout);
    UniformBufferStandardLayout => on(c.v12.uniform_buffer_standard_layout);
    VulkanMemoryModel => on(c.v12.vulkan_memory_model);
    VulkanMemoryModelDeviceScope => on(c.v12.vulkan_memory_model_device_scope);
    ShaderZeroInitializeWorkgroupMemory => v13_or!(
        c.shader_zero_initialize_workgroup_memory,
        zero_init.shader_zero_initialize_workgroup_memory
    );
    VertexPipelineStoresAndAtomics => on(c.core.vertex_pipeline_stores_and_atomics);
    FragmentStoresAndAtomics => on(c.core.fragment_stores_and_atomics);
    ShaderDrawParameters => on(c.v11.shader_draw_parameters);
    GeometryShader => on(c.core.geometry_shader);
    ShaderTessellationAndGeometryPointSize =>
        on(c.core.shader_tessellation_and_geometry_point_size);
    TessellationShader => on(c.core.tessellation_shader);
    SampleRateShading => on(c.core.sample_rate_shading);
    DualSrcBlend => on(c.core.dual_src_blend);
    LogicOp => on(c.core.logic_op);
    AlphaToOne => on(c.core.alpha_to_one);
    IndependentBlend => on(c.core.independent_blend);
    ShaderClipDistance => on(c.core.shader_clip_distance);
    ShaderCullDistance => on(c.core.shader_cull_distance);
    ShaderOutputLayer => on(c.v12.shader_output_layer);
    ShaderOutputViewportIndex => on(c.v12.shader_output_viewport_index);
    Multiview => on(c.v11.multiview);
    MultiviewTessellationShader => on(c.v11.multiview_tessellation_shader);
    FragmentShaderBarycentric => on(c.barycentric.fragment_shader_barycentric);
    FragmentShaderPixelInterlock => on(c.interlock.fragment_shader_pixel_interlock);
    ShaderDemoteToHelperInvocation => v13_or!(
        c.shader_demote_to_helper_invocation,
        demote.shader_demote_to_helper_invocation
    );
    ShaderTerminateInvocation => v13_or!(
        c.shader_terminate_invocation,
        terminate.shader_terminate_invocation
    );
    DynamicRenderingLocalRead => on(c.local_read.dynamic_rendering_local_read);
    RasterizationOrderColorAttachmentAccess =>
        on(c.raster_order.rasterization_order_color_attachment_access);
    VertexAttributeInstanceRateDivisor => on(c.divisor.vertex_attribute_instance_rate_divisor);
    DrawIndirectFirstInstance => on(c.core.draw_indirect_first_instance);
    MultiDrawIndirect => on(c.core.multi_draw_indirect);
    DepthClamp => on(c.core.depth_clamp);
    DepthBiasClamp => on(c.core.depth_bias_clamp);
    FillModeNonSolid => on(c.core.fill_mode_non_solid);
    ImageCubeArray => on(c.core.image_cube_array);
    ShaderImageGatherExtended => on(c.core.shader_image_gather_extended);
    ShaderResourceMinLod => on(c.core.shader_resource_min_lod);
    SamplerAnisotropy => on(c.core.sampler_anisotropy);
    DrawIndirectCount => on(c.v12.draw_indirect_count);
    SamplerMirrorClampToEdge => on(c.v12.sampler_mirror_clamp_to_edge);
    ShaderStorageImageMultisample => on(c.core.shader_storage_image_multisample);
    ShaderStorageImageExtendedFormats => on(c.core.shader_storage_image_extended_formats);
    ShaderStorageImageReadWithoutFormat => on(c.core.shader_storage_image_read_without_format);
    ShaderStorageImageWriteWithoutFormat => on(c.core.shader_storage_image_write_without_format);
    OcclusionQueryPrecise => on(c.core.occlusion_query_precise);
    FullDrawIndexUint32 => on(c.core.full_draw_index_uint32);
    RuntimeDescriptorArray => on(c.v12.runtime_descriptor_array);
    DescriptorBindingPartiallyBound => on(c.v12.descriptor_binding_partially_bound);
    DescriptorBindingSampledImageUpdateAfterBind =>
        on(c.v12.descriptor_binding_sampled_image_update_after_bind);
    DescriptorBindingStorageImageUpdateAfterBind =>
        on(c.v12.descriptor_binding_storage_image_update_after_bind);
    DescriptorBindingUniformTexelBufferUpdateAfterBind =>
        on(c.v12.descriptor_binding_uniform_texel_buffer_update_after_bind);
    DescriptorBindingStorageTexelBufferUpdateAfterBind =>
        on(c.v12.descriptor_binding_storage_texel_buffer_update_after_bind);
    DescriptorBindingUpdateUnusedWhilePending =>
        on(c.v12.descriptor_binding_update_unused_while_pending);
    ShaderSampledImageArrayNonUniformIndexing =>
        on(c.v12.shader_sampled_image_array_non_uniform_indexing);
    ShaderStorageImageArrayNonUniformIndexing =>
        on(c.v12.shader_storage_image_array_non_uniform_indexing);
    ShaderStorageBufferArrayNonUniformIndexing =>
        on(c.v12.shader_storage_buffer_array_non_uniform_indexing);
    ShaderUniformTexelBufferArrayNonUniformIndexing =>
        on(c.v12.shader_uniform_texel_buffer_array_non_uniform_indexing);
    ShaderStorageTexelBufferArrayNonUniformIndexing =>
        on(c.v12.shader_storage_texel_buffer_array_non_uniform_indexing);
    SubgroupSizeControl =>
        v13_or!(c.subgroup_size_control, subgroup_size_control.subgroup_size_control);
    ComputeFullSubgroups =>
        v13_or!(c.compute_full_subgroups, subgroup_size_control.compute_full_subgroups);
    ShaderSubgroupExtendedTypes => on(c.v12.shader_subgroup_extended_types);
    ShaderMaximalReconvergence => on(c.maximal_reconvergence.shader_maximal_reconvergence);
    ShaderQuadControl => on(c.quad_control.shader_quad_control);
    ShaderSubgroupUniformControlFlow =>
        on(c.uniform_control_flow.shader_subgroup_uniform_control_flow);
    ComputeDerivativeGroupLinear => on(c.derivatives.compute_derivative_group_linear);
    Maintenance4 => v13_or!(c.maintenance4, maintenance4.maintenance4);
    Synchronization2 => v13_or!(c.synchronization2, sync2.synchronization2);
    // Core in 1.3 without a feature bit; the extension's own bit below 1.3.
    ExtendedDynamicState => x.core(3) || on(c.dynamic_state.extended_dynamic_state);
    ExtendedDynamicState2 => x.core(3) || on(c.dynamic_state2.extended_dynamic_state2);
    AttachmentFeedbackLoopLayout => on(c.feedback_loop.attachment_feedback_loop_layout);
    ShaderUniformBufferArrayDynamicIndexing =>
        on(c.core.shader_uniform_buffer_array_dynamic_indexing);
    ShaderSampledImageArrayDynamicIndexing =>
        on(c.core.shader_sampled_image_array_dynamic_indexing);
    ShaderStorageBufferArrayDynamicIndexing =>
        on(c.core.shader_storage_buffer_array_dynamic_indexing);
    ShaderStorageImageArrayDynamicIndexing =>
        on(c.core.shader_storage_image_array_dynamic_indexing);
    ShaderUniformTexelBufferArrayDynamicIndexing =>
        on(c.v12.shader_uniform_texel_buffer_array_dynamic_indexing);
    ShaderStorageTexelBufferArrayDynamicIndexing =>
        on(c.v12.shader_storage_texel_buffer_array_dynamic_indexing);
    ShaderInputAttachmentArrayDynamicIndexing =>
        on(c.v12.shader_input_attachment_array_dynamic_indexing);
    ShaderBufferFloat16Atomics => on(c.atomic_float2.shader_buffer_float16_atomics);
    ShaderSharedFloat16Atomics => on(c.atomic_float2.shader_shared_float16_atomics);
    ShaderBufferFloat64Atomics => on(c.atomic_float.shader_buffer_float64_atomics);
    ShaderSharedFloat64Atomics => on(c.atomic_float.shader_shared_float64_atomics);
    MultiViewport => on(c.core.multi_viewport);
    Maintenance8 => on(c.maintenance8.maintenance8);
    BorderColorSwizzle => on(c.border_color_swizzle.border_color_swizzle);
    BorderColorSwizzleFromImage => on(c.border_color_swizzle.border_color_swizzle_from_image);
    BresenhamLines => on(c.line_rasterization.bresenham_lines);
    RayQuery => on(c.ray_query.ray_query);
    AccelerationStructure => on(c.acceleration_structure.acceleration_structure);
    ConstantAlphaColorBlendFactors =>
        on(c.portability_subset.constant_alpha_color_blend_factors);
    VertexAttributeAccessBeyondStride =>
        on(c.portability_subset.vertex_attribute_access_beyond_stride);
    SamplerMipLodBias => on(c.portability_subset.sampler_mip_lod_bias);
    MutableComparisonSamplers => on(c.portability_subset.mutable_comparison_samplers);
    ShaderSampleRateInterpolationFunctions =>
        on(c.portability_subset.shader_sample_rate_interpolation_functions);
    MultisampleArrayImage => on(c.portability_subset.multisample_array_image);
    ImageView2DOn3DImage => on(c.portability_subset.image_view2_d_on3_d_image);
    SeparateStencilMaskRef => on(c.portability_subset.separate_stencil_mask_ref);
    ImageViewFormatSwizzle => on(c.portability_subset.image_view_format_swizzle);
    PointPolygons => on(c.portability_subset.point_polygons);
    Maintenance5 => on(c.maintenance5.maintenance5);
    PipelineRobustness => on(c.pipeline_robustness.pipeline_robustness);
    TaskShader => on(c.mesh_shader.task_shader);
    MeshShader => on(c.mesh_shader.mesh_shader);
    ShaderTileImageColorReadAccess => on(c.tile_image.shader_tile_image_color_read_access);
}

chain! {
    /// The property structures read.
    PropertyChain: PhysicalDeviceProperties2.properties by get_physical_device_properties2,
        PhysicalDeviceProperties, PhysicalDeviceVulkan11Properties,
        PhysicalDeviceVulkan12Properties;
    x;
    v13: avk::PhysicalDeviceVulkan13Properties<'static> => x.core(3);
    subgroup_size_control: avk::PhysicalDeviceSubgroupSizeControlProperties<'static> =>
        x.before(3, &["VK_EXT_subgroup_size_control"]);
    maintenance4: avk::PhysicalDeviceMaintenance4Properties<'static> =>
        x.before(3, &["VK_KHR_maintenance4"]);
    divisor_khr: avk::PhysicalDeviceVertexAttributeDivisorPropertiesKHR<'static> =>
        x.promoted(&["VK_KHR_vertex_attribute_divisor"], 4);
    divisor_ext: avk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT<'static> =>
        !x.promoted(&["VK_KHR_vertex_attribute_divisor"], 4)
        && x.ext(&["VK_EXT_vertex_attribute_divisor"]);
    portability: avk::PhysicalDevicePortabilitySubsetPropertiesKHR<'static> =>
        x.ext(&["VK_KHR_portability_subset"]);
    acceleration_structure: avk::PhysicalDeviceAccelerationStructurePropertiesKHR<'static> =>
        x.ext(&["VK_KHR_acceleration_structure"]);
    mesh_shader: avk::PhysicalDeviceMeshShaderPropertiesEXT<'static> =>
        x.ext(&["VK_EXT_mesh_shader"]);
    maintenance5: avk::PhysicalDeviceMaintenance5PropertiesKHR<'static> =>
        x.promoted(&["VK_KHR_maintenance5"], 4);
    robustness2: avk::PhysicalDeviceRobustness2PropertiesEXT<'static> =>
        x.ext(&["VK_EXT_robustness2", "VK_KHR_robustness2"]);
}

impl DeviceDescription {
    /// Reads one physical device: its version, identity, available extensions and features, the
    /// limits and properties the core consumes, and the format properties of exactly
    /// [`FormatSupport::queries_for`] its version and available extensions.
    ///
    /// The result describes what the device **supports**; remove what the consumer does not enable
    /// before `Device::from_queries`. `instance_api_version` is the `VkApplicationInfo::apiVersion`
    /// the instance was created with (e.g. `vk::ApiVersion::from_packed(app_info.api_version)`):
    /// the Vulkan spec limits the device's core functionality to `min(instance, device)` version,
    /// so the description's `api_version`, the structures chained, and every feature sourced from a
    /// core version follow that minimum, never the device's own version alone. Only the
    /// physical-device query entry points are called; nothing is created and no device is opened.
    ///
    /// Errors: an effective version below Vulkan 1.2 is `Unsupported{VulkanVersion}` (nothing
    /// beyond `vkGetPhysicalDeviceProperties` is called then); a failed extension enumeration is
    /// `InvalidDescriptor(DeviceDescription)`.
    ///
    /// # Safety
    /// `physical_device` is a physical device enumerated from `instance`, and
    /// `instance_api_version` is at most the `apiVersion` `instance` was created with (a lower
    /// value is valid and only narrows the description; a higher one makes the chained core
    /// structures invalid usage).
    pub unsafe fn query(
        instance: &ash::Instance,
        physical_device: avk::PhysicalDevice,
        instance_api_version: ApiVersion,
    ) -> Result<DeviceDescription, Error> {
        // SAFETY: the caller's contract (a Vulkan 1.0 entry point).
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let api = vk::ApiVersion::from_packed(props.api_version).min(instance_api_version);
        if api < ApiVersion::V1_2 {
            return Err(Unsupported::needs(
                Feature::VulkanVersion,
                Capability::ApiVersion(ApiVersion::V1_2),
            )
            .into());
        }
        // SAFETY: the caller's contract.
        let listed = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|e| {
                Error::InvalidDescriptor(DescriptorError::DeviceDescription {
                    detail: format!("vkEnumerateDeviceExtensionProperties failed: {e}"),
                })
            })?;
        let extensions: BTreeSet<String> = listed
            .iter()
            .filter_map(|e| e.extension_name_as_c_str().ok())
            .filter_map(|c| c.to_str().ok())
            .map(str::to_owned)
            .collect();
        let exposure = Exposure { api, extensions };

        // SAFETY: the caller's contract, with the extensions and the version read above.
        let features = unsafe { FeatureChain::query(instance, physical_device, &exposure) };
        // SAFETY: as above.
        let properties = unsafe { PropertyChain::query(instance, physical_device, &exposure) };

        let mut desc = DeviceDescription::new(api);
        desc.driver_version = props.driver_version;
        desc.vendor_id = props.vendor_id;
        desc.device_id = props.device_id;
        desc.device_name = props
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        desc.device_type = Some(props.device_type.into());
        desc.driver_id = Some(properties.v12.driver_id.into());
        desc.extensions = exposure
            .extensions
            .iter()
            .filter_map(|n| extension_from_name(n))
            .collect();
        desc.features = VkFeature::ALL
            .iter()
            .copied()
            .filter(|&f| supports(f, &features, &exposure))
            .collect();
        desc.limits = limits(&props.limits, &properties, &exposure);
        // Supported, not enabled: a pipeline may name it without the feature
        // (`Limits::robust_buffer_access2`); `false` where the structure is not chained.
        desc.limits.robust_buffer_access2 = on(features.robustness2.robust_buffer_access2);
        desc.allocation = allocation(&properties);
        desc.subgroup = subgroup(&properties, &exposure);
        desc.float_controls = float_controls(&properties.v12);
        // No query reports where a driver departs from the specifications, and translation reads
        // no driver identity (`Device::from_queries`). `VkFormatProperties3` where the effective
        // version or an available extension has it, whose storage-without-format bits decide per
        // format.
        desc.khr_format_feature_flags2 =
            exposure.extensions.contains("VK_KHR_format_feature_flags2");
        for format in FormatSupport::queries_for(api, &desc.extensions) {
            let mut p = if desc.has_format_feature_flags2() {
                let mut p3 = avk::FormatProperties3::default();
                let mut p2 = avk::FormatProperties2::default().push_next(&mut p3);
                // SAFETY: the caller's contract; the device's version or one of its available
                // extensions defines every queried format, and `VkFormatProperties3`
                // (`vkGetPhysicalDeviceFormatProperties2` is Vulkan 1.1, below the floor).
                unsafe {
                    instance.get_physical_device_format_properties2(
                        physical_device,
                        format.into(),
                        &mut p2,
                    )
                };
                FormatProperties {
                    linear_tiling: vk::FormatFeatureFlags2::from_raw(
                        p3.linear_tiling_features.as_raw(),
                    ),
                    optimal_tiling: vk::FormatFeatureFlags2::from_raw(
                        p3.optimal_tiling_features.as_raw(),
                    ),
                    buffer: vk::FormatFeatureFlags2::from_raw(p3.buffer_features.as_raw()),
                    color_attachment_sample_counts: vk::SampleCountFlags::empty(),
                }
            } else {
                // SAFETY: as above.
                let p = unsafe {
                    instance.get_physical_device_format_properties(physical_device, format.into())
                };
                FormatProperties::from_legacy(
                    vk::FormatFeatureFlags::from_raw(p.linear_tiling_features.as_raw()),
                    vk::FormatFeatureFlags::from_raw(p.optimal_tiling_features.as_raw()),
                    vk::FormatFeatureFlags::from_raw(p.buffer_features.as_raw()),
                )
            };
            // SAFETY: as above.
            p.color_attachment_sample_counts =
                unsafe { color_attachment_sample_counts(instance, physical_device, format, &p) }?;
            if p != FormatProperties::default() {
                desc.formats.formats.insert(format, p);
            }
        }
        Ok(desc)
    }
}

/// The device's allocation sizes: `maxMemoryAllocationSize`, and `maxBufferSize` where Vulkan 1.3
/// or `VK_KHR_maintenance4` reports it (0 otherwise).
fn allocation(p: &PropertyChain) -> AllocationLimits {
    AllocationLimits::new(
        p.v11.max_memory_allocation_size,
        // At most one of the two is chained.
        p.v13.max_buffer_size.max(p.maintenance4.max_buffer_size),
    )
}

/// The sample counts of a color attachment of `format` with properties `p`
/// ([`FormatProperties::color_attachment_sample_counts`]): those of a 2D, optimal-tiling image with
/// `COLOR_ATTACHMENT` usage and no flags where `p`'s optimal tiling has `COLOR_ATTACHMENT`, and
/// none otherwise or where the device takes no such image.
///
/// # Safety
/// `physical_device` belongs to `instance`, whose version or available extensions define
/// `format`.
unsafe fn color_attachment_sample_counts(
    instance: &ash::Instance,
    physical_device: avk::PhysicalDevice,
    format: vk::Format,
    p: &FormatProperties,
) -> Result<vk::SampleCountFlags, Error> {
    if !p
        .optimal_tiling
        .contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT)
    {
        return Ok(vk::SampleCountFlags::empty());
    }
    let info = avk::PhysicalDeviceImageFormatInfo2::default()
        .format(format.into())
        .ty(avk::ImageType::TYPE_2D)
        .tiling(avk::ImageTiling::OPTIMAL)
        .usage(avk::ImageUsageFlags::COLOR_ATTACHMENT);
    let mut properties = avk::ImageFormatProperties2::default();
    // SAFETY: the caller's contract (`vkGetPhysicalDeviceImageFormatProperties2` is Vulkan 1.1,
    // below the floor).
    match unsafe {
        instance.get_physical_device_image_format_properties2(
            physical_device,
            &info,
            &mut properties,
        )
    } {
        Ok(()) => Ok(vk::SampleCountFlags::from_raw(
            properties.image_format_properties.sample_counts.as_raw(),
        )),
        Err(avk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Ok(vk::SampleCountFlags::empty()),
        Err(e) => Err(Error::InvalidDescriptor(
            DescriptorError::DeviceDescription {
                detail: format!(
                    "vkGetPhysicalDeviceImageFormatProperties2 of a {format:?} color \
                     attachment failed: {e}"
                ),
            },
        )),
    }
}

/// The device's limits; one of a structure it does not expose is 0 (or `false`).
fn limits(l: &avk::PhysicalDeviceLimits, p: &PropertyChain, x: &Exposure) -> Limits {
    let v12 = &p.v12;
    Limits {
        max_compute_work_group_size: l.max_compute_work_group_size,
        max_compute_work_group_invocations: l.max_compute_work_group_invocations,
        max_compute_shared_memory_size: l.max_compute_shared_memory_size,
        max_push_constants_size: l.max_push_constants_size,
        max_bound_descriptor_sets: l.max_bound_descriptor_sets,
        max_per_stage_descriptor_samplers: l.max_per_stage_descriptor_samplers,
        max_per_stage_descriptor_uniform_buffers: l.max_per_stage_descriptor_uniform_buffers,
        max_per_stage_descriptor_storage_buffers: l.max_per_stage_descriptor_storage_buffers,
        max_per_stage_descriptor_sampled_images: l.max_per_stage_descriptor_sampled_images,
        max_per_stage_descriptor_storage_images: l.max_per_stage_descriptor_storage_images,
        max_per_stage_resources: l.max_per_stage_resources,
        max_descriptor_set_samplers: l.max_descriptor_set_samplers,
        max_descriptor_set_uniform_buffers: l.max_descriptor_set_uniform_buffers,
        max_descriptor_set_storage_buffers: l.max_descriptor_set_storage_buffers,
        max_descriptor_set_sampled_images: l.max_descriptor_set_sampled_images,
        max_descriptor_set_storage_images: l.max_descriptor_set_storage_images,
        max_descriptor_set_update_after_bind_sampled_images: v12
            .max_descriptor_set_update_after_bind_sampled_images,
        max_per_stage_descriptor_update_after_bind_sampled_images: v12
            .max_per_stage_descriptor_update_after_bind_sampled_images,
        max_per_stage_update_after_bind_resources: v12.max_per_stage_update_after_bind_resources,
        max_update_after_bind_descriptors_in_all_pools: v12
            .max_update_after_bind_descriptors_in_all_pools,
        max_storage_buffer_range: l.max_storage_buffer_range,
        max_uniform_buffer_range: l.max_uniform_buffer_range,
        min_storage_buffer_offset_alignment: l.min_storage_buffer_offset_alignment,
        min_uniform_buffer_offset_alignment: l.min_uniform_buffer_offset_alignment,
        max_sampler_lod_bias_bits: l.max_sampler_lod_bias.to_bits(),
        max_sampler_anisotropy_bits: l.max_sampler_anisotropy.to_bits(),
        min_texel_offset: l.min_texel_offset,
        max_texel_offset: l.max_texel_offset,
        min_texel_gather_offset: l.min_texel_gather_offset,
        max_texel_gather_offset: l.max_texel_gather_offset,
        min_interpolation_offset_bits: l.min_interpolation_offset.to_bits(),
        max_interpolation_offset_bits: l.max_interpolation_offset.to_bits(),
        max_image_dimension_1d: l.max_image_dimension1_d,
        max_image_dimension_2d: l.max_image_dimension2_d,
        max_image_dimension_3d: l.max_image_dimension3_d,
        max_image_dimension_cube: l.max_image_dimension_cube,
        max_vertex_input_attributes: l.max_vertex_input_attributes,
        max_vertex_input_bindings: l.max_vertex_input_bindings,
        max_vertex_input_attribute_offset: l.max_vertex_input_attribute_offset,
        max_vertex_input_binding_stride: l.max_vertex_input_binding_stride,
        max_vertex_output_components: l.max_vertex_output_components,
        max_tessellation_generation_level: l.max_tessellation_generation_level,
        max_tessellation_evaluation_output_components: l
            .max_tessellation_evaluation_output_components,
        max_fragment_input_components: l.max_fragment_input_components,
        max_fragment_output_attachments: l.max_fragment_output_attachments,
        max_fragment_dual_src_attachments: l.max_fragment_dual_src_attachments,
        max_color_attachments: l.max_color_attachments,
        max_clip_distances: l.max_clip_distances,
        max_cull_distances: l.max_cull_distances,
        max_combined_clip_and_cull_distances: l.max_combined_clip_and_cull_distances,
        // At most one of the two is chained.
        max_vertex_attrib_divisor: (p.divisor_khr.max_vertex_attrib_divisor)
            .max(p.divisor_ext.max_vertex_attrib_divisor),
        max_per_stage_descriptor_acceleration_structures: p
            .acceleration_structure
            .max_per_stage_descriptor_acceleration_structures,
        max_descriptor_set_acceleration_structures: p
            .acceleration_structure
            .max_descriptor_set_acceleration_structures,
        // The KHR (1.4) property; an EXT-only divisor cannot report it and reads `false`.
        supports_non_zero_first_instance: on(p.divisor_khr.supports_non_zero_first_instance),
        // The portability subset's stride rule (exposed means enabled).
        min_vertex_input_binding_stride_alignment: x
            .ext(&["VK_KHR_portability_subset"])
            .then_some(p.portability.min_vertex_input_binding_stride_alignment),
        framebuffer_color_sample_counts: vk::SampleCountFlags::from_raw(
            l.framebuffer_color_sample_counts.as_raw(),
        ),
        framebuffer_depth_sample_counts: vk::SampleCountFlags::from_raw(
            l.framebuffer_depth_sample_counts.as_raw(),
        ),
        max_multiview_view_count: p.v11.max_multiview_view_count,
        framebuffer_integer_color_sample_counts: vk::SampleCountFlags::from_raw(
            p.v12.framebuffer_integer_color_sample_counts.as_raw(),
        ),
        framebuffer_stencil_sample_counts: vk::SampleCountFlags::from_raw(
            l.framebuffer_stencil_sample_counts.as_raw(),
        ),
        framebuffer_no_attachments_sample_counts: vk::SampleCountFlags::from_raw(
            l.framebuffer_no_attachments_sample_counts.as_raw(),
        ),
        mesh: mesh_limits(&p.mesh_shader),
        max_point_size: crate::device::whole_point_size(l.point_size_range[1]),
        line_width_range_bits: l.line_width_range.map(f32::to_bits),
        line_width_granularity_bits: l.line_width_granularity.to_bits(),
        strict_lines: on(l.strict_lines),
        non_strict_wide_lines_use_parallelogram: on(p
            .maintenance5
            .non_strict_wide_lines_use_parallelogram),
        early_fragment_multisample_coverage_after_sample_counting: on(p
            .maintenance5
            .early_fragment_multisample_coverage_after_sample_counting),
        sub_pixel_precision_bits: l.sub_pixel_precision_bits,
        // A feature, set where the description reads its features (`DeviceDescription::query`).
        robust_buffer_access2: false,
        robust_buffer_access_update_after_bind: on(v12.robust_buffer_access_update_after_bind),
        robust_storage_buffer_access_size_alignment: p
            .robustness2
            .robust_storage_buffer_access_size_alignment,
        max_per_stage_descriptor_update_after_bind_storage_buffers: v12
            .max_per_stage_descriptor_update_after_bind_storage_buffers,
        max_descriptor_set_update_after_bind_storage_buffers: v12
            .max_descriptor_set_update_after_bind_storage_buffers,
        robust_uniform_buffer_access_size_alignment: p
            .robustness2
            .robust_uniform_buffer_access_size_alignment,
        max_per_stage_descriptor_update_after_bind_uniform_buffers: v12
            .max_per_stage_descriptor_update_after_bind_uniform_buffers,
        max_descriptor_set_update_after_bind_uniform_buffers: v12
            .max_descriptor_set_update_after_bind_uniform_buffers,
    }
}

/// `VkPhysicalDeviceMeshShaderPropertiesEXT`'s limits.
fn mesh_limits(m: &avk::PhysicalDeviceMeshShaderPropertiesEXT<'_>) -> MeshLimits {
    MeshLimits {
        max_task_work_group_total_count: m.max_task_work_group_total_count,
        max_task_work_group_count: m.max_task_work_group_count,
        max_task_work_group_invocations: m.max_task_work_group_invocations,
        max_task_work_group_size: m.max_task_work_group_size,
        max_task_payload_size: m.max_task_payload_size,
        max_task_shared_memory_size: m.max_task_shared_memory_size,
        max_task_payload_and_shared_memory_size: m.max_task_payload_and_shared_memory_size,
        max_mesh_work_group_total_count: m.max_mesh_work_group_total_count,
        max_mesh_work_group_count: m.max_mesh_work_group_count,
        max_mesh_work_group_invocations: m.max_mesh_work_group_invocations,
        max_mesh_work_group_size: m.max_mesh_work_group_size,
        max_mesh_shared_memory_size: m.max_mesh_shared_memory_size,
        max_mesh_payload_and_shared_memory_size: m.max_mesh_payload_and_shared_memory_size,
        max_mesh_output_memory_size: m.max_mesh_output_memory_size,
        max_mesh_payload_and_output_memory_size: m.max_mesh_payload_and_output_memory_size,
        max_mesh_output_components: m.max_mesh_output_components,
        max_mesh_output_vertices: m.max_mesh_output_vertices,
        max_mesh_output_primitives: m.max_mesh_output_primitives,
        max_mesh_output_layers: m.max_mesh_output_layers,
        mesh_output_per_vertex_granularity: m.mesh_output_per_vertex_granularity,
        mesh_output_per_primitive_granularity: m.mesh_output_per_primitive_granularity,
    }
}

fn subgroup(p: &PropertyChain, x: &Exposure) -> SubgroupProperties {
    let v11 = &p.v11;
    // Subgroup size control properties: 1.3 core, or the extension structure below 1.3.
    let (min_size, max_size, max_wg_subgroups, required) = if x.core(3) {
        let v = &p.v13;
        (
            v.min_subgroup_size,
            v.max_subgroup_size,
            v.max_compute_workgroup_subgroups,
            v.required_subgroup_size_stages,
        )
    } else {
        let v = &p.subgroup_size_control;
        (
            v.min_subgroup_size,
            v.max_subgroup_size,
            v.max_compute_workgroup_subgroups,
            v.required_subgroup_size_stages,
        )
    };
    SubgroupProperties {
        size: v11.subgroup_size,
        supported_stages: v11.subgroup_supported_stages.into(),
        supported_operations: v11.subgroup_supported_operations.into(),
        quad_operations_in_all_stages: on(v11.subgroup_quad_operations_in_all_stages),
        min_size,
        max_size,
        max_compute_workgroup_subgroups: max_wg_subgroups,
        required_size_stages: required.into(),
    }
}

fn float_controls(v12: &avk::PhysicalDeviceVulkan12Properties<'_>) -> FloatControls {
    let independence = |i: avk::ShaderFloatControlsIndependence| match i {
        avk::ShaderFloatControlsIndependence::ALL => Independence::All,
        avk::ShaderFloatControlsIndependence::TYPE_32_ONLY => Independence::Only32Bit,
        // `NONE` or a value this version does not know: the most constrained contract.
        _ => Independence::None,
    };
    FloatControls {
        f16: FloatWidthControls {
            denorm_preserve: on(v12.shader_denorm_preserve_float16),
            denorm_flush_to_zero: on(v12.shader_denorm_flush_to_zero_float16),
            rounding_rte: on(v12.shader_rounding_mode_rte_float16),
            rounding_rtz: on(v12.shader_rounding_mode_rtz_float16),
            signed_zero_inf_nan_preserve: on(v12.shader_signed_zero_inf_nan_preserve_float16),
        },
        f32: FloatWidthControls {
            denorm_preserve: on(v12.shader_denorm_preserve_float32),
            denorm_flush_to_zero: on(v12.shader_denorm_flush_to_zero_float32),
            rounding_rte: on(v12.shader_rounding_mode_rte_float32),
            rounding_rtz: on(v12.shader_rounding_mode_rtz_float32),
            signed_zero_inf_nan_preserve: on(v12.shader_signed_zero_inf_nan_preserve_float32),
        },
        f64: FloatWidthControls {
            denorm_preserve: on(v12.shader_denorm_preserve_float64),
            denorm_flush_to_zero: on(v12.shader_denorm_flush_to_zero_float64),
            rounding_rte: on(v12.shader_rounding_mode_rte_float64),
            rounding_rtz: on(v12.shader_rounding_mode_rtz_float64),
            signed_zero_inf_nan_preserve: on(v12.shader_signed_zero_inf_nan_preserve_float64),
        },
        denorm_independence: independence(v12.denorm_behavior_independence),
        rounding_independence: independence(v12.rounding_mode_independence),
    }
}

//! The floor: the Vulkan version, extensions, features, limits, queue family and memory types the
//! runtime requires of every device, the optional features it uses only where a device reports
//! them, each choosing one of two forms, and those it enables where reported with no second form.
//!
//! [`PhysicalDevice::check`](crate::PhysicalDevice::check) queries a physical device and decides;
//! the decision is a pure function of what it read, so a test can hand it any set of answers.
//! Which memory types a buffer can use Vulkan answers only for a created device, so
//! [`Device::new`](crate::Device::new) makes that last choice on the device.

use crate::export::{ExportHandle, Exports};
use crate::facts::ImageQuery;
use crate::surface::{InPlaceTiling, MOD_LINEAR};
use ash::vk;
use metal2vulkan::device::{EnableSet, VkExtension, VkFeature, KERNEL_BUFFER_BINDINGS};
use metal2vulkan::pipeline::IN_PLACE_COLORS;
use std::ffi::{CStr, CString};
use std::fmt;

/// No Metal counterpart: the Vulkan version the runtime requires of the instance and of every
/// device.
pub const VERSION: u32 = vk::API_VERSION_1_3;

/// No Metal counterpart: the instance extensions the runtime requires: presenting goes through a
/// swapchain on the runtime's own device.
pub const INSTANCE_EXTENSIONS: &[&CStr] = &[ash::khr::surface::NAME];

/// No Metal counterpart: the instance extensions instance creation enables where the loader offers
/// them: the listing of portability devices, which the floor then checks as it checks any device.
pub const OPTIONAL_INSTANCE_EXTENSIONS: &[&CStr] = &[ash::khr::portability_enumeration::NAME];

/// The device extensions the runtime requires and device creation enables: presenting, null
/// descriptors and image reads out of range answered by the device, and lines drawn
/// by Bresenham's rule, Metal's at one sample a pixel (`VK_EXT_line_rasterization`'s
/// `bresenhamLines`).
pub const DEVICE_EXTENSIONS: &[&CStr] = &[
    ash::khr::swapchain::NAME,
    ash::ext::robustness2::NAME,
    ash::ext::line_rasterization::NAME,
];

/// No Metal counterpart: the time domains a device with clock calibration reads together, by
/// which a device's calibration extension qualifies: its own clock, and the host clock of
/// [`host_time`](crate::host_time) ([`HOST_DOMAIN`](crate::HOST_DOMAIN)).
pub const TIME_DOMAINS: [vk::TimeDomainKHR; 2] =
    [vk::TimeDomainKHR::DEVICE, crate::times::HOST_DOMAIN];

/// The clock calibration extensions, in the order the floor takes them: device creation enables
/// the first the device lists whose own time-domain query holds both of [`TIME_DOMAINS`], the KHR
/// before the EXT it was promoted from, whose commands and structures are the same. A device with
/// neither places GPU times by its completions (`times::Calibration`).
pub(crate) const CALIBRATED_TIMESTAMP_EXTENSIONS: [&CStr; 2] = [
    ash::khr::calibrated_timestamps::NAME,
    ash::ext::calibrated_timestamps::NAME,
];

/// The device extensions device creation enables where the device lists them: the SIMD groups'
/// reconvergence modes, each for the optional features of its own, quad control and the fragment
/// shader interlock, for `shaderQuadControl` and `fragmentShaderPixelInterlock` where the device
/// reports them, the shader stencil export, through which a fragment function's `[[stencil]]`
/// output is the fragment's stencil reference (`FragStencilRefEXT`), the coverage after the early
/// depth and stencil tests, which has no feature, the portability subset, which
/// Vulkan requires enabled where a device lists it, with the portability features the floor asks
/// of such a device and those of the others the translator names that it states, the vertex attribute divisor's two extensions, for the step-rate feature
/// of their own: the KHR, and the EXT it was promoted from, whose feature and pipeline structures
/// are the same and which a device may list alone, the imports' three: host memory by its
/// address ([`Device::import_host_memory`](crate::Device::import_host_memory)), and a dma-buf
/// (`Device::import_dma_buf`, on Unix) through the fd's, and the
/// exports' ([`Device::new_exported_block`](crate::Device::new_exported_block)): the fd's and
/// the dma-buf's again, an NT handle's, and the foreign queue family a dma-buf's ownership
/// transfers name, and the DRM format modifier, through which a dma-buf's surface lies in place
/// ([`Device::new_exported_surface`](crate::Device::new_exported_surface)), and
/// `VK_NV_linear_color_attachment`, with its `linearColorAttachment` feature where the device
/// reports it, through which an opaque handle's surface plane whose `LINEAR` tiling renders only
/// as a linear colour attachment lies in place, `VK_EXT_device_fault`, with its `deviceFault`
/// feature, which Vulkan requires of a device that lists it, through which a lost device's fault
/// report is read once, at its first loss ([`DeviceLoss::fault`](crate::DeviceLoss::fault)),
/// `VK_EXT_pipeline_robustness`, with its `pipelineRobustness` feature where the device reports it,
/// through which a kernel's pipeline contains its buffer arguments' storage buffers by robust
/// buffer access 2, `VK_KHR_maintenance8` ([`MAINTENANCE8`]), for the
/// optional feature of its own, `VK_KHR_maintenance5`, with its `maintenance5` feature, which
/// Vulkan requires of a device that lists it, for the granularity of a render pass's area
/// ([`Device::render_area_granularity`](crate::Device::render_area_granularity)) and for the usage
/// of an indirect command buffer's preprocess memory, `VK_EXT_extended_dynamic_state`, with its
/// `extendedDynamicState` feature where the device reports it, which adds no form and no state of
/// the runtime's, and `VK_EXT_sample_locations`, which has no feature, through which a render pass
/// rasterizes at the sample positions its descriptor sets, where its properties hold them
/// ([`Device::programmable_sample_positions_supported`](crate::Device::programmable_sample_positions_supported)),
/// and `VK_EXT_shader_image_atomic_int64`, with its `shaderImageInt64Atomics` feature where the
/// device reports it, through which a texture atomic updates a `ulong` texel.
pub const OPTIONAL_EXTENSIONS: &[&CStr] = &[
    ash::khr::shader_maximal_reconvergence::NAME,
    ash::khr::shader_subgroup_uniform_control_flow::NAME,
    ash::khr::shader_quad_control::NAME,
    ash::ext::fragment_shader_interlock::NAME,
    ash::ext::shader_stencil_export::NAME,
    ash::ext::post_depth_coverage::NAME,
    ash::khr::portability_subset::NAME,
    ash::khr::vertex_attribute_divisor::NAME,
    ash::ext::vertex_attribute_divisor::NAME,
    ash::ext::external_memory_host::NAME,
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::khr::external_memory_win32::NAME,
    ash::ext::queue_family_foreign::NAME,
    ash::ext::image_drm_format_modifier::NAME,
    ash::nv::linear_color_attachment::NAME,
    ash::ext::device_fault::NAME,
    ash::ext::pipeline_robustness::NAME,
    ash::khr::maintenance5::NAME,
    MAINTENANCE8,
    ash::ext::extended_dynamic_state::NAME,
    ash::ext::sample_locations::NAME,
    ash::ext::shader_image_atomic_int64::NAME,
];

/// No Metal counterpart: `VK_KHR_maintenance8`, which ash 0.38 does not bind: one of
/// [`OPTIONAL_EXTENSIONS`], for its feature `maintenance8` ([`Maintenance8Features`]), through
/// which a sample at a texel offset the shader computes takes the offset as its own `Offset`
/// operand.
pub const MAINTENANCE8: &CStr = c"VK_KHR_maintenance8";

/// No Metal counterpart: `VkPhysicalDeviceMaintenance8FeaturesKHR`, of `VK_KHR_maintenance8`,
/// which ash 0.38 does not declare, laid out as the registry defines it (`sType`, `pNext`,
/// `maintenance8`), as the floor reads and enables it ([`Features`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Maintenance8Features {
    s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    /// `maintenance8`.
    pub maintenance8: vk::Bool32,
}

// SAFETY: plain data; the chain pointer is cleared once the structure is read, as ash's
// structures' are.
unsafe impl Send for Maintenance8Features {}
// SAFETY: as above.
unsafe impl Sync for Maintenance8Features {}
// SAFETY: it starts with `sType` and `pNext`, as the chain requires, and the registry lists both
// structures in its `structextends`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Maintenance8Features {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for Maintenance8Features {}

impl Default for Maintenance8Features {
    fn default() -> Maintenance8Features {
        Maintenance8Features {
            // `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR`: extension number
            // 575, offset 0.
            s_type: vk::StructureType::from_raw(1_000_574_000),
            p_next: std::ptr::null_mut(),
            maintenance8: vk::FALSE,
        }
    }
}

/// The structure's size and members' offsets, as the registry's C declaration lays them out on a
/// 64-bit target: a wrong declaration fails the build, not a driver call.
#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<Maintenance8Features>() == 24);
    assert!(offset_of!(Maintenance8Features, p_next) == 8);
    assert!(offset_of!(Maintenance8Features, maintenance8) == 16);
};

/// The device extensions of the attachment feedback loop, through which a draw reads, through a
/// texture, an attachment its own pass renders (Metal's texture read of a render target):
/// `VK_EXT_attachment_feedback_loop_layout`, its layout and its image usage,
/// `VK_EXT_attachment_feedback_loop_dynamic_state`, its enable as dynamic state, which every render
/// pipeline takes and each draw sets: the colour aspect for a draw that reads an attachment
/// through the loop, none for any other, and `VK_KHR_dynamic_rendering_local_read`, through which
/// a by-region barrier inside the rendering orders a read through the loop at the fragment's own
/// pixel after the draws before it. Device creation enables the three, with their features, where
/// the device lists the three and reports the three features, and none of them otherwise. A
/// device without them, one with the loop's two alone included, reads attachments through a copy
/// of the image, and renders every pass through a render pass object
/// (`Capabilities::feedback_loop`).
pub const ATTACHMENT_READ_EXTENSIONS: &[&CStr] = &[
    ash::ext::attachment_feedback_loop_layout::NAME,
    ash::ext::attachment_feedback_loop_dynamic_state::NAME,
    ash::khr::dynamic_rendering_local_read::NAME,
];

/// The device extension of a colour attachment's tile image (`VK_EXT_shader_tile_image`), through
/// which a fragment function's `[[color(n)]]` read (Metal's programmable blending) reads the
/// attachment at its own pixel, coherent, in rasterization order, as Metal orders it, with no
/// barrier and no end of the rendering. Device creation enables it, with its colour read feature
/// (`shaderTileImageColorReadAccess`), where the device has the attachment feedback loop
/// (`Capabilities::feedback_loop`), lists it, reports that feature and reports
/// `shaderTileImageCoherentReadAccelerated`, on a driver without
/// [`DriverBug::ShaderTileImageColorRead`], and not otherwise
/// (`Capabilities::tile_image_color_read`). A device without it reads through the feedback loop,
/// ordered between draws alone, or without that through a render pass object's input attachments,
/// ordered within a draw too where [`RASTER_ORDER_EXTENSIONS`] is enabled
/// (`Capabilities::raster_order`) and between draws alone elsewhere. A read through it is
/// undefined in a helper invocation where the device's
/// `shaderTileImageReadFromHelperInvocation` is false (`PrecisionNote::UndefinedFetchInHelpers`,
/// on every such read).
pub const TILE_IMAGE_EXTENSIONS: &[&CStr] = &[ash::ext::shader_tile_image::NAME];

/// No Metal counterpart: the device extension that turns a colour attachment's writes off beside
/// its write mask (`VK_EXT_color_write_enable`). Device creation enables it, with its feature
/// `colorWriteEnable`, on a driver of the row [`DriverBug::SecondOutputBesideColors`] alone, where
/// the device lists it and reports that feature, and not otherwise. There a render pipeline that
/// blends colour attachment 0 by a second output beside an attachment 1 its function does not write
/// keeps that attachment's writes off by it, in the pipeline.
pub const COLOR_WRITE_EXTENSIONS: &[&CStr] = &[ash::ext::color_write_enable::NAME];

/// No Metal counterpart: the device extension of unified image layouts
/// (`VK_KHR_unified_image_layouts`, which ash 0.38 does not bind), through which the general
/// layout serves every use of an image as well as each use's own layout does. Device creation
/// enables it, with its feature `unifiedImageLayouts` ([`UnifiedImageLayoutsFeatures`]) and not
/// `unifiedImageLayoutsVideo`, where the device lists it and reports that feature, and not
/// otherwise (`Capabilities::unified_layouts`). On such a device every image of the runtime's
/// keeps the general layout as its home, and a pass, blit, copy or staging write moves no image
/// out of it; the feedback layout of a read through the attachment feedback loop, a drawable's
/// present layout and an image's first use from the undefined layout stay as they are on every
/// device. A device without it keeps each image in its use's own layout, with the moves between
/// them.
pub const UNIFIED_LAYOUT_EXTENSIONS: &[&CStr] = &[c"VK_KHR_unified_image_layouts"];

/// No Metal counterpart: `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR`, of
/// `VK_KHR_unified_image_layouts` ([`UNIFIED_LAYOUT_EXTENSIONS`]), which ash 0.38 does not declare,
/// laid out as the registry defines it (`sType`, `pNext`, `unifiedImageLayouts`,
/// `unifiedImageLayoutsVideo`), as the floor reads and enables it ([`Features`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UnifiedImageLayoutsFeatures {
    s_type: vk::StructureType,
    pub(crate) p_next: *mut std::ffi::c_void,
    /// `unifiedImageLayouts`.
    pub unified_image_layouts: vk::Bool32,
    /// `unifiedImageLayoutsVideo`: read, never enabled; the runtime makes no video image.
    pub unified_image_layouts_video: vk::Bool32,
}

// SAFETY: plain data; the chain pointer is cleared once the structure is read, as ash's
// structures' are.
unsafe impl Send for UnifiedImageLayoutsFeatures {}
// SAFETY: as above.
unsafe impl Sync for UnifiedImageLayoutsFeatures {}
// SAFETY: it starts with `sType` and `pNext`, as the chain requires, and the registry lists both
// structures in its `structextends`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for UnifiedImageLayoutsFeatures {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for UnifiedImageLayoutsFeatures {}

impl Default for UnifiedImageLayoutsFeatures {
    fn default() -> UnifiedImageLayoutsFeatures {
        UnifiedImageLayoutsFeatures {
            // `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR`: extension
            // number 528, offset 0.
            s_type: vk::StructureType::from_raw(1_000_527_000),
            p_next: std::ptr::null_mut(),
            unified_image_layouts: vk::FALSE,
            unified_image_layouts_video: vk::FALSE,
        }
    }
}

/// The structure's size and members' offsets, as the registry's C declaration lays them out on a
/// 64-bit target: a wrong declaration fails the build, not a driver call.
#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<UnifiedImageLayoutsFeatures>() == 24);
    assert!(offset_of!(UnifiedImageLayoutsFeatures, p_next) == 8);
    assert!(offset_of!(UnifiedImageLayoutsFeatures, unified_image_layouts) == 16);
    assert!(offset_of!(UnifiedImageLayoutsFeatures, unified_image_layouts_video) == 20);
};

/// The device extension of rasterization-order attachment access
/// (`VK_EXT_rasterization_order_attachment_access`), through which a fragment function's
/// `[[color(n)]]` read (Metal's programmable blending) in place through an input attachment sees
/// the colour writes of earlier primitives of its own draw at its pixel, as Metal orders it.
/// Device creation enables it, with its colour feature (`rasterizationOrderColorAttachmentAccess`)
/// and never its depth and stencil ones, where the device lacks the attachment feedback loop
/// (`Capabilities::feedback_loop`), lists it and reports that feature, and not otherwise
/// (`Capabilities::raster_order`): the own inputs subpass of a render pass object, which reads a
/// pass's colours as its input attachments, takes its colour flag, and so do that subpass's
/// pipelines that read input attachments, and no other pipeline. A device without it orders such
/// a read after earlier draws alone (`PrecisionNote::UnorderedFetchWithinDraw`, on every such
/// read).
pub const RASTER_ORDER_EXTENSIONS: &[&CStr] =
    &[ash::ext::rasterization_order_attachment_access::NAME];

/// The device extension of a sampler's border colour through a view's component mapping
/// (`VK_EXT_border_color_swizzle`), after `VK_EXT_custom_border_color`, which it requires and of
/// which no feature is enabled: device creation enables both, with the border swizzle's two
/// features (`borderColorSwizzle` and `borderColorSwizzleFromImage`), where the device lists them
/// and reports `borderColorSwizzleFromImage`, and none otherwise. No form differs: no sampler's
/// create info chains
/// `VkSamplerBorderColorComponentMappingCreateInfoEXT` on any device, since a sampler in the arrays
/// meets every view, and the structure names one mapping. Where the feature is enabled, an
/// opaque-black border sampled through a view whose mapping is not the identity reads through the
/// view's mapping, as Metal's border does through the swizzle; elsewhere Vulkan leaves that texel
/// undefined, and the sampler state's static note says so on every device
/// ([`SamplerState::precision_note`](crate::SamplerState::precision_note)).
pub const BORDER_SWIZZLE_EXTENSIONS: &[&CStr] = &[
    ash::ext::custom_border_color::NAME,
    ash::ext::border_color_swizzle::NAME,
];

/// The device extension of a fragment function's `[[barycentric_coord]]`
/// (`VK_KHR_fragment_shader_barycentric`): device creation enables it, with its feature
/// `fragmentShaderBarycentric`, where the device lists it and reports the feature, and neither
/// otherwise, so [`Device::extensions`](crate::Device::extensions) names it only with its feature.
pub const BARYCENTRIC_EXTENSIONS: &[&CStr] = &[ash::khr::fragment_shader_barycentric::NAME];

/// The device extension of Metal's object and mesh functions (`VK_EXT_mesh_shader`): device
/// creation enables it, with three features (`taskShader`, `meshShader` and `multiDrawIndirect`),
/// where the device lists it and reports all three, and none of them otherwise, so
/// [`Device::extensions`](crate::Device::extensions) names it only with its stages. A device
/// without them refuses every mesh render pipeline state (the translator's
/// `Unsupported{MeshShading}`, naming what the device lacks).
pub const MESH_EXTENSIONS: &[&CStr] = &[ash::ext::mesh_shader::NAME];

/// The device extension of a strip's restart index of the program's own
/// (`VK_EXT_primitive_restart_index`): device creation enables it, with `primitiveRestartIndex`,
/// where the device lists it and reports the feature, and neither otherwise. A device without it
/// refuses the index ([`Capabilities::primitive_restart_index`]).
pub const RESTART_INDEX_EXTENSIONS: &[&CStr] = &[crate::restart::NAME];

pub use crate::restart::RestartIndexFeatures;

/// The device extension of lists that restart (`VK_EXT_primitive_topology_list_restart`): device
/// creation enables it, with `primitiveTopologyListRestart`, where the device lists it and reports
/// the feature, and neither otherwise. A device without it refuses an index that lists restart at
/// too ([`Capabilities::primitive_restart_in_lists`]).
pub const LIST_RESTART_EXTENSIONS: &[&CStr] = &[ash::ext::primitive_topology_list_restart::NAME];

/// The device extensions of graphics pipeline libraries (`VK_KHR_pipeline_library`, and
/// `VK_EXT_graphics_pipeline_library`, which requires it): device creation enables both, with
/// `graphicsPipelineLibrary`, where the device lists both, reports the feature and answers
/// `graphicsPipelineLibraryFastLinking` and
/// `graphicsPipelineLibraryIndependentInterpolationDecoration`
/// (`VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT`), on a driver without
/// [`DriverBug::PipelineLibraries`], and neither otherwise
/// ([`Capabilities::pipeline_libraries`]). With them every render content's `VkPipeline` is a fast
/// link of the content's libraries; without them it is one whole `VkPipeline`, as each is made
/// there.
pub const PIPELINE_LIBRARY_EXTENSIONS: &[&CStr] = &[
    ash::khr::pipeline_library::NAME,
    ash::ext::graphics_pipeline_library::NAME,
];

/// The device extension of a clip volume whose z reaches from `-w` (`VK_EXT_depth_clip_control`):
/// device creation enables it, with `depthClipControl`, where the device lists it and reports the
/// feature, and neither otherwise. A device without it refuses a render pass in OpenGL mode
/// ([`Capabilities::depth_clip_control`]).
pub const DEPTH_CLIP_CONTROL_EXTENSIONS: &[&CStr] = &[ash::ext::depth_clip_control::NAME];

/// The device extension of a primitive's flat inputs read from its last vertex
/// (`VK_EXT_provoking_vertex`, for Apple's `setProvokingVertexMode:`): device creation enables it,
/// with its feature `provokingVertexLast` and never the transform feedback one, where the device
/// lists it, reports the feature and answers `provokingVertexModePerPipeline`
/// (`VkPhysicalDeviceProvokingVertexPropertiesEXT`), by which pipelines of both modes draw in one
/// render pass instance, and neither otherwise ([`Capabilities::provoking_vertex_last`]). A device
/// without it refuses `ProvokingVertexMode::LastVertex`
/// ([`RenderCommandEncoder::set_provoking_vertex_mode`](crate::RenderCommandEncoder::set_provoking_vertex_mode)).
pub const PROVOKING_VERTEX_EXTENSIONS: &[&CStr] = &[ash::ext::provoking_vertex::NAME];

/// The device extension of Metal's indirect command buffers of draws,
/// `VK_EXT_device_generated_commands`. Its preprocess memory takes one structure of
/// `VK_KHR_maintenance5` ([`OPTIONAL_EXTENSIONS`]) beside it (`VkBufferUsageFlags2CreateInfoKHR`,
/// for `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT`). Device creation enables it, with
/// `deviceGeneratedCommands`, where the device lists both, reports both features and offers what
/// [`IndirectCommandLimits`] needs at least; and not otherwise, where a device without the two
/// runs an indirect command buffer's commands as `INDIRECT_DRAWS` says and one that lists both
/// refuses the buffer (`IndirectCommandsKind::Extension`). No other path reads it, so no other form
/// differs.
pub const INDIRECT_COMMANDS: &[&CStr] = &[crate::dgc::NAME];

pub use crate::dgc::DgcFeatures;

/// No Metal counterpart: how the device runs the commands of an indirect command buffer, decided
/// once, at the floor's check ([`Capabilities::indirect_commands`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndirectCommandForm {
    /// By `vkCmdExecuteGeneratedCommandsEXT`, on a device that offers [`INDIRECT_COMMANDS`].
    Generated(IndirectCommandLimits),
    /// As the draws of multi-draws over the commands' records (`vkCmdDrawIndirect`,
    /// `vkCmdDrawIndirectCount`), whose functions read what each command states in its record
    /// (`VariantKey::indirect_records`), on a device that does not list both of
    /// [`INDIRECT_COMMANDS`] and reports `multiDrawIndirect` and `drawIndirectCount`.
    Draws {
        /// The most commands of one multi-draw, `maxDrawIndirectCount`.
        most: u32,
        /// Whether a multi-draw runs the tessellation stages, as an execution of patch draws does:
        /// on every driver but one of [`DriverBug::IndirectPatchInstances`].
        tessellation_stages: bool,
    },
}

impl IndirectCommandForm {
    /// What the form offers a buffer's execution. Multi-draws bound neither the commands of a
    /// buffer, which runs in as many as its commands take, nor their tokens.
    pub(crate) fn limits(self) -> IndirectCommandLimits {
        match self {
            IndirectCommandForm::Generated(limits) => limits,
            IndirectCommandForm::Draws {
                tessellation_stages,
                ..
            } => IndirectCommandLimits {
                sequences: u32::MAX,
                tokens: u32::MAX,
                tessellation_stages,
            },
        }
    }
}

/// No Metal counterpart: what a device with [`INDIRECT_COMMANDS`] offers an indirect command
/// buffer's execution: the most commands one execution runs and tokens a command takes
/// (`VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT`'s `maxIndirectSequenceCount` and
/// `maxIndirectCommandsTokenCount`), and whether its executions run the tessellation stages (its
/// `supportedIndirectCommandsShaderStages`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectCommandLimits {
    /// `maxIndirectSequenceCount`.
    pub sequences: u32,
    /// `maxIndirectCommandsTokenCount`.
    pub tokens: u32,
    /// `supportedIndirectCommandsShaderStages` holds the tessellation control and evaluation
    /// stages, which an execution of patch draws of either kind runs: a buffer of them is refused
    /// without
    /// (`IndirectCommandsKind::TessellationStages`).
    pub tessellation_stages: bool,
}

/// The translator's name for an extension device creation enables, where the translator names it.
pub(crate) fn shader_extension(name: &CStr) -> Option<VkExtension> {
    if name == ash::khr::shader_maximal_reconvergence::NAME {
        Some(VkExtension::KhrShaderMaximalReconvergence)
    } else if name == ash::khr::shader_subgroup_uniform_control_flow::NAME {
        Some(VkExtension::KhrShaderSubgroupUniformControlFlow)
    } else if name == ash::khr::shader_quad_control::NAME {
        Some(VkExtension::KhrShaderQuadControl)
    } else if name == ash::ext::fragment_shader_interlock::NAME {
        Some(VkExtension::ExtFragmentShaderInterlock)
    } else if name == ash::khr::fragment_shader_barycentric::NAME {
        Some(VkExtension::KhrFragmentShaderBarycentric)
    } else if name == ash::ext::shader_stencil_export::NAME {
        Some(VkExtension::ExtShaderStencilExport)
    } else if name == ash::ext::post_depth_coverage::NAME {
        Some(VkExtension::ExtPostDepthCoverage)
    } else if name == ash::ext::robustness2::NAME {
        Some(VkExtension::ExtRobustness2)
    } else if name == ash::khr::portability_subset::NAME {
        Some(VkExtension::KhrPortabilitySubset)
    } else if name == ash::khr::vertex_attribute_divisor::NAME {
        Some(VkExtension::KhrVertexAttributeDivisor)
    } else if name == ash::ext::vertex_attribute_divisor::NAME {
        Some(VkExtension::ExtVertexAttributeDivisor)
    } else if name == ash::ext::shader_image_atomic_int64::NAME {
        Some(VkExtension::ExtShaderImageAtomicInt64)
    } else if name == MAINTENANCE8 {
        Some(VkExtension::KhrMaintenance8)
    } else if name == ash::ext::line_rasterization::NAME {
        Some(VkExtension::ExtLineRasterization)
    } else if name == ash::ext::rasterization_order_attachment_access::NAME {
        Some(VkExtension::ExtRasterizationOrderAttachmentAccess)
    } else if name == ash::ext::attachment_feedback_loop_layout::NAME {
        Some(VkExtension::ExtAttachmentFeedbackLoopLayout)
    } else if name == ash::khr::dynamic_rendering_local_read::NAME {
        Some(VkExtension::KhrDynamicRenderingLocalRead)
    } else if name == ash::ext::border_color_swizzle::NAME {
        Some(VkExtension::ExtBorderColorSwizzle)
    } else if name == ash::ext::custom_border_color::NAME {
        Some(VkExtension::ExtCustomBorderColor)
    } else if name == ash::ext::external_memory_host::NAME {
        Some(VkExtension::ExtExternalMemoryHost)
    } else if name == ash::ext::pipeline_robustness::NAME {
        Some(VkExtension::ExtPipelineRobustness)
    } else if name == ash::ext::extended_dynamic_state::NAME {
        Some(VkExtension::ExtExtendedDynamicState)
    } else if name == ash::ext::sample_locations::NAME {
        Some(VkExtension::ExtSampleLocations)
    } else if name == ash::ext::mesh_shader::NAME {
        Some(VkExtension::ExtMeshShader)
    } else if name == ash::ext::shader_tile_image::NAME {
        Some(VkExtension::ExtShaderTileImage)
    } else {
        None
    }
}

/// Slots in each texture array, the sampled and the storage, and in each texel-buffer array, the
/// uniform and the storage: the most textures alive at once, each at its index in all four. A
/// uniform texel buffer counts as a sampled image and a storage one as a storage image against the
/// update-after-bind limits, whose least, per stage and per set, is 500,000 on a device that
/// supports `descriptorIndexing`.
pub(crate) const TEXTURES: u32 = 65_536;

/// The elements past [`TEXTURES`] in the storage-texture array: runs of single-level storage views,
/// each run a texture's levels, which a function written or read at a level other than the
/// constant 0 indexes (`crate::arrays`), at indices no grant and no resource ID reaches. They count
/// against the storage-image limits beside the arrays a resource ID reaches.
pub(crate) const LEVEL_ELEMENTS: u32 = 65_536;

/// The elements of the longest run of [`LEVEL_ELEMENTS`]: a texture's levels, at most the 15 of the
/// largest texture a device answers (16,384 texels a side), then a null. A texture of fewer levels
/// takes a shorter run (`crate::arrays`' `LevelRuns`).
pub(crate) const LEVEL_RUN: u32 = 16;

/// Optional tail elements past `2 * TEXTURES` in set 1 for unswizzled `[[color(n)]]` fetches.
pub(crate) const FETCH_ELEMENTS: u32 = 4096;

/// The elements of set 2's second-plane array: one an index a texture's resource ID may hold, and
/// past them [`PLANE_FETCHES`].
pub(crate) const PLANE_ELEMENTS: u32 = TEXTURES + PLANE_FETCHES;

/// The elements of set 2's array past [`TEXTURES`], through which a draw's `[[color(n)]]` read of
/// an attachment over a surface's two planes reads its alpha plane in the attachment feedback
/// layout (`crate::texture`'s `PlaneFetch`): one a texture so read, for its life. The translator's
/// `DeviceProfile::second_planes` counts them against the device's limits.
pub(crate) const PLANE_FETCHES: u32 = 256;

/// The indices of each sampler array a resource ID reaches: 0, nil, and the consumer's grants, 1
/// to 3,999. 4000 is Vulkan's minimum `maxSamplerAllocationCount`, so every device can hold a
/// sampler at every index.
pub(crate) const SAMPLERS: u32 = 4000;

/// The elements past [`SAMPLERS`] in each sampler array: the variants of sampler states bound with
/// LOD clamps of their own (`crate::sampler`), at most this many live at once, at indices no grant
/// and no resource ID reaches.
pub(crate) const SAMPLER_VARIANTS: u32 = 4000;

/// The elements of each sampler array: the indices resource IDs reach, then the variants'.
pub(crate) const SAMPLER_ELEMENTS: u32 = SAMPLERS + SAMPLER_VARIANTS;

/// Sampler arrays: one per use of a sampler (plain, depth comparison, integer texture, plain with
/// another border colour).
pub(crate) const SAMPLER_ARRAYS: u32 = 4;

/// The sampler descriptors of set 1: each array's [`SAMPLER_ELEMENTS`] (`crate::arrays`).
pub(crate) const SAMPLER_DESCRIPTORS: u32 = SAMPLER_ARRAYS * SAMPLER_ELEMENTS;

/// The sampled images of set 1 against the descriptor limits: the sampled-texture array's
/// textures and second elements (`crate::arrays::SAMPLED_ELEMENTS`), and the uniform texel
/// buffers, which count as sampled images.
const SAMPLED_IMAGES: u32 = crate::arrays::SAMPLED_ELEMENTS + TEXTURES;

/// Threads in one compute workgroup: Metal's most threads per threadgroup.
pub(crate) const WORKGROUP_INVOCATIONS: u32 = 1024;

/// A compute workgroup's largest extent in each dimension. Metal allows 1024 threads along any
/// axis; 64 along the third is the least a lab GPU offers.
pub(crate) const WORKGROUP_SIZE: [u32; 3] = [1024, 1024, 64];

/// The least `timestampValidBits` Vulkan allows a queue family that has timestamps.
pub(crate) const TIMESTAMP_BITS: u32 = 36;

/// No Metal counterpart: the usage every buffer the runtime makes is created with: each buffer
/// usage Vulkan 1.3 defines, and device addresses. A memory type that holds a buffer of these
/// usages holds a buffer of any subset of them.
pub const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw()
        | vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::VERTEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

/// The flags of the memory type Private storage lives in: memory the GPU reads at its own speed.
/// Vulkan guarantees a buffer one such type.
pub(crate) const PRIVATE_MEMORY: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;

/// The flags of the memory type Shared storage lives in: memory the host maps and reads at the
/// speed of its own memory. Of the types with them, the first that is host-coherent too, else the
/// first ([`choose`]); where the type chosen is not host-coherent, the runtime flushes and
/// invalidates what commands reach of it (`crate::coherence`).
pub(crate) const SHARED_MEMORY: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw() | vk::MemoryPropertyFlags::HOST_CACHED.as_raw(),
);

/// The flags of the memory type the parameter ring and the zero source live in: memory the GPU reads
/// at its own speed and the host writes without a flush.
pub(crate) const RING_MEMORY: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
        | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

/// The Vulkan names of the memory property flags: those the floor asks for, then the rest Vulkan
/// 1.3 and its extensions define, which a device's own types may carry.
pub(crate) const MEMORY_FLAG_NAMES: [(vk::MemoryPropertyFlags, &str); 9] = [
    (
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        "VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT",
    ),
    (
        vk::MemoryPropertyFlags::HOST_VISIBLE,
        "VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT",
    ),
    (
        vk::MemoryPropertyFlags::HOST_COHERENT,
        "VK_MEMORY_PROPERTY_HOST_COHERENT_BIT",
    ),
    (
        vk::MemoryPropertyFlags::HOST_CACHED,
        "VK_MEMORY_PROPERTY_HOST_CACHED_BIT",
    ),
    (
        vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
        "VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT",
    ),
    (
        vk::MemoryPropertyFlags::PROTECTED,
        "VK_MEMORY_PROPERTY_PROTECTED_BIT",
    ),
    (
        vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD,
        "VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD",
    ),
    (
        vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD,
        "VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD",
    ),
    (
        vk::MemoryPropertyFlags::RDMA_CAPABLE_NV,
        "VK_MEMORY_PROPERTY_RDMA_CAPABLE_BIT_NV",
    ),
];

/// No Metal counterpart: the feature structures of Vulkan 1.3 that the floor reads and device
/// creation enables, each without its `p_next` link.
#[derive(Clone, Copy, Default)]
pub struct Features {
    /// `VkPhysicalDeviceFeatures`.
    pub core: vk::PhysicalDeviceFeatures,
    /// `VkPhysicalDeviceVulkan11Features`.
    pub vulkan11: vk::PhysicalDeviceVulkan11Features<'static>,
    /// `VkPhysicalDeviceVulkan12Features`.
    pub vulkan12: vk::PhysicalDeviceVulkan12Features<'static>,
    /// `VkPhysicalDeviceVulkan13Features`.
    pub vulkan13: vk::PhysicalDeviceVulkan13Features<'static>,
    /// `VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR`, of
    /// `VK_KHR_shader_maximal_reconvergence`: read and enabled only where the device lists it.
    pub maximal_reconvergence: vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static>,
    /// `VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR`, of
    /// `VK_KHR_shader_subgroup_uniform_control_flow`: read and enabled only where the device lists
    /// it.
    pub subgroup_uniform_control_flow:
        vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR<'static>,
    /// `VkPhysicalDeviceShaderQuadControlFeaturesKHR`, of `VK_KHR_shader_quad_control`: read and
    /// enabled only where the device lists it.
    pub quad_control: vk::PhysicalDeviceShaderQuadControlFeaturesKHR<'static>,
    /// `VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT`, of
    /// `VK_EXT_fragment_shader_interlock`: read only where the device lists it, and then only
    /// `fragmentShaderPixelInterlock` enabled.
    pub interlock: vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT<'static>,
    /// `VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR`, of
    /// `VK_KHR_fragment_shader_barycentric`: read where the device lists it, and enabled where it
    /// reports `fragmentShaderBarycentric` ([`BARYCENTRIC_EXTENSIONS`]).
    pub barycentric: vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR<'static>,
    /// `VkPhysicalDeviceRobustness2FeaturesEXT`, of `VK_EXT_robustness2`: `nullDescriptor` and
    /// `robustImageAccess2` are enabled, never the robust buffer access beside them.
    pub robustness2: vk::PhysicalDeviceRobustness2FeaturesEXT<'static>,
    /// `VkPhysicalDevicePortabilitySubsetFeaturesKHR`, of `VK_KHR_portability_subset`: read and
    /// enabled only where the device lists it, and then only the portability features the floor asks
    /// of such a device.
    pub portability: vk::PhysicalDevicePortabilitySubsetFeaturesKHR<'static>,
    /// `VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT`, of
    /// `VK_EXT_attachment_feedback_loop_layout`: read where the device lists it, and enabled where
    /// the device reads attachments through the feedback loop alone
    /// ([`Capabilities::feedback_loop`]).
    pub feedback_loop: vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'static>,
    /// `VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT`, of
    /// `VK_EXT_attachment_feedback_loop_dynamic_state`: read where the device lists it, and enabled
    /// where the device reads attachments through the feedback loop alone
    /// ([`Capabilities::feedback_loop`]).
    pub feedback_loop_dynamic:
        vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT<'static>,
    /// `VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR`, of
    /// `VK_KHR_dynamic_rendering_local_read`: read where the device lists it, and enabled where
    /// the device reads attachments through the feedback loop alone
    /// ([`Capabilities::feedback_loop`]).
    pub local_read: vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR<'static>,
    /// `VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR`, of `VK_KHR_vertex_attribute_divisor`
    /// and `VK_EXT_vertex_attribute_divisor` (the same structure): read and enabled only where the
    /// device lists one of them, and then only the step-rate feature.
    pub divisor: vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR<'static>,
    /// `VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT`, of
    /// [`RASTER_ORDER_EXTENSIONS`] (Metal has no counterpart; Metal orders a `[[color(n)]]` read
    /// within a draw on every device): read where the device lists the extension, and enabled,
    /// its colour feature alone, where [`Capabilities::raster_order`] holds.
    pub raster_order: vk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT<'static>,
    /// `VkPhysicalDeviceBorderColorSwizzleFeaturesEXT`, of `VK_EXT_border_color_swizzle`: read
    /// where the device lists it, and enabled, both features, where it reports
    /// `borderColorSwizzleFromImage` ([`BORDER_SWIZZLE_EXTENSIONS`]).
    pub border_swizzle: vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'static>,
    /// `VkPhysicalDeviceLinearColorAttachmentFeaturesNV`, of `VK_NV_linear_color_attachment`:
    /// read and enabled only where the device lists it ([`OPTIONAL_EXTENSIONS`]).
    pub linear_attachment: vk::PhysicalDeviceLinearColorAttachmentFeaturesNV<'static>,
    /// `VkPhysicalDeviceFaultFeaturesEXT`, of `VK_EXT_device_fault`: read and enabled only where
    /// the device lists it ([`OPTIONAL_EXTENSIONS`]), and then only `deviceFault`.
    pub fault: vk::PhysicalDeviceFaultFeaturesEXT<'static>,
    /// `VkPhysicalDeviceLineRasterizationFeaturesEXT`, of `VK_EXT_line_rasterization`:
    /// `bresenhamLines` is enabled, and none of the other line modes beside it.
    pub line_rasterization: vk::PhysicalDeviceLineRasterizationFeaturesEXT<'static>,
    /// `VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT`, of
    /// `VK_EXT_device_generated_commands`: read where the device lists it, and
    /// `deviceGeneratedCommands` enabled with [`INDIRECT_COMMANDS`] alone.
    pub generated_commands: DgcFeatures,
    /// `VkPhysicalDeviceMaintenance5FeaturesKHR`, of `VK_KHR_maintenance5`: read where the device
    /// lists it, and `maintenance5` enabled there.
    pub maintenance5: vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>,
    /// `VkPhysicalDeviceMaintenance8FeaturesKHR`, of `VK_KHR_maintenance8` ([`MAINTENANCE8`]):
    /// read and enabled only where the device lists it, and then only `maintenance8`.
    pub maintenance8: Maintenance8Features,
    /// `VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT`, of `VK_EXT_shader_image_atomic_int64`:
    /// read where the device lists it, and `shaderImageInt64Atomics` alone enabled there.
    pub image_atomic_int64: vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT<'static>,
    /// `VkPhysicalDevicePipelineRobustnessFeaturesEXT`, of `VK_EXT_pipeline_robustness`: read and
    /// enabled only where the device lists it ([`OPTIONAL_EXTENSIONS`]).
    pub pipeline_robustness: vk::PhysicalDevicePipelineRobustnessFeaturesEXT<'static>,
    /// `VkPhysicalDeviceExtendedDynamicStateFeaturesEXT`, of `VK_EXT_extended_dynamic_state`: read
    /// and enabled only where the device lists it ([`OPTIONAL_EXTENSIONS`]).
    pub extended_dynamic_state: vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'static>,
    /// `VkPhysicalDeviceMeshShaderFeaturesEXT`, of `VK_EXT_mesh_shader`: read where the device
    /// lists it, and `taskShader` and `meshShader` enabled with `multiDrawIndirect`
    /// ([`MESH_EXTENSIONS`]); none of its other features.
    pub mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>,
    /// `VkPhysicalDevicePrimitiveRestartIndexFeaturesEXT`, of `VK_EXT_primitive_restart_index`
    /// ([`RESTART_INDEX_EXTENSIONS`]): read where the device lists it, and `primitiveRestartIndex`
    /// enabled with it.
    pub restart_index: RestartIndexFeatures,
    /// `VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT`, of
    /// `VK_EXT_primitive_topology_list_restart` ([`LIST_RESTART_EXTENSIONS`]): read where the device
    /// lists it, and `primitiveTopologyListRestart` enabled where
    /// [`Capabilities::primitive_restart_in_lists`] holds; never its patch lists' feature.
    pub list_restart: vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'static>,
    /// `VkPhysicalDeviceDepthClipControlFeaturesEXT`, of `VK_EXT_depth_clip_control`
    /// ([`DEPTH_CLIP_CONTROL_EXTENSIONS`]): read where the device lists it, and `depthClipControl`
    /// enabled where [`Capabilities::depth_clip_control`] holds.
    pub depth_clip_control: vk::PhysicalDeviceDepthClipControlFeaturesEXT<'static>,
    /// `VkPhysicalDeviceShaderTileImageFeaturesEXT`, of `VK_EXT_shader_tile_image`
    /// ([`TILE_IMAGE_EXTENSIONS`]): read where the device lists it, and
    /// `shaderTileImageColorReadAccess` enabled where
    /// [`Capabilities::tile_image_color_read`] holds; none of its other features.
    pub tile_image: vk::PhysicalDeviceShaderTileImageFeaturesEXT<'static>,
    /// `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR`, of `VK_KHR_unified_image_layouts`
    /// ([`UNIFIED_LAYOUT_EXTENSIONS`]): read where the device lists it, and `unifiedImageLayouts`
    /// enabled where [`Capabilities::unified_layouts`] holds; never `unifiedImageLayoutsVideo`.
    pub unified_layouts: UnifiedImageLayoutsFeatures,
    /// `VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT`, of
    /// `VK_EXT_graphics_pipeline_library`: read where the device lists it, and
    /// `graphicsPipelineLibrary` enabled with [`PIPELINE_LIBRARY_EXTENSIONS`] alone.
    pub graphics_pipeline_library: vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'static>,
    /// `VkPhysicalDeviceProvokingVertexFeaturesEXT`, of `VK_EXT_provoking_vertex`
    /// ([`PROVOKING_VERTEX_EXTENSIONS`]): read where the device lists it, and
    /// `provokingVertexLast` enabled where [`Capabilities::provoking_vertex_last`] holds; never its
    /// transform feedback feature.
    pub provoking_vertex: vk::PhysicalDeviceProvokingVertexFeaturesEXT<'static>,
    /// `VkPhysicalDeviceColorWriteEnableFeaturesEXT`, of `VK_EXT_color_write_enable`
    /// ([`COLOR_WRITE_EXTENSIONS`]): read where the device lists it, and `colorWriteEnable` enabled
    /// on a driver of the row [`DriverBug::SecondOutputBesideColors`] alone.
    pub color_writes: vk::PhysicalDeviceColorWriteEnableFeaturesEXT<'static>,
}

impl Features {
    /// Every structure chained, for a query of what a device reports or a device's creation: the
    /// core features, and each extension's structure where `has` holds for the extension, as
    /// Vulkan takes it only of a device that lists it, and at creation of one that enables it. A
    /// structure added to [`Features`] fails to compile here until it is chained.
    pub(crate) fn chain(&mut self, has: impl Fn(&CStr) -> bool) -> vk::PhysicalDeviceFeatures2<'_> {
        let Features {
            core,
            vulkan11,
            vulkan12,
            vulkan13,
            maximal_reconvergence,
            subgroup_uniform_control_flow,
            quad_control,
            interlock,
            barycentric,
            robustness2,
            portability,
            feedback_loop,
            feedback_loop_dynamic,
            local_read,
            divisor,
            raster_order,
            border_swizzle,
            linear_attachment,
            fault,
            line_rasterization,
            generated_commands,
            maintenance5,
            maintenance8,
            image_atomic_int64,
            pipeline_robustness,
            extended_dynamic_state,
            mesh,
            restart_index,
            list_restart,
            depth_clip_control,
            tile_image,
            unified_layouts,
            graphics_pipeline_library,
            provoking_vertex,
            color_writes,
        } = self;
        let mut chain = vk::PhysicalDeviceFeatures2::default()
            .features(*core)
            .push_next(vulkan11)
            .push_next(vulkan12)
            .push_next(vulkan13);
        macro_rules! of {
            ($($structure:ident: $($extension:expr),+;)+) => {
                $(if $(has($extension))||+ {
                    chain = chain.push_next($structure);
                })+
            };
        }
        of! {
            maximal_reconvergence: ash::khr::shader_maximal_reconvergence::NAME;
            subgroup_uniform_control_flow: ash::khr::shader_subgroup_uniform_control_flow::NAME;
            quad_control: ash::khr::shader_quad_control::NAME;
            interlock: ash::ext::fragment_shader_interlock::NAME;
            barycentric: ash::khr::fragment_shader_barycentric::NAME;
            robustness2: ash::ext::robustness2::NAME;
            portability: ash::khr::portability_subset::NAME;
            feedback_loop: ash::ext::attachment_feedback_loop_layout::NAME;
            feedback_loop_dynamic: ash::ext::attachment_feedback_loop_dynamic_state::NAME;
            local_read: ash::khr::dynamic_rendering_local_read::NAME;
            divisor: ash::khr::vertex_attribute_divisor::NAME,
                ash::ext::vertex_attribute_divisor::NAME;
            raster_order: ash::ext::rasterization_order_attachment_access::NAME;
            border_swizzle: ash::ext::border_color_swizzle::NAME;
            linear_attachment: ash::nv::linear_color_attachment::NAME;
            fault: ash::ext::device_fault::NAME;
            line_rasterization: ash::ext::line_rasterization::NAME;
            generated_commands: crate::dgc::NAME;
            maintenance5: ash::khr::maintenance5::NAME;
            maintenance8: MAINTENANCE8;
            image_atomic_int64: ash::ext::shader_image_atomic_int64::NAME;
            pipeline_robustness: ash::ext::pipeline_robustness::NAME;
            extended_dynamic_state: ash::ext::extended_dynamic_state::NAME;
            mesh: ash::ext::mesh_shader::NAME;
            restart_index: crate::restart::NAME;
            list_restart: ash::ext::primitive_topology_list_restart::NAME;
            depth_clip_control: ash::ext::depth_clip_control::NAME;
            tile_image: ash::ext::shader_tile_image::NAME;
            unified_layouts: UNIFIED_LAYOUT_EXTENSIONS[0];
            graphics_pipeline_library: ash::ext::graphics_pipeline_library::NAME;
            provoking_vertex: ash::ext::provoking_vertex::NAME;
            color_writes: ash::ext::color_write_enable::NAME;
        }
        chain
    }

    /// Whether every one of `features` is reported here.
    fn all(&mut self, features: &[Feature]) -> bool {
        (features.iter()).all(|feature| *(feature.field)(self) == vk::TRUE)
    }

    /// Takes each of `features` as `reported` has it.
    fn take<'a>(
        &mut self,
        reported: &mut Features,
        features: impl IntoIterator<Item = &'a Feature>,
    ) {
        for feature in features {
            *(feature.field)(self) = *(feature.field)(reported);
        }
    }
}

/// Whether `extensions`, those a device lists, hold `name`.
fn lists(extensions: &[CString], name: &CStr) -> bool {
    extensions.iter().any(|listed| listed.as_c_str() == name)
}

/// One feature: the Vulkan structure that reports it, its member as ash spells it, the member, and
/// the translator's name for it where the translator's shaders may use it.
pub(crate) struct Feature {
    pub(crate) structure: &'static str,
    pub(crate) member: &'static str,
    pub(crate) field: fn(&mut Features) -> &mut vk::Bool32,
    pub(crate) translator: Option<VkFeature>,
}

macro_rules! feature {
    (@structure core) => {
        "VkPhysicalDeviceFeatures"
    };
    (@structure vulkan11) => {
        "VkPhysicalDeviceVulkan11Features"
    };
    (@structure vulkan12) => {
        "VkPhysicalDeviceVulkan12Features"
    };
    (@structure vulkan13) => {
        "VkPhysicalDeviceVulkan13Features"
    };
    (@structure maximal_reconvergence) => {
        "VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR"
    };
    (@structure subgroup_uniform_control_flow) => {
        "VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR"
    };
    (@structure quad_control) => {
        "VkPhysicalDeviceShaderQuadControlFeaturesKHR"
    };
    (@structure interlock) => {
        "VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT"
    };
    (@structure barycentric) => {
        "VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR"
    };
    (@structure robustness2) => {
        "VkPhysicalDeviceRobustness2FeaturesEXT"
    };
    (@structure portability) => {
        "VkPhysicalDevicePortabilitySubsetFeaturesKHR"
    };
    (@structure feedback_loop) => {
        "VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT"
    };
    (@structure feedback_loop_dynamic) => {
        "VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT"
    };
    (@structure local_read) => {
        "VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR"
    };
    (@structure divisor) => {
        "VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR"
    };
    (@structure raster_order) => {
        "VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT"
    };
    (@structure border_swizzle) => {
        "VkPhysicalDeviceBorderColorSwizzleFeaturesEXT"
    };
    (@structure linear_attachment) => {
        "VkPhysicalDeviceLinearColorAttachmentFeaturesNV"
    };
    (@structure fault) => {
        "VkPhysicalDeviceFaultFeaturesEXT"
    };
    (@structure line_rasterization) => {
        "VkPhysicalDeviceLineRasterizationFeaturesEXT"
    };
    (@structure maintenance8) => {
        "VkPhysicalDeviceMaintenance8FeaturesKHR"
    };
    (@structure image_atomic_int64) => {
        "VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT"
    };
    (@structure generated_commands) => {
        "VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT"
    };
    (@structure maintenance5) => {
        "VkPhysicalDeviceMaintenance5FeaturesKHR"
    };
    (@structure pipeline_robustness) => {
        "VkPhysicalDevicePipelineRobustnessFeaturesEXT"
    };
    (@structure extended_dynamic_state) => {
        "VkPhysicalDeviceExtendedDynamicStateFeaturesEXT"
    };
    (@structure mesh) => {
        "VkPhysicalDeviceMeshShaderFeaturesEXT"
    };
    (@structure restart_index) => {
        "VkPhysicalDevicePrimitiveRestartIndexFeaturesEXT"
    };
    (@structure list_restart) => {
        "VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT"
    };
    (@structure depth_clip_control) => {
        "VkPhysicalDeviceDepthClipControlFeaturesEXT"
    };
    (@structure tile_image) => {
        "VkPhysicalDeviceShaderTileImageFeaturesEXT"
    };
    (@structure unified_layouts) => {
        "VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR"
    };
    (@structure graphics_pipeline_library) => {
        "VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT"
    };
    (@structure provoking_vertex) => {
        "VkPhysicalDeviceProvokingVertexFeaturesEXT"
    };
    (@structure color_writes) => {
        "VkPhysicalDeviceColorWriteEnableFeaturesEXT"
    };
    (@translator) => {
        None
    };
    (@translator $name:ident) => {
        Some(VkFeature::$name)
    };
    ($part:ident . $member:ident $(=> $name:ident)?) => {
        Feature {
            structure: feature!(@structure $part),
            member: stringify!($member),
            field: |features| &mut features.$part.$member,
            translator: feature!(@translator $($name)?),
        }
    };
}

/// The features the runtime requires.
pub(crate) const REQUIRED: &[Feature] = &[
    // A buffer's address is its device address, used directly by shaders.
    feature!(vulkan12.buffer_device_address => BufferDeviceAddress),
    feature!(core.shader_int64 => ShaderInt64),
    // One descriptor array per image class, indexed by a resource ID read at run time.
    feature!(vulkan12.runtime_descriptor_array => RuntimeDescriptorArray),
    feature!(vulkan12.descriptor_binding_partially_bound => DescriptorBindingPartiallyBound),
    feature!(vulkan12.descriptor_binding_update_unused_while_pending => DescriptorBindingUpdateUnusedWhilePending),
    feature!(vulkan12.descriptor_binding_sampled_image_update_after_bind => DescriptorBindingSampledImageUpdateAfterBind),
    feature!(vulkan12.descriptor_binding_storage_image_update_after_bind => DescriptorBindingStorageImageUpdateAfterBind),
    feature!(core.shader_sampled_image_array_dynamic_indexing => ShaderSampledImageArrayDynamicIndexing),
    feature!(core.shader_storage_image_array_dynamic_indexing => ShaderStorageImageArrayDynamicIndexing),
    feature!(vulkan12.shader_sampled_image_array_non_uniform_indexing => ShaderSampledImageArrayNonUniformIndexing),
    feature!(vulkan12.shader_storage_image_array_non_uniform_indexing => ShaderStorageImageArrayNonUniformIndexing),
    // One texel-buffer array per use of a texture buffer, read and written, indexed by its
    // `gpuResourceID` as the texture arrays are. Every recorded device reports the six.
    feature!(vulkan12.descriptor_binding_uniform_texel_buffer_update_after_bind => DescriptorBindingUniformTexelBufferUpdateAfterBind),
    feature!(vulkan12.descriptor_binding_storage_texel_buffer_update_after_bind => DescriptorBindingStorageTexelBufferUpdateAfterBind),
    feature!(vulkan12.shader_uniform_texel_buffer_array_dynamic_indexing => ShaderUniformTexelBufferArrayDynamicIndexing),
    feature!(vulkan12.shader_storage_texel_buffer_array_dynamic_indexing => ShaderStorageTexelBufferArrayDynamicIndexing),
    feature!(vulkan12.shader_uniform_texel_buffer_array_non_uniform_indexing => ShaderUniformTexelBufferArrayNonUniformIndexing),
    feature!(vulkan12.shader_storage_texel_buffer_array_non_uniform_indexing => ShaderStorageTexelBufferArrayNonUniformIndexing),
    feature!(core.shader_storage_image_write_without_format => ShaderStorageImageWriteWithoutFormat),
    // A read-write texture of a format Vulkan lists among the storage image extended formats
    // (`RG16Float`, `RG11B10Float`, `R8Unorm` and the rest), declared with its format where a
    // shader reads it. Vulkan 1.4 and Roadmap 2022 require it of every device.
    feature!(core.shader_storage_image_extended_formats => ShaderStorageImageExtendedFormats),
    // A sampler state's anisotropy is the device's own filter.
    feature!(core.sampler_anisotropy => SamplerAnisotropy),
    // A sampler state's `MTLSamplerAddressModeMirrorClampToEdge`, the device's own address mode.
    // Vulkan 1.4 and Roadmap 2022 require it of every device.
    feature!(vulkan12.sampler_mirror_clamp_to_edge => SamplerMirrorClampToEdge),
    // A gather at an offset the shader computes, as Metal's `gather` takes one. Vulkan 1.4
    // requires it of every device.
    feature!(core.shader_image_gather_extended => ShaderImageGatherExtended),
    // Every array element no texture owns is a null descriptor: a nil, freed or unowned texture
    // index reads zeros, answers 0 to its size queries and drops its writes, as Metal's nil
    // texture does, with no code in the shader.
    feature!(robustness2.null_descriptor => NullDescriptor),
    // The translator's shaders: 8-, 16- and 64-bit integers, 8- and 16-bit values in buffers,
    // scalar and std430 layout of buffer, uniform and push-constant blocks, and the Vulkan memory
    // model with device scope for atomics and barriers. Threadgroup memory is implicitly laid
    // out (plain arrays and scalars), which needs no feature.
    feature!(core.shader_int16 => ShaderInt16),
    feature!(vulkan12.shader_int8 => ShaderInt8),
    feature!(vulkan11.storage_buffer16_bit_access => StorageBuffer16BitAccess),
    feature!(vulkan12.storage_buffer8_bit_access => StorageBuffer8BitAccess),
    feature!(vulkan12.scalar_block_layout => ScalarBlockLayout),
    feature!(vulkan12.uniform_buffer_standard_layout => UniformBufferStandardLayout),
    feature!(vulkan12.vulkan_memory_model => VulkanMemoryModel),
    feature!(vulkan12.vulkan_memory_model_device_scope => VulkanMemoryModelDeviceScope),
    // SIMD groups at Metal's width of 32: a kernel's subgroup size pinned where the device lists
    // compute in `requiredSubgroupSizeStages`, and its subgroups required full. Both are Vulkan
    // 1.3's.
    feature!(vulkan13.subgroup_size_control => SubgroupSizeControl),
    feature!(vulkan13.compute_full_subgroups => ComputeFullSubgroups),
    // An image access out of range: a write or an atomic is dropped and a read answers zero, as
    // Metal's, with no guard in the shader. Vulkan 1.3's.
    feature!(vulkan13.robust_image_access => RobustImageAccess),
    // An image read out of range answers Metal's texel exactly, alpha 1 for a format without
    // alpha, a fetch past the view's levels included, so a read takes no check in the shader.
    feature!(robustness2.robust_image_access2 => RobustImageAccess2),
    // A render pipeline's color attachments blend each by its own state, as Metal's do, and a
    // fragment function writes and atomically updates device memory, as Metal's may. Vulkan 1.4
    // requires both of every graphics device.
    feature!(core.independent_blend => IndependentBlend),
    feature!(core.fragment_stores_and_atomics => FragmentStoresAndAtomics),
    // A line drawn by Bresenham's rule, Metal's at one sample a pixel: the pixels whose diamond the
    // line exits.
    // Vulkan's default rule is the device's own, the rectangle of the line's width on a device
    // whose `strictLines` is set (lavapipe, NVIDIA's driver). Vulkan 1.4 requires it of every
    // device.
    feature!(line_rasterization.bresenham_lines => BresenhamLines),
    // A render pipeline's logic operation (private render state), the device's own `logicOp`. A
    // device without it would compute the operation in the fragment function, which needs
    // fragment interlock or raster-order attachment access, neither in the floor. Every floor
    // driver reports it.
    feature!(core.logic_op => LogicOp),
    // An indexed draw's 32-bit indices past `2^24 - 1`, which Metal draws. Vulkan 1.4 and
    // Roadmap 2022 require it of every device.
    feature!(core.full_draw_index_uint32 => FullDrawIndexUint32),
    // A cube array texture (`MTLTextureTypeCubeArray`) and a view as one, whose image view is
    // `VK_IMAGE_VIEW_TYPE_CUBE_ARRAY`, sampled and read by the translator's shaders. Vulkan 1.4 and
    // Roadmap 2022 require it of every device.
    feature!(core.image_cube_array => ImageCubeArray),
    // A depth bias's clamp (`setDepthBias:slopeScale:clamp:`), the device's own, set as dynamic
    // state. Vulkan 1.4 and Roadmap 2022 require it of every device.
    feature!(core.depth_bias_clamp => DepthBiasClamp),
    // An indirect draw's base instance, which the GPU reads from Metal's arguments as Vulkan's
    // `firstInstance`; without it Vulkan takes 0 alone there. Vulkan 1.4 requires it of every
    // device.
    feature!(core.draw_indirect_first_instance => DrawIndirectFirstInstance),
    // The depth clip mode `Clamp` (`setDepthClipMode:`), a pipeline's depth clamp, the device's
    // own. Vulkan 1.4 and Roadmap 2022 require it of every device.
    feature!(core.depth_clamp => DepthClamp),
    // A vertex or post-tessellation vertex function's `[[clip_distance]]`, the device's own
    // clipping. Every floor driver reports it.
    feature!(core.shader_clip_distance => ShaderClipDistance),
    // A render pipeline of a post-tessellation vertex function draws its patches through the
    // device's tessellator: a synthesized control stage reads each patch's factors through their
    // address, and the function is the evaluation stage. A device without it is below the floor.
    feature!(core.tessellation_shader => TessellationShader),
    // A post-tessellation vertex function's `[[point_size]]`, which a point draw of its patches
    // takes. Without it the device draws every such point at size 1. Every floor driver reports
    // it.
    feature!(core.shader_tessellation_and_geometry_point_size => ShaderTessellationAndGeometryPointSize),
    // A vertex function's `[[render_target_array_index]]` in a layered pass: one form, its `Layer`
    // output (written 0 for an index at or past the pass's length), in every pass. Every venue's
    // driver reports it.
    feature!(vulkan12.shader_output_layer => ShaderOutputLayer),
    // Several viewports and scissors (`setViewports:count:`), and a vertex function's
    // `[[viewport_array_index]]`: one form, its `ViewportIndex` output (written 0 for an index at
    // or past the encoder's viewport count). Every venue's driver reports both.
    feature!(core.multi_viewport => MultiViewport),
    feature!(vulkan12.shader_output_viewport_index => ShaderOutputViewportIndex),
    // A point drawn at the size its vertex function writes, up to the device's `pointSizeRange`:
    // without it a device draws only points of size 1.0. Vulkan 1.4 and Roadmap 2022 require it
    // of every device.
    feature!(core.large_points),
    // A fragment function that reads its `[[sample_id]]`, or an interpolant at a sample, runs once
    // per covered sample, as Metal runs it. Vulkan 1.4 and Roadmap 2022 require it of every device.
    feature!(core.sample_rate_shading => SampleRateShading),
    // A vertex or post-tessellation vertex function writes and atomically updates device memory,
    // as Metal's may. A device without it is below the floor.
    feature!(core.vertex_pipeline_stores_and_atomics => VertexPipelineStoresAndAtomics),
    // A `Counting` visibility result is the count of samples that passed: a precise occlusion
    // query's. Roadmap 2022 requires it of every device, and every
    // venue's driver reports it.
    feature!(core.occlusion_query_precise => OcclusionQueryPrecise),
    // What Vulkan 1.1 to 1.3 require of every device and the translator's shaders use where they
    // are enabled: multiview, subgroup operations on 8-, 16- and 64-bit values, a fragment's
    // demotion to a helper and its termination, and workgroup memory zeroed at its declaration.
    feature!(vulkan11.multiview => Multiview),
    // A vertex function's `[[base_vertex]]` and `[[base_instance]]` are SPIR-V's `BaseVertex` and
    // `BaseInstance`, the draw's own, so no draw pushes its bases. Vulkan 1.1 requires it of a
    // device that lists `VK_KHR_shader_draw_parameters`, and Roadmap 2024 of every device.
    feature!(vulkan11.shader_draw_parameters => ShaderDrawParameters),
    feature!(vulkan12.shader_subgroup_extended_types => ShaderSubgroupExtendedTypes),
    feature!(vulkan13.shader_demote_to_helper_invocation => ShaderDemoteToHelperInvocation),
    feature!(vulkan13.shader_terminate_invocation => ShaderTerminateInvocation),
    feature!(vulkan13.shader_zero_initialize_workgroup_memory => ShaderZeroInitializeWorkgroupMemory),
    // Submission, barriers and render passes.
    feature!(vulkan12.timeline_semaphore),
    // GPU times and visibility results: a command buffer's timestamp and occlusion queries reset
    // on the host as it retires, so no command buffer the GPU runs resets a query. Vulkan 1.2
    // requires it.
    feature!(vulkan12.host_query_reset),
    feature!(vulkan13.synchronization2 => Synchronization2),
    // Vulkan 1.3 requires it of every device. The translator's profile takes it as enabled: its
    // modules are valid under it (`spirv-val --allow-localsizeid`).
    feature!(vulkan13.maintenance4 => Maintenance4),
    feature!(vulkan13.dynamic_rendering),
    // A kernel past the stage bound is created only from its helper's cache data, with
    // `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT`, so the process never compiles
    // it (`crate::stage`). Vulkan 1.3 requires it.
    feature!(vulkan13.pipeline_creation_cache_control),
];

/// The features of the portability subset the runtime requires of a device that lists
/// `VK_KHR_portability_subset`. A device that does not list it offers each of them by Vulkan's
/// definition, so it is not asked.
pub(crate) const PORTABILITY: &[Feature] = &[
    // A texture's view maps its format's components and Metal's swizzle.
    feature!(portability.image_view_format_swizzle => ImageViewFormatSwizzle),
    // A `PixelFormatView` texture's view in a format of other components than its image's
    // (`VUID-VkImageViewCreateInfo-imageViewFormatReinterpretation-04466`).
    feature!(portability.image_view_format_reinterpretation),
    // The comparison sampler array takes each sampler state's sampler as it is made.
    feature!(portability.mutable_comparison_samplers => MutableComparisonSamplers),
    // `MTLTextureType2DMultisampleArray`.
    feature!(portability.multisample_array_image => MultisampleArrayImage),
    // A 3D texture's depth plane as a render pass attachment: a 2D view of a 3D image, made
    // 2D-array-compatible (`VUID-VkImageCreateInfo-imageView2DOn3DImage-04459`).
    feature!(portability.image_view2_d_on3_d_image => ImageView2DOn3DImage),
];

/// The other portability features the translator names, enabled where a device that lists
/// `VK_KHR_portability_subset` states them. The floor asks for none of them: on a device that
/// lists the extension and does not state one, the translator takes its form without it. A device
/// that does not list the extension offers each by Vulkan's definition.
pub(crate) const PORTABILITY_STATED: &[Feature] = &[
    feature!(portability.constant_alpha_color_blend_factors => ConstantAlphaColorBlendFactors),
    feature!(
        portability.vertex_attribute_access_beyond_stride => VertexAttributeAccessBeyondStride
    ),
    feature!(portability.sampler_mip_lod_bias => SamplerMipLodBias),
    feature!(
        portability.shader_sample_rate_interpolation_functions
            => ShaderSampleRateInterpolationFunctions
    ),
    feature!(portability.separate_stencil_mask_ref => SeparateStencilMaskRef),
    feature!(portability.point_polygons => PointPolygons),
];

/// The features the runtime uses only where the device reports them, each on its own, and each
/// answer chooses one of two forms.
pub(crate) const OPTIONAL: &[Feature] = &[
    feature!(vulkan12.shader_float16 => ShaderFloat16),
    feature!(core.shader_storage_image_read_without_format => ShaderStorageImageReadWithoutFormat),
    feature!(vulkan12.shader_buffer_int64_atomics => ShaderBufferInt64Atomics),
    feature!(vulkan12.shader_shared_int64_atomics => ShaderSharedInt64Atomics),
    feature!(core.shader_float64 => ShaderFloat64),
    // The SIMD groups' reconvergence: maximal where the device offers it, else subgroup-uniform
    // control flow where it offers that.
    feature!(maximal_reconvergence.shader_maximal_reconvergence => ShaderMaximalReconvergence),
    feature!(subgroup_uniform_control_flow.shader_subgroup_uniform_control_flow => ShaderSubgroupUniformControlFlow),
    // A sample at a texel offset the shader computes: the instruction's own `Offset` operand where
    // the device offers it, else a branch over the offset's values, each with its value as
    // `ConstOffset` (Vulkan 1.0's).
    feature!(maintenance8.maintenance8 => Maintenance8),
    // A fragment's second output as the blend's second source: Metal's own dual-source blending,
    // and the factors a blend into a rotated or extended-range image reads from an output the
    // translator adds. Without it a `BGR10_XR` blend by the source's colour is the fragment
    // function's own over an ordered read, and every other state that needs a second output is
    // refused (`Feature::DualSourceBlending`).
    feature!(core.dual_src_blend => DualSrcBlend),
    // Lines at the width `RenderCommandEncoder::set_line_width` sets, as dynamic state of the
    // pipelines that draw lines; without it every line is 1 pixel wide. The translator does not
    // name it.
    feature!(core.wide_lines),
];

/// The features of the attachment feedback loop ([`ATTACHMENT_READ_EXTENSIONS`]): its layout, its
/// enable as dynamic state, and local reads inside a dynamic rendering, whose by-region barrier
/// orders a read through the loop at the fragment's own pixel, enabled where the device lists the
/// three extensions and reports the three, and none of them otherwise; a device without them reads
/// attachments through a copy of the image.
pub(crate) const ATTACHMENT_READS: &[Feature] = &[
    feature!(feedback_loop.attachment_feedback_loop_layout => AttachmentFeedbackLoopLayout),
    feature!(feedback_loop_dynamic.attachment_feedback_loop_dynamic_state),
    feature!(local_read.dynamic_rendering_local_read => DynamicRenderingLocalRead),
];

/// The features device creation enables where the device reports them, one by one, and which choose
/// no second form of a function or a state: the translator or the runtime refuses what needs one on
/// a device without it. A feature of an extension is reported only where the device lists the
/// extension, one of [`OPTIONAL_EXTENSIONS`], since the floor reads its structure from no other
/// device. docs/runtime/FLOOR.md has a section for each.
pub(crate) const REPORTED: &[Feature] = &[
    // Metal's per-instance step at a rate above 1, a binding's divisor (`Feature::VertexStepRate`).
    feature!(
        divisor.vertex_attribute_instance_rate_divisor => VertexAttributeInstanceRateDivisor
    ),
    // A sample's `min_lod_clamp` other than 0, SPIR-V's `MinLod` image operand
    // (`Feature::MinLodClamp`).
    feature!(core.shader_resource_min_lod => ShaderResourceMinLod),
    // The triangle fill mode `Lines`, a pipeline's `polygonMode` `LINE` (`DrawKind::FillMode`).
    feature!(core.fill_mode_non_solid => FillModeNonSolid),
    // A render pipeline's `alphaToOneEnabled`, the device's own `alphaToOneEnable`: each sample's
    // alpha 1 after the coverage is taken (`Feature::AlphaToOne`).
    feature!(core.alpha_to_one => AlphaToOne),
    // `VK_KHR_shader_quad_control`: a fragment function whose group operations read, combine or
    // count other lanes runs its quads whole (`RequireFullQuadsKHR`), helpers included, as Metal
    // runs them (`SubgroupOperations`).
    feature!(quad_control.shader_quad_control => ShaderQuadControl),
    // `VK_EXT_fragment_shader_interlock`: a fragment function's raster order group on memory it
    // reads and writes runs inside the ordered pixel interlock (`RasterOrderGroups`). A
    // framebuffer fetch, a stencil output and a blend the function computes take the forms they
    // take without it, and no other feature of the extension is enabled.
    feature!(interlock.fragment_shader_pixel_interlock => FragmentShaderPixelInterlock),
    // `VK_EXT_shader_image_atomic_int64`: a texture atomic updates a `ulong` texel, one 64-bit word
    // of a view of its texture (`ImageAtomics`). The feature that asks it of sparse images stays off:
    // the runtime makes none.
    feature!(image_atomic_int64.shader_image_int64_atomics => ShaderImageInt64Atomics),
    // `VK_NV_linear_color_attachment`, which Vulkan requires of a device that lists it: an exported
    // surface's plane whose `LINEAR` format renders through
    // `VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV` alone lies in place, marked. The format
    // query then chooses the second form of a pass over such a plane: Vulkan renders one only where
    // every colour attachment of the pass is `LINEAR`, so a pass that mixes it with another
    // attachment renders it through its stand-in, an optimal image of the runtime's, with counted
    // copies (`crate::pass::StandIn`). The translator does not name it.
    feature!(linear_attachment.linear_color_attachment),
    // `VK_EXT_device_fault`, which Vulkan requires of a device that lists it: a lost device's report
    // is read once, at its first loss, and nothing is read beside the work
    // (`DeviceLoss::fault`). The translator does not name it.
    feature!(fault.device_fault),
    // `VK_EXT_extended_dynamic_state`: no form and no state, as the dynamic state every render
    // pipeline takes is Vulkan 1.3's, which needs no feature. A driver may key work of its own on
    // it: RADV in Mesa 26.3.1 creates its cache of fragment epilogs only on a device that enables
    // this feature, graphics pipeline libraries, shader objects or one of five extended dynamic
    // state 3 features, and draws a fragment function's depth or stencil output through such an
    // epilog under the dynamic depth or stencil test enable every render pipeline takes; with no
    // cache, that draw's epilog lookup calls through a null pointer.
    feature!(extended_dynamic_state.extended_dynamic_state => ExtendedDynamicState),
    // `VK_KHR_maintenance5`, which Vulkan requires of a device that lists it. It chooses no form.
    // Of what it changes, a core entry point past the asked Vulkan 1.3 answers null, and the
    // runtime loads none; a point whose shader writes no size is one pixel wide, where the
    // translator writes each point's; and every call after a lost device's error answers it too.
    // The translator is told of neither the feature nor the extension: told, it would hold
    // `A8Unorm` in `A8_UNORM` on a device with them and in `R8_UNORM` on one without, a second form
    // chosen by a query. The `Enabled, not stated` table of docs/runtime/FLOOR.md records both.
    feature!(maintenance5.maintenance5),
];

/// The feature of `VK_KHR_fragment_shader_barycentric` ([`BARYCENTRIC_EXTENSIONS`]): enabled with
/// the extension where the device lists it and reports the feature, and neither otherwise. A
/// fragment function that reads `[[barycentric_coord]]` reads `BaryCoordKHR` or
/// `BaryCoordNoPerspKHR`, the one form the translator builds on the floor; on a device without
/// the feature the translator refuses the function (`Barycentrics`). No answer chooses a second
/// form.
pub(crate) const BARYCENTRICS: &[Feature] =
    &[feature!(barycentric.fragment_shader_barycentric => FragmentShaderBarycentric)];

/// The colour read feature of `VK_EXT_shader_tile_image` ([`TILE_IMAGE_EXTENSIONS`]): enabled
/// where the device lists the extension, reports it and accelerates coherent reads, on a device
/// with the feedback loop and a driver without [`DriverBug::ShaderTileImageColorRead`].
pub(crate) const TILE_IMAGE: &[Feature] = &[feature!(
    tile_image.shader_tile_image_color_read_access => ShaderTileImageColorReadAccess
)];

/// The feature of `VK_KHR_unified_image_layouts` ([`UNIFIED_LAYOUT_EXTENSIONS`]): enabled with the
/// extension where the device lists it and reports the feature, and neither otherwise
/// ([`Capabilities::unified_layouts`]). Its answer chooses the images' homes: the general layout
/// where it is enabled, each use's own layout elsewhere. The translator does not name it.
pub(crate) const UNIFIED_LAYOUTS: &[Feature] = &[feature!(unified_layouts.unified_image_layouts)];

/// The colour feature enabled with [`RASTER_ORDER_EXTENSIONS`].
pub(crate) const RASTER_ORDER: &[Feature] = &[feature!(
    raster_order.rasterization_order_color_attachment_access
        => RasterizationOrderColorAttachmentAccess
)];

/// The features of `VK_EXT_border_color_swizzle` ([`BORDER_SWIZZLE_EXTENSIONS`]): enabled together
/// where the device lists the extensions and reports `borderColorSwizzleFromImage` (Vulkan requires
/// `borderColorSwizzle` of a device that lists it), and neither otherwise. No answer chooses a
/// second form. The translator's description states both where they are enabled; the runtime's
/// samplers chain no border mapping.
pub(crate) const BORDER_SWIZZLE: &[Feature] = &[
    feature!(border_swizzle.border_color_swizzle => BorderColorSwizzle),
    feature!(border_swizzle.border_color_swizzle_from_image => BorderColorSwizzleFromImage),
];

/// The feature of `VK_EXT_pipeline_robustness` (one of [`OPTIONAL_EXTENSIONS`]): enabled where the
/// device lists the extension and reports it, and its per-stage update-after-bind resources hold
/// set 0's kernel storage buffers beside set 1 ([`kernel_buffers_fit`]). With it, where the translator's profile binds a
/// kernel's buffer arguments (`DeviceProfile::binds_kernel_buffers`: robust buffer access 2
/// supported, though never enabled for the device, and its other terms), a kernel reaches each
/// buffer argument through a storage buffer of set 0 that its pipeline's robust buffer access 2
/// contains (`VkPipelineRobustnessCreateInfo`), in place of its checked device address.
pub(crate) const PIPELINE_ROBUSTNESS: &[Feature] =
    &[feature!(pipeline_robustness.pipeline_robustness => PipelineRobustness)];

/// The features of Metal's object and mesh functions ([`MESH_EXTENSIONS`]): enabled together where
/// the device lists `VK_EXT_mesh_shader` and reports all three, and none otherwise. An object
/// function is a task shader and a mesh function a mesh shader, and an object grid past the task
/// limits runs in pieces of one multi-draw (`multiDrawIndirect`), so a device that lacks any one
/// of them takes no mesh render pipeline state. No answer chooses a second form.
pub(crate) const MESH_STAGES: &[Feature] = &[
    feature!(mesh.task_shader => TaskShader),
    feature!(mesh.mesh_shader => MeshShader),
    feature!(core.multi_draw_indirect => MultiDrawIndirect),
];

/// The feature of a strip's restart index of the program's own ([`RESTART_INDEX_EXTENSIONS`]):
/// enabled with the extension where the device lists it and reports the feature, and neither
/// otherwise. No answer chooses a second form, and the translator does not name it.
pub(crate) const RESTART_INDEX: &[Feature] = &[feature!(restart_index.primitive_restart_index)];

/// The feature of lists that restart ([`LIST_RESTART_EXTENSIONS`]): enabled with the extension where
/// the device lists it and reports the feature, and neither otherwise. No answer chooses a second
/// form, and the translator does not name it.
pub(crate) const LIST_RESTART: &[Feature] =
    &[feature!(list_restart.primitive_topology_list_restart)];

/// The feature of a clip volume whose z reaches from `-w` ([`DEPTH_CLIP_CONTROL_EXTENSIONS`]):
/// enabled with the extension where the device lists it and reports the feature, and neither
/// otherwise. A device without it refuses a pass in OpenGL mode, so no answer chooses a second form.
/// The translator does not name it.
pub(crate) const DEPTH_CLIP_CONTROL: &[Feature] =
    &[feature!(depth_clip_control.depth_clip_control)];

/// The feature of graphics pipeline libraries ([`PIPELINE_LIBRARY_EXTENSIONS`]): enabled with
/// both extensions where the device lists them, reports it and answers both properties
/// [`Capabilities::pipeline_libraries`] reads, on a driver without
/// [`DriverBug::PipelineLibraries`], and neither otherwise. That answer chooses the
/// form of every render content's `VkPipeline`s. The translator does not name it.
pub(crate) const PIPELINE_LIBRARIES: &[Feature] = &[feature!(
    graphics_pipeline_library.graphics_pipeline_library
)];

/// The feature of a primitive's flat inputs read from its last vertex
/// ([`PROVOKING_VERTEX_EXTENSIONS`]): enabled with the extension where the device lists it,
/// reports it and answers `provokingVertexModePerPipeline`, and neither otherwise. A device
/// without it refuses the mode, so no answer chooses a second form. The translator does not name
/// it.
pub(crate) const PROVOKING_VERTEX: &[Feature] = &[feature!(provoking_vertex.provoking_vertex_last)];

/// The feature of `VK_EXT_color_write_enable` ([`COLOR_WRITE_EXTENSIONS`]): enabled with the
/// extension on a driver of the row [`DriverBug::SecondOutputBesideColors`], where the device lists
/// it and reports the feature. The translator does not name it.
pub(crate) const COLOR_WRITES: &[Feature] = &[feature!(color_writes.color_write_enable)];

/// The feature of [`INDIRECT_COMMANDS`]: enabled where the device offers indirect command buffers
/// ([`IndirectCommandLimits`]).
pub(crate) const INDIRECT_COMMAND_FEATURES: &[Feature] =
    &[feature!(generated_commands.device_generated_commands)];

/// The features of an indirect command buffer's commands run as multi-draws
/// ([`IndirectCommandForm::Draws`]): enabled together where the device does not list both the
/// extension of [`INDIRECT_COMMANDS`] and `VK_KHR_maintenance5`, and reports both features. An
/// indirect command buffer is refused where it reports one alone or none, and where it lists the
/// extensions and falls short of their form (`IndirectCommandsKind::Extension`). The form's other
/// two, `shaderDrawParameters`, whose `DrawIndex` names a draw's command, and
/// `drawIndirectFirstInstance`, are the floor's.
pub(crate) const INDIRECT_DRAWS: &[Feature] = &[
    feature!(core.multi_draw_indirect => MultiDrawIndirect),
    feature!(vulkan12.draw_indirect_count => DrawIndirectCount),
];

/// The feature of a block's capture and replay: enabled where the device reports it, on a driver
/// without [`DriverBug::CaptureReplay`]
/// ([`Capabilities::buffer_device_address_capture_replay`]). The translator does not name it.
pub(crate) const CAPTURE_REPLAY: &[Feature] =
    &[feature!(vulkan12.buffer_device_address_capture_replay)];

/// Extensions and features device creation enables together, or none of them: on a device that lists
/// every one of the extensions, reports every one of the features and meets the condition. An
/// extension that [`DEVICE_EXTENSIONS`] or [`OPTIONAL_EXTENSIONS`] holds stands in no group.
pub(crate) struct Group(
    pub(crate) &'static [&'static CStr],
    pub(crate) &'static [Feature],
    fn(&Queried) -> bool,
);

/// Every group, in the order device creation enables their extensions.
pub(crate) const GROUPS: &[Group] = &[
    Group(ATTACHMENT_READ_EXTENSIONS, ATTACHMENT_READS, |_| true),
    Group(RASTER_ORDER_EXTENSIONS, RASTER_ORDER, |device| {
        !device.offers(ATTACHMENT_READ_EXTENSIONS, ATTACHMENT_READS)
    }),
    Group(BORDER_SWIZZLE_EXTENSIONS, BORDER_SWIZZLE, |_| true),
    Group(BARYCENTRIC_EXTENSIONS, BARYCENTRICS, |_| true),
    Group(
        INDIRECT_COMMANDS,
        INDIRECT_COMMAND_FEATURES,
        indirect_commands_fit,
    ),
    Group(MESH_EXTENSIONS, MESH_STAGES, |_| true),
    Group(RESTART_INDEX_EXTENSIONS, RESTART_INDEX, |_| true),
    Group(LIST_RESTART_EXTENSIONS, LIST_RESTART, |_| true),
    Group(DEPTH_CLIP_CONTROL_EXTENSIONS, DEPTH_CLIP_CONTROL, |_| true),
    Group(TILE_IMAGE_EXTENSIONS, TILE_IMAGE, |device| {
        device.offers(ATTACHMENT_READ_EXTENSIONS, ATTACHMENT_READS)
            && (device.tile_image).shader_tile_image_coherent_read_accelerated == vk::TRUE
            && !device
                .driver_bugs
                .contains(&DriverBug::ShaderTileImageColorRead)
    }),
    Group(UNIFIED_LAYOUT_EXTENSIONS, UNIFIED_LAYOUTS, |_| true),
    Group(PIPELINE_LIBRARY_EXTENSIONS, PIPELINE_LIBRARIES, |device| {
        let library = &device.pipeline_library;
        library.graphics_pipeline_library_fast_linking == vk::TRUE
            && library.graphics_pipeline_library_independent_interpolation_decoration == vk::TRUE
            && !device.driver_bugs.contains(&DriverBug::PipelineLibraries)
    }),
    Group(PROVOKING_VERTEX_EXTENSIONS, PROVOKING_VERTEX, |device| {
        (device.provoking_vertex).provoking_vertex_mode_per_pipeline == vk::TRUE
    }),
    Group(COLOR_WRITE_EXTENSIONS, COLOR_WRITES, |device| {
        (device.driver_bugs).contains(&DriverBug::SecondOutputBesideColors)
    }),
    Group(&[], INDIRECT_DRAWS, |device| {
        !device.offers(INDIRECT_COMMANDS, &[]) || !device.lists(ash::khr::maintenance5::NAME)
    }),
    Group(&[], PIPELINE_ROBUSTNESS, |device| {
        kernel_buffers_fit(device, KERNEL_BUFFER_BINDINGS)
    }),
    Group(&[], CAPTURE_REPLAY, |device| {
        !device.driver_bugs.contains(&DriverBug::CaptureReplay)
    }),
];

/// Every feature device creation enables on some device, each where its own rule says: the
/// floor's, the portability subset's, and the optional ones. [`shader_enables`] reads the
/// translator's names from all of them, so a feature creation enables reaches the translator
/// wherever the translator names it.
pub(crate) fn creation_features() -> impl Iterator<Item = &'static Feature> {
    (REQUIRED.iter())
        .chain(PORTABILITY)
        .chain(PORTABILITY_STATED)
        .chain(OPTIONAL)
        .chain(REPORTED)
        .chain(GROUPS.iter().flat_map(|group| group.1))
}

/// Each feature device creation enables ([`creation_features`]) that the translator names, with
/// its name.
fn named_features() -> impl Iterator<Item = (&'static Feature, VkFeature)> {
    creation_features().filter_map(|feature| feature.translator.map(|name| (feature, name)))
}

/// Every extension device creation may enable, each where its own rule says.
pub(crate) fn creation_extensions() -> impl Iterator<Item = &'static CStr> {
    (DEVICE_EXTENSIONS.iter())
        .chain(OPTIONAL_EXTENSIONS)
        .chain(GROUPS.iter().flat_map(|group| group.0))
        .chain(&CALIBRATED_TIMESTAMP_EXTENSIONS)
        .copied()
}

/// What the translator's description of the device states as enabled: each feature of
/// `capabilities` device creation enables ([`creation_features`]) that the translator names, and each
/// enabled extension it names.
pub(crate) fn shader_enables(capabilities: &Capabilities) -> EnableSet {
    let mut features = capabilities.features;
    let mut enables = EnableSet::new();
    for (feature, name) in named_features() {
        if *(feature.field)(&mut features) == vk::TRUE {
            enables.features.insert(name);
        }
    }
    enables.extensions.extend(
        capabilities
            .extensions
            .iter()
            .filter_map(|&name| shader_extension(name)),
    );
    enables
}

/// Every feature and extension of the translator's vocabulary that device creation enables on
/// some device: each feature of a table creation enables that the translator names, and each
/// extension creation may enable that the translator names. It is the union of what the
/// translator's description of any device the runtime makes states as enabled, so a description
/// restricted to it states nothing creation never enables; on one device creation enables the part
/// of it the device reports, by the floor's rules.
///
/// Metal has no counterpart.
pub fn enable_set() -> EnableSet {
    let mut enables = EnableSet::new();
    enables
        .features
        .extend(named_features().map(|(_, name)| name));
    enables
        .extensions
        .extend(creation_extensions().filter_map(shader_extension));
    enables
}

/// The floor's description of a feature the consumer names: its structure, member and field.
pub(crate) fn consumer_feature(feature: crate::ConsumerFeature) -> Feature {
    match feature {
        crate::ConsumerFeature::SamplerYcbcrConversion => {
            feature!(vulkan11.sampler_ycbcr_conversion)
        }
    }
}

/// What the runtime reads from a physical device, once for a device it opens: [`decide`] and
/// [`Device::new`](crate::Device::new) both answer from it.
pub(crate) struct Queried {
    pub(crate) properties: vk::PhysicalDeviceProperties,
    pub(crate) vulkan11: vk::PhysicalDeviceVulkan11Properties<'static>,
    pub(crate) vulkan12: vk::PhysicalDeviceVulkan12Properties<'static>,
    pub(crate) vulkan13: vk::PhysicalDeviceVulkan13Properties<'static>,
    pub(crate) features: Features,
    pub(crate) extensions: Vec<CString>,
    pub(crate) families: Vec<vk::QueueFamilyProperties>,
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    /// The time domains each of [`CALIBRATED_TIMESTAMP_EXTENSIONS`] reports by its own query, in
    /// that order, read where the device lists it.
    pub(crate) time_domains: [Vec<vk::TimeDomainKHR>; 2],
    /// The generated commands' properties, read where the device lists
    /// `VK_EXT_device_generated_commands`.
    pub(crate) generated_commands: crate::dgc::DgcProperties,
    /// `VkPhysicalDeviceShaderTileImagePropertiesEXT`, read where the device lists
    /// `VK_EXT_shader_tile_image`.
    pub(crate) tile_image: vk::PhysicalDeviceShaderTileImagePropertiesEXT<'static>,
    /// The graphics pipeline libraries' properties, read where the device lists
    /// `VK_EXT_graphics_pipeline_library`.
    pub(crate) pipeline_library: vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT<'static>,
    /// `VkPhysicalDeviceSampleLocationsPropertiesEXT`, read where the device lists
    /// `VK_EXT_sample_locations`.
    pub(crate) sample_locations: vk::PhysicalDeviceSampleLocationsPropertiesEXT<'static>,
    /// `VkPhysicalDeviceProvokingVertexPropertiesEXT`, read where the device lists
    /// `VK_EXT_provoking_vertex`.
    pub(crate) provoking_vertex: vk::PhysicalDeviceProvokingVertexPropertiesEXT<'static>,
    /// The driver bugs of the driver-bug table's rows that apply to the device's driver
    /// (`driver_bugs::applying`).
    pub(crate) driver_bugs: Vec<DriverBug>,
}

impl Queried {
    /// Whether the device lists `extension`.
    fn lists(&self, extension: &CStr) -> bool {
        lists(&self.extensions, extension)
    }

    /// Whether the device lists every one of `extensions` and reports every one of `features`.
    fn offers(&self, extensions: &[&CStr], features: &[Feature]) -> bool {
        let mut reported = self.features;
        extensions.iter().all(|&name| self.lists(name)) && reported.all(features)
    }
}

/// No Metal counterpart: a driver bug the runtime works around on the drivers that have it, a row
/// of its driver-bug table, the one place it keys on a driver's identity
/// ([`Capabilities::driver_bugs`]). A row names the driver's ID and the range of its versions
/// with the bug, and the bug's minimal repro.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DriverBug {
    /// AMD's open-source driver (AMDVLK, `VK_DRIVER_ID_AMD_OPEN_SOURCE`), every version: a
    /// `VkPipeline` linked from graphics pipeline libraries writes the colour of fragments its
    /// fragment shader demoted where the shader needs the quad, and a library's creation can end
    /// the process. The device makes every render pipeline whole there:
    /// [`Capabilities::pipeline_libraries`] is false and device creation enables neither
    /// extension of [`PIPELINE_LIBRARY_EXTENSIONS`].
    ///
    /// AMD's proprietary driver (`VK_DRIVER_ID_AMD_PROPRIETARY`), every version, for a fault met on
    /// a Radeon RX 6750 XT at 26.11.2 with the same answer: command buffers of several passes drawn
    /// with linked pipelines hang the GPU's queue. No minimal repro shows it yet.
    PipelineLibraries,
    /// RADV (`VK_DRIVER_ID_MESA_RADV`), every version: an explicit `DRM_FORMAT_MOD_LINEAR`
    /// image whose plane's pitch in texels times its rows is no multiple of 64 texels, nor of 256
    /// bytes' texels where those are more, the driver takes and lays where asked, and the Radeon
    /// RX 550 (Mesa 26.3.2) reads its rows at a larger pitch, in copies, fetches, samples and
    /// draws alike: a `BGRA8Unorm` 3662x7 at 3,664 texels at 3,712. A texture over a dma-buf whose
    /// plane is so laid takes the counted copy in place of that image
    /// ([`PlaneLayoutCause::Misread`](crate::PlaneLayoutCause::Misread)). Mesa lays its own
    /// linear images so on the GPUs it lays out as GFX6 to GFX8 but checks an asked plane's pitch
    /// alone. The row copies such a plane on every GPU RADV runs: on GFX9 to GFX11 only one of 8-
    /// or 16-byte texels, and on GFX12 of any size, where whether the GPU misreads it is not
    /// measured.
    LinearPlanePitch,
    /// NVIDIA's driver (`VK_DRIVER_ID_NVIDIA_PROPRIETARY`): where memory is allocated with
    /// `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` and a buffer and a linear image are
    /// bound over the same range of it, a read through the image can miss bytes written through
    /// the buffer. Measured at versions 620.70.06 and 620.85.02; the row holds every other version
    /// too, where the fault is not measured or not ruled out. The device makes no memory with the
    /// flag there: [`Capabilities::buffer_device_address_capture_replay`] is false, and a block's
    /// capture and replay are refused ([`ReplayGap::DriverBug`](crate::ReplayGap::DriverBug)).
    ///
    /// Intel's driver for Windows (`VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS`), at every version, for
    /// another fault with the same answer: while one device of a process lives, `vkCreateBuffer`
    /// with `VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` fails on every other device of it.
    /// Measured on a UHD Graphics 630 at 101.2140.
    ///
    /// AMD's proprietary driver (`VK_DRIVER_ID_AMD_PROPRIETARY`), at every version, for a third
    /// fault with the same answer: devices are reported lost there, reading an address with the low
    /// 40 bits of ordinary memory's and the upper bits of the range that memory made with the flag
    /// has to itself. No minimal repro shows it, and that the flag causes it is inferred.
    CaptureReplay,
    /// Intel's driver for Windows (`VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS`), from 101.2140, where
    /// it was measured on a UHD Graphics 630, with no fixed version known: a `vkCmdCopyImage` of a
    /// multisample image's stencil copies the region's first texels alone, half of them at 2
    /// samples and a sixteenth at 16. Older versions are not measured, and nothing is refused there.
    /// The contents of a multisample texture with a stencil are refused there
    /// ([`Limit::TextureContentsSamples`](crate::Limit::TextureContentsSamples)), as their samples
    /// pass through such a copy, and so is a blit's copy between two such textures
    /// ([`Gap::TextureCopy`](crate::Gap::TextureCopy)).
    MultisampleStencilCopy,
    /// Intel's driver for Windows (`VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS`), from 101.2140, where
    /// it was met on a UHD Graphics 630, with no fixed version known: the device is lost at a
    /// `vkCmdCopyImage` between two multisample images of different formats of 4 bytes a texel.
    /// Older versions are not measured, and nothing is refused there. A blit's copy between two
    /// multisample textures of 4 bytes a texel or more whose images are of two formats, which takes
    /// a view of one of them in the other's format, is refused there
    /// ([`Gap::TextureCopy`](crate::Gap::TextureCopy)): longer texels are not measured. One of
    /// texels of 1 or 2 bytes is made, as the driver makes it right. No copy of the runtime's own
    /// is of two formats.
    MultisampleFormatCopy,
    /// Intel's driver for Windows (`VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS`), from 101.2140, where
    /// it was measured on a UHD Graphics 630, with no fixed version known: `vkCmdResolveImage` into
    /// a depth plane of a 3D image writes plane 0, whichever plane is asked for. Older versions are
    /// not measured. There a pass that resolves into planes of a 3D texture resolves them in its
    /// rendering, which that driver does right.
    PlaneResolve,
    /// Intel's driver for Windows (`VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS`), from 101.2111 to below
    /// 101.3000, the branch of the 6th to 10th generation chips: now and then a submission reads
    /// another 4 KiB page's bytes for a page. Measured on one UHD Graphics 630 at 101.2140; the cause
    /// is not known, nor a fixed version. There each submission the runtime makes waits, on the GPU,
    /// for the one before it, with which no wrong page was met in 3,623 million, at a lighter load.
    WrongPages,
    /// Qualcomm's driver (`VK_DRIVER_ID_QUALCOMM_PROPRIETARY`), every version: a draw whose pipeline
    /// orders its input attachment reads in primitive order
    /// (`VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT`) can
    /// miss what an earlier draw of the pass wrote through a pipeline without the flag, which
    /// Vulkan orders before it. Measured on an Adreno 840 at 512.842.3; the row holds every other
    /// version too, where the fault is not measured. Where Metal orders such a read after such a
    /// write, the pass records one by-region barrier before it
    /// ([`Metrics::in_pass_barriers`](crate::Metrics::in_pass_barriers)), as on a device without
    /// [`Capabilities::raster_order`].
    RasterOrderWrites,
    /// KosmicKrisp (`VK_DRIVER_ID_MESA_KOSMICKRISP`), every version: an indirect draw of patches of
    /// more than one instance runs some of a later instance's patches on an earlier one's control
    /// points. Measured on an Apple M3 Max at Mesa 26.3.1; the row holds every other version too,
    /// where the fault is not measured. The device runs no patch draws of an indirect command
    /// buffer there ([`IndirectCommandForm::Draws`]'s `tessellation_stages` is false), which are
    /// refused ([`IndirectCommandsKind::TessellationStages`](crate::IndirectCommandsKind)).
    IndirectPatchInstances,
    /// Qualcomm's driver from version 0x80320040: a single-sample input attachment read
    /// can miss an earlier colour write even across a by-region barrier. A pass that reads
    /// such an input references it again in a second subpass that records no draws.
    InputAttachmentReads,
    /// Qualcomm's driver (`VK_DRIVER_ID_QUALCOMM_PROPRIETARY`) from 0x8034a003
    /// can leave the resolve image unchanged when a pass loads its samples and
    /// draws nothing. The encoder resolves such colours by `vkCmdResolveImage`
    /// where both images support the transfer in the attachment format.
    DrawlessResolve,
    /// lavapipe (`VK_DRIVER_ID_MESA_LLVMPIPE`), every version: an input attachment of a layered
    /// rendering without multiview is read at layer 0 by the fragments of every layer. Measured
    /// at Mesa 26.2.4; the row holds every other version too, where the fault is not measured. A
    /// pass of more than one layer takes no colour as its own input there: a fetch or a read of
    /// one goes through a copy, and a state whose fragment function blends over such an input is
    /// refused in it.
    LayeredInputReads,
    /// NVIDIA's driver (`VK_DRIVER_ID_NVIDIA_PROPRIETARY`), from 580.178.04 to below 615.71.09: a
    /// linear image over device-local memory exported through an opaque handle reads other bytes
    /// than CUDA copied into it from device memory, as a decoded picture is. Measured on an RTX 4060
    /// Laptop GPU at 580.196.07; an RTX 5080 Laptop GPU at 615.71.09 and an RTX 2080 at 620.85.02
    /// read right, and no version between was measured. An opaque handle's surface takes the copy
    /// form there ([`SurfaceCopy::DriverBug`](crate::SurfaceCopy::DriverBug)), and an opaque
    /// handle's block is in the Shared memory type, which on a card with memory of its own is the
    /// host's, where the driver compresses nothing. No read of that form was measured on an
    /// affected driver.
    OpaqueSurfaceCompression,
    /// ARM's own driver for its Mali GPUs (`VK_DRIVER_ID_ARM_PROPRIETARY`), every version: a colour
    /// read of `VK_EXT_shader_tile_image` gives wrong colours without an error
    /// (docs/runtime/FLOOR.md holds the measurement). There [`Capabilities::tile_image_color_read`]
    /// is false, and attachments are read through the feedback loop.
    ShaderTileImageColorRead,
    /// NVIDIA's driver (`VK_DRIVER_ID_NVIDIA_PROPRIETARY`), from 580: over a large buffer (48 MiB
    /// where it was reported, and none at 16), a buffer and a linear image of the same device-local
    /// bytes are not both read as compressed, or both as not, so what is written through one reads
    /// scrambled through the other. Reported on an RTX 4070 Ti at 620.85.02 and not seen on a card
    /// of ours with such memory; its sibling, over memory made for capture and replay, is on an RTX
    /// 2080 ([`CaptureReplay`](Self::CaptureReplay)). There a Private block the consumer takes for
    /// buffers alone ([`Device::take_buffer_block`](crate::Device::take_buffer_block)), and the
    /// runtime's own, are of a device-local, host-visible type, which the driver never compresses,
    /// where that type is of the Private type's own heap. A texture over a buffer in any other
    /// Private block is made as elsewhere and counted
    /// ([`Metrics::textures_over_compressible_memory`](crate::Metrics::textures_over_compressible_memory)),
    /// as its texels may read scrambled.
    AliasCompression,
    /// NVIDIA's driver (`VK_DRIVER_ID_NVIDIA_PROPRIETARY`), below 581.29: making a pipeline whose
    /// shader holds `OpQuantizeToF16` can end the process in the driver's compiler. Reported on a
    /// Tesla P4 at 528.24 and 536.25 on Windows, not reproduced by us; a GTX 1070 Max-Q at 581.29
    /// ran the same guest system, and no version between was seen, nor one below. The translator's
    /// modules round a `half` by integer arithmetic there, to Metal's value. They hold the
    /// instruction on no device with `shaderFloat16`, so the row changes nothing on one.
    QuantizeToF16,
    /// NVIDIA's driver (`VK_DRIVER_ID_NVIDIA_PROPRIETARY`), every version: making a pipeline whose
    /// shader holds a loop that only adds up 64-bit numbers which count up themselves, such as
    /// `s += i`, can end the process in the driver's compiler. It does on an RTX 5080 Laptop GPU at
    /// 615.71.09, and does not on an RTX 2080 at 620.85.02; no newer version was read on a card of
    /// the first kind. The translator's modules add the halves of such a sum apart there
    /// (`DeviceDescription::counter_sums_unusable`).
    CounterSums,
    /// RADV (`VK_DRIVER_ID_MESA_RADV`), every version: a blend of colour attachment 0 by a second
    /// output of the fragment function loses that output at two texels of each 2x2 where the pass
    /// has a colour attachment 1 that the function does not write, its write mask empty. Measured
    /// at Mesa 26.3.2 on a Radeon 780M and an RX 7900 XTX; a Radeon RX 550 is right. There such a
    /// pipeline gives attachment 1 a full write mask and turns its writes off by
    /// `VK_EXT_color_write_enable` ([`COLOR_WRITE_EXTENSIONS`]), which the driver holds apart from
    /// the mask, and is refused where the device does not offer the extension
    /// ([`RenderPipelineKind::SecondOutput`](crate::RenderPipelineKind::SecondOutput)).
    SecondOutputBesideColors,
    /// RADV (`VK_DRIVER_ID_MESA_RADV`), every version: a blended draw can blend over what its
    /// target held before an unblended draw ahead of it, at a few texels, where an earlier blended
    /// draw over the same pixels, into that target or another, still runs. The driver clears a
    /// small target of one sample by an unblended draw of its own, so the clear a pass begins with
    /// is lost there. The unblended draw is one whose fragment shader takes nothing that varies
    /// between fragments, which the driver shades 2x2 pixels at a time. Measured at Mesa 26.3.2 on
    /// a Radeon 780M and an RX 7900 XTX; a Radeon RX 550 is right. There every fragment module
    /// declares the coverage mask as an input it does not read, for which the driver shades each
    /// pixel; and where a blended draw stands before a pass that clears a colour of one sample,
    /// with no barrier since, the pass makes the clear of an image of at most 512x512 texels, into
    /// which a state of its formats blends, by a first draw of the runtime's own
    /// ([`Metrics::clears_drawn`](crate::Metrics::clears_drawn)), and begins behind an execution
    /// barrier for any other
    /// ([`Metrics::pass_start_barriers`](crate::Metrics::pass_start_barriers)).
    UnblendedBetweenBlends,
    /// Mesa's Intel and Radeon drivers (`VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA`,
    /// `VK_DRIVER_ID_MESA_RADV`), from 26.2.0 to 26.2.6 and at 26.3.0: the compiler takes the largest
    /// number a product by a constant that wraps can be too low, and drops a mask or a comparison by
    /// it. Measured on an Iris Xe at 26.2.6; the range is read in the source. The translator's modules
    /// compute such products there in a form without a bound (`DeviceDescription::integer_bounds_misread`).
    IntegerBounds,
    /// RADV (`VK_DRIVER_ID_MESA_RADV`), every version: a draw that reads bytes as words of a buffer,
    /// and another that reads them as texels of a linear image over it, can each get 8-byte parts of
    /// a cache line in the other's order where no barrier stands between the two, though nothing
    /// wrote them, for which Vulkan asks for none. Measured at Mesa 26.3.2 on a Radeon RX 550, a
    /// Radeon 780M and an RX 7900 XTX. There a draw that reads such bytes the other way than an
    /// earlier draw of its command buffer takes a barrier, for which its rendering ends
    /// ([`Metrics::rendering_interrupts`](crate::Metrics::rendering_interrupts)).
    WordsBesideTexels,
    /// Mesa's Intel driver (`VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA`), every version: a 64-bit image
    /// atomic through a view of a level other than the image's first updates the texel of the first
    /// level at the same place. The driver computes the texel's address in the shader and leaves the
    /// view's level out, on every chip before Xe2. Measured on an Iris Xe at 26.2.6, and read in the
    /// source of 26.2.6 and 26.3.3; the row holds every other version and Xe2 too, where the fault is
    /// not measured. A texture view that starts at a later level is refused there where a function
    /// updates its `ulong` texels by a texture atomic
    /// ([`StorageElementCase::LowerLevelWords`](crate::StorageElementCase::LowerLevelWords)).
    WordAtomicLevels,
    /// Mesa's Intel driver (`VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA`), from 19.1: the compiler reads a
    /// `bool` that a loop carries wrong in some shaders, its old value where the loop has set a new one
    /// or the new one where the old is meant. The range is read in the driver's source; measured on
    /// an Iris Xe at 26.2.6. The translator's modules keep each `bool` that a loop carries as a
    /// 32-bit number there.
    LoopBools,
}

/// No Metal counterpart: one item of the floor that a device lacks.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Missing {
    /// The device's Vulkan version (`apiVersion`) is below 1.3. The other items are read from
    /// structures Vulkan 1.3 defines, so such a device is named by its version alone.
    Version(u32),
    /// A device extension.
    Extension(&'static CStr),
    /// A feature: the Vulkan structure that reports it, and its member's Vulkan name.
    Feature {
        /// The structure, such as `VkPhysicalDeviceVulkan12Features`.
        structure: &'static str,
        /// The member, such as `bufferDeviceAddress`.
        member: String,
    },
    /// A limit below what the runtime uses. A Boolean limit reads as 0 or 1, and the queue
    /// family's `timestampValidBits` is one of these.
    Limit {
        /// The limit's Vulkan name.
        name: &'static str,
        /// The device's value.
        device: u32,
        /// The least value the runtime uses.
        needed: u32,
    },
    /// A queue family with both `VK_QUEUE_GRAPHICS_BIT` and `VK_QUEUE_COMPUTE_BIT`.
    QueueFamily,
    /// A memory type with these property flags, as Vulkan names them, for buffers of every usage
    /// the runtime gives them. [`BUFFER_USAGE`] is that usage. It names the types the device
    /// offers such buffers too.
    MemoryType {
        /// The flags, joined by ` | `.
        flags: String,
        /// The memory types the device offers such a buffer, each as `type <index> with <flags>`
        /// (a bit Vulkan does not name as its hexadecimal value, a type of none as `no flags`),
        /// joined by `, `, or `no type`. From `PhysicalDevice::check`, every type the device
        /// lists: Vulkan answers which types a buffer can use only for a created device.
        offered: String,
    },
    /// The layout of one of the runtime's descriptor sets, `set` 0 (empty) or 1 (the texture and
    /// sampler arrays), which `vkGetDescriptorSetLayoutSupport` reports unsupported. Vulkan
    /// answers it only for a created device, so `Device::new` asks it, and
    /// `PhysicalDevice::check` cannot.
    SetLayout {
        /// The set.
        set: u32,
    },
}

impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Missing::Version(version) => write!(
                f,
                "Vulkan {}.{}.{}, below 1.3",
                vk::api_version_major(*version),
                vk::api_version_minor(*version),
                vk::api_version_patch(*version)
            ),
            Missing::Extension(name) => write!(f, "{}", name.to_string_lossy()),
            Missing::Feature { structure, member } => write!(f, "{structure}.{member}"),
            Missing::Limit {
                name,
                device,
                needed,
            } => write!(f, "{name} {device}, below {needed}"),
            Missing::QueueFamily => f.write_str("a queue family with graphics and compute"),
            Missing::MemoryType { flags, offered } => write!(
                f,
                "a memory type with {flags} for buffers (the device offers buffers: {offered})"
            ),
            Missing::SetLayout { set } => write!(
                f,
                "support for descriptor set {set}'s layout (vkGetDescriptorSetLayoutSupport)"
            ),
        }
    }
}

/// A device below the runtime's floor, with every item it lacks.
///
/// Metal has no counterpart: every Metal device runs every Metal program its family supports. The
/// runtime refuses a Vulkan device below its floor at creation, instead of refusing work later.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BelowFloor {
    /// Each item the device lacks, in the floor's order: the version, extensions, features,
    /// limits, the queue family, memory types, then time domains; or, from `Device::new`, a set
    /// layout.
    pub missing: Vec<Missing>,
}

impl fmt::Display for BelowFloor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the device is below the runtime's floor: it lacks ")?;
        for (index, item) in self.missing.iter().enumerate() {
            if index > 0 {
                f.write_str("; ")?;
            }
            write!(f, "{item}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BelowFloor {}

/// What a device above the floor offers: the answers that choose between two forms, and what
/// device creation enables.
///
/// Metal's counterparts are per-family capabilities (`supportsFamily`), and for storage reads
/// `readWriteTextureSupport`; here each is one Vulkan feature. The SIMD groups' other answers
/// (subgroup sizes, stages and operations) are properties the translator reads itself. Its
/// `Debug` prints the answers, the extensions and the queue family, and leaves out the feature
/// structures and the memory properties.
pub struct Capabilities {
    /// `shaderFloat16`: `half` arithmetic in 16 bits.
    pub float16: bool,
    /// `shaderStorageImageReadWithoutFormat`: storage-image reads without a declared format, on
    /// every format. Where it is false, a format's `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`
    /// (`VkFormatProperties3`) answers for that format.
    pub storage_read_without_format: bool,
    /// `shaderBufferInt64Atomics`: 64-bit integer atomics on buffers.
    pub buffer_int64_atomics: bool,
    /// `shaderSharedInt64Atomics`: 64-bit integer atomics on threadgroup memory.
    pub shared_int64_atomics: bool,
    /// `shaderImageInt64Atomics` (`VK_EXT_shader_image_atomic_int64`): a texture atomic's `min` and
    /// `max` of a `ulong` texel, which Metal gives the Mac GPUs of the family `Apple8` and later.
    /// Where it is false, a function that holds one is refused, the translator's `ImageAtomics`.
    pub image_int64_atomics: bool,
    /// `shaderFloat64`: 64-bit floats.
    pub float64: bool,
    /// `shaderMaximalReconvergence`: SIMD groups reconverge maximally, as Metal's do.
    pub maximal_reconvergence: bool,
    /// `shaderSubgroupUniformControlFlow`: SIMD groups reconverge where control flow is uniform,
    /// the mode where maximal reconvergence is not offered.
    pub subgroup_uniform_control_flow: bool,
    /// `maintenance8` (`VK_KHR_maintenance8`): a sample at a texel offset the shader computes
    /// takes the offset as its own `Offset` operand. Where it is false, the sample branches over
    /// the offset's values, each branch with its value as `ConstOffset`.
    pub texel_offset_operand: bool,
    /// `dualSrcBlend`: a blend reads a fragment's second output, Metal's `Source1` factors and the
    /// factors a blend into `ARGB8Unorm`, `BGR10_XR` or `BGRA10_XR` takes from a second output the
    /// translator adds. Where it is false, a `BGR10_XR` blend whose colour's destination factor is
    /// the source's colour or one minus it is the fragment function's own, over an ordered read of
    /// the attachment, and every other render pipeline state that needs a second output is refused,
    /// the translator's `DualSourceBlending`.
    pub dual_source_blend: bool,
    /// `wideLines`: lines draw at the encoder's line width
    /// ([`RenderCommandEncoder::set_line_width`](crate::RenderCommandEncoder::set_line_width)),
    /// at most the widest of the device's `lineWidthRange`. Where it is false, every line draws 1
    /// pixel wide.
    pub wide_lines: bool,
    /// Always true: the floor's descriptor limits hold the sampled-texture array's second
    /// elements, so a draw may read, through a texture, an attachment its own pass renders on
    /// every device, as Metal reads a render target. It reads through the attachment feedback loop
    /// where [`feedback_loop`](Self::feedback_loop) holds. Otherwise a matching read at the
    /// fragment's pixel can use an input attachment and other reads use a copy of the image.
    /// Kept for the consumers that report it; the runtime reads it nowhere.
    pub attachment_reads: bool,
    /// The device lists the three of [`ATTACHMENT_READ_EXTENSIONS`] and reports their three
    /// features (`attachmentFeedbackLoopLayout`, `attachmentFeedbackLoopDynamicState` and
    /// `dynamicRenderingLocalRead`), which device creation then enables: a draw reads an
    /// attachment through the attachment feedback loop, the feedback layout its image moves to,
    /// and sets the loop's enable, which every render pipeline takes as dynamic state, to the
    /// colour aspect where it reads an attachment through the loop and to none elsewhere; a read
    /// at its fragments' own pixels after draws Metal orders before it waits on one by-region
    /// barrier inside the rendering, which local reads allow. Without all three, every pass
    /// renders through a render pass object and draws can read through input attachments or
    /// a copy of the image.
    pub feedback_loop: bool,
    /// The device reports `bufferDeviceAddressCaptureReplay`, and its driver is not one of
    /// [`DriverBug::CaptureReplay`]: device creation enables the feature, every allocation of the
    /// pool and its buffer are made with the capture-replay flags, and a block of the pool can be
    /// taken again at its device address on a later device (`Device::take_block_replayed`).
    pub buffer_device_address_capture_replay: bool,
    /// The device lists [`RESTART_INDEX_EXTENSIONS`] and reports `primitiveRestartIndex`, which
    /// device creation then enables: an encoder's indexed strips restart at any index
    /// ([`Device::supports_primitive_restart_index`](crate::Device::supports_primitive_restart_index)).
    /// Where it does not hold, an index other than the all-ones one is refused.
    pub primitive_restart_index: bool,
    /// The device lists [`LIST_RESTART_EXTENSIONS`] and reports `primitiveTopologyListRestart`,
    /// which device creation then enables: an encoder's indexed lists restart under
    /// [`PrimitiveRestart::AllOnesInLists`](crate::PrimitiveRestart::AllOnesInLists) and
    /// [`PrimitiveRestart::IndexInLists`](crate::PrimitiveRestart::IndexInLists)
    /// ([`Device::supports_primitive_restart_in_lists`](crate::Device::supports_primitive_restart_in_lists)).
    /// Where it does not hold, both are refused. An index of the second other than the all-ones one
    /// takes [`primitive_restart_index`](Self::primitive_restart_index) too.
    pub primitive_restart_in_lists: bool,
    /// The device lists [`DEPTH_CLIP_CONTROL_EXTENSIONS`] and reports `depthClipControl`, which
    /// device creation then enables: a render pass in OpenGL mode
    /// ([`RenderPassDescriptor::open_gl_mode_enabled`](crate::RenderPassDescriptor::open_gl_mode_enabled))
    /// clips clip space's z at `-w`
    /// ([`Device::supports_open_gl_depth_mode`](crate::Device::supports_open_gl_depth_mode)).
    /// Where it does not hold, such a pass is refused.
    pub depth_clip_control: bool,
    /// [`feedback_loop`](Self::feedback_loop) holds and the device lists
    /// [`TILE_IMAGE_EXTENSIONS`], reports `shaderTileImageColorReadAccess` and reports
    /// `shaderTileImageCoherentReadAccelerated`, and its driver is not one of
    /// [`DriverBug::ShaderTileImageColorRead`]: a fragment function's `[[color(n)]]` read of a
    /// single-plane colour attachment whose image holds its format, or its alpha in red,
    /// reads it through its tile image, coherent, so a fetching draw neither ends the rendering
    /// nor records a barrier. Where it does not hold, such a read goes through the feedback loop,
    /// one by-region barrier recorded inside the rendering before each fetching draw after an
    /// earlier draw of the pass (in a multisampled pass, the rendering ended, one barrier recorded
    /// and the rendering begun again).
    pub tile_image_color_read: bool,
    /// The device lists [`UNIFIED_LAYOUT_EXTENSIONS`] and reports `unifiedImageLayouts`, which
    /// device creation then enables: every image's home is the general layout, and a pass, blit,
    /// copy or staging write uses an image in it, with no move out and back (Metal has no image
    /// layouts; its moves are this runtime's). Where it does not hold, each image's home is its
    /// use's own layout, and a use in another layout moves the image there and back. On both, a
    /// read through the attachment feedback loop moves the image to the feedback layout, a
    /// drawable moves to the present layout, and an image's first use moves it from the undefined
    /// layout.
    pub unified_layouts: bool,
    /// The device lists [`PIPELINE_LIBRARY_EXTENSIONS`], reports `graphicsPipelineLibrary`, and
    /// answers `graphicsPipelineLibraryFastLinking` and
    /// `graphicsPipelineLibraryIndependentInterpolationDecoration`, and its driver is not one of
    /// [`DriverBug::PipelineLibraries`]: device creation enables both extensions and the
    /// feature, and every render content is made as graphics pipeline libraries, each of its
    /// `VkPipeline`s a link of them without link-time optimization. Where it is false, each of a
    /// content's `VkPipeline`s is made whole.
    pub pipeline_libraries: bool,
    /// The device lists [`PROVOKING_VERTEX_EXTENSIONS`], reports `provokingVertexLast` and answers
    /// `provokingVertexModePerPipeline`, and device creation enables the extension and the feature:
    /// an encoder takes `ProvokingVertexMode::LastVertex`
    /// ([`Device::supports_provoking_vertex_mode`](crate::Device::supports_provoking_vertex_mode)).
    /// Where it is false, the encoder refuses that mode.
    pub provoking_vertex_last: bool,
    /// The device lacks the feedback loop, lists [`RASTER_ORDER_EXTENSIONS`] and reports
    /// `rasterizationOrderColorAttachmentAccess`, which device creation then enables: a fragment
    /// function's `[[color(n)]]` read in place through an input attachment sees the colour writes
    /// of earlier primitives of its own draw at its pixel, as Metal orders it. Where it does not
    /// hold, such a read sees earlier draws alone (`PrecisionNote::UnorderedFetchWithinDraw`).
    pub raster_order: bool,
    /// The colour attachments a pass of a device without the feedback loop may read as its own
    /// input attachments, from the first: the least of the device's
    /// `maxPerStageDescriptorInputAttachments` and `maxDescriptorSetInputAttachments`, and at most
    /// Metal's 8. Vulkan gives at least 4 of each. A fragment function's `[[color(n)]]` read of a colour
    /// attachment past them reads a copy of the attachment made before the draw. 8 on a device with
    /// the feedback loop, which reads every one.
    pub in_place_colors: u32,
    /// The driver bugs the runtime works around on this device's driver, each a row of its
    /// driver-bug table that applies to the driver's ID and version; empty on most devices.
    pub driver_bugs: Vec<DriverBug>,
    /// The features device creation enables: every one the floor requires, each of the optional,
    /// step-rate, min-LOD, fill-mode, alpha-to-one, quad-control, pixel-interlock, linear-attachment
    /// and fault-report ones the device reports, `bufferDeviceAddressCaptureReplay` where
    /// [`buffer_device_address_capture_replay`](Self::buffer_device_address_capture_replay) holds,
    /// the attachment-read ones where
    /// [`feedback_loop`](Self::feedback_loop) holds, the colour ordering feature where
    /// [`raster_order`](Self::raster_order) holds, the border-swizzle ones where the device reports
    /// both, the barycentric one where the device lists its extension and reports it, the
    /// mesh stages' three where the device lists `VK_EXT_mesh_shader` and reports all three,
    /// the restart index's where
    /// [`primitive_restart_index`](Self::primitive_restart_index) holds, the list restart's where
    /// [`primitive_restart_in_lists`](Self::primitive_restart_in_lists) holds, the depth clip
    /// control's where [`depth_clip_control`](Self::depth_clip_control) holds,
    /// the tile image's colour read where [`tile_image_color_read`](Self::tile_image_color_read)
    /// holds, unified image layouts where [`unified_layouts`](Self::unified_layouts) holds,
    /// the pipeline-library one where [`pipeline_libraries`](Self::pipeline_libraries) holds,
    /// `provokingVertexLast` where [`provoking_vertex_last`](Self::provoking_vertex_last) holds,
    /// and `colorWriteEnable` where the device reports it on a driver of the row
    /// [`DriverBug::SecondOutputBesideColors`].
    pub features: Features,
    /// The device extensions device creation enables: [`DEVICE_EXTENSIONS`], then each of
    /// [`OPTIONAL_EXTENSIONS`] the device lists, then [`ATTACHMENT_READ_EXTENSIONS`] where
    /// [`feedback_loop`](Self::feedback_loop) holds or [`RASTER_ORDER_EXTENSIONS`] where
    /// [`raster_order`](Self::raster_order) holds, then [`BORDER_SWIZZLE_EXTENSIONS`] where the
    /// device lists them and reports both the border swizzle's features, then
    /// [`BARYCENTRIC_EXTENSIONS`] where the device lists it and reports its feature, then
    /// [`INDIRECT_COMMANDS`] where an indirect command buffer runs by generated commands
    /// ([`indirect_commands`](Self::indirect_commands)), then [`MESH_EXTENSIONS`] where the device
    /// lists it and reports its three features (`taskShader`, `meshShader` and
    /// `multiDrawIndirect`), then [`RESTART_INDEX_EXTENSIONS`] where
    /// [`primitive_restart_index`](Self::primitive_restart_index) holds, then
    /// [`LIST_RESTART_EXTENSIONS`] where
    /// [`primitive_restart_in_lists`](Self::primitive_restart_in_lists) holds, then
    /// [`DEPTH_CLIP_CONTROL_EXTENSIONS`] where
    /// [`depth_clip_control`](Self::depth_clip_control) holds, then
    /// [`TILE_IMAGE_EXTENSIONS`] where
    /// [`tile_image_color_read`](Self::tile_image_color_read) holds, then
    /// [`UNIFIED_LAYOUT_EXTENSIONS`] where [`unified_layouts`](Self::unified_layouts) holds, then
    /// [`PIPELINE_LIBRARY_EXTENSIONS`] where [`pipeline_libraries`](Self::pipeline_libraries)
    /// holds, then [`PROVOKING_VERTEX_EXTENSIONS`] where
    /// [`provoking_vertex_last`](Self::provoking_vertex_last) holds, then
    /// [`COLOR_WRITE_EXTENSIONS`] where the device lists it and reports its feature on a driver of
    /// the row [`DriverBug::SecondOutputBesideColors`].
    pub extensions: Vec<&'static CStr>,
    /// The first queue family with graphics and compute, whose timestamps the floor checked.
    pub queue_family: u32,
    /// The device's memory types and heaps, for device creation to choose from.
    pub memory: vk::PhysicalDeviceMemoryProperties,
    /// How an indirect command buffer's commands run, and what an execution may take; `None` on a
    /// device that offers neither form, which refuses the buffer.
    pub indirect_commands: Option<IndirectCommandForm>,
    /// `maxPerStageUpdateAfterBindResources` holds set 1's arrays with set 0's storage buffers and
    /// as many uniform buffers past them: where it does and the translator's profile binds
    /// constant-space arguments as uniform buffers (`DeviceProfile::binds_constant_buffers`), a
    /// kernel the runtime lowers reads each such argument through a uniform buffer of set 0, and
    /// through its storage buffer elsewhere.
    pub constant_views: bool,
}

impl std::fmt::Debug for Capabilities {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Capabilities {
            float16,
            storage_read_without_format,
            buffer_int64_atomics,
            shared_int64_atomics,
            image_int64_atomics,
            float64,
            maximal_reconvergence,
            subgroup_uniform_control_flow,
            texel_offset_operand,
            dual_source_blend,
            wide_lines,
            attachment_reads,
            feedback_loop,
            buffer_device_address_capture_replay,
            primitive_restart_index,
            primitive_restart_in_lists,
            depth_clip_control,
            tile_image_color_read,
            unified_layouts,
            pipeline_libraries,
            provoking_vertex_last,
            raster_order,
            in_place_colors,
            driver_bugs,
            extensions,
            queue_family,
            indirect_commands,
            constant_views,
            features: _,
            memory: _,
        } = self;
        f.debug_struct("Capabilities")
            .field("float16", float16)
            .field("storage_read_without_format", storage_read_without_format)
            .field("buffer_int64_atomics", buffer_int64_atomics)
            .field("shared_int64_atomics", shared_int64_atomics)
            .field("image_int64_atomics", image_int64_atomics)
            .field("float64", float64)
            .field("maximal_reconvergence", maximal_reconvergence)
            .field(
                "subgroup_uniform_control_flow",
                subgroup_uniform_control_flow,
            )
            .field("texel_offset_operand", texel_offset_operand)
            .field("dual_source_blend", dual_source_blend)
            .field("wide_lines", wide_lines)
            .field("attachment_reads", attachment_reads)
            .field("feedback_loop", feedback_loop)
            .field(
                "buffer_device_address_capture_replay",
                buffer_device_address_capture_replay,
            )
            .field("primitive_restart_index", primitive_restart_index)
            .field("primitive_restart_in_lists", primitive_restart_in_lists)
            .field("depth_clip_control", depth_clip_control)
            .field("tile_image_color_read", tile_image_color_read)
            .field("unified_layouts", unified_layouts)
            .field("pipeline_libraries", pipeline_libraries)
            .field("provoking_vertex_last", provoking_vertex_last)
            .field("raster_order", raster_order)
            .field("in_place_colors", in_place_colors)
            .field("driver_bugs", driver_bugs)
            .field("extensions", extensions)
            .field("queue_family", queue_family)
            .field("indirect_commands", indirect_commands)
            .field("constant_views", constant_views)
            .finish_non_exhaustive()
    }
}

/// The memory types the runtime allocates its buffers from, each the first memory type with its
/// flags that a buffer of [`BUFFER_USAGE`] can use; Shared storage's a host-coherent one first.
///
/// Metal's counterparts are storage modes: `MTLStorageModePrivate` and `MTLStorageModeShared`
/// memory, and the memory `setBytes:length:atIndex:` copies into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryTypes {
    /// Device-local: Private storage.
    pub private: u32,
    /// Host-visible and host-cached, the first that is host-coherent too where one is: Shared
    /// storage.
    pub shared: u32,
    /// Device-local, host-visible and host-coherent: the parameter ring and the zero source.
    pub ring: u32,
}

/// Checks a physical device against the floor.
///
/// Returns what the device offers above the floor, or every item of the floor it lacks. For memory
/// it checks only that a type with each set of flags exists; [`memory_types`] finishes the check
/// on the created device.
///
/// Metal has no counterpart; see [`BelowFloor`].
///
/// # Safety
///
/// `physical` is a physical device `instance` enumerated, and `instance` was created with an
/// `apiVersion` of [`VERSION`] or later.
pub(crate) unsafe fn check(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Result<Capabilities, BelowFloor> {
    // SAFETY: the caller's contract.
    decide(&unsafe { query(entry, instance, physical, &[]) })
}

/// Reads what [`decide`] and the device's making need, as of a device that lists none of
/// `without`. A device below Vulkan 1.3 gets its version read alone.
///
/// # Safety
///
/// As [`check`].
pub(crate) unsafe fn query(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    without: &[&CStr],
) -> Queried {
    // SAFETY: the caller's contract; each structure below is one Vulkan 1.3 defines, read only
    // from a device of Vulkan 1.3 or later, or one of an extension the device lists.
    unsafe {
        let mut queried = Queried {
            properties: instance.get_physical_device_properties(physical),
            vulkan11: vk::PhysicalDeviceVulkan11Properties::default(),
            vulkan12: vk::PhysicalDeviceVulkan12Properties::default(),
            vulkan13: vk::PhysicalDeviceVulkan13Properties::default(),
            features: Features::default(),
            extensions: Vec::new(),
            families: Vec::new(),
            memory: vk::PhysicalDeviceMemoryProperties::default(),
            time_domains: Default::default(),
            generated_commands: crate::dgc::DgcProperties::default(),
            tile_image: vk::PhysicalDeviceShaderTileImagePropertiesEXT::default(),
            pipeline_library: vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default(),
            sample_locations: vk::PhysicalDeviceSampleLocationsPropertiesEXT::default(),
            provoking_vertex: vk::PhysicalDeviceProvokingVertexPropertiesEXT::default(),
            driver_bugs: Vec::new(),
        };
        if queried.properties.api_version < VERSION {
            return queried;
        }
        // A device whose extensions cannot be listed offers none the floor can rely on.
        queried.extensions = instance
            .enumerate_device_extension_properties(physical)
            .unwrap_or_default()
            .iter()
            .filter_map(|extension| extension.extension_name_as_c_str().ok())
            .filter(|name| !without.contains(name))
            .map(CStr::to_owned)
            .collect();
        let generated_listed = lists(&queried.extensions, crate::dgc::NAME);
        let tile_image_listed = lists(&queried.extensions, ash::ext::shader_tile_image::NAME);
        let library_listed = lists(
            &queried.extensions,
            ash::ext::graphics_pipeline_library::NAME,
        );
        let locations_listed = lists(&queried.extensions, ash::ext::sample_locations::NAME);
        let provoking_listed = lists(&queried.extensions, ash::ext::provoking_vertex::NAME);
        let mut properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut queried.vulkan11)
            .push_next(&mut queried.vulkan12)
            .push_next(&mut queried.vulkan13);
        if generated_listed {
            properties = properties.push_next(&mut queried.generated_commands);
        }
        if tile_image_listed {
            properties = properties.push_next(&mut queried.tile_image);
        }
        if library_listed {
            properties = properties.push_next(&mut queried.pipeline_library);
        }
        if locations_listed {
            properties = properties.push_next(&mut queried.sample_locations);
        }
        if provoking_listed {
            properties = properties.push_next(&mut queried.provoking_vertex);
        }
        instance.get_physical_device_properties2(physical, &mut properties);
        queried.vulkan11.p_next = std::ptr::null_mut();
        queried.vulkan12.p_next = std::ptr::null_mut();
        queried.vulkan13.p_next = std::ptr::null_mut();
        queried.sample_locations.p_next = std::ptr::null_mut();
        queried.provoking_vertex.p_next = std::ptr::null_mut();
        queried.driver_bugs = crate::driver_bugs::applying(&queried.properties, &queried.vulkan12);
        queried.generated_commands.p_next = std::ptr::null_mut();
        queried.tile_image.p_next = std::ptr::null_mut();
        queried.pipeline_library.p_next = std::ptr::null_mut();
        // An extension's feature structure may be read only from a device that lists the
        // extension; on another, its features stay false.
        let listed = |extension: &CStr| lists(&queried.extensions, extension);
        let mut features = queried.features.chain(listed);
        instance.get_physical_device_features2(physical, &mut features);
        let (core, mut next) = (features.features, features.p_next);
        while let Some(structure) = next.cast::<vk::BaseOutStructure<'_>>().as_mut() {
            next = std::mem::replace(&mut structure.p_next, std::ptr::null_mut()).cast();
        }
        queried.features.core = core;

        queried.families = instance.get_physical_device_queue_family_properties(physical);
        queried.memory = instance.get_physical_device_memory_properties(physical);
        // Each calibration extension's own query, where the device lists it (Vulkan resolves a
        // listed device extension's instance commands); a device whose domains cannot be listed
        // calibrates none.
        if listed(ash::khr::calibrated_timestamps::NAME) {
            queried.time_domains[0] =
                ash::khr::calibrated_timestamps::Instance::new(entry, instance)
                    .get_physical_device_calibrateable_time_domains(physical)
                    .unwrap_or_default();
        }
        if listed(ash::ext::calibrated_timestamps::NAME) {
            queried.time_domains[1] =
                ash::ext::calibrated_timestamps::Instance::new(entry, instance)
                    .get_physical_device_calibrateable_time_domains(physical)
                    .unwrap_or_default();
        }
        queried
    }
}

/// Decides from what [`query`] read.
pub(crate) fn decide(device: &Queried) -> Result<Capabilities, BelowFloor> {
    let version = device.properties.api_version;
    if version < VERSION {
        return Err(BelowFloor {
            missing: vec![Missing::Version(version)],
        });
    }
    let mut missing = Vec::new();
    for &extension in DEVICE_EXTENSIONS {
        if !device.lists(extension) {
            missing.push(Missing::Extension(extension));
        }
    }
    let mut reported = device.features;
    let mut features = Features::default();
    let portability = device.lists(ash::khr::portability_subset::NAME);
    let portability: &[Feature] = if portability { PORTABILITY } else { &[] };
    for feature in REQUIRED.iter().chain(portability) {
        if *(feature.field)(&mut reported) == vk::TRUE {
            *(feature.field)(&mut features) = vk::TRUE;
        } else {
            missing.push(Missing::Feature {
                structure: feature.structure,
                member: vulkan_name(feature.member),
            });
        }
    }
    for (name, value, needed) in limits(device) {
        if value < needed {
            missing.push(Missing::Limit {
                name,
                device: value,
                needed,
            });
        }
    }
    let family = (0u32..).zip(&device.families).find(|(_, family)| {
        family
            .queue_flags
            .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
    });
    match family {
        None => missing.push(Missing::QueueFamily),
        Some((_, family)) if family.timestamp_valid_bits < TIMESTAMP_BITS => {
            missing.push(Missing::Limit {
                name: "timestampValidBits",
                device: family.timestamp_valid_bits,
                needed: TIMESTAMP_BITS,
            })
        }
        Some(_) => {}
    }
    // Every memory type counts as one a buffer can use until the device answers.
    if let Err(lacking) = choose(&device.memory, u32::MAX) {
        missing.extend(lacking);
    }
    let Some((queue_family, _)) = family.filter(|_| missing.is_empty()) else {
        return Err(BelowFloor { missing });
    };
    let asked = (OPTIONAL.iter()).chain(PORTABILITY_STATED).chain(REPORTED);
    features.take(&mut reported, asked);
    let taken: Vec<&Group> = (GROUPS.iter())
        .filter(|Group(extensions, features, fits)| {
            device.offers(extensions, features) && fits(device)
        })
        .collect();
    for Group(_, group, _) in &taken {
        features.take(&mut reported, *group);
    }
    Ok(Capabilities {
        float16: features.vulkan12.shader_float16 == vk::TRUE,
        storage_read_without_format: features.core.shader_storage_image_read_without_format
            == vk::TRUE,
        buffer_int64_atomics: features.vulkan12.shader_buffer_int64_atomics == vk::TRUE,
        shared_int64_atomics: features.vulkan12.shader_shared_int64_atomics == vk::TRUE,
        image_int64_atomics: features.image_atomic_int64.shader_image_int64_atomics == vk::TRUE,
        float64: features.core.shader_float64 == vk::TRUE,
        maximal_reconvergence: features.maximal_reconvergence.shader_maximal_reconvergence
            == vk::TRUE,
        subgroup_uniform_control_flow: features
            .subgroup_uniform_control_flow
            .shader_subgroup_uniform_control_flow
            == vk::TRUE,
        texel_offset_operand: features.maintenance8.maintenance8 == vk::TRUE,
        dual_source_blend: features.core.dual_src_blend == vk::TRUE,
        wide_lines: features.core.wide_lines == vk::TRUE,
        // The floor's limits hold the sampled-texture array's second elements
        // (`arrays::SAMPLED_ELEMENTS`): every device that meets it reads attachments.
        attachment_reads: true,
        feedback_loop: features.feedback_loop.attachment_feedback_loop_layout == vk::TRUE,
        buffer_device_address_capture_replay: features
            .vulkan12
            .buffer_device_address_capture_replay
            == vk::TRUE,
        primitive_restart_index: features.restart_index.primitive_restart_index == vk::TRUE,
        primitive_restart_in_lists: features.list_restart.primitive_topology_list_restart
            == vk::TRUE,
        depth_clip_control: features.depth_clip_control.depth_clip_control == vk::TRUE,
        tile_image_color_read: features.tile_image.shader_tile_image_color_read_access == vk::TRUE,
        unified_layouts: features.unified_layouts.unified_image_layouts == vk::TRUE,
        pipeline_libraries: features.graphics_pipeline_library.graphics_pipeline_library
            == vk::TRUE,
        provoking_vertex_last: features.provoking_vertex.provoking_vertex_last == vk::TRUE,
        raster_order: (features.raster_order).rasterization_order_color_attachment_access
            == vk::TRUE,
        in_place_colors: match features.feedback_loop.attachment_feedback_loop_layout {
            vk::TRUE => IN_PLACE_COLORS,
            _ => (device
                .properties
                .limits
                .max_per_stage_descriptor_input_attachments)
                .min(
                    device
                        .properties
                        .limits
                        .max_descriptor_set_input_attachments,
                )
                .min(IN_PLACE_COLORS),
        },
        indirect_commands: indirect_commands(device, &features),
        driver_bugs: device.driver_bugs.clone(),
        features,
        extensions: (DEVICE_EXTENSIONS.iter())
            .chain((OPTIONAL_EXTENSIONS.iter()).filter(|&&extension| device.lists(extension)))
            .chain(taken.iter().flat_map(|group| group.0))
            .copied()
            .chain(
                CALIBRATED_TIMESTAMP_EXTENSIONS
                    .into_iter()
                    .zip(&device.time_domains)
                    .find(|(extension, domains)| {
                        device.lists(extension)
                            && TIME_DOMAINS.iter().all(|domain| domains.contains(domain))
                    })
                    .map(|(extension, _)| extension),
            )
            .collect(),
        queue_family,
        memory: device.memory,
        constant_views: kernel_buffers_fit(device, 2 * KERNEL_BUFFER_BINDINGS),
    })
}

/// Whether the generated commands of a device that offers [`INDIRECT_COMMANDS`] run an indirect
/// command buffer: with `VK_KHR_maintenance5` and its feature, the Vulkan index buffer token's
/// input mode, the vertex and fragment stages, and a command of the runtime's largest layout
/// (`IndirectDrawLayout`'s stride of 688 bytes, and a token at most that far in).
fn indirect_commands_fit(device: &Queried) -> bool {
    let p = &device.generated_commands;
    let most = metal2vulkan::pipeline::IndirectDrawLayout::MAX_SLOTS;
    let largest = metal2vulkan::pipeline::IndirectDrawLayout::new(most, most)
        .map_or(u32::MAX, |layout| layout.with_strides(true).stride());
    device.lists(ash::khr::maintenance5::NAME)
        && device.features.maintenance5.maintenance5 == vk::TRUE
        && p.supported_input_modes & crate::dgc::INPUT_MODE_VULKAN != 0
        && p.supported_shader_stages.contains(crate::dgc::STAGES)
        && p.max_indirect_commands_indirect_stride >= largest
        && p.max_indirect_commands_token_offset >= largest
}

/// The form of an indirect command buffer's executions on a device whose creation enables `enabled`:
/// generated commands with the features of [`INDIRECT_COMMANDS`], multi-draws with
/// [`INDIRECT_DRAWS`], of which `drawIndirectCount` is in no other group, else none.
fn indirect_commands(device: &Queried, enabled: &Features) -> Option<IndirectCommandForm> {
    let p = &device.generated_commands;
    if enabled.generated_commands.device_generated_commands == vk::TRUE {
        Some(IndirectCommandForm::Generated(IndirectCommandLimits {
            sequences: p.max_indirect_sequence_count,
            tokens: p.max_indirect_commands_token_count,
            tessellation_stages: p.supported_shader_stages.contains(crate::dgc::PATCH_STAGES),
        }))
    } else if enabled.vulkan12.draw_indirect_count == vk::TRUE {
        Some(IndirectCommandForm::Draws {
            most: device.properties.limits.max_draw_indirect_count,
            tessellation_stages: !device
                .driver_bugs
                .contains(&DriverBug::IndirectPatchInstances),
        })
    } else {
        None
    }
}

/// Chooses the memory types on a device created from `capabilities`.
///
/// Vulkan answers which memory types a buffer can use only for a created device, so this is the
/// floor's last step: it asks once for a buffer of [`BUFFER_USAGE`] and takes, for each of
/// [`MemoryTypes`], the first memory type with its flags that such a buffer can use. A device whose
/// buffers can use none of the types [`check`] found is below the floor.
///
/// Metal has no counterpart; see [`BelowFloor`].
///
/// # Safety
///
/// `device` was created from the physical device `capabilities` came from, with
/// `capabilities.features` enabled.
pub(crate) unsafe fn memory_types(
    device: &ash::Device,
    capabilities: &Capabilities,
) -> Result<MemoryTypes, BelowFloor> {
    // SAFETY: the caller's contract.
    let usable = unsafe { buffer_requirements(device) }.memory_type_bits;
    choose(&capabilities.memory, usable).map_err(|missing| BelowFloor { missing })
}

/// What Vulkan asks of the memory of a buffer of [`BUFFER_USAGE`] on `device`, its memory types and
/// alignment the same for every such buffer, asked of one of a granule.
///
/// # Safety
///
/// `device` was created with the floor's features.
pub(crate) unsafe fn buffer_requirements(device: &ash::Device) -> vk::MemoryRequirements {
    let buffer = vk::BufferCreateInfo::default()
        .size(crate::memory::GRANULE)
        .usage(BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let question = vk::DeviceBufferMemoryRequirements::default().create_info(&buffer);
    let mut answer = vk::MemoryRequirements2::default();
    // SAFETY: the caller's contract; `BUFFER_USAGE`'s device addresses need
    // `bufferDeviceAddress`, which the floor requires.
    unsafe { device.get_device_buffer_memory_requirements(&question, &mut answer) };
    answer.memory_requirements
}

/// The memory type whose memory the driver compresses under no buffer and no image, for Private
/// memory that buffers alone are placed in, where the row
/// [`DriverBug::AliasCompression`] applies and the device has one that is as good as the Private
/// type: the first device-local, host-visible type a buffer takes ([`MemoryTypes::ring`]), where
/// its heap is the Private type's, as it is on a card whose whole memory the host can reach. `None`
/// elsewhere, the buffers then in the Private type: such a type on a small heap of its own would
/// run out.
pub(crate) fn uncompressed(capabilities: &Capabilities, types: MemoryTypes) -> Option<u32> {
    let heap = |index: u32| capabilities.memory.memory_types[index as usize].heap_index;
    (capabilities
        .driver_bugs
        .contains(&DriverBug::AliasCompression)
        && heap(types.ring) == heap(types.private))
    .then_some(types.ring)
}

/// `types` as a device uses them: on an integrated GPU or a CPU (`unified`) Private storage moves to
/// the first device-local type the host can map too ([`MemoryTypes::ring`]), whose pages the runtime
/// then has the driver gather ahead of a first use ([`crate::memory::gather`]), where that is the
/// same memory as its own ([`same_memory`]). `types` on any other device. `kinds` answers
/// [`image_types`], asked only where the device's memory types leave it to that.
pub(crate) fn host_private(
    memory: &vk::PhysicalDeviceMemoryProperties,
    types: MemoryTypes,
    unified: bool,
    kinds: impl FnOnce() -> Option<Vec<u32>>,
) -> MemoryTypes {
    let (first, mapped) = (types.private, types.ring);
    match unified && first != mapped && same_memory(memory, first, mapped, kinds) {
        true => MemoryTypes {
            private: mapped,
            ..types
        },
        false => types,
    }
}

/// Whether nothing Vulkan answers tells memory of type `first` from memory of type `mapped` but that
/// the host can map one of them: both are on the device's one heap, their flags differ in the two
/// that name that map alone, and each of `kinds` offers both or neither. No kinds are no answer.
///
/// Vulkan has no answer that says two types are one memory. A difference this does not see costs
/// speed and never a wrong result: every image and buffer still lies in a type Vulkan offers it.
fn same_memory(
    memory: &vk::PhysicalDeviceMemoryProperties,
    first: u32,
    mapped: u32,
    kinds: impl FnOnce() -> Option<Vec<u32>>,
) -> bool {
    let flags = |index: u32| memory.memory_types[index as usize].property_flags;
    let map = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let offers = |bits: u32, index: u32| bits & 1 << index != 0;
    memory.memory_heap_count == 1
        && map.contains(flags(first) ^ flags(mapped))
        && kinds().is_some_and(|kinds| {
            (kinds.iter()).all(|&bits| offers(bits, first) == offers(bits, mapped))
        })
}

/// The memory types `device` offers each kind of image the runtime makes, as bits, for
/// [`same_memory`]: a colour image of optimal tiling and a linear one, a depth or stencil image of
/// each format the device has, and a colour image shared through each handle `exports` offers, in the
/// tiling a surface's planes take there ([`InPlaceTiling`]). Vulkan offers every colour image of one
/// tiling and handle the same types, and every depth or stencil image of one format (its memory
/// requirements' guarantees), so one image of each answers for all; it is made, read and destroyed,
/// never bound. A buffer needs no question: both types are ones the pool's buffer takes
/// ([`choose`]). `None`, which leaves Private storage its type, where the device shares no such
/// image, as what a driver keeps from other devices, compression for one, is then unknown; and
/// where it fails to make an image it answered it makes.
///
/// # Safety
///
/// `physical` is `instance`'s, of Vulkan 1.3, `device` was made from it, and `exports` is the
/// device's.
pub(crate) unsafe fn image_types(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    device: &ash::Device,
    exports: &Exports,
) -> Option<Vec<u32>> {
    let color = vk::Format::R8G8B8A8_UNORM;
    let (optimal, linear) = (vk::ImageTiling::OPTIMAL, vk::ImageTiling::LINEAR);
    let depth_stencil = [
        vk::Format::D16_UNORM,
        vk::Format::D32_SFLOAT,
        vk::Format::S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
    ];
    let own = [(color, optimal), (color, linear)]
        .into_iter()
        .chain(depth_stencil.map(|format| (format, optimal)))
        .map(|(format, tiling)| (format, tiling, None));
    let shared = (ExportHandle::ALL.into_iter())
        .filter(|&handle| exports.offers(handle))
        .map(|handle| (color, InPlaceTiling::of(handle).vk(), Some(handle.vk())))
        .filter(|&(_, tiling, _)| {
            exports.modifiers || tiling != vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT
        });
    let mut kinds = Vec::new();
    let mut asked = false;
    for (format, tiling, handle) in own.chain(shared) {
        let query = ImageQuery {
            format,
            ty: vk::ImageType::TYPE_2D,
            tiling,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC,
            flags: vk::ImageCreateFlags::empty(),
            view_formats: Vec::new(),
        };
        let shares = handle.map(|handle| (handle, MOD_LINEAR));
        let Ok((memory, _)) = query.answer(instance, physical, shares) else {
            continue;
        };
        let exportable = vk::ExternalMemoryFeatureFlags::EXPORTABLE;
        if handle.is_some() && !memory.external_memory_features.contains(exportable) {
            continue;
        }
        let mut external =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(handle.unwrap_or_default());
        let mut modifiers = vk::ImageDrmFormatModifierListCreateInfoEXT::default()
            .drm_format_modifiers(&[MOD_LINEAR]);
        let mut info = vk::ImageCreateInfo::default()
            .image_type(query.ty)
            .format(format)
            .extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(tiling)
            .usage(query.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if handle.is_some() {
            info = info.push_next(&mut external);
        }
        if tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT {
            info = info.push_next(&mut modifiers);
        }
        // SAFETY: the device makes such an image, as it answered, its extensions enabled; it is
        // destroyed once read, never bound.
        let needs = unsafe {
            let image = device.create_image(&info, None).ok()?;
            let needs = device.get_image_memory_requirements(image);
            device.destroy_image(image, None);
            needs
        };
        kinds.push(needs.memory_type_bits);
        asked |= handle.is_some();
    }
    asked.then_some(kinds)
}

/// For each of [`MemoryTypes`], the first memory type with its flags whose bit is set in `usable`,
/// Shared storage's the first of them that is host-coherent too where one is, or a
/// [`Missing::MemoryType`] for each that has none.
pub(crate) fn choose(
    memory: &vk::PhysicalDeviceMemoryProperties,
    usable: u32,
) -> Result<MemoryTypes, Vec<Missing>> {
    let first = |flags: vk::MemoryPropertyFlags| {
        (0u32..)
            .zip(memory.memory_types_as_slice())
            .find(|(index, kind)| usable & (1 << index) != 0 && kind.property_flags.contains(flags))
            .map(|(index, _)| index)
    };
    match (
        first(PRIVATE_MEMORY),
        first(SHARED_MEMORY | vk::MemoryPropertyFlags::HOST_COHERENT).or(first(SHARED_MEMORY)),
        first(RING_MEMORY),
    ) {
        (Some(private), Some(shared), Some(ring)) => Ok(MemoryTypes {
            private,
            shared,
            ring,
        }),
        // Vulkan guarantees the device-local type, so only a device that breaks that rule is
        // refused for it.
        (private, shared, ring) => Err([
            (private, PRIVATE_MEMORY),
            (shared, SHARED_MEMORY),
            (ring, RING_MEMORY),
        ]
        .into_iter()
        .filter(|(index, _)| index.is_none())
        .map(|(_, flags)| Missing::MemoryType {
            flags: flag_names(flags),
            offered: offered(memory, usable),
        })
        .collect()),
    }
}

/// The memory types of `memory` whose bit is set in `usable`, as [`Missing::MemoryType`]'s
/// `offered` gives them.
fn offered(memory: &vk::PhysicalDeviceMemoryProperties, usable: u32) -> String {
    let types: Vec<String> = (0u32..)
        .zip(memory.memory_types_as_slice())
        .filter(|(index, _)| usable & (1 << index) != 0)
        .map(|(index, kind)| match kind.property_flags.is_empty() {
            true => format!("type {index} with no flags"),
            false => format!("type {index} with {}", flag_names(kind.property_flags)),
        })
        .collect();
    match types.is_empty() {
        true => "no type".to_owned(),
        false => types.join(", "),
    }
}

/// The Vulkan names of `flags`, joined by ` | `, and the bits Vulkan does not name after them as
/// one hexadecimal value.
pub(crate) fn flag_names(flags: vk::MemoryPropertyFlags) -> String {
    let named = (MEMORY_FLAG_NAMES.iter()).fold(0, |named, (flag, _)| named | flag.as_raw());
    let unnamed = flags.as_raw() & !named;
    MEMORY_FLAG_NAMES
        .iter()
        .filter(|(flag, _)| flags.contains(*flag))
        .map(|(_, name)| (*name).to_owned())
        .chain((unnamed != 0).then(|| format!("{unnamed:#x}")))
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Whether `maxPerStageUpdateAfterBindResources` holds the compute stage's descriptors with set 0's
/// kernel storage buffers (`crate::arrays::buffer_bindings`): set 1's arrays (a uniform texel
/// buffer counting as a sampled image, a storage one as a storage image), and
/// `bindings` of set 0. It is the one limit of that layout the translator's queries
/// (`DeviceProfile::binds_kernel_buffers`, `DeviceProfile::binds_constant_buffers`) cannot count,
/// as set 1 is the runtime's: [`PIPELINE_ROBUSTNESS`] is enabled only where it holds for
/// [`KERNEL_BUFFER_BINDINGS`], and [`Capabilities::constant_views`] answers it for twice that.
fn kernel_buffers_fit(device: &Queried, bindings: u32) -> bool {
    let storage = 2 * TEXTURES + LEVEL_ELEMENTS;
    device.vulkan12.max_per_stage_update_after_bind_resources >= SAMPLED_IMAGES + storage + bindings
}

/// Optional [`FETCH_ELEMENTS`] tail past `2 * TEXTURES` in set 1 when all four update-after-bind
/// descriptor limits fit it beside set 1's base arrays, set 2 (`second_planes`), and either the
/// fragment stage's colour attachments plus set 3's `inputs` input attachments or set 0 kernel
/// buffers (`buffers`).
pub(crate) fn fetch_elements(
    vulkan12: &vk::PhysicalDeviceVulkan12Properties,
    max_color_attachments: u32,
    second_planes: bool,
    buffers: u32,
    inputs: u32,
) -> u32 {
    let sampled = SAMPLED_IMAGES + u32::from(second_planes) * PLANE_ELEMENTS + FETCH_ELEMENTS;
    let arrays = sampled + 2 * TEXTURES + LEVEL_ELEMENTS;
    let fragment = max_color_attachments.saturating_add(inputs);
    let extra = fragment.max(buffers);
    let fits = vulkan12.max_per_stage_descriptor_update_after_bind_sampled_images >= sampled
        && vulkan12.max_descriptor_set_update_after_bind_sampled_images >= sampled
        && vulkan12.max_per_stage_update_after_bind_resources >= arrays.saturating_add(extra)
        && vulkan12.max_update_after_bind_descriptors_in_all_pools >= arrays + SAMPLER_DESCRIPTORS;
    u32::from(fits) * FETCH_ELEMENTS
}

/// Each limit the floor sets: its Vulkan name, the device's value, and the least value the runtime
/// uses.
pub(crate) fn limits(device: &Queried) -> [(&'static str, u32, u32); 17] {
    let limits = &device.properties.limits;
    let descriptors = &device.vulkan12;
    // A uniform texel buffer counts as a sampled image, and a storage one as a storage image; the
    // storage-texture array holds its level elements past its textures.
    let storage = 2 * TEXTURES + LEVEL_ELEMENTS;
    [
        (
            "maxPerStageDescriptorUpdateAfterBindSampledImages",
            descriptors.max_per_stage_descriptor_update_after_bind_sampled_images,
            SAMPLED_IMAGES,
        ),
        (
            "maxDescriptorSetUpdateAfterBindSampledImages",
            descriptors.max_descriptor_set_update_after_bind_sampled_images,
            SAMPLED_IMAGES,
        ),
        (
            "maxPerStageDescriptorUpdateAfterBindStorageImages",
            descriptors.max_per_stage_descriptor_update_after_bind_storage_images,
            storage,
        ),
        (
            "maxDescriptorSetUpdateAfterBindStorageImages",
            descriptors.max_descriptor_set_update_after_bind_storage_images,
            storage,
        ),
        (
            "maxPerStageDescriptorUpdateAfterBindSamplers",
            descriptors.max_per_stage_descriptor_update_after_bind_samplers,
            SAMPLER_DESCRIPTORS,
        ),
        (
            "maxDescriptorSetUpdateAfterBindSamplers",
            descriptors.max_descriptor_set_update_after_bind_samplers,
            SAMPLER_DESCRIPTORS,
        ),
        (
            "maxSamplerAllocationCount",
            limits.max_sampler_allocation_count,
            SAMPLERS,
        ),
        // Samplers do not count against it; a fragment stage's colour attachments do.
        (
            "maxPerStageUpdateAfterBindResources",
            descriptors.max_per_stage_update_after_bind_resources,
            SAMPLED_IMAGES + storage + limits.max_color_attachments,
        ),
        (
            "maxUpdateAfterBindDescriptorsInAllPools",
            descriptors.max_update_after_bind_descriptors_in_all_pools,
            SAMPLED_IMAGES + storage + SAMPLER_DESCRIPTORS,
        ),
        (
            "maxComputeWorkGroupInvocations",
            limits.max_compute_work_group_invocations,
            WORKGROUP_INVOCATIONS,
        ),
        (
            "maxComputeWorkGroupSize[0]",
            limits.max_compute_work_group_size[0],
            WORKGROUP_SIZE[0],
        ),
        (
            "maxComputeWorkGroupSize[1]",
            limits.max_compute_work_group_size[1],
            WORKGROUP_SIZE[1],
        ),
        (
            "maxComputeWorkGroupSize[2]",
            limits.max_compute_work_group_size[2],
            WORKGROUP_SIZE[2],
        ),
        (
            "timestampComputeAndGraphics",
            limits.timestamp_compute_and_graphics,
            vk::TRUE,
        ),
        // Metal's sample positions of 1, 2, 4 and 8 samples are Vulkan's standard locations.
        (
            "standardSampleLocations",
            limits.standard_sample_locations,
            vk::TRUE,
        ),
        // Every slot of a render pass descriptor (`MTLRenderPassDescriptor.colorAttachments`),
        // so a pass of any slots draws.
        (
            "maxColorAttachments",
            limits.max_color_attachments,
            crate::pass::MAX_COLOR_ATTACHMENTS as u32,
        ),
        // A fragment function's output to each of them (Metal's `[[color(0)]]` to `[[color(7)]]`),
        // so a pipeline drawing to every slot links.
        (
            "maxFragmentOutputAttachments",
            limits.max_fragment_output_attachments,
            crate::pass::MAX_COLOR_ATTACHMENTS as u32,
        ),
    ]
}

/// A member's Vulkan name from ash's spelling: `buffer_device_address` is `bufferDeviceAddress`.
pub(crate) fn vulkan_name(member: &str) -> String {
    let mut name = String::with_capacity(member.len());
    let mut upper = false;
    for c in member.chars() {
        if c == '_' {
            upper = true;
        } else if upper {
            name.push(c.to_ascii_uppercase());
            upper = false;
        } else {
            name.push(c);
        }
    }
    name
}

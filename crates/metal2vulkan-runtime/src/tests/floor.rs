//! The floor's check: each missing item is named, the optional features decide
//! `Capabilities`, memory types are chosen by flags and by what buffers can use, the README states
//! what the code checks, and, under a device cfg, every device the loader lists is above the floor
//! and, through a memory view that leaves it no host-cached, host-coherent type, opens where the
//! floor's choice over the view finds its types and is refused with that choice's refusal where not.

use crate::floor::{
    choose, decide, flag_names, limits, vulkan_name, BelowFloor, DriverBug, Features,
    IndirectCommandForm, IndirectCommandLimits, MemoryTypes, Missing, Queried, ALPHA_TO_ONE,
    ATTACHMENT_READS, ATTACHMENT_READ_EXTENSIONS, BARYCENTRICS, BARYCENTRIC_EXTENSIONS,
    BORDER_SWIZZLE, BORDER_SWIZZLE_EXTENSIONS, CALIBRATED_TIMESTAMP_EXTENSIONS, DEVICE_EXTENSIONS,
    EXTENDED_DYNAMIC_STATE, FAULT_REPORTS, FILL_MODES, INDIRECT_COMMANDS, INDIRECT_DRAWS,
    INSTANCE_EXTENSIONS, LINEAR_ATTACHMENTS, MEMORY_FLAG_NAMES, MIN_LOD_CLAMPS, OPTIONAL,
    OPTIONAL_EXTENSIONS, OPTIONAL_INSTANCE_EXTENSIONS, PIPELINE_ROBUSTNESS, PIXEL_INTERLOCK,
    PORTABILITY, PORTABILITY_STATED, PRIVATE_MEMORY, QUAD_CONTROL, REQUIRED, RING_MEMORY,
    SHARED_MEMORY, STEP_RATES, TILE_IMAGE_EXTENSIONS, TIMESTAMP_BITS, TIME_DOMAINS,
    UNIFIED_LAYOUTS, UNIFIED_LAYOUT_EXTENSIONS, VERSION,
};
use ash::vk;
use std::collections::BTreeSet;
use std::fs;

/// Memory with the given types, each in heap 0.
pub(super) fn memory(types: &[vk::MemoryPropertyFlags]) -> vk::PhysicalDeviceMemoryProperties {
    let mut memory = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: types.len() as u32,
        memory_heap_count: 1,
        ..Default::default()
    };
    for (slot, &flags) in memory.memory_types.iter_mut().zip(types) {
        *slot = vk::MemoryType::default().property_flags(flags);
    }
    memory
}

const DEVICE_LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;

/// A device with exactly the floor: Vulkan 1.3.0, the floor's extensions, every required feature,
/// every limit at its minimum, one queue family with graphics, compute and 36-bit timestamps, the
/// two memory types the runtime allocates from after a device-local one, and no optional feature.
pub(super) fn at_the_floor() -> Queried {
    let mut features = Features::default();
    features.vulkan12.buffer_device_address = vk::TRUE;
    features.core.shader_int64 = vk::TRUE;
    features.vulkan12.runtime_descriptor_array = vk::TRUE;
    features.vulkan12.descriptor_binding_partially_bound = vk::TRUE;
    features
        .vulkan12
        .descriptor_binding_update_unused_while_pending = vk::TRUE;
    features
        .vulkan12
        .descriptor_binding_sampled_image_update_after_bind = vk::TRUE;
    features
        .vulkan12
        .descriptor_binding_storage_image_update_after_bind = vk::TRUE;
    features.core.shader_sampled_image_array_dynamic_indexing = vk::TRUE;
    features.core.shader_storage_image_array_dynamic_indexing = vk::TRUE;
    features
        .vulkan12
        .shader_sampled_image_array_non_uniform_indexing = vk::TRUE;
    features
        .vulkan12
        .shader_storage_image_array_non_uniform_indexing = vk::TRUE;
    features
        .vulkan12
        .descriptor_binding_uniform_texel_buffer_update_after_bind = vk::TRUE;
    features
        .vulkan12
        .descriptor_binding_storage_texel_buffer_update_after_bind = vk::TRUE;
    features
        .vulkan12
        .shader_uniform_texel_buffer_array_dynamic_indexing = vk::TRUE;
    features
        .vulkan12
        .shader_storage_texel_buffer_array_dynamic_indexing = vk::TRUE;
    features
        .vulkan12
        .shader_uniform_texel_buffer_array_non_uniform_indexing = vk::TRUE;
    features
        .vulkan12
        .shader_storage_texel_buffer_array_non_uniform_indexing = vk::TRUE;
    features.core.shader_storage_image_write_without_format = vk::TRUE;
    features.core.sampler_anisotropy = vk::TRUE;
    features.core.shader_storage_image_extended_formats = vk::TRUE;
    features.vulkan12.sampler_mirror_clamp_to_edge = vk::TRUE;
    features.core.shader_image_gather_extended = vk::TRUE;
    features.core.logic_op = vk::TRUE;
    features.core.full_draw_index_uint32 = vk::TRUE;
    features.core.image_cube_array = vk::TRUE;
    features.core.depth_bias_clamp = vk::TRUE;
    features.core.draw_indirect_first_instance = vk::TRUE;
    features.core.depth_clamp = vk::TRUE;
    features.core.shader_clip_distance = vk::TRUE;
    features.core.shader_tessellation_and_geometry_point_size = vk::TRUE;
    features.core.large_points = vk::TRUE;
    features.vulkan12.shader_output_layer = vk::TRUE;
    features.core.multi_viewport = vk::TRUE;
    features.vulkan12.shader_output_viewport_index = vk::TRUE;
    features.core.shader_int16 = vk::TRUE;
    features.vulkan12.shader_int8 = vk::TRUE;
    features.vulkan11.storage_buffer16_bit_access = vk::TRUE;
    features.vulkan12.storage_buffer8_bit_access = vk::TRUE;
    features.vulkan12.scalar_block_layout = vk::TRUE;
    features.vulkan12.uniform_buffer_standard_layout = vk::TRUE;
    features.vulkan12.vulkan_memory_model = vk::TRUE;
    features.vulkan12.vulkan_memory_model_device_scope = vk::TRUE;
    features.vulkan13.subgroup_size_control = vk::TRUE;
    features.vulkan13.compute_full_subgroups = vk::TRUE;
    features.vulkan13.robust_image_access = vk::TRUE;
    features.robustness2.robust_image_access2 = vk::TRUE;
    features.core.independent_blend = vk::TRUE;
    features.core.fragment_stores_and_atomics = vk::TRUE;
    features.core.tessellation_shader = vk::TRUE;
    features.core.sample_rate_shading = vk::TRUE;
    features.core.vertex_pipeline_stores_and_atomics = vk::TRUE;
    features.core.occlusion_query_precise = vk::TRUE;
    features.vulkan11.multiview = vk::TRUE;
    features.vulkan11.shader_draw_parameters = vk::TRUE;
    features.vulkan12.shader_subgroup_extended_types = vk::TRUE;
    features.vulkan13.shader_demote_to_helper_invocation = vk::TRUE;
    features.vulkan13.shader_terminate_invocation = vk::TRUE;
    features.vulkan13.shader_zero_initialize_workgroup_memory = vk::TRUE;
    features.vulkan12.timeline_semaphore = vk::TRUE;
    features.vulkan12.host_query_reset = vk::TRUE;
    features.vulkan13.synchronization2 = vk::TRUE;
    features.vulkan13.dynamic_rendering = vk::TRUE;
    features.vulkan13.pipeline_creation_cache_control = vk::TRUE;
    features.vulkan13.maintenance4 = vk::TRUE;
    features.robustness2.null_descriptor = vk::TRUE;
    features.line_rasterization.bresenham_lines = vk::TRUE;

    Queried {
        version: vk::make_api_version(0, 1, 3, 0),
        limits: vk::PhysicalDeviceLimits::default()
            .max_sampler_allocation_count(4000)
            .max_color_attachments(8)
            .max_fragment_output_attachments(8)
            .max_push_constants_size(128)
            .max_compute_work_group_invocations(1024)
            .max_compute_work_group_size([1024, 1024, 64])
            .timestamp_compute_and_graphics(true)
            .standard_sample_locations(true),
        vulkan12: vk::PhysicalDeviceVulkan12Properties::default()
            .max_per_stage_descriptor_update_after_bind_sampled_images(3 * 65_536)
            .max_descriptor_set_update_after_bind_sampled_images(3 * 65_536)
            .max_per_stage_descriptor_update_after_bind_storage_images(3 * 65_536)
            .max_descriptor_set_update_after_bind_storage_images(3 * 65_536)
            .max_per_stage_descriptor_update_after_bind_samplers(3 * 8000)
            .max_descriptor_set_update_after_bind_samplers(3 * 8000)
            .max_per_stage_update_after_bind_resources(6 * 65_536 + 8)
            .max_update_after_bind_descriptors_in_all_pools(6 * 65_536 + 3 * 8000),
        features,
        extensions: DEVICE_EXTENSIONS
            .iter()
            .map(|&name| name.to_owned())
            .collect(),
        families: vec![vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
            queue_count: 1,
            timestamp_valid_bits: 36,
            ..Default::default()
        }],
        memory: memory(&[DEVICE_LOCAL, SHARED_MEMORY, RING_MEMORY]),
        time_domains: Default::default(),
        generated_commands: crate::dgc::DgcProperties::default(),
        tile_image: vk::PhysicalDeviceShaderTileImagePropertiesEXT::default(),
        pipeline_library: vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default(),
        driver_bugs: Vec::new(),
    }
}

/// Each leaves a device that lists both extensions of generated commands short of one thing an
/// execution needs.
const SHORT: [fn(&mut Queried); 4] = [
    |device| device.features.maintenance5.maintenance5 = vk::FALSE,
    |device| device.features.generated_commands.device_generated_commands = vk::FALSE,
    |device| device.generated_commands.supported_input_modes = 0,
    |device| {
        device
            .generated_commands
            .max_indirect_commands_indirect_stride = 512
    },
];

/// A device at the floor that lists both extensions of indirect command buffers, reports both
/// features, and offers an execution of the runtime's largest command: lavapipe's limits.
fn with_indirect_commands() -> Queried {
    let mut device = at_the_floor();
    (device.extensions).extend(INDIRECT_COMMANDS.iter().map(|&name| name.to_owned()));
    device.features.generated_commands.device_generated_commands = vk::TRUE;
    device.features.maintenance5.maintenance5 = vk::TRUE;
    let offered = &mut device.generated_commands;
    offered.max_indirect_sequence_count = 1 << 20;
    offered.max_indirect_commands_token_count = 16;
    offered.max_indirect_commands_token_offset = 2047;
    offered.max_indirect_commands_indirect_stride = 2048;
    offered.supported_input_modes = crate::dgc::INPUT_MODE_VULKAN;
    offered.supported_shader_stages = crate::dgc::STAGES;
    device
}

/// Indirect command buffers come with both extensions and both features, enabled together, and
/// the device's limits, the tessellation stages among them where the device's stages hold them; a
/// device short of either feature, of the Vulkan index buffer input mode or of a command's 560
/// bytes gets neither extension and neither feature, and stays above the floor.
#[test]
fn indirect_commands_take_both_extensions_or_neither() {
    let capabilities = decide(&with_indirect_commands()).expect("above the floor");
    assert_eq!(
        capabilities.indirect_commands,
        Some(IndirectCommandForm::Generated(IndirectCommandLimits {
            sequences: 1 << 20,
            tokens: 16,
            token_offset: 2047,
            stride: 2048,
            tessellation_stages: false,
        }))
    );
    let mut tessellating = with_indirect_commands();
    tessellating.generated_commands.supported_shader_stages = crate::dgc::PATCH_STAGES;
    let limits = decide(&tessellating)
        .expect("above the floor")
        .indirect_commands;
    assert_eq!(limits.map(|l| l.limits().tessellation_stages), Some(true));
    for name in INDIRECT_COMMANDS {
        assert!(capabilities.extensions.contains(name), "{name:?} enabled");
    }
    let features = &capabilities.features;
    assert_eq!(
        (
            features.generated_commands.device_generated_commands,
            features.maintenance5.maintenance5
        ),
        (vk::TRUE, vk::TRUE)
    );
    for (at, shorten) in SHORT.into_iter().enumerate() {
        let mut device = with_indirect_commands();
        shorten(&mut device);
        let capabilities = decide(&device).expect("above the floor");
        assert_eq!(capabilities.indirect_commands, None, "short of item {at}");
        for name in INDIRECT_COMMANDS {
            assert!(
                !capabilities.extensions.contains(name),
                "{name:?} with item {at} short"
            );
        }
        let features = &capabilities.features;
        assert_eq!(
            (
                features.generated_commands.device_generated_commands,
                features.maintenance5.maintenance5
            ),
            (vk::FALSE, vk::FALSE),
            "short of item {at}"
        );
    }
}

/// A device that does not list both extensions of generated commands runs an indirect command
/// buffer's commands as multi-draws where it reports both features of them, enabled together, at
/// most `maxDrawIndirectCount` each; a device short of either enables neither and has no form. A
/// device with generated commands enables neither for them, and one that lists both extensions and
/// falls short of a feature or a limit of theirs has no form, whatever it reports. The multi-draws
/// run patches but on a driver of the row `DriverBug::IndirectPatchInstances`.
#[test]
fn indirect_commands_run_as_multi_draws_without_the_extension() {
    let decided = |device: &Queried| {
        let capabilities = decide(device).expect("above the floor");
        let enabled = (INDIRECT_DRAWS.iter())
            .filter(|feature| holds(&capabilities.features, feature))
            .count();
        (capabilities.indirect_commands, enabled)
    };
    let report = |device: &mut Queried| {
        for feature in INDIRECT_DRAWS {
            *(feature.field)(&mut device.features) = vk::TRUE;
        }
        device.limits.max_draw_indirect_count = 7;
    };
    let mut device = at_the_floor();
    report(&mut device);
    let draws = IndirectCommandForm::Draws {
        most: 7,
        tessellation_stages: true,
    };
    assert_eq!(decided(&device), (Some(draws), INDIRECT_DRAWS.len()));
    device.driver_bugs = vec![DriverBug::IndirectPatchInstances];
    let without_patches = IndirectCommandForm::Draws {
        most: 7,
        tessellation_stages: false,
    };
    assert_eq!(decided(&device).0, Some(without_patches));
    assert!(!without_patches.limits().tessellation_stages);
    for lacking in INDIRECT_DRAWS {
        let mut device = at_the_floor();
        report(&mut device);
        *(lacking.field)(&mut device.features) = vk::FALSE;
        assert_eq!(decided(&device), (None, 0), "without {}", lacking.member);
    }
    let mut device = with_indirect_commands();
    report(&mut device);
    let (form, enabled) = decided(&device);
    assert!(
        matches!(form, Some(IndirectCommandForm::Generated(_))),
        "{form:?}"
    );
    assert_eq!(enabled, 0, "the features of the form it does not take");
    for name in INDIRECT_COMMANDS {
        let mut device = with_indirect_commands();
        report(&mut device);
        (device.extensions).retain(|listed| listed.as_c_str() != *name);
        let decided = decided(&device);
        assert_eq!(
            decided,
            (Some(draws), INDIRECT_DRAWS.len()),
            "without {name:?}"
        );
    }
    for (at, shorten) in SHORT.into_iter().enumerate() {
        let mut device = with_indirect_commands();
        report(&mut device);
        shorten(&mut device);
        assert_eq!(decided(&device), (None, 0), "listed, short of item {at}");
    }
}

/// The one item `decide` names for `device`.
fn only_missing(device: &Queried) -> Missing {
    match decide(device) {
        Ok(_) => panic!("the device is above the floor"),
        Err(BelowFloor { missing }) => {
            assert_eq!(missing.len(), 1, "{missing:?}");
            missing.into_iter().next().expect("one item")
        }
    }
}

fn feature(structure: &'static str, member: &str) -> Missing {
    Missing::Feature {
        structure,
        member: member.to_string(),
    }
}

/// Whether `features` holds `feature` at `vk::TRUE`.
fn holds(features: &Features, feature: &crate::floor::Feature) -> bool {
    let mut features = *features;
    *(feature.field)(&mut features) == vk::TRUE
}

/// The instance enables the floor's extensions; an optional one or the consumer's where the loader
/// or one of the consumer's drivers lists it, once each; and direct driver loading only where the
/// consumer gives drivers, which a loader that does not offer it refuses by type.
#[test]
fn an_instance_enables_what_the_loader_or_the_drivers_offer_and_direct_loading_with_drivers_alone()
{
    use crate::instance::enabled;
    use crate::Error;
    use std::ffi::{CStr, CString};
    let (surface, metal) = (ash::khr::surface::NAME, ash::ext::metal_surface::NAME);
    let (direct, portability) = (
        ash::lunarg::direct_driver_loading::NAME,
        ash::khr::portability_enumeration::NAME,
    );
    let owned = |names: &[&CStr]| {
        names
            .iter()
            .map(|&name| name.to_owned())
            .collect::<Vec<CString>>()
    };
    let (loader, drivers) = (owned(&[direct, portability]), owned(&[surface, metal]));
    let names = |enabled: Result<Vec<CString>, Error>| enabled.expect("the extensions");
    // No driver: the consumer's extension the loader does not list is left out, and direct
    // loading too, though the loader offers it.
    assert_eq!(
        names(enabled(&loader, &[], &[metal], false)),
        owned(&[surface, portability])
    );
    // Drivers: what they list counts, each name once, direct loading among them.
    assert_eq!(
        names(enabled(&loader, &drivers, &[metal, metal, direct], true)),
        owned(&[surface, portability, metal, direct])
    );
    assert_eq!(
        names(enabled(&loader, &drivers, &[], true)),
        owned(&[surface, portability, direct])
    );
    assert!(matches!(
        enabled(&owned(&[portability]), &drivers, &[], true),
        Err(Error::NoDirectDriverLoading)
    ));
    // The loader also lists a manifest driver's extension (`headless`). Without drivers it is the
    // system's driver's, and counts; with drivers that do not list it, the exclusive mode loads no
    // driver that offers it, so it is left out, while the loader's own portability enumeration
    // still counts.
    let headless = ash::ext::headless_surface::NAME;
    let loader = owned(&[direct, portability, headless]);
    assert_eq!(
        names(enabled(&loader, &[], &[headless], false)),
        owned(&[surface, portability, headless])
    );
    assert_eq!(
        names(enabled(&loader, &drivers, &[headless], true)),
        owned(&[surface, portability, direct])
    );
}

/// The consumer's loader is the library at its path, alone: a path that holds none is refused by
/// type, with no search of the platform's standard names after it, which would find the
/// machine's loader where it has one.
#[test]
fn a_consumer_s_loader_is_its_path_alone() {
    use crate::{Error, Instance};
    let missing = std::env::temp_dir().join("m2v-no-vulkan-loader/libvulkan");
    assert!(
        !missing.exists(),
        "{}: a library at the test's path",
        missing.display()
    );
    // SAFETY: no library is at the path, so nothing loads.
    match unsafe { Instance::with_drivers(Some(&missing), &[], &[]) } {
        Err(Error::Loader(_)) => {}
        Err(error) => panic!("a path with no loader: {error}"),
        Ok(_) => panic!("an instance from a path with no loader: a standard name was searched"),
    }
}

/// The translator's description is restricted to what device creation enables: a feature or an
/// extension the device reports beyond the floor is outside the enable set, so the translator's
/// profile never relies on it, and the floor's `robustImageAccess`, `robustImageAccess2`,
/// `independentBlend`, `fragmentStoresAndAtomics` and `nullDescriptor` are in it.
/// `VK_EXT_robustness2`'s robust buffer access stays off where the device reports it.
#[test]
fn the_translator_sees_only_what_device_creation_enables() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};
    let mut device = at_the_floor();
    device.features.core.geometry_shader = vk::TRUE;
    device.features.vulkan13.robust_image_access = vk::TRUE;
    device.features.robustness2.robust_buffer_access2 = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(
        capabilities.features.robustness2.robust_image_access2,
        vk::TRUE
    );
    assert_eq!(
        capabilities.features.robustness2.robust_buffer_access2,
        vk::FALSE
    );
    let enables = shader_enables(&capabilities);
    assert!(enables.features.contains(&VkFeature::RobustImageAccess));
    assert!(enables.features.contains(&VkFeature::RobustImageAccess2));
    assert!(enables.features.contains(&VkFeature::IndependentBlend));
    assert!(enables
        .features
        .contains(&VkFeature::FragmentStoresAndAtomics));
    assert!(enables.features.contains(&VkFeature::TessellationShader));
    assert!(enables
        .features
        .contains(&VkFeature::VertexPipelineStoresAndAtomics));
    assert!(enables.features.contains(&VkFeature::Multiview));
    assert!(enables
        .features
        .contains(&VkFeature::ShaderSubgroupExtendedTypes));
    assert!(enables
        .features
        .contains(&VkFeature::ShaderDemoteToHelperInvocation));
    assert!(enables
        .features
        .contains(&VkFeature::ShaderTerminateInvocation));
    assert!(enables
        .features
        .contains(&VkFeature::ShaderZeroInitializeWorkgroupMemory));
    assert!(enables.features.contains(&VkFeature::NullDescriptor));
    // Enabled for the visibility results' occlusion queries, which no shader reads; the
    // translator's description states it, as it states every feature creation enables that the
    // translator names.
    assert_eq!(capabilities.features.core.occlusion_query_precise, vk::TRUE);
    assert!(enables.features.contains(&VkFeature::OcclusionQueryPrecise));
    assert!(!enables.features.contains(&VkFeature::GeometryShader));
    // `nullDescriptor` comes with the extension, which device creation enables.
    assert!(enables.extensions.contains(&VkExtension::ExtRobustness2));
}

#[test]
fn a_device_at_the_floor_is_above_it() {
    let mut device = at_the_floor();
    // Features beyond the floor are not enabled.
    device.features.core.geometry_shader = vk::TRUE;
    device.features.vulkan11.storage_input_output16 = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(!capabilities.float16);
    assert!(!capabilities.storage_read_without_format);
    assert!(!capabilities.buffer_int64_atomics);
    assert!(!capabilities.shared_int64_atomics);
    assert!(!capabilities.float64);
    assert!(!capabilities.maximal_reconvergence);
    assert!(!capabilities.subgroup_uniform_control_flow);
    assert!(!capabilities.texel_offset_operand);
    assert!(!capabilities.dual_source_blend);
    assert_eq!(capabilities.extensions, DEVICE_EXTENSIONS);
    assert_eq!(capabilities.queue_family, 0);
    assert_eq!(
        choose(&capabilities.memory, u32::MAX),
        Ok(MemoryTypes {
            private: 0,
            shared: 1,
            ring: 2
        })
    );
    let enabled = &capabilities.features;
    for required in REQUIRED {
        assert!(
            holds(enabled, required),
            "{} is not enabled",
            required.member
        );
    }
    for optional in (OPTIONAL.iter().chain(STEP_RATES))
        .chain(MIN_LOD_CLAMPS)
        .chain(FILL_MODES)
        .chain(ALPHA_TO_ONE)
        .chain(QUAD_CONTROL)
        .chain(PIXEL_INTERLOCK)
        .chain(BARYCENTRICS)
    {
        assert!(!holds(enabled, optional), "{} is enabled", optional.member);
    }
    assert_eq!(enabled.core.geometry_shader, vk::FALSE);
    assert_eq!(enabled.vulkan11.storage_input_output16, vk::FALSE);
    assert_eq!(enabled.vulkan12.shader_output_viewport_index, vk::TRUE);
    assert_eq!(enabled.vulkan12.shader_output_layer, vk::TRUE);
    assert_eq!(enabled.vulkan13.robust_image_access, vk::TRUE);
    assert_eq!(enabled.core.independent_blend, vk::TRUE);
    assert_eq!(enabled.core.fragment_stores_and_atomics, vk::TRUE);
    assert_eq!(enabled.core.tessellation_shader, vk::TRUE);
    assert_eq!(enabled.core.vertex_pipeline_stores_and_atomics, vk::TRUE);
    assert_eq!(enabled.core.occlusion_query_precise, vk::TRUE);
    assert_eq!(enabled.vulkan11.multiview, vk::TRUE);
    assert_eq!(enabled.vulkan11.shader_draw_parameters, vk::TRUE);
    assert_eq!(enabled.vulkan12.shader_subgroup_extended_types, vk::TRUE);
    assert_eq!(
        enabled.vulkan13.shader_demote_to_helper_invocation,
        vk::TRUE
    );
    assert_eq!(enabled.vulkan13.shader_terminate_invocation, vk::TRUE);
    assert_eq!(
        enabled.vulkan13.shader_zero_initialize_workgroup_memory,
        vk::TRUE
    );
}

#[test]
fn each_missing_feature_is_named() {
    const V11: &str = "VkPhysicalDeviceVulkan11Features";
    const V12: &str = "VkPhysicalDeviceVulkan12Features";
    const V13: &str = "VkPhysicalDeviceVulkan13Features";
    const CORE: &str = "VkPhysicalDeviceFeatures";
    const ROBUSTNESS2: &str = "VkPhysicalDeviceRobustness2FeaturesEXT";
    type Clear = fn(&mut Features);
    let cases: [(Clear, Missing); 66] = [
        (
            |f| f.vulkan12.buffer_device_address = vk::FALSE,
            feature(V12, "bufferDeviceAddress"),
        ),
        (
            |f| f.core.shader_int64 = vk::FALSE,
            feature(CORE, "shaderInt64"),
        ),
        (
            |f| f.vulkan12.runtime_descriptor_array = vk::FALSE,
            feature(V12, "runtimeDescriptorArray"),
        ),
        (
            |f| f.vulkan12.descriptor_binding_partially_bound = vk::FALSE,
            feature(V12, "descriptorBindingPartiallyBound"),
        ),
        (
            |f| f.vulkan12.descriptor_binding_update_unused_while_pending = vk::FALSE,
            feature(V12, "descriptorBindingUpdateUnusedWhilePending"),
        ),
        (
            |f| {
                f.vulkan12
                    .descriptor_binding_sampled_image_update_after_bind = vk::FALSE
            },
            feature(V12, "descriptorBindingSampledImageUpdateAfterBind"),
        ),
        (
            |f| {
                f.vulkan12
                    .descriptor_binding_storage_image_update_after_bind = vk::FALSE
            },
            feature(V12, "descriptorBindingStorageImageUpdateAfterBind"),
        ),
        (
            |f| f.core.shader_sampled_image_array_dynamic_indexing = vk::FALSE,
            feature(CORE, "shaderSampledImageArrayDynamicIndexing"),
        ),
        (
            |f| f.core.shader_storage_image_array_dynamic_indexing = vk::FALSE,
            feature(CORE, "shaderStorageImageArrayDynamicIndexing"),
        ),
        (
            |f| f.vulkan12.shader_sampled_image_array_non_uniform_indexing = vk::FALSE,
            feature(V12, "shaderSampledImageArrayNonUniformIndexing"),
        ),
        (
            |f| f.vulkan12.shader_storage_image_array_non_uniform_indexing = vk::FALSE,
            feature(V12, "shaderStorageImageArrayNonUniformIndexing"),
        ),
        (
            |f| {
                f.vulkan12
                    .descriptor_binding_uniform_texel_buffer_update_after_bind = vk::FALSE
            },
            feature(V12, "descriptorBindingUniformTexelBufferUpdateAfterBind"),
        ),
        (
            |f| {
                f.vulkan12
                    .descriptor_binding_storage_texel_buffer_update_after_bind = vk::FALSE
            },
            feature(V12, "descriptorBindingStorageTexelBufferUpdateAfterBind"),
        ),
        (
            |f| {
                f.vulkan12
                    .shader_uniform_texel_buffer_array_dynamic_indexing = vk::FALSE
            },
            feature(V12, "shaderUniformTexelBufferArrayDynamicIndexing"),
        ),
        (
            |f| {
                f.vulkan12
                    .shader_storage_texel_buffer_array_dynamic_indexing = vk::FALSE
            },
            feature(V12, "shaderStorageTexelBufferArrayDynamicIndexing"),
        ),
        (
            |f| {
                f.vulkan12
                    .shader_uniform_texel_buffer_array_non_uniform_indexing = vk::FALSE
            },
            feature(V12, "shaderUniformTexelBufferArrayNonUniformIndexing"),
        ),
        (
            |f| {
                f.vulkan12
                    .shader_storage_texel_buffer_array_non_uniform_indexing = vk::FALSE
            },
            feature(V12, "shaderStorageTexelBufferArrayNonUniformIndexing"),
        ),
        (
            |f| f.core.shader_storage_image_write_without_format = vk::FALSE,
            feature(CORE, "shaderStorageImageWriteWithoutFormat"),
        ),
        (
            |f| f.core.shader_int16 = vk::FALSE,
            feature(CORE, "shaderInt16"),
        ),
        (
            |f| f.vulkan12.shader_int8 = vk::FALSE,
            feature(V12, "shaderInt8"),
        ),
        (
            |f| f.vulkan11.storage_buffer16_bit_access = vk::FALSE,
            feature(V11, "storageBuffer16BitAccess"),
        ),
        (
            |f| f.vulkan12.storage_buffer8_bit_access = vk::FALSE,
            feature(V12, "storageBuffer8BitAccess"),
        ),
        (
            |f| f.vulkan12.scalar_block_layout = vk::FALSE,
            feature(V12, "scalarBlockLayout"),
        ),
        (
            |f| f.vulkan12.uniform_buffer_standard_layout = vk::FALSE,
            feature(V12, "uniformBufferStandardLayout"),
        ),
        (
            |f| f.vulkan12.vulkan_memory_model = vk::FALSE,
            feature(V12, "vulkanMemoryModel"),
        ),
        (
            |f| f.vulkan12.vulkan_memory_model_device_scope = vk::FALSE,
            feature(V12, "vulkanMemoryModelDeviceScope"),
        ),
        (
            |f| f.vulkan12.timeline_semaphore = vk::FALSE,
            feature(V12, "timelineSemaphore"),
        ),
        (
            |f| f.vulkan12.host_query_reset = vk::FALSE,
            feature(V12, "hostQueryReset"),
        ),
        (
            |f| f.vulkan13.subgroup_size_control = vk::FALSE,
            feature(V13, "subgroupSizeControl"),
        ),
        (
            |f| f.vulkan13.compute_full_subgroups = vk::FALSE,
            feature(V13, "computeFullSubgroups"),
        ),
        (
            |f| f.vulkan13.robust_image_access = vk::FALSE,
            feature(V13, "robustImageAccess"),
        ),
        (
            |f| f.core.independent_blend = vk::FALSE,
            feature(CORE, "independentBlend"),
        ),
        (
            |f| f.core.fragment_stores_and_atomics = vk::FALSE,
            feature(CORE, "fragmentStoresAndAtomics"),
        ),
        (
            |f| f.core.tessellation_shader = vk::FALSE,
            feature(CORE, "tessellationShader"),
        ),
        (
            |f| f.core.sample_rate_shading = vk::FALSE,
            feature(CORE, "sampleRateShading"),
        ),
        (
            |f| f.core.vertex_pipeline_stores_and_atomics = vk::FALSE,
            feature(CORE, "vertexPipelineStoresAndAtomics"),
        ),
        (
            |f| f.core.occlusion_query_precise = vk::FALSE,
            feature(CORE, "occlusionQueryPrecise"),
        ),
        (
            |f| f.vulkan11.multiview = vk::FALSE,
            feature(V11, "multiview"),
        ),
        (
            |f| f.vulkan11.shader_draw_parameters = vk::FALSE,
            feature(V11, "shaderDrawParameters"),
        ),
        (
            |f| f.vulkan12.shader_subgroup_extended_types = vk::FALSE,
            feature(V12, "shaderSubgroupExtendedTypes"),
        ),
        (
            |f| f.vulkan13.shader_demote_to_helper_invocation = vk::FALSE,
            feature(V13, "shaderDemoteToHelperInvocation"),
        ),
        (
            |f| f.vulkan13.shader_terminate_invocation = vk::FALSE,
            feature(V13, "shaderTerminateInvocation"),
        ),
        (
            |f| f.vulkan13.shader_zero_initialize_workgroup_memory = vk::FALSE,
            feature(V13, "shaderZeroInitializeWorkgroupMemory"),
        ),
        (
            |f| f.vulkan13.synchronization2 = vk::FALSE,
            feature(V13, "synchronization2"),
        ),
        (
            |f| f.vulkan13.dynamic_rendering = vk::FALSE,
            feature(V13, "dynamicRendering"),
        ),
        (
            |f| f.vulkan13.pipeline_creation_cache_control = vk::FALSE,
            feature(V13, "pipelineCreationCacheControl"),
        ),
        (
            |f| f.vulkan13.maintenance4 = vk::FALSE,
            feature(V13, "maintenance4"),
        ),
        (
            |f| f.robustness2.null_descriptor = vk::FALSE,
            feature(ROBUSTNESS2, "nullDescriptor"),
        ),
        (
            |f| f.robustness2.robust_image_access2 = vk::FALSE,
            feature(ROBUSTNESS2, "robustImageAccess2"),
        ),
        (
            |f| f.core.sampler_anisotropy = vk::FALSE,
            feature(CORE, "samplerAnisotropy"),
        ),
        (
            |f| f.core.shader_storage_image_extended_formats = vk::FALSE,
            feature(CORE, "shaderStorageImageExtendedFormats"),
        ),
        (
            |f| f.vulkan12.sampler_mirror_clamp_to_edge = vk::FALSE,
            feature(V12, "samplerMirrorClampToEdge"),
        ),
        (
            |f| f.core.shader_image_gather_extended = vk::FALSE,
            feature(CORE, "shaderImageGatherExtended"),
        ),
        (|f| f.core.logic_op = vk::FALSE, feature(CORE, "logicOp")),
        (
            |f| f.core.full_draw_index_uint32 = vk::FALSE,
            feature(CORE, "fullDrawIndexUint32"),
        ),
        (
            |f| f.core.image_cube_array = vk::FALSE,
            feature(CORE, "imageCubeArray"),
        ),
        (
            |f| f.core.depth_bias_clamp = vk::FALSE,
            feature(CORE, "depthBiasClamp"),
        ),
        (
            |f| f.core.draw_indirect_first_instance = vk::FALSE,
            feature(CORE, "drawIndirectFirstInstance"),
        ),
        (
            |f| f.core.depth_clamp = vk::FALSE,
            feature(CORE, "depthClamp"),
        ),
        (
            |f| f.core.shader_clip_distance = vk::FALSE,
            feature(CORE, "shaderClipDistance"),
        ),
        (
            |f| f.core.shader_tessellation_and_geometry_point_size = vk::FALSE,
            feature(CORE, "shaderTessellationAndGeometryPointSize"),
        ),
        (
            |f| f.vulkan12.shader_output_layer = vk::FALSE,
            feature(V12, "shaderOutputLayer"),
        ),
        (
            |f| f.core.multi_viewport = vk::FALSE,
            feature(CORE, "multiViewport"),
        ),
        (
            |f| f.vulkan12.shader_output_viewport_index = vk::FALSE,
            feature(V12, "shaderOutputViewportIndex"),
        ),
        (
            |f| f.core.large_points = vk::FALSE,
            feature(CORE, "largePoints"),
        ),
        (
            |f| f.line_rasterization.bresenham_lines = vk::FALSE,
            feature(
                "VkPhysicalDeviceLineRasterizationFeaturesEXT",
                "bresenhamLines",
            ),
        ),
    ];
    assert_eq!(
        cases.len(),
        REQUIRED.len(),
        "a required feature has no case"
    );
    for (clear, expected) in cases {
        let mut device = at_the_floor();
        clear(&mut device.features);
        assert_eq!(only_missing(&device), expected);
    }
}

#[test]
fn each_low_limit_is_named() {
    type Lower = fn(&mut Queried);
    let cases: [(Lower, &str, u32); 18] = [
        (
            |d| {
                d.vulkan12
                    .max_per_stage_descriptor_update_after_bind_sampled_images = 3 * 65_536 - 1
            },
            "maxPerStageDescriptorUpdateAfterBindSampledImages",
            3 * 65_536,
        ),
        (
            |d| {
                d.vulkan12
                    .max_descriptor_set_update_after_bind_sampled_images = 3 * 65_536 - 1
            },
            "maxDescriptorSetUpdateAfterBindSampledImages",
            3 * 65_536,
        ),
        (
            |d| {
                d.vulkan12
                    .max_per_stage_descriptor_update_after_bind_storage_images = 3 * 65_536 - 1
            },
            "maxPerStageDescriptorUpdateAfterBindStorageImages",
            3 * 65_536,
        ),
        (
            |d| {
                d.vulkan12
                    .max_descriptor_set_update_after_bind_storage_images = 3 * 65_536 - 1
            },
            "maxDescriptorSetUpdateAfterBindStorageImages",
            3 * 65_536,
        ),
        (
            |d| {
                d.vulkan12
                    .max_per_stage_descriptor_update_after_bind_samplers = 23_999
            },
            "maxPerStageDescriptorUpdateAfterBindSamplers",
            24_000,
        ),
        (
            |d| d.vulkan12.max_descriptor_set_update_after_bind_samplers = 23_999,
            "maxDescriptorSetUpdateAfterBindSamplers",
            24_000,
        ),
        (
            |d| d.limits.max_sampler_allocation_count = 3999,
            "maxSamplerAllocationCount",
            4000,
        ),
        (
            |d| d.vulkan12.max_per_stage_update_after_bind_resources = 6 * 65_536 + 7,
            "maxPerStageUpdateAfterBindResources",
            6 * 65_536 + 8,
        ),
        (
            |d| d.vulkan12.max_update_after_bind_descriptors_in_all_pools = 6 * 65_536 + 23_999,
            "maxUpdateAfterBindDescriptorsInAllPools",
            6 * 65_536 + 24_000,
        ),
        (
            |d| d.limits.max_compute_work_group_invocations = 1023,
            "maxComputeWorkGroupInvocations",
            1024,
        ),
        (
            |d| d.limits.max_compute_work_group_size[0] = 1023,
            "maxComputeWorkGroupSize[0]",
            1024,
        ),
        (
            |d| d.limits.max_compute_work_group_size[1] = 1023,
            "maxComputeWorkGroupSize[1]",
            1024,
        ),
        (
            |d| d.limits.max_compute_work_group_size[2] = 63,
            "maxComputeWorkGroupSize[2]",
            64,
        ),
        (
            |d| d.limits.timestamp_compute_and_graphics = vk::FALSE,
            "timestampComputeAndGraphics",
            1,
        ),
        (
            |d| d.limits.standard_sample_locations = vk::FALSE,
            "standardSampleLocations",
            1,
        ),
        (
            |d| d.families[0].timestamp_valid_bits = 35,
            "timestampValidBits",
            36,
        ),
        (
            |d| d.limits.max_color_attachments = 7,
            "maxColorAttachments",
            8,
        ),
        (
            |d| d.limits.max_fragment_output_attachments = 7,
            "maxFragmentOutputAttachments",
            8,
        ),
    ];
    for (lower, name, needed) in cases {
        let mut device = at_the_floor();
        lower(&mut device);
        assert_eq!(
            only_missing(&device),
            Missing::Limit {
                name,
                device: needed - 1,
                needed,
            }
        );
    }
}

#[test]
fn each_missing_extension_is_named() {
    for &extension in DEVICE_EXTENSIONS {
        let mut device = at_the_floor();
        device
            .extensions
            .retain(|name| name.as_c_str() != extension);
        assert_eq!(only_missing(&device), Missing::Extension(extension));
    }
}

#[test]
fn a_device_without_a_graphics_and_compute_family_is_named() {
    let mut device = at_the_floor();
    device.families = [vk::QueueFlags::GRAPHICS, vk::QueueFlags::COMPUTE]
        .into_iter()
        .map(|queue_flags| vk::QueueFamilyProperties {
            queue_flags,
            queue_count: 1,
            timestamp_valid_bits: 64,
            ..Default::default()
        })
        .collect();
    let missing = only_missing(&device);
    assert_eq!(missing, Missing::QueueFamily);
    assert_eq!(
        missing.to_string(),
        "a queue family with graphics and compute"
    );
}

#[test]
fn the_first_graphics_and_compute_family_is_the_queue_family() {
    let mut device = at_the_floor();
    let family = device.families[0];
    let mut transfer = family;
    transfer.queue_flags = vk::QueueFlags::TRANSFER;
    let mut compute = family;
    compute.queue_flags = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    device.families = vec![transfer, compute, family, family];
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(capabilities.queue_family, 2);
    // Only that family's timestamps count.
    device.families[2].timestamp_valid_bits = 0;
    assert_eq!(
        only_missing(&device),
        Missing::Limit {
            name: "timestampValidBits",
            device: 0,
            needed: TIMESTAMP_BITS,
        }
    );
}

/// The Vulkan names of the four flags the floor asks for: device-local, host-visible,
/// host-coherent and host-cached.
const NAMES: [&str; 4] = [
    "VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT",
    "VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT",
    "VK_MEMORY_PROPERTY_HOST_COHERENT_BIT",
    "VK_MEMORY_PROPERTY_HOST_CACHED_BIT",
];

fn memory_type(flags: &str, offered: String) -> Missing {
    Missing::MemoryType {
        flags: flags.to_string(),
        offered,
    }
}

#[test]
fn each_missing_memory_type_is_named() {
    let [local, visible, coherent, cached] = NAMES;
    let shared = format!("{visible} | {cached}");
    let ring = format!("{local} | {visible} | {coherent}");
    let host_coherent =
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut device = at_the_floor();
    // Host memory that is not cached is not Shared memory, however coherent.
    device.memory = memory(&[DEVICE_LOCAL, host_coherent, RING_MEMORY]);
    assert_eq!(
        only_missing(&device),
        memory_type(
            &shared,
            format!("type 0 with {local}, type 1 with {visible} | {coherent}, type 2 with {ring}")
        )
    );
    // Device-local host-visible memory that is not coherent is not the ring's.
    device.memory = memory(&[
        DEVICE_LOCAL,
        SHARED_MEMORY,
        DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE,
    ]);
    assert_eq!(
        only_missing(&device),
        memory_type(
            &ring,
            format!("type 0 with {local}, type 1 with {shared}, type 2 with {local} | {visible}")
        )
    );
    device.memory = memory(&[DEVICE_LOCAL]);
    let Err(below) = decide(&device) else {
        panic!("the device is above the floor");
    };
    let offered = format!("type 0 with {local}");
    assert_eq!(
        below.missing,
        [
            memory_type(&shared, offered.clone()),
            memory_type(&ring, offered)
        ]
    );
    // Vulkan guarantees a device-local type; a device without one is named for it too.
    device.memory = memory(&[SHARED_MEMORY]);
    let Err(below) = decide(&device) else {
        panic!("the device is above the floor");
    };
    let offered = format!("type 0 with {shared}");
    assert_eq!(
        below.missing,
        [
            memory_type(local, offered.clone()),
            memory_type(&ring, offered)
        ]
    );
}

/// A refusal for a missing memory type names every type the device offers buffers, so a report
/// of it says what the device has: here a device whose host-visible memory is all uncached, a
/// type with a flag Vulkan does not name and a type with no flags.
#[test]
fn a_missing_memory_type_names_the_types_the_device_offers() {
    let host_coherent = DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let unnamed = vk::MemoryPropertyFlags::from_raw(1 << 12);
    let mut device = at_the_floor();
    device.memory = memory(&[
        DEVICE_LOCAL,
        host_coherent,
        vk::MemoryPropertyFlags::empty(),
        DEVICE_LOCAL | unnamed,
    ]);
    let missing = only_missing(&device);
    assert_eq!(
        missing.to_string(),
        "a memory type with VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | \
         VK_MEMORY_PROPERTY_HOST_CACHED_BIT for buffers \
         (the device offers buffers: type 0 with VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, type 1 with \
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | \
         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, type 2 with no flags, type 3 with \
         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | 0x1000)"
    );
    // On the created device, only the types a buffer can use are named.
    let [local, visible, coherent, _] = NAMES;
    let Err(lacking) = choose(&device.memory, 0b0011) else {
        panic!("the device has every memory type");
    };
    assert_eq!(
        lacking,
        [memory_type(
            &flag_names(SHARED_MEMORY),
            format!("type 0 with {local}, type 1 with {local} | {visible} | {coherent}")
        )]
    );
    let Err(lacking) = choose(&device.memory, 0b0100) else {
        panic!("the device has every memory type");
    };
    assert_eq!(
        (lacking.len(), lacking[0].to_string()),
        (
            3,
            "a memory type with VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT for buffers (the device \
             offers buffers: type 2 with no flags)"
                .to_string()
        )
    );
    let Err(lacking) = choose(&device.memory, 1 << 4) else {
        panic!("the device has every memory type");
    };
    assert!(
        (lacking.iter()).all(|missing| matches!(
            missing,
            Missing::MemoryType { offered, .. } if offered == "no type"
        )),
        "{lacking:?}"
    );
}

#[test]
fn memory_types_are_the_first_with_their_flags_that_buffers_can_use() {
    // Device-local, host-coherent, two cached coherent, then two device-local host-visible types,
    // as an AMD device lists them.
    let host_coherent =
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let cached_coherent = SHARED_MEMORY | vk::MemoryPropertyFlags::HOST_COHERENT;
    let device = memory(&[
        DEVICE_LOCAL,
        host_coherent,
        cached_coherent,
        cached_coherent,
        RING_MEMORY,
        RING_MEMORY,
    ]);
    assert_eq!(
        choose(&device, u32::MAX),
        Ok(MemoryTypes {
            private: 0,
            shared: 2,
            ring: 4
        })
    );
    assert_eq!(
        choose(&device, !((1 << 2) | (1 << 4))),
        Ok(MemoryTypes {
            private: 0,
            shared: 3,
            ring: 5
        })
    );
    // Private memory is the first device-local type buffers can use, whatever its other flags.
    assert_eq!(
        choose(&device, !(1 | (1 << 4))),
        Ok(MemoryTypes {
            private: 5,
            shared: 2,
            ring: 5
        })
    );
    // One type with every flag serves all three, as on a CPU device.
    let all = memory(&[SHARED_MEMORY | RING_MEMORY]);
    assert_eq!(
        choose(&all, 1),
        Ok(MemoryTypes {
            private: 0,
            shared: 0,
            ring: 0
        })
    );
    // Bits past the device's types choose nothing.
    assert_eq!(
        choose(&device, !0b11_1111).map_err(|missing| missing.len()),
        Err(3)
    );
}

/// Shared storage takes the first host-visible, host-cached type a buffer can use that is
/// host-coherent too, and where none is, the first host-visible, host-cached one: one rule, of
/// which only the index differs, on the lists Mesa 26.2.4's Intel driver gives
/// (src/intel/vulkan/i915/anv_device.c, xe/anv_device.c).
#[test]
fn shared_storage_takes_a_cached_type_a_coherent_one_first() {
    let local = DEVICE_LOCAL;
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE;
    let coherent = vk::MemoryPropertyFlags::HOST_COHERENT;
    let cached = vk::MemoryPropertyFlags::HOST_CACHED;
    let cases = [
        // i915, a GPU without the shared last-level cache (Meteor Lake's): write-combined
        // coherent memory, then cached memory that is not coherent.
        (
            "i915 without LLC",
            vec![local | visible | coherent, local | visible | cached],
            (0, 1, 0),
        ),
        // Xe, the same GPU: device-local, write-combined coherent, then cached coherent.
        (
            "xe without LLC",
            vec![
                local,
                local | visible | coherent,
                local | visible | coherent | cached,
            ],
            (0, 2, 1),
        ),
        // i915 with the shared last-level cache (the lab's Iris Xe).
        (
            "i915 with LLC",
            vec![
                local,
                local | visible | coherent,
                local | visible | coherent | cached,
            ],
            (0, 2, 1),
        ),
        // Xe with the shared last-level cache.
        (
            "xe with LLC",
            vec![local, local | visible | coherent | cached],
            (0, 1, 1),
        ),
        // A discrete GPU with VRAM (i915): system memory cached and coherent, then mappable VRAM.
        (
            "i915 with VRAM",
            vec![
                local,
                visible | coherent | cached,
                local | visible | coherent,
            ],
            (0, 1, 2),
        ),
        // A cached type that is not coherent ahead of one that is: the coherent one.
        (
            "cached ahead of cached coherent",
            vec![
                local,
                visible | cached,
                visible | coherent | cached,
                local | visible | coherent,
            ],
            (0, 2, 3),
        ),
    ];
    for (name, types, (private, shared, ring)) in cases {
        let device = memory(&types);
        assert_eq!(
            choose(&device, u32::MAX),
            Ok(MemoryTypes {
                private,
                shared,
                ring
            }),
            "{name}"
        );
        // The rule as it stood (the first host-visible, host-coherent, host-cached type) chose
        // the same index wherever the device has such a type.
        let before = (0u32..)
            .zip(device.memory_types_as_slice())
            .find(|(_, kind)| kind.property_flags.contains(visible | coherent | cached))
            .map(|(index, _)| index);
        if let Some(before) = before {
            assert_eq!(before, shared, "{name}");
        }
    }
    // A buffer that cannot use the coherent cached type (type 2) takes the cached one.
    let device = memory(&[
        local,
        visible | cached,
        visible | coherent | cached,
        local | visible | coherent,
    ]);
    assert_eq!(choose(&device, 0b1011).map(|types| types.shared), Ok(1));
}

#[test]
fn memory_flags_are_named_as_vulkan_names_them() {
    let mut named = vk::MemoryPropertyFlags::empty();
    for (flag, name) in MEMORY_FLAG_NAMES {
        assert_eq!(flag_names(flag), name);
        named |= flag;
    }
    assert!(
        named.contains(PRIVATE_MEMORY | SHARED_MEMORY | RING_MEMORY),
        "a flag the floor asks for has no name"
    );
    assert_eq!(
        flag_names(RING_MEMORY),
        "VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | \
         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT"
    );
    // Every flag Vulkan defines has its name; bits past them are one hexadecimal value.
    assert_eq!(named.as_raw(), 0x1ff);
    assert_eq!(
        flag_names(vk::MemoryPropertyFlags::from_raw(0x2 | 0x40 | 0x600)),
        "VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | 0x600"
    );
}

#[test]
fn a_device_below_vulkan_1_3_is_named_by_its_version() {
    let mut device = at_the_floor();
    device.version = vk::make_api_version(0, 1, 2, 198);
    device.features = Features::default();
    let missing = only_missing(&device);
    assert_eq!(
        missing,
        Missing::Version(vk::make_api_version(0, 1, 2, 198))
    );
    assert_eq!(missing.to_string(), "Vulkan 1.2.198, below 1.3");
}

#[test]
fn every_missing_item_is_named_at_once() {
    let mut device = at_the_floor();
    device.extensions.clear();
    device.features.vulkan13.dynamic_rendering = vk::FALSE;
    device.features.core.shader_int64 = vk::FALSE;
    device.limits.max_color_attachments = 4;
    device.families[0].queue_flags = vk::QueueFlags::COMPUTE;
    device.memory = memory(&[DEVICE_LOCAL, SHARED_MEMORY]);
    let Err(below) = decide(&device) else {
        panic!("the device is above the floor");
    };
    assert_eq!(
        below.missing,
        [
            Missing::Extension(ash::khr::swapchain::NAME),
            Missing::Extension(ash::ext::robustness2::NAME),
            Missing::Extension(ash::ext::line_rasterization::NAME),
            feature("VkPhysicalDeviceFeatures", "shaderInt64"),
            feature("VkPhysicalDeviceVulkan13Features", "dynamicRendering"),
            Missing::Limit {
                name: "maxColorAttachments",
                device: 4,
                needed: 8,
            },
            Missing::QueueFamily,
            Missing::MemoryType {
                flags: flag_names(RING_MEMORY),
                offered: format!(
                    "type 0 with {}, type 1 with {}",
                    flag_names(DEVICE_LOCAL),
                    flag_names(SHARED_MEMORY)
                ),
            },
        ]
    );
    assert_eq!(
        below.to_string(),
        "the device is below the runtime's floor: it lacks VK_KHR_swapchain; \
         VK_EXT_robustness2; VK_EXT_line_rasterization; VkPhysicalDeviceFeatures.shaderInt64; VkPhysicalDeviceVulkan13Features.dynamicRendering; \
         maxColorAttachments 4, below 8; a queue family with graphics and compute; a memory \
         type with VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | \
         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT for buffers (the device offers buffers: type 0 \
         with VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, type 1 with \
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)"
    );
}

/// An optional extension is enabled where the device lists it, after the floor's; the portability
/// subset with the portability features the floor asks of a device that lists it.
#[test]
fn an_optional_extension_is_enabled_where_listed() {
    for &extension in OPTIONAL_EXTENSIONS {
        let mut device = at_the_floor();
        device.extensions.push(extension.to_owned());
        if extension == ash::khr::portability_subset::NAME {
            for feature in PORTABILITY {
                *(feature.field)(&mut device.features) = vk::TRUE;
            }
        }
        let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
        let mut expected = DEVICE_EXTENSIONS.to_vec();
        expected.push(extension);
        assert_eq!(capabilities.extensions, expected);
    }
}

/// A device that lists the portability subset is asked for the floor's portability features, each
/// missing one named, and is given those and the others of [`PORTABILITY_STATED`] it states, but no
/// other portability feature it reports; a device that does not list it is not asked.
#[test]
fn a_device_that_lists_the_portability_subset_is_asked_for_its_features() {
    const PORTABILITY_FEATURES: &str = "VkPhysicalDevicePortabilitySubsetFeaturesKHR";
    let subset = ash::khr::portability_subset::NAME;
    let unlisted = decide(&at_the_floor()).unwrap_or_else(|below| panic!("{below}"));
    assert!(!unlisted.extensions.contains(&subset));
    assert!(PORTABILITY
        .iter()
        .all(|feature| !holds(&unlisted.features, feature)));

    let mut device = at_the_floor();
    device.extensions.push(subset.to_owned());
    let below = decide(&device).expect_err("below the floor");
    assert_eq!(
        below.missing,
        [
            feature(PORTABILITY_FEATURES, "imageViewFormatSwizzle"),
            feature(PORTABILITY_FEATURES, "mutableComparisonSamplers"),
            feature(PORTABILITY_FEATURES, "multisampleArrayImage"),
            feature(PORTABILITY_FEATURES, "imageView2DOn3DImage"),
        ]
    );

    let mut device = at_the_floor();
    device.extensions.push(subset.to_owned());
    // Every member the device reports: the floor's and the stated ones are enabled, `events`
    // (no table's) is not.
    let reported = &mut device.features.portability;
    reported.constant_alpha_color_blend_factors = vk::TRUE;
    reported.events = vk::TRUE;
    reported.image_view_format_swizzle = vk::TRUE;
    reported.mutable_comparison_samplers = vk::TRUE;
    reported.multisample_array_image = vk::TRUE;
    reported.image_view2_d_on3_d_image = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(capabilities.extensions.contains(&subset));
    let enabled = capabilities.features.portability;
    assert_eq!(
        (
            enabled.image_view_format_swizzle,
            enabled.mutable_comparison_samplers,
            enabled.multisample_array_image,
            enabled.image_view2_d_on3_d_image,
            enabled.constant_alpha_color_blend_factors,
            enabled.events,
        ),
        (vk::TRUE, vk::TRUE, vk::TRUE, vk::TRUE, vk::TRUE, vk::FALSE)
    );
}

/// The translator is told what device creation enables of the portability subset: the extension,
/// which its description of a device that lists it must enable, the portability features the floor
/// asks for, and the others the translator names that the device states, but none it does not
/// state. A device that does not list it gives neither.
#[test]
fn the_translator_sees_the_portability_subset_device_creation_enables() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};
    let mut device = at_the_floor();
    device
        .extensions
        .push(ash::khr::portability_subset::NAME.to_owned());
    for feature in PORTABILITY {
        *(feature.field)(&mut device.features) = vk::TRUE;
    }
    device
        .features
        .portability
        .constant_alpha_color_blend_factors = vk::TRUE;
    let enables = shader_enables(&decide(&device).unwrap_or_else(|below| panic!("{below}")));
    assert!(enables
        .extensions
        .contains(&VkExtension::KhrPortabilitySubset));
    for feature in [
        VkFeature::ImageViewFormatSwizzle,
        VkFeature::MutableComparisonSamplers,
        VkFeature::MultisampleArrayImage,
        VkFeature::ImageView2DOn3DImage,
    ] {
        assert!(enables.features.contains(&feature), "{feature:?}");
    }
    assert!(enables
        .features
        .contains(&VkFeature::ConstantAlphaColorBlendFactors));
    assert!(!enables.features.contains(&VkFeature::PointPolygons));

    let unlisted =
        shader_enables(&decide(&at_the_floor()).unwrap_or_else(|below| panic!("{below}")));
    assert!(!unlisted
        .extensions
        .contains(&VkExtension::KhrPortabilitySubset));
    assert!(!unlisted
        .features
        .contains(&VkFeature::ImageViewFormatSwizzle));
}

/// A device that lists a vertex attribute divisor extension, the KHR or only the EXT, and reports
/// the step-rate feature is given it, and the translator sees both; the zero divisor beside it is
/// not enabled, and a device that lists the extension without the feature is given the extension
/// alone.
#[test]
fn the_step_rate_feature_is_enabled_where_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};
    let divisor = ash::khr::vertex_attribute_divisor::NAME;
    let mut device = at_the_floor();
    device.extensions.push(divisor.to_owned());
    let unreported = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(unreported.extensions.contains(&divisor));
    assert!(STEP_RATES
        .iter()
        .all(|feature| !holds(&unreported.features, feature)));
    assert!(!shader_enables(&unreported)
        .features
        .contains(&VkFeature::VertexAttributeInstanceRateDivisor));

    let reported = &mut device.features.divisor;
    reported.vertex_attribute_instance_rate_divisor = vk::TRUE;
    reported.vertex_attribute_instance_rate_zero_divisor = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    let enabled = &capabilities.features.divisor;
    assert_eq!(enabled.vertex_attribute_instance_rate_divisor, vk::TRUE);
    assert_eq!(
        enabled.vertex_attribute_instance_rate_zero_divisor,
        vk::FALSE
    );
    let enables = shader_enables(&capabilities);
    assert!(enables
        .features
        .contains(&VkFeature::VertexAttributeInstanceRateDivisor));
    assert!(enables
        .extensions
        .contains(&VkExtension::KhrVertexAttributeDivisor));

    let older = ash::ext::vertex_attribute_divisor::NAME;
    let mut device = at_the_floor();
    device.extensions.push(older.to_owned());
    device
        .features
        .divisor
        .vertex_attribute_instance_rate_divisor = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(capabilities.extensions.contains(&older));
    assert!(!capabilities.extensions.contains(&divisor));
    assert_eq!(
        capabilities
            .features
            .divisor
            .vertex_attribute_instance_rate_divisor,
        vk::TRUE
    );
    let enables = shader_enables(&capabilities);
    assert!(enables
        .features
        .contains(&VkFeature::VertexAttributeInstanceRateDivisor));
    assert!(enables
        .extensions
        .contains(&VkExtension::ExtVertexAttributeDivisor));
}

/// A device that lists `VK_EXT_fragment_shader_interlock` and reports `fragmentShaderPixelInterlock`
/// is given both, and the translator sees both; one that lists the extension without the feature
/// is given the extension alone. The extension's other features stay off.
#[test]
fn the_pixel_interlock_is_enabled_where_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};
    let extension = ash::ext::fragment_shader_interlock::NAME;
    let mut device = at_the_floor();
    device.extensions.push(extension.to_owned());
    let unreported = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(unreported.extensions.contains(&extension));
    assert!(PIXEL_INTERLOCK
        .iter()
        .all(|feature| !holds(&unreported.features, feature)));
    let enables = shader_enables(&unreported);
    assert!(enables
        .extensions
        .contains(&VkExtension::ExtFragmentShaderInterlock));
    assert!(!enables
        .features
        .contains(&VkFeature::FragmentShaderPixelInterlock));

    device.features.interlock.fragment_shader_pixel_interlock = vk::TRUE;
    device.features.interlock.fragment_shader_sample_interlock = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    let interlock = &capabilities.features.interlock;
    assert_eq!(interlock.fragment_shader_pixel_interlock, vk::TRUE);
    assert_eq!(interlock.fragment_shader_sample_interlock, vk::FALSE);
    let enables = shader_enables(&capabilities);
    assert!(enables
        .features
        .contains(&VkFeature::FragmentShaderPixelInterlock));
    assert!(!enables
        .features
        .contains(&VkFeature::FragmentShaderSampleInterlock));
    assert!(enables
        .extensions
        .contains(&VkExtension::ExtFragmentShaderInterlock));
}

/// A device that reports `shaderResourceMinLod` is given it, and the translator sees it; one that
/// does not is given neither.
#[test]
fn the_min_lod_clamp_is_enabled_where_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::VkFeature;
    let mut device = at_the_floor();
    let unreported = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(unreported.features.core.shader_resource_min_lod, vk::FALSE);
    assert!(!shader_enables(&unreported)
        .features
        .contains(&VkFeature::ShaderResourceMinLod));

    device.features.core.shader_resource_min_lod = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(capabilities.features.core.shader_resource_min_lod, vk::TRUE);
    assert!(shader_enables(&capabilities)
        .features
        .contains(&VkFeature::ShaderResourceMinLod));
}

/// A device that reports `fillModeNonSolid` is given it, and the translator sees it; one that does
/// not is given neither.
#[test]
fn the_fill_mode_feature_is_enabled_where_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::VkFeature;
    let mut device = at_the_floor();
    let unreported = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(unreported.features.core.fill_mode_non_solid, vk::FALSE);
    assert!(!shader_enables(&unreported)
        .features
        .contains(&VkFeature::FillModeNonSolid));

    device.features.core.fill_mode_non_solid = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(capabilities.features.core.fill_mode_non_solid, vk::TRUE);
    assert!(shader_enables(&capabilities)
        .features
        .contains(&VkFeature::FillModeNonSolid));
}

/// A device without `alphaToOne` is above the floor, and neither it nor the translator's
/// description is given the feature, so the translator refuses `alphaToOneEnabled` there
/// (`Feature::AlphaToOne`); a device that reports it is given it, and the translator sees it.
#[test]
fn the_alpha_to_one_feature_is_enabled_where_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::VkFeature;
    let mut device = at_the_floor();
    let unreported = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(unreported.features.core.alpha_to_one, vk::FALSE);
    assert!(!shader_enables(&unreported)
        .features
        .contains(&VkFeature::AlphaToOne));

    device.features.core.alpha_to_one = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(capabilities.features.core.alpha_to_one, vk::TRUE);
    assert!(shader_enables(&capabilities)
        .features
        .contains(&VkFeature::AlphaToOne));
}

/// A device without `dualSrcBlend` is above the floor, and neither it nor the translator's
/// description is given the feature, so the translator refuses there what needs a second output
/// (`Feature::DualSourceBlending`); a device that reports it is given it, and the translator sees
/// it.
#[test]
fn dual_source_blending_is_enabled_where_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::VkFeature;
    let mut device = at_the_floor();
    for (reported, value) in [(false, vk::FALSE), (true, vk::TRUE)] {
        device.features.core.dual_src_blend = value;
        let capabilities = decide(&device).unwrap_or_else(|below| panic!("{reported}: {below}"));
        assert_eq!(capabilities.features.core.dual_src_blend, value);
        assert_eq!(
            shader_enables(&capabilities)
                .features
                .contains(&VkFeature::DualSrcBlend),
            reported
        );
    }
}

/// A device that lists `VK_KHR_shader_quad_control` and reports `shaderQuadControl` is given both,
/// and the translator sees both; one that lists the extension without the feature is given the
/// extension alone.
#[test]
fn quad_control_is_enabled_where_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};
    let extension = ash::khr::shader_quad_control::NAME;
    let mut device = at_the_floor();
    device.extensions.push(extension.to_owned());
    let unreported = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(unreported.extensions.contains(&extension));
    assert!(QUAD_CONTROL
        .iter()
        .all(|feature| !holds(&unreported.features, feature)));
    let enables = shader_enables(&unreported);
    assert!(enables
        .extensions
        .contains(&VkExtension::KhrShaderQuadControl));
    assert!(!enables.features.contains(&VkFeature::ShaderQuadControl));

    device.features.quad_control.shader_quad_control = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert_eq!(
        capabilities.features.quad_control.shader_quad_control,
        vk::TRUE
    );
    let enables = shader_enables(&capabilities);
    assert!(enables.features.contains(&VkFeature::ShaderQuadControl));
    assert!(enables
        .extensions
        .contains(&VkExtension::KhrShaderQuadControl));
}

/// A device that lists `VK_KHR_fragment_shader_barycentric` and reports
/// `fragmentShaderBarycentric` is given both, and the translator sees both; one that lists the
/// extension without the feature, or reports the feature without listing it, is given neither, so
/// the extension is named among those enabled only with its feature.
#[test]
fn barycentrics_are_enabled_where_listed_and_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};
    let extension = ash::khr::fragment_shader_barycentric::NAME;
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let enables = shader_enables(&capabilities);
        let enabled = capabilities.extensions.contains(&extension);
        let feature = BARYCENTRICS
            .iter()
            .all(|feature| holds(&capabilities.features, feature));
        assert_eq!(
            enables
                .extensions
                .contains(&VkExtension::KhrFragmentShaderBarycentric),
            enabled,
            "the translator's extension"
        );
        assert_eq!(
            enables
                .features
                .contains(&VkFeature::FragmentShaderBarycentric),
            feature,
            "the translator's feature"
        );
        (enabled, feature)
    };
    let mut device = at_the_floor();
    assert_eq!(answer(&device), (false, false), "at the floor");
    device.extensions.push(extension.to_owned());
    assert_eq!(answer(&device), (false, false), "listed, not reported");
    device.features.barycentric.fragment_shader_barycentric = vk::TRUE;
    assert_eq!(answer(&device), (true, true), "listed and reported");
    let mut device = at_the_floor();
    device.features.barycentric.fragment_shader_barycentric = vk::TRUE;
    assert_eq!(answer(&device), (false, false), "reported, not listed");
}

/// A device that lists `VK_EXT_mesh_shader` and reports `taskShader`, `meshShader` and
/// `multiDrawIndirect` is given the extension and all three, and the translator sees them; one
/// that lacks any one of the three, or reports them without listing the extension, is given none
/// of them, so the extension is named among those enabled only with its stages. `drawIndirectCount`
/// is not among them: a device without it is given the mesh stages.
#[test]
fn mesh_stages_are_enabled_where_listed_with_all_three_features() {
    use crate::floor::{shader_enables, MESH_EXTENSIONS, MESH_STAGES};
    use metal2vulkan::device::{VkExtension, VkFeature};
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let enables = shader_enables(&capabilities);
        let enabled = (MESH_EXTENSIONS.iter())
            .filter(|name| capabilities.extensions.contains(name))
            .count();
        let features = (MESH_STAGES.iter())
            .filter(|feature| holds(&capabilities.features, feature))
            .count();
        let stated = [
            VkFeature::TaskShader,
            VkFeature::MeshShader,
            VkFeature::MultiDrawIndirect,
        ]
        .iter()
        .filter(|feature| enables.features.contains(feature))
        .count();
        assert_eq!(stated, features, "features stated");
        assert_eq!(
            usize::from(enables.extensions.contains(&VkExtension::ExtMeshShader)),
            enabled,
            "extension stated"
        );
        (enabled, features)
    };
    let reported = |device: &mut Queried| {
        device.features.mesh.task_shader = vk::TRUE;
        device.features.mesh.mesh_shader = vk::TRUE;
        device.features.core.multi_draw_indirect = vk::TRUE;
    };
    let mut device = at_the_floor();
    assert_eq!(answer(&device), (0, 0), "at the floor");
    reported(&mut device);
    assert_eq!(answer(&device), (0, 0), "reported, not listed");
    device
        .extensions
        .push(ash::ext::mesh_shader::NAME.to_owned());
    assert_eq!(answer(&device), (1, 3), "listed and reported");
    device.features.vulkan12.draw_indirect_count = vk::FALSE;
    assert_eq!(answer(&device), (1, 3), "without drawIndirectCount");
    for lacking in MESH_STAGES {
        let mut device = at_the_floor();
        device
            .extensions
            .push(ash::ext::mesh_shader::NAME.to_owned());
        reported(&mut device);
        *(lacking.field)(&mut device.features) = vk::FALSE;
        assert_eq!(answer(&device), (0, 0), "without {}", lacking.member);
    }
}

/// A device that lists `VK_EXT_border_color_swizzle` and reports `borderColorSwizzleFromImage` is
/// given the extension, `VK_EXT_custom_border_color` (which it requires: Vulkan's
/// `VUID-vkCreateDevice-ppEnabledExtensionNames-01387`), and both its features; one that lists it
/// with `borderColorSwizzle` alone (as Vulkan requires of every device that lists it), or reports
/// the features without listing it, is given none. The translator's description states what is
/// enabled, and nothing else.
#[test]
fn the_border_swizzle_is_enabled_where_the_device_reports_it_from_the_image() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let enabled = (BORDER_SWIZZLE_EXTENSIONS.iter())
            .filter(|name| capabilities.extensions.contains(name))
            .count();
        let features = (BORDER_SWIZZLE.iter())
            .filter(|feature| holds(&capabilities.features, feature))
            .count();
        let enables = shader_enables(&capabilities);
        let stated = [
            VkFeature::BorderColorSwizzle,
            VkFeature::BorderColorSwizzleFromImage,
        ]
        .iter()
        .filter(|feature| enables.features.contains(feature))
        .count();
        assert_eq!(stated, features, "features stated");
        let stated = [
            VkExtension::ExtCustomBorderColor,
            VkExtension::ExtBorderColorSwizzle,
        ]
        .iter()
        .filter(|extension| enables.extensions.contains(extension))
        .count();
        assert_eq!(stated, enabled, "extensions stated");
        (enabled, features)
    };
    let listed = |device: &mut Queried| {
        (device.extensions).extend(
            BORDER_SWIZZLE_EXTENSIONS
                .iter()
                .map(|&name| name.to_owned()),
        );
        device.features.border_swizzle.border_color_swizzle = vk::TRUE;
    };
    let mut device = at_the_floor();
    assert_eq!(answer(&device), (0, 0), "at the floor");
    listed(&mut device);
    assert_eq!(answer(&device), (0, 0), "listed, without from-image");
    device
        .features
        .border_swizzle
        .border_color_swizzle_from_image = vk::TRUE;
    assert_eq!(answer(&device), (2, 2), "listed, with from-image");
    let mut device = at_the_floor();
    let reported = &mut device.features.border_swizzle;
    reported.border_color_swizzle = vk::TRUE;
    reported.border_color_swizzle_from_image = vk::TRUE;
    assert_eq!(answer(&device), (0, 0), "reported, not listed");
}

/// A device that lists `VK_NV_linear_color_attachment` is given it, and `linearColorAttachment`
/// where it reports it (Vulkan requires it of every device that lists the extension); one that
/// reports the feature without listing the extension is given neither. The translator is told of
/// neither.
#[test]
fn the_linear_attachment_is_enabled_where_listed_and_reported() {
    use crate::floor::shader_enables;
    let name = ash::nv::linear_color_attachment::NAME;
    let floor = shader_enables(&decide(&at_the_floor()).unwrap_or_else(|below| panic!("{below}")));
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        assert_eq!(
            shader_enables(&capabilities),
            floor,
            "what the translator is told"
        );
        (
            capabilities.extensions.contains(&name),
            (capabilities.features.linear_attachment).linear_color_attachment == vk::TRUE,
        )
    };
    let mut device = at_the_floor();
    assert_eq!(answer(&device), (false, false), "at the floor");
    device.features.linear_attachment.linear_color_attachment = vk::TRUE;
    assert_eq!(answer(&device), (false, false), "reported, not listed");
    device.extensions.push(name.to_owned());
    assert_eq!(answer(&device), (true, true), "listed and reported");
    device.features.linear_attachment.linear_color_attachment = vk::FALSE;
    assert_eq!(answer(&device), (true, false), "listed, not reported");
}

/// A device that lists `VK_EXT_device_fault` is given it, and `deviceFault` where it reports it
/// (Vulkan requires it of every device that lists the extension); one that reports the feature
/// without listing the extension is given neither.
#[test]
fn the_fault_report_is_enabled_where_listed_and_reported() {
    let name = ash::ext::device_fault::NAME;
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        (
            capabilities.extensions.contains(&name),
            capabilities.features.fault.device_fault == vk::TRUE,
        )
    };
    let mut device = at_the_floor();
    assert_eq!(answer(&device), (false, false), "at the floor");
    device.features.fault.device_fault = vk::TRUE;
    assert_eq!(answer(&device), (false, false), "reported, not listed");
    device.extensions.push(name.to_owned());
    assert_eq!(answer(&device), (true, true), "listed and reported");
}

/// A device that lists `VK_EXT_extended_dynamic_state` is given it, and `extendedDynamicState`
/// where it reports it, and the translator is told of each that is enabled; one that reports the
/// feature without listing the extension is given neither. RADV of Mesa 26.3.1 makes the cache of
/// the fragment epilogs that a depth or stencil output under a dynamic test enable draws through
/// only on a device that enables this feature or one of a few others.
#[test]
fn the_extended_dynamic_state_is_enabled_where_listed_and_reported() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};
    let name = ash::ext::extended_dynamic_state::NAME;
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let enables = shader_enables(&capabilities);
        (
            capabilities.extensions.contains(&name),
            (capabilities.features.extended_dynamic_state).extended_dynamic_state == vk::TRUE,
            enables
                .extensions
                .contains(&VkExtension::ExtExtendedDynamicState),
            enables.features.contains(&VkFeature::ExtendedDynamicState),
        )
    };
    let mut device = at_the_floor();
    assert_eq!(
        answer(&device),
        (false, false, false, false),
        "at the floor"
    );
    (device.features.extended_dynamic_state).extended_dynamic_state = vk::TRUE;
    assert_eq!(
        answer(&device),
        (false, false, false, false),
        "reported, not listed"
    );
    device.extensions.push(name.to_owned());
    assert_eq!(
        answer(&device),
        (true, true, true, true),
        "listed and reported"
    );
    (device.features.extended_dynamic_state).extended_dynamic_state = vk::FALSE;
    assert_eq!(
        answer(&device),
        (true, false, true, false),
        "listed, not reported"
    );
}

/// A device that lists `VK_KHR_maintenance8` and reports `maintenance8` has both enabled, and the
/// translator is told of both, so a sample at a texel offset the shader computes takes it as its
/// own `Offset` operand; a device at the floor has neither, and the translator, told of neither,
/// branches over the offset's values.
#[test]
fn a_run_time_texel_offset_is_the_sample_s_operand_where_maintenance8_is_reported() {
    use crate::floor::{shader_enables, MAINTENANCE8};
    use metal2vulkan::device::{VkExtension, VkFeature};
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let enables = shader_enables(&capabilities);
        (
            capabilities.texel_offset_operand,
            capabilities.extensions.contains(&MAINTENANCE8),
            capabilities.features.maintenance8.maintenance8 == vk::TRUE,
            enables.features.contains(&VkFeature::Maintenance8),
            enables.extensions.contains(&VkExtension::KhrMaintenance8),
        )
    };
    let mut device = at_the_floor();
    assert_eq!(answer(&device), (false, false, false, false, false));
    device.extensions.push(MAINTENANCE8.to_owned());
    device.features.maintenance8.maintenance8 = vk::TRUE;
    assert_eq!(answer(&device), (true, true, true, true, true));
}

/// Every device at the floor reads attachments, whose limits hold the sampled-texture array's
/// second elements: through the attachment feedback loop where it lists the three of
/// `VK_EXT_attachment_feedback_loop_layout`, `VK_EXT_attachment_feedback_loop_dynamic_state` and
/// `VK_KHR_dynamic_rendering_local_read` and reports their three features, which device creation
/// then enables, and through a copy of the image where it does not, enabling none of them: a
/// device with the layout alone, with the loop's two alone, or with the three extensions and two
/// features, reads through the copy.
#[test]
fn the_attachment_reads_take_the_feedback_loop_where_all_three_are_reported_and_a_copy_elsewhere() {
    let layout = |device: &mut Queried| {
        (device.extensions).push(ash::ext::attachment_feedback_loop_layout::NAME.to_owned());
        device
            .features
            .feedback_loop
            .attachment_feedback_loop_layout = vk::TRUE;
    };
    let dynamic = |device: &mut Queried| {
        (device.extensions).push(ash::ext::attachment_feedback_loop_dynamic_state::NAME.to_owned());
        device
            .features
            .feedback_loop_dynamic
            .attachment_feedback_loop_dynamic_state = vk::TRUE;
    };
    let local_read = |device: &mut Queried| {
        (device.extensions).push(ash::khr::dynamic_rendering_local_read::NAME.to_owned());
        device.features.local_read.dynamic_rendering_local_read = vk::TRUE;
    };
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let enabled = (ATTACHMENT_READ_EXTENSIONS.iter())
            .filter(|name| capabilities.extensions.contains(name))
            .count();
        let features = (ATTACHMENT_READS.iter())
            .filter(|feature| holds(&capabilities.features, feature))
            .count();
        (
            capabilities.attachment_reads,
            capabilities.feedback_loop,
            enabled,
            features,
        )
    };
    assert_eq!(ATTACHMENT_READ_EXTENSIONS.len(), 3);
    assert_eq!(ATTACHMENT_READS.len(), 3);
    let mut device = at_the_floor();
    assert_eq!(answer(&device), (true, false, 0, 0), "no loop: the copy");
    device
        .extensions
        .extend((ATTACHMENT_READ_EXTENSIONS.iter()).map(|&name| name.to_owned()));
    assert_eq!(
        answer(&device),
        (true, false, 0, 0),
        "the three extensions listed and no feature reported: the copy"
    );
    let mut device = at_the_floor();
    layout(&mut device);
    assert_eq!(
        answer(&device),
        (true, false, 0, 0),
        "the layout alone: the copy"
    );
    let mut device = at_the_floor();
    dynamic(&mut device);
    assert_eq!(
        answer(&device),
        (true, false, 0, 0),
        "the dynamic state alone: the copy"
    );
    let mut device = at_the_floor();
    local_read(&mut device);
    assert_eq!(
        answer(&device),
        (true, false, 0, 0),
        "local reads alone: the copy"
    );
    let mut device = at_the_floor();
    layout(&mut device);
    dynamic(&mut device);
    assert_eq!(
        answer(&device),
        (true, false, 0, 0),
        "the loop's two without local reads: the copy"
    );
    local_read(&mut device);
    assert_eq!(answer(&device), (true, true, 3, 3), "the three: the loop");
    device
        .features
        .feedback_loop_dynamic
        .attachment_feedback_loop_dynamic_state = vk::FALSE;
    assert_eq!(
        answer(&device),
        (true, false, 0, 0),
        "the three extensions listed, the dynamic state's feature unreported: the copy"
    );
    let mut device = at_the_floor();
    layout(&mut device);
    dynamic(&mut device);
    local_read(&mut device);
    device.features.local_read.dynamic_rendering_local_read = vk::FALSE;
    assert_eq!(
        answer(&device),
        (true, false, 0, 0),
        "the three extensions listed, local reads unreported: the copy"
    );
}

/// Graphics pipeline libraries are the form of every render content's `VkPipeline`s on a device
/// that lists both extensions, reports `graphicsPipelineLibrary` and answers fast linking and
/// independent interpolation decorations, which device creation then gives both extensions and
/// the feature, and the translator is told of none; a device that lacks any one of the five is
/// given none, and makes each `VkPipeline` whole, and so is a device that offers all five on a
/// driver of the driver-bug row `DriverBug::PipelineLibraries`, whose capabilities name the row.
#[test]
fn pipeline_libraries_take_both_extensions_the_feature_and_both_properties() {
    use crate::floor::{shader_enables, PIPELINE_LIBRARIES, PIPELINE_LIBRARY_EXTENSIONS};
    let offering = || {
        let mut device = at_the_floor();
        (device.extensions).extend(PIPELINE_LIBRARY_EXTENSIONS.iter().map(|&n| n.to_owned()));
        (device.features.graphics_pipeline_library).graphics_pipeline_library = vk::TRUE;
        let library = &mut device.pipeline_library;
        library.graphics_pipeline_library_fast_linking = vk::TRUE;
        library.graphics_pipeline_library_independent_interpolation_decoration = vk::TRUE;
        device
    };
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let enabled = (PIPELINE_LIBRARY_EXTENSIONS.iter())
            .filter(|name| capabilities.extensions.contains(name))
            .count();
        let features = (PIPELINE_LIBRARIES.iter())
            .filter(|feature| holds(&capabilities.features, feature))
            .count();
        assert_eq!(
            shader_enables(&capabilities),
            shader_enables(&decide(&at_the_floor()).expect("the floor")),
            "the translator is told of neither"
        );
        (capabilities.pipeline_libraries, enabled, features)
    };
    assert_eq!(answer(&at_the_floor()), (false, 0, 0), "at the floor");
    assert_eq!(answer(&offering()), (true, 2, 1), "everything offered");
    type Lack = fn(&mut Queried);
    let lacks: [(Lack, &str); 5] = [
        (
            |d| (d.extensions).retain(|n| n.as_c_str() != ash::khr::pipeline_library::NAME),
            "VK_KHR_pipeline_library",
        ),
        (
            |d| {
                let name = ash::ext::graphics_pipeline_library::NAME;
                (d.extensions).retain(|n| n.as_c_str() != name)
            },
            "VK_EXT_graphics_pipeline_library",
        ),
        (
            |d| (d.features.graphics_pipeline_library).graphics_pipeline_library = vk::FALSE,
            "graphicsPipelineLibrary",
        ),
        (
            |d| (d.pipeline_library).graphics_pipeline_library_fast_linking = vk::FALSE,
            "graphicsPipelineLibraryFastLinking",
        ),
        (
            |d| {
                let library = &mut d.pipeline_library;
                library.graphics_pipeline_library_independent_interpolation_decoration = vk::FALSE
            },
            "graphicsPipelineLibraryIndependentInterpolationDecoration",
        ),
    ];
    for (lack, what) in lacks {
        let mut device = offering();
        lack(&mut device);
        assert_eq!(answer(&device), (false, 0, 0), "without {what}");
    }
    let mut buggy = offering();
    buggy.driver_bugs = vec![DriverBug::PipelineLibraries];
    assert_eq!(answer(&buggy), (false, 0, 0), "on a driver of the row");
    let named = decide(&buggy).expect("the floor").driver_bugs;
    assert_eq!(named, [DriverBug::PipelineLibraries], "the row named");
    let none = decide(&offering()).expect("the floor").driver_bugs;
    assert!(none.is_empty(), "no row named: {none:?}");
}

/// A set layout the created device does not support is named by its set.
#[test]
fn a_set_layout_the_device_does_not_support_is_named() {
    assert_eq!(
        Missing::SetLayout { set: 1 }.to_string(),
        "support for descriptor set 1's layout (vkGetDescriptorSetLayoutSupport)"
    );
}

#[test]
fn the_optional_features_decide_the_capabilities() {
    type Set = fn(&mut Features);
    let cases: [(Set, &str); 9] = [
        (|f| f.vulkan12.shader_float16 = vk::TRUE, "float16"),
        (
            |f| f.core.shader_storage_image_read_without_format = vk::TRUE,
            "storage_read_without_format",
        ),
        (
            |f| f.vulkan12.shader_buffer_int64_atomics = vk::TRUE,
            "buffer_int64_atomics",
        ),
        (
            |f| f.vulkan12.shader_shared_int64_atomics = vk::TRUE,
            "shared_int64_atomics",
        ),
        (|f| f.core.shader_float64 = vk::TRUE, "float64"),
        (
            |f| f.maximal_reconvergence.shader_maximal_reconvergence = vk::TRUE,
            "maximal_reconvergence",
        ),
        (
            |f| {
                f.subgroup_uniform_control_flow
                    .shader_subgroup_uniform_control_flow = vk::TRUE
            },
            "subgroup_uniform_control_flow",
        ),
        (
            |f| f.maintenance8.maintenance8 = vk::TRUE,
            "texel_offset_operand",
        ),
        (|f| f.core.dual_src_blend = vk::TRUE, "dual_source_blend"),
    ];
    assert_eq!(
        cases.len(),
        OPTIONAL.len(),
        "an optional feature has no case"
    );
    for (index, (set, answer)) in cases.into_iter().enumerate() {
        let mut device = at_the_floor();
        set(&mut device.features);
        let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
        let answers = [
            ("float16", capabilities.float16),
            (
                "storage_read_without_format",
                capabilities.storage_read_without_format,
            ),
            ("buffer_int64_atomics", capabilities.buffer_int64_atomics),
            ("shared_int64_atomics", capabilities.shared_int64_atomics),
            ("float64", capabilities.float64),
            ("maximal_reconvergence", capabilities.maximal_reconvergence),
            (
                "subgroup_uniform_control_flow",
                capabilities.subgroup_uniform_control_flow,
            ),
            ("texel_offset_operand", capabilities.texel_offset_operand),
            ("dual_source_blend", capabilities.dual_source_blend),
        ];
        for (name, value) in answers {
            assert_eq!(
                value,
                name == answer,
                "{name} when only {answer} is offered"
            );
        }
        for (other, optional) in OPTIONAL.iter().enumerate() {
            assert_eq!(
                holds(&capabilities.features, optional),
                other == index,
                "{} enabled when only {answer} is offered",
                optional.member
            );
        }
    }
}

/// A table row's cells, each trimmed and stripped of code quotes.
fn cells(line: &str) -> Vec<String> {
    line.trim()
        .trim_matches('|')
        .split('|')
        .map(|cell| cell.trim().trim_matches('`').to_string())
        .collect()
}

/// The data rows of the section's table whose header row is `header`.
pub(super) fn table(section: &[&str], header: &[&str]) -> Vec<Vec<String>> {
    let start = section
        .iter()
        .position(|&line| line.starts_with('|') && cells(line) == header)
        .unwrap_or_else(|| panic!("the Floor section has no table headed {header:?}"));
    section[start + 2..]
        .iter()
        .take_while(|line| line.starts_with('|'))
        .map(|&line| cells(line))
        .collect()
}

#[test]
fn the_readme_states_the_floor() {
    let path = crate::tests::crate_dir().join("README.md");
    let readme = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
    let section: Vec<&str> = readme
        .lines()
        .skip_while(|line| *line != "## Floor")
        .skip(1)
        .take_while(|line| !line.starts_with("## "))
        .collect();
    assert!(!section.is_empty(), "the README has no `## Floor` section");
    let sentence = format!(
        "The runtime requires Vulkan {}.{}",
        vk::api_version_major(VERSION),
        vk::api_version_minor(VERSION)
    );
    assert!(
        section.iter().any(|line| line.contains(&sentence)),
        "the Floor section must say `{sentence}`"
    );

    let stated: BTreeSet<(String, String)> = table(&section, &["Extension", "Where", "Used for"])
        .into_iter()
        .map(|row| (row[0].clone(), row[1].clone()))
        .collect();
    let code: BTreeSet<(String, String)> = INSTANCE_EXTENSIONS
        .iter()
        .map(|name| (name, "instance"))
        .chain(
            OPTIONAL_INSTANCE_EXTENSIONS
                .iter()
                .map(|name| (name, "instance, where offered")),
        )
        .chain(DEVICE_EXTENSIONS.iter().map(|name| (name, "device")))
        .chain(CALIBRATED_TIMESTAMP_EXTENSIONS.iter().map(|name| {
            (
                name,
                "device, the first listed whose query holds both time domains",
            )
        }))
        .chain(
            OPTIONAL_EXTENSIONS
                .iter()
                .map(|name| (name, "device, where listed")),
        )
        .chain(
            ATTACHMENT_READ_EXTENSIONS
                .iter()
                .map(|name| (name, "device, with the feedback loop")),
        )
        .chain(
            BORDER_SWIZZLE_EXTENSIONS
                .iter()
                .map(|name| (name, "device, where reported from the image")),
        )
        .chain(
            BARYCENTRIC_EXTENSIONS
                .iter()
                .map(|name| (name, "device, where reported")),
        )
        .chain(
            INDIRECT_COMMANDS
                .iter()
                .map(|name| (name, "device, with indirect command buffers")),
        )
        .chain(
            crate::floor::MESH_EXTENSIONS
                .iter()
                .map(|name| (name, "device, with the mesh stages")),
        )
        .chain(crate::floor::RASTER_ORDER_EXTENSIONS.iter().map(|name| {
            (
                name,
                "device, without the feedback loop, where colour access is reported",
            )
        }))
        .chain(TILE_IMAGE_EXTENSIONS.iter().map(|name| {
            (
                name,
                "device, with the feedback loop, where listed with its colour read and coherent \
                 reads accelerated",
            )
        }))
        .chain(
            UNIFIED_LAYOUT_EXTENSIONS
                .iter()
                .map(|name| (name, "device, where listed with its feature")),
        )
        .chain(
            crate::floor::PIPELINE_LIBRARY_EXTENSIONS
                .iter()
                .map(|name| (name, "device, with pipeline libraries")),
        )
        .map(|(name, place)| (name.to_string_lossy().into_owned(), place.to_string()))
        .collect();
    let created: BTreeSet<String> = crate::floor::creation_extensions()
        .chain(CALIBRATED_TIMESTAMP_EXTENSIONS)
        .map(|name| name.to_string_lossy().into_owned())
        .collect();
    let placed: BTreeSet<String> = (code.iter())
        .filter(|(_, place)| place.starts_with("device"))
        .map(|(name, _)| name.clone())
        .collect();
    assert_eq!(
        placed, created,
        "every extension device creation may enable has its place"
    );
    assert_eq!(stated, code, "the README's extensions");

    for (header, features) in [
        (["Feature", "Structure", "Used for"], REQUIRED),
        (["Optional feature", "Structure", "Used for"], OPTIONAL),
        (
            ["Portability feature", "Structure", "Used for"],
            PORTABILITY,
        ),
        (
            ["Stated portability feature", "Structure", "Used for"],
            PORTABILITY_STATED,
        ),
        (
            ["Attachment-read feature", "Structure", "Used for"],
            ATTACHMENT_READS,
        ),
        (
            ["Rasterization-order feature", "Structure", "Used for"],
            crate::floor::RASTER_ORDER,
        ),
        (["Step-rate feature", "Structure", "Used for"], STEP_RATES),
        (["Min-LOD feature", "Structure", "Used for"], MIN_LOD_CLAMPS),
        (["Fill-mode feature", "Structure", "Used for"], FILL_MODES),
        (
            ["Alpha-to-one feature", "Structure", "Used for"],
            ALPHA_TO_ONE,
        ),
        (
            ["Quad-control feature", "Structure", "Used for"],
            QUAD_CONTROL,
        ),
        (
            ["Pixel-interlock feature", "Structure", "Used for"],
            PIXEL_INTERLOCK,
        ),
        (
            ["Barycentric feature", "Structure", "Used for"],
            BARYCENTRICS,
        ),
        (
            ["Border-swizzle feature", "Structure", "Used for"],
            BORDER_SWIZZLE,
        ),
        (
            ["Linear-attachment feature", "Structure", "Used for"],
            LINEAR_ATTACHMENTS,
        ),
        (
            ["Fault-report feature", "Structure", "Used for"],
            FAULT_REPORTS,
        ),
        (
            ["Pipeline-robustness feature", "Structure", "Used for"],
            PIPELINE_ROBUSTNESS,
        ),
        (
            ["Extended-dynamic-state feature", "Structure", "Used for"],
            EXTENDED_DYNAMIC_STATE,
        ),
        (
            ["Mesh-stage feature", "Structure", "Used for"],
            crate::floor::MESH_STAGES,
        ),
        (
            ["Indirect-draw feature", "Structure", "Used for"],
            INDIRECT_DRAWS,
        ),
        (
            ["Unified-layout feature", "Structure", "Used for"],
            UNIFIED_LAYOUTS,
        ),
        (
            ["Pipeline-library feature", "Structure", "Used for"],
            crate::floor::PIPELINE_LIBRARIES,
        ),
    ] {
        let stated: BTreeSet<(String, String)> = table(&section, &header)
            .into_iter()
            .map(|row| (row[1].clone(), row[0].clone()))
            .collect();
        let code: BTreeSet<(String, String)> = features
            .iter()
            .map(|feature| (feature.structure.to_string(), vulkan_name(feature.member)))
            .collect();
        assert_eq!(code.len(), features.len(), "a feature listed twice");
        assert_eq!(stated, code, "the README's {}s", header[0].to_lowercase());
    }

    // The per-stage resource limit's README minimum leaves out the colour attachments.
    let mut device = at_the_floor();
    device.limits.max_color_attachments = 0;
    let stated: BTreeSet<(String, u32)> = table(&section, &["Limit", "Minimum", "Used for"])
        .into_iter()
        .map(|row| {
            let minimum = row[1]
                .parse()
                .unwrap_or_else(|error| panic!("the minimum of {}: {error}", row[0]));
            (row[0].clone(), minimum)
        })
        .collect();
    let code: BTreeSet<(String, u32)> = limits(&device)
        .into_iter()
        .map(|(name, _, needed)| (name.to_string(), needed))
        .chain([("timestampValidBits".to_string(), TIMESTAMP_BITS)])
        .collect();
    assert_eq!(stated, code, "the README's limits");

    let stated: BTreeSet<String> = table(&section, &["Memory type", "Flags", "Used for"])
        .into_iter()
        .map(|row| {
            let flags: Vec<&str> = row[1]
                .split(", ")
                .map(|flag| flag.trim_matches('`'))
                .collect();
            flags.join(" | ")
        })
        .collect();
    let code: BTreeSet<String> = [PRIVATE_MEMORY, SHARED_MEMORY, RING_MEMORY]
        .into_iter()
        .map(flag_names)
        .collect();
    assert_eq!(stated, code, "the README's memory types");
}

/// The committed `runtime-floor` profile (`metal2vulkan-validation/profiles/runtime-floor.json`,
/// which the translator's and validation's tests load as the floor's device) states in its
/// `m2v_runtime_floor` block exactly what the runtime requires: the device extensions, every
/// required feature and no other, and each limit at the value the floor needs.
/// `scripts/regen-device-profiles` writes the block.
#[test]
fn the_floor_profile_states_exactly_the_floor() {
    let path = metal2vulkan_devtools::validation_dir().join("profiles/runtime-floor.json");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
    let profile: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("parsing {}: {error}", path.display()));
    let block = &profile["capabilities"]["m2v_runtime_floor"];
    assert!(
        block.is_object(),
        "{} has no m2v_runtime_floor block",
        path.display()
    );

    let stated: BTreeSet<String> = block["extensions"]
        .as_object()
        .expect("the block's extensions")
        .keys()
        .cloned()
        .collect();
    let code: BTreeSet<String> = DEVICE_EXTENSIONS
        .iter()
        .map(|name| name.to_string_lossy().into_owned())
        .collect();
    assert_eq!(stated, code, "the profile's extensions");

    let mut stated = BTreeSet::new();
    for (structure, members) in block["features"].as_object().expect("the block's features") {
        for (member, value) in members.as_object().expect("a structure's members") {
            assert_eq!(
                value,
                &serde_json::Value::Bool(true),
                "{structure}.{member}"
            );
            stated.insert((structure.clone(), member.clone()));
        }
    }
    let code: BTreeSet<(String, String)> = REQUIRED
        .iter()
        .map(|feature| (feature.structure.to_string(), vulkan_name(feature.member)))
        .collect();
    assert_eq!(stated, code, "the profile's features");

    let properties = &block["properties"];
    let mut stated = BTreeSet::new();
    for members in [
        &properties["VkPhysicalDeviceProperties"]["limits"],
        &properties["VkPhysicalDeviceVulkan12Properties"],
    ] {
        for (name, value) in members.as_object().expect("the block's limits") {
            let number = |value: &serde_json::Value| match value {
                serde_json::Value::Bool(value) => u32::from(*value),
                value => value
                    .as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .unwrap_or_else(|| panic!("{name}: {value}")),
            };
            match value.as_array() {
                Some(values) => stated.extend(
                    values
                        .iter()
                        .enumerate()
                        .map(|(at, value)| (format!("{name}[{at}]"), number(value))),
                ),
                None => {
                    stated.insert((name.clone(), number(value)));
                }
            }
        }
    }
    let code: BTreeSet<(String, u32)> = limits(&at_the_floor())
        .into_iter()
        .map(|(name, _, needed)| (name.to_string(), needed))
        .collect();
    assert_eq!(stated, code, "the profile's limits");
}

#[test]
fn vulkan_names_follow_the_registry() {
    assert_eq!(vulkan_name("buffer_device_address"), "bufferDeviceAddress");
    assert_eq!(vulkan_name("shader_int64"), "shaderInt64");
    assert_eq!(vulkan_name("synchronization2"), "synchronization2");
}

/// Every device of the cfg's kind the machine's Vulkan loader lists to the runtime's instance
/// (portability devices too, where the loader offers their listing) is above the floor: CPU devices
/// under `m2v_cpu_icd`, the others under `m2v_gpu`. Each is created with the features and
/// extensions the floor returns, and its memory types are chosen on it. The device legs pick one
/// device per run with `VK_DRIVER_FILES` and, for Mesa, `MESA_VK_DEVICE_SELECT`.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn every_device_the_loader_lists_is_above_the_floor() {
    use crate::floor::{check, memory_types, Capabilities};
    use std::ffi::c_char;

    /// Creates a device from `capabilities` as the runtime does, and chooses its memory types.
    ///
    /// # Safety
    ///
    /// `physical` is one of `instance`'s, and `capabilities` is its floor check's answer.
    unsafe fn memory_on_a_device(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        capabilities: &Capabilities,
    ) -> Result<MemoryTypes, String> {
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(capabilities.queue_family)
            .queue_priorities(&priorities)];
        let Features {
            core,
            mut vulkan11,
            mut vulkan12,
            mut vulkan13,
            mut maximal_reconvergence,
            mut subgroup_uniform_control_flow,
            mut quad_control,
            mut interlock,
            mut barycentric,
            mut robustness2,
            mut portability,
            mut feedback_loop,
            mut feedback_loop_dynamic,
            mut local_read,
            mut raster_order,
            mut divisor,
            mut border_swizzle,
            mut linear_attachment,
            mut fault,
            mut line_rasterization,
            mut generated_commands,
            mut maintenance5,
            mut maintenance8,
            mut pipeline_robustness,
            mut extended_dynamic_state,
            mut mesh,
            mut tile_image,
            mut unified_layouts,
            mut graphics_pipeline_library,
        } = capabilities.features;
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .features(core)
            .push_next(&mut vulkan11)
            .push_next(&mut vulkan12)
            .push_next(&mut vulkan13)
            .push_next(&mut robustness2)
            .push_next(&mut line_rasterization);
        let enabled = |name: &std::ffi::CStr| capabilities.extensions.contains(&name);
        if enabled(ash::khr::shader_maximal_reconvergence::NAME) {
            features = features.push_next(&mut maximal_reconvergence);
        }
        if enabled(ash::khr::shader_subgroup_uniform_control_flow::NAME) {
            features = features.push_next(&mut subgroup_uniform_control_flow);
        }
        if enabled(ash::khr::shader_quad_control::NAME) {
            features = features.push_next(&mut quad_control);
        }
        if enabled(ash::ext::fragment_shader_interlock::NAME) {
            features = features.push_next(&mut interlock);
        }
        if enabled(ash::khr::fragment_shader_barycentric::NAME) {
            features = features.push_next(&mut barycentric);
        }
        if enabled(ash::khr::portability_subset::NAME) {
            features = features.push_next(&mut portability);
        }
        if capabilities.feedback_loop {
            features = features
                .push_next(&mut feedback_loop)
                .push_next(&mut feedback_loop_dynamic)
                .push_next(&mut local_read);
        }
        if capabilities.tile_image_color_read {
            features = features.push_next(&mut tile_image);
        }
        if capabilities.unified_layouts {
            features = features.push_next(&mut unified_layouts);
        }
        if capabilities.pipeline_libraries {
            features = features.push_next(&mut graphics_pipeline_library);
        }
        if capabilities.raster_order {
            features = features.push_next(&mut raster_order);
        }
        if enabled(ash::khr::vertex_attribute_divisor::NAME)
            || enabled(ash::ext::vertex_attribute_divisor::NAME)
        {
            features = features.push_next(&mut divisor);
        }
        if enabled(ash::ext::border_color_swizzle::NAME) {
            features = features.push_next(&mut border_swizzle);
        }
        if enabled(ash::nv::linear_color_attachment::NAME) {
            features = features.push_next(&mut linear_attachment);
        }
        if enabled(ash::ext::device_fault::NAME) {
            features = features.push_next(&mut fault);
        }
        if let Some(IndirectCommandForm::Generated(_)) = capabilities.indirect_commands {
            features = features
                .push_next(&mut generated_commands)
                .push_next(&mut maintenance5);
        }
        if enabled(crate::floor::MAINTENANCE8) {
            features = features.push_next(&mut maintenance8);
        }
        if enabled(ash::ext::pipeline_robustness::NAME) {
            features = features.push_next(&mut pipeline_robustness);
        }
        if enabled(ash::ext::extended_dynamic_state::NAME) {
            features = features.push_next(&mut extended_dynamic_state);
        }
        if enabled(ash::ext::mesh_shader::NAME) {
            features = features.push_next(&mut mesh);
        }
        let extensions: Vec<*const c_char> = capabilities
            .extensions
            .iter()
            .map(|name| name.as_ptr())
            .collect();
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .push_next(&mut features);
        // SAFETY: the caller's contract; `info` and what it points to live through the call.
        let device = unsafe { instance.create_device(physical, &info, None) }
            .map_err(|error| format!("creating the device with the floor's features: {error}"))?;
        // SAFETY: `device` was created from `physical` with `capabilities.features`.
        let memory = unsafe { memory_types(&device, capabilities) };
        // SAFETY: nothing made from `device` is alive.
        unsafe { device.destroy_device(None) };
        memory.map_err(|below| below.to_string())
    }

    let runtime = crate::tests::validation::instance(&[]);
    let (entry, instance) = runtime.raw();
    // SAFETY: `instance` is live.
    let physicals = unsafe { instance.enumerate_physical_devices() }.expect("the physical devices");
    let mut checked = 0;
    let mut below = Vec::new();
    for &physical in &physicals {
        let mut driver = vk::PhysicalDeviceVulkan12Properties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // SAFETY: `physical` is one of `instance`'s, which is a Vulkan 1.3 instance.
        unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
        let cpu = properties.properties.device_type == vk::PhysicalDeviceType::CPU;
        if cpu != cfg!(m2v_cpu_icd) {
            continue;
        }
        checked += 1;
        let api = properties.properties.api_version;
        let name = properties
            .properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let info = driver
            .driver_info_as_c_str()
            .map(|info| info.to_string_lossy().into_owned())
            .unwrap_or_default();
        let version = format!(
            "Vulkan {}.{}.{}",
            vk::api_version_major(api),
            vk::api_version_minor(api),
            vk::api_version_patch(api)
        );
        // SAFETY: as above.
        let capabilities = match unsafe { check(entry, instance, physical) } {
            Ok(capabilities) => capabilities,
            Err(refusal) => {
                below.push(format!("{name} ({version}, {info}): {refusal}"));
                continue;
            }
        };
        // SAFETY: as above, and `capabilities` is `physical`'s.
        let memory = match unsafe { memory_on_a_device(instance, physical, &capabilities) } {
            Ok(memory) => memory,
            Err(refusal) => {
                below.push(format!("{name} ({version}, {info}): {refusal}"));
                continue;
            }
        };
        let flags = |index: u32| {
            capabilities.memory.memory_types_as_slice()[index as usize]
                .property_flags
                .as_raw()
        };
        println!(
            "floor: {name} ({version}, {info}) is above the floor; float16 {}, storage reads \
             without format {}, 64-bit atomics on buffers {} and threadgroup memory {}, float64 \
             {}; queue family {}; Private memory type {} (flags {:#x}), Shared memory type {} \
             (flags {:#x}), ring memory type {} (flags {:#x}); extensions enabled {:?}; \
             portability features enabled: imageViewFormatSwizzle {}, \
             mutableComparisonSamplers {}, multisampleArrayImage {}, imageView2DOn3DImage {}",
            capabilities.float16,
            capabilities.storage_read_without_format,
            capabilities.buffer_int64_atomics,
            capabilities.shared_int64_atomics,
            capabilities.float64,
            capabilities.queue_family,
            memory.private,
            flags(memory.private),
            memory.shared,
            flags(memory.shared),
            memory.ring,
            flags(memory.ring),
            capabilities.extensions,
            capabilities.features.portability.image_view_format_swizzle,
            capabilities
                .features
                .portability
                .mutable_comparison_samplers,
            capabilities.features.portability.multisample_array_image,
            capabilities.features.portability.image_view2_d_on3_d_image
        );
        println!(
            "floor: {name}: attachment reads {}, through the feedback loop {}",
            capabilities.attachment_reads, capabilities.feedback_loop
        );
        println!(
            "floor: {name}: created with VK_EXT_extended_dynamic_state {}, extendedDynamicState {}",
            (capabilities.extensions).contains(&ash::ext::extended_dynamic_state::NAME),
            (capabilities.features.extended_dynamic_state).extended_dynamic_state == vk::TRUE
        );
    }
    drop(runtime);
    assert!(checked > 0, "the loader lists no device of this cfg's kind");
    assert!(below.is_empty(), "below the floor: {below:#?}");
}

/// Every device of the cfg's kind, read through the memory view of the refused device's shape
/// (`crate::tests::command::on_device::cached_types_incoherent`), answers at its make as
/// the floor's choice over the view does, with the buffer bits a device made with no view first
/// answers (`each_device_under_the_view`). A device the choice opens has the chosen types: Shared
/// takes the first cached type, which the view left not coherent, and the device holds the
/// coherence state (`crate::coherence`). A device whose one host-visible, host-cached buffer type
/// also holds the parameter ring is left with no coherent type for the ring, so the choice refuses
/// it, and its make is refused with exactly that refusal, which names the flags each missing type
/// needs and the types the device offers a buffer, with the view's flags.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn a_device_with_no_cached_coherent_type_opens_where_the_floor_chooses_its_types() {
    use crate::tests::command::on_device::each_device_under_the_view;
    use crate::tests::labels::Label;

    each_device_under_the_view(Label::Floor, |name, _, device, memory| {
        let types = device.memory_types();
        let shared = memory.memory_types_as_slice()[types.shared as usize];
        assert!(
            !(shared.property_flags).contains(vk::MemoryPropertyFlags::HOST_COHERENT),
            "{name}: the view left Shared's type {} coherent",
            types.shared
        );
        assert!(
            device.core().coherence.is_some(),
            "{name}: the coherence state"
        );
        println!(
            "floor: {name} under the view opens: Shared memory type {} with {}, the coherence \
             state built",
            types.shared,
            flag_names(shared.property_flags)
        );
    });
}

/// Clock calibration is no item of the floor: a device that lists neither calibration extension
/// opens, and device creation enables neither.
#[test]
fn a_device_without_clock_calibration_is_above_the_floor() {
    let capabilities = decide(&at_the_floor()).expect("a device without clock calibration");
    for extension in CALIBRATED_TIMESTAMP_EXTENSIONS {
        assert!(!capabilities.extensions.contains(&extension));
    }
}

/// Device creation enables the first calibration extension the device lists whose own query
/// reports both of the floor's time domains: the KHR before the EXT; never one whose query
/// misses a domain, and never two queries' domains joined into a pair.
#[test]
fn clock_calibration_takes_the_khr_then_the_ext_whose_query_reports_both_domains() {
    let mut device = at_the_floor();
    let [khr, ext] = CALIBRATED_TIMESTAMP_EXTENSIONS;
    assert_eq!(
        [khr, ext],
        [
            ash::khr::calibrated_timestamps::NAME,
            ash::ext::calibrated_timestamps::NAME
        ]
    );
    let chosen = |device: &Queried| {
        decide(device)
            .expect("a device with or without clock calibration")
            .extensions
            .into_iter()
            .filter(|name| CALIBRATED_TIMESTAMP_EXTENSIONS.contains(name))
            .collect::<Vec<_>>()
    };
    device.extensions.extend([khr.to_owned(), ext.to_owned()]);
    // Each query reports one domain: no pair.
    device.time_domains = [vec![vk::TimeDomainKHR::DEVICE], vec![crate::HOST_DOMAIN]];
    assert!(chosen(&device).is_empty());
    // The EXT's reports both.
    device.time_domains[1] = TIME_DOMAINS.to_vec();
    assert_eq!(chosen(&device), [ext]);
    // Both report both: the KHR alone.
    device.time_domains[0] = TIME_DOMAINS.to_vec();
    assert_eq!(chosen(&device), [khr]);
    // A device that lists only the EXT takes it.
    device.extensions.retain(|name| name.as_c_str() != khr);
    assert_eq!(chosen(&device), [ext]);
    device.time_domains[1].clear();
    assert!(chosen(&device).is_empty());
}

/// Only a device using render pass objects can order input attachments. Even one reporting
/// all three aspects enables just colour, and the translator sees precisely that choice.
#[test]
fn raster_order_requires_colour_access_and_the_render_pass_path() {
    use crate::floor::shader_enables;
    use metal2vulkan::device::{VkExtension, VkFeature};

    let name = ash::ext::rasterization_order_attachment_access::NAME;
    let check = |device: &Queried, expected: bool| {
        let caps = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let selected = caps.features.raster_order;
        let enabled = shader_enables(&caps);
        assert_eq!(caps.raster_order, expected);
        assert_eq!(caps.extensions.contains(&name), expected);
        assert_eq!(
            selected.rasterization_order_color_attachment_access == vk::TRUE,
            expected
        );
        assert_eq!(
            selected.rasterization_order_depth_attachment_access,
            vk::FALSE
        );
        assert_eq!(
            selected.rasterization_order_stencil_attachment_access,
            vk::FALSE
        );
        assert_eq!(
            enabled
                .extensions
                .contains(&VkExtension::ExtRasterizationOrderAttachmentAccess),
            expected
        );
        assert_eq!(
            enabled
                .features
                .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
            expected
        );
    };
    let mut device = at_the_floor();
    check(&device, false);
    let reported = &mut device.features.raster_order;
    reported.rasterization_order_depth_attachment_access = vk::TRUE;
    reported.rasterization_order_stencil_attachment_access = vk::TRUE;
    reported.rasterization_order_color_attachment_access = vk::TRUE;
    check(&device, false);
    device.extensions.push(name.to_owned());
    device
        .features
        .raster_order
        .rasterization_order_color_attachment_access = vk::FALSE;
    check(&device, false);
    device
        .features
        .raster_order
        .rasterization_order_color_attachment_access = vk::TRUE;
    check(&device, true);
    device.extensions.extend(
        ATTACHMENT_READ_EXTENSIONS
            .iter()
            .map(|name| (*name).to_owned()),
    );
    for feature in ATTACHMENT_READS {
        *(feature.field)(&mut device.features) = vk::TRUE;
    }
    // The feedback layout and dynamic state alone still leave the render pass in use.
    device.features.local_read.dynamic_rendering_local_read = vk::FALSE;
    check(&device, true);
    device.features.local_read.dynamic_rendering_local_read = vk::TRUE;
    check(&device, false);
}

#[test]
fn shader_tile_image_color_read_requires_feedback_loop_and_coherent_acceleration() {
    let mut device = at_the_floor();
    device
        .extensions
        .extend((ATTACHMENT_READ_EXTENSIONS.iter()).map(|&name| name.to_owned()));
    for feature in ATTACHMENT_READS {
        *(feature.field)(&mut device.features) = vk::TRUE;
    }
    device
        .extensions
        .push(ash::ext::shader_tile_image::NAME.to_owned());
    device
        .features
        .tile_image
        .shader_tile_image_color_read_access = vk::TRUE;
    device
        .tile_image
        .shader_tile_image_coherent_read_accelerated = vk::TRUE;
    let caps = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(caps.tile_image_color_read);
    assert!(caps.extensions.contains(&ash::ext::shader_tile_image::NAME));

    device
        .tile_image
        .shader_tile_image_coherent_read_accelerated = vk::FALSE;
    let unaccel = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(!unaccel.tile_image_color_read);
    assert!(!unaccel
        .extensions
        .contains(&ash::ext::shader_tile_image::NAME));

    device
        .tile_image
        .shader_tile_image_coherent_read_accelerated = vk::TRUE;
    device
        .features
        .feedback_loop
        .attachment_feedback_loop_layout = vk::FALSE;
    let no_loop = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(!no_loop.tile_image_color_read);
}

/// Unified image layouts are taken, the extension and `unifiedImageLayouts` enabled, where the
/// device lists the extension and reports the feature, and neither is enabled where it lacks
/// either; `unifiedImageLayoutsVideo` is never enabled.
#[test]
fn unified_layouts_require_the_extension_and_its_feature() {
    let extension = UNIFIED_LAYOUT_EXTENSIONS[0];
    let mut device = at_the_floor();
    device.features.unified_layouts.unified_image_layouts = vk::TRUE;
    device.features.unified_layouts.unified_image_layouts_video = vk::TRUE;
    let unlisted = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(!unlisted.unified_layouts);
    assert!(!unlisted.extensions.contains(&extension));
    assert_eq!(
        unlisted.features.unified_layouts.unified_image_layouts,
        vk::FALSE
    );

    device.extensions.push(extension.to_owned());
    let caps = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(caps.unified_layouts);
    assert!(caps.extensions.contains(&extension));
    assert_eq!(
        caps.features.unified_layouts.unified_image_layouts,
        vk::TRUE
    );
    assert_eq!(
        caps.features.unified_layouts.unified_image_layouts_video,
        vk::FALSE
    );

    device.features.unified_layouts.unified_image_layouts = vk::FALSE;
    let unreported = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(!unreported.unified_layouts);
    assert!(!unreported.extensions.contains(&extension));
}

#[test]
fn fetch_elements_follows_available_descriptor_headroom() {
    use crate::floor::{
        fetch_elements, FETCH_ELEMENTS, PLANE_ELEMENTS, SAMPLER_DESCRIPTORS, TEXTURES,
    };
    use metal2vulkan::device::KERNEL_BUFFER_BINDINGS;
    use metal2vulkan::pipeline::IN_PLACE_COLORS;

    let with_limits = |sampled: u32, extra: u32| {
        let mut d = at_the_floor();
        let (v, arrays) = (&mut d.vulkan12, sampled + 3 * TEXTURES);
        v.max_per_stage_descriptor_update_after_bind_sampled_images = sampled;
        v.max_descriptor_set_update_after_bind_sampled_images = sampled;
        v.max_per_stage_update_after_bind_resources = arrays + extra;
        v.max_update_after_bind_descriptors_in_all_pools = arrays + SAMPLER_DESCRIPTORS;
        d
    };
    let colors = at_the_floor().limits.max_color_attachments;
    let base = at_the_floor();
    assert_eq!(fetch_elements(&base.vulkan12, colors, false, 0, false), 0);
    let exact_set2 = with_limits(3 * TEXTURES + PLANE_ELEMENTS, colors);
    assert_eq!(
        fetch_elements(&exact_set2.vulkan12, colors, true, 0, false),
        0
    );

    let drop_each: [fn(&mut vk::PhysicalDeviceVulkan12Properties); 4] = [
        |v| v.max_per_stage_descriptor_update_after_bind_sampled_images -= 1,
        |v| v.max_descriptor_set_update_after_bind_sampled_images -= 1,
        |v| v.max_per_stage_update_after_bind_resources -= 1,
        |v| v.max_update_after_bind_descriptors_in_all_pools -= 1,
    ];
    for (tp, sampled) in [(false, 3 * TEXTURES), (true, 3 * TEXTURES + PLANE_ELEMENTS)] {
        let fetched = sampled + FETCH_ELEMENTS;
        let fit = with_limits(fetched, colors);
        assert_eq!(
            fetch_elements(&fit.vulkan12, colors, tp, 0, false),
            FETCH_ELEMENTS
        );
        for drop_one in drop_each {
            let mut tight = with_limits(fetched, colors);
            drop_one(&mut tight.vulkan12);
            assert_eq!(fetch_elements(&tight.vulkan12, colors, tp, 0, false), 0);
        }
    }

    // Set 3 input attachments (`IN_PLACE_COLORS`) count against fragment per-stage resources.
    let mut with_inputs = with_limits(3 * TEXTURES + FETCH_ELEMENTS, colors + IN_PLACE_COLORS);
    assert_eq!(
        fetch_elements(&with_inputs.vulkan12, colors, false, 0, true),
        FETCH_ELEMENTS
    );
    with_inputs
        .vulkan12
        .max_per_stage_update_after_bind_resources -= 1;
    assert_eq!(
        fetch_elements(&with_inputs.vulkan12, colors, false, 0, true),
        0
    );
    assert_eq!(
        fetch_elements(&with_inputs.vulkan12, colors, false, 0, false),
        FETCH_ELEMENTS
    );

    let bufs = 2 * KERNEL_BUFFER_BINDINGS;
    let mut with_bufs = with_limits(3 * TEXTURES + FETCH_ELEMENTS, bufs);
    assert_eq!(
        fetch_elements(&with_bufs.vulkan12, colors, false, bufs, true),
        FETCH_ELEMENTS
    );
    with_bufs.vulkan12.max_per_stage_update_after_bind_resources -= 1;
    assert_eq!(
        fetch_elements(&with_bufs.vulkan12, colors, false, bufs, true),
        0
    );
}

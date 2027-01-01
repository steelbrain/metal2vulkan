//! The floor's check: each missing item is named, the optional features decide
//! `Capabilities`, memory types are chosen by flags and by what buffers can use, the README states
//! what the code checks, and, under a device cfg, every device the loader lists is above the floor
//! and, through a memory view that leaves it no host-cached, host-coherent type, opens where the
//! floor's choice over the view finds its types and is refused with that choice's refusal where not.

use crate::floor::{
    choose, creation_extensions, decide, flag_names, host_private, limits, uncompressed,
    vulkan_name, BelowFloor, DriverBug, Features, Group, IndirectCommandForm,
    IndirectCommandLimits, MemoryTypes, Missing, Queried, ATTACHMENT_READS,
    ATTACHMENT_READ_EXTENSIONS, BARYCENTRICS, BARYCENTRIC_EXTENSIONS, BORDER_SWIZZLE,
    BORDER_SWIZZLE_EXTENSIONS, CALIBRATED_TIMESTAMP_EXTENSIONS, COLOR_WRITES,
    COLOR_WRITE_EXTENSIONS, DEPTH_CLIP_CONTROL, DEPTH_CLIP_CONTROL_EXTENSIONS, DEVICE_EXTENSIONS,
    GROUPS, INDIRECT_COMMANDS, INDIRECT_DRAWS, INSTANCE_EXTENSIONS, LIST_RESTART,
    LIST_RESTART_EXTENSIONS, MEMORY_FLAG_NAMES, MESH_EXTENSIONS, MESH_STAGES, OPTIONAL,
    OPTIONAL_EXTENSIONS, OPTIONAL_INSTANCE_EXTENSIONS, PIPELINE_LIBRARIES,
    PIPELINE_LIBRARY_EXTENSIONS, PIPELINE_ROBUSTNESS, PORTABILITY, PORTABILITY_STATED,
    PRIVATE_MEMORY, PROVOKING_VERTEX, PROVOKING_VERTEX_EXTENSIONS, RASTER_ORDER,
    RASTER_ORDER_EXTENSIONS, REPORTED, REQUIRED, RESTART_INDEX, RESTART_INDEX_EXTENSIONS,
    RING_MEMORY, SHARED_MEMORY, TILE_IMAGE_EXTENSIONS, TIMESTAMP_BITS, TIME_DOMAINS,
    UNIFIED_LAYOUTS, UNIFIED_LAYOUT_EXTENSIONS, VERSION,
};
use ash::vk;
use std::collections::BTreeSet;
use std::ffi::CStr;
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

/// Private storage moves to the type the host can map only where nothing Vulkan answers tells the two
/// types apart but that map: each row that differs in anything else keeps the first device-local
/// type, and asks the images' types only where the memory types leave it to them.
#[test]
fn private_storage_moves_only_to_a_type_that_differs_in_the_host_map_alone() {
    use vk::MemoryPropertyFlags as Flags;
    let coherent = Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
    let (local, cached) = (Flags::DEVICE_LOCAL, coherent | Flags::HOST_CACHED);
    let plain = [local, local | coherent, local | cached];
    let host_first = [local | coherent, local | cached];
    let cached_first = [
        local | Flags::HOST_VISIBLE | Flags::HOST_CACHED,
        local | coherent,
    ];
    let cached_map = [local, local | cached];
    let all = Some(vec![0b111, 0b111, 0b111]);
    let unasked = None;
    for (row, unified, types, heaps, kinds, private) in [
        ("the map alone apart", true, &plain[..], 1, all.clone(), 1),
        (
            "the last type refused by all",
            true,
            &plain[..],
            1,
            Some(vec![0b011; 3]),
            1,
        ),
        (
            "a first type a shared image is refused",
            true,
            &plain[..],
            1,
            Some(vec![0b111, 0b110]),
            0,
        ),
        (
            "a mapped type a depth image is refused",
            true,
            &plain[..],
            1,
            Some(vec![0b111, 0b101]),
            0,
        ),
        ("no image shared to ask of", true, &plain[..], 1, None, 0),
        (
            "a mapped type that is cached too",
            true,
            &cached_map[..],
            1,
            unasked.clone(),
            0,
        ),
        (
            "a first type mapped and cached, not coherent",
            true,
            &cached_first[..],
            1,
            unasked.clone(),
            0,
        ),
        (
            "a first type the host can map",
            true,
            &host_first[..],
            1,
            unasked.clone(),
            0,
        ),
        ("two heaps", true, &plain[..], 2, unasked.clone(), 0),
        (
            "a card of one heap",
            false,
            &plain[..],
            1,
            unasked.clone(),
            0,
        ),
    ] {
        let mut memory = memory(types);
        memory.memory_heap_count = heaps;
        let types = choose(&memory, u32::MAX).expect("every type");
        assert_eq!(types.private, 0, "{row}");
        let asked = std::cell::Cell::new(false);
        let taken = host_private(&memory, types, unified, || {
            asked.set(true);
            kinds
        });
        assert_eq!(taken.private, private, "{row}");
        assert_eq!(
            (taken.shared, taken.ring),
            (types.shared, types.ring),
            "{row}"
        );
        let left = heaps == 1 && unified && memory.memory_type_count == 3;
        assert_eq!(asked.get(), left, "{row}: the images' types asked");
    }
}

/// Under the driver-bug row `AliasCompression` the blocks for buffers alone take the device-local,
/// host-visible type where it is on the Private type's heap, as on a card whose whole memory the
/// host reaches, and the Private type where it is on a small heap of its own; without the row, the
/// Private type on both.
#[test]
fn the_buffers_type_is_the_host_visible_one_of_the_private_heap_under_its_row_alone() {
    use vk::MemoryPropertyFlags as Flags;
    let ring = Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
    let cached = Flags::HOST_VISIBLE | Flags::HOST_COHERENT | Flags::HOST_CACHED;
    let mut one = memory(&[Flags::empty(), Flags::DEVICE_LOCAL, cached, cached, ring]);
    one.memory_heap_count = 2;
    for host in [0, 2, 3] {
        one.memory_types[host].heap_index = 1;
    }
    let mut small = one;
    small.memory_heap_count = 3;
    small.memory_types[4].heap_index = 2;
    for (memory, bugs, want) in [
        (one, vec![DriverBug::AliasCompression], Some(4)),
        (small, vec![DriverBug::AliasCompression], None),
        (one, vec![], None),
        (one, vec![DriverBug::CaptureReplay], None),
    ] {
        let mut device = at_the_floor();
        device.memory = memory;
        device.driver_bugs = bugs;
        let capabilities = decide(&device).expect("the floor");
        let types = choose(&memory, u32::MAX).expect("every type");
        assert_eq!(types.private, 1);
        assert_eq!(
            uncompressed(&capabilities, types),
            want,
            "{:?}",
            device.driver_bugs
        );
    }
}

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
        properties: vk::PhysicalDeviceProperties::default()
            .api_version(vk::API_VERSION_1_3)
            .limits(
                vk::PhysicalDeviceLimits::default()
                    .max_sampler_allocation_count(4000)
                    .max_color_attachments(8)
                    .max_fragment_output_attachments(8)
                    .max_push_constants_size(128)
                    .max_compute_work_group_invocations(1024)
                    .max_compute_work_group_size([1024, 1024, 64])
                    .timestamp_compute_and_graphics(true)
                    .standard_sample_locations(true),
            ),
        vulkan11: vk::PhysicalDeviceVulkan11Properties::default(),
        vulkan13: vk::PhysicalDeviceVulkan13Properties::default(),
        vulkan12: vk::PhysicalDeviceVulkan12Properties::default()
            .max_per_stage_descriptor_update_after_bind_sampled_images(3 * 65_536)
            .max_descriptor_set_update_after_bind_sampled_images(3 * 65_536)
            .max_per_stage_descriptor_update_after_bind_storage_images(3 * 65_536)
            .max_descriptor_set_update_after_bind_storage_images(3 * 65_536)
            .max_per_stage_descriptor_update_after_bind_samplers(4 * 8000)
            .max_descriptor_set_update_after_bind_samplers(4 * 8000)
            .max_per_stage_update_after_bind_resources(6 * 65_536 + 8)
            .max_update_after_bind_descriptors_in_all_pools(6 * 65_536 + 4 * 8000),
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
        sample_locations: vk::PhysicalDeviceSampleLocationsPropertiesEXT::default(),
        provoking_vertex: vk::PhysicalDeviceProvokingVertexPropertiesEXT::default(),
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

/// The two extensions generated commands need.
const GENERATED: [&CStr; 2] = [crate::dgc::NAME, ash::khr::maintenance5::NAME];

/// A device at the floor that lists both extensions of indirect command buffers, reports both
/// features, and offers an execution of the runtime's largest command: lavapipe's limits.
fn with_indirect_commands() -> Queried {
    let mut device = at_the_floor();
    (device.extensions).extend(GENERATED.map(CStr::to_owned));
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

/// Indirect command buffers come with both extensions and both features, and
/// the device's limits, the tessellation stages among them where the device's stages hold them; a
/// device short of either feature, of the Vulkan index buffer input mode or of a command's 688
/// bytes does not get generated commands' extension and feature, and stays above the floor.
/// `VK_KHR_maintenance5` is enabled wherever it is listed, its feature where it is reported too.
#[test]
fn indirect_commands_take_both_extensions_and_leave_maintenance5() {
    let capabilities = decide(&with_indirect_commands()).expect("above the floor");
    assert_eq!(
        capabilities.indirect_commands,
        Some(IndirectCommandForm::Generated(IndirectCommandLimits {
            sequences: 1 << 20,
            tokens: 16,
            tessellation_stages: false,
        }))
    );
    let mut tessellating = with_indirect_commands();
    tessellating.generated_commands.supported_shader_stages = crate::dgc::PATCH_STAGES;
    let limits = decide(&tessellating)
        .expect("above the floor")
        .indirect_commands;
    assert_eq!(limits.map(|l| l.limits().tessellation_stages), Some(true));
    for name in GENERATED {
        assert!(capabilities.extensions.contains(&name), "{name:?} enabled");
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
        let kept = GENERATED.map(|name| capabilities.extensions.contains(&name));
        assert_eq!(kept, [false, true], "extensions with item {at} short");
        let features = &capabilities.features;
        assert_eq!(
            (
                features.generated_commands.device_generated_commands,
                features.maintenance5.maintenance5
            ),
            (vk::FALSE, device.features.maintenance5.maintenance5),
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
        device.properties.limits.max_draw_indirect_count = 7;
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
    for name in GENERATED {
        let mut device = with_indirect_commands();
        report(&mut device);
        (device.extensions).retain(|listed| listed.as_c_str() != name);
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
    assert!(!capabilities.image_int64_atomics);
    assert!(!capabilities.float64);
    assert!(!capabilities.maximal_reconvergence);
    assert!(!capabilities.subgroup_uniform_control_flow);
    assert!(!capabilities.texel_offset_operand);
    assert!(!capabilities.dual_source_blend);
    assert!(!capabilities.wide_lines);
    assert!(!capabilities.provoking_vertex_last);
    assert!(!capabilities.primitive_restart_index);
    assert!(!capabilities.primitive_restart_in_lists);
    assert!(!capabilities.depth_clip_control);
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
    let grouped = GROUPS.iter().flat_map(|group| group.1);
    for optional in OPTIONAL.iter().chain(REPORTED).chain(grouped) {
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
                    .max_per_stage_descriptor_update_after_bind_samplers = 31_999
            },
            "maxPerStageDescriptorUpdateAfterBindSamplers",
            32_000,
        ),
        (
            |d| d.vulkan12.max_descriptor_set_update_after_bind_samplers = 31_999,
            "maxDescriptorSetUpdateAfterBindSamplers",
            32_000,
        ),
        (
            |d| d.properties.limits.max_sampler_allocation_count = 3999,
            "maxSamplerAllocationCount",
            4000,
        ),
        (
            |d| d.vulkan12.max_per_stage_update_after_bind_resources = 6 * 65_536 + 7,
            "maxPerStageUpdateAfterBindResources",
            6 * 65_536 + 8,
        ),
        (
            |d| d.vulkan12.max_update_after_bind_descriptors_in_all_pools = 6 * 65_536 + 31_999,
            "maxUpdateAfterBindDescriptorsInAllPools",
            6 * 65_536 + 32_000,
        ),
        (
            |d| d.properties.limits.max_compute_work_group_invocations = 1023,
            "maxComputeWorkGroupInvocations",
            1024,
        ),
        (
            |d| d.properties.limits.max_compute_work_group_size[0] = 1023,
            "maxComputeWorkGroupSize[0]",
            1024,
        ),
        (
            |d| d.properties.limits.max_compute_work_group_size[1] = 1023,
            "maxComputeWorkGroupSize[1]",
            1024,
        ),
        (
            |d| d.properties.limits.max_compute_work_group_size[2] = 63,
            "maxComputeWorkGroupSize[2]",
            64,
        ),
        (
            |d| d.properties.limits.timestamp_compute_and_graphics = vk::FALSE,
            "timestampComputeAndGraphics",
            1,
        ),
        (
            |d| d.properties.limits.standard_sample_locations = vk::FALSE,
            "standardSampleLocations",
            1,
        ),
        (
            |d| d.families[0].timestamp_valid_bits = 35,
            "timestampValidBits",
            36,
        ),
        (
            |d| d.properties.limits.max_color_attachments = 7,
            "maxColorAttachments",
            8,
        ),
        (
            |d| d.properties.limits.max_fragment_output_attachments = 7,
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
    device.properties.api_version = vk::make_api_version(0, 1, 2, 198);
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
    device.properties.limits.max_color_attachments = 4;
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
            feature(PORTABILITY_FEATURES, "imageViewFormatReinterpretation"),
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
    reported.image_view_format_reinterpretation = vk::TRUE;
    reported.mutable_comparison_samplers = vk::TRUE;
    reported.multisample_array_image = vk::TRUE;
    reported.image_view2_d_on3_d_image = vk::TRUE;
    let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(capabilities.extensions.contains(&subset));
    let enabled = capabilities.features.portability;
    assert_eq!(
        (
            enabled.image_view_format_swizzle,
            enabled.image_view_format_reinterpretation,
            enabled.mutable_comparison_samplers,
            enabled.multisample_array_image,
            enabled.image_view2_d_on3_d_image,
            enabled.constant_alpha_color_blend_factors,
            enabled.events,
        ),
        (
            vk::TRUE,
            vk::TRUE,
            vk::TRUE,
            vk::TRUE,
            vk::TRUE,
            vk::TRUE,
            vk::FALSE
        )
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

/// Each optional feature is enabled where the device reports it, and it alone: the floor's device
/// with it differs from the floor's in that feature, and in the translator's name for it. What an
/// extension's structure holds beside such a feature stays off.
#[test]
fn an_optional_feature_is_enabled_where_reported() {
    use crate::floor::shader_enables;
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let held: Vec<&str> = (OPTIONAL.iter().chain(REPORTED))
            .filter(|feature| holds(&capabilities.features, feature))
            .map(|feature| feature.member)
            .collect();
        (held, shader_enables(&capabilities).features)
    };
    let (held, named) = answer(&at_the_floor());
    assert!(held.is_empty(), "at the floor: {held:?}");
    for feature in OPTIONAL.iter().chain(REPORTED) {
        let mut device = at_the_floor();
        let beside = &mut device.features;
        (beside.divisor).vertex_attribute_instance_rate_zero_divisor = vk::TRUE;
        beside.interlock.fragment_shader_sample_interlock = vk::TRUE;
        *(feature.field)(&mut device.features) = vk::TRUE;
        let (held, with) = answer(&device);
        assert_eq!(held, [feature.member]);
        let mut expected = named.clone();
        expected.extend(feature.translator);
        assert_eq!(with, expected, "{}: the translator's", feature.member);
        let enabled = decide(&device).expect("above the floor").features;
        assert_eq!(
            (
                enabled.divisor.vertex_attribute_instance_rate_zero_divisor,
                enabled.interlock.fragment_shader_sample_interlock,
            ),
            (vk::FALSE, vk::FALSE),
            "beside {}",
            feature.member
        );
    }
}

/// Each group of extensions and features ([`GROUPS`]) is enabled whole on a device that offers it
/// and whatever else it waits on, its extensions after the floor's; a device that lacks one of its
/// extensions or of its features enables none of it.
#[test]
fn a_group_is_enabled_whole_or_not_at_all() {
    let answer = |device: &Queried, group: &Group| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let extensions: Vec<&CStr> = (group.0.iter().copied())
            .filter(|name| capabilities.extensions.contains(name))
            .collect();
        let features: Vec<&str> = (group.1.iter())
            .filter(|feature| holds(&capabilities.features, feature))
            .map(|feature| feature.member)
            .collect();
        assert_eq!(
            capabilities
                .features
                .unified_layouts
                .unified_image_layouts_video,
            vk::FALSE
        );
        (extensions, features)
    };
    let offer = |device: &mut Queried, group: &Group| {
        (device.extensions).extend(group.0.iter().map(|&name| name.to_owned()));
        for feature in group.1 {
            *(feature.field)(&mut device.features) = vk::TRUE;
        }
    };
    let nothing = || (Vec::new(), Vec::new());
    for group in GROUPS {
        // What the groups wait on beside their own extensions and features.
        let bare = || {
            let mut device = at_the_floor();
            device.generated_commands = with_indirect_commands().generated_commands;
            if group.0 == INDIRECT_COMMANDS {
                (device.extensions).push(ash::khr::maintenance5::NAME.to_owned());
                device.features.maintenance5.maintenance5 = vk::TRUE;
            }
            (device.tile_image).shader_tile_image_coherent_read_accelerated = vk::TRUE;
            let library = &mut device.pipeline_library;
            library.graphics_pipeline_library_fast_linking = vk::TRUE;
            library.graphics_pipeline_library_independent_interpolation_decoration = vk::TRUE;
            (device.provoking_vertex).provoking_vertex_mode_per_pipeline = vk::TRUE;
            (device.vulkan12).max_per_stage_update_after_bind_resources = u32::MAX;
            device.features.unified_layouts.unified_image_layouts_video = vk::TRUE;
            if group.0 == COLOR_WRITE_EXTENSIONS {
                device.driver_bugs = vec![DriverBug::SecondOutputBesideColors];
            }
            if group.0 == TILE_IMAGE_EXTENSIONS {
                offer(&mut device, &GROUPS[0]);
            }
            device
        };
        let whole = || {
            let mut device = bare();
            offer(&mut device, group);
            device
        };
        let name = group.1[0].member;
        assert_eq!(answer(&bare(), group), nothing(), "{name}: not offered");
        let all = (
            group.0.to_vec(),
            group.1.iter().map(|feature| feature.member).collect(),
        );
        assert_eq!(answer(&whole(), group), all, "{name}: offered");
        for lacking in group.0 {
            let mut device = whole();
            (device.extensions).retain(|name| name.as_c_str() != *lacking);
            assert_eq!(answer(&device, group), nothing(), "without {lacking:?}");
        }
        for lacking in group.1 {
            let mut device = whole();
            *(lacking.field)(&mut device.features) = vk::FALSE;
            let answered = answer(&device, group);
            assert_eq!(answered, nothing(), "without {}", lacking.member);
        }
    }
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
    use crate::floor::shader_enables;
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

/// The last provoking vertex takes the extension, its feature and `provokingVertexModePerPipeline`,
/// which device creation then enables, the transform feedback feature beside it never: a device
/// that lacks any one of the three is given none, and the translator is told of none.
#[test]
fn the_last_provoking_vertex_takes_the_extension_the_feature_and_the_property() {
    use crate::floor::shader_enables;
    let offering = || {
        let mut device = at_the_floor();
        (device.extensions).push(ash::ext::provoking_vertex::NAME.to_owned());
        let features = &mut device.features.provoking_vertex;
        features.provoking_vertex_last = vk::TRUE;
        features.transform_feedback_preserves_provoking_vertex = vk::TRUE;
        (device.provoking_vertex).provoking_vertex_mode_per_pipeline = vk::TRUE;
        device
    };
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let features = &capabilities.features.provoking_vertex;
        assert_eq!(
            features.transform_feedback_preserves_provoking_vertex,
            vk::FALSE
        );
        assert_eq!(
            shader_enables(&capabilities),
            shader_enables(&decide(&at_the_floor()).expect("the floor")),
            "the translator is told of neither"
        );
        (
            capabilities.provoking_vertex_last,
            (capabilities.extensions).contains(&ash::ext::provoking_vertex::NAME),
            features.provoking_vertex_last == vk::TRUE,
        )
    };
    assert_eq!(
        answer(&offering()),
        (true, true, true),
        "everything offered"
    );
    type Lack = fn(&mut Queried);
    let lacks: [(Lack, &str); 3] = [
        (
            |d| (d.extensions).retain(|n| n.as_c_str() != ash::ext::provoking_vertex::NAME),
            "VK_EXT_provoking_vertex",
        ),
        (
            |d| d.features.provoking_vertex.provoking_vertex_last = vk::FALSE,
            "provokingVertexLast",
        ),
        (
            |d| (d.provoking_vertex).provoking_vertex_mode_per_pipeline = vk::FALSE,
            "provokingVertexModePerPipeline",
        ),
    ];
    for (lack, what) in lacks {
        let mut device = offering();
        lack(&mut device);
        assert_eq!(answer(&device), (false, false, false), "without {what}");
    }
}

/// The colour write enable is asked for on a driver of the row
/// `DriverBug::SecondOutputBesideColors` alone, where the device lists the extension and reports
/// the feature: on every other driver neither is enabled, whatever the device offers, and the
/// translator is told of neither.
#[test]
fn the_colour_write_enable_is_asked_for_under_its_row_alone() {
    use crate::floor::shader_enables;
    let bug = DriverBug::SecondOutputBesideColors;
    let answer = |row: bool, listed: bool, reported: bool| {
        let mut device = at_the_floor();
        if listed {
            (device.extensions).extend(COLOR_WRITE_EXTENSIONS.iter().map(|&n| n.to_owned()));
        }
        device.features.color_writes.color_write_enable = vk::Bool32::from(reported);
        if row {
            device.driver_bugs = vec![bug];
        }
        let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
        assert_eq!(
            shader_enables(&capabilities),
            shader_enables(&decide(&at_the_floor()).expect("the floor")),
            "the translator is told of neither"
        );
        assert_eq!(capabilities.driver_bugs.contains(&bug), row);
        (
            (capabilities.extensions).contains(&COLOR_WRITE_EXTENSIONS[0]),
            capabilities.features.color_writes.color_write_enable == vk::TRUE,
        )
    };
    assert_eq!(answer(true, true, true), (true, true), "under the row");
    assert_eq!(answer(false, true, true), (false, false), "without it");
    assert_eq!(answer(true, false, true), (false, false), "not listed");
    assert_eq!(answer(true, true, false), (false, false), "not reported");
}

/// Lists that restart take their extension and feature, with a restart index's or without: a device
/// that lacks either of the two enables neither, and the patch lists' feature beside it is never
/// enabled.
#[test]
fn lists_restart_with_a_restart_index_or_without() {
    let offering = || {
        let mut device = at_the_floor();
        for extensions in [RESTART_INDEX_EXTENSIONS, LIST_RESTART_EXTENSIONS] {
            (device.extensions).extend(extensions.iter().map(|&name| name.to_owned()));
        }
        device.features.restart_index.primitive_restart_index = vk::TRUE;
        let features = &mut device.features.list_restart;
        features.primitive_topology_list_restart = vk::TRUE;
        features.primitive_topology_patch_list_restart = vk::TRUE;
        device
    };
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        let features = &capabilities.features.list_restart;
        assert_eq!(features.primitive_topology_patch_list_restart, vk::FALSE);
        [
            capabilities.primitive_restart_in_lists,
            (capabilities.extensions).contains(&LIST_RESTART_EXTENSIONS[0]),
            features.primitive_topology_list_restart == vk::TRUE,
        ]
    };
    assert_eq!(answer(&offering()), [true; 3], "everything offered");
    let mut device = offering();
    (device.extensions).retain(|name| name.as_c_str() != RESTART_INDEX_EXTENSIONS[0]);
    device.features.restart_index.primitive_restart_index = vk::FALSE;
    assert_eq!(answer(&device), [true; 3], "without a restart index");
    let mut device = offering();
    (device.extensions).retain(|name| name.as_c_str() != LIST_RESTART_EXTENSIONS[0]);
    assert_eq!(answer(&device), [false; 3], "without the extension");
    let mut device = offering();
    device.features.list_restart.primitive_topology_list_restart = vk::FALSE;
    assert_eq!(
        answer(&device),
        [false; 3],
        "without primitiveTopologyListRestart"
    );
}

/// The depth clip control takes its extension and its feature: a device that lacks either enables
/// neither.
#[test]
fn a_depth_clip_control_takes_its_extension_and_its_feature() {
    let offering = || {
        let mut device = at_the_floor();
        (device.extensions).push(DEPTH_CLIP_CONTROL_EXTENSIONS[0].to_owned());
        device.features.depth_clip_control.depth_clip_control = vk::TRUE;
        device
    };
    let answer = |device: &Queried| {
        let capabilities = decide(device).unwrap_or_else(|below| panic!("{below}"));
        [
            capabilities.depth_clip_control,
            (capabilities.extensions).contains(&DEPTH_CLIP_CONTROL_EXTENSIONS[0]),
            capabilities.features.depth_clip_control.depth_clip_control == vk::TRUE,
        ]
    };
    assert_eq!(answer(&offering()), [true; 3], "both offered");
    let mut device = offering();
    device.extensions.pop();
    assert_eq!(answer(&device), [false; 3], "without the extension");
    let mut device = offering();
    device.features.depth_clip_control.depth_clip_control = vk::FALSE;
    assert_eq!(answer(&device), [false; 3], "without depthClipControl");
}

/// A 64-bit texel's update takes its feature, whose extension is enabled where it is listed, and
/// nothing for sparse images.
#[test]
fn a_64_bit_texel_s_update_takes_its_feature() {
    let name = ash::ext::shader_image_atomic_int64::NAME;
    for offered in [true, false] {
        let mut device = at_the_floor();
        device.extensions.push(name.to_owned());
        let texels = &mut device.features.image_atomic_int64;
        texels.shader_image_int64_atomics = vk::Bool32::from(offered);
        texels.sparse_image_int64_atomics = vk::TRUE;
        let capabilities = decide(&device).unwrap_or_else(|below| panic!("{below}"));
        let enabled = capabilities.features.image_atomic_int64;
        assert_eq!(capabilities.image_int64_atomics, offered);
        assert_eq!(enabled.shader_image_int64_atomics == vk::TRUE, offered);
        assert_eq!(enabled.sparse_image_int64_atomics, vk::FALSE);
        assert!(capabilities.extensions.contains(&name));
    }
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
    let cases: [(Set, &str); 10] = [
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
        (|f| f.core.wide_lines = vk::TRUE, "wide_lines"),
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
            ("wide_lines", capabilities.wide_lines),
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
            MESH_EXTENSIONS
                .iter()
                .map(|name| (name, "device, with the mesh stages")),
        )
        .chain(
            RESTART_INDEX_EXTENSIONS
                .iter()
                .map(|name| (name, "device, where it is reported with its feature")),
        )
        .chain(
            LIST_RESTART_EXTENSIONS
                .iter()
                .map(|name| (name, "device, where it is reported with its feature")),
        )
        .chain(
            DEPTH_CLIP_CONTROL_EXTENSIONS
                .iter()
                .map(|name| (name, "device, where it is reported with its feature")),
        )
        .chain(RASTER_ORDER_EXTENSIONS.iter().map(|name| {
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
            PIPELINE_LIBRARY_EXTENSIONS
                .iter()
                .map(|name| (name, "device, with pipeline libraries")),
        )
        .chain(PROVOKING_VERTEX_EXTENSIONS.iter().map(|name| {
            (
                name,
                "device, where listed with its last vertex, chosen per pipeline",
            )
        }))
        .chain(COLOR_WRITE_EXTENSIONS.iter().map(|name| {
            (
                name,
                "device, on a driver of its row, where listed with its feature",
            )
        }))
        .map(|(name, place)| (name.to_string_lossy().into_owned(), place.to_string()))
        .collect();
    let created: BTreeSet<String> = creation_extensions()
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

    // Each feature the runtime enables where reported has a section of its own, with its table.
    let reported: &[&str] = &[
        "Step-rate feature",
        "Min-LOD feature",
        "Image-atomic feature",
        "Fill-mode feature",
        "Alpha-to-one feature",
        "Quad-control feature",
        "Pixel-interlock feature",
        "Linear-attachment feature",
        "Fault-report feature",
        "Extended-dynamic-state feature",
        "Maintenance feature",
    ];
    let tables: [(&[&str], &[crate::floor::Feature]); 19] = [
        (&["Feature"], REQUIRED),
        (&["Optional feature"], OPTIONAL),
        (&["Portability feature"], PORTABILITY),
        (&["Stated portability feature"], PORTABILITY_STATED),
        (reported, REPORTED),
        (&["Attachment-read feature"], ATTACHMENT_READS),
        (&["Rasterization-order feature"], RASTER_ORDER),
        (&["Barycentric feature"], BARYCENTRICS),
        (&["Border-swizzle feature"], BORDER_SWIZZLE),
        (&["Pipeline-robustness feature"], PIPELINE_ROBUSTNESS),
        (&["Mesh-stage feature"], MESH_STAGES),
        (&["Restart-index feature"], RESTART_INDEX),
        (&["List-restart feature"], LIST_RESTART),
        (&["Depth-clip-control feature"], DEPTH_CLIP_CONTROL),
        (&["Indirect-draw feature"], INDIRECT_DRAWS),
        (&["Unified-layout feature"], UNIFIED_LAYOUTS),
        (&["Pipeline-library feature"], PIPELINE_LIBRARIES),
        (&["Provoking-vertex feature"], PROVOKING_VERTEX),
        (&["Colour-write feature"], COLOR_WRITES),
    ];
    for (headers, features) in tables {
        let stated: BTreeSet<(String, String)> = (headers.iter())
            .flat_map(|&header| table(&section, &[header, "Structure", "Used for"]))
            .map(|row| (row[1].clone(), row[0].clone()))
            .collect();
        let code: BTreeSet<(String, String)> = features
            .iter()
            .map(|feature| (feature.structure.to_string(), vulkan_name(feature.member)))
            .collect();
        assert_eq!(code.len(), features.len(), "a feature listed twice");
        assert_eq!(stated, code, "the README's {}s", headers.join("s, "));
    }

    // The per-stage resource limit's README minimum leaves out the colour attachments.
    let mut device = at_the_floor();
    device.properties.limits.max_color_attachments = 0;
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
        let mut features = capabilities.features;
        let mut features = features.chain(|name| capabilities.extensions.contains(&name));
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
             without format {}, 64-bit atomics on buffers {}, threadgroup memory {} and images {}, \
             float64 {}; queue family {}; Private memory type {} (flags {:#x}), Shared memory type {} \
             (flags {:#x}), ring memory type {} (flags {:#x}); extensions enabled {:?}; \
             portability features enabled: imageViewFormatSwizzle {}, \
             mutableComparisonSamplers {}, multisampleArrayImage {}, imageView2DOn3DImage {}",
            capabilities.float16,
            capabilities.storage_read_without_format,
            capabilities.buffer_int64_atomics,
            capabilities.shared_int64_atomics,
            capabilities.image_int64_atomics,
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

    each_device_under_the_view(|name, _, device, memory| {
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
    device.driver_bugs = vec![DriverBug::ShaderTileImageColorRead];
    let buggy = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(!buggy.tile_image_color_read);
    assert!(buggy.feedback_loop);
    assert!(!buggy
        .extensions
        .contains(&ash::ext::shader_tile_image::NAME));
    assert_eq!(
        buggy
            .features
            .tile_image
            .shader_tile_image_color_read_access,
        vk::FALSE
    );
    assert_eq!(buggy.driver_bugs, [DriverBug::ShaderTileImageColorRead]);

    device.driver_bugs.clear();
    device
        .features
        .feedback_loop
        .attachment_feedback_loop_layout = vk::FALSE;
    let no_loop = decide(&device).unwrap_or_else(|below| panic!("{below}"));
    assert!(!no_loop.tile_image_color_read);
}

/// A device reads in place as many colours as its input attachment limits take, at most Metal's
/// eight.
#[test]
fn in_place_colors_follow_the_input_attachment_limits() {
    let colors = |stage: u32, set: u32| {
        let mut device = at_the_floor();
        let limits = &mut device.properties.limits;
        limits.max_per_stage_descriptor_input_attachments = stage;
        limits.max_descriptor_set_input_attachments = set;
        (decide(&device).expect("above the floor")).in_place_colors
    };
    assert_eq!(colors(4, 4), 4);
    assert_eq!(colors(7, 64), 7);
    assert_eq!(colors(1 << 20, 7), 7);
    assert_eq!(colors(8, 8), 8);
    assert_eq!(colors(1 << 20, 1 << 20), 8);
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
    let colors = at_the_floor().properties.limits.max_color_attachments;
    let base = at_the_floor();
    assert_eq!(fetch_elements(&base.vulkan12, colors, false, 0, 0), 0);
    let exact_set2 = with_limits(3 * TEXTURES + PLANE_ELEMENTS, colors);
    assert_eq!(fetch_elements(&exact_set2.vulkan12, colors, true, 0, 0), 0);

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
            fetch_elements(&fit.vulkan12, colors, tp, 0, 0),
            FETCH_ELEMENTS
        );
        for drop_one in drop_each {
            let mut tight = with_limits(fetched, colors);
            drop_one(&mut tight.vulkan12);
            assert_eq!(fetch_elements(&tight.vulkan12, colors, tp, 0, 0), 0);
        }
    }

    // Set 3 input attachments (`IN_PLACE_COLORS`) count against fragment per-stage resources.
    let mut with_inputs = with_limits(3 * TEXTURES + FETCH_ELEMENTS, colors + IN_PLACE_COLORS);
    assert_eq!(
        fetch_elements(&with_inputs.vulkan12, colors, false, 0, IN_PLACE_COLORS),
        FETCH_ELEMENTS
    );
    with_inputs
        .vulkan12
        .max_per_stage_update_after_bind_resources -= 1;
    assert_eq!(
        fetch_elements(&with_inputs.vulkan12, colors, false, 0, IN_PLACE_COLORS),
        0
    );
    assert_eq!(
        fetch_elements(&with_inputs.vulkan12, colors, false, 0, 0),
        FETCH_ELEMENTS
    );

    let bufs = 2 * KERNEL_BUFFER_BINDINGS;
    let mut with_bufs = with_limits(3 * TEXTURES + FETCH_ELEMENTS, bufs);
    assert_eq!(
        fetch_elements(&with_bufs.vulkan12, colors, false, bufs, IN_PLACE_COLORS),
        FETCH_ELEMENTS
    );
    with_bufs.vulkan12.max_per_stage_update_after_bind_resources -= 1;
    assert_eq!(
        fetch_elements(&with_bufs.vulkan12, colors, false, bufs, IN_PLACE_COLORS),
        0
    );
}

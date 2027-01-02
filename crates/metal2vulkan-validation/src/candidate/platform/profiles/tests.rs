//! The profiles layer's checks over the committed profiles, device-free.

use super::*;
use crate::engine::{committed_profiles, load_description};
use metal2vulkan::device::{FormatProperties, FormatSupport};
use metal2vulkan::device::{VkExtension, VkFeature};
use metal2vulkan::vk;

/// What a context restricted to committed profile `stem` refuses of a device described by
/// `device` before it reads the device through the layer: what the profile states beyond the
/// device at the context's version.
fn gaps_of(stem: &str, device: &DeviceDescription) -> Vec<String> {
    let restriction = ProfileRestriction::committed(stem).unwrap();
    gaps_at(&restriction, device, restriction.context_version())
}

const AT_1_2: ApiVersion = ApiVersion::V1_2;

fn committed(stem: &str) -> DeviceDescription {
    load_description(stem).unwrap()
}

fn tool(layer: &CStr) -> ActiveTool {
    ActiveTool {
        name: "a tool".into(),
        version: "1.0.0".into(),
        purposes: 0,
        layer: layer.to_string_lossy().into_owned(),
    }
}

#[test]
fn every_committed_profile_is_a_restriction() {
    for stem in committed_profiles().unwrap() {
        let restriction = ProfileRestriction::committed(&stem).unwrap();
        assert_eq!(restriction.stem, stem);
        assert_eq!(
            restriction.profile_name,
            format!("VP_M2V_{}", stem.replace('-', "_"))
        );
        assert!(restriction.file.is_absolute(), "{stem}");
        assert_eq!(restriction.sha256.len(), 64, "{stem}");
        assert_eq!(restriction.description, committed(&stem), "{stem}");
    }
    let unknown = ProfileRestriction::committed("no-such-profile").unwrap_err();
    assert!(unknown.contains("committed profiles: "), "{unknown}");
    assert!(unknown.contains("runtime-floor"), "{unknown}");
    assert!(restrict_devices_to("no-such-profile").is_err());
}

/// The layer lists every extension promoted to core at or below P's version; the context hides
/// the ones P does not list. `intel-arl-anv` (1.4) does not list
/// `VK_EXT_texture_compression_astc_hdr` (promoted in 1.3), which the device lacks. It lists
/// `VK_KHR_format_feature_flags2` but, a gpuinfo report without them, states no
/// `VkFormatProperties3`, so that is hidden too. A `vulkaninfo` capture with its supplement
/// (`gate-lavapipe`) states them, and keeps the extension.
#[test]
fn the_extensions_a_profile_does_not_list_or_describe_are_hidden() {
    let restriction = ProfileRestriction::committed("intel-arl-anv").unwrap();
    for listed in ["VK_EXT_image_robustness", FORMAT_FEATURE_FLAGS2] {
        assert!(restriction.extension_names.contains(listed), "{listed}");
    }
    assert!(!restriction
        .extension_names
        .contains("VK_EXT_texture_compression_astc_hdr"));
    assert!(!restriction.states_format_flags2);
    let presented = [
        "VK_EXT_image_robustness",
        "VK_EXT_texture_compression_astc_hdr",
        FORMAT_FEATURE_FLAGS2,
    ];
    assert_eq!(
        restriction.hidden(presented),
        BTreeSet::from([
            "VK_EXT_texture_compression_astc_hdr".to_owned(),
            FORMAT_FEATURE_FLAGS2.to_owned()
        ])
    );
    // The context translates for P without it, whose bits it does not report.
    assert!(restriction.description.khr_format_feature_flags2);
    assert!(!restriction.read_at(AT_1_2).has_format_feature_flags2());
    // A report or a capture that states VkFormatProperties3 keeps the extension.
    for stem in ["nvidia-rtx50-linux", "gate-lavapipe"] {
        let stating = ProfileRestriction::committed(stem).unwrap();
        assert!(stating.states_format_flags2, "{stem}");
        assert!(
            stating.extension_names.contains(FORMAT_FEATURE_FLAGS2),
            "{stem}"
        );
        assert!(stating.hidden([FORMAT_FEATURE_FLAGS2]).is_empty(), "{stem}");
        assert!(
            stating.read_at(AT_1_2).has_format_feature_flags2(),
            "{stem}"
        );
    }
    // Each extension the product reads from a profile is the reading of a name it lists.
    for stem in committed_profiles().unwrap() {
        let restriction = ProfileRestriction::committed(&stem).unwrap();
        assert!(
            restriction.extension_names.len() >= restriction.description.extensions.len(),
            "{stem}"
        );
    }
}

/// Every member of every committed profile has a subset rule (the check fails closed on a member
/// it has none for), and every profile is within itself.
#[test]
fn every_committed_profile_is_within_itself() {
    for stem in committed_profiles().unwrap() {
        for description in [committed(&stem), read_at(&committed(&stem), AT_1_2)] {
            let gaps = exceeds(&description, &description);
            assert!(gaps.is_empty(), "{stem}: {gaps:?}");
            assert!(differences(&description, &description).is_empty(), "{stem}");
        }
    }
}

/// A profile that states features a device lacks is named member by member: the floor with four
/// optional features it lacks (geometry shaders, 64-bit floats, 64-bit buffer atomics, and
/// formatless storage-image reads) names each of them on the floor.
#[test]
fn a_profile_beyond_the_device_is_named_member_by_member() {
    let lacked = [
        VkFeature::GeometryShader,
        VkFeature::ShaderFloat64,
        VkFeature::ShaderBufferInt64Atomics,
        VkFeature::ShaderStorageImageReadWithoutFormat,
    ];
    let floor = read_at(&committed("runtime-floor"), AT_1_2);
    for feature in lacked {
        assert!(!floor.features.contains(&feature), "{feature:?}");
    }
    let mut beyond = floor.clone();
    beyond.features.extend(lacked);
    let gaps = exceeds(&beyond, &floor);
    for feature in lacked {
        assert!(
            gaps.contains(&format!("feature {feature:?}")),
            "{feature:?}: {gaps:?}"
        );
    }
    // The committed x86 lavapipe has more than the floor; the reverse does not hold.
    let lavapipe = read_at(&committed("lavapipe"), AT_1_2);
    assert!(exceeds(&floor, &lavapipe).is_empty());
    assert!(!exceeds(&lavapipe, &floor).is_empty());
}

/// The floor is Vulkan 1.2 core, which every Vulkan 1.2 device has: Intel's Iris Xe on ANV, which
/// reads no storage image without its format, takes it as the other Linux captures do.
#[test]
fn every_device_capture_takes_the_floor() {
    let floor = read_at(&committed("runtime-floor"), AT_1_2);
    for stem in [
        "intel-irisxe-rplp-anv",
        "intel-uhd770-rpls-anv",
        "amd-780m-radv",
        "nvidia-rtx5080-laptop",
        "gate-lavapipe",
    ] {
        let device = read_at(&committed(stem), AT_1_2);
        assert_eq!(exceeds(&floor, &device), Vec::<String>::new(), "{stem}");
    }
}

#[test]
fn each_kind_of_member_is_bounded_in_its_direction() {
    let device = read_at(&committed("gate-lavapipe"), AT_1_2);
    let gaps = |change: &dyn Fn(&mut DeviceDescription)| {
        let mut profile = device.clone();
        change(&mut profile);
        exceeds(&profile, &device)
    };
    let one = |change: &dyn Fn(&mut DeviceDescription), expected: &str| {
        let found = gaps(change);
        assert_eq!(found.len(), 1, "{expected}: {found:?}");
        assert!(found[0].starts_with(expected), "{expected}: {found:?}");
    };
    // Less than the device is within it.
    assert!(gaps(&|p| p.limits.max_push_constants_size -= 4).is_empty());
    assert!(gaps(&|p| p.limits.min_storage_buffer_offset_alignment *= 2).is_empty());
    assert!(gaps(&|p| {
        p.features.remove(&VkFeature::ShaderInt64);
    })
    .is_empty());
    // A driver's fault is no capability: a profile that states one is as able, and so is a device.
    // Nor is where the vertex buffers may lie.
    let mut faulty = device.clone();
    faulty.quantize_to_f16_unusable = true;
    faulty.counter_sums_unusable = true;
    faulty.integer_bounds_misread = true;
    faulty.loop_bools_misread = true;
    faulty.vertex_buffers_across_bus = true;
    assert!(gaps(&|p| p.quantize_to_f16_unusable = true).is_empty());
    assert!(gaps(&|p| p.counter_sums_unusable = true).is_empty());
    assert!(gaps(&|p| p.integer_bounds_misread = true).is_empty());
    assert!(gaps(&|p| p.loop_bools_misread = true).is_empty());
    assert!(gaps(&|p| p.vertex_buffers_across_bus = true).is_empty());
    assert!(exceeds(&device, &faulty).is_empty());
    assert!(differences(&device, &faulty).is_empty());
    // More is named.
    one(
        &|p| p.limits.max_push_constants_size += 4,
        "limits.max_push_constants_size",
    );
    one(
        &|p| p.limits.max_compute_work_group_size[1] += 1,
        "limits.max_compute_work_group_size.1",
    );
    one(
        &|p| p.limits.min_storage_buffer_offset_alignment /= 2,
        "limits.min_storage_buffer_offset_alignment",
    );
    one(
        &|p| p.limits.min_texel_offset -= 1,
        "limits.min_texel_offset",
    );
    one(
        &|p| {
            p.limits.max_sampler_anisotropy_bits =
                (f32::from_bits(p.limits.max_sampler_anisotropy_bits) * 2.0).to_bits()
        },
        "limits.max_sampler_anisotropy_bits",
    );
    // A stride rule a device without one does not have is stricter, so within it; a profile
    // without the rule on a device with one states more.
    assert!(gaps(&|p| p.limits.min_vertex_input_binding_stride_alignment = Some(4)).is_empty());
    let mut ruled = device.clone();
    ruled.limits.min_vertex_input_binding_stride_alignment = Some(4);
    let found = exceeds(&device, &ruled);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(
        found[0].starts_with("limits.min_vertex_input_binding_stride_alignment"),
        "{found:?}"
    );
    // Robust buffer access 2's storage granule: a profile without the extension's structure (0)
    // states none and a coarser one is within the device; a finer one is named.
    assert_eq!(device.limits.robust_storage_buffer_access_size_alignment, 1);
    assert!(gaps(&|p| p.limits.robust_storage_buffer_access_size_alignment = 0).is_empty());
    assert!(gaps(&|p| p.limits.robust_storage_buffer_access_size_alignment = 4).is_empty());
    let mut coarse = device.clone();
    coarse.limits.robust_storage_buffer_access_size_alignment = 4;
    let found = exceeds(&device, &coarse);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(
        found[0].starts_with("limits.robust_storage_buffer_access_size_alignment"),
        "{found:?}"
    );
    // The granularity a mesh function's outputs are allocated with: the device pads their count to
    // a multiple of it, so a profile's is a multiple of the device's, or 0, which states none. A
    // larger one that is no multiple would count less than the device takes.
    let padded = |device: u32, profile: u32| {
        let at = |granularity| {
            let mut description = committed("gate-lavapipe");
            let mesh = &mut description.limits.mesh;
            mesh.mesh_output_per_vertex_granularity = granularity;
            mesh.mesh_output_per_primitive_granularity = granularity;
            description
        };
        exceeds(&at(profile), &at(device))
    };
    for (device, profile) in [(32, 32), (32, 64), (32, 0), (1, 32), (0, 0)] {
        let found = padded(device, profile);
        assert!(found.is_empty(), "{profile} on {device}: {found:?}");
    }
    for (device, profile) in [(32, 1), (32, 48), (0, 32)] {
        let found = padded(device, profile);
        assert_eq!(found.len(), 2, "{profile} on {device}: {found:?}");
        for member in ["per_vertex", "per_primitive"] {
            let expected = format!("limits.mesh.mesh_output_{member}_granularity {profile} ");
            assert!(
                found.iter().any(|gap| gap.starts_with(&expected)),
                "{expected}: {found:?}"
            );
        }
    }
    one(
        &|p| p.subgroup.supported_operations |= vk::SubgroupFeatureFlags::from_raw(1 << 30),
        "subgroup.supported_operations",
    );
    one(&|p| p.subgroup.max_size *= 2, "subgroup.max_size");
    one(&|p| p.subgroup.min_size /= 2, "subgroup.min_size");
    one(
        &|p| p.api_version = ApiVersion { major: 1, minor: 3 },
        "api_version",
    );
    one(
        &|p| {
            p.extensions.insert(VkExtension::KhrPortabilitySubset);
        },
        "extension KhrPortabilitySubset",
    );
    one(
        &|p| {
            let format = vk::Format::R8G8B8A8_UNORM;
            let mut properties = p.formats.formats.get(&format).copied().unwrap_or_default();
            properties.buffer |= vk::FormatFeatureFlags2::from_raw(1 << 30);
            p.formats.formats.insert(format, properties);
        },
        "formats.VK_FORMAT_R8G8B8A8_UNORM.buffer",
    );
    one(
        &|p| {
            p.formats.formats.insert(
                vk::Format::from_raw(1_000_000_000),
                FormatProperties::default(),
            );
            let format = vk::Format::from_raw(1_000_000_001);
            let mut properties = FormatProperties::default();
            properties.optimal_tiling = vk::FormatFeatureFlags2::from_raw(1);
            p.formats.formats.insert(format, properties);
        },
        "formats.VkFormat(1000000001).optimal_tiling",
    );
    // The subgroup size describes execution, not capacity: not compared.
    assert!(gaps(&|p| p.subgroup.size = 1).is_empty());
    // Identity is not a capability.
    assert!(gaps(&|p| p.vendor_id ^= 1).is_empty());
}

#[test]
fn differences_name_each_member_with_both_values() {
    let expected = read_at(&committed("gate-lavapipe"), AT_1_2);
    assert!(differences(&expected, &expected).is_empty());
    let mut queried = expected.clone();
    queried.limits.max_push_constants_size += 4;
    queried.features.remove(&VkFeature::ShaderInt64);
    queried.subgroup.size = 8;
    // Identity is compared apart, native against queried.
    queried.vendor_id ^= 1;
    let found = differences(&expected, &queried);
    let paths: Vec<&str> = found.iter().map(|d| d.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "features.ShaderInt64",
            "limits.max_push_constants_size",
            "subgroup.size"
        ]
    );
    assert_eq!(found[0].expected, "listed");
    assert_eq!(found[0].queried, "absent");
    assert_eq!(
        found[1].to_string(),
        format!(
            "limits.max_push_constants_size: expected {}, queried {}",
            expected.limits.max_push_constants_size,
            expected.limits.max_push_constants_size + 4
        )
    );
    assert_eq!(found[2].queried, "8");
}

/// A context at API 1.2 reads a later profile at 1.2: the version, and only what 1.2 exposes with
/// the listed extensions.
#[test]
fn a_later_profile_is_read_at_the_instance_version() {
    let floor = committed("runtime-floor");
    assert!(floor.api_version > AT_1_2);
    let read = read_at(&floor, AT_1_2);
    assert_eq!(read.api_version, AT_1_2);
    assert!(read.features.is_subset(&floor.features));
    assert!(read.features.len() < floor.features.len());
    for feature in &read.features {
        assert!(
            feature.exposure().exposed(AT_1_2, &read.extensions),
            "{feature:?}"
        );
    }
    let queried = FormatSupport::queries_for(AT_1_2, &read.extensions);
    for format in read.formats.formats.keys() {
        assert!(queried.contains(format), "{format:?}");
    }
    // Less the formats the product never asks about: the floor states the scaled vertex formats,
    // which no Metal format maps to.
    assert!(read.formats.formats.len() < floor.formats.formats.len());
    assert!(!read.formats.formats.contains_key(&vk::Format::R8_USCALED));
}

#[test]
fn a_restricted_context_runs_only_on_a_device_that_has_and_reports_its_profile() {
    let restriction = ProfileRestriction::committed("runtime-floor").unwrap();
    let native = read_at(&committed("gate-lavapipe"), AT_1_2);
    let tools = [tool(c"VK_LAYER_KHRONOS_validation"), tool(PROFILES_LAYER)];
    // What the layer reports: the profile as read at 1.2, with the members it keeps (the
    // identity and `KEPT`) the device's.
    let profile = restriction.read_at(AT_1_2);
    let mut queried = profile.clone();
    queried.driver_id = native.driver_id;
    queried.driver_version = native.driver_version;
    queried.vendor_id = native.vendor_id;
    queried.device_id = native.device_id;
    queried.device_name.clone_from(&native.device_name);
    queried.device_type = native.device_type;
    queried.float_controls.denorm_independence = native.float_controls.denorm_independence;
    queried.float_controls.rounding_independence = native.float_controls.rounding_independence;
    assert_ne!(
        queried.float_controls.denorm_independence,
        profile.float_controls.denorm_independence
    );
    assert_eq!(check_within(&restriction, &native, AT_1_2), Ok(()));
    let check = |native: &DeviceDescription, tools: &[ActiveTool], queried: &DeviceDescription| {
        check_restricted(&restriction, native, tools, queried, AT_1_2)
    };
    // The context translates for the profile, not for the kept members' device values, on the
    // device that executes it: the identity is the device's, which the layer keeps.
    let mut translated = profile.clone();
    translated.driver_id = native.driver_id;
    translated.driver_version = native.driver_version;
    translated.vendor_id = native.vendor_id;
    translated.device_id = native.device_id;
    translated.device_name.clone_from(&native.device_name);
    translated.device_type = native.device_type;
    assert_ne!(translated.driver_id, profile.driver_id);
    assert_eq!(check(&native, &tools, &queried), Ok(translated.clone()));
    // A profile is every driver's: the profile on lavapipe's identity and on SwiftShader's is one.
    let profile_of = |description: &DeviceDescription| {
        metal2vulkan::device::Device::from_queries(description.clone())
            .expect("device")
            .profile()
            .fingerprint()
    };
    let mut swiftshader_native = native.clone();
    swiftshader_native.driver_id = Some(vk::DriverId::GOOGLE_SWIFTSHADER);
    let mut swiftshader_queried = queried.clone();
    swiftshader_queried.driver_id = swiftshader_native.driver_id;
    let on_swiftshader = check(&swiftshader_native, &tools, &swiftshader_queried).unwrap();
    assert_eq!(profile_of(&on_swiftshader), profile_of(&translated));
    assert!(matches!(
        check(&native, &tools[..1], &queried),
        Err(RestrictionError::Inactive { .. })
    ));
    // SwiftShader takes the floor (Vulkan 1.2's required features and minimum limits); a device
    // short of one of its limits does not.
    let swiftshader = read_at(&committed("runtime-floor"), AT_1_2);
    assert_eq!(check_within(&restriction, &swiftshader, AT_1_2), Ok(()));
    let mut short = swiftshader;
    short.limits.max_bound_descriptor_sets = 3;
    assert!(matches!(
        check_within(&restriction, &short, AT_1_2),
        Err(RestrictionError::Exceeds { .. })
    ));
    let mut renamed = queried.clone();
    renamed.device_type = Some(vk::PhysicalDeviceType::DISCRETE_GPU);
    let Err(RestrictionError::Kept { fields, .. }) = check(&native, &tools, &renamed) else {
        panic!("the layer renamed the device");
    };
    assert_eq!(fields.len(), 1);
    assert_eq!(fields[0].path, "device_type");
    // A kept member may read between P and the device (the reader's default where P does not
    // expose its structure), but not beyond the device.
    let mut set = queried.clone();
    set.float_controls.rounding_independence = profile.float_controls.rounding_independence;
    assert_eq!(check(&native, &tools, &set), Ok(translated.clone()));
    let mut weaker = native.clone();
    weaker.float_controls.rounding_independence = Independence::None;
    let Err(RestrictionError::Kept { fields, .. }) = check(&weaker, &tools, &queried) else {
        panic!("the layer reported more than the device has");
    };
    assert_eq!(fields.len(), 1);
    assert_eq!(fields[0].path, "float_controls.rounding_independence");
    assert_eq!(fields[0].expected, r#"between "None" and "None""#);
    let mut other = queried.clone();
    other.limits.max_bound_descriptor_sets += 1;
    let Err(error @ RestrictionError::Mismatch { .. }) = check(&native, &tools, &other) else {
        panic!("a queried description that is not the profile");
    };
    assert!(
        error
            .to_string()
            .contains("limits.max_bound_descriptor_sets: expected 4, queried 5"),
        "{error}"
    );
    // The layer answers a color attachment's sample counts from the device, as it keeps the `KEPT`
    // members: they may read between P's and the device's, not beyond the device's.
    let format = vk::Format::R8G8B8A8_UNORM;
    let four = vk::SampleCountFlags::COUNT_1 | vk::SampleCountFlags::COUNT_4;
    let mut counted_native = native.clone();
    let mut counted = queried.clone();
    for description in [&mut counted_native, &mut counted] {
        description
            .formats
            .formats
            .get_mut(&format)
            .expect("a color attachment format")
            .color_attachment_sample_counts = four;
    }
    assert_eq!(
        check(&counted_native, &tools, &counted),
        Ok(translated.clone())
    );
    let mut lacking = native.clone();
    lacking
        .formats
        .formats
        .get_mut(&format)
        .expect("a color attachment format")
        .color_attachment_sample_counts = vk::SampleCountFlags::COUNT_1;
    let Err(RestrictionError::Kept { fields, .. }) = check(&lacking, &tools, &counted) else {
        panic!("the layer reported counts the device lacks");
    };
    assert_eq!(fields.len(), 1);
    assert_eq!(
        fields[0].path,
        "formats.VK_FORMAT_R8G8B8A8_UNORM.color_attachment_sample_counts"
    );
}

/// Every [`KEPT`] path is a capability member of the description with a subset rule.
#[test]
fn every_kept_member_is_a_bounded_capability_member() {
    let description = committed("gate-lavapipe");
    let members = capability_members(&description);
    for path in KEPT {
        let segments: Vec<String> = path.split('.').map(str::to_owned).collect();
        let value = segments
            .iter()
            .try_fold(&members, |value, segment| value.get(segment))
            .unwrap_or_else(|| panic!("{path} is not a member"));
        assert!(!value.is_object(), "{path}");
        assert!(bound(&segments).is_some(), "{path}");
    }
}

/// The members a restriction the device cannot take names: Pascal's committed profile against the
/// RTX 50 description refuses the three members the RTX 5080's restricted context refused, and the
/// checks before the context reads the device agree. The runtime route's refusal of such a run,
/// recorded with the device as it is, is
/// `runtime_restriction::tests::a_restricted_run_on_a_device_without_the_profile_is_a_recorded_refusal`.
#[test]
fn a_restriction_the_device_cannot_take_names_its_members() {
    let restriction = ProfileRestriction::committed("nvidia-pascal-linux").unwrap();
    let native = committed("nvidia-rtx50-linux");
    let Err(RestrictionError::Exceeds { gaps, .. }) = check_within(&restriction, &native, AT_1_2)
    else {
        panic!("the RTX 50 description takes Pascal's profile");
    };
    for member in [
        "limits.max_compute_work_group_invocations 1536 beyond the device's 1024",
        "limits.max_compute_work_group_size.0 1536 beyond the device's 1024",
        "subgroup.max_compute_workgroup_subgroups 48 beyond the device's 32",
    ] {
        assert!(gaps.iter().any(|gap| gap == member), "{member}: {gaps:?}");
    }
    assert_eq!(gaps_of("nvidia-pascal-linux", &native), gaps);
    assert_eq!(gaps_of("nvidia-rtx50-linux", &native), Vec::<String>::new());
}

/// Two Raptor Lake Xe-LP devices, one translation key: the Iris Xe of RPL-P (ANV 26.2.6) and the UHD
/// Graphics 770 of RPL-S (ANV 26.2.4). Their committed captures describe the same capabilities but
/// for `maxMemoryAllocationSize`, which the driver sizes from its host's memory and no translation
/// reads (`DeviceDescription::allocation`), so the two derive one key.
#[test]
fn an_allocation_size_moves_no_translation_key() {
    let rplp = committed("intel-irisxe-rplp-anv");
    let rpls = committed("intel-uhd770-rpls-anv");
    let described = differences(&rplp, &rpls)
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    assert_eq!(described.len(), 1, "{described:?}");
    assert!(
        described[0].starts_with("allocation.max_memory_allocation_size: "),
        "{described:?}"
    );
    let key = |description| {
        crate::acceptance::derived_profile(description)
            .unwrap()
            .fingerprint()
    };
    assert_eq!(key(rplp), key(rpls));
}

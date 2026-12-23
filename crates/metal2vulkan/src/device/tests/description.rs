//! `DeviceDescription` and the Khronos JSON reader.

use super::*;

const COMMITTED: &[&str] = &[
    "amd-780m-hawkpoint-radv",
    "amd-780m-radv",
    "amd-rdna2-apu-radv",
    "gate-lavapipe",
    "gate-lavapipe-x86_64",
    "intel-arl-anv",
    "intel-irisxe-anv",
    "intel-irisxe-rplp-anv",
    "intel-uhd770-rpls-anv",
    "lavapipe",
    "moltenvk-m3",
    "nvidia-pascal-linux",
    "nvidia-rtx50-linux",
    "nvidia-rtx5080-laptop",
    "runtime-floor",
];

#[test]
fn every_committed_profile_parses() {
    let all = committed_profiles();
    let stems: Vec<&str> = all.iter().map(|(s, _)| s.as_str()).collect();
    assert_eq!(stems, COMMITTED, "the committed profile set changed");
    for (stem, text) in &all {
        let d = DeviceDescription::from_khronos_json(text, None)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(d.api_version >= ApiVersion::V1_2, "{stem}");
        // No committed document reports a feature its version requires as unsupported.
        for f in required_features(d.api_version) {
            assert!(d.has(f), "{stem} lacks required {f:?}");
        }
        assert!(d.limits.max_compute_work_group_invocations >= 128, "{stem}");
        assert!(d.limits.max_push_constants_size >= 128, "{stem}");
        assert!(d.limits.max_storage_buffer_range >= 1 << 27, "{stem}");
        assert!(
            d.limits.min_storage_buffer_offset_alignment <= 256,
            "{stem}"
        );
        assert!(
            d.subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE),
            "{stem}"
        );
    }
}

/// A profile's member names a feature by its own spelling alone.
#[test]
fn a_member_name_is_its_features_with_a_small_first_letter() {
    let of = VkFeature::of_member;
    assert_eq!(of("meshShader"), Some(VkFeature::MeshShader));
    for other in ["MeshShader", "meshshader", "meshShade", "", "\u{e9}clat"] {
        assert_eq!(of(other), None, "{other}");
    }
}

#[test]
fn device_reports_carry_identity_and_formats() {
    let m = profile("moltenvk-m3");
    assert_eq!(m.driver_id, Some(vk::DriverId::MOLTENVK));
    assert_eq!(m.vendor_id, 4203);
    assert_eq!(m.subgroup.size, 32);
    assert_eq!(m.subgroup.max_size, 32);
    assert!(m.subgroup.required_size_stages.is_empty());
    assert!(m.has(VkFeature::BufferDeviceAddress));
    assert!(m.extensions.contains(&VkExtension::ExtRobustness2));
    assert!(m
        .formats
        .supports(vk::Format::R8G8B8A8_UNORM, FormatUsage::SampledImage));
    assert!(m
        .formats
        .supports(vk::Format::R8G8B8A8_USCALED, FormatUsage::VertexBuffer));
    assert!(!m
        .formats
        .supports(vk::Format::R8G8B8A8_USCALED, FormatUsage::SampledImage));
    let nv = profile("nvidia-rtx50-linux");
    assert_eq!(nv.driver_id, Some(vk::DriverId::NVIDIA_PROPRIETARY));
    assert_eq!((nv.subgroup.min_size, nv.subgroup.max_size), (32, 32));
    assert!(nv.has(VkFeature::ShaderInt64));
}

/// `runtime-floor` is Vulkan 1.3 core and what the runtime requires of every device: the floor's
/// features (64-bit and narrow integers, narrow storage access, device addresses, writes without a
/// format) and none it leaves optional (reads without a format, 64-bit floats), and the Vulkan 1.2
/// Required Format Support tables' entries for the features it requires.
#[test]
fn runtime_floor_is_vulkan_1_3_core_and_the_runtime_s_floor() {
    let d = profile("runtime-floor");
    assert_eq!(d.api_version, ApiVersion::V1_3);
    for f in [
        VkFeature::UniformBufferStandardLayout,
        VkFeature::ShaderInt16,
        VkFeature::ShaderInt64,
        VkFeature::BufferDeviceAddress,
        VkFeature::VertexPipelineStoresAndAtomics,
        VkFeature::FragmentStoresAndAtomics,
        VkFeature::SubgroupSizeControl,
        VkFeature::StorageBuffer8BitAccess,
        VkFeature::StorageBuffer16BitAccess,
        VkFeature::ShaderStorageImageWriteWithoutFormat,
    ] {
        assert!(d.has(f), "{f:?}");
    }
    for f in [
        VkFeature::ShaderStorageImageReadWithoutFormat,
        VkFeature::ShaderFloat64,
    ] {
        assert!(!d.has(f), "{f:?}");
    }
    for usage in [
        FormatUsage::SampledImage,
        FormatUsage::SampledImageFilterLinear,
        FormatUsage::StorageImage,
        FormatUsage::ColorAttachmentBlend,
        FormatUsage::VertexBuffer,
        FormatUsage::StorageTexelBuffer,
    ] {
        assert!(
            d.formats.supports(vk::Format::R8G8B8A8_UNORM, usage),
            "{usage:?}"
        );
    }
    assert!(d
        .formats
        .supports(vk::Format::D16_UNORM, FormatUsage::DepthStencilAttachment));
    // A storage view of an 8-bit format: `shaderStorageImageExtendedFormats`, which the floor
    // requires.
    assert!(d
        .formats
        .supports(vk::Format::R8_UNORM, FormatUsage::StorageImage));
    for (format, usage) in [
        (vk::Format::D32_SFLOAT, FormatUsage::DepthStencilAttachment),
        (vk::Format::BC1_RGBA_UNORM_BLOCK, FormatUsage::SampledImage),
        (
            vk::Format::R32_SFLOAT,
            FormatUsage::SampledImageFilterLinear,
        ),
    ] {
        assert!(!d.formats.supports(format, usage), "{format:?} {usage:?}");
    }
    assert_eq!(d.driver_id, None);
    assert_eq!(d.limits.max_compute_shared_memory_size, 16384);
    assert_eq!(d.limits.max_compute_work_group_size, [1024, 1024, 64]);
    // Vulkan 1.3's least: the runtime's floor asks no push limit.
    assert_eq!(d.limits.max_push_constants_size, 128);
    assert_eq!(d.limits.min_storage_buffer_offset_alignment, 256);
}

/// `supportsNonZeroFirstInstance` comes from the KHR divisor (or 1.4) properties; an EXT-only
/// divisor or no divisor at all reports `false`.
#[test]
fn divisor_first_instance_support_follows_exposure() {
    for (stem, expected) in [
        ("lavapipe", false),
        ("moltenvk-m3", true),
        ("nvidia-rtx50-linux", true),
        ("runtime-floor", false),
        ("runtime-floor", false),
    ] {
        assert_eq!(
            profile(stem).limits.supports_non_zero_first_instance,
            expected,
            "{stem}"
        );
    }
}

/// A device that exposes only the ARM spelling of rasterization-order attachment access has the
/// same feature as one exposing the EXT spelling: the extension and its feature structure map to
/// one vocabulary entry.
#[test]
fn the_arm_spelling_of_rasterization_order_access_is_the_ext_one() {
    use crate::device::requirements::VkExtension;
    let feature = r#""VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesARM":
        {"rasterizationOrderColorAttachmentAccess": true}"#;
    let arm = doc(
        "1.2.0",
        r#""a""#,
        &format!(
            r#""a": {{"extensions": {{"VK_ARM_rasterization_order_attachment_access": 1}},
                       "features": {{{feature}}}}}"#
        ),
    );
    let d = DeviceDescription::from_khronos_json(&arm, None).unwrap();
    assert!(d
        .extensions
        .contains(&VkExtension::ExtRasterizationOrderAttachmentAccess));
    assert!(d.has(VkFeature::RasterizationOrderColorAttachmentAccess));
    // The structure without its extension is not exposed.
    let bare = doc(
        "1.2.0",
        r#""a""#,
        &format!(r#""a": {{"features": {{{feature}}}}}"#),
    );
    let d = DeviceDescription::from_khronos_json(&bare, None).unwrap();
    assert!(!d.has(VkFeature::RasterizationOrderColorAttachmentAccess));
}

/// A profile's `m2v_color_attachment_sample_counts` entry states each color attachment format's
/// own sample counts, which no profiles-schema structure holds: the reader puts them on the
/// format's properties. An entry for another profile states nothing for this one, and a format
/// outside the registry, one the profile does not state as a color attachment, a sample count
/// outside the registry, and a malformed entry are refused.
#[test]
fn color_attachment_sample_counts_are_read_from_their_block() {
    let block = r#""a": {"formats": {
        "VK_FORMAT_R32G32B32A32_UINT": {"VkFormatProperties": {
            "optimalTilingFeatures": ["VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT"]}},
        "VK_FORMAT_R8_UNORM": {"VkFormatProperties": {
            "optimalTilingFeatures": ["VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT"]}}}}"#;
    let with = |counts: &str| {
        let base = doc("1.2.0", r#""a""#, block);
        format!(
            r#"{{"m2v_color_attachment_sample_counts": {counts}, {}"#,
            base.trim_start().strip_prefix('{').unwrap()
        )
    };
    let counts = |json: &str, format: vk::Format| {
        DeviceDescription::from_khronos_json(json, None)
            .unwrap()
            .formats
            .formats[&format]
            .color_attachment_sample_counts
    };
    let uint = vk::Format::R32G32B32A32_UINT;
    let stated = with(
        r#"{"VP_TEST": {"VK_FORMAT_R32G32B32A32_UINT":
            ["VK_SAMPLE_COUNT_1_BIT", "VK_SAMPLE_COUNT_4_BIT"]}}"#,
    );
    assert_eq!(
        counts(&stated, uint),
        vk::SampleCountFlags::COUNT_1 | vk::SampleCountFlags::COUNT_4
    );
    assert!(counts(&doc("1.2.0", r#""a""#, block), uint).is_empty());
    let other = with(r#"{"VP_OTHER": {"VK_FORMAT_R32G32B32A32_UINT": ["VK_SAMPLE_COUNT_4_BIT"]}}"#);
    assert!(counts(&other, uint).is_empty());
    for refused in [
        r#"{"VP_TEST": {"VK_FORMAT_NOT_A_FORMAT": ["VK_SAMPLE_COUNT_1_BIT"]}}"#,
        r#"{"VP_TEST": {"VK_FORMAT_R8_UNORM": ["VK_SAMPLE_COUNT_1_BIT"]}}"#,
        r#"{"VP_TEST": {"VK_FORMAT_R8G8B8A8_UNORM": ["VK_SAMPLE_COUNT_1_BIT"]}}"#,
        r#"{"VP_TEST": {"VK_FORMAT_R32G32B32A32_UINT": ["VK_SAMPLE_COUNT_3_BIT"]}}"#,
        r#"{"VP_TEST": {"VK_FORMAT_R32G32B32A32_UINT": "VK_SAMPLE_COUNT_1_BIT"}}"#,
        r#"{"VP_TEST": []}"#,
        r#"[]"#,
    ] {
        assert!(
            DeviceDescription::from_khronos_json(&with(refused), None).is_err(),
            "{refused}"
        );
    }
}

/// A document that still holds the former top-level `m2v_deviations` object is refused, whatever
/// it states, so a statement is never silently dropped: translation takes no deviation, and reads
/// no driver identity (`Device::from_queries`).
#[test]
fn a_stated_deviation_is_refused() {
    let base = doc("1.2.0", r#""a""#, r#""a": {}"#);
    assert!(DeviceDescription::from_khronos_json(&base, None).is_ok());
    for deviations in [
        r#"{"VP_TEST": {"metalSampler": {"rule": "r"}}}"#,
        r#"{"VP_OTHER": {}}"#,
        r#"{}"#,
    ] {
        let stated = format!(
            r#"{{"m2v_deviations": {deviations}, {}"#,
            base.trim_start().strip_prefix('{').unwrap()
        );
        assert!(
            DeviceDescription::from_khronos_json(&stated, None).is_err(),
            "{deviations}"
        );
    }
}

/// The portability subset's `minVertexInputBindingStrideAlignment` is read where
/// `VK_KHR_portability_subset` is exposed (the committed MoltenVK capture reports 1), is the most
/// restrictive value when such a document omits it, and is absent on every other device.
#[test]
fn portability_stride_alignment_follows_exposure() {
    assert_eq!(
        profile("moltenvk-m3")
            .limits
            .min_vertex_input_binding_stride_alignment,
        Some(1)
    );
    for stem in [
        "lavapipe",
        "nvidia-rtx50-linux",
        "runtime-floor",
        "amd-780m-radv",
    ] {
        assert_eq!(
            profile(stem)
                .limits
                .min_vertex_input_binding_stride_alignment,
            None,
            "{stem}"
        );
    }
    let props = r#""properties": {"VkPhysicalDevicePortabilitySubsetPropertiesKHR":
        {"minVertexInputBindingStrideAlignment": 4}}"#;
    let with = doc(
        "1.2.0",
        r#""a""#,
        &format!(r#""a": {{"extensions": {{"VK_KHR_portability_subset": 1}}, {props}}}"#),
    );
    let l = DeviceDescription::from_khronos_json(&with, None)
        .unwrap()
        .limits;
    assert_eq!(l.min_vertex_input_binding_stride_alignment, Some(4));
    assert!(l.portable_vertex_stride(8) && l.portable_vertex_stride(4));
    assert!(!l.portable_vertex_stride(6) && !l.portable_vertex_stride(0));
    let without = doc("1.2.0", r#""a""#, &format!(r#""a": {{{props}}}"#));
    let l = DeviceDescription::from_khronos_json(&without, None)
        .unwrap()
        .limits;
    assert_eq!(l.min_vertex_input_binding_stride_alignment, None);
    assert!(l.portable_vertex_stride(0) && l.portable_vertex_stride(6));
    let unreported = doc(
        "1.2.0",
        r#""a""#,
        r#""a": {"extensions": {"VK_KHR_portability_subset": 1}}"#,
    );
    let l = DeviceDescription::from_khronos_json(&unreported, None)
        .unwrap()
        .limits;
    assert_eq!(l.min_vertex_input_binding_stride_alignment, Some(u32::MAX));
}

/// The acceleration-structure limits are read from their extension's property structure where
/// the extension is exposed: as reported, the required minimum (16) when omitted, and 0 without
/// the extension.
#[test]
fn acceleration_structure_limits_read_their_property_structure() {
    let lavapipe = profile("lavapipe").limits;
    assert_eq!(
        lavapipe.max_per_stage_descriptor_acceleration_structures,
        1_015_808
    );
    assert_eq!(
        lavapipe.max_descriptor_set_acceleration_structures,
        1_015_808
    );
    let props = r#""properties": {"VkPhysicalDeviceAccelerationStructurePropertiesKHR":
        {"maxPerStageDescriptorAccelerationStructures": 1000,
         "maxDescriptorSetAccelerationStructures": 2000}}"#;
    let read = |blocks: &str| {
        DeviceDescription::from_khronos_json(&doc("1.2.0", r#""a""#, blocks), None)
            .unwrap()
            .limits
    };
    let extension = r#""extensions": {"VK_KHR_acceleration_structure": 13}"#;
    let l = read(&format!(r#""a": {{{extension}, {props}}}"#));
    assert_eq!(l.max_per_stage_descriptor_acceleration_structures, 1000);
    assert_eq!(l.max_descriptor_set_acceleration_structures, 2000);
    let l = read(&format!(r#""a": {{{extension}}}"#));
    assert_eq!(l.max_per_stage_descriptor_acceleration_structures, 16);
    assert_eq!(l.max_descriptor_set_acceleration_structures, 16);
    let l = read(&format!(r#""a": {{{props}}}"#));
    assert_eq!(l.max_per_stage_descriptor_acceleration_structures, 0);
    assert_eq!(l.max_descriptor_set_acceleration_structures, 0);
}

/// `nonStrictWideLinesUseParallelogram` is read where `VK_KHR_maintenance5` is exposed, from its
/// extension's property structure as from the Vulkan 1.4 one (a capture of a Vulkan 1.3 device
/// carries only the first), and is false without the extension or where unstated.
#[test]
fn wide_line_parallelograms_read_the_maintenance5_structure() {
    assert!(
        profile("amd-780m-radv")
            .limits
            .non_strict_wide_lines_use_parallelogram
    );
    assert!(
        !profile("lavapipe")
            .limits
            .non_strict_wide_lines_use_parallelogram
    );
    let read = |api: &str, blocks: &str| {
        DeviceDescription::from_khronos_json(&doc(api, r#""a""#, blocks), None)
            .unwrap()
            .limits
            .non_strict_wide_lines_use_parallelogram
    };
    let extension = r#""extensions": {"VK_KHR_maintenance5": 1}"#;
    for structure in [
        "VkPhysicalDeviceMaintenance5PropertiesKHR",
        "VkPhysicalDeviceMaintenance5Properties",
    ] {
        let props = format!(
            r#""properties": {{"{structure}": {{"nonStrictWideLinesUseParallelogram": true}}}}"#
        );
        assert!(
            read("1.3.0", &format!(r#""a": {{{extension}, {props}}}"#)),
            "{structure}"
        );
        assert!(
            !read("1.3.0", &format!(r#""a": {{{props}}}"#)),
            "{structure}"
        );
    }
    let v14 = r#""properties": {"VkPhysicalDeviceVulkan14Properties":
        {"nonStrictWideLinesUseParallelogram": true}}"#;
    assert!(read("1.4.0", &format!(r#""a": {{{v14}}}"#)));
    assert!(!read("1.3.0", &format!(r#""a": {{{extension}}}"#)));
}

/// `earlyFragmentMultisampleCoverageAfterSampleCounting` is read where `VK_KHR_maintenance5` is
/// exposed, as each captured device states it (RADV on the 780M sets it, ANV on the Iris Xe of
/// RPL-P does not), and is false without the extension.
#[test]
fn early_coverage_after_counting_reads_the_maintenance5_structure() {
    let after = |name| {
        profile(name)
            .limits
            .early_fragment_multisample_coverage_after_sample_counting
    };
    assert!(after("amd-780m-radv"));
    assert!(!after("intel-irisxe-rplp-anv"));
    let props = r#""properties": {"VkPhysicalDeviceMaintenance5Properties":
        {"earlyFragmentMultisampleCoverageAfterSampleCounting": true}}"#;
    let read = |blocks: &str| {
        DeviceDescription::from_khronos_json(&doc("1.3.0", r#""a""#, blocks), None)
            .unwrap()
            .limits
            .early_fragment_multisample_coverage_after_sample_counting
    };
    let extension = r#""extensions": {"VK_KHR_maintenance5": 1}"#;
    assert!(read(&format!(r#""a": {{{extension}, {props}}}"#)));
    assert!(!read(&format!(r#""a": {{{props}}}"#)));
}

#[test]
fn profile_documents_imply_version_required_features() {
    // The LunarG baseline lists 1.2 structures but not every member 1.2 requires.
    let d = profile("runtime-floor");
    assert!(d.has(VkFeature::ShaderSubgroupExtendedTypes));
    assert!(d.has(VkFeature::UniformBufferStandardLayout));
}

fn doc(api: &str, caps: &str, blocks: &str) -> String {
    format!(
        r#"{{"capabilities": {{{blocks}}},
            "profiles": {{"VP_TEST": {{"api-version": "{api}", "capabilities": [{caps}]}}}}}}"#
    )
}

#[test]
fn extension_structures_need_their_extension_or_promotion() {
    let features = r#""VkPhysicalDeviceShaderAtomicFloatFeaturesEXT": {"shaderBufferFloat32Atomics": true},
        "VkPhysicalDeviceImageRobustnessFeaturesEXT": {"robustImageAccess": true},
        "VkPhysicalDeviceScalarBlockLayoutFeaturesEXT": {"scalarBlockLayout": true}"#;
    let without = doc(
        "1.2.0",
        r#""a""#,
        &format!(r#""a": {{"features": {{{features}}}}}"#),
    );
    let d = DeviceDescription::from_khronos_json(&without, None).unwrap();
    assert!(!d.has(VkFeature::ShaderBufferFloat32Atomics));
    assert!(!d.has(VkFeature::RobustImageAccess));
    // Promoted to 1.2: the extension structure counts without the extension.
    assert!(d.has(VkFeature::ScalarBlockLayout));
    let with = doc(
        "1.2.0",
        r#""a""#,
        &format!(
            r#""a": {{"extensions": {{"VK_EXT_shader_atomic_float": 1, "VK_EXT_image_robustness": 1}},
                       "features": {{{features}}}}}"#
        ),
    );
    let d = DeviceDescription::from_khronos_json(&with, None).unwrap();
    assert!(d.has(VkFeature::ShaderBufferFloat32Atomics));
    assert!(d.has(VkFeature::RobustImageAccess));
    // A 1.3 structure on a 1.2 device is not exposed.
    let early = doc(
        "1.2.0",
        r#""a""#,
        r#""a": {"features": {"VkPhysicalDeviceVulkan13Features": {"computeFullSubgroups": true}}}"#,
    );
    let d = DeviceDescription::from_khronos_json(&early, None).unwrap();
    assert!(!d.has(VkFeature::ComputeFullSubgroups));
}

/// A structure of an extension the reader does not take supplies no feature, though its member has
/// the name of one that does.
#[test]
fn another_extensions_member_of_the_same_name_does_not_count() {
    let read = |features: &str| {
        let block = format!(
            r#""a": {{"extensions": {{"VK_EXT_mesh_shader": 1}}, "features": {{{features}}}}}"#
        );
        DeviceDescription::from_khronos_json(&doc("1.2.0", r#""a""#, &block), None).unwrap()
    };
    let d = read(
        r#""VkPhysicalDeviceBufferDeviceAddressFeaturesEXT": {"bufferDeviceAddress": true},
           "VkPhysicalDeviceMeshShaderFeaturesNV": {"meshShader": true}"#,
    );
    assert!(!d.has(VkFeature::BufferDeviceAddress));
    assert!(!d.has(VkFeature::MeshShader));
    let d = read(
        r#""VkPhysicalDeviceBufferDeviceAddressFeaturesKHR": {"bufferDeviceAddress": true},
           "VkPhysicalDeviceMeshShaderFeaturesEXT": {"meshShader": true}"#,
    );
    assert!(d.has(VkFeature::BufferDeviceAddress));
    assert!(d.has(VkFeature::MeshShader));
}

/// What the reader makes of the features of each committed profile, by their number and the FNV-1a
/// hash of their names in the vocabulary's order. Golden: a change is deliberate.
#[test]
fn the_committed_profiles_state_these_features() {
    const READ: &[(&str, usize, u64)] = &[
        ("amd-780m-hawkpoint-radv", 111, 0x41e0_1981_a0a0_89e2),
        ("amd-780m-radv", 111, 0x41e0_1981_a0a0_89e2),
        ("amd-rdna2-apu-radv", 111, 0x41e0_1981_a0a0_89e2),
        ("gate-lavapipe", 107, 0xff51_be11_f973_43ed),
        ("gate-lavapipe-x86_64", 107, 0xff51_be11_f973_43ed),
        ("intel-arl-anv", 108, 0x5060_afef_4b2d_cbe0),
        ("intel-irisxe-anv", 99, 0x128c_673a_4ec7_8a67),
        ("intel-irisxe-rplp-anv", 99, 0x128c_673a_4ec7_8a67),
        ("intel-uhd770-rpls-anv", 99, 0x128c_673a_4ec7_8a67),
        ("lavapipe", 107, 0xff51_be11_f973_43ed),
        ("moltenvk-m3", 96, 0x15f8_36f2_5944_d3fd),
        ("nvidia-pascal-linux", 100, 0x8069_f953_4ed9_2027),
        ("nvidia-rtx50-linux", 109, 0x4f13_2fad_8b56_e9bd),
        ("nvidia-rtx5080-laptop", 109, 0x4f13_2fad_8b56_e9bd),
        ("runtime-floor", 63, 0x9c83_a141_18ab_d3e6),
    ];
    let read: Vec<(String, usize, u64)> = crate::metal::format::tests::committed_descriptions()
        .into_iter()
        .map(|(stem, desc)| {
            let names = VkFeature::ALL.iter().filter(|f| desc.has(**f));
            let hash = (names.clone())
                .flat_map(|f| format!("{f:?};").into_bytes())
                .fold(0xcbf2_9ce4_8422_2325, |hash: u64, byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
                });
            (stem, names.count(), hash)
        })
        .collect();
    let rows = |rows: &[(&str, usize, u64)]| format!("{rows:#x?}");
    let read: Vec<_> = read.iter().map(|(s, n, h)| (s.as_str(), *n, *h)).collect();
    assert_eq!(rows(&read), rows(READ));
}

/// `maintenance8` is read from its extension structure only when `VK_KHR_maintenance8` is listed
/// (no core version promotes it); the committed device reports that list it enable it.
#[test]
fn maintenance8_reads_its_extension_structure() {
    let m8 = r#""VkPhysicalDeviceMaintenance8FeaturesKHR": {"maintenance8": true}"#;
    let without = doc(
        "1.4.0",
        r#""a""#,
        &format!(r#""a": {{"features": {{{m8}}}}}"#),
    );
    let d = DeviceDescription::from_khronos_json(&without, None).unwrap();
    assert!(!d.has(VkFeature::Maintenance8));
    assert!(!d.extensions.contains(&VkExtension::KhrMaintenance8));
    let with = doc(
        "1.2.0",
        r#""a""#,
        &format!(r#""a": {{"extensions": {{"VK_KHR_maintenance8": 1}}, "features": {{{m8}}}}}"#),
    );
    let d = DeviceDescription::from_khronos_json(&with, None).unwrap();
    assert!(d.has(VkFeature::Maintenance8));
    assert!(d.extensions.contains(&VkExtension::KhrMaintenance8));
    for (stem, expected) in [
        ("amd-rdna2-apu-radv", true),
        ("amd-780m-radv", true),
        ("intel-arl-anv", true),
        ("intel-irisxe-anv", true),
        ("lavapipe", true),
        ("runtime-floor", false),
        ("moltenvk-m3", true),
        ("nvidia-pascal-linux", true),
        ("nvidia-rtx50-linux", true),
        ("runtime-floor", false),
        ("runtime-floor", false),
        ("runtime-floor", false),
    ] {
        assert_eq!(
            profile(stem).has(VkFeature::Maintenance8),
            expected,
            "{stem}"
        );
    }
}

/// The border-color swizzle features are read from their extension structure only when
/// `VK_EXT_border_color_swizzle` is listed, and the named extensions reach the description by their
/// registry names.
#[test]
fn border_color_swizzle_and_format_extensions_are_read() {
    let bcs = r#""VkPhysicalDeviceBorderColorSwizzleFeaturesEXT":
        {"borderColorSwizzle": true, "borderColorSwizzleFromImage": true}"#;
    let without = doc(
        "1.4.0",
        r#""a""#,
        &format!(r#""a": {{"features": {{{bcs}}}}}"#),
    );
    let d = DeviceDescription::from_khronos_json(&without, None).unwrap();
    assert!(!d.has(VkFeature::BorderColorSwizzle));
    assert!(!d.has(VkFeature::BorderColorSwizzleFromImage));
    let with = doc(
        "1.2.0",
        r#""a""#,
        &format!(
            r#""a": {{"extensions": {{"VK_EXT_border_color_swizzle": 1,
                "VK_EXT_custom_border_color": 1}}, "features": {{{bcs}}}}}"#
        ),
    );
    let d = DeviceDescription::from_khronos_json(&with, None).unwrap();
    assert!(d.has(VkFeature::BorderColorSwizzle));
    assert!(d.has(VkFeature::BorderColorSwizzleFromImage));
    assert!(d.extensions.contains(&VkExtension::ExtBorderColorSwizzle));
    assert!(d.extensions.contains(&VkExtension::ExtCustomBorderColor));
    for stem in ["amd-780m-radv", "intel-arl-anv", "lavapipe"] {
        assert!(
            profile(stem).has(VkFeature::BorderColorSwizzleFromImage),
            "{stem}"
        );
    }
    let mvk = profile("moltenvk-m3");
    for ext in [
        VkExtension::KhrMaintenance5,
        VkExtension::ExtTextureCompressionAstcHdr,
        VkExtension::ImgFormatPvrtc,
        VkExtension::KhrPortabilitySubset,
    ] {
        assert!(mvk.extensions.contains(&ext), "moltenvk-m3 lists {ext:?}");
    }
    assert!(!profile("runtime-floor")
        .extensions
        .contains(&VkExtension::KhrPortabilitySubset));
}

#[test]
fn explicit_false_overrides_the_version_requirement() {
    let text = doc(
        "1.2.0",
        r#""a""#,
        r#""a": {"features": {"VkPhysicalDeviceVulkan12Features": {"uniformBufferStandardLayout": false}}}"#,
    );
    let d = DeviceDescription::from_khronos_json(&text, None).unwrap();
    assert!(!d.has(VkFeature::UniformBufferStandardLayout));
    assert!(d.has(VkFeature::ShaderSubgroupExtendedTypes));
}

#[test]
fn blocks_merge_to_the_more_capable_value() {
    let text = doc(
        "1.2.0",
        r#""a", "b""#,
        r#""a": {"properties": {"VkPhysicalDeviceProperties": {"limits": {
                    "maxComputeSharedMemorySize": 32768, "minStorageBufferOffsetAlignment": 64,
                    "maxComputeWorkGroupSize": [1024, 64, 64],
                    "framebufferColorSampleCounts": ["VK_SAMPLE_COUNT_1_BIT"]}},
                  "VkPhysicalDeviceVulkan11Properties": {"subgroupSupportedStages": ["VK_SHADER_STAGE_COMPUTE_BIT"]}},
                 "features": {"VkPhysicalDeviceFeatures": {"shaderInt64": false}}},
           "b": {"properties": {"VkPhysicalDeviceProperties": {"limits": {
                    "maxComputeSharedMemorySize": 16384, "minStorageBufferOffsetAlignment": 256,
                    "maxComputeWorkGroupSize": [128, 1024, 1],
                    "framebufferColorSampleCounts": ["VK_SAMPLE_COUNT_4_BIT"]}},
                  "VkPhysicalDeviceVulkan11Properties": {"subgroupSupportedStages": ["VK_SHADER_STAGE_FRAGMENT_BIT"]},
                  "VkPhysicalDeviceUnrelatedVendorPropertiesXYZ": {"maxComputeSharedMemorySize": 1}},
                 "features": {"VkPhysicalDeviceFeatures": {"shaderInt64": true}}}"#,
    );
    let d = DeviceDescription::from_khronos_json(&text, None).unwrap();
    assert_eq!(d.limits.max_compute_shared_memory_size, 32768);
    assert_eq!(d.limits.min_storage_buffer_offset_alignment, 64);
    assert_eq!(d.limits.max_compute_work_group_size, [1024, 1024, 64]);
    assert_eq!(
        d.limits.framebuffer_color_sample_counts,
        vk::SampleCountFlags::COUNT_1 | vk::SampleCountFlags::COUNT_4
    );
    assert_eq!(
        d.subgroup.supported_stages,
        vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT
    );
    assert!(d.has(VkFeature::ShaderInt64));
    // Omitted core limits are the version's required values; other omitted maxima are zero.
    assert_eq!(d.limits.min_uniform_buffer_offset_alignment, 256);
    assert_eq!(d.limits.max_uniform_buffer_range, 16384);
    assert_eq!(d.allocation.max_buffer_size, 0);
}

#[test]
fn malformed_documents_are_typed_errors() {
    let bad = |text: &str| match DeviceDescription::from_khronos_json(text, None) {
        Err(Error::InvalidDescriptor(DescriptorError::DeviceDescription { .. })) => {}
        other => panic!("{text}: {other:?}"),
    };
    bad("not json");
    bad(r#"{"capabilities": {}}"#);
    bad(&doc("1.2", r#""missing""#, ""));
    bad(&doc("one.two", r#""a""#, r#""a": {}"#));
    bad(&doc("1.2.0", r#"["a", "b"]"#, r#""a": {}, "b": {}"#));
    bad(&doc(
        "1.2.0",
        r#""a""#,
        r#""a": {"properties": {"VkPhysicalDeviceProperties": {"limits": {"maxComputeWorkGroupSize": [1, 2]}}}}"#,
    ));
    let two = r#"{"capabilities": {"a": {}}, "profiles": {
        "P1": {"api-version": "1.2.0", "capabilities": ["a"]},
        "P2": {"api-version": "1.3.0", "capabilities": ["a"]}}}"#;
    bad(two);
    let d = DeviceDescription::from_khronos_json(two, Some("P2")).unwrap();
    assert_eq!(d.api_version, ApiVersion::V1_3);
    assert!(DeviceDescription::from_khronos_json(two, Some("P3")).is_err());
}

#[test]
fn required_features_are_cumulative() {
    let v12: Vec<_> = required_features(ApiVersion::V1_2).collect();
    let v13: Vec<_> = required_features(ApiVersion::V1_3).collect();
    assert!(v12.contains(&VkFeature::UniformBufferStandardLayout));
    assert!(!v12.contains(&VkFeature::SubgroupSizeControl));
    assert!(v13.starts_with(&v12));
    assert!(v13.contains(&VkFeature::SubgroupSizeControl));
}

/// With feature `serde`, every committed description survives a JSON round trip unchanged, and the
/// `Device` rebuilt from the decoded description has the original's profile fingerprint, or, where
/// the description cannot take the identity domains (without `bufferDeviceAddress` and
/// `shaderInt64`), the same refusal: what an out-of-process compile worker needs to compile for the
/// consumer's device (worker recipe step 1).
#[cfg(feature = "serde")]
#[test]
fn descriptions_round_trip_through_serde() {
    for (stem, text) in committed_profiles() {
        let description = DeviceDescription::from_khronos_json(&text, None).unwrap();
        let json = serde_json::to_string(&description).unwrap();
        let decoded: DeviceDescription = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, description, "{stem}");
        let original = Device::from_queries(description.clone());
        let rebuilt = Device::from_queries(decoded.clone());
        match (original, rebuilt) {
            (Ok(original), Ok(rebuilt)) => assert_eq!(
                rebuilt.profile().fingerprint(),
                original.profile().fingerprint(),
                "{stem}"
            ),
            (Err(original), Err(rebuilt)) => {
                assert_eq!(rebuilt.to_string(), original.to_string(), "{stem}")
            }
            (original, rebuilt) => panic!(
                "{stem}: the original derives {}, the decoded description {}",
                original.is_ok(),
                rebuilt.is_ok()
            ),
        }
    }
}

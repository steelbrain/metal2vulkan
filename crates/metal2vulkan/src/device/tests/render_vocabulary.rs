//! The render runtime's vocabulary, member by member against each committed
//! profile's source: every committed profile states each member it can have, and the description
//! reads, derives and enables exactly what the source states.

use std::collections::BTreeSet;

use super::*;
use crate::device::requirements::VkProperty;
use serde_json::Value;

/// Every value stated under the key `member` in `v`, depth first: a member a profile states in
/// several structures (`VkPhysicalDeviceVulkan12Properties` and the structure it absorbed) or
/// blocks is stated in each.
fn stated(v: &Value, member: &str, out: &mut Vec<Value>) {
    match v {
        Value::Object(map) => {
            for (key, child) in map {
                if key == member {
                    out.push(child.clone());
                }
                stated(child, member, out);
            }
        }
        Value::Array(items) => {
            for child in items {
                stated(child, member, out);
            }
        }
        _ => {}
    }
}

/// Whether some block states `member` true in a structure named `structure`.
fn stated_true(json: &Value, structure: &str, member: &str) -> bool {
    let mut structures = Vec::new();
    stated(&json["capabilities"], structure, &mut structures);
    structures
        .iter()
        .any(|s| s.get(member) == Some(&Value::Bool(true)))
}

/// The render runtime's features, each with its structure, its member, and the extension that
/// exposes it (`None`: `VkPhysicalDeviceFeatures`, Vulkan 1.0).
const FEATURES: [(&str, &str, VkFeature, Option<VkExtension>); 6] = [
    (
        "VkPhysicalDeviceFeatures",
        "fullDrawIndexUint32",
        VkFeature::FullDrawIndexUint32,
        None,
    ),
    (
        "VkPhysicalDevicePortabilitySubsetFeaturesKHR",
        "multisampleArrayImage",
        VkFeature::MultisampleArrayImage,
        Some(VkExtension::KhrPortabilitySubset),
    ),
    (
        "VkPhysicalDevicePortabilitySubsetFeaturesKHR",
        "imageView2DOn3DImage",
        VkFeature::ImageView2DOn3DImage,
        Some(VkExtension::KhrPortabilitySubset),
    ),
    (
        "VkPhysicalDevicePortabilitySubsetFeaturesKHR",
        "separateStencilMaskRef",
        VkFeature::SeparateStencilMaskRef,
        Some(VkExtension::KhrPortabilitySubset),
    ),
    (
        "VkPhysicalDevicePortabilitySubsetFeaturesKHR",
        "imageViewFormatSwizzle",
        VkFeature::ImageViewFormatSwizzle,
        Some(VkExtension::KhrPortabilitySubset),
    ),
    (
        "VkPhysicalDevicePortabilitySubsetFeaturesKHR",
        "pointPolygons",
        VkFeature::PointPolygons,
        Some(VkExtension::KhrPortabilitySubset),
    ),
];

/// Each feature is read, and enabled, exactly where the profile's source states it true in an
/// exposed structure (or its version requires it: `fullDrawIndexUint32` from Vulkan 1.4). Where
/// the source lists the feature's extension it states the member, true or false; a member a
/// source does not state reads as absent, and is refused. The sample locations' extension is
/// enabled exactly where the source lists it. Every committed profile states `fullDrawIndexUint32`.
#[test]
fn render_features_follow_each_source() {
    let mut listed = 0;
    for (stem, text) in committed_profiles() {
        let json: Value = serde_json::from_str(&text).unwrap();
        let desc = DeviceDescription::from_khronos_json(&text, None).unwrap();
        let dev = Device::from_queries(desc.clone()).unwrap();
        let enabled = &dev.profile().fields().enabled;
        for (structure, member, feature, extension) in FEATURES {
            let exposed = extension.is_none_or(|e| desc.extensions.contains(&e));
            let mut members = Vec::new();
            stated(&json["capabilities"], structure, &mut members);
            let states = members.iter().any(|m| m.get(member).is_some());
            if extension.is_some() {
                assert_eq!(states, exposed, "{stem}: {structure}.{member}");
            } else {
                assert!(states, "{stem}: {member}");
            }
            let required = required_features(desc.api_version).any(|f| f == feature);
            let want = exposed && (stated_true(&json, structure, member) || required);
            assert_eq!(desc.features.contains(&feature), want, "{stem}: {member}");
            assert_eq!(
                enabled.features.contains(&feature),
                want,
                "{stem}: {member}"
            );
        }
        let has = desc.extensions.contains(&VkExtension::ExtSampleLocations);
        assert_eq!(
            enabled
                .extensions
                .contains(&VkExtension::ExtSampleLocations),
            has,
            "{stem}"
        );
        listed += usize::from(has);
    }
    // Every Linux venue and MoltenVK list the sample locations.
    assert!(listed >= 10, "{listed} profiles list them");
}

/// Each sample count a profile states for a color attachment format (its
/// `m2v_color_attachment_sample_counts` entry) derives one
/// `VkProperty::ColorAttachmentSampleCount`, and nothing else derives one: a profile without the
/// entry has none.
#[test]
fn each_stated_color_attachment_sample_count_derives_its_property() {
    let mut with_counts = 0;
    for (stem, text) in committed_profiles() {
        let json: Value = serde_json::from_str(&text).unwrap();
        let desc = DeviceDescription::from_khronos_json(&text, None).unwrap();
        let dev = Device::from_queries(desc.clone()).unwrap();
        let derived: BTreeSet<(vk::Format, u32)> = dev
            .profile()
            .fields()
            .enabled
            .properties
            .iter()
            .filter_map(|p| match *p {
                VkProperty::ColorAttachmentSampleCount(format, count) => Some((format, count)),
                _ => None,
            })
            .collect();
        let stated: BTreeSet<(vk::Format, u32)> = desc
            .formats
            .formats
            .iter()
            .flat_map(|(&format, p)| {
                (0..7)
                    .map(|shift| 1u32 << shift)
                    .filter(|&count| {
                        p.color_attachment_sample_counts
                            .contains(vk::SampleCountFlags::from_raw(count))
                    })
                    .map(move |count| (format, count))
            })
            .collect();
        assert_eq!(derived, stated, "{stem}");
        let entry = json.get("m2v_color_attachment_sample_counts").is_some();
        assert_eq!(!stated.is_empty(), entry, "{stem}");
        with_counts += usize::from(entry);
    }
    assert!(with_counts > 0);
}

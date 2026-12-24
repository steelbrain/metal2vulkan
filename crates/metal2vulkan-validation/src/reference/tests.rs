//! The reference list and its identities over synthetic inputs, and the committed list.

use super::testing::{identity, primary};
use super::*;

/// An environment's ID is produced from its identity, so identical hosts produce one ID.
#[test]
fn an_environment_id_is_produced_from_its_identity() {
    assert_eq!(
        identity("Apple M3 Max", "26.7").environment_id(),
        "apple-m3-max-macos26.7"
    );
    assert_eq!(
        identity("Apple M4", "27.0.1").environment_id(),
        "apple-m4-macos27.0.1"
    );
    let mut references = References { primary: primary() };
    references.check().unwrap();
    references.primary.environment_id = "my-mac".into();
    assert!(references
        .check()
        .unwrap_err()
        .contains("its identity produces the ID"));
}

/// A row is held to the members it records, or to them all when strict (a host that records), and
/// every row records the device and the OS.
#[test]
fn a_row_is_held_to_the_identity_it_records() {
    let declared = identity("Apple M3 Max", "26.7");
    let full = Value::Object(declared.record());
    assert!(declared.differences(&full, true).is_empty());
    // A legacy row: the device, the OS, and the architecture, nothing of the toolchain.
    let legacy = serde_json::json!({
        "device": "Apple M3 Max", "os": "26.7", "architecture": "aarch64"
    });
    assert!(declared.differences(&legacy, false).is_empty());
    assert_eq!(declared.differences(&legacy, true).len(), 4);
    // An OS or Xcode update shows in the recorded members.
    let mut updated = declared.record();
    updated.insert("os_build".into(), "25H1".into());
    let differences = declared.differences(&Value::Object(updated), false);
    assert_eq!(differences, ["os_build: \"25A1\" (\"25H1\")"]);
    // The device and the OS are always required.
    assert_eq!(
        declared.differences(&serde_json::json!({}), false),
        [
            "device: \"Apple M3 Max\" (unrecorded)",
            "os: \"26.7\" (unrecorded)"
        ]
    );
}

/// The committed reference list parses, and its reference is the Apple M3 Max.
#[test]
fn the_committed_reference_list_parses() {
    let references = References::load(&References::committed_path()).unwrap();
    assert_eq!(
        references.primary.environment_id,
        "apple-m3-max-macos27.0.1"
    );
    assert_eq!(references.primary.identity.device, "Apple M3 Max");
}

/// The oracle's identity probes read what the host tools print: the AGX accelerator's GPU core
/// count, the selected Xcode's build, and the Metal toolchain's first line.
#[test]
fn the_identity_probes_read_what_the_host_tools_print() {
    let ioreg = r#"+-o AGXAcceleratorG15X  <class AGXAcceleratorG15X, id 0x10000043f, registered>
    {
      "IOMatchedAtBoot" = Yes
      "gpu-core-count" = 40
      "MetalPluginName" = "AGXMetalG15X_M1"
    }"#;
    assert_eq!(parse_gpu_cores(ioreg), Ok(40));
    assert!(parse_gpu_cores("{}").unwrap_err().contains("no AGX"));
    let twice = format!("{ioreg}\n      \"gpu-core-count\" = 10\n");
    assert!(parse_gpu_cores(&twice).unwrap_err().contains("several"));
    assert!(parse_gpu_cores("  \"gpu-core-count\" = <28000000>")
        .unwrap_err()
        .contains("states gpu-core-count as"));

    let plist = r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
	<key>CFBundleShortVersionString</key>
	<string>27.0</string>
	<key>ProductBuildVersion</key>
	<string>27A266a</string>
</dict>
</plist>"#;
    assert_eq!(parse_xcode_build(plist), Ok("27A266a".into()));
    assert!(parse_xcode_build("<dict></dict>").is_err());

    let version = "Apple metal version 32023.921 (metalfe-32023.921.6)\n\
                   Target: air64-apple-darwin25.6.0\nThread model: posix\n";
    assert_eq!(
        parse_metal_toolchain(version),
        Ok("Apple metal version 32023.921 (metalfe-32023.921.6)".into())
    );
    assert!(parse_metal_toolchain("xcrun: error: unable to find utility").is_err());
}

/// A row records the identity the oracle read, and reads back as it.
#[test]
fn a_recorded_identity_reads_back_only_when_whole() {
    let declared = identity("Apple M4", "27.0.1");
    let mut environment = declared.record();
    environment.insert("architecture".into(), "aarch64".into());
    assert_eq!(
        MetalIdentity::recorded(&Value::Object(environment.clone())),
        Some(declared)
    );
    environment.remove("xcode_build");
    assert_eq!(MetalIdentity::recorded(&Value::Object(environment)), None);
}

/// The oracle records under a declared reference environment only on a host of its identity;
/// an environment the list does not name records on any host.
#[test]
fn a_reference_environment_records_only_on_a_host_of_its_identity() {
    let references = super::testing::references();
    let primary = primary();
    admit_recording(&references, &primary.environment_id, &primary.identity).unwrap();
    // Another device under the reference's ID, and the reference after an Xcode update.
    let other = identity("Test GPU Mini", "2.0");
    let refused = admit_recording(&references, &primary.environment_id, &other).unwrap_err();
    assert!(
        refused.contains("device: \"Test GPU\" (\"Test GPU Mini\")"),
        "{refused}"
    );
    assert!(refused.contains(&other.environment_id()), "{refused}");
    let mut updated = primary.identity.clone();
    updated.xcode_build = "27B1".into();
    let refused = admit_recording(&references, &primary.environment_id, &updated).unwrap_err();
    assert!(
        refused.contains("xcode_build: \"27A1\" (\"27B1\")"),
        "{refused}"
    );
    // An environment the list does not name.
    admit_recording(&references, "scratch-env", &updated).unwrap();
}

/// A case is judged by the reference's own row, and has a reference gap only where that row records
/// one: a row of an environment the list does not declare is no answer, and neither is one that
/// takes the reference's ID with another device's identity.
#[test]
fn a_case_is_judged_by_the_references_own_row_alone() {
    use crate::observation::MetalStatus;
    let mut case = crate::case::narrow_vertex_test_case("ab".repeat(32), "entry".into());
    case.case_id = "cd".repeat(32);
    let references = super::testing::references();
    let judge = Judge::new(&references);
    let row = |environment: &ReferenceEnvironment| MetalObservation {
        timing: None,
        case_id: case.case_id.clone(),
        air_sha256: case.air_sha256.clone(),
        input_sha256: case.computed_input_sha256().unwrap(),
        metal_output_sha256: crate::hash::sha256_bytes(&[]),
        output_b64: String::new(),
        environment_id: environment.environment_id.clone(),
        environment: super::testing::recorded(environment),
        oracle_abi: ORACLE_ABI.into(),
        status: MetalStatus::ReferenceGap(ReferenceGap {
            apple_family: 10,
            message: "supported by GPUFamily10 and later".into(),
        }),
    };
    let reference = row(&primary());
    let unlisted = row(&ReferenceEnvironment {
        environment_id: "other-gpu-macos3.0".into(),
        identity: identity("Other GPU", "3.0"),
    });
    let impostor = row(&ReferenceEnvironment {
        environment_id: primary().environment_id,
        identity: identity("Other GPU", "1.0"),
    });
    for other in [&unlisted, &impostor] {
        assert_eq!(judge.judging(&[other]), None);
        assert_eq!(judge.reference_gap(&case, [other]), None);
    }
    let all = [&unlisted, &impostor, &reference];
    assert_eq!(judge.judging(&all), Some(&reference));
    assert_eq!(
        judge.reference_gap(&case, all).map(|gap| gap.apple_family),
        Some(10)
    );
}

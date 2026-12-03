use super::*;

#[test]
fn documentation_and_manifest_field_order_do_not_change_identity() {
    let mut case = example();
    let id = case.computed_case_id().unwrap();
    let inputs = case.computed_input_sha256().unwrap();
    case.rationale = Some("different explanation".into());
    case.no_effect = Some("the entry returns before any write".into());
    case.authored_by = Some("someone else".into());
    case.name = "renamed-slot".into();
    assert_eq!(case.computed_case_id().unwrap(), id);
    // The prose is outside the input digest too, so rewording a case keeps its stored
    // observations: they are slotted by (case_id, input_sha256).
    assert_eq!(case.computed_input_sha256().unwrap(), inputs);

    case.case_id = id;
    let json = serde_json::to_value(&case).unwrap();
    let mut entries = json.as_object().unwrap().iter().collect::<Vec<_>>();
    entries.reverse();
    let reversed = serde_json::Value::Object(
        entries
            .into_iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    );
    let reparsed: AuthoredCase = serde_json::from_value(reversed).unwrap();
    assert_eq!(reparsed.computed_case_id().unwrap(), case.case_id);
}

#[test]
fn authored_bounded_execution_requires_an_explicit_bound_rationale() {
    let mut case = example();
    case.execution_safety = ExecutionSafety::AuthoredBounded;
    case.rationale = None;
    case.case_id = case.computed_case_id().unwrap();
    let errors = case.validate_literal_resources().unwrap_err().join("\n");
    assert!(errors.contains("finite loop bound"), "{errors}");

    case.rationale = Some("input count=4 bounds the only loop to four iterations".into());
    case.validate_literal_resources().unwrap();
}

#[test]
fn resource_array_order_does_not_change_semantic_or_input_identity() {
    let mut first = example();
    first.buffers.push(BufferResource {
        binding: 7,
        role: ResourceRole::Input,
        bytes_b64: Some("AQIDBA==".into()),
        initial_bytes_b64: None,
        rasterization_rate_map: None,
    });
    first.case_id = first.computed_case_id().unwrap();
    let first_input = first.computed_input_sha256().unwrap();

    let mut reordered = first.clone();
    reordered.buffers.reverse();
    assert_eq!(reordered.computed_case_id().unwrap(), first.case_id);
    assert_eq!(reordered.computed_input_sha256().unwrap(), first_input);
}

#[test]
fn canonical_identity_and_input_digest_are_golden() {
    let mut case = example();
    case.case_id = case.computed_case_id().unwrap();
    assert_eq!(
        case.case_id,
        "209b8f187ed6b052352d63ba7c8445362bab6b49c61e9b96006522bb7d880a82"
    );
    assert_eq!(
        case.computed_input_sha256().unwrap(),
        "f4627a35e4ef25183ec50b1b61fa81231185fbe6792ffa36a41ac9ac9af477ee"
    );
}

#[test]
fn malformed_resources_are_rejected_without_repair() {
    let mut case = example();
    case.buffers[0].initial_bytes_b64 = None;
    case.buffers[0].bytes_b64 = Some("not base64".into());
    case.dispatch.as_mut().unwrap().grid[0] = 0;
    let errors = case.validate_literal_resources().unwrap_err().join("\n");
    assert!(errors.contains("dimensions must be nonzero"), "{errors}");
    assert!(
        errors.contains("requires only initial_bytes_b64"),
        "{errors}"
    );
}

#[test]
fn missing_and_unknown_manifest_fields_are_rejected() {
    let case = example();
    let mut value = serde_json::to_value(case).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("guessed_seed".into(), serde_json::json!(7));
    assert!(serde_json::from_value::<AuthoredCase>(value).is_err());

    let mut value = serde_json::to_value(example()).unwrap();
    value.as_object_mut().unwrap().remove("output");
    assert!(serde_json::from_value::<AuthoredCase>(value).is_err());
}

/// A sampler's LOD clamps, of its descriptor and of its bind, are part of its case's identity where
/// authored, and absent clamps are left out of the case's JSON, so a case written before the
/// clamps existed keeps its identity.
#[test]
fn a_samplers_absent_lod_clamps_keep_its_identity_and_authored_ones_change_it() {
    let mut case = example();
    case.samplers.push(SamplerResource {
        binding: 0,
        address_mode: SamplerAddressMode::ClampToEdge,
        min_filter: SamplerFilter::Linear,
        mag_filter: SamplerFilter::Linear,
        mip_filter: SamplerMipFilter::Nearest,
        normalized_coordinates: true,
        lod_min_clamp: None,
        lod_max_clamp: None,
        bind_lod_clamps: None,
    });
    let id = case.computed_case_id().unwrap();
    case.case_id = id.clone();
    let json = serde_json::to_string(&case).unwrap();
    assert!(
        !json.contains("lod_min_clamp")
            && !json.contains("lod_max_clamp")
            && !json.contains("bind_lod_clamps"),
        "{json}"
    );
    let reparsed: AuthoredCase = serde_json::from_str(&json).unwrap();
    assert_eq!(reparsed.computed_case_id().unwrap(), id);
    let mut clamped = case.clone();
    clamped.samplers[0].lod_min_clamp = Some(LodClamp(2.7));
    let min = clamped.computed_case_id().unwrap();
    assert_ne!(min, id);
    clamped.samplers[0].lod_max_clamp = Some(LodClamp(4.0));
    let both = clamped.computed_case_id().unwrap();
    assert_ne!(both, min);
    assert_ne!(both, id);
    let json = serde_json::to_string(&clamped).unwrap();
    let reparsed: AuthoredCase = serde_json::from_str(&json).unwrap();
    assert_eq!(reparsed.samplers[0].lod_clamps(), (2.7, 4.0));
    assert_eq!(reparsed.computed_case_id().unwrap(), both);
    let mut bound = case.clone();
    bound.samplers[0].bind_lod_clamps = Some([LodClamp(2.7), LodClamp(4.0)]);
    let bind = bound.computed_case_id().unwrap();
    assert!(![&id, &min, &both].contains(&&bind));
    let json = serde_json::to_string(&bound).unwrap();
    let reparsed: AuthoredCase = serde_json::from_str(&json).unwrap();
    assert_eq!(reparsed.samplers[0].lod_clamps(), (0.0, f32::MAX));
    assert_eq!(reparsed.samplers[0].bind_clamps(), Some((2.7, 4.0)));
    assert_eq!(reparsed.computed_case_id().unwrap(), bind);
}

/// Inverted or NaN LOD clamps are refused, as Metal's descriptor takes neither. A bind's clamps may
/// be inverted, but not NaN, for which Metal documents no answer.
#[test]
fn a_samplers_lod_clamps_are_an_ordered_pair_of_numbers() {
    let mut case = example();
    case.samplers.push(SamplerResource {
        binding: 0,
        address_mode: SamplerAddressMode::ClampToEdge,
        min_filter: SamplerFilter::Nearest,
        mag_filter: SamplerFilter::Nearest,
        mip_filter: SamplerMipFilter::Nearest,
        normalized_coordinates: true,
        lod_min_clamp: Some(LodClamp(3.0)),
        lod_max_clamp: Some(LodClamp(1.0)),
        bind_lod_clamps: None,
    });
    case.case_id = case.computed_case_id().unwrap();
    let errors = case.validate_literal_resources().unwrap_err().join("\n");
    assert!(errors.contains("sampler 0 LOD clamps (3, 1)"), "{errors}");
    case.samplers[0].lod_max_clamp = Some(LodClamp(f32::NAN));
    case.case_id = case.computed_case_id().unwrap();
    let errors = case.validate_literal_resources().unwrap_err().join("\n");
    assert!(errors.contains("sampler 0 LOD clamps"), "{errors}");
    case.samplers[0].lod_max_clamp = Some(LodClamp(4.0));
    case.case_id = case.computed_case_id().unwrap();
    case.validate_literal_resources().unwrap();
    case.samplers[0].bind_lod_clamps = Some([LodClamp(3.0), LodClamp(1.0)]);
    case.case_id = case.computed_case_id().unwrap();
    case.validate_literal_resources().unwrap();
    case.samplers[0].bind_lod_clamps = Some([LodClamp(f32::NAN), LodClamp(1.0)]);
    case.case_id = case.computed_case_id().unwrap();
    let errors = case.validate_literal_resources().unwrap_err().join("\n");
    assert!(
        errors.contains("sampler 0 binds with LOD clamps (NaN, 1)"),
        "{errors}"
    );
}

/// Every committed case's stored `case_id` is the identity its manifest computes to: a change to
/// the case schema that moved any existing case's identity fails here. Reads `corpus/cases` by
/// name, never the corpus root (`prose`'s module docs say why).
#[test]
fn every_committed_case_computes_to_its_stored_identity() {
    let dir = metal2vulkan_devtools::validation_dir().join("corpus/cases");
    let mut shards: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "jsonl"))
        .collect();
    shards.sort();
    let mut checked = 0usize;
    let mut moved = Vec::new();
    for shard in &shards {
        let text = std::fs::read_to_string(shard).unwrap();
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            let case: AuthoredCase = serde_json::from_str(line)
                .unwrap_or_else(|error| panic!("{}: {error}", shard.display()));
            if case.computed_case_id().unwrap() != case.case_id {
                moved.push(case.case_id.clone());
            }
            checked += 1;
        }
    }
    println!(
        "committed cases checked: {checked} in {} shards",
        shards.len()
    );
    assert!(
        checked > 0,
        "no committed case read under {}",
        dir.display()
    );
    assert_eq!(moved, Vec::<String>::new(), "of {checked} committed cases");
}

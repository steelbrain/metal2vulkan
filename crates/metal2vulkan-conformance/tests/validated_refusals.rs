//! A recorded answer that comes after a call Metal's API validation refuses is there only where
//! the refused call is the case's question.
//!
//! Metal does not document what a call does that its validation refuses. Plain Metal goes on from
//! it all the same, and a recording takes what came of that: an answer no program may count on,
//! which reads like any other. A case with another question therefore makes no such call.
//! `validated-refusals.txt` names the cases whose question the refusal is, and is held equal to
//! what the recordings' validated legs say.
//!
//! # What it cannot see
//!
//! - A refusal in a case whose validated leg did not run.
//! - A refusal behind the call a leg stopped at.
//! - Whether a listed case asks for its refusal, which is a reader's judgement.

use std::collections::{BTreeMap, BTreeSet};

use metal2vulkan_conformance::recording::{self, Validated};

/// The cases whose question is a refused call.
const LIST: &str = include_str!("../validated-refusals.txt");

/// How a line begins that is no refusal: advice on a call that changed nothing or was not used,
/// or a line that goes on from the one above it.
const ADVICE: [&str; 6] = [
    "redundant ",
    "unused ",
    "previous set",
    "endEncoding without",
    "label = ",
    " ",
];

/// The first line of `message` that refuses a call: neither [`ADVICE`], nor the heading over a
/// call's lines, nor the warning that a layout may be a conflict, nor what names an object, nor the
/// remark that a target stored and then loaded as don't-care costs speed.
fn refusal(message: &str) -> Option<&str> {
    message.lines().find(|line| {
        !(line.trim().is_empty()
            || ADVICE.iter().any(|begins| line.starts_with(begins))
            || line.ends_with("Validation")
            || line.contains("ay be a conflict")
            || line.contains("This is perfectly valid transition")
            || line.contains("DescriptorInternal"))
    })
}

/// Every recorded case whose validated leg met a refusal, with the refusal.
fn refused() -> BTreeMap<String, String> {
    let dir = recording::recordings_dir();
    let files = std::fs::read_dir(&dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display()));
    let mut refused = BTreeMap::new();
    for file in files {
        let path = file.expect("an entry of the recordings").path();
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("a recording");
        if !text.contains("\"stopped\"") {
            continue;
        }
        let case = path.file_stem().expect("a name").to_string_lossy();
        let recording = recording::read(&case).unwrap_or_else(|why| panic!("{why}"));
        for answer in recording.answers {
            if let Validated::Stopped { call, message } = answer.validated {
                if let Some(line) = refusal(&message) {
                    refused.insert(recording.case.clone(), format!("{call}: {line}"));
                }
            }
        }
    }
    refused
}

/// The list holds each case whose recording holds a refusal, and no other.
#[test]
fn a_recording_holds_a_refusal_of_metals_validation_only_where_its_case_asks_for_one() {
    let rows: Vec<&str> = LIST.lines().filter(|row| !row.starts_with('#')).collect();
    assert!(
        rows.is_sorted_by(|one, next| one < next),
        "validated-refusals.txt is not sorted, or names a case twice"
    );
    let listed: BTreeSet<&str> = rows.into_iter().collect();
    let refused = refused();
    let unlisted: Vec<String> = (refused.iter())
        .filter(|(case, _)| !listed.contains(case.as_str()))
        .map(|(case, line)| format!("{case}: {line}"))
        .collect();
    assert!(
        unlisted.is_empty(),
        "{} cases were recorded after a call Metal's validation refuses. Drop the call from the \
         case, or where it is what the case asks, add the case to validated-refusals.txt:\n{}",
        unlisted.len(),
        unlisted.join("\n")
    );
    let kept: Vec<&str> = (listed.into_iter())
        .filter(|case| !refused.contains_key(*case))
        .collect();
    assert!(
        kept.is_empty(),
        "validated-refusals.txt names cases whose recording holds no refusal: {kept:?}"
    );
}

/// Advice is no refusal, alone or above one, and a refusal is found among it.
#[test]
fn a_refusal_is_told_from_advice() {
    for advice in [
        "",
        "Render Command Encoder Validation\nredundant setting of the cull mode",
        "unused binding in encoder\n    a line that goes on",
        "previously used store action MTLStoreActionStore and now it is using loadAction \
         MTLLoadActionDontCare. This is perfectly valid transition but it will result in reduced \
         performance",
    ] {
        assert_eq!(refusal(advice), None, "{advice:?}");
    }
    let refused = "afterStages (0x2) can not contain MTLRenderStageFragment on this device";
    let message = format!("memoryBarrierWithScope Validation\nredundant call\n{refused}\n");
    assert_eq!(refusal(&message), Some(refused));
}

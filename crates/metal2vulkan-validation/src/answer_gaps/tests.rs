//! The committed list and its checks, and the structure that meets each gap.

use super::*;

#[test]
fn an_answer_gap_list_is_checked() {
    let entry = AnswerGapEntry {
        case_id: "ab".repeat(32),
        name: "case".into(),
        gap: AnswerGap::FragmentRuns,
        note: "measured".into(),
    };
    let check = |entries: Vec<AnswerGapEntry>| AnswerGaps { entries }.check();
    check(vec![entry.clone()]).unwrap();
    let refused = |entries, why: &str| {
        let error = check(entries).unwrap_err();
        assert!(error.contains(why), "{error}");
    };
    refused(vec![entry.clone(), entry.clone()], "listed twice");
    let edited = |edit: fn(&mut AnswerGapEntry)| {
        let mut entry = entry.clone();
        edit(&mut entry);
        vec![entry]
    };
    refused(edited(|entry| entry.case_id = "AB".into()), "case_id");
    refused(
        edited(|entry| entry.name.clear()),
        "needs a name and a note",
    );
    refused(
        edited(|entry| entry.note = " ".into()),
        "needs a name and a note",
    );
    refused(
        edited(|entry| entry.gap = AnswerGap::HelperThreadWords),
        "which a row's words decide",
    );
}

/// Every committed case whose structure meets the clipped-primitive split is listed under it, and
/// every case listed under it meets it: a multisampled fragment case drawn by the generated
/// full-screen triangle whose function reads `[[sample_mask]]`. The committed cases are all over
/// public fixtures, so the check needs no private store.
#[test]
fn the_cases_that_meet_the_clipped_primitive_split_are_listed() {
    let root = crate::source::corpus_root();
    let cases = crate::store::CorpusStore::new(&root)
        .read_all_cases()
        .unwrap();
    let gap = AnswerGap::ClippedPrimitiveSplit;
    let mut meeting = BTreeSet::new();
    for case in &cases {
        // `met_by`'s first terms, read before the case is checked.
        if case.stage != Stage::Fragment || case.raster_sample_count.unwrap_or(1) < 2 {
            continue;
        }
        let checked = crate::check::check_case(&root, case.clone())
            .unwrap_or_else(|errors| panic!("{}: {errors:?}", case.name));
        if gap.met_by(&checked) {
            meeting.insert(case.case_id.as_str());
        }
    }
    let list = AnswerGaps::load(&AnswerGaps::committed_path()).unwrap();
    let listed: BTreeSet<&str> = list
        .entries
        .iter()
        .filter(|entry| entry.gap == gap)
        .map(|entry| entry.case_id.as_str())
        .collect();
    assert_eq!(meeting, listed);
    assert!(meeting.len() >= 5, "{meeting:?}");
}

/// The split quads' structure: an entry meets it through a quad or simdgroup operation over its
/// active lanes, by the product's decode of the call's `air.*` name, and not through a shuffle or a
/// broadcast from a named lane, which reads a value a helper computes alike, nor through a
/// declaration alone.
#[test]
fn an_operation_over_the_active_lanes_meets_the_split_quads() {
    let call = |name: &str| format!("  %7 = tail call i16 @{name}() #3\n");
    for name in [
        "air.quad_active_threads_mask",
        "air.quad_all",
        "air.quad_ballot",
        "air.quad_is_first",
        "air.quad_max.u.i32",
        "air.simd_sum.s.i32",
    ] {
        assert!(super::reads_active_lanes(&call(name)), "{name}");
    }
    for name in [
        "air.quad_shuffle_xor.u.i32",
        "air.quad_broadcast.u.i32",
        "air.quad_shuffle_rotate_down.u.i32",
        "air.convert.f.f32.s.i32",
    ] {
        assert!(!super::reads_active_lanes(&call(name)), "{name}");
    }
    assert!(!super::reads_active_lanes(
        "declare i16 @air.quad_active_threads_mask() local_unnamed_addr #1\n"
    ));
}

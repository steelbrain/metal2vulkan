//! Texture and sampler handles copied as their integer bits and merged at a join, end to end.
//!
//! The owned fixture `kernel_handle_word_joins` (hand-written: an older Metal frontend's form of
//! `cond ? samplers[i] : constexpr_sampler`, which no MSL today's frontend compiles spells) copies
//! each branch's handle as a 64-bit integer: an element of a handle array as a plain integer load
//! through its address, a constexpr sampler or a handle parameter as the `ptrtoint` of its pointer.
//! It merges the integers in a `phi` or a `select`, and every use of the merged integer is an
//! `inttoptr` back to a handle. The integer is never observed, so each `inttoptr` is the handle of
//! the branch taken (`lower::access::handle`'s handle words), and each operation through it a
//! switch over the candidates of every branch, as for the same merge of the handles themselves.
//! `sampler_pointer_join` is that merge of the handles: the form today's frontend writes for
//! `sampler_word_join`, a `phi` of the element's sampler and the constexpr sampler's state.
//!
//! `llvm-as` assembles the fixture; a missing tool skips visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::device::{DevicePolicy, DeviceProfile};
use crate::error::{AccessCause, Cause, Error, Feature, LowerFamily, Unsupported};
use crate::library::FunctionConstantValues;
use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, meter, profile, specialized_entry,
    AssembleError,
};
use crate::spirv::testing::committed_profiles_with;

use super::engine_handles::uses;

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&fixtures_dir().join("kernel_handle_word_joins.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => {
            panic!("llvm-as rejected kernel_handle_word_joins: {why}")
        }
    }
}

/// The fixture's entries.
const JOINS: [&str; 4] = [
    "sampler_word_join",
    "sampler_word_select",
    "texture_word_join",
    "sampler_pointer_join",
];

/// Every entry compiles, links, and validates on every committed profile, under the resident
/// tables and under the runtime's policy (the identity domains).
#[test]
fn handles_merged_at_a_join_compile_on_every_profile() {
    let Some(bc) = fixture() else { return };
    let mut failed = Vec::new();
    for policy in [DevicePolicy::RESIDENT_TABLES, DevicePolicy::default()] {
        for (stem, p) in committed_profiles_with(policy).expect("profiles") {
            for entry in JOINS {
                let checked = compile(&bc, entry, &p)
                    .map_err(|e| e.to_string())
                    .and_then(|a| link_and_validate(&a, &p).map_err(|e| format!("L3: {e}")));
                if let Err(e) = checked {
                    failed.push(format!("{stem} {policy:?} {entry}: {e}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The fixture's text with entry `entry`'s body edited (each `(from, to)` must occur once in it),
/// assembled; `None` (skipped visibly) without `llvm-as`.
fn variant(entry: &str, edits: &[(&str, &str)]) -> Option<Vec<u8>> {
    let text = fixture_text();
    let start = text.find(&format!("define void @{entry}(")).expect("entry");
    let end = text[start..]
        .find("\n}\n")
        .map(|e| start + e)
        .expect("entry end");
    let mut body = text[start..end].to_string();
    for (from, to) in edits {
        assert_eq!(body.matches(from).count(), 1, "{entry}: {from}");
        body = body.replacen(from, to, 1);
    }
    assemble_text(entry, &format!("{}{body}{}", &text[..start], &text[end..]))
}

/// The fixture's text.
fn fixture_text() -> String {
    std::fs::read_to_string(fixtures_dir().join("kernel_handle_word_joins.ll")).expect("fixture")
}

/// `text` assembled in a scratch directory of its own; `None` (skipped visibly) without `llvm-as`.
fn assemble_text(name: &str, text: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-handle-words-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, text).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

/// The sampler entries over an `array<sampler, 8>` (the fixture's is of one, the most the authored
/// cases bind): the element word is read at a run-time index over four of its elements, clamped,
/// and merged with the constexpr sampler's bits, on every profile under either policy.
#[test]
fn a_sampler_word_at_a_run_time_index_of_eight_compiles_on_every_profile() {
    let mut text = fixture_text();
    for (from, to, n) in [
        (
            "byval([1 x ptr addrspace(2)])",
            "byval([8 x ptr addrspace(2)])",
            3,
        ),
        (
            "[1 x %\"struct.metal::sampler\"]",
            "[8 x %\"struct.metal::sampler\"]",
            3,
        ),
        (
            "i32 0, i32 1, !\"air.arg_type_name\", !\"array<sampler, 1>\"",
            "i32 0, i32 8, !\"air.arg_type_name\", !\"array<sampler, 8>\"",
            1,
        ),
    ] {
        assert_eq!(text.matches(from).count(), n, "{from}");
        text = text.replace(from, to);
    }
    let Some(bc) = assemble_text("eight_samplers", &text) else {
        return;
    };
    let mut failed = Vec::new();
    for policy in [DevicePolicy::RESIDENT_TABLES, DevicePolicy::default()] {
        for (stem, p) in committed_profiles_with(policy).expect("profiles") {
            for entry in [
                "sampler_word_join",
                "sampler_word_select",
                "sampler_pointer_join",
            ] {
                let checked = compile(&bc, entry, &p)
                    .map_err(|e| e.to_string())
                    .and_then(|a| {
                        link_and_validate(&a, &p).map_err(|e| format!("L3: {e}"))?;
                        match uses(&a, "access.handle.array_load.clamped") {
                            1 => Ok(()),
                            n => Err(format!("{n} clamped element loads")),
                        }
                    });
                if let Err(e) = checked {
                    failed.push(format!("{stem} {policy:?} {entry}: {e}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The refusal compiling `entry` of `bc` meets on the M3's profile.
fn refusal(bc: &[u8], entry: &str) -> Unsupported {
    let p = profile("moltenvk-m3", DevicePolicy::RESIDENT_TABLES).expect("profile");
    match compile(bc, entry, &p) {
        Err(Error::Unsupported(u)) => u,
        Err(other) => panic!("{entry}: expected a refusal, got {other}"),
        Ok(_) => panic!("{entry}: expected a refusal, compiled"),
    }
}

/// Each merge is held as the handle index: the element's load is the element (the sampler
/// array's one, the texture array's clamped one at its run-time index), the merge a handle `select`
/// or a copy into the phi, and each `inttoptr` a copy of it.
#[test]
fn merged_handle_words_are_handle_indices() {
    let Some(bc) = fixture() else { return };
    let p = profile("moltenvk-m3", DevicePolicy::RESIDENT_TABLES).expect("profile");
    for entry in JOINS {
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        let clamped = u32::from(entry == "texture_word_join");
        assert_eq!(
            uses(&a, "access.handle.array_load.clamped"),
            clamped,
            "{entry}"
        );
        assert_eq!(uses(&a, "access.handle.array_load"), 1 - clamped, "{entry}");
        let (select, copies) = match entry {
            // The merged integer's `inttoptr`.
            "sampler_word_join" => (0, 1),
            "sampler_word_select" => (1, 1),
            // The texture parameter's `ptrtoint`, and the merged integer's `inttoptr`.
            "texture_word_join" => (0, 2),
            _ => (0, 0),
        };
        assert_eq!(uses(&a, "access.handle.select"), select, "{entry}");
        assert_eq!(uses(&a, "access.handle.copy"), copies, "{entry}");
    }
}

/// A web one of whose integers is observed (an arithmetic use, or a store of it) is no web: the
/// integer is the guest's bits of a handle, which have no value here, so the element's load stays
/// refused.
#[test]
fn an_observed_handle_word_is_refused() {
    let phi = "%bits = phi i64 [ %word, %element ], [ ptrtoint (ptr addrspace(2) @__air_sampler_state to i64), %entry ]";
    let arith = format!(
        "{phi}\n  %sum = add i64 %bits, 16\n  %sump = getelementptr inbounds i64, ptr addrspace(1) %out, i64 1\n  store i64 %sum, ptr addrspace(1) %sump, align 8"
    );
    let store = format!("{phi}\n  store i64 %bits, ptr addrspace(1) %out, align 8");
    for (what, edit) in [("arithmetic", arith), ("store", store)] {
        let Some(bc) = variant("sampler_word_join", &[(phi, &edit)]) else {
            return;
        };
        let u = refusal(&bc, "sampler_word_join");
        assert_eq!(u.feature, Feature::Lowering(LowerFamily::Access), "{what}");
        assert_eq!(
            u.cause,
            Some(Cause::Access(AccessCause::HandleUse)),
            "{what}"
        );
    }
}

/// One instruction that observes the integers of two webs of one class (a compare of the two
/// words, either way round, or their difference) makes neither a web: both are the guest's bits of
/// a handle, so the element loads stay refused. So does a compare of one web's word with a raw
/// resource ID. Each web has a live sink (each sampler samples), and the same two webs with no
/// instruction observing them compile, so the refusals are the observation's. The refusal alone
/// cannot tell one web spoiled from both, as the other's sink refuses the module either way, so
/// the memory analysis's webs are counted too: two with no instruction observing them, none in
/// each observing form.
#[test]
fn every_handle_web_an_instruction_observes_is_refused() {
    let at = "%s = inttoptr i64 %bits to ptr addrspace(2)";
    let second = format!(
        "{at}\n  %word2 = load i64, ptr %elemp, align 8\n  %bits2 = select i1 %pick, i64 ptrtoint (ptr addrspace(2) @__air_sampler_state to i64), i64 %word2\n  %s2 = inttoptr i64 %bits2 to ptr addrspace(2)"
    );
    // The second web's sink: a second sample through its sampler, stored beside the first.
    let first_sample = "%v = extractvalue { <4 x float>, i8 } %r, 0";
    let second_sample = format!(
        "{first_sample}\n  %r2 = tail call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %t, ptr addrspace(2) readonly captures(none) %s2, <2 x float> %c, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0) #2\n  %v2 = extractvalue {{ <4 x float>, i8 }} %r2, 0\n  %outp2 = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 2\n  store <4 x float> %v2, ptr addrspace(1) %outp2, align 16"
    );
    let stored = |value: &str, ty: &str| {
        format!(
            "\n  %flagp = getelementptr inbounds {ty}, ptr addrspace(1) %out, i64 1\n  store {ty} {value}, ptr addrspace(1) %flagp, align 4"
        )
    };
    let compare = |a: &str, b: &str| {
        format!(
            "{second}\n  %same = icmp eq i64 {a}, {b}\n  %flag = zext i1 %same to i32{}",
            stored("%flag", "i32")
        )
    };
    let difference = format!(
        "{second}\n  %d = sub i64 %bits, %bits2{}",
        stored("%d", "i64")
    );
    let raw = format!(
        "{at}\n  %same = icmp eq i64 %bits, 4294967297\n  %flag = zext i1 %same to i32{}",
        stored("%flag", "i32")
    );
    let p = profile("moltenvk-m3", DevicePolicy::RESIDENT_TABLES).expect("profile");
    let want = (
        Feature::Lowering(LowerFamily::Access),
        Some(Cause::Access(AccessCause::HandleUse)),
    );
    // Every form is compiled and every wrong answer named, so one run says which forms the
    // translator took.
    let mut wrong = Vec::new();
    let Some(bc) = variant(
        "sampler_word_select",
        &[(at, &second), (first_sample, &second_sample)],
    ) else {
        return;
    };
    if let Err(error) = compile(&bc, "sampler_word_select", &p) {
        wrong.push(format!(
            "two webs no instruction observes: refused: {error}"
        ));
    }
    let found = webs(&bc, "sampler_word_select", &p);
    if found != 2 {
        wrong.push(format!("two webs no instruction observes: {found} webs"));
    }
    for (what, edits) in [
        (
            "two webs compared",
            vec![
                (at, compare("%bits", "%bits2")),
                (first_sample, second_sample.clone()),
            ],
        ),
        (
            "two webs compared the other way round",
            vec![
                (at, compare("%bits2", "%bits")),
                (first_sample, second_sample.clone()),
            ],
        ),
        (
            "the difference of two webs",
            vec![(at, difference), (first_sample, second_sample.clone())],
        ),
        ("one web compared with a raw resource ID", vec![(at, raw)]),
    ] {
        let edits: Vec<(&str, &str)> = edits.iter().map(|(a, e)| (*a, e.as_str())).collect();
        let Some(bc) = variant("sampler_word_select", &edits) else {
            return;
        };
        let found = webs(&bc, "sampler_word_select", &p);
        if found != 0 {
            wrong.push(format!("{what}: {found} webs left"));
        }
        match compile(&bc, "sampler_word_select", &p) {
            Err(Error::Unsupported(u)) if (&u.feature, &u.cause) == (&want.0, &want.1) => {}
            Err(other) => wrong.push(format!("{what}: another answer: {other}")),
            Ok(_) => wrong.push(format!("{what}: compiled")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The word webs the memory analysis finds in entry `name` of `bc` (`memory::provenance::WordWebs`).
fn webs(bc: &[u8], name: &str, p: &DeviceProfile) -> u32 {
    let m = &mut meter();
    let consts = FunctionConstantValues::defaults();
    let e = specialized_entry(bc, name, p, &consts, &[], m).expect("entry");
    let memory = crate::memory::plan::analyze_memory(&e, p, m).expect("memory plan");
    memory.words.count()
}

/// A web that merges a sampler's bits with a texture's, or whose `inttoptr` makes a texture of a
/// sampler's bits, mixes two classes in one handle: refused, never guessed.
#[test]
fn a_handle_word_of_another_class_is_refused() {
    let mixed = [
        (
            "%pick = icmp ne i32 %odd, 0",
            "%pick = icmp ne i32 %odd, 0\n  %tbits = ptrtoint ptr addrspace(1) %t to i64",
        ),
        (
            "[ ptrtoint (ptr addrspace(2) @__air_sampler_state to i64), %entry ]",
            "[ %tbits, %entry ]",
        ),
    ];
    let texture = [
        (
            "%s = inttoptr i64 %bits to ptr addrspace(2)",
            "%s = inttoptr i64 %bits to ptr addrspace(1)",
        ),
        (
            "ptr addrspace(1) readonly captures(none) %t, ptr addrspace(2) readonly captures(none) %s,",
            "ptr addrspace(1) readonly captures(none) %s, ptr addrspace(2) readonly captures(none) @__air_sampler_state,",
        ),
    ];
    for (entry, edits) in [
        ("sampler_word_join", &mixed[..]),
        ("sampler_word_select", &texture[..]),
    ] {
        let Some(bc) = variant(entry, edits) else {
            return;
        };
        let u = refusal(&bc, entry);
        assert_eq!(u.feature, Feature::HandleAsPointer, "{entry}: {u}");
    }
}

/// A handle phi takes a constant in only when the constant is one handle of the phi's class: a
/// sampler phi of a constant that is no sampler is refused.
#[test]
fn a_handle_phi_of_a_constant_that_is_no_handle_of_its_class_is_refused() {
    let Some(bc) = variant(
        "sampler_pointer_join",
        &[(
            "[ @__air_sampler_state, %entry ]",
            "[ getelementptr (i8, ptr addrspace(2) @__air_sampler_state, i64 8), %entry ]",
        )],
    ) else {
        return;
    };
    let u = refusal(&bc, "sampler_pointer_join");
    assert_eq!(u.feature, Feature::HandleAsPointer, "{u}");
}

/// A handle phi of a null constant takes in the null handle, its one candidate.
#[test]
fn a_handle_phi_of_null_is_the_null_handle() {
    let Some(bc) = variant(
        "sampler_pointer_join",
        &[("[ @__air_sampler_state, %entry ]", "[ null, %entry ]")],
    ) else {
        return;
    };
    let p = profile("moltenvk-m3", DevicePolicy::RESIDENT_TABLES).expect("profile");
    let a = compile(&bc, "sampler_pointer_join", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}

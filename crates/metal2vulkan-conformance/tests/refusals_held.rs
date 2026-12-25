//! Each refusal a Metal program can reach has a conformance case that meets it, or the word why
//! none can.
//!
//! `scripts/refusal-surface/held.tsv` is the list, and `held.py` beside it says what a line holds
//! and what makes one wrong. A new refusal without a line fails here, and so does a line whose case
//! no longer meets the refusal, or whose refusal is gone.
//!
//! # What it cannot see
//!
//! - Whether a word is right. `WORD ?` is one read once and not yet checked.
//! - A refusal a case meets only on a device that no row of the ledger names.

use std::process::Command;

/// How many refusals a Metal program can reach have neither a case nor a word. It only goes down: a
/// new refusal lands with its case or its word.
const OWED: usize = 24;

/// `held.py` run with `verb`, as its own words and its exit status.
fn held(verb: &str) -> (bool, String) {
    let root = metal2vulkan_devtools::workspace_dir();
    let script = root.join("scripts/refusal-surface/held.py");
    // `-B` so the run leaves no `__pycache__` beside the script: a test writes nothing into the
    // tree it is checking.
    let run = Command::new("python3")
        .arg("-I")
        .arg("-B")
        .arg(&script)
        .arg(verb)
        .current_dir(&root)
        .output()
        .unwrap_or_else(|error| panic!("python3 {} {verb}: {error}", script.display()));
    let out = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    (run.status.success(), out)
}

/// Every refusal has its line, every line its refusal, and no more are owed than were.
#[test]
fn every_reachable_refusal_has_its_case_or_its_word() {
    let (ok, out) = held("--check");
    assert!(ok, "scripts/refusal-surface/held.tsv:\n{out}");
    assert_eq!(
        out.trim(),
        format!("owed {OWED}"),
        "a refusal that lost its `owed` lowers OWED here; a new one needs its case or its word"
    );
}

/// The check finds each kind of wrong line, over a list and a ledger whose answers are known.
#[test]
fn the_check_finds_each_kind_of_wrong_line() {
    let (ok, out) = held("--selftest");
    assert!(ok, "{out}");
}

//! The code an output comes from stands under the `cache::SEMANTICS_VERSION` it was written for,
//! and the code that encodes it under the `cache::ARTIFACT_FORMAT_VERSION`.
//!
//! Every cache key holds `SEMANTICS_VERSION`, so a change of the output under an unchanged number
//! serves each consumer that keeps a cache the output of before. `src/tests/golden_hashes.rs` sees
//! such a change in the fixtures it compiles, and only until the number is above its table's: from
//! a raise to the next bless it can name none. This test needs no compile and is never behind.
//! `tests/semantics_sources.tsv` holds the number and a hash of each source file's code, and a file
//! whose code moved asks for one of two things:
//!
//! - **The output of some input may change** (a module's words, a refusal, a reflection, a note):
//!   raise `SEMANTICS_VERSION`, then write the table,
//!   `python3 scripts/semantics-sources/semantics_sources.py --bless`.
//! - **No output can change** (a name, a move of code, speed): write the table alone, with
//!   `--bless --output-unchanged`, and say why in the commit, in a line `Semantics: unchanged: why`.
//!   A raise would empty every consumer's cache for nothing.
//!
//! The files that encode an artifact ask the same of `ARTIFACT_FORMAT_VERSION`: a struct's fields
//! are written in order with no names, so a changed encoding may read an artifact kept before as
//! another. A raise of `SEMANTICS_VERSION` answers them too, as it makes every kept artifact a
//! miss.
//!
//! The hash is of the code: a comment, a test and the formatter's lines move nothing.
//!
//! # What it cannot see
//!
//! - Whether what the writer said is so. It asks; the golden table and the cases answer.
//! - A change of a dependency, and of the files the script lists as apart from every output, with
//!   why: they are the keys, tools, or modules for the consumer's own work, which each device makes
//!   anew. Of those last the script holds that no code of a program's function takes any, and that
//!   the runtime keeps none under this version.

use std::process::Command;

/// The script run with `verb`: whether it succeeded, and what it printed.
fn script(verb: &str) -> (bool, String) {
    let root = metal2vulkan_devtools::workspace_dir();
    let script = root.join("scripts/semantics-sources/semantics_sources.py");
    // `-B`, so that no `__pycache__` is left in the tree the test reads.
    let run = Command::new("python3")
        .args(["-I", "-B"])
        .arg(&script)
        .arg(verb)
        .current_dir(&root)
        .output()
        .unwrap_or_else(|error| panic!("python3 {} {verb}: {error}", script.display()));
    let out = [run.stdout, run.stderr].map(|bytes| String::from_utf8_lossy(&bytes).into_owned());
    (run.status.success(), out.concat())
}

#[test]
fn the_code_of_every_output_stands_under_its_version() {
    let (ok, out) = script("--check");
    assert!(ok, "{out}");
}

/// The script's reading, over texts that differ in one thing each: a reading that went blind would
/// call every change the same.
#[test]
fn the_reading_tells_code_from_comments_and_tests() {
    let (ok, out) = script("--selftest");
    assert!(ok, "{out}");
}

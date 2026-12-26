//! The generated stages of the committed cases, as fixtures: `fixtures/public/stages/`.
//!
//! A fragment case has no vertex function, and a vertex case observed through its position no
//! fragment function. The executors of this crate generate the missing stage as they run; a suite
//! that runs the same cases without this crate reads it as a fixture, in the two spellings every
//! fixture has. A stage is named by the first bytes of its text's SHA-256, so cases that draw with
//! one text share it, and `cases.tsv` says which case draws with which.

use super::{derive, Companion, Spelling};
use crate::case::AuthoredCase;
use crate::check::{entry_interface, loop_free::DecodedModule};
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble, validation_dir};
use std::collections::BTreeMap;
use std::path::PathBuf;

const WRITE: &str = "cargo nextest run -p metal2vulkan-validation --all-features --run-ignored \
                     ignored-only write_the_generated_stages";

/// The first line of `cases.tsv`.
const HEAD: &str = "# case_id\tstage (the generated stage's name)\tits entry point";

fn dir() -> PathBuf {
    fixtures_dir().join("stages")
}

/// The cases over a committed fixture of a stage whose pipeline may lack one.
fn cases() -> Vec<AuthoredCase> {
    let held = crate::store::CorpusStore::new(validation_dir().join("corpus"))
        .read_all_cases()
        .unwrap();
    let mut cases: Vec<AuthoredCase> = (held.into_iter())
        .filter(|case| case.public_source.is_some())
        .collect();
    cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
    cases
}

/// The stage `case` draws with beside its own, where it lacks one.
fn generated(case: &AuthoredCase) -> Result<Option<Companion>, String> {
    let source = case.public_source.as_deref().ok_or("no public source")?;
    let bitcode = llvm_assemble(&validation_dir().join("../..").join(source));
    let decoded = DecodedModule::from_bitcode(&case.entry, &bitcode)
        .map_err(|evidence| evidence.to_string())?;
    let (abi, _, facts) = entry_interface(case, &decoded)?;
    derive(case, decoded.module(), abi, &facts)
}

/// Every file of the directory, by its name.
fn files() -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    let mut list = format!("{HEAD}\n");
    for case in cases() {
        let stage = generated(&case)
            .unwrap_or_else(|why| panic!("{} ({}): {why}", case.name, case.case_id));
        let Some(stage) = stage else { continue };
        let text = stage.air_text(Spelling::Opaque);
        let name = &crate::hash::sha256_bytes(text.as_bytes())[..16];
        list.push_str(&format!("{}\t{name}\t{}\n", case.case_id, stage.entry()));
        files.insert(format!("{name}.ll"), text);
        files.insert(format!("{name}.air.ll"), stage.air_text(Spelling::Typed));
    }
    files.insert("cases.tsv".to_owned(), list);
    files
}

/// The directory holds each stage the committed cases draw with, as they are generated now, and
/// nothing else.
#[test]
fn the_generated_stages_are_committed() {
    let mut held = BTreeMap::new();
    for entry in std::fs::read_dir(dir()).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        held.insert(name, std::fs::read_to_string(&path).unwrap());
    }
    let now = files();
    assert!(
        now.len() > 1,
        "no committed case draws with a generated stage"
    );
    for (name, text) in &now {
        assert!(held.get(name) == Some(text), "{name} is stale: {WRITE}");
    }
    let left: Vec<_> = held
        .keys()
        .filter(|name| !now.contains_key(*name))
        .collect();
    assert!(left.is_empty(), "no case draws with {left:?}: {WRITE}");
}

/// Writes the directory.
#[test]
#[ignore = "writes fixtures"]
fn write_the_generated_stages() {
    let _ = std::fs::remove_dir_all(dir());
    std::fs::create_dir_all(dir()).unwrap();
    for (name, text) in files() {
        std::fs::write(dir().join(name), text).unwrap();
    }
}

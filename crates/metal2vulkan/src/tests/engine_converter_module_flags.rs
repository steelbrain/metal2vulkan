//! A module with the `agx.*` and `irc.*` module flags decodes and compiles on one profile.
//!
//! The owned fixture `kernel_converter_module_flags` carries `agx.allow_mismatched_component_counts`
//! and `irc.version_major`, `_minor` and `_patch` in `llvm.module.flags`, the flags seen in modules
//! Apple's Metal shader converter wrote. This test compiles, links and validates it on
//! `nvidia-rtx50-linux` alone; its row in `tests/public_fixture_expectations_engine.tsv` holds it to
//! `ok` on every committed profile (`public_fixtures_engine`). `llvm-as` assembles the fixture; a
//! missing tool skips visibly.

use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};

/// The function compiles, links and validates under the converter's module flags.
#[test]
fn a_module_with_the_converter_s_flags_compiles() {
    let path = fixtures_dir().join("kernel_converter_module_flags.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "converter_flags_store", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}

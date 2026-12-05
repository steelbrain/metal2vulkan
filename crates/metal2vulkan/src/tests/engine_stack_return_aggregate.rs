//! A vertex function that builds its return value in a stack slot compiles on one profile.
//!
//! The owned fixture `vertex_stack_return_aggregate` stores a zeroinitializer struct to an
//! alloca, writes its members, and loads the whole struct back, the shape seen in modules Apple's
//! Metal shader converter wrote. This test compiles, links and validates it on
//! `nvidia-rtx50-linux` alone; its row in `tests/public_fixture_expectations_engine.tsv` holds it to
//! `ok` on every committed profile (`public_fixtures_engine`). `llvm-as` assembles the fixture; a
//! missing tool skips visibly.

use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};

/// The vertex function compiles, links and validates.
#[test]
fn a_return_value_built_in_a_stack_slot_compiles() {
    let path = fixtures_dir().join("vertex_stack_return_aggregate.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "stack_return_vertex", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}

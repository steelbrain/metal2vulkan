//! A vertex function that builds its return value in a stack slot compiles on one profile.
//!
//! The owned fixture `vertex_stack_return_aggregate` stores a zeroinitializer struct to an alloca,
//! writes its members, and loads the whole struct back, the shape seen in modules Apple's Metal
//! shader converter wrote. This test compiles, links and validates it on `nvidia-rtx50-linux`
//! alone; `public_fixtures_engine` validates it, and its row in `tests/golden_hashes.tsv` holds its
//! module, on every committed profile.

use crate::pipeline::testing::{compile, fixtures_dir, link_and_validate, llvm_assemble, profile};

/// The vertex function compiles, links and validates.
#[test]
fn a_return_value_built_in_a_stack_slot_compiles() {
    let path = fixtures_dir().join("vertex_stack_return_aggregate.ll");
    let bc = llvm_assemble(&path);
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "stack_return_vertex", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}

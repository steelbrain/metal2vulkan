//! A fragment function that reads an interpolant inside a branch and a loop compiles.
//!
//! The owned fixture `fragment_interpolate_in_branch_and_loop` reads `interpolate_at_offset` in a
//! branch and `interpolate_at_sample` in a loop whose trip count is the invocation's own, as
//! Vulkan's `InterpolateAtOffset` and `InterpolateAtSample` take on an input wherever the
//! invocation is. `llvm-as` assembles the fixture; a missing tool skips visibly.

use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};

/// The function compiles, links and validates.
#[test]
fn an_interpolant_read_in_a_branch_and_a_loop_compiles() {
    let path = fixtures_dir().join("fragment_interpolate_in_branch_and_loop.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "interpolate_in_branch_and_loop", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}

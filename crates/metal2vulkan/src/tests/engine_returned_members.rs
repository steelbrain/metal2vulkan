//! Structs a helper returns by value, as Metal's compiler emits them: the owned fixtures
//! `engine/returned_plain_members` and `engine/joined_view_pointers`.
//!
//! - `rpm_pair` and `rpm_weights`: a helper kept out of line returns a struct of a texture and a
//!   struct of floats (`Pair {float a, b}`, or `Weights {float w[2]}`), built by insertions two or
//!   three members deep; the kernel extracts the struct of floats whole, then its floats.
//! - `jvp_views`: two calls of a helper returning `View {device float *data; uint count;}`, one on a
//!   buffer argument's pointer and one on the pointer an argument buffer holds, joined in a phi of
//!   the struct; the kernel reads through the joined pointer.
//!
//! Each returned struct holds a pointer, so its value is a member-wise phi
//! (`lower::arith::aggregate`); in `rpm_pair` and `rpm_weights` the struct of floats on a phi's
//! edge is assembled from the floats the insertions supply. On every committed identity profile, with buffer
//! arguments reached at their addresses and through the bound-buffer form where the profile answers
//! its query, each entry plans a member-wise phi, and compiles to a module that links and passes
//! L3. `jvp_views`' values on Metal and Vulkan are its authored case
//! (`struct-of-a-pointer-joined-from-a-buffer-argument-and-an-argument-buffer-field-per-thread`).
//!
//! `llvm-as` assembles the fixtures; without it the test skips visibly. No GPU is used.

use super::engine_word_phases::{bound_identity_profiles, identity_profiles};
use crate::lower::arith::aggregate::Build;
use crate::lower::select::LowerInputs;
use crate::pipeline::testing::{
    compile_with, engine_dir, link_and_validate, llvm_assemble, typed_module_with, AssembleError,
};

/// Each fixture, its entries, and whether a phi's edge assembles member 1 from its parts.
const ENTRIES: [(&str, &str, bool); 3] = [
    ("returned_plain_members", "rpm_pair", true),
    ("returned_plain_members", "rpm_weights", true),
    ("joined_view_pointers", "jvp_views", false),
];

fn assembled(stem: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{stem}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{stem}: {e:?}"),
    }
}

/// Whether `b` assembles member 1 of the struct (the struct of floats) from its parts.
fn plain_member_parts(b: &Build) -> bool {
    let Build::Parts { parts, .. } = b else {
        return false;
    };
    matches!(parts.get(1), Some(Build::Parts { .. }))
}

/// Each entry, on every identity profile: a member-wise phi planned (in `rpm_pair` and
/// `rpm_weights`, an edge assembling member 1, the struct of floats, from its parts), and a module
/// that links and passes L3.
#[test]
fn returned_structs_compile_through_member_wise_phis() {
    let mut failures = Vec::new();
    for (stem, entry, parts) in ENTRIES {
        let Some(bc) = assembled(stem) else {
            return;
        };
        for (name, p) in identity_profiles()
            .into_iter()
            .chain(bound_identity_profiles())
        {
            let at = format!("{entry} on {name}");
            match typed_module_with(&bc, entry, &p, &LowerInputs::new()) {
                Ok((plan, _)) => {
                    let arith = &plan.families.arith;
                    if arith.phis.is_empty() || !arith.unplanned.is_empty() {
                        failures.push(format!(
                            "{at}: {} member-wise phis planned, {} unplanned",
                            arith.phis.len(),
                            arith.unplanned.len()
                        ));
                    }
                    if parts && !arith.incoming.values().any(plain_member_parts) {
                        failures.push(format!("{at}: no edge assembles member 1 from its parts"));
                    }
                }
                Err(e) => failures.push(format!("{at}: not planned: {e}")),
            }
            match compile_with(&bc, entry, &p, &LowerInputs::new()) {
                Ok(a) => {
                    if let Err(e) = link_and_validate(&a, &p) {
                        failures.push(format!("{at}: {e}"));
                    }
                }
                Err(e) => failures.push(format!("{at}: {e}")),
            }
        }
    }
    for f in &failures {
        println!("{f}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

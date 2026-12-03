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

use crate::device::DevicePolicy;
use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, AssembleError,
};
use crate::spirv::testing::committed_profiles_with;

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

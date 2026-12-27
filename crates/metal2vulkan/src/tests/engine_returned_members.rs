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
//! Each returned struct holds a pointer, so a phi of two is one of each member read
//! (`canon::members`), the struct of floats a member of its own, made by the insertions into it. On
//! every committed identity profile, with buffer arguments reached at their addresses and through the
//! bound-buffer form where the profile answers its query, each entry compiles to a module that links
//! and passes L3, with no such struct left to read a member of. `jvp_views`' values on Metal and
//! Vulkan are its authored case
//! (`struct-of-a-pointer-joined-from-a-buffer-argument-and-an-argument-buffer-field-per-thread`).
//!
//! No GPU is used.

use super::engine_word_phases::{bound_identity_profiles, identity_profiles};
use crate::lower::select::LowerInputs;
use crate::pipeline::testing::{compile_with, engine_fixture, link_and_validate};

/// Each fixture, and its entries.
const ENTRIES: [(&str, &str); 3] = [
    ("returned_plain_members", "rpm_pair"),
    ("returned_plain_members", "rpm_weights"),
    ("joined_view_pointers", "jvp_views"),
];

/// Each entry, on every identity profile: a module that links and passes L3, made of no struct that
/// holds a pointer.
#[test]
fn returned_structs_compile_a_member_at_a_time() {
    let mut failures = Vec::new();
    for (stem, entry) in ENTRIES {
        let bc = engine_fixture(stem);
        for (name, p) in identity_profiles()
            .into_iter()
            .chain(bound_identity_profiles())
        {
            let at = format!("{entry} on {name}");
            match compile_with(&bc, entry, &p, &LowerInputs::new()) {
                Ok(a) => {
                    let pointers = |s: &&String| s.starts_with("arith.aggregate.");
                    if let Some(left) = a.strategies.entries.keys().find(pointers) {
                        failures.push(format!("{at}: {left}"));
                    }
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

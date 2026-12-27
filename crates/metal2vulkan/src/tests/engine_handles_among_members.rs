//! Textures and samplers chosen among the members of one argument buffer at places the run decides,
//! kept beside bound ones in thread memory, and chosen again there, end to end.
//!
//! The kernels are those of the owned fixture `shader_programs/handles_among_members`, each built with
//! optimization and without: what the compiler leaves of one source differs, and so does what refused
//! it. The conformance cases `handles-among-members` and
//! `handles-among-members-without-optimization` hold their answers to Metal's.

use crate::pipeline::testing::{compile, engine_dir, link_and_validate, llvm_assemble, profile};

/// Kernels `kernels` of the fixture, built both ways, compile and pass L3 on a device of each of
/// three vendors.
fn compiled(kernels: &[&str]) {
    let profiles = ["amd-780m-radv", "intel-irisxe-anv", "nvidia-rtx50-linux"];
    let profiles = profiles.map(|stem| (stem, profile(stem).expect("profile")));
    let mut refused = Vec::new();
    for library in ["handles_among_members", "handles_among_members_unoptimized"] {
        let path = engine_dir().join(format!("../shader_programs/{library}.ll"));
        let bc = llvm_assemble(&path);
        for kernel in kernels {
            for (stem, p) in &profiles {
                let what = format!("{stem} {library} {kernel}");
                match compile(&bc, kernel, p) {
                    Ok(a) => {
                        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                    }
                    Err(e) => refused.push(format!("{what}: {e}")),
                }
            }
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

/// A choice between two members, each at an index the run decides: the memory plan joins the places
/// of both sides, and each side alone names its member. And an index the compiler scaled itself, or
/// folded an array's place in its structure into.
#[test]
fn a_choice_between_two_members_is_one_of_each() {
    compiled(&["one_member_or_another", "a_sampler_by_the_last_key"]);
}

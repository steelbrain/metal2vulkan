//! Samplers the source states in tables of its own (fixture `shader_programs/sampler_tables`), and the
//! same source built without optimization (`shader_programs/unoptimized_sampler_tables`), whose every
//! pick is a copy in thread memory.

use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{compile_kept, fixtures_dir, link_and_validate, llvm_assemble};
use crate::spirv::testing::committed_profiles;

/// Each kernel, and the samplers of its tables it may pick.
const KERNELS: [(&str, usize); 6] = [
    ("st_two_indices", 6),
    ("st_handed_on", 4),
    ("st_weighed", 3),
    ("st_referred", 4),
    ("st_copied", 2),
    ("st_kept", 3),
];

/// Every pick is one of its table's samplers, on every committed profile: the pipeline names as many
/// as the table's elements the indices may reach. So a table read at two indices, through a struct
/// type that spells the padding its initializer leaves out, beside numbers of the same element, by a
/// reference, or copied whole into thread memory is no memory, whose samplers would have no bytes.
#[test]
fn a_pick_from_a_table_of_samplers_is_one_of_its_samplers() {
    let mut wrong = Vec::new();
    for fixture in ["sampler_tables", "unoptimized_sampler_tables"] {
        let bitcode = llvm_assemble(&fixtures_dir().join(format!("shader_programs/{fixture}.ll")));
        for (stem, p) in committed_profiles().expect("profiles") {
            for (entry, samplers) in KERNELS {
                let what = format!("{stem}: {fixture}: {entry}");
                let (a, plan, _) = match compile_kept(&bitcode, entry, &p) {
                    Ok(compiled) => compiled,
                    Err(e) => {
                        wrong.push(format!("{what}: {e}"));
                        continue;
                    }
                };
                if let Err(e) = link_and_validate(&a, &p) {
                    wrong.push(format!("{what}: {e}"));
                }
                let picked = (plan.push.fields.iter())
                    .filter(|f| matches!(f.field, PushField::ConstexprSampler(_)))
                    .count();
                if picked != samplers {
                    wrong.push(format!("{what}: {picked} samplers, not {samplers}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

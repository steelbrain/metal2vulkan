//! Unsigned differences that a program puts 0 in the place of (`lower::arith::difference`,
//! `lower::arith::math`): no module subtracts one from the other of two numbers it also compares
//! where a 0 may take the difference's place, which Mesa's compilers would make a saturating
//! difference of. What the programs answer is the conformance case `differences-held-at-zero`; here
//! only the modules' shape is held.

use std::collections::BTreeSet;

use crate::pipeline::testing::{compile, llvm_assemble_text, profile, spirv_insts};
use crate::spv::{GlslStd450Op, Op};

/// The maxima, the differences that are negated and the others of a module.
fn shape(words: &[u32]) -> [usize; 3] {
    let (mut differences, mut negated) = (BTreeSet::new(), 0);
    let mut maxima = 0;
    for w in spirv_insts(words) {
        match w[0] & 0xffff {
            op if op == Op::ISub as u32 => {
                differences.insert(w[2]);
            }
            op if op == Op::SNegate as u32 => negated += usize::from(differences.contains(&w[3])),
            op if op == Op::ExtInst as u32 => {
                maxima += usize::from(w[4] == GlslStd450Op::UMax as u32);
            }
            _ => {}
        }
    }
    [maxima, negated, differences.len() - negated]
}

/// The kernels of the fixture, and their module's shape built with and without optimization.
const KERNELS: [(&str, [usize; 3], [usize; 3]); 16] = [
    ("saturating", [1, 0, 1], [1, 0, 1]),
    ("chosen", [1, 0, 1], [0, 1, 0]),
    ("branched", [1, 0, 1], [0, 1, 0]),
    ("beside_a_load", [0, 1, 0], [0, 1, 0]),
    ("behind_another_condition", [0, 1, 0], [0, 1, 0]),
    ("of_a_function", [0, 1, 0], [0, 1, 0]),
    ("of_a_function_beside_a_load", [0, 1, 0], [0, 1, 0]),
    ("factor", [0, 1, 0], [0, 1, 0]),
    // The mask itself is a difference from 0 there.
    ("masked", [0, 1, 0], [0, 1, 1]),
    ("vector", [0, 2, 0], [0, 2, 0]),
    // Compared as signed numbers without optimization.
    ("sixteen_bits", [0, 1, 0], [0, 0, 1]),
    // A 0 meets none of these, or another comparison does: the pass takes the generous side where one
    // is stored.
    ("wrapped", [0, 0, 1], [0, 1, 0]),
    ("distance_apart", [0, 2, 0], [0, 2, 0]),
    ("uncompared", [0, 0, 1], [0, 0, 1]),
    ("of_another_comparison", [0, 0, 1], [0, 0, 1]),
    ("of_a_signed_comparison", [0, 0, 1], [0, 0, 1]),
];

#[test]
fn a_difference_that_may_meet_a_0_is_no_saturating_one_to_a_driver() {
    let p = profile("nvidia-rtx5080-laptop").expect("profile");
    let programs = ["differences", "differences_o0"].map(|name| {
        let path = metal2vulkan_devtools::engine_dir().join(format!("{name}.ll"));
        llvm_assemble_text(&std::fs::read_to_string(path).expect("the fixture"))
    });
    let held = KERNELS.map(|(entry, ..)| {
        let [optimized, plain] = programs.each_ref().map(|program| {
            let a = compile(program, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
            shape(&a.module.words)
        });
        (entry, optimized, plain)
    });
    assert_eq!(held, KERNELS);
}

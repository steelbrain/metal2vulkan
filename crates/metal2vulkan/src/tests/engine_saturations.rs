//! 64-bit sums, differences and steps that a program holds at the end of their type by a minimum, a
//! maximum or a choice (`lower::arith::saturate`): none is left as the program wrote it, in which
//! NVIDIA's driver finds a saturating instruction that it answers wrong, and what differs in one thing
//! is. What the kernels answer is the conformance case `fixture-forms-saturating-steps`; here only the
//! modules' shape is held.

use std::collections::BTreeSet;

use crate::pipeline::testing::{compile, llvm_assemble_text, profile, spirv_insts};
use crate::spv::{GlslStd450Op, Op};

/// The kernels of the fixture that hold a number at the end of its type.
const SATURATIONS: [&str; 22] = [
    "difference_by_maximum",
    "difference_by_minimum",
    "difference_from_constant",
    "sum_by_minimum",
    "sum_with_constant",
    "step_up",
    "step_down",
    "signed_step_up",
    "difference_and_maximum",
    "sum_over_constant",
    "sum_under_constant",
    "sums_with_constants",
    "differences_from_constants",
    "differences_under_constants",
    "sum_below_either",
    "signed_sum_over_constant",
    "signed_sum_under_constant",
    "signed_sums_with_constants",
    "signed_step_down",
    "signed_difference",
    "signed_difference_over_constant",
    "sum_below_one",
];

/// Those of 64 bits that hold none.
const OTHERS: [&str; 18] = [
    "maximum_less_another",
    "less_minimum_of_others",
    "maximum_less_another_constant",
    "minimum_with_another",
    "minimum_with_another_constant",
    "signed_maximum",
    "step_up_from_another",
    "step_up_at_another",
    "step_up_by_two",
    "step_down_at_one",
    "sum_early",
    "difference_early",
    "sum_of_another_constant",
    "sum_below_either_of_others",
    "sum_below_another",
    "signed_sum_early",
    "signed_difference_early",
    "signed_step_down_by_two",
];

/// Those of 32 bits, whose sums and choices every driver run answers right.
const NARROW: [&str; 2] = ["narrow_maximum", "narrow_step_up"];

/// The sums and differences of `words` on lanes of `bits` bits that read a minimum or a maximum of the
/// signs of `ends`, and the choices of a sum by a comparison of such lanes.
fn as_written(words: &[u32], bits: u32, ends: &[GlslStd450Op]) -> usize {
    let (mut ty, mut of) = (BTreeSet::new(), BTreeSet::new());
    let (mut held, mut sums, mut compared) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let mut found = 0;
    let compares = [
        Op::IEqual,
        Op::INotEqual,
        Op::ULessThan,
        Op::ULessThanEqual,
        Op::UGreaterThan,
        Op::UGreaterThanEqual,
        Op::SLessThan,
        Op::SLessThanEqual,
        Op::SGreaterThan,
        Op::SGreaterThanEqual,
    ];
    for w in spirv_insts(words) {
        let op = w[0] & 0xffff;
        let is = |named: Op| op == named as u32;
        let any = |set: &BTreeSet<u32>, at: &[u32]| at.iter().any(|id| set.contains(id));
        if is(Op::TypeInt) && w[2] == bits || is(Op::TypeVector) && ty.contains(&w[2]) {
            ty.insert(w[1]);
            continue;
        }
        // Every instruction of these has a type and a result.
        let typed = w.len() > 3 && ty.contains(&w[1]);
        if typed {
            of.insert(w[2]);
        }
        if is(Op::ExtInst) && typed && ends.iter().any(|&e| w[4] == e as u32) {
            held.insert(w[2]);
        } else if (is(Op::IAdd) || is(Op::ISub)) && typed {
            sums.insert(w[2]);
            found += usize::from(any(&held, &w[3..]));
        } else if compares.iter().any(|&c| is(c)) && of.contains(&w[3])
            || is(Op::LogicalOr) && any(&compared, &w[3..])
        {
            compared.insert(w[2]);
        } else if is(Op::Select) && typed {
            found += usize::from(compared.contains(&w[3]) && any(&sums, &w[4..]));
        }
    }
    found
}

#[test]
fn no_module_holds_a_64_bit_number_at_its_end_as_written() {
    use GlslStd450Op::{SMax, SMin, UMax, UMin};
    let path = metal2vulkan_devtools::engine_dir().join("saturations.ll");
    let bc = llvm_assemble_text(&std::fs::read_to_string(path).expect("the fixture"));
    // The lowering reads no profile; this one binds its buffers, so no 32-bit address is computed.
    let p = profile("nvidia-rtx5080-laptop").expect("profile");
    let kernels = [
        (&SATURATIONS[..], 64, 0),
        (&OTHERS[..], 64, 1),
        (&NARROW[..], 32, 1),
    ];
    for (kernels, bits, kept) in kernels {
        // A signed minimum is right as it is, and what a signed sum becomes.
        let ends = if kept == 0 {
            &[UMax, UMin][..]
        } else {
            &[UMax, UMin, SMax, SMin][..]
        };
        for entry in kernels {
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
            let found = as_written(&a.module.words, bits, ends);
            assert_eq!(found, kept, "{entry}: kept as the program wrote it");
        }
    }
}

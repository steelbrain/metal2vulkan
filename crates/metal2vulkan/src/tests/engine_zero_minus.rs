//! A subtraction from the constant `+0` whose zero's sign the program may read is a fused
//! multiply-add (`lower::arith::zero_minus`): NVIDIA's driver takes the `OpFSub` for a negation,
//! whose zero has the other sign, in every float operation that reads it. What the kernels answer is
//! the conformance case `kernel-words-zero-signs`; here only the modules' shape is held.

use std::collections::BTreeSet;

use crate::pipeline::testing::{compile, llvm_assemble_text, profile, spirv_insts};
use crate::spv::Op;

/// With 16-bit float arithmetic and without.
const PROFILES: [&str; 3] = ["nvidia-rtx5080-laptop", "runtime-floor", "moltenvk-m3"];

#[test]
fn no_module_subtracts_from_the_constant_zero() {
    let path = metal2vulkan_devtools::engine_dir().join("zero_signs.ll");
    let bc = llvm_assemble_text(&std::fs::read_to_string(path).expect("the fixture"));
    // Each kernel and the subtractions of its own that stay: `z - x` of a loaded `z`.
    let kernels = [
        ("zero_signs", 0),
        ("zero_signs_carried", 1),
        ("zero_signs_summed", 0),
        ("zero_signs_half", 0),
    ];
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        for (entry, kept) in kernels {
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            let (mut zeros, mut subtractions) = (BTreeSet::new(), 0);
            for w in spirv_insts(&a.module.words) {
                let op = w[0] & 0xffff;
                let is = |named: Op| op == named as u32;
                if is(Op::ConstantNull)
                    || is(Op::Constant) && w[3..].iter().all(|&word| word == 0)
                    || is(Op::ConstantComposite) && w[3..].iter().any(|lane| zeros.contains(lane))
                {
                    zeros.insert(w[2]);
                } else if is(Op::FSub) {
                    subtractions += 1;
                    assert!(!zeros.contains(&w[3]), "{stem} {entry}: 0 - %{}", w[4]);
                }
            }
            assert_eq!(subtractions, kept, "{stem} {entry}: OpFSub");
        }
    }
}

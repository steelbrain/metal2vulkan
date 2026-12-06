//! A fragment function that reads an interpolant inside a branch and a loop compiles on every
//! committed profile, its reads made in the function's first block.
//!
//! The owned fixture `fragment_interpolate_in_branch_and_loop` reads `interpolate_at_offset` at a
//! constant offset in a branch and `interpolate_at_sample` at sample 0 in a loop whose trip count
//! is the invocation's own, where some of the quad's invocations are elsewhere. RADV's
//! `InterpolateAtOffset` and `InterpolateAtSample` read values that are not the input's there
//! (`Feature::DivergentInterpolation`), so each read is made at the entry, where every invocation
//! of the quad runs, and the site takes its value (`lower::fragment`'s `interpolate`): the
//! module's every interpolation instruction lies in a function's first block. `llvm-as`
//! assembles the fixture; a missing tool skips visibly.

use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, AssembleError,
};
use crate::spirv::testing::committed_profiles;
use crate::spv::{GlslStd450Op, Op};

/// The function compiles, links and validates on every committed profile, and its two
/// interpolation instructions lie in a function's first block.
#[test]
fn an_interpolant_read_in_a_branch_and_a_loop_is_made_in_the_first_block_on_every_profile() {
    let path = fixtures_dir().join("fragment_interpolate_in_branch_and_loop.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let profiles = committed_profiles().expect("the committed profiles");
    for (stem, p) in &profiles {
        let a = compile(&bc, "interpolate_in_branch_and_loop", p)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let (first, later) = interpolations_by_block(&words);
        assert_eq!(
            (first, later),
            (2, 0),
            "{stem}: interpolations in the first block, and later"
        );
    }
    assert!(profiles.len() > 10, "{} profiles", profiles.len());
}

/// The `InterpolateAtSample` and `InterpolateAtOffset` instructions of `words` in the first block
/// of a function, and in any later block.
fn interpolations_by_block(words: &[u32]) -> (usize, usize) {
    let (mut first, mut later) = (0, 0);
    let mut labels = 0;
    let mut at = 5;
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if op == Op::Function as u32 {
            labels = 0;
        } else if op == Op::Label as u32 {
            labels += 1;
        } else if op == Op::ExtInst as u32 && count >= 5 {
            let inst = words[at + 4];
            if inst == GlslStd450Op::InterpolateAtSample as u32
                || inst == GlslStd450Op::InterpolateAtOffset as u32
            {
                match labels {
                    1 => first += 1,
                    _ => later += 1,
                }
            }
        }
        at += count.max(1);
    }
    (first, later)
}

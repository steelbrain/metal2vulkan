//! A fragment function that reads an interpolant inside a branch and a loop is refused on every
//! committed profile, `NotImplemented(DivergentInterpolation)`.
//!
//! The owned fixture `fragment_interpolate_in_branch_and_loop` reads `interpolate_at_offset` in a
//! branch and `interpolate_at_sample` in a loop whose trip count is the invocation's own, where
//! some of the quad's invocations are elsewhere: RADV's `InterpolateAtOffset` and
//! `InterpolateAtSample` read values that are not the input's there, so the shape is one gap on
//! every device (`Feature::DivergentInterpolation`). `llvm-as` assembles the fixture; a missing tool
//! skips visibly.

use crate::error::{Error, Feature, Needs};
use crate::pipeline::testing::{compile, fixtures_dir, llvm_assemble, AssembleError};
use crate::spirv::testing::committed_profiles;

/// The function is refused on every committed profile, as the gap of its own kind.
#[test]
fn an_interpolant_read_in_a_branch_and_a_loop_is_refused_on_every_profile() {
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
        match compile(&bc, "interpolate_in_branch_and_loop", p) {
            Err(Error::Unsupported(u))
                if u.feature == Feature::DivergentInterpolation
                    && u.needs == Needs::NotImplemented => {}
            Err(e) => panic!("{stem}: {e:?}"),
            Ok(_) => panic!("{stem}: compiled"),
        }
    }
    assert!(profiles.len() > 10, "{} profiles", profiles.len());
}

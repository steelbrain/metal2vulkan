//! Members of two present argument buffers merged.
//!
//! The owned fixture `engine/pab_present_buffers_merged` binds two argument buffers of one layout,
//! `left` and `right`, and merges their members by the run-time word `mode`: `pab_textures` loads
//! a texture member through a select of the two members' addresses (the integer round trip, an
//! `i64` load and an `inttoptr`), and `pab_samplers` a sampler member through such a select. Each
//! member is the handle at the same offset of the same layout, read as one resource ID through a
//! pointer whose static candidates are the two slots (`memory::handles::within`). Both kernels
//! compile and validate on every committed profile.
//!
//! `llvm-as` assembles the fixture; without it the test skips visibly. No GPU is used.

use crate::budget::SPIRV_WORDS;
use crate::library::FunctionConstantValues;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{
    engine_dir, link_and_validate, llvm_assemble, meter, AssembleError,
};
use crate::spirv::testing::committed_profiles;

const STEM: &str = "pab_present_buffers_merged";

fn assemble() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{STEM}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {STEM}.ll: {why}"),
    }
}

/// Both kernels compile and validate on every committed profile. Each outcome is printed before
/// any is judged, so one run names every refusal.
#[test]
fn present_argument_buffers_members_merged_compile_on_every_profile() {
    let Some(bc) = assemble() else {
        return;
    };
    let mut failed = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        for kernel in ["pab_textures", "pab_samplers"] {
            let outcome = compile_bitcode(
                &bc,
                EntryRef::Name(kernel),
                &FunctionConstantValues::defaults(),
                &p,
                &LoweringInputs::new(),
                &mut meter(),
                SPIRV_WORDS,
            )
            .map_err(|e| e.to_string())
            .and_then(|a| link_and_validate(&a, &p).map(|_| ()));
            let line = format!("{stem}: {kernel}: {outcome:?}");
            eprintln!("{line}");
            if outcome.is_err() {
                failed.push(line);
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

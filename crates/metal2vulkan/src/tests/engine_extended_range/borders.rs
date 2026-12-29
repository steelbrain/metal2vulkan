//! The border of an extended-range texture (`lower::sampler::border`): which functions take a
//! second value of a sample through the sampler of another border colour.

use super::*;
use crate::pipeline::sym::HandleClass;
use crate::pipeline::testing::llvm_assemble;

/// Under `LoweringInputs::extended_borders` a function that samples or gathers a colour texture
/// (`pph_accesses`), at slots or through handles, reads the array of other border colours, and one
/// that samples none compiles as without it, on every committed profile; so does each of them where
/// no texture it reaches is of an extended-range format. The interface says which of them may
/// sample through a sampler no slot names.
#[test]
fn borders_change_only_the_functions_that_sample_extended_range_textures() {
    let path = metal2vulkan_devtools::engine_dir().join("pph_accesses.ll");
    let bc = llvm_assemble(&path);
    let consts = FunctionConstantValues::defaults();
    let mut ran = 0;
    for (stem, p) in crate::spirv::testing::committed_profiles().expect("profiles") {
        for (entry, samples, through_handles) in [
            ("pph_handle", true, true),
            ("pph_fragment", true, true),
            ("pph_slot", true, false),
            ("pph_write", false, false),
            ("pph_vertex", false, false),
        ] {
            let what = format!("{entry} on {stem}");
            let compiled = |borders, coded: bool| {
                let mut inputs = LowerInputs::new();
                inputs.extended_borders = borders;
                (inputs.no_extended_slots, inputs.no_extended_handles) = (!coded, !coded);
                let entry = EntryRef::Name(entry);
                compile_bitcode(&bc, entry, &consts, &p, &inputs, &mut meter(), SPIRV_WORDS)
            };
            let Ok(plain) = compiled(false, true) else {
                continue;
            };
            let bordered = compiled(true, true).unwrap_or_else(|e| panic!("{what}: {e}"));
            for (a, borders) in [(&plain, false), (&bordered, samples)] {
                assert_eq!(a.interface.handle_samplers, through_handles, "{what}");
                let reads = (a.interface.descriptors.iter())
                    .any(|d| d.slot.kind == ResourceKind::Heap(HandleClass::BorderSampler));
                assert_eq!(reads, borders, "{what}");
                link_and_validate(a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            }
            let same = plain.module.words == bordered.module.words;
            assert_eq!(same, !samples, "{what}");
            let words = |borders| {
                let a = compiled(borders, false).unwrap_or_else(|e| panic!("{what}: {e}"));
                a.module.words.clone()
            };
            assert_eq!(words(false), words(true), "{what} of no coded texture");
            ran += 1;
        }
    }
    assert!(ran > 0);
}

//! A buffer argument with no layout read as a struct that holds a texture and a sampler.
//!
//! The owned fixture `engine/ubt_untyped_buffer_texture` declares its buffer `constant void *`,
//! so the metadata gives the argument no `air.struct_type_info`: `ubt_cast` casts it to a struct
//! of a texture and a sampler and samples the one through the other, and `ubt_to_visible` passes it
//! to the visible function `ubt_shade` of `engine/ubt_visible_material`, which reads it so. The
//! layout comes from the loads' constant offsets (`memory::handles::plain_keys`), so on every
//! committed profile each entry compiles, passes L3 and samples an image of the set-1 heap
//! through a sampler of the set-1 heap.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly. No GPU is used.

use std::collections::BTreeSet;

use super::engine_layoutless_handles::image_accesses;
use crate::budget::SPIRV_WORDS;
use crate::library::FunctionConstantValues;
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::{compile_bitcode_linked, EntryRef, LinkedSource};
use crate::pipeline::testing::{
    engine_dir, link_and_validate, llvm_assemble, meter, AssembleError,
};
use crate::spirv::testing::committed_profiles;
use crate::spv::Op;

fn assemble(stem: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{stem}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {stem}.ll: {why}"),
    }
}

/// Each entry, alone and calling the linked `ubt_shade`, compiles and samples through the heap.
#[test]
fn an_untyped_buffer_read_as_handles_samples_through_the_heap() {
    let (Some(caller), Some(visible)) = (
        assemble("ubt_untyped_buffer_texture"),
        assemble("ubt_visible_material"),
    ) else {
        return;
    };
    let none = FunctionConstantValues::defaults();
    let linked = [LinkedSource::new("ubt_shade", &visible, &none)];
    for (stem, p) in committed_profiles().expect("profiles") {
        for (entry, linked) in [("ubt_cast", &[][..]), ("ubt_to_visible", &linked[..])] {
            let a = compile_bitcode_linked(
                &caller,
                EntryRef::Name(entry),
                (&none, linked),
                &p,
                &LowerInputs::new(),
                &mut meter(),
                SPIRV_WORDS,
            )
            .unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            // A sample whose operands reach two set-1 arrays: the image's and the sampler's.
            let samples: Vec<BTreeSet<(u32, u32)>> = (image_accesses(&words).into_iter())
                .filter(|(op, _)| *op == Op::ImageSampleExplicitLod)
                .map(|(_, from)| from)
                .collect();
            assert!(
                samples.iter().any(|from| from.len() >= 2),
                "{stem}: {entry}: no sample of a set-1 image through a set-1 sampler: {samples:?}"
            );
        }
    }
}

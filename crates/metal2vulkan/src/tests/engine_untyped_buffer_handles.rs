//! A buffer argument with no layout read as a struct that holds a texture and a sampler.
//!
//! The owned fixture `engine/ubt_untyped_buffer_texture` declares its buffer `constant void *`,
//! so the metadata gives the argument no `air.struct_type_info`: `ubt_cast` casts it to a struct
//! of a texture and a sampler and samples the one through the other, and `ubt_to_visible` passes it
//! to the visible function `ubt_shade` of `engine/ubt_visible_material`, which reads it so. The
//! member a handle load reads is known only from an argument buffer's layout, so each is refused
//! `ArgumentBufferTextures`, not implemented, at the handle load, on every committed profile.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly. No GPU is used.

use crate::budget::SPIRV_WORDS;
use crate::error::{Error, Feature, Needs};
use crate::library::FunctionConstantValues;
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::{compile_bitcode_linked, EntryRef, LinkedSource};
use crate::pipeline::testing::{engine_dir, llvm_assemble, meter, AssembleError};
use crate::spirv::testing::committed_profiles;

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

/// Each entry, alone and calling the linked `ubt_shade`, is refused at a handle load.
#[test]
fn an_untyped_buffer_read_as_handles_is_refused_at_the_load() {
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
            let e = compile_bitcode_linked(
                &caller,
                EntryRef::Name(entry),
                (&none, linked),
                &p,
                &LowerInputs::new(),
                &mut meter(),
                SPIRV_WORDS,
            )
            .map(|_| ())
            .expect_err(entry);
            eprintln!("{stem}: {entry}: {e}");
            let Error::Unsupported(u) = &e else {
                panic!("{stem}: {entry}: {e}");
            };
            assert_eq!(
                u.feature,
                Feature::ArgumentBufferTextures,
                "{stem}: {entry}"
            );
            assert_eq!(u.needs, Needs::NotImplemented, "{stem}: {entry}");
            assert!(u.location.is_some(), "{stem}: {entry}: {e}");
        }
    }
}

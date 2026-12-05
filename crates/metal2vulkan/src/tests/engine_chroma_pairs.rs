//! Functions lowered for a 4:2:2 texture (`lower::texture::chroma`): at a slot
//! (`LoweringInputs::chroma_pairs`), the owned fixture `fpv_swizzled_reads`'s read, sample through
//! a runtime sampler and gathers of texture slot 0; through a handle
//! (`LoweringInputs::chroma_handles`), `a4_heap_sample`'s samples of an argument buffer's texture.
//! A function lowered without them holds none of the decode.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

use crate::lower::select::LowerInputs;
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{compile_with, link_and_validate};
use crate::pipeline::PrecisionNote;
use crate::spirv::testing::committed_profiles;

use super::engine_mesh::fixture;

/// `fpv_swizzled_reads`' texture slot.
const SLOT: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 0,
};

/// `fpv_swizzled_reads`' kernels of a read, a sample and a gather of its texture.
const KERNELS: [&str; 3] = ["fpv_swz_read", "fpv_swz_sample", "fpv_swz_gather_x"];

/// Each kernel lowered with its texture slot named in `LoweringInputs::chroma_pairs` validates
/// on every committed profile and is not the module lowered without it; the sample through a
/// runtime sampler, which may magnify linearly, records `PrecisionNote::BicubicFilterArithmetic`,
/// and neither the read and the gather nor any module lowered without the slot does. A slot the
/// kernel does not declare leaves its module as it was, word for word.
#[test]
fn a_slot_bound_to_a_four_two_two_texture_decodes_its_bytes() {
    let Some(bc) = fixture("fpv_swizzled_reads") else {
        return;
    };
    let mut chroma = LowerInputs::new();
    chroma.chroma_pairs.insert(SLOT);
    let mut elsewhere = LowerInputs::new();
    elsewhere.chroma_pairs.insert(SlotRef { index: 5, ..SLOT });
    let note = PrecisionNote::BicubicFilterArithmetic;
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for entry in KERNELS {
            let what = format!("{entry} on {stem}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&bc, entry, &p, inputs).unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let plain = compiled(&LowerInputs::new());
            let decoded = compiled(&chroma);
            link_and_validate(&decoded, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_ne!(plain.module.words, decoded.module.words, "{what}");
            assert!(!plain.precision.contains(&note), "{what}");
            assert_eq!(
                decoded.precision.contains(&note),
                entry == "fpv_swz_sample",
                "{what}: {:?}",
                decoded.precision
            );
            let unbound = compiled(&elsewhere);
            assert_eq!(plain.module.words, unbound.module.words, "{what}");
            ran += 1;
        }
    }
    assert!(ran > 0);
}

/// `a4_heap_sample`, which samples an argument buffer's `float` texture, states it
/// (`StageInterface::handle_float_images`), and lowered under `LoweringInputs::chroma_handles`
/// validates and is not the module lowered without it, on every committed profile that compiles
/// it; `fpv_swz_read`, which reaches no texture through a handle, states none and lowers under
/// it to the module it lowers to without it, word for word.
#[test]
fn chroma_handles_decode_only_a_function_that_reaches_textures_through_handles() {
    let (Some(heap), Some(slots)) = (fixture("a4_heap_sample"), fixture("fpv_swizzled_reads"))
    else {
        return;
    };
    let mut handles = LowerInputs::new();
    handles.chroma_handles = true;
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let what = format!("a4_heap_sample on {stem}");
        if let Ok(plain) = compile_with(&heap, "a4_heap_sample", &p, &LowerInputs::new()) {
            assert!(plain.interface.handle_float_images, "{what}");
            let decoded = compile_with(&heap, "a4_heap_sample", &p, &handles)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&decoded, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_ne!(plain.module.words, decoded.module.words, "{what}");
            ran += 1;
        }
        let what = format!("fpv_swz_read on {stem}");
        let plain = compile_with(&slots, "fpv_swz_read", &p, &LowerInputs::new())
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(!plain.interface.handle_float_images, "{what}");
        let under = compile_with(&slots, "fpv_swz_read", &p, &handles)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(plain.module.words, under.module.words, "{what}");
    }
    assert!(ran > 0);
}

/// A module's instructions, texel fetches (`OpImageFetch`), samples (`OpImageSample*`),
/// selection merges and loop merges.
fn sizes(words: &[u32]) -> String {
    let (mut at, mut instructions) = (5, 0);
    let (mut fetches, mut samples, mut selections, mut loops) = (0, 0, 0, 0);
    while at < words.len() {
        match words[at] & 0xffff {
            95 => fetches += 1,
            87..=94 => samples += 1,
            247 => selections += 1,
            246 => loops += 1,
            _ => {}
        }
        instructions += 1;
        at += ((words[at] >> 16) as usize).max(1);
    }
    format!(
        "{} words, {instructions} instructions, {fetches} fetches, {samples} samples, \
         {selections} selections, {loops} loops",
        words.len()
    )
}

/// The size of each module a 4:2:2 decode lowers, beside the module lowered without it: a
/// kernel's read, sample through a runtime sampler and gather of slot 0 (`fpv_swizzled_reads`),
/// a fragment function's sample through a runtime sampler (`device_level`'s `dl_runtime`), the 40
/// samples of fragment texture 3 of `grd_half_many_samples`, and `a4_heap_sample`'s samples
/// through a handle.
#[test]
fn four_two_two_module_sizes() {
    let (Some(slots), Some(levels), Some(many), Some(heap)) = (
        fixture("fpv_swizzled_reads"),
        fixture("device_level"),
        fixture("grd_half_many_samples"),
        fixture("a4_heap_sample"),
    ) else {
        return;
    };
    let fragment = SlotRef {
        stage: Stage::Fragment,
        ..SLOT
    };
    let mut kernel_inputs = LowerInputs::new();
    kernel_inputs.chroma_pairs.insert(SLOT);
    let mut fragment_inputs = LowerInputs::new();
    fragment_inputs.chroma_pairs.insert(fragment);
    let mut third_inputs = LowerInputs::new();
    third_inputs.chroma_pairs.insert(SlotRef {
        index: 3,
        ..fragment
    });
    let mut handle_inputs = LowerInputs::new();
    handle_inputs.chroma_handles = true;
    let rows: [(&[u8], &str, &LowerInputs); 6] = [
        (&slots, "fpv_swz_read", &kernel_inputs),
        (&slots, "fpv_swz_sample", &kernel_inputs),
        (&slots, "fpv_swz_gather_x", &kernel_inputs),
        (&levels, "dl_runtime", &fragment_inputs),
        (&many, "grd_half_many_samples", &third_inputs),
        (&heap, "a4_heap_sample", &handle_inputs),
    ];
    for (stem, p) in committed_profiles().expect("profiles") {
        for (bc, entry, inputs) in rows {
            let (Ok(plain), Ok(decoded)) = (
                compile_with(bc, entry, &p, &LowerInputs::new()),
                compile_with(bc, entry, &p, inputs),
            ) else {
                println!("{stem}: {entry}: not compiled");
                continue;
            };
            println!(
                "{stem}: {entry}: plain {}; decoded {}",
                sizes(&plain.module.words),
                sizes(&decoded.module.words)
            );
        }
    }
}

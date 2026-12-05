//! Functions lowered for a texture held as its planes (`lower::texture::planes`, any format held
//! so): at a slot (`LoweringInputs::two_plane_slots`), the owned fixture
//! `fpv_swizzled_reads`'s read and sample through a runtime sampler of texture slot 0, and its
//! gather, which is refused; through a handle (`LoweringInputs::two_plane_handles`),
//! `a4_heap_sample`'s samples of an argument buffer's texture. A function lowered without them
//! holds none of the conversion.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

use crate::error::{Error, Feature, Unsupported};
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

/// Each of `fpv_swizzled_reads`' read and sample kernels lowered with its texture slot named in
/// `LoweringInputs::two_plane_slots` is not the module lowered without it, and links and validates
/// on every committed profile whose limits hold the second-plane array; the sample through a
/// runtime sampler records `PrecisionNote::PlaneSampleConversion`, and neither the read nor any
/// module lowered without the slot does. The gather kernel is refused as
/// `Feature::TwoPlaneGather`. A slot the kernel does not declare leaves its module as it was,
/// word for word.
#[test]
fn a_slot_bound_to_a_texture_held_as_its_planes_converts_them() {
    let Some(bc) = fixture("fpv_swizzled_reads") else {
        return;
    };
    let mut planes = LowerInputs::new();
    planes.two_plane_slots.insert(SLOT);
    let mut elsewhere = LowerInputs::new();
    elsewhere
        .two_plane_slots
        .insert(SlotRef { index: 5, ..SLOT });
    let note = PrecisionNote::PlaneSampleConversion;
    let mut linked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for entry in ["fpv_swz_read", "fpv_swz_sample"] {
            let what = format!("{entry} on {stem}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&bc, entry, &p, inputs).unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let plain = compiled(&LowerInputs::new());
            let converted = compiled(&planes);
            assert_ne!(plain.module.words, converted.module.words, "{what}");
            if p.second_planes() {
                link_and_validate(&converted, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                linked += 1;
            }
            assert!(!plain.precision.contains(&note), "{what}");
            assert_eq!(
                converted.precision.contains(&note),
                entry == "fpv_swz_sample",
                "{what}: {:?}",
                converted.precision
            );
            let unbound = compiled(&elsewhere);
            assert_eq!(plain.module.words, unbound.module.words, "{what}");
        }
        let what = format!("fpv_swz_gather_x on {stem}");
        match compile_with(&bc, "fpv_swz_gather_x", &p, &planes) {
            Err(Error::Unsupported(Unsupported {
                feature: Feature::TwoPlaneGather,
                ..
            })) => {}
            other => panic!("{what}: {:?}", other.map(|c| c.precision.clone())),
        }
    }
    assert!(
        linked > 0,
        "no committed profile holds the second-plane array"
    );
}

/// `a4_heap_sample`, which samples an argument buffer's `float` texture through constexpr
/// samplers whose filters are nearest, lowered under `LoweringInputs::two_plane_handles` is not the
/// module lowered without it, records no `PrecisionNote::PlaneSampleConversion` (a nearest sample
/// reads Metal's texel, exactly), and links and validates on every committed profile that compiles
/// it and holds the second-plane array; `fpv_swz_read`, which reaches no texture through
/// a handle, lowers under it to the module it lowers to without it, word for word.
#[test]
fn two_plane_handles_convert_only_in_a_function_that_reaches_textures_through_handles() {
    let (Some(heap), Some(slots)) = (fixture("a4_heap_sample"), fixture("fpv_swizzled_reads"))
    else {
        return;
    };
    let mut handles = LowerInputs::new();
    handles.two_plane_handles = true;
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let what = format!("a4_heap_sample on {stem}");
        if let Ok(plain) = compile_with(&heap, "a4_heap_sample", &p, &LowerInputs::new()) {
            let converted = compile_with(&heap, "a4_heap_sample", &p, &handles)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_ne!(plain.module.words, converted.module.words, "{what}");
            let note = PrecisionNote::PlaneSampleConversion;
            assert!(!converted.precision.contains(&note), "{what}");
            if p.second_planes() {
                link_and_validate(&converted, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                ran += 1;
            }
        }
        let what = format!("fpv_swz_read on {stem}");
        let plain = compile_with(&slots, "fpv_swz_read", &p, &LowerInputs::new())
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        let under = compile_with(&slots, "fpv_swz_read", &p, &handles)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(plain.module.words, under.module.words, "{what}");
    }
    assert!(ran > 0);
}

//! Functions lowered for a texture held as its planes (`lower::texture::planes`, any format held
//! so): at a slot (`LoweringInputs::two_plane_slots`), the owned fixture
//! `fpv_swizzled_reads`'s read, sample through a runtime sampler and gathers of texture slot 0;
//! through a handle (`LoweringInputs::two_plane_handles`), `a4_heap_sample`'s samples of an
//! argument buffer's texture. A function lowered without them holds none of the conversion, and an
//! access that takes no implicit derivative reads the second plane only in a branch.

use std::collections::BTreeSet;

use crate::lower::select::LowerInputs;
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{compile_with, engine_fixture, link_and_validate, link_standalone};
use crate::pipeline::PrecisionNote;
use crate::spirv::testing::committed_profiles;

use super::engine_identity_contain::insts;

/// `fpv_swizzled_reads`' texture slot.
const SLOT: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 0,
};

/// Each of `fpv_swizzled_reads`' read, sample and gather kernels lowered with its texture slot
/// named in `LoweringInputs::two_plane_slots` is not the module lowered without it, and links and
/// validates on every committed profile whose limits hold the second-plane array; the sample
/// through a runtime sampler records `PrecisionNote::PlaneSampleConversion`, and neither the read,
/// a gather (Metal's texels, exactly) nor any module lowered without the slot does. A slot the
/// kernel does not declare leaves its module as it was, word for word.
#[test]
fn a_slot_bound_to_a_texture_held_as_its_planes_converts_them() {
    let bc = engine_fixture("fpv_swizzled_reads");
    let mut planes = LowerInputs::new();
    planes.two_plane_slots.insert(SLOT);
    let mut elsewhere = LowerInputs::new();
    elsewhere
        .two_plane_slots
        .insert(SlotRef { index: 5, ..SLOT });
    let note = PrecisionNote::PlaneSampleConversion;
    let mut linked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for entry in [
            "fpv_swz_read",
            "fpv_swz_sample",
            "fpv_swz_gather_x",
            "fpv_swz_gather_y",
            "fpv_swz_gather_z",
            "fpv_swz_gather_w",
        ] {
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
    let (heap, slots) = (
        engine_fixture("a4_heap_sample"),
        engine_fixture("fpv_swizzled_reads"),
    );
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

/// For each load of an image of the second-plane array (set 2) in linked module `words`, whether
/// its block is the true target of an `OpBranchConditional` that an image access of its function
/// comes before (a sample, gather, fetch or read: the device's own, made before the branch, in
/// the branch's own block or one laid out before it, as a structured function lays out a block's
/// dominators first). `RGB10A8_2P_XR10`'s alpha plane is read in a branch of its own, after the
/// merge of the planes' branch (`lower::texture::planes::alpha_branched`).
fn second_plane_loads(words: &[u32]) -> Vec<bool> {
    const DECORATE: u32 = crate::spv::Op::Decorate as u32;
    const DESCRIPTOR_SET: u32 = 34;
    const ACCESS_CHAIN: u32 = crate::spv::Op::AccessChain as u32;
    const IN_BOUNDS_ACCESS_CHAIN: u32 = crate::spv::Op::InBoundsAccessChain as u32;
    const LOAD: u32 = crate::spv::Op::Load as u32;
    const FUNCTION: u32 = crate::spv::Op::Function as u32;
    const LABEL: u32 = crate::spv::Op::Label as u32;
    const BRANCH_CONDITIONAL: u32 = crate::spv::Op::BranchConditional as u32;
    // OpImageSample{Implicit,Explicit}Lod, their Dref forms, OpImageFetch, OpImageGather,
    // OpImageDrefGather and OpImageRead.
    const IMAGE_ACCESSES: [u32; 8] = [87, 88, 89, 90, 95, 96, 97, 98];
    let mut planes: BTreeSet<u32> = insts(words)
        .filter(|(op, i)| *op == DECORATE && i.get(2..4) == Some(&[DESCRIPTOR_SET, 2][..]))
        .map(|(_, i)| i[1])
        .collect();
    let mut guarded = BTreeSet::new();
    let mut loads = Vec::new();
    let (mut block, mut accessed) = (0, false);
    for (op, i) in insts(words) {
        match op {
            FUNCTION => accessed = false,
            LABEL => block = i[1],
            ACCESS_CHAIN | IN_BOUNDS_ACCESS_CHAIN if planes.contains(&i[3]) => {
                planes.insert(i[2]);
            }
            LOAD if planes.contains(&i[3]) => loads.push(block),
            BRANCH_CONDITIONAL if accessed => {
                guarded.insert(i[2]);
            }
            _ if IMAGE_ACCESSES.contains(&op) => accessed = true,
            _ => {}
        }
    }
    loads.iter().map(|b| guarded.contains(b)).collect()
}

/// An access that takes no implicit derivative of a texture that may be held as its planes reads
/// the second plane only in a branch taken where it is, after the device's own access: at a slot,
/// `fpv_swizzled_reads`' read, its sample through a runtime sampler (a kernel's, at Metal's
/// default level 0) and its gathers; through a handle, `a4_heap_sample`'s nearest sample and pixel
/// sample (kernels'). A texture not held so then runs only the device's access, on every
/// committed profile that holds the second-plane array.
#[test]
fn an_access_without_implicit_derivatives_reads_the_second_plane_only_in_a_branch() {
    let (slots, heap) = (
        engine_fixture("fpv_swizzled_reads"),
        engine_fixture("a4_heap_sample"),
    );
    let mut at_slot = LowerInputs::new();
    at_slot.two_plane_slots.insert(SLOT);
    let mut handles = LowerInputs::new();
    handles.two_plane_handles = true;
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        if !p.second_planes() {
            continue;
        }
        let cases = [
            (&slots, "fpv_swz_read", &at_slot),
            (&slots, "fpv_swz_sample", &at_slot),
            (&slots, "fpv_swz_gather_x", &at_slot),
            (&slots, "fpv_swz_gather_w", &at_slot),
            (&heap, "a4_heap_sample", &handles),
        ];
        for (bc, entry, inputs) in cases {
            let what = format!("{entry} on {stem}");
            let Ok(a) = compile_with(bc, entry, &p, inputs) else {
                continue;
            };
            let (_, words) = link_standalone(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let loads = second_plane_loads(&words);
            assert!(!loads.is_empty(), "{what}: no load of a second plane");
            assert!(
                loads.iter().all(|&guarded| guarded),
                "{what}: a second plane read outside the branch: {loads:?}"
            );
            ran += 1;
        }
    }
    assert!(ran > 0);
}

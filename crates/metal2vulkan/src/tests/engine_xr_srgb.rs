//! Functions lowered for a `BGR10_XR_sRGB` texture (`lower::texture::extended_unorm`): at a slot
//! (`LoweringInputs::xr_srgb_slots`), the owned fixture `fpv_swizzled_reads`'s read, sample through
//! a runtime sampler and gathers of texture slot 0; through a handle
//! (`LoweringInputs::xr_srgb_handles`), `a4_heap_sample`'s samples of an argument buffer's texture.
//! A function lowered without them holds no sRGB transfer
//! (`engine_sampler::a_float_sample_site_calls_no_srgb_transfer`).
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

use crate::lower::select::LowerInputs;
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{compile_with, link_and_validate};
use crate::pipeline::PrecisionNote;
use crate::spirv::testing::committed_profiles;

use super::engine_mesh::fixture;
use super::engine_sampler::pow_calls;

/// `fpv_swizzled_reads`' texture slot.
const SLOT: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 0,
};

/// Each of `fpv_swizzled_reads`' kernels of a read, a sample and a gather of its texture, lowered
/// with its slot named in `LoweringInputs::xr_srgb_slots`, validates on every committed profile and
/// takes its value through the transfer: one call of the one routine that holds a `Pow` for the
/// device's texel, and for a sample one more, the filter of decoded texels'
/// (`lower::sampler::xr_srgb`). Lowered without it the module holds
/// neither, and one lowered with a slot the kernel does not declare is that module, word for word.
/// Both record `PrecisionNote::SrgbTexelDecode`, whose class covers the transfer, and neither
/// `PrecisionNote::BicubicFilterArithmetic` (the filter is integers) nor `DeviceSampleLevel` (the
/// kernel takes no derivative).
#[test]
fn a_slot_bound_to_a_bgr10_xr_srgb_texture_decodes_its_transfer() {
    let Some(bc) = fixture("fpv_swizzled_reads") else {
        return;
    };
    let mut named = LowerInputs::new();
    named.xr_srgb_slots.insert(SLOT);
    let mut elsewhere = LowerInputs::new();
    (elsewhere.xr_srgb_slots).insert(SlotRef { index: 5, ..SLOT });
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for (entry, calls) in [
            ("fpv_swz_read", 1),
            ("fpv_swz_sample", 2),
            ("fpv_swz_gather_x", 1),
        ] {
            let what = format!("{entry} on {stem}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&bc, entry, &p, inputs).unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let plain = compiled(&LowerInputs::new());
            assert_eq!(pow_calls(&plain.module.words), (0, 0), "{what}");
            let decoded = compiled(&named);
            link_and_validate(&decoded, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(pow_calls(&decoded.module.words), (calls, 1), "{what}");
            let filter = PrecisionNote::BicubicFilterArithmetic;
            assert!(!decoded.precision.contains(&filter), "{what}");
            let level = PrecisionNote::DeviceSampleLevel;
            assert!(!decoded.precision.contains(&level), "{what}");
            for m in [&plain, &decoded] {
                let note = PrecisionNote::SrgbTexelDecode;
                assert!(m.precision.contains(&note), "{what}: {:?}", m.precision);
            }
            let unbound = compiled(&elsewhere);
            assert_eq!(plain.module.words, unbound.module.words, "{what}");
            ran += 1;
        }
    }
    assert!(ran > 0);
}

/// `hnq_half_layer_composite`, one implicit-level sample of each of six texture slots through a
/// runtime sampler, lowered for `BGR10_XR_sRGB` at its first `n` slots on every committed profile:
/// up to `xr_srgb::MOST_SITES` samples each filters decoded texels, by the one routine they share,
/// and the function records its notes; past it none does, the notes go, and each sample takes the
/// device's filter of the codes through the transfer.
#[test]
fn a_function_past_the_cap_keeps_the_devices_filter_at_every_sample() {
    use crate::lower::sampler::xr_srgb::MOST_SITES;
    let entry = "hnq_half_layer_composite";
    let Some(bc) = fixture(entry) else {
        return;
    };
    for (stem, p) in committed_profiles().expect("profiles") {
        for n in 1..=6 {
            let what = format!("{n} slots on {stem}");
            let mut inputs = LowerInputs::new();
            for index in 0..n {
                inputs.xr_srgb_slots.insert(SlotRef {
                    stage: Stage::Fragment,
                    index,
                    ..SLOT
                });
            }
            let a = compile_with(&bc, entry, &p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
            let filters = n <= MOST_SITES;
            let level = PrecisionNote::DeviceSampleLevel;
            assert_eq!(a.precision.contains(&level), filters, "{what}");
            assert!(
                a.precision.contains(&PrecisionNote::SrgbTexelDecode),
                "{what}"
            );
            let calls = n as usize + usize::from(filters);
            assert_eq!(pow_calls(&a.module.words), (calls, 1), "{what}");
        }
    }
}

/// `a4_heap_sample`, which samples an argument buffer's `float` texture, lowered under
/// `LoweringInputs::xr_srgb_handles` validates and takes each sample through the transfer, alone
/// and with `LoweringInputs::chroma_handles` and `LoweringInputs::two_plane_handles`, on every
/// committed profile that compiles it, those with room for the second-plane array alone under the
/// last; lowered under any of those two without it, it holds none;
/// `fpv_swz_read`, which reaches no texture through a handle, lowers under it to the module it
/// lowers to without it, word for word.
#[test]
fn xr_srgb_handles_decode_only_a_function_that_reaches_textures_through_handles() {
    let (Some(heap), Some(slots)) = (fixture("a4_heap_sample"), fixture("fpv_swizzled_reads"))
    else {
        return;
    };
    let mut ran = [0; 4];
    for (stem, p) in committed_profiles().expect("profiles") {
        for (bits, ran) in ran.iter_mut().enumerate() {
            let mut without = LowerInputs::new();
            without.chroma_handles = bits & 1 != 0;
            without.two_plane_handles = bits & 2 != 0;
            let mut with = without.clone();
            with.xr_srgb_handles = true;
            let what = format!("a4_heap_sample on {stem}, combination {bits}");
            if let Ok(plain) = compile_with(&heap, "a4_heap_sample", &p, &without) {
                assert!(plain.interface.handle_float_images, "{what}");
                assert_eq!(pow_calls(&plain.module.words), (0, 0), "{what}");
                let decoded = compile_with(&heap, "a4_heap_sample", &p, &with)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let (calls, pows) = pow_calls(&decoded.module.words);
                assert!(calls > 0 && pows == 1, "{what}: ({calls}, {pows})");
                if !with.two_plane_handles || p.second_planes() {
                    link_and_validate(&decoded, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                    *ran += 1;
                }
            }
            let what = format!("fpv_swz_read on {stem}, combination {bits}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&slots, "fpv_swz_read", &p, inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let (plain, under) = (compiled(&without), compiled(&with));
            assert_eq!(plain.module.words, under.module.words, "{what}");
        }
    }
    assert!(ran.iter().all(|&n| n > 0), "{ran:?}");
}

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
/// takes each code through the one transfer routine. The sample filters four decoded taps
/// where a single-level linear footprint applies and keeps the device sample elsewhere. Lowered
/// without it the module holds neither, and one lowered with a slot the kernel does not declare is
/// that module, word for word. Both record `PrecisionNote::SrgbTexelDecode`, whose class covers
/// the transfer.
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
        for entry in ["fpv_swz_read", "fpv_swz_sample", "fpv_swz_gather_x"] {
            let what = format!("{entry} on {stem}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&bc, entry, &p, inputs).unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let plain = compiled(&LowerInputs::new());
            assert_eq!(pow_calls(&plain.module.words), (0, 0), "{what}");
            let decoded = compiled(&named);
            link_and_validate(&decoded, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let sample = entry == "fpv_swz_sample";
            let calls = if sample { 5 } else { 1 };
            assert_eq!(pow_calls(&decoded.module.words), (calls, 1), "{what}");
            assert_eq!(
                decoded
                    .precision
                    .contains(&PrecisionNote::BicubicFilterArithmetic),
                sample,
                "{what}: {:?}",
                decoded.precision
            );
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

/// Forty sample sites per slot share one four-fetch body per binding and
/// the same signed transfer. Count the static instructions in the module.
#[test]
fn repeated_xr_samples_share_the_filter_for_each_binding() {
    use super::engine_handles::count;
    const OP_IMAGE_FETCH: u16 = 95;
    let entry = "grd_half_many_samples";
    let Some(bc) = fixture(entry) else {
        return;
    };
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for indices in [3..4, 0..8] {
            let mut inputs = LowerInputs::new();
            let slots = indices.len();
            for index in indices {
                inputs.xr_srgb_slots.insert(SlotRef {
                    stage: Stage::Fragment,
                    class: SlotClass::Texture,
                    index,
                });
            }
            let what = format!("{entry} on {stem}, {slots} slots");
            let compiled =
                compile_with(&bc, entry, &p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(count(&compiled, OP_IMAGE_FETCH), 4 * slots, "{what}");
            assert_eq!(pow_calls(&compiled.module.words), (5 * slots, 1), "{what}");
            ran += 1;
        }
    }
    assert!(ran > 0);
}

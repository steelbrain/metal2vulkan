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

/// A module's counts: words, instructions, texel fetches (`OpImageFetch`), samples
/// (`OpImageSample*`), selection merges, loop merges and integer remainders (`OpUMod`, `OpSRem`,
/// `OpSMod`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Sizes {
    words: usize,
    instructions: usize,
    fetches: usize,
    samples: usize,
    selections: usize,
    loops: usize,
    remainders: usize,
}

fn sizes(words: &[u32]) -> Sizes {
    let mut n = Sizes {
        words: words.len(),
        ..Sizes::default()
    };
    let mut at = 5;
    while at < words.len() {
        match words[at] & 0xffff {
            95 => n.fetches += 1,
            87..=94 => n.samples += 1,
            137..=139 => n.remainders += 1,
            247 => n.selections += 1,
            246 => n.loops += 1,
            _ => {}
        }
        n.instructions += 1;
        at += ((words[at] >> 16) as usize).max(1);
    }
    n
}

/// What a 4:2:2 decode adds at each site (`lower::sampler::chroma`, `lower::texture::chroma`),
/// over the module lowered without it, on every committed profile: a sample through a runtime
/// sampler 16 fetches (its linear body's 12, two rows of six shared fetches, and its nearest
/// body's 4) and one selection, the branch on its word; a gather 12 fetches; a read 4; a sample
/// through a constexpr sampler its own filter's body alone, 12 fetches magnifying linearly and 4
/// magnifying nearest, with no selection; and at no site an integer remainder, the taps clamping
/// to the edge whatever the sampler states. A kernel sampling its 4:2:2 slot through eight
/// constexpr samplers (`msf_lvl2d`, five magnifying linearly) fetches at most 72 texels. The
/// sizes of every row, and of `grd_half_many_samples`' 40 samples of fragment texture 3, are
/// printed.
#[test]
fn a_four_two_two_decode_fetches_each_footprint_row_once() {
    let (Some(slots), Some(levels), Some(mips), Some(many)) = (
        fixture("fpv_swizzled_reads"),
        fixture("device_level"),
        fixture("msf_mip_levels"),
        fixture("grd_half_many_samples"),
    ) else {
        return;
    };
    let slot = |stage, index| {
        let mut inputs = LowerInputs::new();
        inputs.chroma_pairs.insert(SlotRef {
            stage,
            class: SlotClass::Texture,
            index,
        });
        inputs
    };
    let kernel = slot(Stage::Kernel, 0);
    let fragment = slot(Stage::Fragment, 0);
    let third = slot(Stage::Fragment, 3);
    // Each site's added fetches and selections, where one site decodes.
    let rows: [(&[u8], &str, &LowerInputs, Option<(usize, usize)>); 8] = [
        (&slots, "fpv_swz_read", &kernel, Some((4, 0))),
        (&slots, "fpv_swz_sample", &kernel, Some((16, 1))),
        (&slots, "fpv_swz_gather_x", &kernel, Some((12, 0))),
        (&levels, "dl_runtime", &fragment, Some((16, 1))),
        (&levels, "dl_linear_mips", &fragment, Some((12, 0))),
        (&levels, "dl_nearest_base", &fragment, Some((4, 0))),
        (&mips, "msf_lvl2d", &kernel, None),
        (&many, "grd_half_many_samples", &third, None),
    ];
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for (bc, entry, inputs, site) in rows {
            let what = format!("{entry} on {stem}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(bc, entry, &p, inputs).unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let plain = sizes(&compiled(&LowerInputs::new()).module.words);
            let decoded = sizes(&compiled(inputs).module.words);
            println!("{what}: plain {plain:?}; decoded {decoded:?}");
            assert_eq!(plain.remainders, decoded.remainders, "{what}");
            match (site, entry) {
                (Some((fetches, selections)), _) => {
                    assert_eq!(decoded.fetches - plain.fetches, fetches, "{what}");
                    assert_eq!(decoded.selections - plain.selections, selections, "{what}");
                }
                (None, "msf_lvl2d") => assert!(decoded.fetches <= 72, "{what}"),
                (None, _) => {}
            }
            ran += 1;
        }
    }
    assert!(ran > 0);
}

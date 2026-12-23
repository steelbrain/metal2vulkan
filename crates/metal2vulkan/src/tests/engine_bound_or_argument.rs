//! A bound texture or sampler beside an argument buffer's, as run-time data says.
//!
//! The owned fixture `engine/argument_buffer_or_bound` picks between a slot's texture or sampler,
//! or a sampler its source states, and the one an argument buffer holds, by a `select` and by a
//! `phi`. The value is a heap handle: the slot's resource ID is pushed and its handle made of that
//! as the loaded one is made of its member's (`lower::access::handle::plan_sides`). Each kernel
//! compiles and validates on every committed profile, reads or writes the picked texture once,
//! declares no image for the slot, and states the slot in its interface. A stated sampler with a
//! level bias of its own, which no resource ID carries, is refused as `StaticAndHeap`, and so is a
//! written slot that holds its texture through its storage alias, which none reaches.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly. No GPU is used.

use crate::metal::format::{storage_image_choice, ExtendedRange};
use crate::metal::PixelFormat;
use crate::pipeline::sym::{PushField, ResourceKind, SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{
    compile, compile_kept, compile_with, engine_dir, link_and_validate, llvm_assemble,
    AssembleError,
};
use crate::pipeline::LoweringInputs;
use crate::spirv::testing::committed_profiles;

use super::engine_handles::uses;

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("argument_buffer_or_bound.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    }
}

/// Each kernel, the texture and sampler slots its interface states, the samplers its source states
/// that it picks among, and whether its use of the pick is a sample, a write or a read.
#[test]
fn a_bound_handle_or_an_argument_buffers_is_one_heap_handle() {
    let Some(bc) = fixture() else { return };
    let cases: [(&str, &[u32], &[u32], usize, &[&str]); 7] = [
        ("aob_texture", &[0], &[], 0, &["texture.read.heap"]),
        ("aob_two_textures", &[0, 1], &[], 0, &["texture.read.heap"]),
        ("aob_carried_texture", &[0], &[], 0, &["texture.read.heap"]),
        ("aob_written_texture", &[0], &[], 0, &["texture.write.heap"]),
        ("aob_sampler", &[0], &[0], 0, &[]),
        ("aob_constexpr_sampler", &[], &[], 1, &[]),
        ("aob_carried_sampler", &[0], &[], 1, &[]),
    ];
    let mut wrong = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        for (entry, textures, samplers, stated, once) in cases {
            let what = format!("{stem}: {entry}");
            let (a, plan, _) = match compile_kept(&bc, entry, &p) {
                Ok(r) => r,
                Err(e) => {
                    wrong.push(format!("{what}: {e}"));
                    continue;
                }
            };
            if let Err(e) = link_and_validate(&a, &p) {
                wrong.push(format!("{what}: L3: {e}"));
                continue;
            }
            let slots = |class: SlotClass| -> Vec<u32> {
                (a.interface.slots.keys())
                    .filter(|s| s.class == class)
                    .map(|s| s.index)
                    .collect()
            };
            assert_eq!(slots(SlotClass::Texture), textures, "{what}");
            assert_eq!(slots(SlotClass::Sampler), samplers, "{what}");
            let pushed = |f: fn(&PushField) -> bool| {
                (plan.push.fields.iter()).filter(|p| f(&p.field)).count()
            };
            assert_eq!(
                pushed(
                    |f| matches!(f, PushField::SlotGuestBase(s) if s.class != SlotClass::Buffer)
                ),
                textures.len() + samplers.len(),
                "{what}"
            );
            assert_eq!(
                pushed(|f| matches!(f, PushField::ConstexprSampler(_))),
                stated,
                "{what}"
            );
            for name in once {
                let n: u32 = (a.strategies.entries.iter())
                    .filter(|(k, _)| k.starts_with(name))
                    .map(|(_, u)| u.uses)
                    .sum();
                assert_eq!(n, 1, "{what} {name}: {:?}", a.strategies.entries);
            }
            // Every texture and sampler is an element of set 1's arrays.
            assert!(
                (a.interface.descriptors.iter())
                    .all(|d| matches!(d.slot.kind, ResourceKind::Heap(_) | ResourceKind::Buffer)),
                "{what}: {:?}",
                a.interface.descriptors
            );
            assert_eq!(uses(&a, "texture.read"), 0, "{what}");
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A sampler the source states with a level bias has no resource ID: its pick beside an argument
/// buffer's sampler is refused, and names why.
#[test]
fn a_stated_level_bias_beside_an_argument_buffers_sampler_is_refused() {
    let Some(bc) = fixture() else { return };
    for (stem, p) in committed_profiles().expect("profiles") {
        let Err(e) = compile(&bc, "aob_biased_sampler", &p) else {
            panic!("{stem}: compiled");
        };
        assert!(e.to_string().contains("StaticAndHeap"), "{stem}: {e}");
    }
}

/// With its slot's texture held through its storage alias, whose views the slot's resource ID does
/// not reach, a chosen write is refused and names why: an 8-bit sRGB texture's through its UNORM
/// twin, a `BGR10_XR` one's codes. A padded plane's codes lie at its resource ID, so the function
/// lowered for them compiles, and is refused where it is not.
#[test]
fn a_chosen_write_of_a_slot_held_through_its_alias_is_refused() {
    let Some(bc) = fixture() else { return };
    let slot = SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Texture,
        index: 0,
    };
    let compiled = |p: &_, inputs: &LoweringInputs, what: &str| match compile_with(
        &bc,
        "aob_written_texture",
        p,
        inputs,
    ) {
        Ok(a) => {
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            true
        }
        Err(e) => {
            assert!(e.to_string().contains("StaticAndHeap"), "{what}: {e}");
            false
        }
    };
    for (stem, p) in committed_profiles().expect("profiles") {
        for (format, taken) in [
            (PixelFormat::RGBA8Unorm, true),
            (PixelFormat::RGBA8UnormSRGB, false),
        ] {
            let choice = storage_image_choice(format, &p).expect("a storage choice");
            let mut inputs = LoweringInputs::new();
            inputs.storage_images.insert(slot, choice);
            let what = format!("{stem}: {format:?}");
            assert_eq!(compiled(&p, &inputs, &what), taken, "{what}");
        }
        for (format, padded, taken) in [
            (PixelFormat::BGR10XR, false, false),
            (PixelFormat::R10UnormX6, false, false),
            (PixelFormat::R10UnormX6, true, true),
        ] {
            let form = (ExtendedRange::of_codes(format).or_else(|| ExtendedRange::of(format)))
                .expect("a format held as codes");
            let mut inputs = LoweringInputs::new();
            inputs.extended_range.insert(slot, form);
            inputs.padded_handles = padded;
            let what = format!("{stem}: {format:?}, lowered for padded planes {padded}");
            assert_eq!(compiled(&p, &inputs, &what), taken, "{what}");
        }
    }
}

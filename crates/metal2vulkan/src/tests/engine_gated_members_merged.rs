//! Members of an argument buffer a function constant removes, merged with present ones.
//!
//! The owned fixture `engine/gmm_gated_members_merged` gates its argument buffer `scene` on the
//! boolean constant `has_scene` and merges its members, under the run-time word `mode`, with those
//! of the present argument buffer `fallback`, with each other, and with a texture argument. With
//! `has_scene` false `scene` is the null reference, a load through which reads zero, so each member
//! loaded through it is null (`memory::provenance`). The frontend spells the merges as:
//!
//! - `gmm_pointers`: a select of the two argument buffers' addresses, the nested address loaded
//!   through it; each way's nested address loaded in its own block and merged by a phi (the null
//!   one meets one loaded from `fallback`, a device address); and compares of them;
//! - `gmm_textures`: each ternary as the integer round trip, an `i64` load through a select of the
//!   members' addresses and an `inttoptr`: across the two argument buffers, within `scene`, and
//!   with the texture argument `plain` (whose select takes the round trip of `scene`'s member);
//! - `gmm_samplers`: a select of the two sampler members' addresses, the sampler loaded through it.
//!
//! Each kernel compiles and validates on every committed profile with `has_scene` false and true,
//! and `gmm_pointers` computes, on the CPU interpreter, what a null `scene` gives.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly. No GPU is used.

use std::collections::BTreeMap;

use crate::budget::SPIRV_WORDS;
use crate::library::{FunctionConstantValue, FunctionConstantValues};
use crate::metal::DataType;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    engine_dir, link_and_validate, llvm_assemble, meter, profile, typed_module_specialized,
    AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources};
use crate::spirv::testing::committed_profiles;

const STEM: &str = "gmm_gated_members_merged";

fn assemble() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{STEM}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {STEM}.ll: {why}"),
    }
}

/// `has_scene` (constant 0) set to `on`.
fn constants(on: bool) -> FunctionConstantValues {
    FunctionConstantValues::defaults().with_index(
        0,
        FunctionConstantValue::new(DataType::Bool, [u8::from(on)]),
    )
}

/// Every kernel compiles and validates on every committed profile, with `has_scene` false and
/// true. Each outcome is printed before any is judged, so one run names every refusal.
#[test]
fn gated_off_members_merged_with_present_ones_compile_on_every_profile() {
    let Some(bc) = assemble() else {
        return;
    };
    let mut failed = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        for kernel in ["gmm_pointers", "gmm_textures", "gmm_samplers"] {
            for on in [false, true] {
                let outcome = compile_bitcode(
                    &bc,
                    EntryRef::Name(kernel),
                    &constants(on),
                    &p,
                    &LoweringInputs::new(),
                    &mut meter(),
                    SPIRV_WORDS,
                )
                .map_err(|e| e.to_string())
                .and_then(|a| link_and_validate(&a, &p).map(|_| ()));
                let line = format!("{stem}: {kernel}, has_scene {on}: {outcome:?}");
                eprintln!("{line}");
                if outcome.is_err() {
                    failed.push(line);
                }
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The address `bind` gives the `Detail` that `fallback`'s nested member points at: outside
/// every slot's (`identity_harness::buffer_address`).
const DETAIL: u64 = 0x3_0000_0000;

/// `out` (five `float4`s, each 9 to start) after one thread ran `gmm_pointers` with `has_scene`
/// false and `mode`, `fallback`'s nested address pointing at a `Detail` whose tint is
/// `(1, 2, 3, 4)`, on the CPU interpreter in both scheduling orders.
fn run_pointers(mode: u32) -> Vec<[f32; 4]> {
    let bc = assemble().expect("llvm-as");
    let p = profile("gate-lavapipe").expect("profile");
    let (plan, m) = typed_module_specialized(&bc, "gmm_pointers", &p, &constants(false))
        .unwrap_or_else(|e| panic!("has_scene false: {e}"));
    let slot = |index| {
        Some(ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        })
    };
    // `Scene`: three 8-byte resource IDs (nil), then the nested address.
    let mut fallback = vec![0u8; 32];
    fallback[24..].copy_from_slice(&DETAIL.to_le_bytes());
    let tint: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let res = Resources {
        buffers: vec![
            Buffer {
                slot: slot(0),
                address: None,
                bytes: mode.to_le_bytes().to_vec(),
            },
            Buffer {
                slot: slot(2),
                address: None,
                bytes: fallback,
            },
            Buffer {
                slot: slot(3),
                address: None,
                bytes: [9.0f32; 20].iter().flat_map(|f| f.to_le_bytes()).collect(),
            },
            Buffer {
                slot: None,
                address: Some(DETAIL),
                bytes: tint,
            },
        ],
        push: vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
        spec: crate::pipeline::threadgroup_constants([1, 1, 1])
            .into_iter()
            .collect(),
    };
    let res = super::identity_harness::bind_plan(&plan, res, &BTreeMap::new());
    let res = super::identity_harness::with_zero(&plan, res);
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            order,
            ..Config::default()
        };
        let out = run(&m, &cfg, res.clone()).unwrap_or_else(|e| panic!("{order:?}: {e:?}"));
        outs.push(out.buffers[2].clone());
    }
    assert_eq!(outs[0], outs[1], "scheduling orders disagree");
    outs[0]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|v| {
            let lane = |i: usize| f32::from_le_bytes([v[i], v[i + 1], v[i + 2], v[i + 3]]);
            [lane(0), lane(4), lane(8), lane(12)]
        })
        .collect()
}

/// With `has_scene` false, `scene`'s nested address is null wherever the select or the phi takes
/// it: it equals `fallback`'s nowhere, and nothing is read through it (5), while `fallback`'s is
/// read (its tint). `out[0]` says whether `picked`, `joined` and `scene`'s address equal
/// `fallback`'s; `out[3]` and `out[4]` which way the phi's branch went.
#[test]
fn a_gated_off_nested_address_is_null_through_a_select_and_a_phi() {
    if assemble().is_none() {
        return;
    }
    let (nine, tint, none) = ([9.0; 4], [1.0, 2.0, 3.0, 4.0], [5.0; 4]);
    let (then, other) = ([1.0; 4], [2.0; 4]);
    assert_eq!(
        run_pointers(0),
        vec![[1.0, 1.0, 0.0, 0.0], tint, tint, nine, other]
    );
    assert_eq!(
        run_pointers(1),
        vec![[0.0, 1.0, 0.0, 0.0], none, tint, nine, other]
    );
    assert_eq!(
        run_pointers(2),
        vec![[1.0, 0.0, 0.0, 0.0], tint, none, then, nine]
    );
    assert_eq!(
        run_pointers(3),
        vec![[0.0, 0.0, 0.0, 0.0], none, none, then, nine]
    );
}

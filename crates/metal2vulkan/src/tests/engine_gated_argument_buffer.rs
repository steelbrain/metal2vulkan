//! An argument buffer a function constant removes, read under a run-time branch.
//!
//! The owned fixture `engine/gab_gated_argument_buffer` gates its argument buffer `scene` on the
//! boolean constant `has_scene` and reads it where the run-time word `mode` asks: its texture
//! member (`is_null_texture`, and a sample through its sampler member), the address of its nested
//! argument buffer, and, through that address where it is not null, the nested buffer's texture.
//! With `has_scene` false the argument is not declared (MSL 5.8.1.2), and specialization reads it
//! as the null reference (`canon::interface`), a load through which reads zero. So a pointer loaded
//! through it is the null pointer, and a texture or sampler loaded through it, or through that
//! pointer, is the null handle: `is_null_texture` is true and a sample is zero. With `has_scene`
//! true, a `scene` whose nested address is null skips the nested read, as the gated-off one does.
//! The null forms read no memory, which the lowering plan's census shows.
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

const STEM: &str = "gab_gated_argument_buffer";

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

/// The kernel compiles and validates on every committed profile with `has_scene` false, where the
/// argument buffer is the null reference, and with it true.
#[test]
fn a_gated_off_argument_buffer_compiles_on_every_profile() {
    let Some(bc) = assemble() else {
        return;
    };
    for (stem, p) in committed_profiles().expect("profiles") {
        for on in [false, true] {
            let a = compile_bitcode(
                &bc,
                EntryRef::Name(STEM),
                &constants(on),
                &p,
                &LoweringInputs::new(),
                &mut meter(),
                SPIRV_WORDS,
            )
            .unwrap_or_else(|e| panic!("{stem}, has_scene {on}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}, has_scene {on}: {e}"));
        }
    }
}

/// `out` (three `float4`s, each 7 to start) after one thread ran the kernel with `has_scene` `on`
/// and `mode`, on the CPU interpreter, in both scheduling orders. With `has_scene` true, `scene`
/// holds the nil resource ID in each handle member and the null nested address.
fn run_gated(on: bool, mode: u32) -> Vec<[f32; 4]> {
    let bc = assemble().expect("llvm-as");
    let p = profile("gate-lavapipe").expect("profile");
    let (plan, m) = typed_module_specialized(&bc, STEM, &p, &constants(on))
        .unwrap_or_else(|e| panic!("has_scene {on}: {e}"));
    let slot = |index| {
        Some(ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        })
    };
    let mut buffers = vec![Buffer {
        slot: slot(0),
        address: None,
        bytes: mode.to_le_bytes().to_vec(),
    }];
    if on {
        // `Scene`: the texture's and the sampler's resource IDs, then the nested address.
        buffers.push(Buffer {
            slot: slot(1),
            address: None,
            bytes: vec![0; 24],
        });
    }
    let out_index = buffers.len();
    buffers.push(Buffer {
        slot: slot(2),
        address: None,
        bytes: vec![0; 48],
    });
    let res = Resources {
        buffers,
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
        outs.push(out.buffers[out_index].clone());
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

/// With `has_scene` false, the texture member is the null texture and the nested address is
/// null (`out[0]` is `(1, 1, 0, 0)`), a sample of the texture member through the sampler member is
/// zero (`out[1]`), and the nested buffer's sample does not run (`out[2]` keeps 7, with `mode` 2
/// alone too). With `mode` 0 no read runs.
#[test]
fn a_gated_off_argument_buffer_holds_null_handles() {
    if assemble().is_none() {
        return;
    }
    let seven = [7.0; 4];
    assert_eq!(run_gated(false, 0), vec![seven; 3]);
    assert_eq!(run_gated(false, 2), vec![seven; 3]);
    assert_eq!(
        run_gated(false, 3),
        vec![[1.0, 1.0, 0.0, 0.0], [0.0; 4], seven],
    );
}

/// With `has_scene` true and `scene` holding the null nested address, the nested address loaded
/// from `scene` is null, so the nested buffer's sample does not run (`mode` 2: `out` keeps 7), as
/// with `has_scene` false; with `mode` 0 no read runs. Modes 1 and 3 sample the texture member,
/// which the CPU interpreter does not model, and are not run here.
#[test]
fn a_present_argument_buffers_null_nested_address_skips_the_nested_read() {
    if assemble().is_none() {
        return;
    }
    let seven = [7.0; 4];
    assert_eq!(run_gated(true, 0), vec![seven; 3]);
    assert_eq!(run_gated(true, 2), vec![seven; 3]);
}

/// The lowering plan's census of the kernel with `has_scene` `on`, for `gate-lavapipe`.
fn census(bc: &[u8], on: bool) -> BTreeMap<String, (u32, u64)> {
    let p = profile("gate-lavapipe").expect("profile");
    let (plan, _) = typed_module_specialized(bc, STEM, &p, &constants(on))
        .unwrap_or_else(|e| panic!("has_scene {on}: {e}"));
    plan.census()
}

/// With `has_scene` false, the texture and sampler members and the nested address loaded through
/// `scene`, and the nested buffer's texture loaded through that address, take the null forms, which
/// read no memory: the plan holds `access.handle.null_load` and `access.pointer_null_load` and no
/// resource-ID lookup. With `has_scene` true the same loads read `scene` and the nested buffer:
/// lookups, and no null form.
#[test]
fn a_gated_off_argument_buffers_loads_read_no_memory() {
    let Some(bc) = assemble() else {
        return;
    };
    let lookup = |k: &String| {
        k.starts_with("access.handle.lookup") || k.starts_with("access.handle.sampler_lookup")
    };
    let off = census(&bc, false);
    assert!(off.contains_key("access.handle.null_load"), "{off:?}");
    assert!(off.contains_key("access.pointer_null_load"), "{off:?}");
    assert!(!off.keys().any(lookup), "{off:?}");
    let on = census(&bc, true);
    assert!(on.keys().any(lookup), "{on:?}");
    assert!(!on.contains_key("access.handle.null_load"), "{on:?}");
    assert!(!on.contains_key("access.pointer_null_load"), "{on:?}");
}

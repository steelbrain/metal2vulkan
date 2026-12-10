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
//! true, a `scene` of nil members and the null nested address reads the same.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly. No GPU is used.

use std::collections::BTreeMap;

use crate::budget::SPIRV_WORDS;
use crate::library::{FunctionConstantValue, FunctionConstantValues};
use crate::metal::DataType;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::sym::{
    HandleClass, ImageAccess, ImageDim, ImageHandleClass, ResourceKind, ResourceSlot, SampledType,
    Stage, StorageFormatClass,
};
use crate::pipeline::testing::{
    engine_dir, link_and_validate, llvm_assemble, meter, profile, typed_module_specialized,
    AssembleError,
};
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Order, Resources};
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

/// Element 0 of the heap's sampled float 2D array, which the nil resource ID names: the runtime
/// writes a null descriptor there (docs/RESOURCE-ID.md), which samples zero; a zero texel stands
/// in for it.
fn null_element() -> Image {
    let class = ImageHandleClass {
        dim: ImageDim::D2,
        arrayed: false,
        multisampled: false,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access: ImageAccess::Sampled,
        format: StorageFormatClass::NotStorage,
    };
    let slot = ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Heap(HandleClass::Image(class)),
        index: 0,
    };
    Image::new(slot, [1, 1, 1], 1, 1, 1)
}

/// `out` (three `float4`s, each 7 to start) after one thread ran the kernel with `has_scene` `on`
/// and `mode`, on the CPU interpreter, in both scheduling orders. With `has_scene` true, `scene`
/// holds the nil resource ID in each handle member and the null nested address, and the heap's
/// [`null_element`] is bound.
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
        let images = if on { vec![null_element()] } else { Vec::new() };
        let (out, _) = run_with_images(&m, &cfg, res.clone(), images)
            .unwrap_or_else(|e| panic!("{order:?}: {e:?}"));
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
/// zero (`out[1]`), and the nested buffer's sample does not run (`out[2]` keeps 7). With `mode` 0
/// no read runs.
#[test]
fn a_gated_off_argument_buffer_holds_null_handles() {
    if assemble().is_none() {
        return;
    }
    let seven = [7.0; 4];
    assert_eq!(run_gated(false, 0), vec![seven; 3]);
    assert_eq!(
        run_gated(false, 3),
        vec![[1.0, 1.0, 0.0, 0.0], [0.0; 4], seven],
    );
}

/// With `has_scene` true and `scene` holding the nil resource ID in its texture and sampler
/// members and the null nested address, each mode gives what the gated-off argument buffer gives:
/// the texture member is the null texture and the nested address null (`out[0]`), a sample of the
/// texture member is zero (`out[1]`), and the nested buffer's sample does not run (`out[2]`).
#[test]
fn a_present_argument_buffer_of_nil_members_reads_as_the_gated_off_one() {
    if assemble().is_none() {
        return;
    }
    let seven = [7.0; 4];
    let read = vec![[1.0, 1.0, 0.0, 0.0], [0.0; 4], seven];
    for (mode, expected) in [
        (0, vec![seven; 3]),
        (1, read.clone()),
        (2, vec![seven; 3]),
        (3, read),
    ] {
        assert_eq!(run_gated(true, mode), expected, "mode {mode}");
    }
}

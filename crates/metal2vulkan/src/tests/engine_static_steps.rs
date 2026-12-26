//! Program-scope constants a loop, a branch or a switch works out of a function constant, in a library
//! built without optimization (fixture `shader_programs/constants_by_steps`), whose functions keep
//! every variable in thread memory. The kernels run on the CPU interpreter.

use crate::error::{Error, Feature};
use crate::library::{FunctionConstantValue, FunctionConstantValues};
use crate::metal::DataType;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{compile_kept_specialized, fixtures_dir, llvm_assemble, profile};
use crate::spirv::interp::{run, Buffer, Config, Resources};

/// Each kernel's first word, of the function constant, as C++ works the source out.
fn answers(x: i32) -> [(&'static str, u32); 5] {
    let counted = (0..x).fold(1i32, |sum, i| sum.wrapping_mul(3).wrapping_add(i));
    let stepped = (0..12).fold(0i32, |sum, i| sum.wrapping_mul(5).wrapping_add(i ^ x));
    let branched = if x > 2 { x * 7 + 1 } else { x + 1 };
    let switched = match x {
        0 => 11,
        3 => 13,
        _ => x * 2,
    };
    [
        ("by_counted", counted as u32),
        ("by_stepped", stepped as u32),
        ("by_branched", branched as u32),
        ("by_switched", switched as u32),
        ("by_none", x as u32),
    ]
}

/// A single scalar a function keeps in memory is followed through the blocks of a loop that ran
/// before, so the constants have their values, and a kernel that reads none of them is as it was.
#[test]
fn a_constant_a_loop_works_out_in_memory_has_its_value() {
    let stem = "shader_programs/constants_by_steps.ll";
    let bitcode = llvm_assemble(&fixtures_dir().join(stem));
    let profile = profile("lavapipe").expect("profile");
    let mut wrong = Vec::new();
    for x in [0i32, 1, 3, 9] {
        let value = FunctionConstantValue::new(DataType::Int, x.to_le_bytes().to_vec());
        let constants = FunctionConstantValues::defaults().with_index(0, value);
        for (entry, want) in answers(x) {
            let module = match compile_kept_specialized(&bitcode, entry, &profile, &constants) {
                Ok((_, _, module)) => module,
                Err(e) => {
                    wrong.push(format!("{entry} of {x}: {e}"));
                    continue;
                }
            };
            let out = Buffer {
                slot: Some(ResourceSlot {
                    stage: Stage::Kernel,
                    kind: ResourceKind::Buffer,
                    index: 0,
                }),
                address: None,
                bytes: vec![0; 4],
            };
            let res = Resources {
                buffers: vec![out],
                push: vec![0; 128],
                spec: Default::default(),
            };
            let res = super::identity_harness::bind(&module, res, &Default::default());
            let cfg = Config {
                workgroups: [1, 1, 1],
                ..Config::default()
            };
            let got = run(&module, &cfg, res).map(|out| out.buffers[0].clone());
            if got.as_deref().ok() != Some(&want.to_le_bytes()[..]) {
                wrong.push(format!("{entry} of {x}: {got:x?}, want {want:x}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A table and a vector a loop fills are not followed: no pipeline is made of a function that reads
/// one, as Metal makes none.
#[test]
fn a_table_or_a_vector_a_loop_fills_in_memory_is_refused() {
    let bitcode = llvm_assemble(&fixtures_dir().join("shader_programs/constants_by_steps.ll"));
    let profile = profile("lavapipe").expect("profile");
    let value = FunctionConstantValue::new(DataType::Int, 3i32.to_le_bytes().to_vec());
    let constants = FunctionConstantValues::defaults().with_index(0, value);
    for entry in ["by_table", "by_vector"] {
        match compile_kept_specialized(&bitcode, entry, &profile, &constants) {
            Err(Error::Unsupported(u)) => assert_eq!(u.feature, Feature::StaticInitializer),
            Err(e) => panic!("{entry}: {e}"),
            Ok(_) => panic!("{entry} is made"),
        }
    }
}

//! A fragment input whose only interpolation keys are `air.center` and `air.flat`, in either
//! order, reads as flat, as Metal reads it (the conformance probe `flat_center_keys.m`).
//!
//! The owned fixture `fragment_center_flat` states the pair on a `uint` and, in the other order,
//! on a `float`: an integer input is flat whatever its keys say, so the float one is what tells
//! flat from smooth. `llvm-as` assembles the fixture; a missing tool skips visibly.

use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};

/// On `nvidia-rtx50-linux`, the fragment function compiles, links and validates, and its float
/// input is `Flat`-decorated, as its integer input is. The expectations row holds the other
/// profiles.
#[test]
fn a_centre_key_beside_flat_compiles() {
    let path = fixtures_dir().join("fragment_center_flat.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "center_flat", &p).unwrap_or_else(|e| panic!("{e}"));
    let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
    // The ids of the 32-bit float scalar type, of Input pointers to it, of Input variables of
    // those pointers, and of Flat-decorated ids.
    use crate::spv::{Decoration, Op};
    const INPUT: u32 = 1;
    let (mut floats, mut pointers, mut vars, mut flat) = (vec![], vec![], vec![], vec![]);
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        assert!(count > 0, "a zero-length instruction");
        let ops = &words[at + 1..at + count];
        match words[at] & 0xffff {
            op if op == Op::TypeFloat as u32 && ops.get(1) == Some(&32) => floats.push(ops[0]),
            op if op == Op::TypePointer as u32
                && ops.get(1) == Some(&INPUT)
                && floats.contains(&ops[2]) =>
            {
                pointers.push(ops[0])
            }
            op if op == Op::Variable as u32 && pointers.contains(&ops[0]) => vars.push(ops[1]),
            op if op == Op::Decorate as u32 && ops.get(1) == Some(&(Decoration::Flat as u32)) => {
                flat.push(ops[0])
            }
            _ => {}
        }
        at += count;
    }
    assert_eq!(vars.len(), 1, "one float input");
    assert!(flat.contains(&vars[0]), "the float input is Flat: {flat:?}");
    assert_eq!(flat.len(), 2, "both inputs are Flat");
}

/// The fragment function `integer_input` reading one `uint` input under the interpolation keys
/// `keys`, written to colour 0's x.
fn integer_input(keys: &str) -> String {
    format!(
        r#"target triple = "air64-apple-macosx14.0.0"
define <4 x float> @integer_input(<4 x float> %position, i32 %id) {{
  %f = uitofp i32 %id to float
  %color = insertelement <4 x float> zeroinitializer, float %f, i32 0
  ret <4 x float> %color
}}
!air.fragment = !{{!0}}
!0 = !{{ptr @integer_input, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}}
!3 = !{{!4, !5}}
!4 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}}
!5 = !{{i32 1, !"air.fragment_input", !"user(id)", {keys}, !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}}
"#
    )
}

/// An integer fragment input reads flat whatever interpolation keys it states, the centre and
/// flat pair among them: under each key set a fragment input may state but an interpolant's, on
/// `nvidia-rtx50-linux`, a `uint` input is `Flat`-decorated with no other interpolation or
/// sampling decoration, and the linked module is word for word the one `air.flat` alone gives.
#[test]
fn an_integer_input_reads_flat_under_every_key_set() {
    use crate::spv::{Decoration, Op};
    const KEY_SETS: [&str; 9] = [
        r#"!"air.flat""#,
        r#"!"air.center", !"air.flat""#,
        r#"!"air.flat", !"air.center""#,
        r#"!"air.center", !"air.perspective""#,
        r#"!"air.center", !"air.no_perspective""#,
        r#"!"air.centroid", !"air.perspective""#,
        r#"!"air.centroid", !"air.no_perspective""#,
        r#"!"air.sample", !"air.perspective""#,
        r#"!"air.sample", !"air.no_perspective""#,
    ];
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let mut flat_alone: Option<Vec<u32>> = None;
    for keys in KEY_SETS {
        let bc = match metal2vulkan_devtools::llvm_assemble_text(&integer_input(keys)) {
            Ok(b) => b,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {keys}: {why}"),
        };
        let a = compile(&bc, "integer_input", &p).unwrap_or_else(|e| panic!("{keys}: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{keys}: L3: {e}"));
        // The ids of the 32-bit integer scalar types, of Input pointers to them, of Input
        // variables of those pointers, and each decoration of an id.
        const INPUT: u32 = 1;
        let (mut ints, mut pointers, mut vars, mut decorations) = (vec![], vec![], vec![], vec![]);
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            assert!(count > 0, "{keys}: a zero-length instruction");
            let ops = &words[at + 1..at + count];
            match words[at] & 0xffff {
                op if op == Op::TypeInt as u32 && ops.get(1) == Some(&32) => ints.push(ops[0]),
                op if op == Op::TypePointer as u32
                    && ops.get(1) == Some(&INPUT)
                    && ints.contains(&ops[2]) =>
                {
                    pointers.push(ops[0])
                }
                op if op == Op::Variable as u32 && pointers.contains(&ops[0]) => vars.push(ops[1]),
                op if op == Op::Decorate as u32 => decorations.push((ops[0], ops[1])),
                _ => {}
            }
            at += count;
        }
        assert_eq!(vars.len(), 1, "{keys}: one integer input");
        let of_input: Vec<u32> = (decorations.iter())
            .filter(|(id, _)| *id == vars[0])
            .map(|&(_, d)| d)
            .collect();
        assert!(
            of_input.contains(&(Decoration::Flat as u32)),
            "{keys}: the input is Flat: {of_input:?}"
        );
        for d in [
            Decoration::NoPerspective,
            Decoration::Centroid,
            Decoration::Sample,
        ] {
            assert!(
                !of_input.contains(&(d as u32)),
                "{keys}: the input carries {d:?}: {of_input:?}"
            );
        }
        match &flat_alone {
            None => flat_alone = Some(words),
            Some(want) => assert!(*want == words, "{keys}: a module other than air.flat's"),
        }
    }
}

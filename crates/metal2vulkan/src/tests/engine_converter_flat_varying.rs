//! A fragment input whose interpolation states `air.center` and `air.flat` reads as flat.
//!
//! The owned fixture `fragment_converter_flat_integer` writes the pair as Apple's Metal shader
//! converter writes it on integer varyings, on a `uint` and, in the other order, on a `float`: an
//! integer input is flat whatever its keys say, so the float one is what tells flat from smooth.
//! `llvm-as` assembles the fixture; a missing tool skips visibly.

use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};

/// On `nvidia-rtx50-linux`, the fragment function compiles, links and validates, and its float
/// input is `Flat`-decorated, as its integer input is. The expectations row holds the other
/// profiles.
#[test]
fn a_centre_key_beside_flat_compiles() {
    let path = fixtures_dir().join("fragment_converter_flat_integer.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "converter_flat_integer", &p).unwrap_or_else(|e| panic!("{e}"));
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

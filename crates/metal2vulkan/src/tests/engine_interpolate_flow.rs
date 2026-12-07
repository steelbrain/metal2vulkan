//! A fragment function that reads an interpolant inside a branch and a loop compiles on every
//! committed profile, its reads made in the function's first block.
//!
//! The owned fixture `fragment_interpolate_in_branch_and_loop` reads `interpolate_at_offset` at a
//! constant offset in a branch and `interpolate_at_sample` at sample 0 in a loop whose trip count
//! is the invocation's own, where some of the quad's invocations are elsewhere. RADV's
//! `InterpolateAtOffset` and `InterpolateAtSample` read values that are not the input's there
//! (`Feature::DivergentInterpolation`), so each read is made at the entry, where every invocation
//! of the quad runs, and the site takes its value (`lower::fragment`'s `interpolate`): the
//! module's every interpolation instruction lies in a function's first block. `llvm-as`
//! assembles the fixture; a missing tool skips visibly.
//!
//! Functions this test writes read an interpolant where some of the quad may have left: in a
//! branch on a value the function loads, in a branch the helpers skip, after a `discard_fragment`
//! that some invocations take, and at a run-time sample index in a branch. In each, every read's
//! block ends in an `OpBranch` to a block that does not use the read, so no read shares a block
//! with a conditional branch and no block that uses a read follows the read's block alone. AMD's
//! LLPC (AMDVLK 2025.Q2.1) records an interpolant read as a non-convergent call and runs
//! `InstCombine`, which sinks such a call into the one block that uses it when that block follows
//! the call's block alone, before `SimplifyCFG`, and the read's quad derivative is then taken in
//! the branch, where the quad's other invocations are not.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::Error;
use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, llvm_assemble_text, AssembleError,
};
use crate::spirv::testing::committed_profiles;
use crate::spirv_binary::{parse_bytes, Instruction, Operand};
use crate::spv::{GlslStd450Op, Op};

/// The function compiles, links and validates on every committed profile, and its two
/// interpolation instructions lie in a function's first block.
#[test]
fn an_interpolant_read_in_a_branch_and_a_loop_is_made_in_the_first_block_on_every_profile() {
    let path = fixtures_dir().join("fragment_interpolate_in_branch_and_loop.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let profiles = committed_profiles().expect("the committed profiles");
    for (stem, p) in &profiles {
        let a = compile(&bc, "interpolate_in_branch_and_loop", p)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let (first, later) = interpolations_by_block(&words);
        assert_eq!(
            (first, later),
            (2, 0),
            "{stem}: interpolations in the first block, and later"
        );
    }
    assert!(profiles.len() > 10, "{} profiles", profiles.len());
}

/// The `InterpolateAtSample` and `InterpolateAtOffset` instructions of `words` in the first block
/// of a function, and in any later block.
fn interpolations_by_block(words: &[u32]) -> (usize, usize) {
    let (mut first, mut later) = (0, 0);
    let mut labels = 0;
    let mut at = 5;
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if op == Op::Function as u32 {
            labels = 0;
        } else if op == Op::Label as u32 {
            labels += 1;
        } else if op == Op::ExtInst as u32 && count >= 5 {
            let inst = words[at + 4];
            if inst == GlslStd450Op::InterpolateAtSample as u32
                || inst == GlslStd450Op::InterpolateAtOffset as u32
            {
                match labels {
                    1 => first += 1,
                    _ => later += 1,
                }
            }
        }
        at += count.max(1);
    }
    (first, later)
}

/// A fragment function `NAME` of Metal 4.0 of one `float4` perspective interpolant `color` and one
/// `uint` constant `trips`, returning one colour, whose body and declarations are `BODY`. The
/// language version decides a discard's form (`lower::fragment`'s `discard`).
const MODULE: &str = r#"target triple = "air64-apple-macosx14.0.0"

define <4 x float> @NAME(ptr addrspace(1) %color, ptr addrspace(2) %trips) {
BODY
!air.fragment = !{!0}
!air.language_version = !{!6}
!0 = !{ptr @NAME, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!5 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"trips"}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// The odd-`trips` test the branch and discard shapes start with.
const ODD: &str = "entry:\n  %n = load i32, ptr addrspace(2) %trips, align 4\n  %odd = and i32 %n, 1\n  %is_odd = icmp ne i32 %odd, 0\n";

/// The read at the offset (0.25, 0.25), and its declaration.
const AT_OFFSET: &str = "  %v = call <4 x float> @air.interpolate_offset_perspective.v4f32(ptr addrspace(1) %color, <2 x float> <float 2.500000e-01, float 2.500000e-01>)\n";
const OFFSET_DECL: &str =
    "declare <4 x float> @air.interpolate_offset_perspective.v4f32(ptr addrspace(1), <2 x float>)\n";

/// The join after a branch to `read`: the read where taken, else zero.
const JOIN: &str = "  br label %done\n\ndone:\n  %r = phi <4 x float> [ %v, %read ], [ zeroinitializer, %entry ]\n  ret <4 x float> %r\n}\n\n";

/// Each shape's name and its function's body and declarations: a read in a branch on `trips`, in
/// a branch the helpers skip (`simd_is_helper_thread`), after a `discard_fragment` the odd values
/// take, and at the run-time sample index `trips` in a branch (read at every sample of the
/// pipeline).
fn shapes() -> [(&'static str, String); 4] {
    [
        (
            "branch",
            format!("{ODD}  br i1 %is_odd, label %read, label %done\n\nread:\n{AT_OFFSET}{JOIN}{OFFSET_DECL}"),
        ),
        (
            "helper",
            format!("entry:\n  %h = call i1 @air.simd_is_helper_thread()\n  br i1 %h, label %done, label %read\n\nread:\n{AT_OFFSET}{JOIN}{OFFSET_DECL}declare i1 @air.simd_is_helper_thread()\n"),
        ),
        (
            "discard",
            format!("{ODD}  br i1 %is_odd, label %kill, label %live\n\nkill:\n  call void @air.discard_fragment()\n  br label %live\n\nlive:\n{AT_OFFSET}  ret <4 x float> %v\n}}\n\n{OFFSET_DECL}declare void @air.discard_fragment()\n"),
        ),
        (
            "index",
            format!("{ODD}  br i1 %is_odd, label %read, label %done\n\nread:\n  %v = call <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1) %color, i32 %n)\n{JOIN}declare <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1), i32)\n"),
        ),
    ]
}

/// In each shape, on every committed profile that makes it, every read's block ends in an
/// `OpBranch` to a block that does not use the read.
#[test]
fn every_read_where_the_quad_may_have_left_ends_its_block_before_a_block_that_uses_it() {
    let profiles = committed_profiles().expect("the committed profiles");
    for (shape, body) in shapes() {
        let name = format!("reads_{shape}");
        let text = MODULE.replace("NAME", &name).replace("BODY", &body);
        let bc = match llvm_assemble_text(&text) {
            Ok(b) => b,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {shape}: {why}"),
        };
        let mut checked = 0;
        for (stem, p) in &profiles {
            let a = match compile(&bc, &name, p) {
                Ok(a) => a,
                Err(Error::Unsupported(_)) => continue,
                Err(e) => panic!("{stem} {shape}: {e}"),
            };
            let (_, words) =
                link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem} {shape}: L3: {e}"));
            let reads =
                reads_end_their_blocks(&words).unwrap_or_else(|e| panic!("{stem} {shape}: {e}"));
            assert!(reads > 0, "{stem} {shape}: no read");
            checked += 1;
        }
        assert!(checked > 10, "{shape}: {checked} profiles made it");
    }
}

/// The `InterpolateAtSample` and `InterpolateAtOffset` reads of `words`, where each read's block
/// ends in an `OpBranch` to a block that does not use the read (directly or through
/// `OpCopyObject`; a phi uses a value in the block its edge leaves), or the first read that does
/// not.
fn reads_end_their_blocks(words: &[u32]) -> Result<usize, String> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).map_err(|e| format!("parse: {e:?}"))?;
    let glsl: BTreeSet<u32> = (module.instructions.iter())
        .filter(|i| i.opcode == Op::ExtInstImport)
        .filter(|i| i.operands.first() == Some(&Operand::String("GLSL.std.450".to_string())))
        .filter_map(|i| i.result_id)
        .collect();
    let interpolations = [
        GlslStd450Op::InterpolateAtSample as u32,
        GlslStd450Op::InterpolateAtOffset as u32,
    ];
    let mut block = None;
    let mut defined_in = BTreeMap::new();
    let mut ends: BTreeMap<u32, &Instruction> = BTreeMap::new();
    let mut reads = Vec::new();
    let mut copies = Vec::new();
    let mut uses = Vec::new();
    for i in &module.instructions {
        match i.opcode {
            Op::Label => {
                block = i.result_id;
                continue;
            }
            Op::FunctionEnd => block = None,
            _ => {}
        }
        let Some(b) = block else {
            continue;
        };
        if let Some(r) = i.result_id {
            defined_in.insert(r, b);
        }
        match i.opcode {
            Op::Branch
            | Op::BranchConditional
            | Op::Switch
            | Op::Return
            | Op::ReturnValue
            | Op::Kill
            | Op::TerminateInvocation
            | Op::Unreachable => {
                ends.insert(b, i);
            }
            Op::ExtInst => {
                if let [Operand::IdRef(set), Operand::LiteralExtInstInteger(n), ..] =
                    &i.operands[..]
                {
                    if glsl.contains(set) && interpolations.contains(n) {
                        reads.extend(i.result_id);
                    }
                }
            }
            Op::CopyObject => {
                if let (Some(r), Some(Operand::IdRef(x))) = (i.result_id, i.operands.first()) {
                    copies.push((r, *x));
                }
            }
            _ => {}
        }
        if i.opcode == Op::Phi {
            for pair in i.operands.chunks(2) {
                if let [Operand::IdRef(v), Operand::IdRef(edge)] = pair {
                    uses.push((*edge, *v));
                }
            }
        } else {
            uses.extend(i.operands.iter().filter_map(|o| match o {
                Operand::IdRef(x) => Some((b, *x)),
                _ => None,
            }));
        }
    }
    for &read in &reads {
        let b = defined_in[&read];
        let end = ends
            .get(&b)
            .ok_or(format!("read %{read}: block %{b} has no end"))?;
        let target = match (end.opcode, end.operands.first()) {
            (Op::Branch, Some(Operand::IdRef(t))) => *t,
            (op, _) => return Err(format!("read %{read}: its block %{b} ends in Op{op:?}")),
        };
        let mut values = BTreeSet::from([read]);
        for &(r, x) in &copies {
            if values.contains(&x) {
                values.insert(r);
            }
        }
        if let Some(&(at, _)) = uses
            .iter()
            .find(|&&(at, x)| at == target && values.contains(&x))
        {
            return Err(format!(
                "read %{read}: its block %{b} branches to %{at}, which uses it"
            ));
        }
    }
    Ok(reads.len())
}

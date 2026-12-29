//! Which level queries of a fragment function are tied to their quad (`lower::sampler::query`), in
//! the owned fixtures `forms/level_branches` and `engine/handles`.

use crate::library::FunctionArtifact;
use crate::pipeline::testing::{compiled, fixtures_dir, llvm_assemble, uses};
use crate::spirv::testing::committed_profiles;
use crate::spv::{GlslStd450Op, Op};

/// The instructions of `op` in the module of `a`, each its words.
fn insts(a: &FunctionArtifact, op: Op) -> Vec<&[u32]> {
    let mut words = a.module.words.get(5..).unwrap_or_default();
    let mut out = Vec::new();
    while let Some(&head) = words.first() {
        let (inst, rest) = words.split_at((head >> 16) as usize);
        if head & 0xffff == op as u32 {
            out.push(inst);
        }
        words = rest;
    }
    out
}

/// The `op`s of GLSL.std.450 in the module of `a`, each its result and its operands.
fn glsl(a: &FunctionArtifact, op: GlslStd450Op) -> Vec<&[u32]> {
    (insts(a, Op::ExtInst).into_iter())
        .filter(|i| i[4] == op as u32)
        .map(|i| &i[2..])
        .collect()
}

/// The value of `a` that `id` is, or is a copy of.
fn copied(a: &FunctionArtifact, id: u32) -> u32 {
    let copy = (insts(a, Op::CopyObject).into_iter()).find(|i| i[2] == id);
    copy.map_or(id, |i| i[3])
}

/// The level queries of `a`, and how many levels of them are `NMin(x, x + |DPdx(x)|)`.
fn queries_and_ties(a: &FunctionArtifact) -> (usize, usize) {
    let tied = glsl(a, GlslStd450Op::NMin).into_iter().filter(|min| {
        let (level, past) = (min[3], min[4]);
        let sums = insts(a, Op::FAdd).into_iter();
        sums.filter(|i| i[2] == past && i[3] == level).any(|sum| {
            let sizes = glsl(a, GlslStd450Op::FAbs).into_iter();
            sizes.filter(|abs| abs[0] == sum[4]).any(|abs| {
                let step = copied(a, abs[3]);
                (insts(a, Op::DPdx).iter()).any(|s| s[2] == step && s[3] == level)
            })
        })
    });
    (insts(a, Op::ImageQueryLod).len(), tied.count())
}

/// A level that a pixel uses under a branch alone is tied to its quad, once for each query; one
/// that every pixel uses is the query's as it was, and so is every sample and derivative.
#[test]
fn a_level_used_under_a_branch_alone_is_tied_to_its_quad() {
    let bc = llvm_assemble(&fixtures_dir().join("forms/level_branches.ll"));
    let entries = [
        ("kept", (2, 0)),
        ("branched", (2, 2)),
        ("one", (1, 1)),
        ("twice", (1, 1)),
        ("again", (2, 2)),
        ("steps", (0, 0)),
    ];
    for (stem, p) in committed_profiles().expect("profiles") {
        for shape in ["plane", "planes", "cube"] {
            for (form, right) in entries {
                let a = compiled(&bc, &format!("lq_{shape}_{form}"), &p);
                assert_eq!(queries_and_ties(&a), right, "{shape} {form} on {stem}");
            }
        }
        for (entry, right) in [
            ("lq_plane_sampled", (1, 1)),
            ("lq_plane_seen", (2, 2)),
            ("lq_planes_drawn", (0, 0)),
        ] {
            let a = compiled(&bc, entry, &p);
            assert_eq!(queries_and_ties(&a), right, "{entry} on {stem}");
        }
    }
}

/// Every query a switch runs before it is tied, as its level is used in its own arm alone.
#[test]
fn the_levels_a_switch_selects_are_tied_to_their_quad() {
    let bc = llvm_assemble(&fixtures_dir().join("engine/handles.ll"));
    let mut switched = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let a = compiled(&bc, "fragment_select_lod", &p);
        if uses(&a, "sampler.query_lod.switch") == 0 {
            continue;
        }
        switched += 1;
        assert_eq!(queries_and_ties(&a), (2, 2), "{stem}");
    }
    assert!(switched > 0, "no profile runs the switch");
}

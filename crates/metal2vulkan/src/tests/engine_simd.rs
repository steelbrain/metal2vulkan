//! Simdgroup and quad operations end to end.
//!
//! The owned fixtures `engine/simd_ops` and `engine/quad_shuffle` go through the whole
//! pipeline and run on the CPU interpreter with a modelled subgroup (the CI tier): the `Direct`
//! tier at 32 lanes on `moltenvk-m3`, and the `Cluster32` tier at 64 lanes on a wave64-only
//! device (the committed `amd-780m-radv` description with `minSubgroupSize` 64, the shape of
//! AMD GCN). Every kernel's output is checked against expectations derived from
//! `thread_index_in_threadgroup` alone, in both scheduling orders, for several local sizes and
//! for divergent lanes. On every committed profile each kernel compiles, links, and passes L3,
//! or is refused exactly as its tier is (`SimdWidth` where 32 lanes cannot be pinned). No
//! GPU is used.
//!
//! `llvm-as` assembles the fixtures; a missing tool skips visibly.

use std::collections::BTreeMap;

use crate::air::error::IntrinsicError;
use crate::device::requirements::{StageCreateFlag, VkExtension, VkFeature, VkLimit, VkProperty};
use crate::device::subgroup::{self, OpBits, SimdClass, SubgroupRequirement, Tier};
use crate::device::{Device, DeviceDescription, DeviceProfile};
use crate::error::{Error, Feature, InputErrorKind};
use crate::lower::dispatch::LocalSizeForm;
use crate::lower::select::Plan;
use crate::pipeline::artifact::{PrecisionNote, Reconvergence};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SpecKey, Stage};
use crate::pipeline::testing::{
    compile, compile_kept, engine_dir, link_and_validate, llvm_assemble, llvm_assemble_text,
    profile, typed_module, AssembleError, Scratch,
};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources, SubgroupSize};
use crate::spirv::ir::TypedModule;
use crate::spirv::testing::{committed_profiles, spirv_dis};

fn assemble(stem: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{stem}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {stem}.ll: {why}"),
    }
}

/// A wave64-only compute device: the committed RDNA3 description with its subgroup size range
/// narrowed to 64 (the `Cluster32` tier).
pub(super) fn wave64() -> DeviceProfile {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/amd-780m-radv.json");
    let text = std::fs::read_to_string(&path).expect("read the RDNA3 description");
    let narrowed = text.replace("\"minSubgroupSize\": 32", "\"minSubgroupSize\": 64");
    assert_ne!(narrowed, text, "the description names minSubgroupSize");
    let desc = DeviceDescription::from_khronos_json(&narrowed, None).expect("description");
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

fn moltenvk() -> DeviceProfile {
    profile("moltenvk-m3").expect("profile")
}

/// Every word of buffer 0 after one workgroup of local size `local` ran `m` (planned as `plan`)
/// with `lanes`-wide subgroups, identical in both scheduling orders.
fn run_all(plan: &Plan, m: &TypedModule, local: [u32; 3], lanes: SubgroupSize) -> Vec<u32> {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants(local));
    let n: u32 = local.iter().product();
    let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        assert!(matches!(f.loc, PushLoc::Push { .. }), "{f:?}");
        // A zero residual: buffer 0 is bound at its start.
        assert!(
            super::identity_harness::fills(f.field)
                || matches!(f.field, PushField::SlotBindOffset(_)),
            "unexpected push field {f:?}"
        );
    }
    let res = Resources {
        buffers: vec![Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0; n as usize * 4],
        }],
        push,
        spec,
    };
    let res = super::identity_harness::bind(m, res, &BTreeMap::new());
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            workgroups: [1, 1, 1],
            subgroup: lanes,
            order,
            ..Config::default()
        };
        let out = run(m, &cfg, res.clone()).expect("run");
        let words: Vec<u32> = out.buffers[0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        outs.push(words);
    }
    assert_eq!(outs[0], outs[1], "order independent");
    outs.swap_remove(0)
}

fn lane(t: u32) -> u32 {
    t & 31
}

fn base(t: u32) -> u32 {
    t & !31
}

/// `f` folded over the threads of `t`'s simdgroup that satisfy `active`, in lane order.
fn over_simd(t: u32, active: &dyn Fn(u32) -> bool) -> Vec<u32> {
    (base(t)..base(t) + 32).filter(|&u| active(u)).collect()
}

/// The expected `out[t]` of each `simd_ops` kernel (see the fixture's MSL).
fn expected(kernel: &str, t: u32) -> u32 {
    let l = lane(t);
    let b = base(t);
    let q = t & 3;
    let qb = t & !3;
    let all = |_| true;
    match kernel {
        "simd_shuffle_k" => b + ((l * 7 + 3) & 31),
        "simd_broadcast_k" => b + 9,
        "simd_shuffle_up_k" => {
            if l >= 3 {
                t - 3
            } else {
                t
            }
        }
        "simd_shuffle_down_k" => {
            if l + 5 < 32 {
                t + 5
            } else {
                t
            }
        }
        "simd_shuffle_xor_k" => t ^ 13,
        "simd_rotate_k" => b + ((l + 7) & 31),
        "simd_fill_down_k" => {
            let s = l % 8;
            if s + 3 < 8 {
                t + 3
            } else {
                t - s + (s + 3) % 8 + 1000
            }
        }
        "simd_fill_up_k" => {
            if l >= 2 {
                t - 2
            } else {
                t - l + (l + 30) % 32 + 1000
            }
        }
        "simd_sum_k" => {
            let s: u32 = over_simd(t, &all).iter().sum();
            let f: u32 = over_simd(t, &all).iter().map(|u| u & 7).sum();
            s + f * 100_000
        }
        "simd_half_sum_k" => 496,
        "simd_minmax_k" => (1000 - 20) + (1000 + 11) * 10_000,
        "simd_bits_k" => {
            let or = over_simd(t, &all)
                .iter()
                .fold(0u32, |a, u| a | (1 << (u & 15)));
            let and = over_simd(t, &all)
                .iter()
                .fold(0xFFFFu32, |a, u| a & ((u | 0xF0) & 0xFFFF));
            or | (and << 16)
        }
        "simd_xor_k" => over_simd(t, &all)
            .iter()
            .fold(0u32, |a, u| a ^ ((u * u) & 0xFFFF)),
        "simd_prefix_k" => {
            let active = |u: u32| !lane(u).is_multiple_of(3);
            if !active(t) {
                return 7;
            }
            let incl: u32 = over_simd(t, &active).iter().filter(|&&u| u <= t).sum();
            let excl: u32 = over_simd(t, &active)
                .iter()
                .filter(|&&u| u < t)
                .map(|&u| lane(u))
                .sum();
            incl * 2 + excl * 100_000
        }
        "simd_float_prefix_k" => {
            if l < 4 {
                return 7;
            }
            (4..l).sum()
        }
        "simd_vote_k" => {
            let active = |u: u32| lane(u) != 6;
            if !active(t) {
                return 0;
            }
            let lanes = over_simd(t, &active);
            u32::from(lanes.iter().all(|&u| lane(u) != 6))
                + u32::from(lanes.contains(&40)) * 2
                + u32::from(lanes.iter().all(|&u| u < 40)) * 4
        }
        "simd_ballot_k" => {
            let active = |u: u32| lane(u) >= 2;
            if !active(t) {
                return 1;
            }
            over_simd(t, &active)
                .iter()
                .filter(|&&u| u % 3 == 0)
                .fold(0u32, |a, &u| a | (1 << lane(u)))
        }
        "simd_first_k" => {
            if l < 5 {
                return 3;
            }
            u32::from(l == 5) + (b + 5) * 10
        }
        "quad_ops_k" => (t ^ 1) + (qb + 2) * 1000 + (4 * qb + 6) * 1_000_000,
        "quad_relative_k" => {
            let up = if q >= 1 { t - 1 } else { t };
            let down = if q + 2 < 4 { t + 2 } else { t };
            let rot = qb + ((q + 3) & 3);
            up + down * 1000 + rot * 1_000_000
        }
        "quad_dynamic_k" => (t ^ ((t >> 2) & 3)) + (qb + 3) * 1000,
        // Metal's backend speculates the branch's arm (`air::canon::speculate`), so every lane of
        // the quad votes, one that skips the arm too: the M3 Max (macOS 27.0.1) answers 95 on
        // thread 0 (its mask 0xF) and 159 on thread 8 (lane 9 in the mask and the `any`).
        "quad_ballot_k" => {
            if t % 7 == 2 {
                return 99;
            }
            let quad: Vec<u32> = (qb..qb + 4).collect();
            let mask = quad.iter().fold(0u32, |a, &u| a | (1 << (u & 3)));
            let first = quad.first().copied() == Some(t);
            u32::from(first)
                + mask * 2
                + u32::from(quad.iter().all(|&u| u != 9)) * 64
                + u32::from(quad.contains(&9)) * 128
        }
        other => panic!("no expectation for {other}"),
    }
}

const KERNELS: [&str; 22] = [
    "simd_shuffle_k",
    "simd_broadcast_k",
    "simd_shuffle_up_k",
    "simd_shuffle_down_k",
    "simd_shuffle_xor_k",
    "simd_rotate_k",
    "simd_fill_down_k",
    "simd_fill_up_k",
    "simd_sum_k",
    "simd_half_sum_k",
    "simd_minmax_k",
    "simd_bits_k",
    "simd_xor_k",
    "simd_prefix_k",
    "simd_float_prefix_k",
    "simd_vote_k",
    "simd_ballot_k",
    "simd_first_k",
    "quad_ops_k",
    "quad_relative_k",
    "quad_dynamic_k",
    "quad_ballot_k",
];

/// Run every kernel of `simd_ops` under `p` (planned in `tier`) at `lanes` for each local size.
fn run_kernels(p: &DeviceProfile, tier: Tier, lanes: SubgroupSize, locals: &[[u32; 3]]) {
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    for kernel in KERNELS {
        let (plan, m) = typed_module(&bc, kernel, p).unwrap_or_else(|e| panic!("{kernel}: {e}"));
        assert_eq!(plan.simd.1, tier, "{kernel}");
        assert_eq!(
            plan.dispatch.as_ref().map(|d| d.local_size),
            Some(LocalSizeForm::Flat),
            "{kernel}: flattened"
        );
        for &local in locals {
            let out = run_all(&plan, &m, local, lanes);
            for (t, got) in out.iter().enumerate() {
                let want = expected(kernel, t as u32);
                assert_eq!(*got, want, "{kernel} {local:?} thread {t}");
            }
        }
    }
}

/// The `Direct` tier at 32 lanes, for one, two, and three simdgroups, a 2D threadgroup, and
/// divergent lanes.
#[test]
fn simd_kernels_run_direct_at_32_lanes() {
    run_kernels(
        &moltenvk(),
        Tier::Direct,
        SubgroupSize::W32,
        &[[32, 1, 1], [64, 1, 1], [8, 8, 1], [96, 1, 1]],
    );
}

/// The committed `moltenvk-m3` description without Vulkan's quad class in any stage.
fn moltenvk_without_quads() -> DeviceProfile {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/moltenvk-m3.json");
    let text = std::fs::read_to_string(&path).expect("read the MoltenVK description");
    let cleared = text.replace("\"VK_SUBGROUP_FEATURE_QUAD_BIT\",", "");
    assert_ne!(cleared, text, "the description lists the quad class");
    let desc = DeviceDescription::from_khronos_json(&cleared, None).expect("description");
    let p = Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone();
    for stage in [Stage::Vertex, Stage::Fragment, Stage::Kernel] {
        assert!(!p.fields().subgroup.quad_instructions(stage), "{stage:?}");
    }
    p
}

/// Where no stage takes Vulkan's quad instructions, a quad broadcast and shuffle-xor by a constant
/// lane or mask (`quad_ops_k`) are shuffles, and every kernel computes the same in the `Direct`
/// tier. With the quad class, `quad_ops_k` takes the quad instructions.
#[test]
fn simd_kernels_run_without_quad_instructions() {
    run_kernels(
        &moltenvk_without_quads(),
        Tier::Direct,
        SubgroupSize::W32,
        &[[32, 1, 1], [64, 1, 1], [8, 8, 1]],
    );
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    for (p, quads) in [(moltenvk_without_quads(), false), (moltenvk(), true)] {
        let a = compile(&bc, "quad_ops_k", &p).expect("compile");
        let (_, words) = link_and_validate(&a, &p).expect("valid");
        let text = spirv_dis(&words);
        assert_eq!(text.contains("OpGroupNonUniformQuadBroadcast"), quads);
        assert_eq!(text.contains("OpGroupNonUniformQuadSwap"), quads);
        assert_eq!(text.contains("OpGroupNonUniformShuffleXor"), !quads);
    }
}

/// The `Cluster32` tier at 64 lanes: each subgroup holds two Metal simdgroups, so every operation
/// must stay in its own 32-lane cluster.
#[test]
fn simd_kernels_run_cluster32_at_64_lanes() {
    run_kernels(
        &wave64(),
        Tier::Cluster32,
        SubgroupSize::W64,
        &[[64, 1, 1], [128, 1, 1], [16, 8, 1]],
    );
}

/// The required case: `quad_shuffle` in a compute kernel matches the expectation derived from
/// `thread_index_in_threadgroup` (quads are four consecutive linear threads) in both tiers.
#[test]
fn quad_shuffle_matches_the_linear_thread_index() {
    let Some(bc) = assemble("quad_shuffle") else {
        return;
    };
    for (p, tier, lanes, local) in [
        (moltenvk(), Tier::Direct, SubgroupSize::W32, [32, 1, 1]),
        (moltenvk(), Tier::Direct, SubgroupSize::W32, [4, 8, 2]),
        (wave64(), Tier::Cluster32, SubgroupSize::W64, [8, 16, 1]),
    ] {
        let (plan, m) = typed_module(&bc, "quad_shuffle_rotate", &p).expect("compile");
        assert_eq!(plan.simd.1, tier);
        let out = run_all(&plan, &m, local, lanes);
        for (t, got) in out.iter().enumerate() {
            let t = t as u32;
            assert_eq!(*got, (t & !3) | ((t + 1) & 3), "{local:?} thread {t}");
        }
    }
}

/// A quad-only kernel (`quad_shuffle_rotate`) takes its quads from the subgroup at the size the
/// device gives exactly where the kernel stage runs full subgroups and its narrowest size is below
/// 32 lanes (and at least 4): the `Direct` tier with full subgroups, no pinned size, the size
/// varying (`ALLOW_VARYING_SUBGROUP_SIZE`, so `subgroupSizeControl`), and a local size that is a
/// multiple of the stage's largest size. Elsewhere it keeps the requirement of the tier its class
/// takes: 32 lanes pinned where 32 is the narrowest size (NVIDIA's 32, RDNA's 32 to 64), the API's
/// size where the stage pins none (`moltenvk-m3`), and no subgroup where the stage has no quads
/// (`runtime-floor`).
#[test]
fn a_quad_only_kernel_takes_the_size_the_device_gives_below_32() {
    let Some(bc) = assemble("quad_shuffle") else {
        return;
    };
    let entry = "quad_shuffle_rotate";
    let mut varying = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        let model = &p.fields().subgroup;
        let st = model.kernel;
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (plan, _) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let flag = a
            .requirements
            .stage_flags
            .contains(&StageCreateFlag::AllowVaryingSubgroupSize);
        assert_eq!(flag, a.subgroup.varying, "{stem}");
        if a.subgroup.varying {
            varying.push(stem.clone());
            assert_eq!(plan.simd.1, Tier::Direct, "{stem}");
            assert!((4..32).contains(&st.sizes.min), "{stem}: {st:?}");
            assert_eq!(
                a.subgroup,
                SubgroupRequirement {
                    size: None,
                    full_subgroups: true,
                    local_size_multiple: st.sizes.max,
                    varying: true,
                },
                "{stem}"
            );
            assert!(a.facts.contains(&RuntimeFact::LocalSizeConstraint {
                multiple: st.sizes.max
            }));
        } else {
            assert_eq!(
                a.subgroup,
                subgroup::requirement(plan.simd.1, Stage::Kernel, model),
                "{stem}"
            );
            if st.pinnable && st.sizes.min >= 32 {
                assert_eq!(a.subgroup.size, Some(32), "{stem}");
            }
        }
        assert_eq!(p.check(&a.requirements), Ok(()), "{stem}");
    }
    assert_eq!(
        varying,
        [
            "gate-lavapipe",
            "gate-lavapipe-x86_64",
            "intel-arl-anv",
            "intel-irisxe-anv",
            "intel-irisxe-rplp-anv",
            "intel-uhd770-rpls-anv",
            "lavapipe",
        ]
    );
}

/// On every committed profile each kernel compiles, links, relocates, and passes L3 in its
/// tier. A flattened kernel declares its subgroup requirement and local-size constraint. Where no
/// subgroup tier runs a 32-lane simdgroup the kernel's simdgroups are emulated: it needs no
/// subgroup and keeps its local size, including a kernel whose operation is outside
/// workgroup-uniform control flow (run predicated).
#[test]
fn simd_kernels_compile_or_refuse_with_the_tier() {
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    let (mut flat, mut emulated) = (0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        let shuffle_tier = subgroup::tier(
            &SimdClass::CrossLane(OpBits::SHUFFLE),
            Stage::Kernel,
            &p.fields().subgroup,
        );
        for kernel in KERNELS {
            match compile(&bc, kernel, &p) {
                Ok(a) => {
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {kernel}: {e}"));
                    if a.interface.declares_spec(SpecKey::FlatLocalSize) {
                        let multiple = a.subgroup.local_size_multiple;
                        assert!(a.subgroup.full_subgroups, "{stem} {kernel}");
                        if a.subgroup.varying {
                            // A quad-only kernel at the size the device gives: whole subgroups
                            // of the stage's largest size.
                            assert!(kernel.starts_with("quad_"), "{stem} {kernel}");
                            assert_eq!(a.subgroup.size, None, "{stem} {kernel}");
                            assert_eq!(
                                multiple,
                                p.fields().subgroup.kernel.sizes.max,
                                "{stem} {kernel}"
                            );
                        } else {
                            assert!(multiple >= 32, "{stem} {kernel}");
                        }
                        assert!(a
                            .facts
                            .contains(&RuntimeFact::LocalSizeConstraint { multiple }));
                        flat += 1;
                    } else {
                        assert_eq!(shuffle_tier, Ok(Tier::Emulated), "{stem} {kernel}");
                        assert_eq!(a.subgroup, SubgroupRequirement::NONE, "{stem} {kernel}");
                        emulated += 1;
                    }
                }
                Err(e) => panic!("{stem} {kernel}: {e}"),
            }
        }
    }
    assert!(
        flat > 0 && emulated > 0,
        "{flat} flattened, {emulated} emulated"
    );
}

/// A kernel whose tier pins its subgroup size states what the pin needs of the device
/// (`subgroupSizeControl`, the kernel stage in `requiredSubgroupSizeStages`, the size inside
/// `[minSubgroupSize, maxSubgroupSize]`), and one that needs full subgroups states their stage
/// flag; a kernel that pins nothing states none of the pin's facts. On every committed profile
/// the facts are within the target, and its required enables name the pin's features.
#[test]
fn a_pinned_subgroup_size_states_its_device_facts() {
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles");
    let (mut pinned, mut unpinned) = (0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        let desc = DeviceDescription::from_khronos_json(
            &std::fs::read_to_string(path.join(format!("{stem}.json"))).expect("read"),
            None,
        )
        .expect("description");
        for kernel in KERNELS {
            let Ok(a) = compile(&bc, kernel, &p) else {
                continue;
            };
            let r = &a.requirements;
            let control = r.features.contains(&VkFeature::SubgroupSizeControl);
            let stage = r
                .properties
                .contains(&VkProperty::RequiredSubgroupSizeStage(Stage::Kernel));
            let range = (
                r.limits.get(&VkLimit::MinSubgroupSize).copied(),
                r.limits.get(&VkLimit::MaxSubgroupSize).copied(),
            );
            if let Some(size) = a.subgroup.size {
                let size = Some(u64::from(size));
                assert!(control && stage, "{stem} {kernel}: {r:?}");
                assert_eq!(range, (size, size), "{stem} {kernel}");
                let enables = desc.required_enables(r).expect("enables");
                assert!(
                    enables.features.contains(&VkFeature::SubgroupSizeControl),
                    "{stem} {kernel}"
                );
                pinned += 1;
            } else {
                assert!(!stage && range == (None, None), "{stem} {kernel}: {r:?}");
                unpinned += 1;
            }
            assert_eq!(
                r.stage_flags
                    .contains(&StageCreateFlag::RequireFullSubgroups),
                a.subgroup.full_subgroups,
                "{stem} {kernel}"
            );
            assert_eq!(p.check(r), Ok(()), "{stem} {kernel}");
        }
    }
    assert!(
        pinned > 0 && unpinned > 0,
        "{pinned} pinned, {unpinned} unpinned"
    );
}

/// NVK reports `subgroupSizeControl` with an empty `requiredSubgroupSizeStages` (its subgroups are
/// always 32 wide). A kernel compiled for NVIDIA's driver, which can pin every stage, pins 32;
/// checked against the same description with the stages emptied, its requirements name the missing
/// stage before any pipeline is created. Compiled for that description itself, the kernel runs at
/// the API size, unpinned: the target decides the pin.
#[test]
fn a_device_that_cannot_pin_the_stage_refuses_a_pinned_kernel() {
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/nvidia-rtx50-linux.json");
    let text = std::fs::read_to_string(&path).expect("read the RTX 50 description");
    let mut json: serde_json::Value = serde_json::from_str(&text).expect("json");
    fn empty_stages(v: &mut serde_json::Value, emptied: &mut u32) {
        match v {
            serde_json::Value::Object(map) => {
                for (k, v) in map.iter_mut() {
                    if k == "requiredSubgroupSizeStages" {
                        *v = serde_json::Value::Array(Vec::new());
                        *emptied += 1;
                    } else {
                        empty_stages(v, emptied);
                    }
                }
            }
            serde_json::Value::Array(items) => {
                for v in items {
                    empty_stages(v, emptied);
                }
            }
            _ => {}
        }
    }
    let mut emptied = 0;
    empty_stages(&mut json, &mut emptied);
    assert!(
        emptied > 0,
        "the description names requiredSubgroupSizeStages"
    );
    let nvk = |text: &str| {
        let desc = DeviceDescription::from_khronos_json(text, None).expect("description");
        Device::from_queries(desc)
            .expect("device")
            .profile()
            .clone()
    };
    let nvidia = nvk(&text);
    let nvk = nvk(&json.to_string());
    let a = compile(&bc, "simd_shuffle_k", &nvidia).expect("compile for NVIDIA");
    assert_eq!(a.subgroup.size, Some(32));
    assert_eq!(nvidia.check(&a.requirements), Ok(()));
    assert_eq!(
        nvk.check(&a.requirements),
        Err(crate::error::Capability::Property(
            VkProperty::RequiredSubgroupSizeStage(Stage::Kernel)
        ))
    );
    let a = compile(&bc, "simd_shuffle_k", &nvk).expect("compile for NVK");
    assert_eq!(a.subgroup.size, None);
    assert!(a.subgroup.full_subgroups);
    assert_eq!(nvk.check(&a.requirements), Ok(()));
}

/// A kernel with a tangled instruction declares `MaximallyReconvergesKHR` where the profile has
/// maximal reconvergence (reconvergence guaranteed), and records `ImplementationDefined` where it
/// has neither mode, beside `PrecisionNote::DeviceReconvergence`.
#[test]
fn reconvergence_follows_the_profile() {
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    let maximal = moltenvk();
    assert!(maximal.fields().subgroup.maximal_reconvergence);
    let a = compile(&bc, "simd_vote_k", &maximal).expect("compile");
    let (_, words) = link_and_validate(&a, &maximal).expect("valid");
    assert!(spirv_dis(&words).contains("MaximallyReconvergesKHR"));
    assert_eq!(a.reconvergence, Reconvergence::Guaranteed);
    assert!(!a.precision.contains(&PrecisionNote::DeviceReconvergence));

    let pascal = profile("nvidia-pascal-linux").expect("profile");
    let sg = pascal.fields().subgroup;
    assert!(!sg.maximal_reconvergence && !sg.uniform_control_flow);
    let a = compile(&bc, "simd_vote_k", &pascal).expect("compile");
    let (_, words) = link_and_validate(&a, &pascal).expect("valid");
    let text = spirv_dis(&words);
    assert!(
        !text.contains("MaximallyReconvergesKHR")
            && !text.contains("SubgroupUniformControlFlowKHR")
    );
    assert_eq!(a.reconvergence, Reconvergence::ImplementationDefined);
    assert!(a.precision.contains(&PrecisionNote::DeviceReconvergence));
}

/// A `float` sum records the device's association order; a `half` sum, Metal's tree on every
/// tier, and an integer operation record none.
#[test]
fn float_sums_record_their_precision() {
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    let p = moltenvk();
    let a = compile(&bc, "simd_sum_k", &p).expect("compile");
    assert!(a.precision.contains(&PrecisionNote::ReductionOrder));
    for kernel in ["simd_half_sum_k", "simd_xor_k"] {
        let a = compile(&bc, kernel, &p).expect("compile");
        assert!(
            !a.precision.contains(&PrecisionNote::ReductionOrder),
            "{kernel}"
        );
    }
}

/// Metal's `half` simdgroup sums and products (`metal2vulkan_devtools::half_simd_reductions`,
/// measured on an M3 Max) are a tree of rounded `half` operations, in a block every lane executes
/// and over a mask of lanes, and each subgroup tier computes them: the `Direct` tier at 32 lanes
/// (with the quad class, its first two rounds quad swaps, and without it, shuffle-xors) and the
/// `Cluster32` tier at 64, on the CPU interpreter; the tree held in `f32` (MoltenVK's and the
/// wave64 profile) and at 16 bits under the 16-bit float controls (NVIDIA's Linux profile). Every
/// lane takes part in the full kernel's block (rounds 1 and 2 by quad swaps where the stage takes
/// quad instructions); the masked kernel's rounds read each block's first live lane by the ballot
/// (`group::tree_fold`).
#[test]
fn half_simd_sums_and_products_are_metals_trees() {
    use metal2vulkan_devtools::half_simd_reductions::{self as h, FULL, MASKED, THREADS};
    let bc = match llvm_assemble_text(&h::module()) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the half reductions: {why}"),
    };
    let cases: [(&str, u32, fn(u32) -> u32); 2] =
        [(FULL, THREADS, h::full), (MASKED, 3 * THREADS, h::masked)];
    let nvidia = profile("nvidia-rtx50-linux").expect("profile");
    assert!(crate::lower::arith::narrow::half_controls(&nvidia));
    for (p, lanes) in [
        (moltenvk(), SubgroupSize::W32),
        (moltenvk_without_quads(), SubgroupSize::W32),
        (wave64(), SubgroupSize::W64),
        (nvidia, SubgroupSize::W32),
    ] {
        for (kernel, n, want) in cases {
            let (plan, m) = typed_module(&bc, kernel, &p).expect("typed module");
            let got = run_all(&plan, &m, [n, 1, 1], lanes);
            for (t, w) in (0u32..).zip(&got) {
                assert_eq!(
                    *w,
                    want(t),
                    "{kernel} thread {t} at {lanes:?}: {w:#010x}, Metal {:#010x}",
                    want(t)
                );
            }
        }
    }
}

/// The simdgroup prefix operations a [`prefix_module`] kernel computes: its name stem, the AIR
/// operation, and whether it is exclusive and a product.
const PREFIXES: [(&str, &str, bool, bool); 4] = [
    ("inclusive_sum", "simd_prefix_inclusive_sum", false, false),
    ("exclusive_sum", "simd_prefix_exclusive_sum", true, false),
    (
        "inclusive_product",
        "simd_prefix_inclusive_product",
        false,
        true,
    ),
    (
        "exclusive_product",
        "simd_prefix_exclusive_product",
        true,
        true,
    ),
];

/// The `float` operand of thread `t` (of 256) for a prefix sum (`product` false): mixed signs and
/// exponents from `2^-8` to `2^8`, so the association of the additions changes the bits; for a
/// prefix product, magnitudes in `[0.75, 1.5)` of mixed signs.
fn prefix_operand(t: u32, product: bool) -> f32 {
    let h = t.wrapping_mul(0x9e37_79b9) ^ (t >> 3).wrapping_mul(0x85eb_ca6b);
    let mantissa = 1.0 + (h & 0x7f_ffff) as f32 / (1u32 << 23) as f32;
    let sign = if h & 0x8000_0000 == 0 { 1.0 } else { -1.0 };
    if product {
        sign * mantissa * 0.75
    } else {
        sign * mantissa * 2f32.powi(((h >> 23) % 17) as i32 - 8)
    }
}

/// A module of eight kernels, one per [`PREFIXES`] operation on `float` and on `half` operands,
/// each named `prefix_<format>_<stem>`: thread `t` of one threadgroup (every lane of its
/// simdgroup taking part) writes the operation's bits of its operand, a `float`
/// ([`prefix_operand`]) or `half_simd_reductions`' `half` operand table entry `t`.
fn prefix_module() -> String {
    use metal2vulkan_devtools::half_simd_reductions::{PRODUCT_OPERANDS, SUM_OPERANDS};
    let floats = |product: bool| {
        let cells: Vec<String> = (0..256)
            .map(|t| {
                format!(
                    "float 0x{:016X}",
                    f64::from(prefix_operand(t, product)).to_bits()
                )
            })
            .collect();
        format!("[256 x float] [{}]", cells.join(", "))
    };
    let halves = |table: &[[u16; 32]; 8]| {
        let cells: Vec<String> = table
            .iter()
            .flatten()
            .map(|h| format!("half 0xH{h:04X}"))
            .collect();
        format!("[256 x half] [{}]", cells.join(", "))
    };
    let mut text = format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
@float_sums = internal addrspace(2) constant {}, align 4\n\
@float_products = internal addrspace(2) constant {}, align 4\n\
@half_sums = internal addrspace(2) constant {}, align 2\n\
@half_products = internal addrspace(2) constant {}, align 2\n\n",
        floats(false),
        floats(true),
        halves(&SUM_OPERANDS),
        halves(&PRODUCT_OPERANDS),
    );
    let mut kernels = Vec::new();
    for (format, ty, bits, suffix, align) in [
        ("float", "float", "i32", "f32", 4),
        ("half", "half", "i16", "f16", 2),
    ] {
        for (stem, op, _, product) in PREFIXES {
            let name = format!("prefix_{format}_{stem}");
            let table = format!("{format}_{}", if product { "products" } else { "sums" });
            let (widen, word) = if bits == "i16" {
                ("  %w = zext i16 %b to i32\n", "w")
            } else {
                ("", "b")
            };
            text.push_str(&format!(
                "define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %out, i32 noundef %t) #0 {{\n\
  %i = zext i32 %t to i64\n\
  %px = getelementptr inbounds [256 x {ty}], ptr addrspace(2) @{table}, i64 0, i64 %i\n\
  %x = load {ty}, ptr addrspace(2) %px, align {align}\n\
  %r = tail call {ty} @air.{op}.{suffix}({ty} %x) #1\n\
  %b = bitcast {ty} %r to {bits}\n\
{widen}\
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i\n\
  store i32 %{word}, ptr addrspace(1) %o, align 4\n\
  ret void\n\
}}\n\n\
declare {ty} @air.{op}.{suffix}({ty}) #1\n\n"
            ));
            kernels.push(name);
        }
    }
    let first = 20;
    let entries: Vec<String> = (0..kernels.len())
        .map(|k| format!("!{}", first + k))
        .collect();
    text.push_str(&format!(
        "attributes #0 = {{ convergent mustprogress nounwind willreturn }}\n\
attributes #1 = {{ convergent mustprogress nounwind willreturn }}\n\n\
!llvm.module.flags = !{{!0, !1, !2, !3, !4, !5, !6, !7, !8}}\n\
!air.kernel = !{{{}}}\n\
!air.version = !{{!13}}\n\
!air.language_version = !{{!14}}\n\n\
!0 = !{{i32 2, !\"SDK Version\", [2 x i32] [i32 26, i32 5]}}\n\
!1 = !{{i32 1, !\"wchar_size\", i32 4}}\n\
!2 = !{{i32 7, !\"frame-pointer\", i32 2}}\n\
!3 = !{{i32 7, !\"air.max_device_buffers\", i32 31}}\n\
!4 = !{{i32 7, !\"air.max_constant_buffers\", i32 31}}\n\
!5 = !{{i32 7, !\"air.max_threadgroup_buffers\", i32 31}}\n\
!6 = !{{i32 7, !\"air.max_textures\", i32 128}}\n\
!7 = !{{i32 7, !\"air.max_read_write_textures\", i32 8}}\n\
!8 = !{{i32 7, !\"air.max_samplers\", i32 16}}\n\
!9 = !{{}}\n\
!10 = !{{!11, !12}}\n\
!11 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}}\n\
!12 = !{{i32 1, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
!13 = !{{i32 2, i32 8, i32 0}}\n\
!14 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n",
        entries.join(", ")
    ));
    for (k, name) in kernels.iter().enumerate() {
        text.push_str(&format!("!{} = !{{ptr @{name}, !9, !10}}\n", first + k));
    }
    text
}

/// F4's simdgroup prefix tree over the 32 operands of one simdgroup, every lane taking part, by
/// `op` on the format's values: an exclusive form's operands shifted up one lane first (lane 0
/// the identity `id`); then in round `d` (1, 2, 4, 8, 16) each lane combines the total of its
/// other `d`-lane block in front of its own block's total, and in front of its prefix where that
/// block is the lower one. The empty exclusive float sum is `+0` (`zero`).
fn prefix_tree<T: Copy>(
    x: &[T],
    exclusive: bool,
    id: T,
    zero: Option<T>,
    op: &dyn Fn(T, T) -> T,
) -> Vec<T> {
    let y: Vec<T> = (0..32)
        .map(|m| match (exclusive, m) {
            (false, _) => x[m],
            (true, 0) => id,
            (true, _) => x[m - 1],
        })
        .collect();
    let mut total = y.clone();
    let mut prefix = y;
    for d in [1usize, 2, 4, 8, 16] {
        let before = total.clone();
        for m in 0..32 {
            let theirs = before[m ^ d];
            total[m] = op(theirs, before[m]);
            if m & d != 0 {
                prefix[m] = op(theirs, prefix[m]);
            }
        }
    }
    if let (true, Some(z)) = (exclusive, zero) {
        prefix[0] = z;
    }
    prefix
}

/// A simdgroup prefix sum or product where every lane takes part (`group::tree_scan`) is F4's
/// tree bit for bit: its rounds 1 and 2 by quad swaps read the lanes F4's shuffle-xors read, in
/// the same order ([`prefix_tree`]), for an exclusive form over the operands shifted one lane.
/// Checked on the CPU interpreter for `float` and `half` (each `half` step rounded) inclusive and
/// exclusive sums and products, on the `Direct` tier at 32 lanes (MoltenVK's profile, its `half`
/// held in `f32`; NVIDIA's Linux profile, at 16 bits; the `Direct` tier with no quad class, whose
/// first two rounds are shuffle-xors) and the `Cluster32` tier at 64 lanes. Each operand set's
/// tree differs from the lane-order chain on some lane, so the order is what the test reads, and
/// the modules hold quad swaps where the stage takes quad instructions and no broadcast.
#[test]
fn whole_simdgroup_prefixes_keep_the_tree_order() {
    use metal2vulkan_devtools::half_simd_reductions::{
        round, value, PRODUCT_OPERANDS, SUM_OPERANDS,
    };
    let bc = match llvm_assemble_text(&prefix_module()) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the prefix module: {why}"),
    };
    let half_op = |product: bool| -> Box<dyn Fn(u16, u16) -> u16> {
        if product {
            Box::new(|a, b| round(value(a) * value(b)))
        } else {
            Box::new(|a, b| round(value(a) + value(b)))
        }
    };
    let float_op = |product: bool| -> Box<dyn Fn(f32, f32) -> f32> {
        if product {
            Box::new(|a, b| a * b)
        } else {
            Box::new(|a, b| a + b)
        }
    };
    // What each kernel writes, per thread, and whether its tree differs from the lane-order chain.
    let mut want: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for (stem, _, exclusive, product) in PREFIXES {
        let (mut floats, mut halves) = (Vec::new(), Vec::new());
        let (mut float_chain, mut half_chain) = (0, 0);
        for g in 0..8usize {
            let x: Vec<f32> = (0..32)
                .map(|l| prefix_operand((32 * g + l) as u32, product))
                .collect();
            let op = float_op(product);
            let (id, zero) = if product {
                (1.0, None)
            } else {
                (-0.0, Some(0.0))
            };
            let tree = prefix_tree(&x, exclusive, id, zero, &*op);
            let table = if product {
                &PRODUCT_OPERANDS
            } else {
                &SUM_OPERANDS
            };
            let hx: Vec<u16> = table[g].to_vec();
            let hop = half_op(product);
            let (hid, hzero) = if product {
                (0x3c00, None)
            } else {
                (0x8000, Some(0))
            };
            let htree = prefix_tree(&hx, exclusive, hid, hzero, &*hop);
            for m in 0..32 {
                let upto = m + usize::from(!exclusive);
                let chain = x[..upto].iter().fold(id, |a, &b| op(a, b));
                let hchain = hx[..upto].iter().fold(hid, |a, &b| hop(a, b));
                float_chain += usize::from(chain.to_bits() != tree[m].to_bits() && upto > 0);
                half_chain += usize::from(hchain != htree[m] && upto > 0);
            }
            floats.extend(tree.iter().map(|f| f.to_bits()));
            halves.extend(htree.iter().map(|&h| u32::from(h)));
        }
        assert!(float_chain > 0, "float {stem}: the tree is the chain");
        assert!(half_chain > 0, "half {stem}: the tree is the chain");
        want.insert(format!("prefix_float_{stem}"), floats);
        want.insert(format!("prefix_half_{stem}"), halves);
    }
    let nvidia = profile("nvidia-rtx50-linux").expect("profile");
    for (p, lanes, tier) in [
        (moltenvk(), SubgroupSize::W32, Tier::Direct),
        (nvidia, SubgroupSize::W32, Tier::Direct),
        (moltenvk_without_quads(), SubgroupSize::W32, Tier::Direct),
        (wave64(), SubgroupSize::W64, Tier::Cluster32),
    ] {
        let quads = p.fields().subgroup.quad_instructions(Stage::Kernel);
        for (kernel, words) in &want {
            let (plan, m) = typed_module(&bc, kernel, &p).expect("typed module");
            assert_eq!(plan.simd.1, tier, "{kernel}");
            let a = compile(&bc, kernel, &p).expect("compile");
            let (_, spirv) = link_and_validate(&a, &p).expect("valid");
            let text = spirv_dis(&spirv);
            assert_eq!(
                text.contains("OpGroupNonUniformQuadSwap"),
                quads,
                "{kernel}"
            );
            assert!(!text.contains("OpGroupNonUniformBroadcast "), "{kernel}");
            let got = run_all(&plan, &m, [256, 1, 1], lanes);
            for (t, (g, w)) in got.iter().zip(words).enumerate() {
                assert_eq!(
                    g, w,
                    "{kernel} thread {t} at {lanes:?}: {g:#010x}, tree {w:#010x}"
                );
            }
        }
    }
}

/// No simdgroup sum, product, prefix sum or prefix product is the device's subgroup arithmetic on
/// any committed profile (`lower::simd::group::shuffle_tree`), which is slower than the tree on
/// every NVIDIA card measured. So
/// the modules of `simd_sum_k` (a `uint` and a `float` sum), `simd_half_sum_k`, `simd_prefix_k`
/// (`uint` prefix sums under a branch on the lane) and `simd_float_prefix_k` hold no
/// `OpGroupNonUniformIAdd`, `FAdd`, `IMul` or `FMul`. Where every lane takes part a sum's five
/// rounds read lane `m ^ d` (`group::other_block`): on NVIDIA's Linux profile, the `Direct` tier
/// at 32 lanes, and on the wave64 profile, the `Cluster32` tier, two `OpGroupNonUniformQuadSwap`s
/// and three `OpGroupNonUniformShuffleXor`s by a constant a sum; on the `Direct` tier with no quad
/// class in any stage, five shuffle-xors. No sum reads a lane by a broadcast or an indexed shuffle
/// there. A prefix sum under a branch on the lane may be partly live: its rounds read each block's
/// first live lane by indexed shuffles through the ballot, with no quad swap (`group::tree_scan`).
/// `simd_minmax_k` keeps the device's minimum and maximum, which the count reads.
#[test]
fn simd_sums_and_scans_emit_no_subgroup_arithmetic() {
    const BROADCAST: u32 = 337;
    const SHUFFLE: u32 = 345;
    const SHUFFLE_XOR: u32 = 346;
    const QUAD_SWAP: u32 = 366;
    const IADD: u32 = 349;
    const FADD: u32 = 350;
    const IMUL: u32 = 351;
    const FMUL: u32 = 352;
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    // Each group operation of a kernel's module, by its opcode.
    let ops = |kernel: &str, p: &DeviceProfile| -> Option<BTreeMap<u32, usize>> {
        let a = compile(&bc, kernel, p).ok()?;
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{kernel}: L3: {e}"));
        let words = &a.module.words;
        let mut ops = BTreeMap::new();
        let mut at = 5;
        while let Some(&w) = words.get(at) {
            let (len, op) = ((w >> 16) as usize, w & 0xFFFF);
            if (333..=366).contains(&op) {
                *ops.entry(op).or_insert(0) += 1;
            }
            at += len.max(1);
        }
        Some(ops)
    };
    let kernels = [
        "simd_sum_k",
        "simd_half_sum_k",
        "simd_prefix_k",
        "simd_float_prefix_k",
    ];
    let mut compiled = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for kernel in kernels {
            let Some(ops) = ops(kernel, &p) else {
                continue;
            };
            compiled += 1;
            for op in [IADD, FADD, IMUL, FMUL] {
                assert_eq!(
                    ops.get(&op),
                    None,
                    "{stem} {kernel}: opcode {op} in {ops:?}"
                );
            }
        }
    }
    assert!(compiled > 0, "no profile compiled a kernel");
    let nvidia = profile("nvidia-rtx50-linux").expect("profile");
    let count = |p: &DeviceProfile, kernel: &str, op: u32| {
        ops(kernel, p).expect(kernel).get(&op).copied().unwrap_or(0)
    };
    // (profile, kernel, quad swaps, broadcasts, shuffle-xors, shuffles) where every lane takes
    // part: `simd_sum_k` holds two sums, `simd_half_sum_k` one.
    let whole: [(&DeviceProfile, &str, [usize; 4]); 6] = [
        (&nvidia, "simd_sum_k", [4, 0, 6, 0]),
        (&nvidia, "simd_half_sum_k", [2, 0, 3, 0]),
        (&wave64(), "simd_sum_k", [4, 0, 6, 0]),
        (&wave64(), "simd_half_sum_k", [2, 0, 3, 0]),
        (&moltenvk_without_quads(), "simd_sum_k", [0, 0, 10, 0]),
        (&moltenvk_without_quads(), "simd_half_sum_k", [0, 0, 5, 0]),
    ];
    for (p, kernel, want) in whole {
        let got = [QUAD_SWAP, BROADCAST, SHUFFLE_XOR, SHUFFLE].map(|op| count(p, kernel, op));
        assert_eq!(
            got, want,
            "{kernel}: quad swaps, broadcasts, xors, shuffles"
        );
    }
    // Two prefix sums that may be partly live, an inclusive and an exclusive one: five indexed
    // shuffles each through the ballot, and the exclusive one's read of the lane below.
    let partly = ops("simd_prefix_k", &nvidia).expect("simd_prefix_k");
    assert_eq!(partly.get(&QUAD_SWAP), None, "{partly:?}");
    assert_eq!(partly.get(&BROADCAST), None, "{partly:?}");
    assert_eq!(partly.get(&SHUFFLE), Some(&11), "{partly:?}");
    let minmax = ops("simd_minmax_k", &nvidia).expect("simd_minmax_k");
    assert!(
        (353..=358).any(|op| minmax.contains_key(&op)),
        "simd_minmax_k keeps the device's reductions: {minmax:?}"
    );
}

/// `gsm2_vertex_quad_permutes`' quad broadcasts and shuffle-xors by a constant lane or mask in
/// vertex functions are shuffles through the ballot of the live lanes on every committed profile,
/// since a vertex quad may lack a lane past the draw's vertex count: each function compiles,
/// declares no quad capability, and validates. A profile whose vertex stage has no subgroups
/// (MoltenVK's) refuses them.
#[test]
fn vertex_quad_permutes_shuffle_through_the_live_lanes() {
    let Some(bc) = assemble("gsm2_vertex_quad_permutes") else {
        return;
    };
    let mut shuffled = 0;
    for entry in [
        "quad_permutes_in_a_vertex_function",
        "quad_pair_permutes_in_a_vertex_function",
        "quad_permutes_in_branches_of_a_vertex_function",
    ] {
        for (name, p) in committed_profiles().expect("profiles") {
            let model = &p.fields().subgroup;
            let a = match compile(&bc, entry, &p) {
                Ok(a) => a,
                Err(e) => {
                    assert!(!model.vertex.supported, "{entry} on {name}: {e}");
                    continue;
                }
            };
            let (_, words) = link_and_validate(&a, &p).expect("valid");
            let text = spirv_dis(&words);
            // A vertex quad may lack a lane past the draw's vertex count, so every permute reads
            // its lane by a shuffle through the live lanes, never a quad instruction.
            assert!(
                !text.contains("OpGroupNonUniformQuadBroadcast")
                    && !text.contains("OpCapability GroupNonUniformQuad"),
                "{entry} on {name}"
            );
            assert!(
                text.contains("OpGroupNonUniformShuffle ")
                    && text.contains("OpGroupNonUniformBallotBitExtract"),
                "{entry} on {name}"
            );
            shuffled += 1;
        }
    }
    assert!(shuffled >= 3, "{shuffled} functions compiled");
}

/// A vertex function's quads hold no quad instruction, so they ask nothing of
/// `subgroupQuadOperationsInAllStages`, which Vulkan asks of quad instructions outside the
/// fragment and compute stages: on the Iris Xe's description with the property cleared, each of
/// `gsm2_vertex_quad_permutes`' vertex functions compiles to a valid module that holds no quad
/// instruction or capability.
#[test]
fn vertex_quads_need_no_quad_operations_in_all_stages() {
    let Some(bc) = assemble("gsm2_vertex_quad_permutes") else {
        return;
    };
    let mut desc =
        crate::pipeline::testing::description("intel-irisxe-rplp-anv").expect("description");
    assert!(desc.subgroup.quad_operations_in_all_stages);
    desc.subgroup.quad_operations_in_all_stages = false;
    let p = Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone();
    for entry in [
        "quad_permutes_in_a_vertex_function",
        "quad_pair_permutes_in_a_vertex_function",
        "quad_permutes_in_branches_of_a_vertex_function",
    ] {
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        let (_, words) = link_and_validate(&a, &p).expect("valid");
        let text = spirv_dis(&words);
        assert!(!text.contains("GroupNonUniformQuad"), "{entry}");
    }
}

/// A fragment function of simdgroup operations (`fragment_discard_counts`: sums before and after a
/// discard) records `PrecisionNote::FragmentSimdgroupGrouping` on every committed profile that
/// compiles it. A fragment that reads only its quad lane (`simd_masks`' `quad_lane_f`)
/// records none anywhere, and neither does a vertex function of simdgroup operations
/// (`rvc_simd_vertex`).
#[test]
fn fragment_simdgroup_functions_record_the_grouping() {
    let note = PrecisionNote::FragmentSimdgroupGrouping;
    let (Some(counts), Some(masks), Some(vertex)) = (
        assemble("fragment_discard_counts"),
        assemble("simd_masks"),
        assemble("rvc_simd_vertex"),
    ) else {
        return;
    };
    let mut noted = 0;
    for (name, p) in committed_profiles().expect("profiles") {
        if let Ok(a) = compile(&counts, "discard_counts", &p) {
            assert!(a.precision.contains(&note), "discard_counts on {name}");
            noted += 1;
        }
        if let Ok(a) = compile(&masks, "quad_lane_f", &p) {
            assert!(!a.precision.contains(&note), "quad_lane_f on {name}");
        }
        if let Ok(a) = compile(&vertex, "simd_functions_in_a_vertex_function", &p) {
            assert!(!a.precision.contains(&note), "rvc_simd_vertex on {name}");
        }
    }
    assert!(noted > 0, "no profile recorded the note");
}

/// A vertex function of simdgroup operations (`rvc_simd_vertex`: a sum, shuffles and a ballot) or
/// of quad operations (`gsm2_vertex_quad_permutes`' broadcasts and shuffle-xors) records
/// `PrecisionNote::VertexSimdgroupGrouping` on every committed profile that compiles it; a
/// kernel's (`simd_ops`' sum) and a fragment function's (`fragment_discard_counts`' sums) record
/// none.
#[test]
fn vertex_simdgroup_functions_record_the_grouping() {
    let note = PrecisionNote::VertexSimdgroupGrouping;
    let (Some(simd), Some(quads), Some(kernels), Some(counts)) = (
        assemble("rvc_simd_vertex"),
        assemble("gsm2_vertex_quad_permutes"),
        assemble("simd_ops"),
        assemble("fragment_discard_counts"),
    ) else {
        return;
    };
    let (mut noted, mut unnoted) = (0, 0);
    for (name, p) in committed_profiles().expect("profiles") {
        for (bc, entry) in [
            (&simd, "simd_functions_in_a_vertex_function"),
            (&quads, "quad_permutes_in_a_vertex_function"),
        ] {
            if let Ok(a) = compile(bc, entry, &p) {
                assert!(a.precision.contains(&note), "{entry} on {name}");
                noted += 1;
            }
        }
        for (bc, entry) in [(&kernels, "simd_sum_k"), (&counts, "discard_counts")] {
            if let Ok(a) = compile(bc, entry, &p) {
                assert!(!a.precision.contains(&note), "{entry} on {name}");
                unnoted += 1;
            }
        }
    }
    assert!(noted > 0, "no profile compiled a vertex function");
    assert!(
        unnoted > 0,
        "no profile compiled a kernel or fragment function"
    );
}

/// An operation over the group's active lanes records `PrecisionNote::QuadsSplitByClipping` in a
/// fragment function alone (`fragment_discard_counts`' sums), where clipping may split a quad, on
/// every committed profile that compiles it; a kernel's (`simd_ops`' sum, vote, ballot and first
/// lane) and a vertex function's (`rvc_simd_vertex`) record none, since no clipping splits their
/// groups.
#[test]
fn only_a_fragment_function_records_quads_split_by_clipping() {
    let note = PrecisionNote::QuadsSplitByClipping;
    let (Some(counts), Some(kernels), Some(vertex)) = (
        assemble("fragment_discard_counts"),
        assemble("simd_ops"),
        assemble("rvc_simd_vertex"),
    ) else {
        return;
    };
    let (mut noted, mut unnoted) = (0, 0);
    for (name, p) in committed_profiles().expect("profiles") {
        if let Ok(a) = compile(&counts, "discard_counts", &p) {
            assert!(a.precision.contains(&note), "discard_counts on {name}");
            noted += 1;
        }
        for kernel in ["simd_sum_k", "simd_vote_k", "simd_ballot_k", "simd_first_k"] {
            if let Ok(a) = compile(&kernels, kernel, &p) {
                assert!(!a.precision.contains(&note), "{kernel} on {name}");
                unnoted += 1;
            }
        }
        if let Ok(a) = compile(&vertex, "simd_functions_in_a_vertex_function", &p) {
            assert!(!a.precision.contains(&note), "rvc_simd_vertex on {name}");
        }
    }
    assert!(noted > 0, "no profile recorded the note");
    assert!(unnoted > 0, "no profile compiled a kernel");
}

/// A kernel with compute derivatives and a simdgroup operation is refused as
/// `ComputeDerivativesWithSimd` wherever the operation flattens it (flattening destroys the 2D quad
/// shape the derivatives need). Emulated simdgroups keep the local size, so there the kernel
/// compiles and passes L3.
#[test]
fn compute_derivatives_with_a_simd_operation_are_refused() {
    let text = std::fs::read_to_string(engine_dir().join("store_const.ll")).expect("read");
    let calls = "  %d = tail call float @air.dfdx.f32(float 1.000000e+00)\n  \
                 %s = tail call i32 @air.simd_shuffle.u.i32(i32 1, i16 0)\n  ret void\n}";
    let text = text.replacen("  ret void\n}", calls, 1);
    let decls = "\ndeclare float @air.dfdx.f32(float)\n\
                 declare i32 @air.simd_shuffle.u.i32(i32, i16)\n\nattributes #0";
    let text = text.replacen("\nattributes #0", decls, 1);
    let scratch = Scratch::new("m2v-engine-simd");
    let dir = scratch.path();
    let path = dir.join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    let bc = llvm_assemble(&path);
    let bc = match bc {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the kernel: {why}"),
    };
    let mut refused = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let tier = subgroup::tier(
            &SimdClass::CrossLane(OpBits::SHUFFLE),
            Stage::Kernel,
            &p.fields().subgroup,
        );
        if !p.fields().images.compute_derivative_linear || tier.is_err() {
            continue;
        }
        match (compile(&bc, "store_const", &p), tier) {
            (Ok(a), Ok(Tier::Emulated)) => {
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
            }
            (Err(Error::Unsupported(u)), _) => {
                assert_eq!(u.feature, Feature::ComputeDerivativesWithSimd, "{stem}");
                refused += 1;
            }
            (other, t) => panic!("{stem} {t:?}: {other:?}"),
        }
    }
    assert!(
        refused > 0,
        "no profile has both compute derivatives and a tier"
    );
}

/// Metal has no simdgroup or quad function of 64-bit integers but the ballot (its `metal_simdgroup`
/// and `metal_quadgroup` headers enable them for 8- to 32-bit integers, `half`, `float`, and
/// `double` only), so a call of one is invalid input on every committed profile, never a subgroup
/// capability.
#[test]
fn sixty_four_bit_group_operations_are_not_metal() {
    let text = std::fs::read_to_string(engine_dir().join("store_const.ll")).expect("read");
    let calls = [
        (
            "%s = tail call i64 @air.simd_shuffle.s.i64(i64 1, i16 0)",
            "declare i64 @air.simd_shuffle.s.i64(i64, i16)",
        ),
        (
            "%s = tail call i64 @air.simd_sum.u.i64(i64 1)",
            "declare i64 @air.simd_sum.u.i64(i64)",
        ),
        (
            "%s = tail call <2 x i64> @air.simd_broadcast.u.v2i64(<2 x i64> zeroinitializer, i16 1)",
            "declare <2 x i64> @air.simd_broadcast.u.v2i64(<2 x i64>, i16)",
        ),
        (
            "%s = tail call i64 @air.quad_shuffle_xor.s.i64(i64 1, i16 1)",
            "declare i64 @air.quad_shuffle_xor.s.i64(i64, i16)",
        ),
    ];
    for (call, decl) in calls {
        let body = format!("  {call}\n  ret void\n}}");
        let text = text.replacen("  ret void\n}", &body, 1);
        let text = text.replacen("\nattributes #0", &format!("\n{decl}\n\nattributes #0"), 1);
        let scratch = Scratch::new("m2v-engine-simd64");
        let dir = scratch.path();
        let path = dir.join("kernel.ll");
        std::fs::write(&path, text).expect("write");
        let bc = llvm_assemble(&path);
        let bc = match bc {
            Ok(b) => b,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the kernel: {why}"),
        };
        for (stem, p) in committed_profiles().expect("profiles") {
            match compile(&bc, "store_const", &p) {
                Err(Error::InvalidInput(e)) => assert_eq!(
                    e.kind,
                    InputErrorKind::Intrinsic(IntrinsicError::SignatureMismatch),
                    "{stem} {call}"
                ),
                other => panic!("{stem} {call}: {other:?}"),
            }
        }
    }
}

/// Where the profile has `shaderSubgroupUniformControlFlow` but not maximal reconvergence (the
/// committed `moltenvk-m3` description with `shaderMaximalReconvergence` cleared), a kernel with a
/// tangled instruction declares `SubgroupUniformControlFlowKHR`, requires that feature and its
/// extensions, passes L3, and records `ImplementationDefined` (the mode does not define
/// reconvergence after divergence), beside `PrecisionNote::DeviceReconvergence`.
#[test]
fn uniform_control_flow_mode_without_maximal_reconvergence() {
    let Some(bc) = assemble("simd_ops") else {
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/moltenvk-m3.json");
    let text = std::fs::read_to_string(&path).expect("read the MoltenVK description");
    let cleared = text.replace(
        "\"shaderMaximalReconvergence\": true",
        "\"shaderMaximalReconvergence\": false",
    );
    assert_ne!(
        cleared, text,
        "the description names shaderMaximalReconvergence"
    );
    let desc = DeviceDescription::from_khronos_json(&cleared, None).expect("description");
    let p = Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone();
    let sg = p.fields().subgroup;
    assert!(sg.uniform_control_flow && !sg.maximal_reconvergence);
    let a = compile(&bc, "simd_vote_k", &p).expect("compile");
    let (_, words) = link_and_validate(&a, &p).expect("valid");
    let text = spirv_dis(&words);
    assert!(text.contains("SubgroupUniformControlFlowKHR"));
    assert!(!text.contains("MaximallyReconvergesKHR"));
    assert!(a
        .requirements
        .features
        .contains(&VkFeature::ShaderSubgroupUniformControlFlow));
    assert!(!a
        .requirements
        .features
        .contains(&VkFeature::ShaderMaximalReconvergence));
    assert!(a
        .requirements
        .extensions
        .contains(&VkExtension::KhrShaderSubgroupUniformControlFlow));
    assert_eq!(a.reconvergence, Reconvergence::ImplementationDefined);
    assert!(a.precision.contains(&PrecisionNote::DeviceReconvergence));
}

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// Kernel `uniform_k(device uint *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]])`
/// with `body` (which ends by storing `7` to `out[t]`), assembled from a scratch file.
fn uniform_kernel(tag: &str, body: &str) -> Option<Vec<u8>> {
    let text = format!(
        "{HEADER}define void @uniform_k(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, i32 noundef %1) {{\nentry:\n{body}  %e = zext i32 %1 to i64\n  %p = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %e\n  store i32 7, ptr addrspace(1) %p, align 4\n  ret void\n}}\n\n\
         declare i1 @air.is_uniform.i32(i32)\ndeclare i1 @air.is_uniform.f16(half)\n\
         declare i1 @air.is_uniform.v4f32(<4 x float>)\ndeclare void @llvm.assume(i1 noundef)\n\n\
         !air.kernel = !{{!9}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\
         !9 = !{{ptr @uniform_k, !10, !11}}\n!10 = !{{}}\n!11 = !{{!12, !13}}\n\
         !12 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}}\n\
         !13 = !{{i32 1, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
         !17 = !{{i32 2, i32 8, i32 0}}\n!18 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    );
    let scratch = Scratch::new(&format!("m2v-engine-uniform-{tag}"));
    let dir = scratch.path();
    let path = dir.join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    let bc = llvm_assemble(&path);
    match bc {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {tag}: {why}"),
    }
}

/// `air.is_uniform` is Metal's `uniform<T>` assertion. The frontend feeds its result to
/// `llvm.assume` (directly, or through a phi the assume consumes); decode drops the assume, so
/// the result has no use left but that phi, and the asserted `true` stands for it. Such a kernel
/// selects `simd.assumed_uniform` once per call, emits no subgroup instruction, leaves the simd
/// class `None` (so it compiles and passes L3 on every committed profile, those that cannot pin
/// 32 lanes included), and runs exactly. A float assertion (`uniform<half>`, `uniform<float4>`)
/// is the same assertion.
#[test]
fn uniform_assertions_feeding_an_assume_are_true_and_need_no_subgroup() {
    let direct =
        "  %u = tail call i1 @air.is_uniform.i32(i32 %1)\n  tail call void @llvm.assume(i1 %u)\n";
    let through_phi = "  %c = icmp ult i32 %1, 8\n  br i1 %c, label %a, label %b\na:\n  %ua = tail call i1 @air.is_uniform.i32(i32 %1)\n  br label %j\nb:\n  %ub = tail call i1 @air.is_uniform.i32(i32 0)\n  br label %j\nj:\n  %u = phi i1 [ %ua, %a ], [ %ub, %b ]\n  tail call void @llvm.assume(i1 %u)\n";
    let float = "  %h = uitofp i32 %1 to half\n  %uh = tail call i1 @air.is_uniform.f16(half %h)\n  tail call void @llvm.assume(i1 %uh)\n  %f = uitofp i32 %1 to float\n  %v = insertelement <4 x float> zeroinitializer, float %f, i32 0\n  %uv = tail call i1 @air.is_uniform.v4f32(<4 x float> %v)\n  tail call void @llvm.assume(i1 %uv)\n";
    for (tag, body, calls) in [
        ("direct", direct, 1u32),
        ("phi", through_phi, 2),
        ("float", float, 2),
    ] {
        let Some(bc) = uniform_kernel(tag, body) else {
            return;
        };
        for (stem, p) in committed_profiles().expect("profiles") {
            let a = compile(&bc, "uniform_k", &p).unwrap_or_else(|e| panic!("{tag} {stem}: {e}"));
            assert_eq!(
                a.strategies
                    .entries
                    .get("simd.assumed_uniform")
                    .map(|e| e.uses),
                Some(calls),
                "{tag} {stem}: {:?}",
                a.strategies.entries
            );
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{tag} {stem}: L3: {e}"));
            assert!(
                !spirv_dis(&words).contains("OpGroupNonUniform"),
                "{tag} {stem}"
            );
        }
        let p = moltenvk();
        let (plan, m) = typed_module(&bc, "uniform_k", &p).expect("plan");
        assert_eq!(plan.simd.0, SimdClass::None, "{tag}");
        for local in [[32, 1, 1], [16, 1, 1]] {
            let n = local[0] as usize;
            assert_eq!(
                run_all(&plan, &m, local, SubgroupSize::W32)[..n],
                vec![7; n][..],
                "{tag} {local:?}"
            );
        }
    }
}

/// The kernels of `engine/simd_masks`.
const MASK_KERNELS: [&str; 4] = [
    "mask_quad_ballot_k",
    "mask_quad_ballot_divergent_k",
    "mask_simd_active_k",
    "mask_simd_active_divergent_k",
];

/// The expected `out[t]` of each `simd_masks` kernel in a threadgroup of `n` threads (see the
/// fixture's MSL): a quad ballot's bit `j` is quad lane `j`, and a simdgroup's active mask (whose
/// upper half is folded in, zero) has bit `i` for each active lane `i` of the simdgroup.
fn mask_expected(kernel: &str, n: u32, t: u32) -> u32 {
    let quad = (t & !3)..((t & !3) + 4).min(n);
    let simd = (t & !31)..((t & !31) + 32).min(n);
    let ballot = |active: &dyn Fn(u32) -> bool| {
        quad.clone()
            .filter(|&u| active(u) && u % 3 == 0)
            .fold(0u32, |a, u| a | (1 << (u & 3)))
    };
    let mask = |active: &dyn Fn(u32) -> bool| {
        simd.clone()
            .filter(|&u| active(u))
            .fold(0u32, |a, u| a | (1 << (u & 31)))
    };
    match kernel {
        "mask_quad_ballot_k" => ballot(&|_| true),
        "mask_quad_ballot_divergent_k" if t % 7 == 2 => 99,
        // Metal's backend speculates the branch's arm (`air::canon::speculate`): a lane that skips
        // it votes too (the M3 Max, macOS 27.0.1, answers 2 on thread 8, the skipping lane 9's).
        "mask_quad_ballot_divergent_k" => ballot(&|_| true),
        "mask_simd_active_k" => mask(&|_| true),
        "mask_simd_active_divergent_k" if t & 31 < 3 => 1,
        "mask_simd_active_divergent_k" => mask(&|u| u & 31 >= 3),
        other => panic!("no expectation for {other}"),
    }
}

/// `quad_ballot` and `simd_active_threads_mask` (Apple's `air.quad_ballot` and
/// `air.simd_active_threads_mask.i64`) give Metal's masks in the `Direct` tier at 32 lanes and
/// the `Cluster32` tier at 64, uniform and divergent, in both scheduling orders.
#[test]
fn quad_ballots_and_simd_active_masks_run_in_every_subgroup_tier() {
    let Some(bc) = assemble("simd_masks") else {
        return;
    };
    let runs: [(DeviceProfile, Tier, SubgroupSize, &[[u32; 3]]); 2] = [
        (
            moltenvk(),
            Tier::Direct,
            SubgroupSize::W32,
            &[[32, 1, 1], [64, 1, 1], [8, 8, 1]],
        ),
        (
            wave64(),
            Tier::Cluster32,
            SubgroupSize::W64,
            &[[64, 1, 1], [128, 1, 1]],
        ),
    ];
    for (p, tier, lanes, locals) in runs {
        for kernel in MASK_KERNELS {
            let (plan, m) =
                typed_module(&bc, kernel, &p).unwrap_or_else(|e| panic!("{kernel}: {e}"));
            assert_eq!(plan.simd.1, tier, "{kernel}");
            let a = compile(&bc, kernel, &p).unwrap_or_else(|e| panic!("{kernel}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{kernel}: L3: {e}"));
            for &local in locals {
                let n: u32 = local.iter().product();
                let out = run_all(&plan, &m, local, lanes);
                for (t, got) in out.iter().enumerate() {
                    let want = mask_expected(kernel, n, t as u32);
                    assert_eq!(*got, want, "{kernel} {local:?} {lanes:?} thread {t}");
                }
            }
        }
    }
}

/// A fragment's `[[thread_index_in_quadgroup]]` is its subgroup lane's low two bits where the
/// profile has fragment subgroups that hold whole quads (Vulkan's quad scope: four adjacent lanes
/// from a multiple of 4, in a fragment shader the 2x2 pixels in Metal's order), and the pixel's
/// place in its aligned 2x2 block, read from `FragCoord`, where it has none. On every committed
/// profile the function compiles and passes L3: through `SubgroupLocalInvocationId` exactly where
/// the fragment stage's lane has a tier, and elsewhere through `FragCoord` with no subgroup
/// capability.
#[test]
fn a_fragment_quad_lane_is_its_subgroup_lane_or_its_place_in_the_pixel_quad() {
    let Some(bc) = assemble("simd_masks") else {
        return;
    };
    let (mut by_lane, mut by_position) = (0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        let quad = subgroup::tier(
            &SimdClass::LaneArithmetic,
            Stage::Fragment,
            &p.fields().subgroup,
        );
        let a = compile(&bc, "quad_lane_f", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let text = spirv_dis(&words);
        assert!(text.contains("OpBitwiseAnd"), "{stem}: the lane's low bits");
        if quad.is_ok() {
            assert!(
                text.contains("SubgroupLocalInvocationId"),
                "{stem}: the lane"
            );
            by_lane += 1;
        } else {
            assert!(text.contains("BuiltIn FragCoord"), "{stem}: the pixel");
            assert!(
                text.contains("OpConvertFToU"),
                "{stem}: the pixel's integer part"
            );
            assert!(text.contains("OpShiftLeftLogical"), "{stem}: the row's bit");
            assert!(
                !text.contains("SubgroupLocalInvocationId") && !text.contains("GroupNonUniform"),
                "{stem}: no subgroup"
            );
            by_position += 1;
        }
    }
    assert!(by_lane > 0 && by_position > 0, "{by_lane} {by_position}");
}

/// A fragment's `[[thread_index_in_quadgroup]]` asks for fragment subgroups and not the quad
/// class: Vulkan's quad scope is four adjacent subgroup lanes from a multiple of 4 wherever the
/// stage has subgroups (9.27.9), whatever operation classes it lists. On MoltenVK's description
/// without the quad class, `quad_lane_f` reads `SubgroupLocalInvocationId` and declares no quad
/// capability; with the fragment stage cleared from `subgroupSupportedStages`, it reads the pixel's
/// place in its 2x2 block from `FragCoord` and declares no subgroup capability.
#[test]
fn a_fragment_quad_lane_needs_fragment_subgroups_and_no_quad_class() {
    let Some(bc) = assemble("simd_masks") else {
        return;
    };
    let text = |p: &DeviceProfile| {
        let a = compile(&bc, "quad_lane_f", p).expect("compile");
        let (_, words) = link_and_validate(&a, p).expect("valid");
        spirv_dis(&words)
    };
    let lane = text(&moltenvk_without_quads());
    assert!(lane.contains("SubgroupLocalInvocationId"), "the lane");
    assert!(!lane.contains("GroupNonUniformQuad"), "no quad class");
    let mut desc = crate::pipeline::testing::description("moltenvk-m3").expect("description");
    desc.subgroup.supported_stages = crate::vk::ShaderStageFlags::COMPUTE;
    let p = Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone();
    let parity = text(&p);
    assert!(parity.contains("OpShiftLeftLogical"), "the row's bit");
    assert!(
        !parity.contains("SubgroupLocalInvocationId") && !parity.contains("GroupNonUniform"),
        "no subgroup"
    );
}

/// The owned fixture `gsm2_fragment_lanes`. A fragment's `[[thread_index_in_simdgroup]]`, read as a
/// `uint` or `ushort` parameter or as a Metal 3.1 program-scope `uint`, and beside the shuffles and
/// ballot of `fragment_lane_shuffles`, is the lane of its tier's 32-lane simdgroup, over every
/// committed profile and the wave64-only device ([`wave64`], the shape of AMD GCN):
/// - on every profile whose fragment stage runs 32-lane subgroups (`Tier::Direct`), or 64- or
///   128-lane ones split into 32-lane clusters (`Tier::Cluster32`, the wave64 device: the lane is
///   the subgroup lane's low five bits) it records `PrecisionNote::FragmentSimdgroupGrouping`;
/// - where the stage's subgroups are narrower than 32 (`Tier::PartialFragment`) it is refused
///   `SimdWidth`, needing what the stage lacks for 32 lanes; where the stage has no
///   subgroup tier, that refusal (`SubgroupOperations`);
/// - `fragment_lane_shuffles` on a 32-lane stage without `shaderQuadControl` is refused needing
///   it: its shuffles and ballot count Metal's helpers, which only full quads give.
///
/// Each compiled function passes L3 and reads `SubgroupLocalInvocationId`. A
/// `[[threads_per_simdgroup]]` parameter is 32 on every profile, with no subgroup capability and no
/// note.
#[test]
fn a_fragment_simdgroup_lane_is_the_lane_of_a_32_lane_simdgroup_where_the_tier_gives_one() {
    use crate::device::subgroup::width_needs;
    use crate::error::{Capability, Needs};
    let Some(bc) = assemble("gsm2_fragment_lanes") else {
        return;
    };
    let note = PrecisionNote::FragmentSimdgroupGrouping;
    let lane = OpBits::BASIC;
    let shuffles = lane.union(OpBits::BALLOT).union(OpBits::SHUFFLE);
    let (mut noted, mut narrow, mut clustered) = (0, 0, 0);
    let profiles = committed_profiles().expect("profiles");
    for (stem, p) in profiles
        .into_iter()
        .chain([("wave64".to_owned(), wave64())])
    {
        let model = &p.fields().subgroup;
        for (entry, ops) in [
            ("fragment_lane", lane),
            ("fragment_lane_ushort", lane),
            ("fragment_global_lane", lane),
            ("fragment_lane_shuffles", shuffles),
        ] {
            let tier = subgroup::tier(&SimdClass::CrossLane(ops), Stage::Fragment, model);
            match (compile(&bc, entry, &p), &tier) {
                (Ok(a), Ok(t @ (Tier::Direct | Tier::Cluster32))) => {
                    assert!(a.precision.contains(&note), "{stem} {entry}: the note");
                    noted += 1;
                    let (_, words) = link_and_validate(&a, &p)
                        .unwrap_or_else(|e| panic!("{stem} {entry}: L3: {e}"));
                    let text = spirv_dis(&words);
                    assert!(
                        text.contains("BuiltIn SubgroupLocalInvocationId"),
                        "{stem} {entry}: the lane"
                    );
                    if *t == Tier::Cluster32 {
                        assert!(
                            text.contains("OpBitwiseAnd"),
                            "{stem} {entry}: the low bits"
                        );
                        clustered += 1;
                    }
                }
                // Shuffles and a ballot count the helpers Metal runs, which a profile without
                // `shaderQuadControl` cannot give.
                (Err(Error::Unsupported(u)), Ok(Tier::Direct | Tier::Cluster32))
                    if ops == shuffles && !model.quad_control =>
                {
                    assert_eq!(
                        (u.feature, u.needs),
                        (
                            Feature::SubgroupOperations,
                            Needs::AnyOf(vec![vec![Capability::Feature(
                                VkFeature::ShaderQuadControl
                            )]])
                        ),
                        "{stem} {entry}"
                    );
                }
                (Err(Error::Unsupported(u)), Ok(Tier::PartialFragment)) => {
                    let needs = Needs::AnyOf(vec![width_needs(
                        Stage::Fragment,
                        model.stage(Stage::Fragment),
                    )]);
                    assert_eq!(
                        (u.feature, u.needs),
                        (Feature::SimdWidth, needs),
                        "{stem} {entry}"
                    );
                    narrow += 1;
                }
                (Err(Error::Unsupported(u)), Err(t)) => {
                    assert_eq!(u.feature, t.feature, "{stem} {entry}: the tier's refusal");
                }
                (r, t) => panic!("{stem} {entry}: {:?} on tier {t:?}", r.map(|_| ())),
            }
        }
        let a = compile(&bc, "fragment_simd_width", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(!a.precision.contains(&note), "{stem}: the width's note");
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let text = spirv_dis(&words);
        assert!(
            !text.contains("GroupNonUniform") && !text.contains("SubgroupLocalInvocationId"),
            "{stem}: the width reads no subgroup"
        );
    }
    assert!(
        noted > 0 && narrow > 0 && clustered > 0,
        "noted {noted}, narrow {narrow}, clustered {clustered}"
    );
}

/// Kernel `group_k(device float *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]])`
/// storing `out[t] = <call>(float(t)<extra>)`, the call carrying `flags`, assembled from a
/// scratch file.
fn float_group_kernel(tag: &str, call: &str, flags: &str, extra: &str) -> Option<Vec<u8>> {
    let extra_ty = if extra.is_empty() { "" } else { ", i16" };
    let text = format!(
        "{HEADER}define void @group_k(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, i32 noundef %1) {{\nentry:\n  \
         %x = uitofp i32 %1 to float\n  %s = tail call {flags}float @air.{call}.f32(float %x{extra})\n  \
         %e = zext i32 %1 to i64\n  %p = getelementptr inbounds float, ptr addrspace(1) %0, i64 %e\n  \
         store float %s, ptr addrspace(1) %p, align 4\n  ret void\n}}\n\n\
         declare float @air.{call}.f32(float{extra_ty})\n\n\
         !air.kernel = !{{!9}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\
         !9 = !{{ptr @group_k, !10, !11}}\n!10 = !{{}}\n!11 = !{{!12, !13}}\n\
         !12 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"out\"}}\n\
         !13 = !{{i32 1, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
         !17 = !{{i32 2, i32 8, i32 0}}\n!18 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    );
    let scratch = Scratch::new(&format!("m2v-engine-float-group-{tag}"));
    let dir = scratch.path();
    let path = dir.join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    let bc = llvm_assemble(&path);
    match bc {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {tag}: {why}"),
    }
}

/// Whether `words` declares `OpExecutionMode <entry> SignedZeroInfNanPreserve <width>`.
pub(super) fn declares_signed_zero_inf_nan(words: &[u32], width: u32) -> bool {
    let mut i = 5;
    while let Some(w) = words.get(i) {
        let len = (w >> 16) as usize;
        assert!(len > 0 && i + len <= words.len(), "malformed module");
        if w & 0xFFFF == crate::spv::Op::ExecutionMode as u32
            && len == 4
            && words[i + 2] == crate::spv::ExecutionMode::SignedZeroInfNanPreserve as u32
            && words[i + 3] == width
        {
            return true;
        }
        i += len;
    }
    false
}

/// A simdgroup or quad sum, prefix sum, minimum, or maximum of floats is float arithmetic on every
/// tier (the subgroup instructions, and the emulated tier's own adds, minima, and maxima, whose
/// `-0` identity keeps a sum's sign only where signed zeros are preserved). Without all of `nnan`,
/// `ninf`, and `nsz` on the call its entry declares `SignedZeroInfNanPreserve 32` where the profile
/// supports it and notes `DeviceSignedZeroInfNan` where it does not; a `fast` call needs neither,
/// and neither does a shuffle, which moves bits and computes nothing. Each profile's tier is its
/// simdgroup kernels' and its quad kernels' (lavapipe takes its quads from its 8-lane subgroups,
/// `SimdPlan::quad_free`).
#[test]
fn float_group_arithmetic_without_fast_flags_keeps_signed_zeros() {
    let profiles = [
        ("moltenvk-m3", moltenvk(), Tier::Direct, Tier::Direct),
        ("wave64", wave64(), Tier::Cluster32, Tier::Cluster32),
        (
            "lavapipe",
            profile("lavapipe").expect("profile"),
            Tier::Emulated,
            Tier::Direct,
        ),
        (
            "runtime-floor",
            profile("runtime-floor").expect("profile"),
            Tier::Emulated,
            Tier::Emulated,
        ),
    ];
    let arithmetic = [
        "simd_sum",
        "simd_prefix_inclusive_sum",
        "simd_prefix_exclusive_sum",
        "simd_min",
        "simd_max",
        "quad_sum",
        "quad_min",
        "quad_max",
    ];
    let mut kernels = Vec::new();
    for call in arithmetic {
        // `nnan ninf` and `ninf nsz` each lack one flag: they still keep signed zeros.
        for (flags, needs) in [
            ("", true),
            ("fast ", false),
            ("nnan ninf nsz ", false),
            ("nnan ninf ", true),
            ("ninf nsz ", true),
        ] {
            let tag = format!("{call}-{}", flags.trim().replace(' ', "-"));
            let Some(bc) = float_group_kernel(&tag, call, flags, "") else {
                return;
            };
            kernels.push((tag, bc, needs, call.starts_with("quad_")));
        }
    }
    for call in ["simd_shuffle", "quad_shuffle"] {
        let Some(bc) = float_group_kernel(call, call, "", ", i16 1") else {
            return;
        };
        kernels.push((call.to_string(), bc, false, call.starts_with("quad_")));
    }
    let (mut declared, mut noted) = (0, 0);
    for (stem, p, simd_tier, quad_tier) in &profiles {
        let supported = p.fields().float_controls.f32.signed_zero_inf_nan_preserve;
        for (tag, bc, needs, quad) in &kernels {
            let (a, plan, _) =
                compile_kept(bc, "group_k", p).unwrap_or_else(|e| panic!("{stem} {tag}: {e}"));
            let tier = if *quad { quad_tier } else { simd_tier };
            assert_eq!(plan.simd.1, *tier, "{stem} {tag}");
            let (_, words) =
                link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem} {tag}: {e}"));
            let mode = declares_signed_zero_inf_nan(&words, 32);
            let note = a.precision.contains(&PrecisionNote::DeviceSignedZeroInfNan);
            assert_eq!(mode, *needs && supported, "{stem} {tag}: the mode");
            assert_eq!(note, *needs && !supported, "{stem} {tag}: the note");
            declared += usize::from(mode);
            noted += usize::from(note);
        }
    }
    assert!(
        declared > 0 && noted > 0,
        "{declared} declared, {noted} noted"
    );
}

/// A vertex function's relative shuffles and fill read a lane past the draw's vertex count through
/// the ballot of the live lanes, so no shuffle names an inactive invocation. Each vertex is a
/// subgroup of its own on the interpreter, which traps a shuffle from an inactive lane:
/// `gsm2_vertex_votes_shifts`' shifts keep their own value for the shuffle up by 3 at lane 0, and
/// the shuffle down by 5 and the fill up by 2 (from lanes 5 and 30, past the draw) run and write a
/// word, which is not promised (a thread reads only from an active thread, MSL 4.1 section
/// 6.10.2), on RADV's `Cluster32` vertex stage, NVIDIA's `Direct` one, and MoltenVK's unlisted one
/// (the lane at entry).
#[test]
fn vertex_lane_reads_past_the_draw_name_no_inactive_lane() {
    let Some(bc) = assemble("gsm2_vertex_votes_shifts") else {
        return;
    };
    let entry = "simd_shifts_in_a_vertex_function";
    let n = 5u32;
    let input: Vec<f32> = (0..n).map(|v| 1.0 + 0.5 * v as f32).collect();
    for (stem, tier, lanes) in [
        ("amd-780m-radv", Tier::Cluster32, SubgroupSize::W64),
        ("nvidia-rtx5080-laptop", Tier::Direct, SubgroupSize::W32),
    ] {
        let p = profile(stem).expect("profile");
        let (a, plan, m) = compile_kept(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(plan.simd.1, tier, "{stem}");
        assert_eq!(plan.families.simd.partly_live.len(), 3, "{stem}");
        let buffers = [
            input
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
            vec![0xAB; 12 * n as usize],
        ]
        .into_iter()
        .enumerate()
        .map(|(i, bytes)| Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Vertex,
                kind: ResourceKind::Buffer,
                index: i as u32,
            }),
            address: None,
            bytes,
        })
        .collect();
        let res = Resources {
            buffers,
            push: vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
            spec: BTreeMap::new(),
        };
        let res = super::identity_harness::bind(&m, res, &Default::default());
        for order in [Order::Forward, Order::Reverse] {
            let cfg = Config {
                workgroups: [n, 1, 1],
                subgroup: lanes,
                order,
                ..Config::default()
            };
            let out = run(&m, &cfg, res.clone())
                .unwrap_or_else(|e| panic!("{stem} {order:?}: {e}"))
                .buffers;
            let got: Vec<u32> = out[1]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            for (v, x) in input.iter().enumerate() {
                assert_eq!(got[3 * v], x.to_bits(), "{stem} {order:?} vertex {v}");
                assert!(
                    got[3 * v + 1..3 * v + 3].iter().all(|&w| w != 0xABAB_ABAB),
                    "{stem} {order:?} vertex {v}: written"
                );
            }
        }
    }
}

/// A fragment function whose group operations read, combine, or count other lanes declares
/// `RequireFullQuadsKHR` on every committed profile with `shaderQuadControl`, needs that feature,
/// reads every lane of its quad by quad broadcasts with no quad vote, each of these functions'
/// operations running in a block every invocation executes, so its quads are whole, and every
/// other lane of its simdgroup (`fragment_simd_fills`) by a shuffle through the ballot of the live
/// lanes (a simdgroup may lack a lane); a profile without it
/// (`moltenvk-m3`) whose stage has the classes refuses the function, needing the feature. A
/// fragment that only reads its quad lane (`simd_masks`' `quad_lane_f`) declares no such mode and
/// needs no such feature anywhere.
#[test]
fn fragment_group_operations_run_full_quads() {
    use crate::error::{Capability, Unsupported};
    let (Some(quads), Some(masks)) = (assemble("gsm2_quad_ops"), assemble("simd_masks")) else {
        return;
    };
    let (mut full, mut refused) = (0, 0);
    for (name, p) in committed_profiles().expect("profiles") {
        let control = p.fields().subgroup.quad_control;
        for entry in [
            "fragment_quad_fills",
            "fragment_quad_fills_and_rotations",
            "fragment_simd_fills",
            "fragment_quad_scans",
        ] {
            match compile(&quads, entry, &p) {
                Ok(a) => {
                    assert!(control, "{entry} on {name}");
                    assert!(
                        a.requirements
                            .features
                            .contains(&VkFeature::ShaderQuadControl),
                        "{entry} on {name}"
                    );
                    let (_, words) = link_and_validate(&a, &p).expect("valid");
                    let text = spirv_dis(&words);
                    let count = |op: &str| text.lines().filter(|l| l.contains(op)).count();
                    assert!(
                        text.contains("RequireFullQuadsKHR")
                            && text.contains("OpCapability QuadControlKHR")
                            && count("OpGroupNonUniformQuadAnyKHR") == 0
                            && !text.contains("OpGroupNonUniformQuadSwap"),
                        "{entry} on {name}"
                    );
                    full += 1;
                }
                // Without the feature the function is refused: needing it, or, where the stage
                // lacks the classes its tier needs, as before.
                Err(Error::Unsupported(u)) if !control => {
                    let want = Unsupported::needs(
                        Feature::SubgroupOperations,
                        Capability::Feature(VkFeature::ShaderQuadControl),
                    );
                    refused += usize::from((u.feature, u.needs) == (want.feature, want.needs));
                }
                Err(e) => panic!("{entry} on {name}: {e}"),
            }
        }
        if let Ok(a) = compile(&masks, "quad_lane_f", &p) {
            assert!(
                !a.requirements
                    .features
                    .contains(&VkFeature::ShaderQuadControl),
                "quad_lane_f on {name}"
            );
            let (_, words) = link_and_validate(&a, &p).expect("valid");
            assert!(
                !spirv_dis(&words).contains("RequireFullQuadsKHR"),
                "quad_lane_f on {name}"
            );
        }
    }
    assert!(full >= 4 * 10, "{full} fragment functions with full quads");
    assert!(
        refused > 0,
        "no profile refused a fragment function for quad control"
    );
}

/// A fragment's quad reduction reads its quad through quad instructions alone, which Vulkan runs
/// over the quad's helpers in every entry (section 9.31): on every committed profile with
/// `shaderQuadControl`, `fragment_quad_bitwise`'s AND, OR and XOR and its quad prefix sum, in one
/// block every invocation executes, where each quad is whole, read the four lanes of each of their
/// two values by `OpGroupNonUniformQuadBroadcast`, 8 in all, with no quad vote and no ballot. A
/// kernel's quad reductions (`quad_bitwise`), whose quads hold no helpers, keep the active lanes'
/// word and take no quad vote.
#[test]
fn fragment_quad_reductions_read_their_quads_by_quad_instructions() {
    let Some(quads) = assemble("gsm2_quad_ops") else {
        return;
    };
    let count = |text: &str, op: &str| text.lines().filter(|l| l.contains(op)).count();
    let mut fragments = 0;
    for (name, p) in committed_profiles().expect("profiles") {
        if !p.fields().subgroup.quad_control {
            continue;
        }
        let a = compile(&quads, "fragment_quad_bitwise", &p).expect("compile");
        let (_, words) = link_and_validate(&a, &p).expect("valid");
        let text = spirv_dis(&words);
        assert_eq!(
            [
                count(&text, "OpGroupNonUniformQuadAnyKHR"),
                count(&text, "OpGroupNonUniformQuadBroadcast"),
                count(&text, "OpGroupNonUniformBallot "),
            ],
            [0, 8, 0],
            "fragment_quad_bitwise on {name}"
        );
        fragments += 1;
        if let Ok(a) = compile(&quads, "quad_bitwise", &p) {
            let (_, words) = link_and_validate(&a, &p).expect("valid");
            let text = spirv_dis(&words);
            assert_eq!(
                count(&text, "OpGroupNonUniformQuadAnyKHR"),
                0,
                "quad_bitwise on {name}"
            );
        }
    }
    assert!(fragments > 0, "no committed profile has quad control");
}

/// A fragment that writes its quad's `quad_any` and `quad_all` of a predicate of its position.
const FRAGMENT_QUAD_VOTES: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x i32> @quad_votes(<4 x float> %pos) {
entry:
  %xy = shufflevector <4 x float> %pos, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %p = call <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float> %xy)
  %x = extractelement <2 x i32> %p, i64 0
  %y = extractelement <2 x i32> %p, i64 1
  %right = icmp ugt i32 %x, %y
  %left = icmp ule i32 %x, %y
  %any = call i1 @air.quad_any(i1 %right)
  %all = call i1 @air.quad_all(i1 %left)
  %a = zext i1 %any to i32
  %b = zext i1 %all to i32
  %o0 = insertelement <4 x i32> <i32 0, i32 0, i32 0, i32 1>, i32 %a, i64 0
  %o = insertelement <4 x i32> %o0, i32 %b, i64 1
  ret <4 x i32> %o
}

declare <2 x i32> @air.convert.u.v2i32.f.v2f32(<2 x float>)
declare i1 @air.quad_any(i1)
declare i1 @air.quad_all(i1)

!air.fragment = !{!0}
!0 = !{ptr @quad_votes, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4"}
!3 = !{!4}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
"#;

/// A fragment's quad votes are Vulkan's quad votes, which it runs over the quad's helpers in every
/// entry (section 9.31): on every committed profile with `shaderQuadControl`, [`FRAGMENT_QUAD_VOTES`]
/// holds one `OpGroupNonUniformQuadAllKHR`, one `OpGroupNonUniformQuadAnyKHR` and no ballot. A
/// kernel's quad votes (`a3_quad_votes_divergent`), whose quads hold no helpers, take no quad vote
/// instruction.
#[test]
fn fragment_quad_votes_are_quad_vote_instructions() {
    let fragment = match metal2vulkan_devtools::llvm_assemble_text(FRAGMENT_QUAD_VOTES) {
        Ok(bitcode) => bitcode,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected quad_votes: {why}"),
    };
    let Some(kernel) = assemble("a3_quad_votes_divergent") else {
        return;
    };
    let count = |text: &str, op: &str| text.lines().filter(|l| l.contains(op)).count();
    let mut fragments = 0;
    for (name, p) in committed_profiles().expect("profiles") {
        if !p.fields().subgroup.quad_control {
            continue;
        }
        let a = compile(&fragment, "quad_votes", &p).expect("compile");
        let (_, words) = link_and_validate(&a, &p).expect("valid");
        let text = spirv_dis(&words);
        assert_eq!(
            [
                count(&text, "OpGroupNonUniformQuadAllKHR"),
                count(&text, "OpGroupNonUniformQuadAnyKHR"),
                count(&text, "OpGroupNonUniformBallot "),
            ],
            [1, 1, 0],
            "quad_votes on {name}"
        );
        fragments += 1;
        if let Ok(a) = compile(&kernel, "a3_quad_votes_divergent", &p) {
            let (_, words) = link_and_validate(&a, &p).expect("valid");
            let text = spirv_dis(&words);
            assert_eq!(
                [
                    count(&text, "OpGroupNonUniformQuadAllKHR"),
                    count(&text, "OpGroupNonUniformQuadAnyKHR"),
                ],
                [0, 0],
                "a3_quad_votes_divergent on {name}"
            );
        }
    }
    assert!(fragments > 0, "no committed profile has quad control");
}

/// A fragment's quad operations read their quad through quad instructions alone, which Vulkan
/// runs over the quad's helpers in every entry (section 9.31), and the operations of one block
/// share their votes and lanes. Where every invocation executes the block, each quad is whole and
/// they take no vote: on every committed profile with `shaderQuadControl`, `fragment_quad_scans`
/// (a product and two prefix scans of one value and a first lane's broadcast of another) reads 5
/// lanes by `OpGroupNonUniformQuadBroadcast`, the value's four and the other's lane 0;
/// `fragment_helper_threads` (two ballots and the active mask) reads none and gathers each ballot
/// by 2 `OpGroupNonUniformQuadSwap`, its mask a constant; `fragment_quad_fills` (four fills of one
/// data value and one fill value) and `fragment_quad_fills_and_rotations` (two fills and two
/// rotations of the same values) read 8 lanes. Under a branch on the pixel, a quad may not be
/// whole: `fragment_quad_ops_divergent` (a product and two prefix scans of one value, and an OR of
/// another) asks `OpGroupNonUniformQuadAnyKHR` 4 times, once for each quad lane, and reads 8 lanes.
/// `fragment_quad_first_in_a_speculated_arm`'s arm is speculated as Metal's backend speculates it
/// (`air::canon::speculate`), so its first lane's broadcast runs in its branch's block, which every
/// invocation executes, and reads lane 0 by one `OpGroupNonUniformQuadBroadcast`, as Metal answers
/// lane 0 whether that lane takes the arm or not. None holds a ballot. A
/// kernel's quad scans (`quad_float_scans`), whose quads hold no helpers, take no quad vote.
#[test]
fn fragment_quad_operations_read_their_quads_by_quad_instructions() {
    let (Some(quads), Some(helpers)) = (assemble("gsm2_quad_ops"), assemble("gsm2_helper_threads"))
    else {
        return;
    };
    let count = |text: &str, op: &str| text.lines().filter(|l| l.contains(op)).count();
    let mut fragments = 0;
    for (name, p) in committed_profiles().expect("profiles") {
        if !p.fields().subgroup.quad_control {
            continue;
        }
        for (bc, entry, votes, reads, swaps) in [
            (&quads, "fragment_quad_scans", 0, 5, 0),
            (&helpers, "fragment_helper_threads", 0, 0, 4),
            (&quads, "fragment_quad_fills", 0, 8, 0),
            (&quads, "fragment_quad_fills_and_rotations", 0, 8, 0),
            (&quads, "fragment_quad_ops_divergent", 4, 8, 0),
            (&quads, "fragment_quad_first_in_a_speculated_arm", 0, 1, 0),
        ] {
            let a = compile(bc, entry, &p).expect("compile");
            let (_, words) = link_and_validate(&a, &p).expect("valid");
            let text = spirv_dis(&words);
            assert_eq!(
                [
                    count(&text, "OpGroupNonUniformQuadAnyKHR"),
                    count(&text, "OpGroupNonUniformQuadBroadcast"),
                    count(&text, "OpGroupNonUniformQuadSwap"),
                    count(&text, "OpGroupNonUniformBallot "),
                ],
                [votes, reads, swaps, 0],
                "{entry} on {name}"
            );
        }
        fragments += 1;
        if let Ok(a) = compile(&quads, "quad_float_scans", &p) {
            let (_, words) = link_and_validate(&a, &p).expect("valid");
            let text = spirv_dis(&words);
            assert_eq!(
                count(&text, "OpGroupNonUniformQuadAnyKHR"),
                0,
                "quad_float_scans on {name}"
            );
        }
    }
    assert!(fragments > 0, "no committed profile has quad control");
}

/// MoltenVK 1.4.2 drops `VK_KHR_shader_quad_control` (`shaderQuadControl`) on Apple's GPUs. The
/// committed `moltenvk-m3` description, a capture of 1.4.2 that states neither the feature nor
/// its extension, refuses each fragment function whose group operations observe other lanes,
/// needing the feature.
#[test]
fn a_device_without_quad_control_refuses_full_quads() {
    use crate::error::{Capability, Unsupported};
    let Some(quads) = assemble("gsm2_quad_ops") else {
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/moltenvk-m3.json");
    let text = std::fs::read_to_string(&path).expect("read the MoltenVK description");
    let desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
    assert!(!desc.features.contains(&VkFeature::ShaderQuadControl));
    assert!(!desc.extensions.contains(&VkExtension::KhrShaderQuadControl));
    let without = Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone();
    assert!(!without.fields().subgroup.quad_control);
    let want = Unsupported::needs(
        Feature::SubgroupOperations,
        Capability::Feature(VkFeature::ShaderQuadControl),
    );
    for entry in [
        "fragment_quad_fills",
        "fragment_quad_fills_and_rotations",
        "fragment_simd_fills",
        "fragment_quad_scans",
    ] {
        match compile(&quads, entry, &without) {
            Err(Error::Unsupported(u)) => assert_eq!(
                (&u.feature, &u.needs),
                (&want.feature, &want.needs),
                "{entry}"
            ),
            other => panic!("{entry} without the feature: {:?}", other.map(|_| ())),
        }
    }
}

/// Bitcode of the generated kernel `name` over `body`, whose arguments are the `uint` buffer `%out`
/// and the thread's linear index `%t`, with the globals and declarations `outside`.
fn index_kernel(name: &str, outside: &str, body: &str) -> Option<Vec<u8>> {
    let text = format!(
        r#"target triple = "air64_v28-apple-macosx26.0.0"

{outside}
define void @{name}(ptr addrspace(1) %out, i32 %t) {{
  %ti = zext i32 %t to i64
  %to = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %ti
{body}  store i32 %v, ptr addrspace(1) %to, align 4
  ret void
}}
!air.kernel = !{{!0}}
!air.version = !{{!5}}
!air.language_version = !{{!6}}
!0 = !{{ptr @{name}, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!4 = !{{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}}
!5 = !{{i32 2, i32 8, i32 0}}
!6 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    );
    match llvm_assemble_text(&text) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

/// The committed RDNA3 description with a kernel's subgroup sizes from 16 lanes to 64, which the
/// driver may pick from where a pipeline pins none.
fn sixteen_to_64() -> DeviceProfile {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/amd-780m-radv.json");
    let text = std::fs::read_to_string(&path).expect("read the RDNA3 description");
    let widened = text.replace("\"minSubgroupSize\": 32", "\"minSubgroupSize\": 16");
    assert_ne!(widened, text, "the description names minSubgroupSize");
    let desc = DeviceDescription::from_khronos_json(&widened, None).expect("description");
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

/// A quad-only kernel that orders threadgroup memory at `thread_scope_simdgroup`: Metal's simdgroup
/// is 32 threads, which span subgroups where the kernel takes the size the device gives
/// (`SimdPlan::quad_free`), so the barrier's memory scope is the workgroup's there. Where the
/// subgroup is the simdgroup it is the subgroup's.
#[test]
fn a_quad_only_kernel_s_simdgroup_memory_scope_covers_the_simdgroup() {
    let Some(bc) = index_kernel(
        "quad_scope",
        "@words = internal addrspace(3) global [32 x i32] undef, align 4\ndeclare void @air.wg.barrier(i32, i32)\ndeclare i32 @air.quad_shuffle_xor.u.i32(i32, i16)\n",
        r#"  %own = getelementptr inbounds [32 x i32], ptr addrspace(3) @words, i64 0, i64 %ti
  store i32 %t, ptr addrspace(3) %own, align 4
  call void @air.wg.barrier(i32 2, i32 4)
  %u = xor i64 %ti, 16
  %other = getelementptr inbounds [32 x i32], ptr addrspace(3) @words, i64 0, i64 %u
  %w = load i32, ptr addrspace(3) %other, align 4
  %q = call i32 @air.quad_shuffle_xor.u.i32(i32 %w, i16 1)
  %v = add i32 %q, %w
"#,
    ) else {
        return;
    };
    let mut free = 0;
    for (stem, p) in crate::spirv::testing::threadgroup_profiles().expect("profiles") {
        let a = compile(&bc, "quad_scope", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let text = spirv_dis(&words);
        let scopes = super::engine_dispatch::control_barrier_scopes(&text);
        if a.subgroup.varying {
            assert_eq!(scopes, ["%uint_2 %uint_2"], "{stem}\n{text}");
            free += 1;
        }
    }
    assert!(free > 0, "no profile takes the device's own size");
}

/// A quad-only kernel whose votes read the active lanes answers each quad's own vote where the
/// driver may run it at 64 lanes: `quad_any(t == 41)` holds in threads 40 to 43 alone, at the
/// widest size the module's subgroup requirement leaves the device.
#[test]
fn a_quad_vote_is_its_own_quad_s_at_the_widest_subgroup() {
    let Some(bc) = index_kernel(
        "quad_vote",
        "declare i1 @air.quad_any(i1)\n",
        "  %is = icmp eq i32 %t, 41\n  %any = call i1 @air.quad_any(i1 %is)\n  %v = zext i1 %any to i32\n",
    ) else {
        return;
    };
    let p = sixteen_to_64();
    let a = compile(&bc, "quad_vote", &p).expect("compile");
    let (plan, m) = typed_module(&bc, "quad_vote", &p).expect("module");
    let lanes = match (a.subgroup.varying, a.subgroup.size) {
        (true, _) | (_, Some(64)) => SubgroupSize::W64,
        _ => SubgroupSize::W32,
    };
    let out = run_all(&plan, &m, [64, 1, 1], lanes);
    let want: Vec<u32> = (0..64).map(|t| u32::from((40..44).contains(&t))).collect();
    assert_eq!(out, want, "{:?} at {lanes:?}", a.subgroup);
}

/// A quad's shuffle-and-fill by the constant modulo 12, which Metal fills in segments of 16 lanes
/// of the simdgroup (measured on the M3 Max and the M4: `simd::group::constant_fill_width`), reads
/// outside its quad, so its kernel takes 32 lanes, not the size the device gives: thread `t` of
/// each segment reads lane `(t + 13) & 15`, the fill's below 3, the data's from there up.
#[test]
fn a_quad_s_fill_by_a_modulo_past_the_quad_takes_the_simdgroup() {
    let Some(bc) = index_kernel(
        "quad_fill",
        "declare i32 @air.quad_shuffle_and_fill_up.u.i32(i32, i32, i16, i16)\n",
        "  %f = add i32 %t, 1000\n  %v = call i32 @air.quad_shuffle_and_fill_up.u.i32(i32 %t, i32 %f, i16 3, i16 12)\n",
    ) else {
        return;
    };
    let want: Vec<u32> = (0..32u32)
        .map(|t| {
            let source = (t & !15) | ((t + 13) & 15);
            source + if t & 15 < 3 { 1000 } else { 0 }
        })
        .collect();
    for (stem, p) in crate::spirv::testing::threadgroup_profiles().expect("profiles") {
        let (plan, _) =
            typed_module(&bc, "quad_fill", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(!plan.families.simd.quad_free, "{stem}: {:?}", plan.simd);
    }
    let p = profile("lavapipe").expect("lavapipe");
    let (plan, m) = typed_module(&bc, "quad_fill", &p).expect("module");
    assert_eq!(run_all(&plan, &m, [32, 1, 1], SubgroupSize::W8), want);
}

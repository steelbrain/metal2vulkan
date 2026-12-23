//! Dispatch builtins, barriers, and fences end to end.
//!
//! The owned fixture `engine/dispatch_builtins` goes through the whole pipeline: each kernel
//! compiles on the M1 profiles (or is refused exactly where its simd tier is), links, relocates,
//! and passes L3; its artifact carries the dispatch facts and specialization symbols; and its
//! typed module runs on the CPU interpreter with the planner's specialization and push values,
//! for `MultiRegion` 0 and 1 (a `dispatchThreads` edge region). Compute derivatives run on the
//! interpreter's `DerivativeGroupLinearKHR` model. Synthetic kernels pin that each builtin
//! parameter the body reads is derived once in the function's first block, and each push field
//! the plan places is loaded once there, wherever its first use sits. No GPU is used.
//!
//! `llvm-as` assembles the fixture; a missing tool skips visibly.

use std::collections::BTreeMap;

use crate::device::requirements::VkFeature;
use crate::device::subgroup::{self, OpBits, SimdClass, SubgroupRequirement, Tier};
use crate::error::{Capability, Error, Feature, Needs};
use crate::lower::dispatch::{region_bytes, LocalSizeForm};
use crate::lower::select::Plan;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SpecKey, Stage};
use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, profile, typed_module, AssembleError,
    Scratch,
};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources, SubgroupSize, TrapKind};
use crate::spirv::ir::{Inst, StorageClass, Type, TypedModule};
use crate::spirv::testing::{committed_profiles, spirv_dis};

const PROFILES: [&str; 2] = ["moltenvk-m3", "runtime-floor"];

const MARKERS: [&str; 6] = [
    "thread_index_marker",
    "grid_position_marker",
    "group_position_marker",
    "threads_per_grid_marker",
    "groups_per_grid_marker",
    "simdgroup_index_marker",
];

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("dispatch_builtins.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected dispatch_builtins.ll: {why}"),
    }
}

/// One Vulkan dispatch of a kernel: exact local size, group count, and (with `MultiRegion = 1`)
/// the region's `(base, threads_per_grid, nominal size)`.
struct Dispatch {
    local: [u32; 3],
    groups: [u32; 3],
    multi: Option<([u32; 3], [u32; 3], [u32; 3])>,
}

fn single(local: [u32; 3], groups: [u32; 3]) -> Dispatch {
    Dispatch {
        local,
        groups,
        multi: None,
    }
}

/// Word 0 of [`run_words`]' buffer.
fn run_word0(plan: &Plan, m: &TypedModule, d: &Dispatch) -> u32 {
    run_words(plan, m, d, 4)[0]
}

/// Run `m` (planned as `plan`) once in each scheduling order with the planner's values and return
/// buffer 0, of `count` words, which starts zero.
fn run_words(plan: &Plan, m: &TypedModule, d: &Dispatch, count: usize) -> Vec<u32> {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants(d.local));
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("a field in the argument table");
        };
        let o = offset as usize;
        match f.field {
            PushField::DispatchRegion => {
                if let Some((base, threads, l)) = d.multi {
                    let b = region_bytes(base, threads, l).expect("pack");
                    push[o..o + 32].copy_from_slice(&b);
                }
            }
            // A zero residual: buffer 0 is bound at its start.
            PushField::SlotBindOffset(_) => {}
            // Buffer 0's address and length (`identity_harness::bind`).
            other if super::identity_harness::fills(other) => {}
            other => panic!("unexpected push field {other:?}"),
        }
    }
    if d.multi.is_some() {
        spec.insert(SpecKey::MultiRegion, 1);
    }
    let res = Resources {
        buffers: vec![Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0; 4 * count],
        }],
        push,
        spec,
    };
    let res = super::identity_harness::bind(m, res, &BTreeMap::new());
    let [first, second] = [Order::Forward, Order::Reverse].map(|order| {
        let cfg = Config {
            workgroups: d.groups,
            subgroup: SubgroupSize::W32,
            order,
            ..Config::default()
        };
        let out = run(m, &cfg, res.clone()).expect("run");
        let words = out.buffers[0].as_chunks::<4>().0;
        words.iter().copied().map(u32::from_le_bytes).collect()
    });
    assert_eq!(first, second, "order independent");
    first
}

/// Every kernel compiles on every M1 profile where its simd tier exists, links, relocates, and
/// passes L3; the artifact carries the dispatch facts and the specialization symbols of its
/// local-size form. `device_fence_store`'s device-scope `seq_cst` fence lowers too, adding to the
/// device's fence word (`lower::sync::barrier`'s total order).
#[test]
fn dispatch_kernels_compile_link_and_validate() {
    let Some(bc) = fixture() else { return };
    for stem in PROFILES {
        let p = profile(stem).expect(stem);
        let a = compile(&bc, "device_fence_store", &p)
            .unwrap_or_else(|e| panic!("{stem} device_fence_store: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} device_fence_store: {e}"));
        for entry in MARKERS.iter().chain(&["threadgroup_barrier_store"]) {
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            for f in [
                RuntimeFact::ThreadsPerThreadgroup,
                RuntimeFact::LocalSizeLimits,
                RuntimeFact::IndirectGroupCount,
            ] {
                assert!(a.facts.contains(&f), "{stem} {entry}: {f:?}");
            }
            let grid = ["grid_position_marker", "group_position_marker"]
                .iter()
                .chain(&["threads_per_grid_marker", "groups_per_grid_marker"])
                .any(|g| g == entry);
            assert_eq!(
                a.facts.contains(&RuntimeFact::DispatchGrid),
                grid,
                "{stem} {entry}"
            );
            assert_eq!(
                a.interface.declares_spec(SpecKey::MultiRegion),
                grid,
                "{stem} {entry}"
            );
            assert!(!a.interface.declares_spec(SpecKey::FlatLocalSize));
            let region = a
                .interface
                .push
                .fields
                .iter()
                .any(|f| f.field == PushField::DispatchRegion);
            assert_eq!(region, grid, "{stem} {entry}");
        }
    }
}

/// A simdgroup barrier is cross-lane: on every committed profile, the kernel is flattened (`sn`,
/// full subgroups, `LocalSizeConstraint`) exactly where the profile pins 32 lanes for compute, and
/// elsewhere its simdgroups are emulated: no flattening, no subgroup requirement, and the barrier
/// at workgroup scope.
#[test]
fn a_simdgroup_barrier_flattens_or_is_emulated_with_the_tier() {
    let Some(bc) = fixture() else { return };
    let (mut flattened, mut emulated) = (0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        let tier = subgroup::tier(
            &SimdClass::CrossLane(OpBits::BASIC),
            Stage::Kernel,
            &p.fields().subgroup,
        );
        match (compile(&bc, "simdgroup_barrier_marker", &p), tier) {
            (Ok(a), Ok(Tier::Emulated)) => {
                let (_, words) =
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
                assert!(!a.interface.declares_spec(SpecKey::FlatLocalSize), "{stem}");
                assert_eq!(a.subgroup, SubgroupRequirement::NONE, "{stem}");
                // Nothing is exchanged: no scratch.
                assert!(
                    !a.facts
                        .iter()
                        .any(|f| matches!(f, RuntimeFact::SimdgroupEmulation { .. })),
                    "{stem}"
                );
                let text = spirv_dis(&words);
                assert!(
                    text.contains("OpControlBarrier %uint_2 %uint_2"),
                    "{stem}\n{text}"
                );
                emulated += 1;
            }
            (Ok(a), Ok(_)) => {
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
                assert!(a.interface.declares_spec(SpecKey::FlatLocalSize), "{stem}");
                let multiple = a.subgroup.local_size_multiple;
                assert!(multiple >= 32, "{stem}");
                assert!(a
                    .facts
                    .contains(&RuntimeFact::LocalSizeConstraint { multiple }));
                assert!(a.subgroup.full_subgroups, "{stem}");
                flattened += 1;
            }
            (r, t) => panic!("{stem}: compile {r:?} against tier {t:?}"),
        }
    }
    assert!(
        flattened > 0 && emulated > 0,
        "{flattened} flattened, {emulated} emulated"
    );
}

/// The execution and memory scope constants of each `OpControlBarrier` in disassembly `text`, as
/// spirv-dis names them (`%uint_3 %uint_2`: `Subgroup` execution, `Workgroup` memory).
pub(super) fn control_barrier_scopes(text: &str) -> Vec<String> {
    let mut scopes: Vec<String> = (text.lines())
        .filter_map(|l| l.trim().strip_prefix("OpControlBarrier "))
        .map(|rest| {
            rest.split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    scopes.sort();
    scopes
}

/// Assemble the engine fixture `name`, or `None` with a visible skip where `llvm-as` is missing.
fn engine_fixture(name: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(name)) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

/// The simdgroup barrier MSL before 3.2 spells, `air.simdgroup.barrier(mem_threadgroup, 1)`, has
/// the threadgroup's memory scope, so the kernel lowers it as the workgroup barrier
/// (`lower::sync::barrier::workgroup_scope`), as it did when AIR 2.8's operand was read as the
/// execution scope: in `a4_simdgroup_barrier_skipped`, where one simdgroup branches around it, on
/// every committed profile both of the kernel's barriers are `barrier.threadgroup` and
/// `OpControlBarrier(Workgroup, Workgroup, …)`, and the kernel pins no subgroup.
#[test]
fn a_simdgroup_barrier_at_threadgroup_memory_scope_is_the_workgroup_barrier() {
    let Some(bc) = engine_fixture("a4_simdgroup_barrier_skipped.ll") else {
        return;
    };
    let mut compiled = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let a = compile(&bc, "a4_simdgroup_barrier_skipped", &p)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let uses = |name: &str| a.strategies.entries.get(name).map(|u| u.uses);
        assert_eq!(
            (uses("barrier.simdgroup"), uses("barrier.threadgroup")),
            (None, Some(2)),
            "{stem}: {:?}",
            a.strategies.entries.keys().collect::<Vec<_>>()
        );
        assert_eq!(a.subgroup, SubgroupRequirement::NONE, "{stem}");
        let text = spirv_dis(&words);
        let scopes = control_barrier_scopes(&text);
        assert_eq!(
            scopes,
            ["%uint_2 %uint_2", "%uint_2 %uint_2"],
            "{stem}\n{text}"
        );
        compiled += 1;
    }
    assert!(compiled > 0);
}

/// The memory scopes MSL 3.2 passes in AIR 2.8's operand beside the name's own
/// (`engine/barrier_memory_scopes`), which the old reading left unknown, translate on every
/// committed profile. `thread_scope_device` (2) is a memory scope past the simdgroup, so both
/// barriers of `barrier_scope_device` are workgroup barriers ordering device memory at `Device`
/// scope, `OpControlBarrier(Workgroup, Device, …)`; `thread_scope_thread` (0) orders nothing
/// another thread observes, so `barrier_scope_thread`'s simdgroup barrier is the simdgroup's own,
/// a pure execution barrier (`OpControlBarrier(Subgroup, Subgroup, None)` where the profile pins
/// 32 lanes, at `Workgroup` scope where its simdgroups are emulated), and its threadgroup barrier
/// the workgroup's.
#[test]
fn air_2_8_barriers_of_device_and_thread_memory_scope_translate() {
    let Some(bc) = engine_fixture("barrier_memory_scopes.ll") else {
        return;
    };
    let (mut pinned, mut emulated) = (0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        let tier = subgroup::tier(
            &SimdClass::CrossLane(OpBits::BASIC),
            Stage::Kernel,
            &p.fields().subgroup,
        );
        let device = compile(&bc, "barrier_scope_device", &p)
            .unwrap_or_else(|e| panic!("{stem} barrier_scope_device: {e}"));
        let (_, words) = link_and_validate(&device, &p)
            .unwrap_or_else(|e| panic!("{stem} barrier_scope_device: {e}"));
        let text = spirv_dis(&words);
        assert_eq!(
            control_barrier_scopes(&text),
            ["%uint_2 %uint_1", "%uint_2 %uint_1"],
            "{stem} barrier_scope_device\n{text}"
        );
        let thread = compile(&bc, "barrier_scope_thread", &p)
            .unwrap_or_else(|e| panic!("{stem} barrier_scope_thread: {e}"));
        let (_, words) = link_and_validate(&thread, &p)
            .unwrap_or_else(|e| panic!("{stem} barrier_scope_thread: {e}"));
        let text = spirv_dis(&words);
        let scopes = control_barrier_scopes(&text);
        match tier {
            Ok(Tier::Emulated) => {
                assert_eq!(
                    scopes,
                    ["%uint_2 %uint_2", "%uint_2 %uint_2"],
                    "{stem}\n{text}"
                );
                emulated += 1;
            }
            Ok(_) => {
                assert_eq!(
                    scopes,
                    ["%uint_2 %uint_2", "%uint_3 %uint_3"],
                    "{stem}\n{text}"
                );
                pinned += 1;
            }
            Err(e) => panic!("{stem}: {e:?}"),
        }
    }
    assert!(
        pinned > 0 && emulated > 0,
        "{pinned} pinned, {emulated} emulated"
    );
}

/// The builtins' values on the interpreter under `MultiRegion = 0` (`Threadgroups`): each marker
/// is stored exactly when a thread's builtin matches.
#[test]
fn single_region_builtins_run_on_the_interpreter() {
    let Some(bc) = fixture() else { return };
    let p = profile("moltenvk-m3").expect("profile");
    let cases: [(&str, Dispatch, u32); 12] = [
        ("thread_index_marker", single([8, 1, 1], [1, 1, 1]), 105),
        ("thread_index_marker", single([4, 1, 1], [2, 1, 1]), 0),
        ("thread_index_marker", single([2, 3, 1], [1, 1, 1]), 105),
        ("grid_position_marker", single([16, 1, 1], [3, 1, 1]), 137),
        ("grid_position_marker", single([16, 1, 1], [2, 1, 1]), 0),
        ("group_position_marker", single([4, 1, 1], [3, 1, 1]), 202),
        ("group_position_marker", single([4, 1, 1], [2, 1, 1]), 0),
        ("threads_per_grid_marker", single([8, 1, 1], [5, 1, 1]), 140),
        ("threads_per_grid_marker", single([8, 1, 1], [4, 1, 1]), 0),
        ("groups_per_grid_marker", single([8, 1, 1], [3, 1, 1]), 303),
        ("simdgroup_index_marker", single([64, 1, 1], [1, 1, 1]), 301),
        ("simdgroup_index_marker", single([32, 1, 1], [2, 1, 1]), 0),
    ];
    for (entry, d, want) in cases {
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(
            plan.dispatch.as_ref().map(|d| d.local_size),
            Some(LocalSizeForm::Spec)
        );
        assert_eq!(run_word0(&plan, &m, &d), want, "{entry} {:?}", d.local);
    }
}

/// `MultiRegion = 1`: the edge region of `dispatchThreads(40, 16)` (8 threads starting at
/// threadgroup 2) reports Metal's grid position, threadgroup position, and grid sizes; the interior
/// region does not contain thread 37 or threadgroup 2.
#[test]
fn edge_region_builtins_run_on_the_interpreter() {
    let Some(bc) = fixture() else { return };
    let p = profile("moltenvk-m3").expect("profile");
    let (t, l) = ([40, 1, 1], [16, 1, 1]);
    let interior = || Dispatch {
        local: [16, 1, 1],
        groups: [2, 1, 1],
        multi: Some(([0, 0, 0], t, l)),
    };
    let edge = || Dispatch {
        local: [8, 1, 1],
        groups: [1, 1, 1],
        multi: Some(([2, 0, 0], t, l)),
    };
    let cases: [(&str, Dispatch, u32); 7] = [
        ("grid_position_marker", edge(), 137),
        ("grid_position_marker", interior(), 0),
        ("group_position_marker", edge(), 202),
        ("group_position_marker", interior(), 0),
        ("threads_per_grid_marker", edge(), 140),
        ("threads_per_grid_marker", interior(), 140),
        ("groups_per_grid_marker", edge(), 303),
    ];
    for (entry, d, want) in cases {
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(run_word0(&plan, &m, &d), want, "{entry} {:?}", d.local);
    }
}

/// A `ushort` grid position or size holds the low 16 bits of its value, as a scalar and as a
/// vector: the 64 threads from 65520 on of a grid of 70000 write a position and a size each.
#[test]
fn a_ushort_grid_builtin_holds_its_low_bits() {
    let Some(bc) = engine_fixture("kernel_ushort_grid.ll") else {
        return;
    };
    let threads = [70_000, 1, 1];
    let positions = Dispatch {
        local: [64, 1, 1],
        groups: [2, 1, 1],
        multi: Some(([1023, 0, 0], threads, [64, 1, 1])),
    };
    let groups = Dispatch {
        local: [1, 1, 1],
        groups: [64, 1, 1],
        multi: Some(([65_520, 0, 0], threads, [1, 1, 1])),
    };
    let want: Vec<u32> = (65_520..65_584)
        .flat_map(|at| [at & 0xffff, threads[0] & 0xffff])
        .collect();
    for stem in PROFILES {
        let p = profile(stem).expect(stem);
        for (entry, d) in [("ushort_positions", &positions), ("ushort_groups", &groups)] {
            let made = typed_module(&bc, entry, &p);
            let (plan, m) = made.unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            assert_eq!(run_words(&plan, &m, d, 128), want, "{stem} {entry}");
        }
    }
}

/// Barriers run on the interpreter (a workgroup barrier is a rendezvous of every invocation, and a
/// subgroup barrier of the whole subgroup); the simdgroup barrier's kernel is
/// flattened on `moltenvk-m3`, so thread 37 comes from the subgroup partition.
#[test]
fn barrier_kernels_run_on_the_interpreter() {
    let Some(bc) = fixture() else { return };
    let p = profile("moltenvk-m3").expect("profile");
    for (entry, local, want, form) in [
        (
            "threadgroup_barrier_store",
            [64, 1, 1],
            42,
            LocalSizeForm::Spec,
        ),
        (
            "simdgroup_barrier_marker",
            [64, 1, 1],
            137,
            LocalSizeForm::Flat,
        ),
        (
            "simdgroup_barrier_marker",
            [32, 1, 1],
            0,
            LocalSizeForm::Flat,
        ),
    ] {
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(plan.dispatch.as_ref().map(|d| d.local_size), Some(form));
        assert_eq!(
            run_word0(&plan, &m, &single(local, [2, 1, 1])),
            want,
            "{entry}"
        );
        assert_eq!(plan.tangled.len(), 1, "{entry}: barriers are tangled");
    }
}

/// `store_const` with extra calls before its return (a synthetic kernel: Metal does not expose
/// derivatives in kernels), assembled from a scratch copy of the owned fixture.
pub(super) fn store_const_with(tag: &str, calls: &[&str], decls: &[&str]) -> Option<Vec<u8>> {
    let text = std::fs::read_to_string(engine_dir().join("store_const.ll")).expect("read");
    let body = format!("{}\n  ret void\n}}", calls.join("\n"));
    let text = text.replacen("  ret void\n}", &body, 1);
    let decls = format!("\n{}\n\nattributes #0", decls.join("\n"));
    let text = text.replacen("\nattributes #0", &decls, 1);
    let scratch = Scratch::new(&format!("m2v-engine-dispatch-{tag}"));
    let dir = scratch.path();
    let path = dir.join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    let out = llvm_assemble(&path);
    match out {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the kernel: {why}"),
    }
}

pub(super) const DFDX: &str = "  %d = tail call float @air.dfdx.f32(float 1.000000e+00)";
pub(super) const DFDX_DECL: &str = "declare float @air.dfdx.f32(float)";
const SIMD_BARRIER: &str = "  tail call void @air.simdgroup.barrier(i32 0, i32 4)";
const SIMD_BARRIER_DECL: &str = "declare void @air.simdgroup.barrier(i32, i32)";
const QUAD_SHUFFLE: &str = "  %q = tail call i32 @air.quad_shuffle.u.i32(i32 1, i16 1)\n  store i32 %q, ptr addrspace(1) %0, align 4";
const QUAD_SHUFFLE_DECL: &str = "declare i32 @air.quad_shuffle.u.i32(i32, i16)";

/// A kernel's derivatives use `DerivativeGroupLinearKHR` where the profile has
/// `computeDerivativeGroupLinear` (and depend on a local size that is a multiple of 4), are refused
/// naming the feature elsewhere, and are refused as `ComputeDerivativesWithSimd` when a simdgroup
/// barrier flattens the kernel. Beside a quad operation they keep the tier the quad class takes: a
/// device whose quads are emulated keeps the local size, and no such kernel takes its quads from
/// the subgroup at the device's size (which would flatten it).
#[test]
fn compute_derivatives_need_the_linear_group_and_no_flattening() {
    let Some(deriv) = store_const_with("dfdx", &[DFDX], &[DFDX_DECL]) else {
        return;
    };
    let Some(with_simd) = store_const_with(
        "dfdx-simd",
        &[DFDX, SIMD_BARRIER],
        &[DFDX_DECL, SIMD_BARRIER_DECL],
    ) else {
        return;
    };
    let Some(with_quad) = store_const_with(
        "dfdx-quad",
        &[DFDX, QUAD_SHUFFLE],
        &[DFDX_DECL, QUAD_SHUFFLE_DECL],
    ) else {
        return;
    };
    let (mut ok, mut missing, mut flattened, mut kept) = (0, 0, 0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        let linear = p.fields().images.compute_derivative_linear;
        match compile(&deriv, "store_const", &p) {
            Ok(a) => {
                assert!(linear, "{stem}");
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
                assert!(a
                    .facts
                    .contains(&RuntimeFact::LocalSizeConstraint { multiple: 4 }));
                ok += 1;
            }
            Err(Error::Unsupported(u)) => {
                assert!(!linear, "{stem}: {u:?}");
                assert_eq!(u.feature, Feature::ComputeDerivatives, "{stem}");
                assert_eq!(
                    u.needs,
                    Needs::AnyOf(vec![vec![Capability::Feature(
                        VkFeature::ComputeDerivativeGroupLinear
                    )]])
                );
                missing += 1;
            }
            Err(e) => panic!("{stem}: {e}"),
        }
        let tier = subgroup::tier(
            &SimdClass::CrossLane(OpBits::BASIC),
            Stage::Kernel,
            &p.fields().subgroup,
        );
        if linear && tier.is_ok() {
            match (compile(&with_simd, "store_const", &p), tier) {
                // Emulated simdgroups keep the local size.
                (Ok(a), Ok(Tier::Emulated)) => {
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
                }
                (Err(Error::Unsupported(u)), _) => {
                    assert_eq!(u.feature, Feature::ComputeDerivativesWithSimd, "{stem}");
                    flattened += 1;
                }
                (other, t) => panic!("{stem} {t:?}: {other:?}"),
            }
        }
        let quad = subgroup::tier(&SimdClass::Quad, Stage::Kernel, &p.fields().subgroup);
        if linear && quad.is_ok() {
            match (compile(&with_quad, "store_const", &p), quad) {
                (Ok(a), Ok(Tier::Emulated)) => {
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
                    assert_eq!(a.subgroup, SubgroupRequirement::NONE, "{stem}");
                    kept += 1;
                }
                (Err(Error::Unsupported(u)), Ok(Tier::Direct | Tier::Cluster32)) => {
                    assert_eq!(u.feature, Feature::ComputeDerivativesWithSimd, "{stem}");
                }
                (other, t) => panic!("{stem} quad {t:?}: {other:?}"),
            }
        }
    }
    assert!(
        ok > 0 && missing > 0 && flattened > 0 && kept > 0,
        "{ok} ok, {missing} missing, {flattened} flattened, {kept} kept beside a quad"
    );
}

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// Kernel `deriv_k(device float *out [[buffer(0)]], uint t [[thread_index_in_threadgroup]])`
/// storing `dfdx(P)`, `dfdy(P)`, and `fwidth(P)` to `out[3t..3t + 3]` for `P = float(t)` (or
/// `float(t)²` when `square`), a synthetic kernel assembled from a scratch file.
fn derivative_kernel(square: bool) -> Option<Vec<u8>> {
    let p = if square {
        "  %g = uitofp i32 %1 to float\n  %f = fmul float %g, %g\n"
    } else {
        "  %f = uitofp i32 %1 to float\n"
    };
    let mut body = String::from(p);
    body.push_str("  %i = mul i32 %1, 3\n");
    for (k, op) in ["dfdx", "dfdy", "fwidth"].iter().enumerate() {
        body.push_str(&format!(
            "  %d{k} = tail call float @air.{op}.f32(float %f)\n  %i{k} = add i32 %i, {k}\n  %e{k} = zext i32 %i{k} to i64\n  %p{k} = getelementptr inbounds float, ptr addrspace(1) %0, i64 %e{k}\n  store float %d{k}, ptr addrspace(1) %p{k}, align 4\n"
        ));
    }
    let text = format!(
        "{HEADER}define void @deriv_k(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, i32 noundef %1) {{\nentry:\n{body}  ret void\n}}\n\n\
         declare float @air.dfdx.f32(float)\ndeclare float @air.dfdy.f32(float)\ndeclare float @air.fwidth.f32(float)\n\n\
         !air.kernel = !{{!9}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\
         !9 = !{{ptr @deriv_k, !10, !11}}\n!10 = !{{}}\n!11 = !{{!12, !13}}\n\
         !12 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"out\"}}\n\
         !13 = !{{i32 1, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
         !17 = !{{i32 2, i32 8, i32 0}}\n!18 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    );
    let scratch = Scratch::new(&format!("m2v-engine-derivative-{square}"));
    let dir = scratch.path();
    let path = dir.join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    let out = llvm_assemble(&path);
    match out {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the kernel: {why}"),
    }
}

/// Run `deriv_k` (planned as `plan`) over one workgroup of `local` in both orders: buffer 0's
/// words, or the run's error.
fn run_derivatives(
    plan: &Plan,
    m: &TypedModule,
    local: [u32; 3],
) -> Result<Vec<u32>, crate::spirv::interp::InterpError> {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants(local));
    let n: u32 = local.iter().product();
    for f in &plan.push.fields {
        assert!(
            matches!(f.loc, PushLoc::Push { .. })
                && (matches!(f.field, PushField::SlotBindOffset(_))
                    || super::identity_harness::fills(f.field)),
            "{f:?}"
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
            bytes: vec![0; n as usize * 12],
        }],
        push: vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
        spec,
    };
    let res = super::identity_harness::bind(m, res, &BTreeMap::new());
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            order,
            ..Config::default()
        };
        let out = run(m, &cfg, res.clone())?;
        outs.push(
            out.buffers[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<u32>>(),
        );
    }
    assert_eq!(outs[0], outs[1], "order independent");
    Ok(outs.swap_remove(0))
}

/// On the interpreter's derivative model: on every profile with `computeDerivativeGroupLinear`, a
/// kernel's `dfdx`, `dfdy`, and `fwidth` of its linear thread index are 1, 2, and 3 in every lane
/// (Metal's compute quads are four consecutive linear threads, positions `t & 3`), for 1D and 2D
/// local sizes; the value is affine in the group, so the fine or coarse choice the unqualified
/// operations leave to the device cannot matter. Of `t²`, whose rows differ, the choice matters and
/// the interpreter refuses to pick one.
#[test]
fn compute_derivatives_run_on_the_linear_group_model() {
    let (Some(linear), Some(square)) = (derivative_kernel(false), derivative_kernel(true)) else {
        return;
    };
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        if !p.fields().images.compute_derivative_linear {
            continue;
        }
        let a = compile(&linear, "deriv_k", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let (plan, m) = typed_module(&linear, "deriv_k", &p).expect("module");
        for local in [[16, 1, 1], [8, 4, 1]] {
            let n = (local[0] * local[1]) as usize;
            let w = run_derivatives(&plan, &m, local).unwrap_or_else(|e| panic!("{stem}: {e}"));
            let want: Vec<u32> = (0..n)
                .flat_map(|_| [1f32, 2.0, 3.0].map(f32::to_bits))
                .collect();
            assert_eq!(w, want, "{stem} {local:?}");
        }
        let (plan, m) = typed_module(&square, "deriv_k", &p).expect("module");
        let e = run_derivatives(&plan, &m, [16, 1, 1]).expect_err("rows differ");
        assert!(
            matches!(e.trap_kind(), Some(TrapKind::ImplementationChoice(_))),
            "{stem}: {e}"
        );
        ran += 1;
    }
    assert!(ran > 0, "no profile has computeDerivativeGroupLinear");
}

/// A synthetic kernel `k(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]])`
/// that reads word 0 and branches on it; `entry` is spliced into its first block, and `left` and
/// `right` into the two arms.
fn position_kernel(tag: &str, entry: &str, left: &str, right: &str) -> Option<Vec<u8>> {
    let body = format!(
        "{entry}  %v = load i32, ptr addrspace(1) %out, align 4
  %c = icmp eq i32 %v, 0
  br i1 %c, label %left, label %right
left:
{left}  br label %done
right:
{right}  br label %done
done:
  ret void
"
    );
    kernel_k(tag, &body)
}

/// The synthetic kernel `k(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]])`
/// whose body, from its first block's instructions on, is `body`, assembled from a scratch copy.
fn kernel_k(tag: &str, body: &str) -> Option<Vec<u8>> {
    let text = format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"
target triple = \"air64_v28-apple-macosx26.0.0\"

define void @k(ptr addrspace(1) noundef \"air-buffer-no-alias\" %out, i32 noundef %gid) {{
entry:
{body}}}

!air.kernel = !{{!0}}
!air.version = !{{!90}}
!air.language_version = !{{!91}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!10, !11}}
!10 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}}
!11 = !{{i32 1, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"gid\"}}
!90 = !{{i32 2, i32 8, i32 0}}
!91 = !{{!\"Metal\", i32 4, i32 0, i32 0}}
"
    );
    let scratch = Scratch::new(&format!("m2v-engine-dispatch-{tag}"));
    let dir = scratch.path();
    let path = dir.join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    let out = llvm_assemble(&path);
    match out {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {tag}: {why}"),
    }
}

/// The arms of [`position_kernel`] whose first uses of the position are in sibling blocks: the
/// left arm stores `3 · gid + 1` at word `gid + 1`, the right arm `gid` at word `gid + 2`.
const LEFT_USES: &str = "  %g1 = add i32 %gid, 1
  %i1 = zext i32 %g1 to i64
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i1
  %t = mul i32 %gid, 3
  %t1 = add i32 %t, 1
  store i32 %t1, ptr addrspace(1) %p1, align 4
";
const RIGHT_USES: &str = "  %g2 = add i32 %gid, 2
  %i2 = zext i32 %g2 to i64
  %p2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i2
  store i32 %gid, ptr addrspace(1) %p2, align 4
";
/// A use of the position in the first block that nothing observes.
const DEAD_USE: &str = "  %dead = mul i32 %gid, 7
";

/// How many times `m` loads each `Input` pointer it loads.
fn input_loads(m: &TypedModule) -> BTreeMap<u32, usize> {
    let mut loads = BTreeMap::new();
    for n in m.blocks().iter().flat_map(|b| &b.insts) {
        if let Inst::Load { ptr, .. } = &n.inst {
            let ty = m.value(*ptr).and_then(|d| m.types().get(d.ty));
            if let Ok(Type::Pointer {
                class: StorageClass::Input,
                ..
            }) = ty
            {
                *loads.entry(ptr.0).or_insert(0) += 1;
            }
        }
    }
    loads
}

/// Two kernels that differ only by a use of `thread_position_in_grid` in the first block that
/// nothing observes emit the same words on every committed profile, and a kernel whose only use of
/// the position is that one derives no builtin.
#[test]
fn a_dead_use_of_the_position_leaves_the_module_unchanged() {
    let (Some(with), Some(without), Some(unread)) = (
        position_kernel("dead", DEAD_USE, LEFT_USES, RIGHT_USES),
        position_kernel("live", "", LEFT_USES, RIGHT_USES),
        position_kernel(
            "unread",
            DEAD_USE,
            "  store i32 5, ptr addrspace(1) %out, align 4\n",
            "",
        ),
    ) else {
        return;
    };
    for (stem, p) in committed_profiles().expect("profiles") {
        let words = |bc: &[u8]| {
            let a = compile(bc, "k", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
            link_and_validate(&a, &p)
                .unwrap_or_else(|e| panic!("{stem}: {e}"))
                .1
        };
        assert_eq!(words(&with), words(&without), "{stem}");
        let (plan, m) = typed_module(&unread, "k", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(
            plan.dispatch.as_ref().is_some_and(|d| d.params.is_empty()),
            "{stem}"
        );
        assert!(input_loads(&m).is_empty(), "{stem}: {:?}", input_loads(&m));
    }
}

/// A position whose first uses sit in sibling arms is derived once, in the function's first block,
/// as when the first block uses it too: each builtin variable is loaded once on every committed
/// profile. On the interpreter each thread stores `3 · gid + 1` at word `gid + 1`.
#[test]
fn a_position_first_used_in_sibling_arms_is_derived_once() {
    let live_entry = "  %e = add i32 %gid, 7
  store i32 %e, ptr addrspace(1) %out, align 4
";
    let (Some(arms), Some(entry)) = (
        position_kernel("arms", "", LEFT_USES, RIGHT_USES),
        position_kernel("entry", live_entry, LEFT_USES, RIGHT_USES),
    ) else {
        return;
    };
    for (stem, p) in committed_profiles().expect("profiles") {
        for (what, bc) in [("arms", &arms), ("entry", &entry)] {
            let (_, m) = typed_module(bc, "k", &p).unwrap_or_else(|e| panic!("{stem} {what}: {e}"));
            let loads = input_loads(&m);
            assert!(!loads.is_empty(), "{stem} {what}");
            assert!(loads.values().all(|&n| n == 1), "{stem} {what}: {loads:?}");
        }
    }
    let p = profile("moltenvk-m3").expect("profile");
    let (plan, m) = typed_module(&arms, "k", &p).expect("compile");
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([4, 1, 1]));
    let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    let res = Resources {
        buffers: vec![Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0; 64],
        }],
        push,
        spec,
    };
    let res = super::identity_harness::bind(&m, res, &BTreeMap::new());
    let cfg = Config {
        workgroups: [2, 1, 1],
        subgroup: SubgroupSize::W32,
        ..Config::default()
    };
    let out = run(&m, &cfg, res).expect("run");
    let words: Vec<u32> = out.buffers[0]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let want: Vec<u32> = std::iter::once(0)
        .chain((0..8).map(|gid| 3 * gid + 1))
        .chain(std::iter::repeat_n(0, 7))
        .collect();
    assert_eq!(words, want);
}

/// How many times `m` loads each push-block or `ArgumentTable` member: a load through an access
/// chain with constant indices into a `PushConstant` or `Uniform` variable, keyed by the chain.
pub(super) fn field_loads(m: &TypedModule) -> BTreeMap<(u32, Vec<u32>), usize> {
    let chains: BTreeMap<u32, (u32, Vec<u32>)> = m
        .blocks()
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|n| match (&n.inst, n.result) {
            (Inst::AccessChain { base, indices, .. }, Some(r)) => {
                Some((r.0, (base.0, indices.iter().map(|i| i.0).collect())))
            }
            _ => None,
        })
        .collect();
    let mut loads = BTreeMap::new();
    for n in m.blocks().iter().flat_map(|b| &b.insts) {
        let Inst::Load { ptr, .. } = &n.inst else {
            continue;
        };
        let class = match m.value(*ptr).and_then(|d| m.types().get(d.ty)) {
            Ok(Type::Pointer { class, .. }) => *class,
            _ => continue,
        };
        if matches!(class, StorageClass::PushConstant | StorageClass::Uniform) {
            if let Some(key) = chains.get(&ptr.0) {
                *loads.entry(key.clone()).or_insert(0) += 1;
            }
        }
    }
    loads
}

/// A push field first read in two sibling arms (the buffer's bind offset, which each arm's store
/// reads where the profile binds the buffer through a descriptor) is loaded once, in the function's
/// first block: on every committed profile each push-block and `ArgumentTable` member is loaded at
/// most once. On the interpreter, threads 0 to 3 store 1 at word `gid` and threads 4 to 7 store 2
/// at word `gid + 8`.
#[test]
fn a_push_field_first_read_in_sibling_arms_is_loaded_once() {
    let body = "  %c = icmp ult i32 %gid, 4
  br i1 %c, label %left, label %right
left:
  %i1 = zext i32 %gid to i64
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i1
  store i32 1, ptr addrspace(1) %p1, align 4
  br label %done
right:
  %g2 = add i32 %gid, 8
  %i2 = zext i32 %g2 to i64
  %p2 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i2
  store i32 2, ptr addrspace(1) %p2, align 4
  br label %done
done:
  ret void
";
    let Some(bc) = kernel_k("push-arms", body) else {
        return;
    };
    let mut read = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let (_, m) = typed_module(&bc, "k", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let loads = field_loads(&m);
        read += loads.len();
        assert!(loads.values().all(|&n| n == 1), "{stem}: {loads:?}");
    }
    assert!(read > 0, "no profile reads a push field");
    let p = profile("moltenvk-m3").expect("profile");
    let (plan, m) = typed_module(&bc, "k", &p).expect("compile");
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([4, 1, 1]));
    let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    let res = Resources {
        buffers: vec![Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0; 64],
        }],
        push,
        spec,
    };
    let res = super::identity_harness::bind(&m, res, &BTreeMap::new());
    let cfg = Config {
        workgroups: [2, 1, 1],
        subgroup: SubgroupSize::W32,
        ..Config::default()
    };
    let out = run(&m, &cfg, res).expect("run");
    let words: Vec<u32> = out.buffers[0]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let mut want = vec![0u32; 16];
    for gid in 0..8 {
        if gid < 4 {
            want[gid] = 1;
        } else {
            want[gid + 8] = 2;
        }
    }
    assert_eq!(words, want);
}

/// A fragment function that writes a buffer, waits at `air.simdgroup.barrier(flags, scope)` and
/// reads the buffer again.
fn fragment_barrier(flags: u32, scope: u32) -> String {
    format!(
        r#"target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @fragment_barrier(<4 x float> %pos, ptr addrspace(1) %buf) {{
  %x = extractelement <4 x float> %pos, i64 0
  store float %x, ptr addrspace(1) %buf, align 4
  call void @air.simdgroup.barrier(i32 {flags}, i32 {scope})
  %v = load float, ptr addrspace(1) %buf, align 4
  %c = insertelement <4 x float> zeroinitializer, float %v, i64 0
  ret <4 x float> %c
}}
declare void @air.simdgroup.barrier(i32, i32)
!air.fragment = !{{!0}}
!air.version = !{{!5}}
!air.language_version = !{{!6}}
!0 = !{{ptr @fragment_barrier, !1, !2}}
!1 = !{{!3}}
!2 = !{{!4, !7}}
!3 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}}
!4 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}}
!5 = !{{i32 2, i32 8, i32 0}}
!6 = !{{!"Metal", i32 3, i32 1, i32 0}}
!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}}
"#
    )
}

/// A fragment function's `simdgroup_barrier(mem_device)` or `(mem_texture)` as MSL before 3.2 spells
/// it, whose memory scope is the threadgroup's (1): the threads its execution covers are the
/// simdgroup's, so it is the barrier of the simdgroup's own scope (4) MSL 3.2 spells, word for
/// word, on every committed profile that makes that one: `OpControlBarrier(Subgroup, Subgroup, …)`.
#[test]
fn a_fragment_s_simdgroup_barrier_at_threadgroup_memory_scope_is_the_simdgroup_s() {
    let mut made = 0;
    for flags in [1, 4] {
        let texts = [1, 4].map(|scope| fragment_barrier(flags, scope));
        let bitcodes =
            texts.map(
                |text| match crate::pipeline::testing::llvm_assemble_text(&text) {
                    Ok(bc) => Some(bc),
                    Err(AssembleError::Missing(why)) => {
                        eprintln!("SKIPPED: {why}");
                        None
                    }
                    Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected: {why}"),
                },
            );
        let [Some(before), Some(after)] = bitcodes else {
            return;
        };
        for (stem, p) in committed_profiles().expect("profiles") {
            let what = format!("{stem} flags {flags}");
            let Ok(own) = compile(&after, "fragment_barrier", &p) else {
                continue;
            };
            let a =
                compile(&before, "fragment_barrier", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(a.module.words, own.module.words, "{what}");
            let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let text = spirv_dis(&words);
            assert_eq!(
                control_barrier_scopes(&text),
                ["%uint_3 %uint_3"],
                "{what}\n{text}"
            );
            made += 1;
        }
    }
    assert!(made > 0, "no profile makes a fragment's simdgroup barrier");
}

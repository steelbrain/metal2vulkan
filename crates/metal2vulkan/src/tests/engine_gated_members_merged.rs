//! Members of an argument buffer a function constant removes, merged with present ones.
//!
//! The owned fixture `engine/gmm_gated_members_merged` gates its argument buffer `scene` on the
//! boolean constant `has_scene` and merges its members, under the run-time word `mode`, with those
//! of the present argument buffer `fallback`, with each other, and with a texture argument. With
//! `has_scene` false `scene` is the null reference, a load through which reads zero, so each member
//! loaded through it is null (`memory::provenance`). The frontend spells the merges as:
//!
//! - `gmm_pointers`: a select of the two argument buffers' addresses, the nested address loaded
//!   through it (roots null and `fallback`); each way's nested address loaded in its own block and
//!   merged by a phi (the null one meets one loaded from `fallback`, a device address); and
//!   compares of them;
//! - `gmm_textures`: each ternary as the integer round trip, an `i64` load through a select of the
//!   members' addresses and an `inttoptr`: across the two argument buffers, within `scene`, and
//!   with the texture argument `plain` (whose select takes the round trip of `scene`'s member);
//! - `gmm_samplers`: a select of the two sampler members' addresses, the sampler loaded through it.
//!
//! Each kernel compiles and validates on every committed profile with `has_scene` false, and
//! `gmm_pointers` and `gmm_samplers` with it true too: with it true, `gmm_samplers` merges the
//! members of two present argument buffers (roots of two parameters). With it true,
//! `gmm_textures`'s third merge mixes the bound texture `plain` with a texture `scene` holds, a
//! static candidate with a heap handle, which `memory::handles::domain` does not take: that
//! refusal, at the use of the merge, is pinned. `gmm_pointers` computes, on the CPU interpreter,
//! what a null `scene` gives and what a present one gives. A fourth kernel of our own,
//! `gmm_sampler_merges`,
//! added to the fixture's text, loads each sampler member in its own block and merges the two by a
//! phi, and loads both again and merges them by a select: a sampler loaded through the null `scene`
//! meets an argument buffer's sampler, held as its resource ID, in both.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly. No GPU is used.

use std::collections::BTreeMap;

use crate::budget::SPIRV_WORDS;
use crate::device::profile::DeviceProfile;
use crate::library::{FunctionConstantValue, FunctionConstantValues};
use crate::metal::DataType;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    engine_dir, link_and_validate, llvm_assemble, meter, profile, typed_module_specialized,
    AssembleError, Scratch,
};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources};
use crate::spirv::testing::committed_profiles;

const STEM: &str = "gmm_gated_members_merged";

fn assemble() -> Option<Vec<u8>> {
    assemble_path(&engine_dir().join(format!("{STEM}.ll")))
}

fn assemble_path(ll: &std::path::Path) -> Option<Vec<u8>> {
    match llvm_assemble(ll) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {}: {why}", ll.display()),
    }
}

/// `gmm_sampler_merges`, a kernel of `gmm_samplers`' arguments: `scene`'s and `fallback`'s
/// sampler members loaded each in its own block and merged by a phi, which samples `fallback`'s
/// texture into `out[0]` (`out[1]` and `out[2]` say which way the branch went), and loaded again
/// and merged by a select, which samples it into `out[3]`.
const SAMPLER_MERGES: &str = r#"
define void @gmm_sampler_merges(ptr addrspace(2) noundef readonly align 4 %0, ptr addrspace(2) noundef readonly align 8 %1, ptr addrspace(2) noundef readonly align 8 %2, ptr addrspace(1) noundef %3) {
  %5 = load i32, ptr addrspace(2) %0, align 4
  %6 = and i32 %5, 1
  %7 = icmp eq i32 %6, 0
  %8 = getelementptr inbounds %struct.Scene, ptr addrspace(2) %1, i64 0, i32 2, i32 0
  %9 = getelementptr inbounds %struct.Scene, ptr addrspace(2) %2, i64 0, i32 2, i32 0
  br i1 %7, label %13, label %10

10:
  %11 = load ptr addrspace(2), ptr addrspace(2) %8, align 8
  %12 = getelementptr inbounds <4 x float>, ptr addrspace(1) %3, i64 1
  store <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, ptr addrspace(1) %12, align 16
  br label %16

13:
  %14 = load ptr addrspace(2), ptr addrspace(2) %9, align 8
  %15 = getelementptr inbounds <4 x float>, ptr addrspace(1) %3, i64 2
  store <4 x float> <float 2.0, float 2.0, float 2.0, float 2.0>, ptr addrspace(1) %15, align 16
  br label %16

16:
  %17 = phi ptr addrspace(2) [ %11, %10 ], [ %14, %13 ]
  %18 = load ptr addrspace(2), ptr addrspace(2) %8, align 8
  %19 = load ptr addrspace(2), ptr addrspace(2) %9, align 8
  %20 = select i1 %7, ptr addrspace(2) %19, ptr addrspace(2) %18
  %21 = getelementptr inbounds %struct.Scene, ptr addrspace(2) %2, i64 0, i32 0, i32 0
  %22 = load ptr addrspace(1), ptr addrspace(2) %21, align 8
  %23 = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %22, ptr addrspace(2) %17, <2 x float> <float 0.5, float 0.5>, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)
  %24 = extractvalue { <4 x float>, i8 } %23, 0
  store <4 x float> %24, ptr addrspace(1) %3, align 16
  %25 = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %22, ptr addrspace(2) %20, <2 x float> <float 0.5, float 0.5>, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)
  %26 = extractvalue { <4 x float>, i8 } %25, 0
  %27 = getelementptr inbounds <4 x float>, ptr addrspace(1) %3, i64 3
  store <4 x float> %26, ptr addrspace(1) %27, align 16
  ret void
}

"#;

/// The fixture with [`SAMPLER_MERGES`] added as a kernel of `gmm_samplers`' arguments.
fn assemble_with_sampler_merges() -> Option<Vec<u8>> {
    let text = std::fs::read_to_string(engine_dir().join(format!("{STEM}.ll"))).expect("read");
    let kernels = "!air.kernel = !{!9, !23, !27}";
    let flags = "!llvm.module.flags = ";
    assert!(
        text.contains(kernels) && text.contains(flags),
        "the fixture's metadata moved"
    );
    let text = text
        .replacen(kernels, "!air.kernel = !{!9, !23, !27, !900}", 1)
        .replacen(flags, &format!("{SAMPLER_MERGES}{flags}"), 1)
        + "!900 = !{ptr @gmm_sampler_merges, !10, !11}\n";
    let scratch = Scratch::new("m2v-gated-members-merged");
    let ll = scratch.path().join("m.ll");
    std::fs::write(&ll, text).expect("write");
    assemble_path(&ll)
}

/// A sampler loaded through the null `scene` meets `fallback`'s sampler, held as its resource
/// ID, in a phi and in a select: each compiles and validates on every committed profile, with
/// `has_scene` false and true.
#[test]
fn a_null_sampler_merged_with_an_argument_buffers_sampler_compiles() {
    let Some(bc) = assemble_with_sampler_merges() else {
        return;
    };
    let mut failed = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        for on in [false, true] {
            let outcome = compile_bitcode(
                &bc,
                EntryRef::Name("gmm_sampler_merges"),
                &constants(on),
                &p,
                &LoweringInputs::new(),
                &mut meter(),
                SPIRV_WORDS,
            )
            .map_err(|e| e.to_string())
            .and_then(|a| link_and_validate(&a, &p).map(|_| ()));
            let line = format!("{stem}: gmm_sampler_merges, has_scene {on}: {outcome:?}");
            eprintln!("{line}");
            if outcome.is_err() {
                failed.push(line);
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// `has_scene` (constant 0) set to `on`.
fn constants(on: bool) -> FunctionConstantValues {
    FunctionConstantValues::defaults().with_index(
        0,
        FunctionConstantValue::new(DataType::Bool, [u8::from(on)]),
    )
}

/// `kernel` with `has_scene` `on`, compiled for profile `p`.
fn compile(
    bc: &[u8],
    kernel: &str,
    on: bool,
    p: &DeviceProfile,
) -> Result<std::sync::Arc<crate::library::FunctionArtifact>, crate::error::Error> {
    compile_bitcode(
        bc,
        EntryRef::Name(kernel),
        &constants(on),
        p,
        &LoweringInputs::new(),
        &mut meter(),
        SPIRV_WORDS,
    )
}

/// Every kernel compiles and validates on every committed profile with `has_scene` false, and
/// `gmm_pointers` and `gmm_samplers` with it true. Each outcome is printed before any is judged,
/// so one run names every refusal.
#[test]
fn gated_off_members_merged_with_present_ones_compile_on_every_profile() {
    let Some(bc) = assemble() else {
        return;
    };
    let mut failed = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        for (kernel, on) in [
            ("gmm_pointers", false),
            ("gmm_pointers", true),
            ("gmm_textures", false),
            ("gmm_samplers", false),
            ("gmm_samplers", true),
        ] {
            let outcome = compile(&bc, kernel, on, &p)
                .map_err(|e| e.to_string())
                .and_then(|a| link_and_validate(&a, &p).map(|_| ()));
            let line = format!("{stem}: {kernel}, has_scene {on}: {outcome:?}");
            eprintln!("{line}");
            if outcome.is_err() {
                failed.push(line);
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// With `has_scene` true, `gmm_textures`'s `c` merges the bound texture `plain`, a static
/// candidate, with a texture member of `scene`, a heap handle: `memory::handles::domain` takes a
/// handle of the one domain or the other, so the first use of `c`, its `is_null_texture`
/// (instruction 23 of block 0), is refused as `ArgumentBufferTextures`, not implemented, on every
/// committed profile. The uses of `a` (a member of either argument buffer) and of `b` (either
/// member of `scene`) before it are taken.
#[test]
fn a_bound_texture_merged_with_an_argument_buffers_texture_is_refused_at_its_use() {
    let Some(bc) = assemble() else {
        return;
    };
    for (stem, p) in committed_profiles().expect("profiles") {
        let Err(e) = compile(&bc, "gmm_textures", true, &p) else {
            panic!("{stem}: gmm_textures, has_scene true: compiled");
        };
        eprintln!("{stem}: gmm_textures, has_scene true: {e}");
        let crate::error::Error::Unsupported(u) = &e else {
            panic!("{stem}: {e}");
        };
        assert_eq!(
            (&u.feature, &u.needs),
            (
                &crate::error::Feature::ArgumentBufferTextures,
                &crate::error::Needs::NotImplemented
            ),
            "{stem}: {e}"
        );
        assert_eq!(
            u.symbol.as_ref().map(|s| s.to_string()).as_deref(),
            Some("air.is_null_texture_2d"),
            "{stem}: {e}"
        );
        assert_eq!(
            u.location
                .as_ref()
                .and_then(|l| l.in_function())
                .map(|(_, b, i)| (b, i)),
            Some((Some(0), Some(23))),
            "{stem}: {e}"
        );
    }
}

/// The address `bind` gives the `Detail` that `fallback`'s nested member points at: outside
/// every slot's (`identity_harness::buffer_address`).
const DETAIL: u64 = 0x3_0000_0000;

/// The address of the `Detail` that a present `scene`'s nested member points at, apart from
/// [`DETAIL`] and every slot's.
const SCENE_DETAIL: u64 = 0x4_0000_0000;

/// A `Scene` whose three 8-byte resource IDs are nil and whose nested address is `detail`.
fn scene_bytes(detail: u64) -> Vec<u8> {
    let mut bytes = vec![0u8; 32];
    bytes[24..].copy_from_slice(&detail.to_le_bytes());
    bytes
}

/// The bytes of a `Detail` whose tint is `tint`.
fn detail_bytes(tint: [f32; 4]) -> Vec<u8> {
    tint.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// `out` (five `float4`s, each 9 to start) after one thread ran `gmm_pointers` with `has_scene`
/// `on` and `mode`, `fallback`'s nested address pointing at a `Detail` whose tint is
/// `(1, 2, 3, 4)` and, with `has_scene` true, `scene`'s at one whose tint is `(11, 12, 13, 14)`,
/// on the CPU interpreter in both scheduling orders.
fn run_pointers(on: bool, mode: u32) -> Vec<[f32; 4]> {
    let bc = assemble().expect("llvm-as");
    let p = profile("gate-lavapipe").expect("profile");
    let (plan, m) = typed_module_specialized(&bc, "gmm_pointers", &p, &constants(on))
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
        buffers.push(Buffer {
            slot: slot(1),
            address: None,
            bytes: scene_bytes(SCENE_DETAIL),
        });
        buffers.push(Buffer {
            slot: None,
            address: Some(SCENE_DETAIL),
            bytes: detail_bytes([11.0, 12.0, 13.0, 14.0]),
        });
    }
    buffers.push(Buffer {
        slot: slot(2),
        address: None,
        bytes: scene_bytes(DETAIL),
    });
    let out_index = buffers.len();
    buffers.push(Buffer {
        slot: slot(3),
        address: None,
        bytes: [9.0f32; 20].iter().flat_map(|f| f.to_le_bytes()).collect(),
    });
    buffers.push(Buffer {
        slot: None,
        address: Some(DETAIL),
        bytes: detail_bytes([1.0, 2.0, 3.0, 4.0]),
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

/// With `has_scene` false, `scene`'s nested address loaded by itself is null: it equals
/// `fallback`'s nowhere (`out[0].z`), and where the phi takes it (`joined`, mode bit 1) nothing is
/// read through it (5), while `fallback`'s is read (its tint). `picked` is one load through a
/// select of the two argument buffers' addresses, whose roots are null and `fallback`: on either
/// side it reads `fallback`'s slot, as every access through one candidate slot and the null root
/// reads it at the null pointer's offset (Metal leaves a read through the absent `scene`
/// undefined, and containment keeps it inside the slot), so `picked` is `fallback`'s address in
/// every mode. `out[0]` says whether `picked`, `joined` and `scene`'s address equal `fallback`'s;
/// `out[3]` and `out[4]` which way the phi's branch went.
#[test]
fn a_gated_off_nested_address_merges_with_a_present_one() {
    if assemble().is_none() {
        return;
    }
    let (nine, tint, none) = ([9.0; 4], [1.0, 2.0, 3.0, 4.0], [5.0; 4]);
    let (then, other) = ([1.0; 4], [2.0; 4]);
    assert_eq!(
        run_pointers(false, 0),
        vec![[1.0, 1.0, 0.0, 0.0], tint, tint, nine, other]
    );
    assert_eq!(
        run_pointers(false, 1),
        vec![[1.0, 1.0, 0.0, 0.0], tint, tint, nine, other]
    );
    assert_eq!(
        run_pointers(false, 2),
        vec![[1.0, 0.0, 0.0, 0.0], tint, none, then, nine]
    );
    assert_eq!(
        run_pointers(false, 3),
        vec![[1.0, 0.0, 0.0, 0.0], tint, none, then, nine]
    );
}

/// With `has_scene` true, `scene`'s nested address is its own (`SCENE_DETAIL`), apart from
/// `fallback`'s: `picked` and `joined` each read the tint of the side their mode bit chose, and
/// `out[0]` says which of them equal `fallback`'s address (`scene`'s never does).
#[test]
fn a_present_nested_address_merges_with_the_other_present_one() {
    if assemble().is_none() {
        return;
    }
    let (nine, fallback, scene) = ([9.0; 4], [1.0, 2.0, 3.0, 4.0], [11.0, 12.0, 13.0, 14.0]);
    let (then, other) = ([1.0; 4], [2.0; 4]);
    assert_eq!(
        run_pointers(true, 0),
        vec![[1.0, 1.0, 0.0, 0.0], fallback, fallback, nine, other]
    );
    assert_eq!(
        run_pointers(true, 1),
        vec![[0.0, 1.0, 0.0, 0.0], scene, fallback, nine, other]
    );
    assert_eq!(
        run_pointers(true, 2),
        vec![[1.0, 0.0, 0.0, 0.0], fallback, scene, then, nine]
    );
    assert_eq!(
        run_pointers(true, 3),
        vec![[0.0, 0.0, 0.0, 0.0], scene, scene, then, nine]
    );
}

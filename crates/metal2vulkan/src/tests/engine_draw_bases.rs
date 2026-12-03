//! A draw's base vertex and base instance in a vertex function.
//!
//! The owned fixture `engine/rvc_draw_bases` reads `[[base_vertex]]` and `[[base_instance]]`
//! as `uint` (`draw_bases_in_a_vertex_function`) and as `ushort`
//! (`narrow_draw_bases_in_a_vertex_function`) in a vertex function, and `[[base_instance]]` in a
//! post-tessellation vertex function (`base_instance_after_tessellation`); the owned fixture
//! `engine/tess_draw_bases`'s `draw_bases_after_tessellation` stores it after tessellation. On
//! every committed profile that compiles them, each module passes L3 (`spirv-val` and
//! requirements within the profile), and reads the bases from Vulkan's `BaseVertex` and
//! `BaseInstance` with `shaderDrawParameters` and from `PushField::BaseVertexInstance` without it;
//! an evaluation shader, which has no `BaseInstance`, reads the base-instance patch input the
//! control stage writes with `shaderDrawParameters` and the push field without it. On the CPU
//! interpreter, each vertex of a draw from a large first vertex and instance reads the draw's
//! bases, the narrow entry their low 16 bits. No GPU is used; the runtime's device test
//! `every_device_reads_a_patch_draw_s_base_instance_after_tessellation` draws the stored form.
//!
//! `llvm-as` assembles the fixtures; a missing tool skips visibly.

use std::sync::Arc;

use crate::budget::SPIRV_WORDS;
use crate::device::requirements::VkFeature;
use crate::device::{DevicePolicy, DeviceProfile};
use crate::error::{Error, Feature};
use crate::library::{FunctionArtifact, FunctionConstantValues};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::interface::{PushLoc, TessellationStage};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::stage_io::StageBuiltin;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    engine_dir, link_and_validate, llvm_assemble, meter, profile_without, typed_module_with,
    AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::committed_profiles;

const WIDE: &str = "draw_bases_in_a_vertex_function";
const NARROW: &str = "narrow_draw_bases_in_a_vertex_function";
const TESSELLATED: &str = "base_instance_after_tessellation";
const TESSELLATED_STORES: &str = "draw_bases_after_tessellation";

fn fixture() -> Option<Vec<u8>> {
    assemble("rvc_draw_bases")
}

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

fn compile(bc: &[u8], entry: &str, p: &DeviceProfile) -> Result<Arc<FunctionArtifact>, Error> {
    compile_bitcode(
        bc,
        EntryRef::Name(entry),
        &FunctionConstantValues::defaults(),
        p,
        &LoweringInputs::new(),
        &mut meter(),
        SPIRV_WORDS,
    )
}

fn placed(a: &FunctionArtifact, f: PushField) -> bool {
    a.interface.push.fields.iter().any(|x| x.field == f)
}

/// On every committed profile with `vertexPipelineStoresAndAtomics` (the fixture stores from its
/// vertex functions), both vertex entries pass L3 and state the draw's bases as the binder must
/// supply them: `BaseVertex` and `BaseInstance` (needing `shaderDrawParameters`) on a profile with
/// it, the `BaseVertexInstance` push field on one without it (`runtime-floor` without it, below
/// the runtime's floor); the runtime fact either way. A profile without the stores refuses the
/// entries for them alone.
#[test]
fn vertex_entries_read_the_builtins_or_the_push_lanes() {
    let Some(bc) = fixture() else { return };
    let (mut builtins, mut pushed) = (0, 0);
    let mut profiles = committed_profiles().expect("committed profiles");
    profiles.push((
        "runtime-floor without shaderDrawParameters".into(),
        profile_without(
            "runtime-floor",
            &[VkFeature::ShaderDrawParameters],
            DevicePolicy::RESIDENT_TABLES,
        )
        .expect("below the runtime's floor"),
    ));
    for (stem, p) in profiles {
        let draw = p.fields().draw_parameters;
        for entry in [WIDE, NARROW] {
            let what = format!("{stem} {entry}");
            let a = match compile(&bc, entry, &p) {
                Ok(a) => a,
                Err(Error::Unsupported(u))
                    if !p.fields().leaf.vertex_stores_and_atomics
                        && u.feature == Feature::StageStoresAndAtomics =>
                {
                    continue
                }
                Err(e) => panic!("{what}: {e}"),
            };
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(a.facts.contains(&RuntimeFact::BaseVertexInstance), "{what}");
            assert_eq!(placed(&a, PushField::BaseVertexInstance), !draw, "{what}");
            let io = &a.interface.io;
            assert_eq!(
                io.builtins.contains(&StageBuiltin::BaseVertex),
                draw,
                "{what}"
            );
            assert_eq!(
                io.builtins.contains(&StageBuiltin::BaseInstance),
                draw,
                "{what}"
            );
            assert_eq!(
                a.requirements
                    .features
                    .contains(&VkFeature::ShaderDrawParameters),
                draw,
                "{what}"
            );
            if draw {
                builtins += 1;
            } else {
                pushed += 1;
            }
        }
    }
    assert!(builtins > 0 && pushed > 0, "{builtins} {pushed}");
}

/// The words of `bytes`.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// On the CPU interpreter: four vertices of two instances drawn from the first vertex and instance
/// `first`, on every committed profile with `vertexPipelineStoresAndAtomics`. Vertex `vid` of
/// instance `iid` writes `vid`, `iid` and the draw's bases (the builtins' on a profile with
/// `shaderDrawParameters`, the push lanes the binder writes on one without) to slot `(iid % 4) *
/// 8 + vid % 8`; the narrow entry's bases are their low 16 bits. The first vertex `0xfffffffa` is
/// Metal's `vertexStart` probe; `0xfffffffd` stands for the push lane of an indexed draw's base
/// vertex of -3 (the interpreter draws no index buffer).
#[test]
fn each_vertex_reads_its_draw_s_bases() {
    let Some(bc) = fixture() else { return };
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("committed profiles") {
        if !p.fields().leaf.vertex_stores_and_atomics {
            continue;
        }
        for (entry, mask) in [(WIDE, u32::MAX), (NARROW, 0xffff)] {
            let (plan, m) = typed_module_with(&bc, entry, &p, &LoweringInputs::new())
                .unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            for first in [
                [0xffff_fffa_u32, 7],
                [0xffff_fffa, 0x1_0007],
                [0xffff_fffd, 2],
            ] {
                let what = format!("{stem} {entry} from {first:x?}");
                let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
                for f in &plan.push.fields {
                    let PushLoc::Push { offset } = f.loc else {
                        panic!("{what}: {:?} spilled to the ArgumentTable", f.field);
                    };
                    let at = offset as usize;
                    match f.field {
                        PushField::SlotBindOffset(_) => {}
                        PushField::BaseVertexInstance => {
                            push[at..at + 4].copy_from_slice(&first[0].to_le_bytes());
                            push[at + 4..at + 8].copy_from_slice(&first[1].to_le_bytes());
                        }
                        other => panic!("{what}: unexpected push field {other:?}"),
                    }
                }
                let res = Resources {
                    buffers: vec![Buffer {
                        slot: Some(ResourceSlot {
                            stage: Stage::Vertex,
                            kind: ResourceKind::Buffer,
                            index: 0,
                        }),
                        address: None,
                        bytes: vec![0xab; 512],
                    }],
                    push,
                    spec: Default::default(),
                };
                let cfg = Config {
                    workgroups: [4, 2, 1],
                    first,
                    ..Config::default()
                };
                let out = run(&m, &cfg, res).unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut want = vec![0xabab_abab_u32; 128];
                for i in 0..2u32 {
                    for v in 0..4u32 {
                        let (vid, iid) = (first[0].wrapping_add(v), first[1] + i);
                        let slot = 4 * ((iid % 4) * 8 + vid % 8) as usize;
                        want[slot..slot + 4].copy_from_slice(&[
                            vid,
                            iid,
                            first[0] & mask,
                            first[1] & mask,
                        ]);
                    }
                }
                assert_eq!(words(&out.buffers[0]), want, "{what}");
                ran += 1;
            }
        }
    }
    assert!(ran > 0, "no profile has vertexPipelineStoresAndAtomics");
}

/// A post-tessellation vertex function's `[[base_instance]]` (an evaluation shader has no
/// `BaseInstance`) is the base-instance patch input the control stage writes on every committed
/// profile with `tessellationShader` and `shaderDrawParameters`, and the push field's second lane
/// on one without the latter (`runtime-floor` without it, below the runtime's floor); its module
/// passes L3 either way. A profile without `vertexPipelineStoresAndAtomics` refuses the storing
/// entry for its store alone.
#[test]
fn the_base_instance_after_tessellation_is_the_patch_input_or_the_push_lane() {
    let Some(bc) = fixture() else { return };
    let Some(stores) = assemble("tess_draw_bases") else {
        return;
    };
    let (mut carried, mut pushed) = (0, 0);
    let mut profiles = committed_profiles().expect("committed profiles");
    profiles.push((
        "runtime-floor without shaderDrawParameters".into(),
        profile_without(
            "runtime-floor",
            &[VkFeature::ShaderDrawParameters],
            DevicePolicy::RESIDENT_TABLES,
        )
        .expect("below the runtime's floor"),
    ));
    for (stem, p) in profiles {
        if !p.fields().fragment.tessellation_shader {
            continue;
        }
        let draw = p.fields().draw_parameters;
        for (bc, entry) in [(&bc, TESSELLATED), (&stores, TESSELLATED_STORES)] {
            let what = format!("{stem} {entry}");
            let a = match compile(bc, entry, &p) {
                Ok(a) => a,
                Err(Error::Unsupported(u))
                    if entry == TESSELLATED_STORES
                        && !p.fields().leaf.vertex_stores_and_atomics
                        && u.feature == Feature::StageStoresAndAtomics =>
                {
                    continue
                }
                Err(e) => panic!("{what}: {e}"),
            };
            let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(placed(&a, PushField::BaseVertexInstance), !draw, "{what}");
            assert_eq!(
                a.facts.contains(&RuntimeFact::BaseVertexInstance),
                !draw,
                "{what}"
            );
            assert!(
                !a.interface
                    .io
                    .builtins
                    .contains(&StageBuiltin::BaseInstance),
                "{what}"
            );
            if draw {
                super::engine_tessellation::assert_evaluation(
                    &words,
                    crate::spv::ExecutionMode::Triangles,
                    &[TessellationStage::BASE_INSTANCE_LOCATION],
                );
                carried += 1;
            } else {
                pushed += 1;
            }
        }
    }
    assert!(carried > 0 && pushed > 0, "{carried} {pushed}");
}

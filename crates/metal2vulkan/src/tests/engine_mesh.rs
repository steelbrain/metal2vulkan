//! Object and mesh functions as `TaskEXT` and `MeshEXT` entries.
//!
//! The owned fixtures `engine/mesh_order` and `engine/mesh_outputs` hold the object, mesh
//! and fragment functions the Metal probes ran; `engine/mesh_gated` and
//! `engine/mesh_amplified` what Apple's VFX particle meshes declare (members and an
//! amplification id under function constants, a primitive's render target slice and viewport).
//! Each mesh function that lowers compiles, on every committed profile whose device lists
//! `VK_EXT_mesh_shader` (which enables it with `taskShader` and `meshShader`), to a `MeshEXT`
//! entry that passes L3 (`spirv-val` and requirements within the profile); the entry states its
//! counts and topology, initializes its outputs and culls past its count, its threadgroup memory
//! is its workgroup's, and its stage interface lists its user outputs, per vertex or per
//! primitive. What does not lower yet is refused typed. No GPU is used.
//!
//! `llvm-as` assembles the fixtures; a missing tool skips visibly.

use crate::budget::SPIRV_WORDS;
use crate::device::requirements::{VkExtension, VkFeature};
use crate::device::DeviceProfile;
use crate::error::{Capability, Error, Feature, Needs};
use crate::library::{FunctionArtifact, FunctionConstantValues};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{engine_dir, llvm_assemble, meter, AssembleError};
use crate::spirv::testing::threadgroup_profiles;
use std::sync::Arc;

pub(super) fn fixture(stem: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{stem}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {stem}.ll: {why}"),
    }
}

pub(super) fn compile(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
) -> Result<Arc<FunctionArtifact>, Error> {
    compile_with(bc, entry, &FunctionConstantValues::defaults(), p)
}

fn compile_with(
    bc: &[u8],
    entry: &str,
    values: &FunctionConstantValues,
    p: &DeviceProfile,
) -> Result<Arc<FunctionArtifact>, Error> {
    compile_bitcode(
        bc,
        EntryRef::Name(entry),
        values,
        p,
        &LoweringInputs::new(),
        &mut meter(),
        SPIRV_WORDS,
    )
}

/// Whether committed profile `stem`'s device lists `VK_EXT_mesh_shader`.
fn lists_mesh_shader(stem: &str) -> bool {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles");
    std::fs::read_to_string(dir.join(format!("{stem}.json")))
        .is_ok_and(|t| t.contains("\"VK_EXT_mesh_shader\""))
}

/// The committed profiles whose device does not list `VK_EXT_mesh_shader`, which refuse object and
/// mesh functions. Only those that take threadgroup memory, which the object and mesh functions
/// here use (`spirv::testing::threadgroup_profiles`).
fn refusing_profiles() -> Vec<(String, DeviceProfile)> {
    let out: Vec<(String, DeviceProfile)> = threadgroup_profiles()
        .expect("committed profiles")
        .into_iter()
        .filter(|(stem, _)| !lists_mesh_shader(stem))
        .collect();
    assert!(
        !out.is_empty(),
        "every committed profile lists the extension"
    );
    out
}

/// Without the extension a mesh or object function is refused (`Unsupported{MeshShading}`), needing
/// `VK_EXT_mesh_shader` and the stage's feature (`meshShader`, an object function's `taskShader`)
/// where the profile lacks them.
#[test]
fn without_the_extension_mesh_and_object_functions_are_refused() {
    let (Some(order), Some(outputs)) = (fixture("mesh_order"), fixture("mesh_outputs")) else {
        return;
    };
    for (stem, p) in refusing_profiles() {
        for (bc, entry, feature) in [
            (&order, "mesh_order_solo", VkFeature::MeshShader),
            (&outputs, "mesh_outputs_lines", VkFeature::MeshShader),
            (&outputs, "mesh_outputs_points", VkFeature::MeshShader),
            (&order, "mesh_order_object", VkFeature::TaskShader),
            (&order, "mesh_order_mesh", VkFeature::MeshShader),
        ] {
            let what = format!("{stem} {entry}");
            let mut missing = vec![Capability::Extension(VkExtension::ExtMeshShader)];
            if !p.enabled().features.contains(&feature) {
                missing.push(Capability::Feature(feature));
            }
            match compile(bc, entry, &p) {
                Err(Error::Unsupported(u)) => assert_eq!(
                    (u.feature, &u.needs),
                    (Feature::MeshShading, &Needs::AnyOf(vec![missing])),
                    "{what}"
                ),
                other => panic!("{what}: {:?}", other.map(|_| ())),
            }
        }
    }
}

/// A device of committed profile `stem`.
pub(super) fn device(stem: &str) -> crate::device::Device {
    use crate::device::{Device, DeviceDescription};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../metal2vulkan-validation/profiles/{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile");
    let desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
    Device::from_queries(desc).expect("device")
}

/// Without the extension a mesh render pipeline is refused (`Unsupported{MeshShading}`), with or
/// without an object function.
#[test]
fn without_the_extension_a_mesh_pipeline_is_refused() {
    use crate::budget::Budget;
    use crate::library::Library;
    use crate::pipeline::descriptor::{FunctionDescriptor, MeshPipelineDescriptor, StageSource};
    let Some(draws) = fixture("mesh_draws") else {
        return;
    };
    let draws = Library::from_air(&draws).expect("library");
    let stage = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            draws.function(name).expect("function"),
        ))
    };
    for (stem, _) in refusing_profiles() {
        let dev = device(&stem);
        for object in [None, Some("mesh_draws_object")] {
            let mut d = MeshPipelineDescriptor::new(stage(match object {
                Some(_) => "mesh_draws_mesh",
                None => "mesh_draws_grid",
            }));
            d.object = object.map(stage);
            d.rasterization_enabled = false;
            match dev.compile_mesh_pipeline(&d, &Budget::standard()) {
                Err(Error::Unsupported(u)) => {
                    assert_eq!(u.feature, Feature::MeshShading, "{stem} {object:?}")
                }
                other => panic!("{stem} {object:?}: {:?}", other.map(|_| ())),
            }
        }
    }
}

/// The features a device enables with `VK_EXT_mesh_shader` for object and mesh functions, needed
/// all together: `taskShader` and `meshShader`, and `multiDrawIndirect` and `drawIndirectCount`,
/// which a mesh draw's pieces take.
const MESH_FEATURES: [VkFeature; 4] = [
    VkFeature::TaskShader,
    VkFeature::MeshShader,
    VkFeature::MultiDrawIndirect,
    VkFeature::DrawIndirectCount,
];

/// The device of committed profile `stem` without `feature`.
fn device_without(stem: &str, feature: VkFeature) -> crate::device::Device {
    let mut desc = crate::pipeline::testing::description(stem).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        desc.features.remove(&feature),
        "{stem} lists no {feature:?}"
    );
    crate::device::Device::from_queries(desc).unwrap_or_else(|e| panic!("{stem}: {e}"))
}

/// On every committed profile whose device lists `VK_EXT_mesh_shader`, a device without any one of
/// [`MESH_FEATURES`] refuses every object function, every mesh function and every mesh render
/// pipeline, with or without an object function (`Unsupported{MeshShading}`), needing the one it
/// lacks.
#[test]
fn without_any_one_mesh_feature_mesh_stages_are_refused_naming_it() {
    use crate::budget::Budget;
    use crate::library::Library;
    use crate::pipeline::descriptor::{FunctionDescriptor, MeshPipelineDescriptor, StageSource};
    let (Some(order), Some(outputs), Some(draws)) = (
        fixture("mesh_order"),
        fixture("mesh_outputs"),
        fixture("mesh_draws"),
    ) else {
        return;
    };
    let library = Library::from_air(&draws).expect("library");
    let stage = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let stems: Vec<String> = threadgroup_profiles()
        .expect("committed profiles")
        .into_iter()
        .map(|(stem, _)| stem)
        .filter(|stem| lists_mesh_shader(stem))
        .collect();
    assert!(
        !stems.is_empty(),
        "no committed profile lists the extension"
    );
    for stem in &stems {
        for feature in MESH_FEATURES {
            let dev = device_without(stem, feature);
            let want = Needs::AnyOf(vec![vec![Capability::Feature(feature)]]);
            for (bc, entry) in [
                (&order, "mesh_order_solo"),
                (&order, "mesh_order_object"),
                (&order, "mesh_order_mesh"),
                (&outputs, "mesh_outputs_lines"),
            ] {
                let what = format!("{stem} without {feature:?}: {entry}");
                match compile(bc, entry, dev.profile()) {
                    Err(Error::Unsupported(u)) => assert_eq!(
                        (u.feature, &u.needs),
                        (Feature::MeshShading, &want),
                        "{what}"
                    ),
                    other => panic!("{what}: {:?}", other.map(|_| ())),
                }
            }
            for object in [None, Some("mesh_draws_object")] {
                let what = format!("{stem} without {feature:?}: pipeline, object {object:?}");
                let mut d = MeshPipelineDescriptor::new(stage(match object {
                    Some(_) => "mesh_draws_mesh",
                    None => "mesh_draws_grid",
                }));
                d.object = object.map(stage);
                d.rasterization_enabled = false;
                match dev.compile_mesh_pipeline(&d, &Budget::standard()) {
                    Err(Error::Unsupported(u)) => assert_eq!(
                        (u.feature, &u.needs),
                        (Feature::MeshShading, &want),
                        "{what}"
                    ),
                    other => panic!("{what}: {:?}", other.map(|_| ())),
                }
            }
        }
    }
}

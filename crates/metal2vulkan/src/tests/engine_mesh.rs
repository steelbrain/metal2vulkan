//! Object and mesh functions as `TaskEXT` and `MeshEXT` entries.
//!
//! The owned fixtures `engine/mesh_order` and `engine/mesh_outputs` hold the object, mesh
//! and fragment functions the Metal probes ran; `engine/mesh_gated` and
//! `engine/mesh_amplified` what Apple's VFX particle meshes declare (members and an
//! amplification id under function constants, a primitive's render target slice and viewport);
//! `engine/mesh_bools` `bool` data of a vertex and of a primitive;
//! `engine/mesh_simd` object and mesh functions of SIMD-group and quad-group operations; and
//! `mesh_memory/mesh_memory` a mesh function whose outputs fill the device's output memory.
//! Each mesh function that lowers compiles, on every committed profile whose device lists
//! `VK_EXT_mesh_shader` (which enables it with `taskShader` and `meshShader`, beside
//! `multiDrawIndirect`), to a `MeshEXT`
//! entry that passes L3 (`spirv-val` and requirements within the profile); the entry states its
//! counts and topology, initializes its outputs and culls past its count, its threadgroup memory
//! is its workgroup's, and its stage interface lists its user outputs, per vertex or per
//! primitive. What does not lower yet is refused typed. No GPU is used.

use crate::budget::SPIRV_WORDS;
use crate::device::requirements::{VkExtension, VkFeature};
use crate::device::DeviceProfile;
use crate::error::{Capability, Error, Feature, Needs};
use crate::library::{FunctionArtifact, FunctionConstantValues};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::stage_io::StageBuiltin;
use crate::pipeline::testing::{
    description, engine_dir, engine_fixture, llvm_assemble, meter, spirv_insts,
};
use crate::spirv::testing::threadgroup_profiles;
use std::sync::Arc;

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
    let dir = metal2vulkan_devtools::profiles_dir();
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
/// `VK_EXT_mesh_shader` and each of [`MESH_FEATURES`] the profile lacks.
#[test]
fn without_the_extension_mesh_and_object_functions_are_refused() {
    let (order, outputs) = (engine_fixture("mesh_order"), engine_fixture("mesh_outputs"));
    for (stem, p) in refusing_profiles() {
        let mut missing = vec![Capability::Extension(VkExtension::ExtMeshShader)];
        for feature in MESH_FEATURES {
            if !p.enabled().features.contains(&feature) {
                missing.push(Capability::Feature(feature));
            }
        }
        for (bc, entry) in [
            (&order, "mesh_order_solo"),
            (&outputs, "mesh_outputs_lines"),
            (&outputs, "mesh_outputs_points"),
            (&order, "mesh_order_object"),
            (&order, "mesh_order_mesh"),
        ] {
            let what = format!("{stem} {entry}");
            match compile(bc, entry, &p) {
                Err(Error::Unsupported(u)) => assert_eq!(
                    (u.feature, &u.needs),
                    (Feature::MeshShading, &Needs::AnyOf(vec![missing.clone()])),
                    "{what}"
                ),
                other => panic!("{what}: {:?}", other.map(|_| ())),
            }
        }
    }
}

/// A device of committed profile `stem`.
pub(super) fn device(stem: &str) -> crate::device::Device {
    use crate::device::Device;
    let desc = description(stem).expect("description");
    Device::from_queries(desc).expect("device")
}

/// Without the extension a mesh render pipeline is refused (`Unsupported{MeshShading}`), with or
/// without an object function.
#[test]
fn without_the_extension_a_mesh_pipeline_is_refused() {
    use crate::budget::Budget;
    use crate::library::Library;
    use crate::pipeline::descriptor::{FunctionDescriptor, MeshPipelineDescriptor, StageSource};
    let draws = engine_fixture("mesh_draws");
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
/// all together: `taskShader` and `meshShader`, and `multiDrawIndirect`, which an object grid's
/// pieces take.
const MESH_FEATURES: [VkFeature; 3] = [
    VkFeature::TaskShader,
    VkFeature::MeshShader,
    VkFeature::MultiDrawIndirect,
];

/// The device of committed profile `stem` without `feature`.
fn device_without(stem: &str, feature: VkFeature) -> crate::device::Device {
    let mut desc = description(stem).unwrap_or_else(|e| panic!("{e}"));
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
    let (order, outputs, draws) = (
        engine_fixture("mesh_order"),
        engine_fixture("mesh_outputs"),
        engine_fixture("mesh_draws"),
    );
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

/// On every committed profile whose device lists `VK_EXT_mesh_shader`, a device without
/// `drawIndirectCount` compiles every object function, every mesh function and every mesh render
/// pipeline, with or without an object function: no mesh draw reads a GPU-written draw count (an
/// indirect draw of an object function is the runtime's refusal, a mesh-only one is the launcher's
/// one workgroup, and pieces take a host count).
#[test]
fn a_device_without_draw_indirect_count_takes_mesh_stages() {
    use crate::budget::Budget;
    use crate::library::Library;
    use crate::pipeline::descriptor::{FunctionDescriptor, MeshPipelineDescriptor, StageSource};
    let (order, outputs, draws) = (
        engine_fixture("mesh_order"),
        engine_fixture("mesh_outputs"),
        engine_fixture("mesh_draws"),
    );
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
        let dev = device_without(stem, VkFeature::DrawIndirectCount);
        for (bc, entry) in [
            (&order, "mesh_order_solo"),
            (&order, "mesh_order_object"),
            (&order, "mesh_order_mesh"),
            (&outputs, "mesh_outputs_lines"),
        ] {
            let compiled = compile(bc, entry, dev.profile());
            assert!(compiled.is_ok(), "{stem}: {entry}: {:?}", compiled.err());
        }
        for object in [None, Some("mesh_draws_object")] {
            let mut d = MeshPipelineDescriptor::new(stage(match object {
                Some(_) => "mesh_draws_mesh",
                None => "mesh_draws_grid",
            }));
            d.object = object.map(stage);
            d.rasterization_enabled = false;
            let compiled = dev.compile_mesh_pipeline(&d, &Budget::standard());
            assert!(
                compiled.is_ok(),
                "{stem}: pipeline, object {object:?}: {:?}",
                compiled.err()
            );
        }
    }
}

/// mesh_draws' mesh render pipeline on every committed profile whose device lists
/// `VK_EXT_mesh_shader` with all of [`MESH_FEATURES`], with and without its object function,
/// rasterizing into two `RGBA32Uint` colors: each profile's stem, the object function's name where
/// the pipeline has one, the device and the pipeline.
fn mesh_draws_pipelines() -> Option<
    Vec<(
        String,
        Option<&'static str>,
        crate::device::Device,
        crate::pipeline::RenderPipeline,
    )>,
> {
    use crate::budget::Budget;
    use crate::library::Library;
    use crate::pipeline::descriptor::{
        ColorAttachmentDescriptor, FunctionDescriptor, MeshPipelineDescriptor, StageSource,
    };
    let draws = engine_fixture("mesh_draws");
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
    let mut out = Vec::new();
    for stem in &stems {
        for object in [None, Some("mesh_draws_object")] {
            let dev = device(stem);
            let mut d = MeshPipelineDescriptor::new(stage(match object {
                Some(_) => "mesh_draws_mesh",
                None => "mesh_draws_grid",
            }));
            d.object = object.map(stage);
            d.fragment = Some(stage("mesh_draws_fragment"));
            for slot in d.color_attachments.iter_mut().take(2) {
                *slot = Some(ColorAttachmentDescriptor::new(
                    crate::metal::PixelFormat::RGBA32Uint,
                ));
            }
            let p = dev
                .compile_mesh_pipeline(&d, &Budget::standard())
                .unwrap_or_else(|e| panic!("{stem} object {object:?}: {e}"));
            out.push((stem.clone(), object, dev, p));
        }
    }
    Some(out)
}

/// On every committed profile whose device lists `VK_EXT_mesh_shader` with all of
/// [`MESH_FEATURES`], mesh_draws' mesh render pipeline compiles under the identity domains, with
/// and without its object function, rasterizing into two `RGBA32Uint` colors, and each of its
/// stages passes L3 (`spirv-val` and requirements within the profile).
#[test]
fn a_mesh_pipeline_compiles_under_the_identity_domains() {
    use crate::spirv::testing::check_words_valid;
    let Some(pipelines) = mesh_draws_pipelines() else {
        return;
    };
    for (stem, object, dev, p) in &pipelines {
        for m in &p.stages {
            check_words_valid(&m.spirv, &p.requirements, dev.profile())
                .unwrap_or_else(|e| panic!("{stem} object {object:?} {:?}: L3: {e}", m.stage));
        }
    }
}

/// The names of the push fields pipeline `p` places for `stage`.
fn pushed(p: &crate::pipeline::RenderPipeline, stage: crate::pipeline::sym::Stage) -> Vec<String> {
    (p.interface.push.iter())
        .filter(|placement| placement.stage == stage)
        .flat_map(|placement| placement.fields.iter())
        .map(|placed| format!("{:?}", placed.field))
        .collect()
}

/// An object function reads its draw's three group counts, Metal's
/// `MTLDispatchThreadgroupsIndirectArguments`, at the address its draw pushes
/// (`PushField::GroupCountsAddress`), and its threadgroup size, threads per grid and partial flag
/// from its pushed region (`PushField::DispatchRegion`): the counts need nothing beside them, as an
/// indirect buffer holds them. On every committed profile with the mesh stages.
#[test]
fn an_object_function_reads_its_group_counts_at_an_address() {
    let Some(pipelines) = mesh_draws_pipelines() else {
        return;
    };
    for (stem, object, _, p) in &pipelines {
        if object.is_none() {
            continue;
        }
        let fields = pushed(p, crate::pipeline::sym::Stage::Object);
        for field in ["GroupCountsAddress", "DispatchRegion"] {
            assert!(
                fields.iter().any(|f| f == field),
                "{stem}: {field} in {fields:?}"
            );
        }
    }
}

/// An object function runs its grid in one form of its own, so one asked for a kernel's
/// partial-threadgroups variant (`LoweringInputs::partial_threadgroups`) is refused, naming its
/// cause, `OtherForm`, on every committed profile with the mesh stages.
#[test]
fn an_object_function_refuses_partial_threadgroups() {
    let bc = engine_fixture("mesh_draws");
    let mut inputs = LoweringInputs::new();
    inputs.partial_threadgroups = true;
    for (stem, p) in threadgroup_profiles().expect("committed profiles") {
        if !lists_mesh_shader(&stem) {
            continue;
        }
        let compiled = compile_bitcode(
            &bc,
            EntryRef::Name("mesh_draws_object"),
            &FunctionConstantValues::defaults(),
            &p,
            &inputs,
            &mut meter(),
            SPIRV_WORDS,
        );
        match compiled {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::PartialThreadgroups, "{stem}");
                assert!(u.to_string().contains("OtherForm"), "{stem}: {u}");
            }
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
    }
}

/// A mesh render pipeline without an object function draws through a launcher: its first stage is
/// a task stage (`TASK_EXT`) the pipeline adds, which reads the draw's three group counts at the
/// address its draw pushes (`PushField::GroupCountsAddress`, placed as the object stage's) and
/// launches that mesh grid, so one form serves a direct draw and an indirect one, whose counts
/// are the guest's buffer. On every committed profile with the mesh stages, mesh_draws' pipeline
/// without its object function has the launcher, the mesh stage and the fragment stage, in that
/// order; the identity-domains test checks each stage.
#[test]
fn a_mesh_pipeline_without_an_object_function_draws_through_a_launcher() {
    use crate::vk::ShaderStage;
    let Some(pipelines) = mesh_draws_pipelines() else {
        return;
    };
    for (stem, object, _, p) in &pipelines {
        if object.is_some() {
            continue;
        }
        let stages: Vec<ShaderStage> = p.stages.iter().map(|m| m.stage).collect();
        assert_eq!(
            stages,
            [
                ShaderStage::TASK_EXT,
                ShaderStage::MESH_EXT,
                ShaderStage::FRAGMENT
            ],
            "{stem}"
        );
        let fields = pushed(p, crate::pipeline::sym::Stage::Object);
        assert_eq!(fields, ["GroupCountsAddress"], "{stem}");
    }
}

/// A mesh render pipeline states each stage's thread maximum by Metal's rule, before any device
/// limit (`GraphicsState::max_total_threads_per_object_threadgroup` and
/// `max_total_threads_per_mesh_threadgroup`): the threads of the descriptor's required size where
/// it states one, else its maximum where it states one, else the function's
/// `[[max_total_threads_per_threadgroup(n)]]`, else 1024, and none for the object stage of a
/// pipeline without an object function, each as the conformance probe `mesh_pipeline_limits.m`
/// measured on an M3 Max. On the first committed profile whose device lists the mesh stages, of
/// `engine/mesh_pipeline_limits` (no function maximum) and `engine/mesh_outputs` (an object
/// function's 64, a mesh function's 32), rasterization disabled.
#[test]
fn a_mesh_pipeline_states_its_thread_maxima_by_metal_s_rule() {
    use crate::budget::Budget;
    use crate::library::Library;
    use crate::pipeline::descriptor::{FunctionDescriptor, MeshPipelineDescriptor, StageSource};
    let (limits, outputs) = (
        engine_fixture("mesh_pipeline_limits"),
        engine_fixture("mesh_outputs"),
    );
    let stem = (threadgroup_profiles()
        .expect("committed profiles")
        .into_iter())
    .map(|(stem, _)| stem)
    .find(|stem| lists_mesh_shader(stem))
    .expect("a committed profile lists the extension");
    let dev = device(&stem);
    let limits = Library::from_air(&limits).expect("library");
    let outputs = Library::from_air(&outputs).expect("library");
    let stage = |library: &Library, name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let (object, mesh) = (
        Some("mesh_pipeline_limits_object"),
        "mesh_pipeline_limits_mesh",
    );
    let (outputs_object, outputs_mesh) = (Some("mesh_outputs_object"), "mesh_outputs_triangles");
    // The library, the object and the mesh function, the descriptor's two required sizes and two
    // maxima, and the stated maxima.
    let rows = [
        (
            &limits,
            object,
            mesh,
            (None, None),
            (None, None),
            (Some(1024), Some(1024)),
        ),
        (
            &limits,
            object,
            mesh,
            (None, None),
            (Some(64), Some(32)),
            (Some(64), Some(32)),
        ),
        (
            &limits,
            None,
            "mesh_pipeline_limits_mesh_alone",
            (None, None),
            (None, None),
            (None, Some(1024)),
        ),
        (
            &limits,
            object,
            mesh,
            (Some([32, 2, 1]), None),
            (None, None),
            (Some(64), Some(1024)),
        ),
        (
            &limits,
            object,
            mesh,
            (None, Some([16, 2, 1])),
            (None, None),
            (Some(1024), Some(32)),
        ),
        (
            &outputs,
            outputs_object,
            outputs_mesh,
            (None, None),
            (None, None),
            (Some(64), Some(32)),
        ),
        (
            &outputs,
            outputs_object,
            outputs_mesh,
            (Some([32, 1, 1]), None),
            (None, None),
            (Some(32), Some(32)),
        ),
    ];
    for (library, object, mesh, required, maxima, stated) in rows {
        let mut d = MeshPipelineDescriptor::new(stage(library, mesh));
        d.object = object.map(|o| stage(library, o));
        d.rasterization_enabled = false;
        (
            d.required_threads_per_object_threadgroup,
            d.required_threads_per_mesh_threadgroup,
        ) = required;
        (
            d.max_total_threads_per_object_threadgroup,
            d.max_total_threads_per_mesh_threadgroup,
        ) = maxima;
        let p = (dev.compile_mesh_pipeline(&d, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{stem} {object:?} {mesh}: {e}"));
        let g = &p.graphics;
        assert_eq!(
            (
                g.max_total_threads_per_object_threadgroup,
                g.max_total_threads_per_mesh_threadgroup
            ),
            stated,
            "{stem} {object:?} {mesh} required {required:?} maxima {maxima:?}"
        );
    }
}

/// A mesh descriptor's required size of more than 1024 threads is refused for either stage, as
/// Metal's descriptor validation ends the process at it (`mesh_pipeline_limits.m`), one of
/// 2^64 + 4 threads, which 64 bits count as 4, among them; one of 1024 is made. On the first
/// committed profile whose device lists the mesh stages.
#[test]
fn a_mesh_descriptor_s_required_size_past_metal_s_limit_is_refused() {
    use crate::budget::Budget;
    use crate::error::{DescriptorError, MeshPipelineProblem};
    use crate::library::Library;
    use crate::pipeline::descriptor::{FunctionDescriptor, MeshPipelineDescriptor, StageSource};
    use crate::pipeline::sym::Stage;
    let limits = engine_fixture("mesh_pipeline_limits");
    let stem = (threadgroup_profiles()
        .expect("committed profiles")
        .into_iter())
    .map(|(stem, _)| stem)
    .find(|stem| lists_mesh_shader(stem))
    .expect("a committed profile lists the extension");
    let dev = device(&stem);
    let library = Library::from_air(&limits).expect("library");
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    for stage in [Stage::Object, Stage::Mesh] {
        for (size, threads) in [
            ([32, 32, 1], None),
            ([2048, 1, 1], Some(2048)),
            ([769_546, 494_770, 48_448_661], Some(u64::MAX)),
        ] {
            let mut d = MeshPipelineDescriptor::new(function("mesh_pipeline_limits_mesh"));
            d.object = Some(function("mesh_pipeline_limits_object"));
            d.rasterization_enabled = false;
            match stage {
                Stage::Object => d.required_threads_per_object_threadgroup = Some(size),
                _ => d.required_threads_per_mesh_threadgroup = Some(size),
            }
            let got = match dev.compile_mesh_pipeline(&d, &Budget::standard()) {
                Ok(_) => None,
                Err(Error::InvalidDescriptor(DescriptorError::MeshPipeline { problem })) => {
                    Some(problem)
                }
                Err(other) => panic!("{stem} {stage:?} {size:?}: {other:?}"),
            };
            let want = threads.map(|threads| MeshPipelineProblem::RequiredOverLimit {
                stage,
                threads,
                limit: 1024,
            });
            assert_eq!(got, want, "{stem} {stage:?} {size:?}");
        }
    }
}

/// The bytes a mesh function's outputs take are held to the device's (`mesh_memory`, whose outputs
/// take exactly the 32,768 bytes every committed profile with the extension allows, where its small
/// outputs share locations and it writes no primitive ID). It draws behind a fragment function that
/// reads its outputs, and behind none; behind one that reads `[[primitive_id]]`, which adds 16
/// bytes at each of its 128 primitives, the pipeline is `Unsupported{MeshShading}` naming
/// `maxMeshOutputMemorySize`, as it is of a mesh function compiled alone, which writes the ID for
/// any fragment function. A mesh function compiled without the ID is `NeedsInput(PrimitiveId)`
/// behind a fragment function that reads it.
#[test]
fn a_mesh_functions_outputs_are_held_to_the_devices_output_memory() {
    use crate::budget::Budget;
    use crate::device::requirements::VkLimit;
    use crate::error::RuntimeInput;
    use crate::library::Library;
    use crate::pipeline::descriptor::{
        ColorAttachmentDescriptor, FunctionDescriptor, MeshPipelineDescriptor, StageSource,
    };
    use crate::spirv::testing::check_words_valid;
    let path = metal2vulkan_devtools::fixtures_dir().join("mesh_memory/mesh_memory.ll");
    let air = llvm_assemble(&path);
    let library = Library::from_air(&air).expect("library");
    let descriptor =
        |name: &str| FunctionDescriptor::new(library.function(name).expect("function"));
    let stage = |name: &str| StageSource::Function(descriptor(name));
    let mut met = 0;
    for (stem, _) in threadgroup_profiles().expect("committed profiles") {
        if !lists_mesh_shader(&stem) {
            continue;
        }
        met += 1;
        let dev = device(&stem);
        assert_eq!(
            dev.profile().limits().mesh.max_mesh_output_memory_size,
            32768,
            "{stem}"
        );
        let past = Needs::AnyOf(vec![vec![Capability::Limit {
            limit: VkLimit::MaxMeshOutputMemorySize,
            required: 32768 + 16 * 128,
            available: 32768,
        }]]);
        let compiled = |mesh: StageSource, fragment: Option<&str>| {
            let mut d = MeshPipelineDescriptor::new(mesh);
            d.rasterization_enabled = fragment.is_some();
            d.fragment = fragment.map(stage);
            for slot in d.color_attachments.iter_mut().take(2) {
                *slot = Some(ColorAttachmentDescriptor::new(
                    crate::metal::PixelFormat::RGBA32Uint,
                ));
            }
            dev.compile_mesh_pipeline(&d, &Budget::standard())
        };
        let mesh = || stage("mesh_memory_mesh");
        for fragment in [None, Some("mesh_memory_fragment")] {
            let p =
                compiled(mesh(), fragment).unwrap_or_else(|e| panic!("{stem} {fragment:?}: {e}"));
            for m in &p.stages {
                check_words_valid(&m.spirv, &p.requirements, dev.profile())
                    .unwrap_or_else(|e| panic!("{stem} {fragment:?} {:?}: L3: {e}", m.stage));
            }
        }
        let alone = |inputs: &LoweringInputs| {
            StageSource::Compiled(
                dev.compile_function(&descriptor("mesh_memory_mesh"), inputs, &Budget::standard())
                    .unwrap_or_else(|e| panic!("{stem}: {e}")),
            )
        };
        for (mesh, fragment) in [
            (mesh(), "mesh_memory_fragment_id"),
            (alone(&LoweringInputs::new()), "mesh_memory_fragment"),
        ] {
            match compiled(mesh, Some(fragment)) {
                Err(Error::Unsupported(u)) => assert_eq!(
                    (u.feature, &u.needs),
                    (Feature::MeshShading, &past),
                    "{stem} {fragment}"
                ),
                other => panic!("{stem} {fragment}: {:?}", other.map(|_| ())),
            }
        }
        let mut without = LoweringInputs::new();
        without.unread_primitive_id = true;
        match compiled(alone(&without), Some("mesh_memory_fragment_id")) {
            Err(Error::NeedsInput(RuntimeInput::PrimitiveId)) => {}
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
    }
    assert!(met > 0, "no committed profile lists the extension");
}

/// A mesh render pipeline's state names the list of what its mesh function emits
/// (`GraphicsState::topology`): lines of `engine/mesh_lines`, triangles and points of
/// `engine/mesh_outputs`, rasterization disabled, on the first committed profile whose device lists
/// the mesh stages.
#[test]
fn a_mesh_pipeline_states_what_its_mesh_function_emits() {
    use crate::budget::Budget;
    use crate::library::Library;
    use crate::pipeline::descriptor::{FunctionDescriptor, MeshPipelineDescriptor, StageSource};
    use crate::vk::PrimitiveTopology as T;
    let (lines, outputs) = (engine_fixture("mesh_lines"), engine_fixture("mesh_outputs"));
    let stem = (threadgroup_profiles()
        .expect("committed profiles")
        .into_iter())
    .map(|(stem, _)| stem)
    .find(|stem| lists_mesh_shader(stem))
    .expect("a committed profile lists the extension");
    let dev = device(&stem);
    let lines = Library::from_air(&lines).expect("library");
    let outputs = Library::from_air(&outputs).expect("library");
    for (library, mesh, want) in [
        (&lines, "mesh_lines_mesh", T::LINE_LIST),
        (&outputs, "mesh_outputs_triangles", T::TRIANGLE_LIST),
        (&outputs, "mesh_outputs_points", T::POINT_LIST),
    ] {
        let function = library.function(mesh).expect("function");
        let mut d =
            MeshPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)));
        d.rasterization_enabled = false;
        let p = (dev.compile_mesh_pipeline(&d, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{stem} {mesh}: {e}"));
        assert_eq!(p.graphics.topology, want, "{stem} {mesh}");
    }
}

/// The opcodes of module `words`, after its header.
fn opcodes(words: &[u32]) -> Vec<u32> {
    let mut ops = Vec::new();
    for inst in spirv_insts(words) {
        ops.push(inst[0] & 0xffff);
    }
    ops
}

/// An object or mesh function's simdgroups run on its stage's own subgroups (`engine/mesh_simd`),
/// as a kernel's do on the compute stage's: on every committed profile whose device lists the mesh
/// extension, an object or mesh function of SIMD-group operations compiles to a module that
/// passes L3 and states full subgroups and a local size multiple of at least 32
/// (`RuntimeFact::LocalSizeConstraint`), and a quad-only object function the same at the size its
/// stage gives, except where its stage pins no size and runs subgroups below 32, which refuses the
/// SIMD-group functions as `Unsupported{SimdWidth}` naming the stage's size control and size
/// (lavapipe; an object or mesh function has no emulated tier). No object or mesh module holds a
/// quad instruction, which Vulkan gives those stages only with
/// `subgroupQuadOperationsInAllStages`: their quads are shuffles.
#[test]
fn object_and_mesh_simdgroups_run_on_their_stages_subgroups() {
    use crate::device::requirements::{VkLimit, VkProperty};
    use crate::pipeline::sym::Stage;
    use crate::pipeline::testing::{engine_fixture, link_and_validate};
    use crate::pipeline::RuntimeFact;
    let bc = engine_fixture("mesh_simd");
    let quads = [
        crate::spv::Op::GroupNonUniformQuadBroadcast as u32,
        crate::spv::Op::GroupNonUniformQuadSwap as u32,
    ];
    let mut refused = Vec::new();
    let mut compiled = 0;
    for (stem, p) in threadgroup_profiles().expect("committed profiles") {
        if !lists_mesh_shader(&stem) {
            continue;
        }
        for (entry, stage, simd) in [
            ("mesh_simd_object", Stage::Object, true),
            ("mesh_simd_mesh", Stage::Mesh, true),
            ("mesh_simd_quads_object", Stage::Object, false),
        ] {
            let what = format!("{stem} {entry}");
            let st = *p.fields().subgroup.stage(stage);
            if simd && !st.pinnable && st.api_size < 32 {
                let u = match compile(&bc, entry, &p) {
                    Err(Error::Unsupported(u)) => u,
                    other => panic!("{what}: {:?}", other.map(|_| ())),
                };
                assert_eq!(u.feature, Feature::SimdWidth, "{what}");
                assert_eq!(
                    u.needs,
                    Needs::AnyOf(vec![vec![
                        Capability::Feature(VkFeature::SubgroupSizeControl),
                        Capability::Property(VkProperty::RequiredSubgroupSizeStage(stage)),
                        Capability::Limit {
                            limit: VkLimit::MaxSubgroupSize,
                            required: 32,
                            available: u64::from(st.api_size),
                        },
                    ]]),
                    "{what}"
                );
                refused.push(what);
                continue;
            }
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let multiple = a.subgroup.local_size_multiple;
            assert!(a.subgroup.full_subgroups, "{what}");
            assert!(
                a.facts
                    .contains(&RuntimeFact::LocalSizeConstraint { multiple }),
                "{what}: {:?}",
                a.facts
            );
            if simd {
                assert!(multiple >= 32, "{what}: {multiple}");
            }
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            assert!(
                !opcodes(&words).iter().any(|op| quads.contains(op)),
                "{what}: a quad instruction"
            );
            compiled += 1;
        }
    }
    assert!(compiled > 0, "no committed profile compiled them");
    let lavapipe = |s: &String| s.contains("lavapipe");
    assert!(refused.iter().all(lavapipe), "{refused:?}");
}

/// Every store into a mesh function's primitive indices is of a whole element: one primitive's
/// indices in one store, never one of its components. AMD's LLPC (AMDVLK 2025.Q2.1) takes a
/// store into one component of a line or triangle index vector as the whole element (its
/// `LowerInOut::writeMeshBuiltInOutput` drops the component, holding GLSL's rule that each element
/// is written whole, which neither SPIR-V nor Vulkan states), so a mesh whose indices Metal's
/// `set_index` and `set_indices` write one at a time drew nothing there. On every committed
/// profile whose device lists `VK_EXT_mesh_shader`, triangle meshes that write their indices with
/// `set_index` (`mesh_draws`, `mesh_order`, at constant and computed indices) and a line mesh that
/// writes them with `set_indices` of two and four lanes (`mesh_outputs`) store into
/// `PrimitiveTriangleIndicesEXT` or `PrimitiveLineIndicesEXT` only through one index, the
/// primitive's.
#[test]
fn every_store_into_the_primitive_indices_is_a_whole_element() {
    use crate::pipeline::testing::{engine_fixture, link_and_validate};
    let (draws, order, outputs) = (
        engine_fixture("mesh_draws"),
        engine_fixture("mesh_order"),
        engine_fixture("mesh_outputs"),
    );
    let mut checked = 0;
    for (stem, p) in threadgroup_profiles().expect("committed profiles") {
        if !lists_mesh_shader(&stem) {
            continue;
        }
        for (bc, entry) in [
            (&draws, "mesh_draws_grid"),
            (&draws, "mesh_draws_mesh"),
            (&order, "mesh_order_solo"),
            (&order, "mesh_order_mesh"),
            (&outputs, "mesh_outputs_lines"),
        ] {
            let what = format!("{stem} {entry}");
            let a = compile(bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let stores = index_stores(&words).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(stores > 0, "{what}: no store into the indices");
            checked += 1;
        }
    }
    assert!(checked > 0, "no committed profile compiled them");
}

/// The stores of module `words` into a variable decorated `PrimitiveLineIndicesEXT` or
/// `PrimitiveTriangleIndicesEXT`, each through at most one index (the whole variable, or one
/// element), or the first that is not.
fn index_stores(words: &[u32]) -> Result<usize, String> {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::{BuiltIn, Decoration, Op};
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).map_err(|e| format!("parse: {e:?}"))?;
    let vectors = [
        BuiltIn::PrimitiveLineIndicesEXT as u32,
        BuiltIn::PrimitiveTriangleIndicesEXT as u32,
    ];
    // Each pointer into the indices: its count of indices below the variable.
    let mut depth = std::collections::BTreeMap::new();
    for i in &module.instructions {
        if let (Op::Decorate, [Operand::IdRef(target), Operand::Word(d), Operand::Word(b), ..]) =
            (i.opcode, &i.operands[..])
        {
            if *d == Decoration::BuiltIn as u32 && vectors.contains(b) {
                depth.insert(*target, 0usize);
            }
        }
    }
    if depth.is_empty() {
        return Err("no line or triangle indices declared".to_string());
    }
    let mut stores = 0;
    for i in &module.instructions {
        match (i.opcode, &i.operands[..], i.result_id) {
            (
                Op::AccessChain | Op::InBoundsAccessChain,
                [Operand::IdRef(base), indices @ ..],
                Some(r),
            ) => {
                if let Some(&d) = depth.get(base) {
                    depth.insert(r, d + indices.len());
                }
            }
            (Op::CopyObject, [Operand::IdRef(x)], Some(r)) => {
                if let Some(&d) = depth.get(x) {
                    depth.insert(r, d);
                }
            }
            (Op::Store, [Operand::IdRef(ptr), ..], _) => match depth.get(ptr) {
                Some(&d) if d > 1 => {
                    return Err(format!(
                        "a store into the indices through %{ptr}, {d} indices deep: one component"
                    ))
                }
                Some(_) => stores += 1,
                None => {}
            },
            _ => {}
        }
    }
    Ok(stores)
}

/// A point mesh whose vertex sizes are computed has one clip distance past its own, which drops a
/// point of a size not greater than 0 (`mesh_point_sizes`); one whose sizes are the constant 3
/// (`mesh_outputs_points`), and a line mesh, have their own only.
#[test]
fn a_computed_size_of_a_mesh_point_takes_a_clip_distance() {
    use crate::pipeline::testing::link_and_validate;
    let (sizes, outputs) = (
        engine_fixture("mesh_point_sizes"),
        engine_fixture("mesh_outputs"),
    );
    let mut checked = 0;
    for (stem, p) in threadgroup_profiles().expect("committed profiles") {
        if !lists_mesh_shader(&stem) {
            continue;
        }
        for (bc, entry, own) in [
            (&sizes, "mesh_point_sizes", Some(1)),
            (&outputs, "mesh_outputs_points", Some(2)),
            (&outputs, "mesh_outputs_lines", None),
        ] {
            let what = format!("{stem} {entry}");
            let a = compile(bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let distances = a.interface.io.builtins.iter().find_map(|b| match b {
                StageBuiltin::ClipDistance { count } => Some(*count),
                _ => None,
            });
            assert_eq!(distances, own, "{what}");
            checked += 1;
        }
    }
    assert!(checked > 0, "no committed profile compiled them");
}

/// Memory ordered at `thread_scope_simdgroup` in an object function: Metal's simdgroup is 32
/// consecutive threads, which may span subgroups where the driver picks the size, so the fence is a
/// `Workgroup` one on every committed profile that makes the function, as a kernel's is
/// (`lower::sync::barrier::scope_on`).
#[test]
fn an_object_function_s_simdgroup_fence_orders_its_workgroup() {
    let path = engine_dir().join("mesh_barrier.ll");
    let text = std::fs::read_to_string(&path).expect("the fixture");
    let entry = "  %5 = icmp eq i32 %2, 0\n  br i1 %5, label %6, label %13\n";
    assert_eq!(text.matches(entry).count(), 1);
    let text = text.replace(
        entry,
        &format!("  call void @air.atomic.fence(i32 1, i32 4, i32 4)\n{entry}"),
    ) + "\ndeclare void @air.atomic.fence(i32, i32, i32)\n";
    let bc = crate::pipeline::testing::llvm_assemble_text(&text);
    let mut made = 0;
    for (stem, p) in threadgroup_profiles().expect("profiles") {
        let Ok(a) = compile(&bc, "mesh_barrier_object", &p) else {
            continue;
        };
        let (_, words) = crate::pipeline::testing::link_standalone(&a, &p)
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let text = crate::spirv::testing::spirv_dis(&words);
        let fences: Vec<&str> = (text.lines())
            .filter_map(|l| l.trim().strip_prefix("OpMemoryBarrier "))
            .filter_map(|l| l.split_whitespace().next())
            .collect();
        assert_eq!(fences, ["%uint_2"], "{stem} ({:?})", a.subgroup);
        made += 1;
    }
    assert!(made > 0, "no profile made the object function");
}

/// An object or mesh entry reads every builtin input itself: the walked body it calls reads the
/// copies the entry stores (`ModuleBuilder::copy_builtin_inputs`). NVIDIA's driver (581.57, an
/// RTX 4060 Laptop GPU) gives a `TaskEXT` or `MeshEXT` entry's `WorkgroupId` and `NumWorkgroups`
/// as zero in a function the entry calls where the entry reads neither itself, so the runtime's
/// `a_mesh_draw_draws_metal_s_grids` drew every mesh threadgroup as the grid's first and launched
/// every object threadgroup's mesh grid as the first's. On every committed profile whose device
/// lists `VK_EXT_mesh_shader`, mesh_draws' and mesh_order's object and mesh functions, and
/// mesh_simd's, whose simdgroups read the subgroup builtins, load builtin inputs in their entry
/// function alone; mesh_simd's are skipped where their stage refuses SIMD-group functions
/// (`object_and_mesh_simdgroups_run_on_their_stages_subgroups`).
#[test]
fn an_object_or_mesh_entry_reads_its_builtin_inputs_itself() {
    use crate::pipeline::testing::link_and_validate;
    let (draws, order, simd) = (
        engine_fixture("mesh_draws"),
        engine_fixture("mesh_order"),
        engine_fixture("mesh_simd"),
    );
    let mut checked = 0;
    for (stem, p) in threadgroup_profiles().expect("committed profiles") {
        if !lists_mesh_shader(&stem) {
            continue;
        }
        for (bc, entry) in [
            (&draws, "mesh_draws_grid"),
            (&draws, "mesh_draws_object"),
            (&draws, "mesh_draws_mesh"),
            (&order, "mesh_order_object"),
            (&order, "mesh_order_mesh"),
            (&order, "mesh_order_solo"),
            (&simd, "mesh_simd_object"),
            (&simd, "mesh_simd_mesh"),
        ] {
            let what = format!("{stem} {entry}");
            let a = match compile(bc, entry, &p) {
                Ok(a) => a,
                Err(Error::Unsupported(u)) if u.feature == Feature::SimdWidth => continue,
                Err(e) => panic!("{what}: {e}"),
            };
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let reads = builtin_input_reads(&words).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(reads > 0, "{what}: no builtin input read");
            checked += 1;
        }
    }
    assert!(checked > 0, "no committed profile compiled them");
}

/// The loads of module `words` through a builtin input (its variable, or a pointer into it),
/// each in the function `OpEntryPoint` names, or the first that is in another function.
fn builtin_input_reads(words: &[u32]) -> Result<usize, String> {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::{Decoration, Op, StorageClass};
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).map_err(|e| format!("parse: {e:?}"))?;
    let mut builtins = std::collections::BTreeSet::new();
    let mut entry = None;
    for i in &module.instructions {
        match (i.opcode, &i.operands[..]) {
            (Op::Decorate, [Operand::IdRef(target), Operand::Word(d), ..])
                if *d == Decoration::BuiltIn as u32 =>
            {
                builtins.insert(*target);
            }
            (Op::EntryPoint, [Operand::Word(_), Operand::IdRef(f), ..]) => entry = Some(*f),
            _ => {}
        }
    }
    let entry = entry.ok_or("no entry point")?;
    // The builtin input variables, and each pointer into one.
    let mut inputs = std::collections::BTreeSet::new();
    let mut function = None;
    let mut reads = 0;
    for i in &module.instructions {
        match (i.opcode, &i.operands[..], i.result_id) {
            (Op::Variable, [Operand::Word(class), ..], Some(r))
                if *class == StorageClass::Input as u32 && builtins.contains(&r) =>
            {
                inputs.insert(r);
            }
            (Op::Function, _, Some(r)) => function = Some(r),
            (Op::FunctionEnd, ..) => function = None,
            (
                Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject,
                [Operand::IdRef(base), ..],
                Some(r),
            ) if inputs.contains(base) => {
                inputs.insert(r);
            }
            (Op::Load, [Operand::IdRef(ptr), ..], _) if inputs.contains(ptr) => {
                if function != Some(entry) {
                    return Err(format!(
                        "a load of builtin input %{ptr} in function {function:?}, not the entry \
                         %{entry}"
                    ));
                }
                reads += 1;
            }
            _ => {}
        }
    }
    Ok(reads)
}

/// A mesh render pipeline made for indirect command buffers reads what a command states in the
/// command's record (`LoweringInputs::mesh_records`): each of its functions that takes a region or a
/// buffer is pushed the record's address and layout word and no region, one that takes neither is
/// pushed nothing of it, the grid stays at its own address, and every stage passes L3. One made
/// without is pushed its regions. On every committed profile with the mesh stages, with an object
/// function and without.
#[test]
fn a_mesh_pipeline_made_for_commands_reads_them_in_their_records() {
    use crate::budget::Budget;
    use crate::library::Library;
    use crate::pipeline::descriptor::{
        ColorAttachmentDescriptor, FunctionDescriptor, MeshPipelineDescriptor, StageSource,
    };
    use crate::pipeline::sym::Stage;
    use crate::spirv::testing::check_words_valid;
    let library = Library::from_air(&engine_fixture("mesh_barrier")).expect("library");
    let stage = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let stems = threadgroup_profiles().expect("committed profiles");
    let stems = (stems.into_iter().map(|(stem, _)| stem)).filter(|stem| lists_mesh_shader(stem));
    let mut compiled = 0;
    for stem in stems {
        let dev = device(&stem);
        for (object, mesh, fragment) in [
            (
                Some("mesh_barrier_object"),
                "mesh_barrier_mesh",
                "mesh_barrier_fragment_writer",
            ),
            (None, "mesh_barrier_grid", "mesh_barrier_fragment"),
        ] {
            for commands in [false, true] {
                let what = format!("{stem} {object:?} commands {commands}");
                let mut d = MeshPipelineDescriptor::new(stage(mesh));
                d.object = object.map(stage);
                d.fragment = Some(stage(fragment));
                d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
                    crate::metal::PixelFormat::RGBA32Uint,
                ));
                d.support_indirect_command_buffers = commands;
                let p = (dev.compile_mesh_pipeline(&d, &Budget::standard()))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                for m in &p.stages {
                    check_words_valid(&m.spirv, &p.requirements, dev.profile())
                        .unwrap_or_else(|e| panic!("{what} {:?}: L3: {e}", m.stage));
                }
                for (of, region, buffers) in [
                    (Stage::Object, object.is_some(), object.is_some()),
                    (Stage::Mesh, true, object.is_none()),
                    (Stage::Fragment, false, object.is_some()),
                ] {
                    let fields = pushed(&p, of);
                    let has = |field: &str| fields.iter().any(|f| f == field);
                    let records = commands && (region || buffers);
                    assert_eq!(
                        (
                            has("IndirectRecords"),
                            has("IndirectLayout"),
                            has("DispatchRegion"),
                            has("GroupCountsAddress"),
                        ),
                        (records, records, region && !commands, of == Stage::Object),
                        "{what} {of:?}: {fields:?}"
                    );
                }
                compiled += 1;
            }
        }
    }
    assert!(compiled > 0, "no committed profile lists the extension");
}

/// A mesh function's `bool` data, of a vertex and of a primitive and of one to three lanes
/// (`engine/mesh_bools`), leaves as a `uint` of 0 or 1 a lane: each user output has the type of the
/// fragment function's input of its key, as a vertex function's does.
#[test]
fn a_mesh_function_s_bools_are_the_fragment_function_s_inputs() {
    use crate::pipeline::stage_io::{IoRole, IoVariable};
    use crate::pipeline::testing::link_and_validate;
    use std::collections::BTreeMap;
    let bc = engine_fixture("mesh_bools");
    let types = |io: &[IoVariable]| -> BTreeMap<_, _> {
        (io.iter())
            .filter_map(|v| match &v.role {
                IoRole::Varying { user, .. } | IoRole::PrimitiveVarying { user } => {
                    Some((user.0.clone(), v.ty))
                }
                _ => None,
            })
            .collect()
    };
    let mut checked = 0;
    for (stem, p) in threadgroup_profiles().expect("committed profiles") {
        if !lists_mesh_shader(&stem) {
            continue;
        }
        let [mesh, fragment] = ["mesh_bools", "mesh_bools_fragment"].map(|entry| {
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {entry}: L3: {e}"));
            a
        });
        let written = types(&mesh.interface.io.outputs);
        assert_eq!(written.len(), 6, "{stem}");
        assert_eq!(written, types(&fragment.interface.io.inputs), "{stem}");
        checked += 1;
    }
    assert!(checked > 0, "no committed profile compiled them");
}

/// Object and mesh functions reading the threadgroup their draw states and their amplification
/// count (`examples/mesh_dispatch_sizes`), as arguments of 32 and of 16 bits and as program-scope
/// variables, compile on every committed profile of a device with mesh shaders: each reads its
/// draw's region, and one with the count as an argument its specialization constant.
#[test]
fn object_and_mesh_functions_read_the_threadgroup_their_draw_states() {
    use crate::pipeline::link::{link, LinkInputs};
    use crate::pipeline::sym::{PushField, SpecKey};
    use crate::pipeline::testing::link_and_validate;
    let path = metal2vulkan_devtools::fixtures_dir().join("examples/mesh_dispatch_sizes.ll");
    let bc = llvm_assemble(&path);
    let mut checked = 0;
    for (stem, p) in threadgroup_profiles().expect("committed profiles") {
        if !lists_mesh_shader(&stem) {
            continue;
        }
        for (entry, counted) in [
            ("sizes_object", true),
            ("sizes_object_ushort", true),
            ("sizes_object_global", false),
            ("sizes_mesh", true),
            ("sizes_mesh_ushort", true),
            ("sizes_mesh_global", false),
        ] {
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {entry}: L3: {e}"));
            let mut fields = a.interface.push.fields.iter();
            assert!(
                fields.any(|f| f.field == PushField::DispatchRegion),
                "{stem} {entry}"
            );
            let linked = link(&[&a], &LinkInputs::standalone(), &p).expect("link");
            let mut constants = linked.specialization.iter().flat_map(|(_, s)| &s.constants);
            assert_eq!(
                constants.any(|c| (c.key, c.default) == (SpecKey::AmplificationCount, 1)),
                counted,
                "{stem} {entry}"
            );
        }
        checked += 1;
    }
    assert!(checked > 0, "no committed profile compiled them");
}

/// The AIR of a mesh function `past` of three vertices and one primitive that ends in the calls
/// `more`: a mesh of `topology`, whose vertices have a varying `v` and, as a point mesh, a size,
/// else two clip distances, and whose primitive has a varying `p`, an id, a culling flag, a layer
/// and a viewport.
fn mesh_ending_in(topology: &str, more: &str) -> String {
    let own = match topology {
        "point" => r#"!"air.point_size", !"air.arg_type_name", !"float", !"air.arg_name", !"s""#,
        _ => {
            r#"!"air.clip_distance", !"air.clip_distance_array_size", i32 2, !"air.arg_type_name", !"float", !"air.arg_name", !"c""#
        }
    };
    format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define void @past(ptr addrspace(7) %m, i32 %at, ptr addrspace(1) %b) {{
  %x = load float, ptr addrspace(1) %b, align 4
  call void @air.set_position_mesh(ptr addrspace(7) %m, i32 %at, <4 x float> zeroinitializer)
  call void @air.set_vertex_data_mesh.f32(ptr addrspace(7) %m, i32 0, i32 %at, float %x)
  call void @air.set_primitive_data_mesh.i1(ptr addrspace(7) %m, i32 0, i32 %at, i1 true)
  call void @air.set_primitive_id_mesh(ptr addrspace(7) %m, i32 %at, i32 7)
  call void @air.set_index_mesh(ptr addrspace(7) %m, i32 %at, i8 0)
  call void @air.set_primitive_count_mesh(ptr addrspace(7) %m, i32 1)
{more}  ret void
}}
declare void @air.set_position_mesh(ptr addrspace(7), i32, <4 x float>)
declare void @air.set_vertex_data_mesh.f32(ptr addrspace(7), i32, i32, float)
declare void @air.set_primitive_data_mesh.i1(ptr addrspace(7), i32, i32, i1)
declare void @air.set_point_size_mesh(ptr addrspace(7), i32, float)
declare void @air.set_clip_distance_mesh(ptr addrspace(7), i32, i32, float)
declare void @air.set_primitive_culled_mesh(ptr addrspace(7), i32, i1)
declare void @air.set_primitive_id_mesh(ptr addrspace(7), i32, i32)
declare void @air.set_render_target_array_index_mesh.i32(ptr addrspace(7), i32, i32)
declare void @air.set_viewport_array_index_mesh.i32(ptr addrspace(7), i32, i32)
declare void @air.set_index_mesh(ptr addrspace(7), i32, i8)
declare void @air.set_indices_mesh.v2i8(ptr addrspace(7), i32, <2 x i8>)
declare void @air.set_indices_mesh.v4i8(ptr addrspace(7), i32, <4 x i8>)
declare void @air.set_primitive_count_mesh(ptr addrspace(7), i32)
!air.mesh = !{{!0}}
!air.version = !{{!17}}
!air.language_version = !{{!18}}
!0 = !{{ptr @past, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !15, !16}}
!3 = !{{i32 0, !"air.mesh", !4, !"air.arg_type_name", !"mesh<V, P, 3, 1, {topology}>", !"air.arg_name", !"m"}}
!4 = !{{!"air.mesh_type_info", !5, !9, i32 3, i32 1, !"air.{topology}"}}
!5 = !{{!6, !7, !8}}
!6 = !{{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!7 = !{{!"air.mesh_vertex_data", i32 0, !"user(v)", !"air.arg_type_name", !"float", !"air.arg_name", !"v"}}
!8 = !{{{own}}}
!9 = !{{!10, !11, !12, !13, !14}}
!10 = !{{!"air.mesh_primitive_data", i32 0, !"user(p)", !"air.arg_type_name", !"bool", !"air.arg_name", !"p"}}
!11 = !{{!"air.primitive_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}}
!12 = !{{!"air.primitive_culled", !"air.arg_type_name", !"bool", !"air.arg_name", !"culled"}}
!13 = !{{!"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}}
!14 = !{{!"air.viewport_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"viewport"}}
!15 = !{{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"at"}}
!16 = !{{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}}
!17 = !{{i32 2, i32 8, i32 0}}
!18 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// A mesh function's write at a constant vertex, primitive, index or clip distance outside its mesh
/// is dropped, as a computed one's is where its test fails: on every committed profile whose device
/// lists the mesh stages, the function that ends in one compiles to a module that passes L3 and
/// holds as many stores as the function without it, where the same write inside the mesh adds one.
/// `set_indices` drops the lanes past the end alone.
#[test]
fn a_mesh_write_at_a_constant_outside_the_mesh_is_dropped() {
    use crate::pipeline::testing::{link_and_validate, llvm_assemble_text};
    let profiles: Vec<_> = (threadgroup_profiles()
        .expect("committed profiles")
        .into_iter())
    .filter(|(stem, _)| lists_mesh_shader(stem))
    .collect();
    assert!(
        !profiles.is_empty(),
        "no committed profile lists the extension"
    );
    // How many more stores the function ending in `more` holds than the one ending in none.
    let added = |topology: &str, more: &str| -> Vec<usize> {
        let [with, without] = [more, ""].map(|m| llvm_assemble_text(&mesh_ending_in(topology, m)));
        let stores = |bc: &[u8], (stem, p): &(String, DeviceProfile)| {
            let a = compile(bc, "past", p).unwrap_or_else(|e| panic!("{stem}: {more}: {e}"));
            let (_, words) =
                link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {more}: L3: {e}"));
            let store = crate::spv::Op::Store as u32;
            opcodes(&words)
                .into_iter()
                .filter(|&op| op == store)
                .count()
        };
        (profiles.iter())
            .map(|p| stores(&with, p) - stores(&without, p))
            .collect()
    };
    // Each write with its index left open, one that lies inside, and those that lie outside. A
    // layer and a viewport are written twice, the index drawn and the index as written.
    let one = |operands: &str| format!("air.set_{operands}");
    let writes = [
        (
            "triangle",
            one("position_mesh(ptr addrspace(7) %m, i32 @, <4 x float> zeroinitializer)"),
            3,
            1,
        ),
        (
            "triangle",
            one("vertex_data_mesh.f32(ptr addrspace(7) %m, i32 0, i32 @, float %x)"),
            3,
            1,
        ),
        (
            "triangle",
            one("clip_distance_mesh(ptr addrspace(7) %m, i32 1, i32 @, float %x)"),
            3,
            1,
        ),
        (
            "triangle",
            one("clip_distance_mesh(ptr addrspace(7) %m, i32 @, i32 2, float %x)"),
            2,
            1,
        ),
        (
            "triangle",
            one("primitive_data_mesh.i1(ptr addrspace(7) %m, i32 0, i32 @, i1 true)"),
            1,
            1,
        ),
        (
            "triangle",
            one("primitive_culled_mesh(ptr addrspace(7) %m, i32 @, i1 true)"),
            1,
            1,
        ),
        (
            "triangle",
            one("primitive_id_mesh(ptr addrspace(7) %m, i32 @, i32 9)"),
            1,
            1,
        ),
        (
            "triangle",
            one("render_target_array_index_mesh.i32(ptr addrspace(7) %m, i32 @, i32 1)"),
            1,
            2,
        ),
        (
            "triangle",
            one("viewport_array_index_mesh.i32(ptr addrspace(7) %m, i32 @, i32 1)"),
            1,
            2,
        ),
        (
            "triangle",
            one("index_mesh(ptr addrspace(7) %m, i32 @, i8 1)"),
            3,
            1,
        ),
        (
            "line",
            one("index_mesh(ptr addrspace(7) %m, i32 @, i8 1)"),
            2,
            1,
        ),
        (
            "point",
            one("index_mesh(ptr addrspace(7) %m, i32 @, i8 1)"),
            1,
            1,
        ),
        (
            "point",
            one("point_size_mesh(ptr addrspace(7) %m, i32 @, float 4.0)"),
            3,
            1,
        ),
    ];
    for (topology, write, len, stores) in &writes {
        let at = |i: &str| format!("  call void @{}\n", write.replace('@', i));
        let last = (len - 1).to_string();
        assert!(
            added(topology, &at(&last)).iter().all(|n| n == stores),
            "{topology} {write} {last}"
        );
        for i in [len.to_string(), (len + 6).to_string(), "-1".to_owned()] {
            let more = added(topology, &at(&i));
            assert!(
                more.iter().all(|&n| n == 0),
                "{topology} {write} {i}: {more:?}"
            );
        }
    }
    // A triangle's three indices: `set_indices` at `at` stores the lanes that name one of them.
    for (lanes, at, stores) in [
        (2, 0, 2),
        (2, 2, 1),
        (2, 3, 1),
        (2, 4, 0),
        (4, 0, 3),
        (4, 4, 0),
    ] {
        let more = added(
            "triangle",
            &format!(
                "  call void @air.set_indices_mesh.v{lanes}i8(ptr addrspace(7) %m, i32 {at}, \
                 <{lanes} x i8> zeroinitializer)\n"
            ),
        );
        assert!(
            more.iter().all(|&n| n == stores),
            "uchar{lanes} at {at}: {more:?}"
        );
    }
}

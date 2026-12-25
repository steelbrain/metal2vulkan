//! The engine mesh executor through the runtime (`metal2vulkan-runtime`).
//!
//! An object or mesh case draws as a consumer draws it, on the runtime's public API alone, on the
//! device a kernel's run opens and under the same validation layer and per-attempt ceilings
//! ([`super::runtime`]), as the Metal oracle draws it (`metal::platform::mesh`): one mesh render
//! pipeline state (`Device::new_mesh_render_pipeline_state`) of the oracle's descriptor
//! (`MeshTemplate::descriptor`: the case's color formats, or the oracle's 1x1 `R8Unorm` sink where
//! it does not rasterize, and its rasterization), the case's own function from the row's AIR and
//! each partner its draw names from the same library, specialized with the case's constants, and
//! the generated stages of a case that states an observation or an object launch from the
//! companion's AIR; the own stage's buffers, argument-buffer members, textures and samplers made
//! as a render case's are and bound through that stage's setters (`set_object_*`, `set_mesh_*`),
//! an object case's threadgroup memory lengths among them;
//! each color target a Shared 2D texture of one sample written from the case's bytes, loaded and
//! stored by the pass; one `draw_mesh_threadgroups` or `draw_mesh_threads` in one command buffer,
//! waited for under the hang protocol, then read back.
//!
//! The row records what the runtime answers, as a draw's does: the state's precision notes on the
//! case's own stage, and the float reductions its AIR calls. A device without the floor's mesh set
//! refuses the state through the translator (`Unsupported{MeshShading}`), a typed refusal on that
//! device; a threadgroup within Metal's maximum and past the state's on the device is the device's
//! limit (`Limit::MeshThreadgroupThreads`, [`runtime::runtime_error`]). A mesh function
//! with a threadgroup memory argument, whose length no call of Metal's sets and whose state the
//! runtime refuses at its creation, never reaches here (`ToolingRequirement::MeshThreadgroupMemory`).

use super::runtime::{self, runtime_error, Identity};
use super::runtime_render::{Stages, Targets};
use super::runtime_textures::Indices;
use crate::candidate::engine::graphics::{RenderFunction, RenderOutput};
use crate::candidate::engine::mesh::{MeshCase, MeshTemplate};
use crate::candidate::engine::{product_refusal, ComputeRun, RunAttempt, RuntimeDraw};
use crate::case::{MeshGrid, Stage};
use crate::check::admission::ExecutorError;
use crate::coverage::ModuleCensus;
use crate::gpu::DeviceType;
use metal2vulkan::library::Library;
use metal2vulkan::pipeline::{
    FunctionDescriptor, MeshPipelineDescriptor, Stage as ShaderStage, StageSource,
};
use metal2vulkan_runtime as rt;

/// The executor a row's environment names.
const EXECUTOR: &str = "runtime-mesh";

/// Draw `case`, whose own function and companion are `draw`'s, through the runtime on the device
/// of `device_type`, as the module documentation says. Refusals are typed as a kernel's run types
/// them (`runtime::execute_runtime`).
pub fn execute_runtime_mesh(
    device_type: DeviceType,
    case_id: &str,
    case: &MeshCase,
    draw: RuntimeDraw<'_>,
) -> RunAttempt {
    runtime::under_validation(|| {
        runtime::attempt_on(device_type, EXECUTOR, |device, identity, environment| {
            run(
                device,
                device_type,
                case_id,
                (case, &draw),
                (identity, environment),
            )
        })
    })
}

/// Make `case`'s mesh render pipeline state on `device`, make and bind what its stages bind, draw
/// it once, wait, and read its output back.
fn run(
    device: &rt::Device,
    device_type: DeviceType,
    case_id: &str,
    (case, draw): (&MeshCase, &RuntimeDraw<'_>),
    (identity, environment): (&Identity, &serde_json::Value),
) -> Result<ComputeRun, ExecutorError> {
    let _grant = runtime::sampler_grant(device)?;
    let descriptor = descriptor(case, draw)?;
    let state = runtime::made_within(|numbered| {
        device.new_mesh_render_pipeline_state(&descriptor, |samplers| numbered(samplers))
    })?;
    let mut indices = Indices::new();
    let stages = case
        .stages()
        .map(|(stage, function)| (stage, function, stage == case.stage));
    let stages = Stages::make(device, device_type, stages, draw, &mut indices)?;
    let targets = Targets::of_colors(device, &case.color_targets, &mut indices)?;
    let label = crate::gpu::wait::SubmissionLabel {
        case_id: case_id.into(),
        module_sha256: crate::hash::sha256_bytes(draw.bitcode),
    };
    crate::gpu::wait::with_submission_label(label, || {
        runtime::submitted(
            device,
            device_type,
            "a mesh draw through the runtime",
            |command_buffer| {
                let fail = |what: &'static str| move |error: rt::Error| runtime_error(what, error);
                let mut encoder = command_buffer
                    .render_command_encoder(&targets.pass(0, None))
                    .map_err(fail("the render encoder"))?;
                encoder
                    .set_render_pipeline_state(&state)
                    .map_err(fail("the pipeline state"))?;
                stages.bind(&mut encoder)?;
                for (&index, &length) in &case.object_threadgroup_lengths {
                    encoder
                        .set_object_threadgroup_memory_length(length, index)
                        .map_err(fail("an object threadgroup memory length"))?;
                }
                let sizes = (
                    case.threads_per_object_threadgroup,
                    case.threads_per_mesh_threadgroup,
                );
                match case.grid {
                    MeshGrid::Threadgroups(groups) => {
                        encoder.draw_mesh_threadgroups(groups, sizes.0, sizes.1)
                    }
                    MeshGrid::Threads(threads) => {
                        encoder.draw_mesh_threads(threads, sizes.0, sizes.1)
                    }
                }
                .map_err(fail("the mesh draw"))?;
                encoder.end_encoding();
                Ok(())
            },
        )
    })?;
    let output = match case.output {
        RenderOutput::Function(stage, output) => {
            stages.output(stage, output, case.function(stage))?
        }
        output => targets.output(device, device_type, &case.color_targets, output)?,
    };
    Ok(runtime::ran(
        identity,
        environment,
        output,
        ModuleCensus {
            stage: match case.stage {
                ShaderStage::Object => Stage::Object,
                _ => Stage::Mesh,
            },
            strategies: draw
                .reductions
                .iter()
                .map(|&name| name.to_owned())
                .collect(),
            precision: state.precision_notes().into_iter().collect(),
        },
    ))
}

/// The case's `MTLMeshRenderPipelineDescriptor` as the Metal oracle makes it
/// ([`MeshTemplate::descriptor`]): each generated stage's function from the companion's library,
/// and the case's own and each partner it names from the row's library, specialized with the
/// case's constants. An object or mesh case's function links nothing: the case schema refuses its
/// visible-function references and tables.
fn descriptor(
    case: &MeshCase,
    draw: &RuntimeDraw<'_>,
) -> Result<MeshPipelineDescriptor, ExecutorError> {
    if !draw.linked.is_empty() {
        return Err(ExecutorError::Failed(
            "an object or mesh case's function links a module: the case schema refuses its \
             visible-function references"
                .into(),
        ));
    }
    let own = Library::from_air(draw.bitcode).map_err(|error| product_refusal(&error))?;
    let companion = draw
        .companion
        .map(Library::from_air)
        .transpose()
        .map_err(|error| product_refusal(&error))?;
    let function = |stage: ShaderStage, function: &RenderFunction| {
        let library = match case.generated.contains(&stage) {
            true => companion.as_ref().ok_or_else(|| {
                ExecutorError::Failed(format!("{stage:?}'s generated stage has no library"))
            })?,
            false => &own,
        };
        let made = library
            .function(&function.entry)
            .map_err(|error| product_refusal(&error))?;
        let mut made = FunctionDescriptor::new(made).with_specialized(true);
        made.constants = function.constants.clone();
        Ok::<_, ExecutorError>(StageSource::Function(made))
    };
    let object = (case.object.as_ref())
        .map(|object| function(ShaderStage::Object, object))
        .transpose()?;
    let mesh = function(ShaderStage::Mesh, &case.mesh)?;
    let fragment = (case.fragment.as_ref())
        .map(|fragment| function(ShaderStage::Fragment, fragment))
        .transpose()?;
    MeshTemplate::of(case)
        .descriptor(object, mesh, fragment)
        .map_err(|error| product_refusal(&error))
}

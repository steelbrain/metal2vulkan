//! A mesh render pipeline state (`Device::new_mesh_render_pipeline_state`), under a device cfg on
//! every device of the cfg's kind. Where device creation enabled the mesh set
//! (`VK_EXT_mesh_shader` with `taskShader`, `meshShader`, `multiDrawIndirect` and
//! `drawIndirectCount`), each state is made and its one `VkPipeline` with it
//! (`finish_pipeline`), it answers Metal's thread maxima capped by its stage's device limits,
//! Metal's widths and mesh-grid maximum, and a draw of primitives with it is
//! `Refusal::MeshDraw`. Elsewhere each state is refused, naming `MeshShading`.
//!
//! `engine/mesh_pipeline_limits` gives the states of the conformance suite's `mesh-limits` cases,
//! rasterization disabled; `engine/mesh_draws` a rasterizing one into two `RGBA32Uint` colours,
//! with and without its object function.
//!
//! `llvm-as` assembles the functions; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{library, pass, target};
    use crate::{
        ColorAttachmentDescriptor, Device, Error, FunctionDescriptor, MeshPipelineDescriptor,
        PixelFormat, PrimitiveType, Refusal, RenderPipelineState, StageSource, TextureUsage,
    };
    use metal2vulkan::error::Feature;
    use metal2vulkan::library::Library;
    use metal2vulkan_devtools::engine_dir;

    /// Metal's `maxTotalThreadgroupsPerMeshGrid` where the descriptor states 0.
    const METAL_GRID: u32 = 1 << 20;

    /// The state of `d` on `device`, its `VkPipeline` made; None where the device has no mesh set
    /// (`listed` false) and the translator refuses it naming `MeshShading`.
    fn made(
        name: &str,
        device: &Device,
        d: &MeshPipelineDescriptor,
        listed: bool,
    ) -> Option<RenderPipelineState> {
        let state =
            match device.new_mesh_render_pipeline_state(d, crate::tests::no_constexpr_samplers) {
                Ok(state) => state,
                Err(Error::Translation {
                    error: metal2vulkan::error::Error::Unsupported(u),
                    ..
                }) if !listed => {
                    assert_eq!(u.feature, Feature::MeshShading, "{name}: {u:?}");
                    return None;
                }
                Err(error) => panic!("{name}: {error}"),
            };
        assert!(listed, "{name}: a mesh state made without the mesh set");
        (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: finished: {error}"));
        Some(state)
    }

    /// A function of `library` as a stage.
    fn function(library: &Library, name: &str) -> StageSource {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    }

    /// Each state of `mesh_pipeline_limits` answers Metal's maxima, each thread maximum the least
    /// of Metal's rule (the descriptor's, else 1024) and its stage's device limits, its widths 32
    /// where it has the stage, and the descriptor's mesh-grid maximum, else Metal's 1,048,576; a
    /// state without an object function answers 0 for its object stage. A draw of primitives with
    /// one is refused.
    #[test]
    fn a_mesh_state_answers_metal_s_maxima_within_the_device_s() {
        let Some(limits) = library(&engine_dir().join("mesh_pipeline_limits.ll")) else {
            return;
        };
        let object = Some("mesh_pipeline_limits_object");
        let (mesh, alone) = (
            "mesh_pipeline_limits_mesh",
            "mesh_pipeline_limits_mesh_alone",
        );
        each_device("mesh_state", |name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            let held = device.core().translator.profile().limits().mesh;
            let task = (held.max_task_work_group_invocations).min(held.max_task_work_group_size[0]);
            let stage =
                (held.max_mesh_work_group_invocations).min(held.max_mesh_work_group_size[0]);
            // The object and mesh functions, the descriptor's object, mesh and grid maxima (0 for
            // none), and the answers: the object and mesh thread maxima, the object width and the
            // grid maximum.
            let rows = [
                (
                    object,
                    mesh,
                    [0, 0, 0],
                    [task.min(1024), stage.min(1024), 32, METAL_GRID],
                ),
                (object, mesh, [64, 32, 8], [64, 32, 32, 8]),
                (None, alone, [0, 0, 0], [0, stage.min(1024), 0, METAL_GRID]),
                (None, alone, [0, 0, 8], [0, stage.min(1024), 0, 8]),
            ];
            let mut drawn = None;
            for (object, mesh, [max_object, max_mesh, grid], want) in rows {
                let mut d = MeshPipelineDescriptor::new(function(&limits, mesh));
                d.object = object.map(|o| function(&limits, o));
                d.rasterization_enabled = false;
                d.max_total_threads_per_object_threadgroup = (max_object > 0).then_some(max_object);
                d.max_total_threads_per_mesh_threadgroup = (max_mesh > 0).then_some(max_mesh);
                d.max_total_threadgroups_per_mesh_grid = (grid > 0).then_some(grid);
                let case = format!("{name}: {object:?} {mesh} {max_object} {max_mesh} {grid}");
                let Some(state) = made(&case, &device, &d, listed) else {
                    continue;
                };
                let answers = [
                    state.max_total_threads_per_object_threadgroup(),
                    state.max_total_threads_per_mesh_threadgroup(),
                    state.object_thread_execution_width(),
                    state.max_total_threadgroups_per_mesh_grid(),
                ];
                assert_eq!(answers, want, "{case}");
                assert_eq!(state.mesh_thread_execution_width(), 32, "{case}");
                assert_eq!(state.required_threads_per_object_threadgroup(), [0; 3]);
                assert_eq!(state.required_threads_per_mesh_threadgroup(), [0; 3]);
                drawn = Some(state);
            }
            let Some(state) = drawn else {
                println!("mesh_state: {name}: no mesh set; every mesh state is refused");
                return;
            };
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (encoder.set_render_pipeline_state(&state))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let drawn = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
            assert!(
                matches!(drawn, Err(Error::Refused(Refusal::MeshDraw))),
                "{name}: a draw of primitives with a mesh state: {drawn:?}"
            );
            encoder.end_encoding();
        });
    }

    /// `mesh_draws`' rasterizing state into two `RGBA32Uint` colours, with and without its object
    /// function, is made with its `VkPipeline` wherever the device has the mesh set: its fragment
    /// function reads the mesh function's per-primitive outputs.
    #[test]
    fn a_rasterizing_mesh_state_makes_its_pipeline() {
        let Some(draws) = library(&engine_dir().join("mesh_draws.ll")) else {
            return;
        };
        each_device("mesh_state_drawn", |name, _, device| {
            let listed = (device.extensions().iter())
                .any(|enabled| enabled.as_c_str() == ash::ext::mesh_shader::NAME);
            for (object, mesh) in [
                (None, "mesh_draws_grid"),
                (Some("mesh_draws_object"), "mesh_draws_mesh"),
            ] {
                let mut d = MeshPipelineDescriptor::new(function(&draws, mesh));
                d.object = object.map(|o| function(&draws, o));
                d.fragment = Some(function(&draws, "mesh_draws_fragment"));
                for color in d.color_attachments.iter_mut().take(2) {
                    *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
                }
                let case = format!("{name}: {object:?} {mesh}");
                if made(&case, &device, &d, listed).is_none() {
                    println!("mesh_state_drawn: {case}: no mesh set; the state is refused");
                }
            }
        });
    }
}

//! The driver's make of a render content lowered for a 4:2:2 texture
//! (`LoweringInputs::chroma_pairs`) beside the same state's own content, under a device cfg on
//! every device of the cfg's kind: `colored_vertex` with the owned fixture `device_level`'s
//! `dl_runtime`, one sample of texture 0 through the runtime sampler at sampler 0. Each content's
//! main pipeline is made by `finish_pipeline`, and the test prints its `vkCreateGraphicsPipelines`
//! time (`Metrics::pipeline_creation_nanos`) and its modules' SPIR-V bytes. The driver's own
//! shader cache is the job's: a job that times a cold make gives the process an empty one.
//!
//! `llvm-as` assembles the functions; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::kernel_map::Chroma;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples, library};
    use crate::{FunctionDescriptor, PixelFormat, RenderPipelineState, StageSource};
    use metal2vulkan_devtools::engine_dir;

    #[test]
    fn four_two_two_content_make_time() {
        let (Some(examples), Some(levels)) =
            (examples(), library(&engine_dir().join("device_level.ll")))
        else {
            return;
        };
        let mut d = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            levels.function("dl_runtime").expect("the function"),
        )));
        each_device("4:2:2 content make time", |name, _, device| {
            let made = |what: &str, state: &RenderPipelineState| {
                let before = device.counters().metrics();
                (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                let after = device.counters().metrics();
                let created = after.pipelines_created - before.pipelines_created;
                let nanos = after.pipeline_creation_nanos - before.pipeline_creation_nanos;
                println!(
                    "{name}: {what}: {created} pipeline in {:.1} ms, {} bytes of SPIR-V",
                    nanos as f64 / 1e6,
                    state.allocated_size()
                );
                assert_eq!(created, 1, "{name}: {what}: the pipelines made");
            };
            let state = (device.new_render_pipeline_state(&d, |samplers| {
                assert!(samplers.is_empty(), "{name}: {samplers:?}");
                Ok(Vec::new())
            }))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            made("plain", &state);
            let before = device.counters().metrics();
            let chroma = Chroma {
                slots: [0, 1],
                handles: false,
            };
            let decoded = (state.for_draws(&device, (0, [0; 2], chroma)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let after = device.counters().metrics();
            assert_eq!(after.chroma_contents - before.chroma_contents, 1, "{name}");
            println!(
                "{name}: 4:2:2 content translated in {:.1} ms",
                (after.translation_nanos - before.translation_nanos) as f64 / 1e6
            );
            made("4:2:2", &decoded);
        });
    }
}

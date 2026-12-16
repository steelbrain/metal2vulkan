//! The driver's make of a render content lowered for a 4:2:2 texture
//! (`LoweringInputs::chroma_pairs`) beside the same state's own content, under a device cfg on
//! every device of the cfg's kind: `colored_vertex` with the owned fixture `device_level`'s
//! `dl_runtime`, one sample of texture 0 through the runtime sampler at sampler 0, decoded at
//! texture 0; and `grd_half_many_samples` drawn by `grd_many_vertex`, 40 samples of each of its
//! eight textures through one runtime sampler, decoded at texture 3 (40 sites). Each content's
//! main pipeline is made by `finish_pipeline`, and the test prints its `vkCreateGraphicsPipelines`
//! time (`Metrics::pipeline_creation_nanos`), its translation's and its modules' SPIR-V bytes. The
//! driver's own shader cache is the job's: a job that times a cold make gives the process an empty
//! one.
//!
//! `llvm-as` assembles the functions; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::kernel_map::{Aliases, Chroma};
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples, forms, library};
    use crate::tests::labels::Label;
    use crate::{
        ColorAttachmentDescriptor, FunctionDescriptor, PixelFormat, RenderPipelineDescriptor,
        RenderPipelineState, StageSource,
    };
    use metal2vulkan_devtools::engine_dir;

    #[test]
    fn four_two_two_content_make_time() {
        let (Some(examples), Some(levels), Some(many)) = (
            examples(),
            library(&engine_dir().join("device_level.ll")),
            library(&engine_dir().join("grd_half_many_samples.ll")),
        ) else {
            return;
        };
        let function = |library: &crate::Library, name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut one = descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        one.fragment = Some(function(&levels, "dl_runtime"));
        let mut forty = RenderPipelineDescriptor::new(function(&many, "grd_many_vertex"));
        forty.fragment = Some(function(&many, "grd_half_many_samples"));
        for color in &mut forty.color_attachments[..2] {
            *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        }
        let cases = [("1 site", one, 1u128), ("40 sites", forty, 1 << 3)];
        each_device(Label::Chroma422ContentMakeTime, |name, _, device| {
            for (case, d, slots) in &cases {
                let made = |what: &str, state: &RenderPipelineState| {
                    let before = device.counters().metrics();
                    (state.finish_pipeline())
                        .unwrap_or_else(|error| panic!("{name}: {case}: {what}: {error}"));
                    let after = device.counters().metrics();
                    let created = after.pipelines_created - before.pipelines_created;
                    let nanos = after.pipeline_creation_nanos - before.pipeline_creation_nanos;
                    println!(
                        "{name}: {case}: {what}: {created} pipeline in {:.1} ms, {} bytes of SPIR-V",
                        nanos as f64 / 1e6,
                        state.allocated_size()
                    );
                    assert_eq!(
                        created,
                        forms(&device),
                        "{name}: {case}: {what}: the pipelines made"
                    );
                };
                let state = (device.new_render_pipeline_state(d, |samplers| {
                    assert!(samplers.is_empty(), "{name}: {case}: {samplers:?}");
                    Ok(Vec::new())
                }))
                .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                made("plain", &state);
                let before = device.counters().metrics();
                let chroma = Chroma {
                    slots: [0, *slots],
                    ..Chroma::default()
                };
                let decoded = (state.for_draws(&device, (0, &Aliases::default(), chroma)))
                    .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                let after = device.counters().metrics();
                let contents = after.chroma_contents - before.chroma_contents;
                assert_eq!(contents, 1, "{name}: {case}");
                println!(
                    "{name}: {case}: 4:2:2 content translated in {:.1} ms",
                    (after.translation_nanos - before.translation_nanos) as f64 / 1e6
                );
                made("4:2:2", &decoded);
            }
        });
    }
}

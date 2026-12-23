//! The two render pass object forms of a render content on a device without the attachment
//! feedback loop (`RenderCompiled::bare`): one make of a class makes both forms' `VkPipeline`s
//! (`RenderCompiled::make_formed`).
//!
//! Under a device cfg, on every device of the cfg's kind without the loop (CI's lavapipe leg
//! through the no-feedback-loop shim), of the owned fixture `examples/runtime_examples.ll`'s
//! `colored_vertex` and `colored_fragment`: the state's `finish_pipeline` makes the two forms'
//! main pipelines at once, each form's make meeting the other's in flight (a make whose forms run
//! one after the other meets none, each giving up its wait), and keeps each in its form's cell:
//! two pipelines made, one main pipeline finished, and a draw of either form then makes nothing
//! and waits for nothing. A device with the loop makes one form and is passed over, visibly.
//!
//! `llvm-as` assembles the fixture; without it a device test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::render::Raster;
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples, unfinished};
    use crate::tests::labels::Label;
    use crate::PixelFormat;
    use ash::vk;

    #[test]
    fn a_finish_makes_both_forms_at_once_and_keeps_each() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::FormedMakes, |name, _, device| {
            if device.core().capabilities.feedback_loop {
                println!("{name}: the attachment feedback loop: one form, passed over");
                return;
            }
            let counters = device.counters();
            let state = unfinished(name, &device, &plain);
            let compiled = &*state.inner.compiled;
            compiled.meeting.hold();
            let before = counters.metrics();
            (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: finished: {error}"));
            assert_eq!(
                compiled.meeting.met(),
                2,
                "{name}: each form's make met the other's in flight"
            );
            let finished = counters.metrics();
            assert_eq!(
                (
                    finished.pipelines_created - before.pipelines_created,
                    finished.finished_pipelines - before.finished_pipelines,
                ),
                (2, 1),
                "{name}: pipelines made, main pipelines finished"
            );
            let draw = |inputs| {
                (compiled.pipeline(
                    vk::PrimitiveTopology::TRIANGLE_LIST,
                    Raster::default(),
                    false,
                    inputs,
                ))
                .unwrap_or_else(|error| panic!("{name}: a draw of form {inputs}: {error}"))
            };
            let (own, bare) = (draw(true), draw(false));
            assert!(
                own != vk::Pipeline::null() && bare != vk::Pipeline::null() && own != bare,
                "{name}: each form's cell holds its own pipeline"
            );
            let drawn = counters.metrics();
            assert_eq!(
                (
                    drawn.pipelines_created - finished.pipelines_created,
                    drawn.first_use_waits - finished.first_use_waits,
                ),
                (0, 0),
                "{name}: a draw of either form made nothing and waited for nothing"
            );
            println!("{name}: finish_pipeline made both forms' main pipelines at once");
        });
    }
}

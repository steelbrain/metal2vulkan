//! A render content's `VkPipeline`s as graphics pipeline libraries
//! (`floor::Capabilities::pipeline_libraries`): on a device with them, the content's main
//! pipeline makes two libraries, the triangle class's front (its vertex input interface and
//! pre-rasterization shaders) and the content's back (its fragment shader and fragment output
//! interface), and links them; its first draw of lines, its first draw of points, its first draw
//! under the depth clip mode `Clamp` and its first draw of lines under `Clamp` each make that
//! class's front for that mode alone and link it with the same back; and each library lives as
//! long as its content. In the view of a device that lists neither extension
//! (`DeviceOptions::without`), each `VkPipeline` is made whole and no library is made. In the view
//! of a device without the attachment feedback loop's extensions, a content whose fragment
//! function reads its attachment, through an input attachment there, makes the same counts in
//! both render pass object forms, under the validation layer. Every `vkCreateGraphicsPipelines`
//! call of such a content, a link's included, names its form's render pass object on a device
//! without the loop and none on a device with it.
//!
//! Under a device cfg, on every device of the cfg's kind, of the owned fixture
//! `examples/runtime_examples.ll`'s `colored_vertex` and `colored_fragment`, or for the view
//! without the loop its `own_pixel_fragment`, which reads its attachment, its descriptor naming no
//! class. On a device without the attachment feedback loop each make makes the pipeline of
//! both render pass object forms (`RenderCompiled::make_formed`), each of its own libraries, so
//! twice as many are made. Lavapipe offers the libraries, so under `m2v_cpu_icd` the test asserts
//! that its own form links them.
//!
//! `llvm-as` assembles the fixture; without it a device test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::floor::{ATTACHMENT_READ_EXTENSIONS, PIPELINE_LIBRARY_EXTENSIONS};
    use crate::render::Raster;
    use crate::tests::command::on_device::{each_device_with, within};
    use crate::tests::draw::on_device::{descriptor, examples, forms, state};
    use crate::tests::labels::Label;
    use crate::{Device, DeviceOptions, Gauges, Metrics, PixelFormat, RenderPipelineDescriptor};
    use ash::vk;

    /// The pipelines created, those linked and the libraries made, of `metrics`.
    fn made(metrics: &Metrics) -> [u64; 3] {
        [
            metrics.pipelines_created,
            metrics.pipelines_linked,
            metrics.libraries_made,
        ]
    }

    #[test]
    fn every_device_links_a_content_s_pipelines_from_libraries_that_live_as_long_as_it() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device_with(
            Label::PipelineLibraries,
            DeviceOptions::default,
            |name, _, device| {
                #[cfg(m2v_cpu_icd)]
                assert!(
                    device.core().pipeline_libraries,
                    "{name}: lavapipe offers the libraries"
                );
                makes(name, device, &plain);
            },
        );
    }

    #[test]
    fn a_device_without_the_libraries_makes_each_pipeline_whole() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: PIPELINE_LIBRARY_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(Label::PipelineLibrariesWhole, options, |name, _, device| {
            assert!(
                !device.core().pipeline_libraries,
                "{name}: the view without the extensions links"
            );
            makes(name, device, &plain);
        });
    }

    #[test]
    fn a_device_without_the_loop_links_a_content_that_reads_its_attachment() {
        let Some(library) = examples() else {
            return;
        };
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(
            Label::PipelineLibrariesNoLoop,
            options,
            |name, _, device| {
                assert!(
                    !device.core().feedback_loop,
                    "{name}: the view without the loop's extensions has the loop"
                );
                #[cfg(m2v_cpu_icd)]
                assert!(
                    device.core().pipeline_libraries,
                    "{name}: lavapipe offers the libraries"
                );
                makes(name, device, &own);
            },
        );
    }

    #[test]
    fn every_device_names_its_form_s_render_pass_at_each_pipeline_and_link() {
        let Some(library) = examples() else {
            return;
        };
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        each_device_with(
            Label::PipelineLibrariesPasses,
            DeviceOptions::default,
            |name, _, device| names(name, &device, &own),
        );
    }

    #[test]
    fn a_device_without_the_loop_names_its_form_s_render_pass_at_each_pipeline_and_link() {
        let Some(library) = examples() else {
            return;
        };
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(
            Label::PipelineLibrariesNoLoopPasses,
            options,
            |name, _, device| {
                assert!(
                    !device.core().feedback_loop,
                    "{name}: the view without the loop's extensions has the loop"
                );
                names(name, &device, &own);
            },
        );
    }

    /// The render pass object each `vkCreateGraphicsPipelines` call's create info names
    /// (`RenderCompiled::passes`), of a state of `own` on `device` with its triangle and line
    /// classes made: on a device without the feedback loop, every call of a form, a library's, a
    /// link's or a whole pipeline's, names that form's one render pass object; on a device with
    /// it, every call names none (dynamic rendering). A device with graphics pipeline libraries
    /// links the two classes' pipelines of each form.
    fn names(name: &str, device: &Device, own: &RenderPipelineDescriptor) {
        let state = state(name, device, own);
        let compiled = &*state.inner.compiled;
        (compiled.pipeline(
            vk::PrimitiveTopology::LINE_LIST,
            Raster::default(),
            false,
            true,
        ))
        .unwrap_or_else(|error| panic!("{name}: lines: {error}"));
        let passes = lock(&compiled.passes).clone();
        let links = (passes.iter()).filter(|&&(_, linked, _)| linked).count() as u64;
        let want = match device.core().pipeline_libraries {
            true => 2 * forms(device),
            false => 0,
        };
        assert_eq!(links, want, "{name}: the links of {passes:?}");
        let looped = device.core().feedback_loop;
        for inputs in [true, false] {
            let form: Vec<_> = (passes.iter())
                .filter(|&&(of, _, _)| of == inputs)
                .map(|&(_, linked, pass)| (linked, pass))
                .collect();
            let pass = match looped {
                true => Some(vk::RenderPass::null()),
                false => form.first().map(|&(_, pass)| pass),
            };
            assert!(
                looped || pass.is_some_and(|pass| pass != vk::RenderPass::null()),
                "{name}: the form's calls (own inputs {inputs}) name a render pass object: {form:?}"
            );
            assert!(
                (form.iter()).all(|&(_, named)| Some(named) == pass),
                "{name}: each call of the form (own inputs {inputs}) names {pass:?}: {form:?}"
            );
        }
        println!(
            "pipeline_libraries_passes: {name}: {} calls, {links} links, each naming {}",
            passes.len(),
            match looped {
                true => "no render pass object",
                false => "its form's render pass object",
            }
        );
    }

    /// The makes of a state of `plain` on `device`, in its form: the counts of pipelines, links
    /// and libraries each first draw adds, none for a later draw of a class made, the libraries
    /// live, and every gauge at 0 once the state and the device are gone.
    fn makes(name: &str, device: Device, plain: &RenderPipelineDescriptor) {
        let linked = device.core().pipeline_libraries;
        let forms = forms(&device);
        let counters = device.counters();
        let before = made(&counters.metrics());
        let since = || {
            let now = made(&counters.metrics());
            [0, 1, 2].map(|at| now[at] - before[at])
        };
        // The expected counts: each make one pipeline of each form, and in the library form one
        // link and the libraries it adds.
        let mut want = [0; 3];
        let mut step = |libraries: u64| {
            want[0] += forms;
            if linked {
                want[1] += forms;
                want[2] += forms * libraries;
            }
            want
        };
        let state = state(name, &device, plain);
        assert_eq!(since(), step(2), "{name}: the finished triangle class");
        let compiled = &*state.inner.compiled;
        let pipeline = |class, raster| {
            (compiled.pipeline(class, raster, false, true)).unwrap_or_else(|error| {
                panic!("{name}: class {} {raster:?}: {error}", class.as_raw())
            })
        };
        let lines = pipeline(vk::PrimitiveTopology::LINE_LIST, Raster::default());
        assert_eq!(since(), step(1), "{name}: the first draw of lines");
        let points = pipeline(vk::PrimitiveTopology::POINT_LIST, Raster::default());
        assert_eq!(since(), step(1), "{name}: the first draw of points");
        let clamped = Raster {
            clamp: true,
            ..Raster::default()
        };
        let triangles = pipeline(vk::PrimitiveTopology::TRIANGLE_LIST, clamped);
        assert_eq!(since(), step(1), "{name}: the first draw under Clamp");
        let clamped_lines = pipeline(vk::PrimitiveTopology::LINE_STRIP, clamped);
        assert_eq!(
            since(),
            step(1),
            "{name}: the first draw of lines under Clamp"
        );
        // A class's later draws make nothing.
        assert_eq!(
            pipeline(vk::PrimitiveTopology::LINE_STRIP, Raster::default()),
            lines,
            "{name}: a strip of the line class"
        );
        assert_eq!(
            pipeline(vk::PrimitiveTopology::POINT_LIST, Raster::default()),
            points
        );
        assert_eq!(
            pipeline(vk::PrimitiveTopology::TRIANGLE_STRIP, clamped),
            triangles
        );
        assert_eq!(
            pipeline(vk::PrimitiveTopology::LINE_LIST, clamped),
            clamped_lines
        );
        assert_eq!(since(), want, "{name}: no make past the first");
        let gauges = counters.gauges();
        let live = if linked { 6 * forms } else { 0 };
        assert_eq!(gauges.libraries, live, "{name}: the content's libraries");
        println!(
            "pipeline_libraries: {name}: {} form: pipelines created, linked, libraries made {:?}; \
             libraries live {}",
            if linked { "library" } else { "whole" },
            since(),
            gauges.libraries
        );
        drop(state);
        drop(device);
        within("the teardown", || counters.gauges() == Gauges::default());
    }
}

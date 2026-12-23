//! A render content's `VkPipeline`s as graphics pipeline libraries
//! (`floor::Capabilities::pipeline_libraries`): on a device with them, the content's main
//! pipeline makes two libraries, the triangle class's front (its vertex input interface and
//! pre-rasterization shaders) and the content's back (its fragment shader and fragment output
//! interface), and links them; its first draw of lines, its first draw of points, its first draw
//! under the depth clip mode `Clamp` and its first draw of lines under `Clamp` each make that
//! class's front for that mode alone and link it with the same back, found made; each library
//! and link is counted by its part with its time, and the state's content as one make, its
//! fragment function's lowering within its render translation, none past its creation; and each
//! library lives as long as its content. In the view of a device that lists neither extension
//! (`DeviceOptions::without`), each `VkPipeline` is made whole and no library is made. In the view
//! of a device without the attachment feedback loop's extensions, a content whose fragment
//! function reads its attachment, through an input attachment there, makes the same counts in
//! both render pass object forms, under the validation layer. Every `vkCreateGraphicsPipelines`
//! call of such a content, a link's included, names its form's render pass object on a device
//! without the loop and none on a device with it. In that view, on a device that offers raster
//! order (`floor::Capabilities::raster_order`), the own inputs form's render pass object orders
//! input attachment reads within a draw and the no inputs form's does not, and of the calls that
//! set state only the own inputs form's of a content that reads input attachments take the blend
//! flag that orders them: a content of `colored_fragment`, which reads none, takes none in the
//! same ordered subpass.
//!
//! Under a device cfg, on every device of the cfg's kind, of the owned fixture
//! `examples/runtime_examples.ll`'s `colored_vertex` and `colored_fragment`, or for the view
//! without the loop its `own_pixel_fragment`, which reads its attachment (for raster order, both),
//! its descriptor naming no class. On a device without the attachment feedback loop each make
//! makes the pipeline of both render pass object forms (`RenderCompiled::make_formed`), each of
//! its own libraries, so twice as many are made. Lavapipe offers the libraries and raster order,
//! so under `m2v_cpu_icd` the tests assert that its own form links them and that its view without
//! the loop orders.
//!
//! `llvm-as` assembles the fixture; without it a device test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::floor::{ATTACHMENT_READ_EXTENSIONS, PIPELINE_LIBRARY_EXTENSIONS};
    use crate::render::{PipelineCall, Raster};
    use crate::tests::command::on_device::{each_device_with, within};
    use crate::tests::draw::on_device::{descriptor, examples, forms, state};
    use crate::tests::fetch::on_device::offers_raster_order;
    use crate::tests::labels::Label;
    use crate::{Device, DeviceOptions, Gauges, Metrics, PixelFormat, RenderPipelineDescriptor};
    use ash::vk;

    /// The pipelines created, those linked, the libraries made, the fronts made and found, the
    /// backs made and found, and the render contents made, of `metrics`.
    fn made(metrics: &Metrics) -> [u64; 8] {
        [
            metrics.pipelines_created,
            metrics.pipelines_linked,
            metrics.libraries_made,
            metrics.front_libraries_made,
            metrics.front_libraries_found,
            metrics.back_libraries_made,
            metrics.back_libraries_found,
            metrics.render_content_makes,
        ]
    }

    /// Each timed make of `metrics` (the fronts, the backs, the links and the render contents
    /// made): a time where any was made and none where none was, its longest within its total.
    fn timed(name: &str, metrics: &Metrics) {
        let m = metrics;
        for (what, made, total, longest) in [
            (
                "fronts",
                m.front_libraries_made,
                m.front_library_nanos,
                m.front_library_max_nanos,
            ),
            (
                "backs",
                m.back_libraries_made,
                m.back_library_nanos,
                m.back_library_max_nanos,
            ),
            (
                "links",
                m.pipelines_linked,
                m.pipeline_link_nanos,
                m.pipeline_link_max_nanos,
            ),
            (
                "render contents",
                m.render_content_makes,
                m.render_content_make_nanos,
                m.render_content_make_max_nanos,
            ),
        ] {
            assert_eq!(
                (made > 0, total > 0, longest > 0),
                (made > 0, made > 0, made > 0),
                "{name}: the {what}' time: {made} made in {total} ns, the longest {longest} ns"
            );
            assert!(longest <= total, "{name}: the longest of the {what}");
        }
    }

    /// The translation of a state's creation, of `metrics` read after it on a device of its own:
    /// its fragment function lowered at least once, each with a time, within the render
    /// contents' translator time, which is within the device's.
    fn lowered(name: &str, metrics: &Metrics) {
        let m = metrics;
        assert!(m.fragment_lowerings >= 1, "{name}: the fragment lowered");
        assert!(
            0 < m.fragment_lowering_nanos
                && m.fragment_lowering_nanos <= m.render_translation_nanos
                && m.render_translation_nanos <= m.translation_nanos,
            "{name}: the fragment's lowering {} ns within the render translation {} ns within all \
             {} ns",
            m.fragment_lowering_nanos,
            m.render_translation_nanos,
            m.translation_nanos
        );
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
                    device.core().capabilities.pipeline_libraries,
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
                !device.core().capabilities.pipeline_libraries,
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
                    !device.core().capabilities.feedback_loop,
                    "{name}: the view without the loop's extensions has the loop"
                );
                #[cfg(m2v_cpu_icd)]
                assert!(
                    device.core().capabilities.pipeline_libraries,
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
                    !device.core().capabilities.feedback_loop,
                    "{name}: the view without the loop's extensions has the loop"
                );
                names(name, &device, &own);
            },
        );
    }

    #[test]
    fn a_device_without_the_loop_orders_the_reads_of_the_pipelines_that_read_input_attachments() {
        let Some(library) = examples() else {
            return;
        };
        let own = descriptor(&library, "own_pixel_fragment", PixelFormat::RGBA8Unorm);
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..DeviceOptions::default()
        };
        each_device_with(
            Label::PipelineLibrariesNoLoopOrder,
            options,
            |name, instance, device| {
                assert!(
                    !device.core().capabilities.feedback_loop,
                    "{name}: the view without the loop's extensions has the loop"
                );
                assert_eq!(
                    device.core().capabilities.raster_order,
                    offers_raster_order(instance, &device),
                    "{name}: raster order where the device offers it, and nowhere else"
                );
                #[cfg(m2v_cpu_icd)]
                assert!(
                    device.core().capabilities.raster_order,
                    "{name}: lavapipe offers raster order"
                );
                orders(name, &device, &own, &plain);
            },
        );
    }

    /// The subpass order and the colour blend flags each `vkCreateGraphicsPipelines` call
    /// (`RenderCompiled::passes`) names, of a state of `own`, whose fragment function reads its
    /// attachment through an input attachment, and of one of `plain`, which reads none, on
    /// `device`, a device without the feedback loop: the own inputs form's calls of both name
    /// one render pass object, whose subpass orders input attachment reads within a draw where
    /// the device does (`floor::Capabilities::raster_order`), and the no inputs form's calls
    /// one whose subpass does not; a call of `own`'s own inputs form that sets state takes the
    /// blend flag that orders its reads where its subpass orders them, and no other call takes
    /// it: not `plain`'s in that same ordered subpass, which reads no input attachment, nor a
    /// link, which sets no state.
    fn orders(
        name: &str,
        device: &Device,
        own: &RenderPipelineDescriptor,
        plain: &RenderPipelineDescriptor,
    ) {
        let ordered = device.core().capabilities.raster_order;
        let reading = state(name, device, own);
        let other = state(name, device, plain);
        let reading = lock(&reading.inner.compiled.passes).clone();
        let other = lock(&other.inner.compiled.passes).clone();
        let own_pass = |calls: &[PipelineCall]| {
            let passes: Vec<_> = (calls.iter())
                .filter(|call| call.inputs)
                .map(|call| call.pass)
                .collect();
            assert!(
                !passes.is_empty() && passes.iter().all(|&pass| pass == passes[0]),
                "{name}: one own inputs render pass object: {calls:?}"
            );
            passes[0]
        };
        assert_eq!(
            own_pass(&reading),
            own_pass(&other),
            "{name}: the two contents' own inputs form names one render pass object"
        );
        for (calls, reads) in [(&reading, true), (&other, false)] {
            assert!(
                calls.iter().any(|call| !call.inputs),
                "{name}: the no inputs form made: {calls:?}"
            );
            for call in calls.iter() {
                assert_eq!(
                    call.ordered,
                    call.inputs && ordered,
                    "{name}: the subpass order of {call:?}"
                );
                assert_eq!(
                    call.ordered_blend,
                    reads && call.inputs && ordered && !call.linked,
                    "{name}: the blend flag of {call:?} (reads input attachments: {reads})"
                );
            }
        }
        let flagged = (reading.iter().chain(&other))
            .filter(|call| call.ordered_blend)
            .count();
        println!(
            "pipeline_libraries_no_loop_order: {name}: raster order {ordered}, {} calls of a \
             reading content and {} of one reading none, {flagged} with the blend flag",
            reading.len(),
            other.len(),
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
        let links = (passes.iter()).filter(|call| call.linked).count() as u64;
        let want = match device.core().capabilities.pipeline_libraries {
            true => 2 * forms(device),
            false => 0,
        };
        assert_eq!(links, want, "{name}: the links of {passes:?}");
        let looped = device.core().capabilities.feedback_loop;
        for inputs in [true, false] {
            let form: Vec<_> = (passes.iter())
                .filter(|call| call.inputs == inputs)
                .map(|call| (call.linked, call.pass))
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
    /// and libraries each first draw adds, each library made or found by its part, none for a
    /// later draw of a class made, the content made once, each make's time, the libraries live,
    /// and every gauge at 0 once the state and the device are gone.
    fn makes(name: &str, device: Device, plain: &RenderPipelineDescriptor) {
        let linked = device.core().capabilities.pipeline_libraries;
        let forms = forms(&device);
        let counters = device.counters();
        let before = made(&counters.metrics());
        let since = || {
            let now = made(&counters.metrics());
            std::array::from_fn::<u64, 8, _>(|at| now[at] - before[at])
        };
        // The expected counts: the state's one content, and each make one pipeline of each form,
        // and in the library form one link and the libraries it adds: the first make a front and
        // a back, each later one a front of its own and the back found.
        let mut want = [0; 8];
        want[7] = 1;
        let mut step = |first: bool| {
            want[0] += forms;
            if linked {
                want[1] += forms;
                want[2] += forms * if first { 2 } else { 1 };
                want[3] += forms;
                want[if first { 5 } else { 6 }] += forms;
            }
            want
        };
        let state = state(name, &device, plain);
        assert_eq!(since(), step(true), "{name}: the finished triangle class");
        let created = counters.metrics();
        lowered(name, &created);
        let compiled = &*state.inner.compiled;
        let pipeline = |class, raster| {
            (compiled.pipeline(class, raster, false, true)).unwrap_or_else(|error| {
                panic!("{name}: class {} {raster:?}: {error}", class.as_raw())
            })
        };
        let lines = pipeline(vk::PrimitiveTopology::LINE_LIST, Raster::default());
        assert_eq!(since(), step(false), "{name}: the first draw of lines");
        let points = pipeline(vk::PrimitiveTopology::POINT_LIST, Raster::default());
        assert_eq!(since(), step(false), "{name}: the first draw of points");
        let clamped = Raster {
            clamp: true,
            ..Raster::default()
        };
        let triangles = pipeline(vk::PrimitiveTopology::TRIANGLE_LIST, clamped);
        assert_eq!(since(), step(false), "{name}: the first draw under Clamp");
        let clamped_lines = pipeline(vk::PrimitiveTopology::LINE_STRIP, clamped);
        assert_eq!(
            since(),
            step(false),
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
        let metrics = counters.metrics();
        timed(name, &metrics);
        let translation = |m: &Metrics| {
            [
                m.translation_nanos,
                m.render_translation_nanos,
                m.fragment_lowerings,
                m.fragment_lowering_nanos,
            ]
        };
        assert_eq!(
            translation(&metrics),
            translation(&created),
            "{name}: no translation past the state's creation"
        );
        let gauges = counters.gauges();
        let live = if linked { 6 * forms } else { 0 };
        assert_eq!(gauges.libraries, live, "{name}: the content's libraries");
        println!(
            "pipeline_libraries: {name}: {} form: pipelines created, linked, libraries made, \
             fronts made and found, backs made and found, contents made {:?}; libraries live {}; \
             ns fronts {} backs {} links {} contents {}; fragments lowered {} in {} ns of the \
             render translation's {} ns",
            if linked { "library" } else { "whole" },
            since(),
            gauges.libraries,
            metrics.front_library_nanos,
            metrics.back_library_nanos,
            metrics.pipeline_link_nanos,
            metrics.render_content_make_nanos,
            metrics.fragment_lowerings,
            metrics.fragment_lowering_nanos,
            metrics.render_translation_nanos
        );
        drop(state);
        drop(device);
        within("the teardown", || counters.gauges() == Gauges::default());
    }
}

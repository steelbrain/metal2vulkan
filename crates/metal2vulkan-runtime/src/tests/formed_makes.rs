//! The two render pass object forms of a render content on a device without the attachment
//! feedback loop (`RenderCompiled::bare`): without a writable cache directory, one make of a class
//! makes both forms' `VkPipeline`s (`RenderCompiled::make_formed`); with a writable cache
//! directory, cold `finish_pipeline` makes only the default form and persists observed forms under
//! `renders/` once the non-default form is drawn so later runs pre-warm only observed forms.
//!
//! Under a device cfg, on every device of the cfg's kind, opened as one that lists no feedback
//! loop (`DeviceOptions::without`), of the owned fixture `examples/runtime_examples.ll`'s
//! `colored_vertex` and `colored_fragment`: the state's `finish_pipeline` makes the two forms'
//! main pipelines at once, each form's make meeting the other's in flight (a make whose forms run
//! one after the other meets none, each giving up its wait), and keeps each in its form's cell:
//! two pipelines made, one main pipeline finished, and a draw of either form then makes nothing
//! and waits for nothing.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::render::Raster;
    use crate::tests::command::on_device::each_device_with;
    use crate::tests::draw::on_device::{descriptor, examples, unfinished};
    use crate::{DeviceOptions, PixelFormat};
    use ash::vk;

    #[test]
    fn a_finish_makes_both_forms_at_once_and_keeps_each() {
        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        let options = || DeviceOptions {
            without: &[ash::ext::attachment_feedback_loop_layout::NAME],
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            assert!(!device.core().capabilities.feedback_loop, "{name}");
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

    #[test]
    fn a_store_defers_non_default_form_and_prewarms_observed_forms() {
        use crate::floor::DriverBug;
        use crate::tests::command::on_device::within;
        use crate::{Device, Gauges};

        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        fn has_form_file(dir: &std::path::Path) -> bool {
            std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with('g'))
                .flat_map(|g| {
                    std::fs::read_dir(g.path().join("renders"))
                        .into_iter()
                        .flatten()
                })
                .flatten()
                .any(|f| f.file_name().to_string_lossy().ends_with("-form"))
        }

        let library = examples();
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);

        let instance = crate::tests::validation::instance(&[]);
        let devices = crate::tests::devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in devices {
            for (tag, bugs, lifted) in [
                (
                    "own-default",
                    &[][..],
                    &[DriverBug::InputAttachmentReads][..],
                ),
                (
                    "bare-default",
                    &[DriverBug::InputAttachmentReads][..],
                    &[][..],
                ),
            ] {
                let dir = TempDir(std::env::temp_dir().join(format!(
                    "m2v-rt-form-prewarm-{}-{}-{}",
                    std::process::id(),
                    tag,
                    name.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
                )));
                let _ = std::fs::remove_dir_all(&dir.0);
                let open = || {
                    let options = DeviceOptions {
                        without: &[ash::ext::attachment_feedback_loop_layout::NAME],
                        pipeline_cache_dir: Some(dir.0.clone()),
                        driver_bugs: bugs,
                        lifted_bugs: lifted,
                        ..DeviceOptions::default()
                    };
                    Device::new(&physical, options)
                        .unwrap_or_else(|error| panic!("{name} ({tag}): {error}"))
                };

                // Session 1a: default-only draw writes no -form marker.
                {
                    let device = open();
                    assert!(!device.core().capabilities.feedback_loop, "{name} ({tag})");
                    let default_inputs = !device.core().has_bug(DriverBug::InputAttachmentReads);
                    let counters = device.counters();

                    let state = unfinished(&name, &device, &plain);
                    let compiled = &*state.inner.compiled;
                    let before = counters.metrics();
                    state
                        .finish_pipeline()
                        .unwrap_or_else(|error| panic!("{name} ({tag}): finish: {error}"));
                    let finished = counters.metrics();
                    assert_eq!(
                        (
                            finished.pipelines_created - before.pipelines_created,
                            finished.finished_pipelines - before.finished_pipelines,
                        ),
                        (1, 1),
                        "{name} ({tag}): cold finish_pipeline compiles only the default form"
                    );
                    let fast = compiled.main_made(
                        (vk::PrimitiveTopology::TRIANGLE_LIST, false, default_inputs),
                        Raster::default(),
                    );
                    assert!(
                        fast.is_some(),
                        "{name} ({tag}): default form is ready on the fast path"
                    );
                    let after_default = counters.metrics();
                    assert_eq!(
                        (
                            after_default.pipelines_created - finished.pipelines_created,
                            after_default.first_use_waits - finished.first_use_waits,
                        ),
                        (0, 0),
                        "{name} ({tag}): default form fast-path draw makes nothing and waits for nothing"
                    );
                    drop(state);
                    drop(device);
                    within("teardown", || counters.gauges() == Gauges::default());
                    assert!(
                        !has_form_file(&dir.0),
                        "{name} ({tag}): default-only draws persist no -form marker"
                    );
                }

                // Session 1b: drawing ONLY the non-default form persists a single-bit marker.
                {
                    let device = open();
                    let default_inputs = !device.core().has_bug(DriverBug::InputAttachmentReads);
                    let other_inputs = !default_inputs;
                    let counters = device.counters();

                    let state = unfinished(&name, &device, &plain);
                    let compiled = &*state.inner.compiled;
                    state
                        .finish_pipeline()
                        .unwrap_or_else(|error| panic!("{name} ({tag}): finish 1b: {error}"));
                    let before_other = counters.metrics();
                    let other = compiled
                        .pipeline(
                            vk::PrimitiveTopology::TRIANGLE_LIST,
                            Raster::default(),
                            false,
                            other_inputs,
                        )
                        .unwrap_or_else(|error| panic!("{name} ({tag}): lazy other form: {error}"));
                    assert_ne!(other, vk::Pipeline::null());
                    let after_other = counters.metrics();
                    assert_eq!(
                        (
                            after_other.pipelines_created - before_other.pipelines_created,
                            after_other.first_use_waits - before_other.first_use_waits,
                        ),
                        (1, 1),
                        "{name} ({tag}): first draw of non-default form builds only that form lazily"
                    );
                    drop(state);
                    drop(device);
                    within("teardown", || counters.gauges() == Gauges::default());
                    assert!(
                        has_form_file(&dir.0),
                        "{name} ({tag}): non-default draw persists -form marker"
                    );
                }

                // Session 2: reopened device pre-warms ONLY the non-default form from the
                // single-bit marker; then drawing the default form upgrades the marker to both.
                {
                    let device = open();
                    let default_inputs = !device.core().has_bug(DriverBug::InputAttachmentReads);
                    let other_inputs = !default_inputs;
                    let counters = device.counters();

                    let state = unfinished(&name, &device, &plain);
                    let compiled = &*state.inner.compiled;
                    let before = counters.metrics();
                    state.finish_pipeline().unwrap_or_else(|error| {
                        panic!("{name} ({tag}): session 2 finish: {error}")
                    });
                    let finished = counters.metrics();
                    assert_eq!(
                        (
                            finished.pipelines_created - before.pipelines_created,
                            finished.finished_pipelines - before.finished_pipelines,
                        ),
                        (1, 1),
                        "{name} ({tag}): session 2 pre-warms only the persisted non-default form"
                    );
                    assert!(
                        compiled
                            .main_made(
                                (vk::PrimitiveTopology::TRIANGLE_LIST, false, other_inputs),
                                Raster::default(),
                            )
                            .is_some(),
                        "{name} ({tag}): persisted non-default form is ready on fast path"
                    );
                    let before_default = counters.metrics();
                    let def = compiled
                        .pipeline(
                            vk::PrimitiveTopology::TRIANGLE_LIST,
                            Raster::default(),
                            false,
                            default_inputs,
                        )
                        .unwrap_or_else(|error| panic!("{name} ({tag}): upgrade default: {error}"));
                    assert_ne!(def, vk::Pipeline::null());
                    let after_default = counters.metrics();
                    assert_eq!(
                        (
                            after_default.pipelines_created - before_default.pipelines_created,
                            after_default.first_use_waits - before_default.first_use_waits,
                        ),
                        (1, 1),
                        "{name} ({tag}): drawing default form upgrades marker to both forms"
                    );
                    drop(state);
                    drop(device);
                    within("teardown", || counters.gauges() == Gauges::default());
                }

                // Session 3: reopened device pre-warms both observed forms with zero first-use waits.
                {
                    let device = open();
                    let counters = device.counters();

                    let state = unfinished(&name, &device, &plain);
                    let compiled = &*state.inner.compiled;
                    let before = counters.metrics();
                    state.finish_pipeline().unwrap_or_else(|error| {
                        panic!("{name} ({tag}): session 3 finish: {error}")
                    });
                    let finished = counters.metrics();
                    assert_eq!(
                        (
                            finished.pipelines_created - before.pipelines_created,
                            finished.finished_pipelines - before.finished_pipelines,
                        ),
                        (2, 1),
                        "{name} ({tag}): session 3 pre-warms both observed forms"
                    );
                    for inputs in [true, false] {
                        let p = compiled
                            .pipeline(
                                vk::PrimitiveTopology::TRIANGLE_LIST,
                                Raster::default(),
                                false,
                                inputs,
                            )
                            .unwrap_or_else(|error| {
                                panic!("{name} ({tag}): session 3 draw {inputs}: {error}")
                            });
                        assert_ne!(p, vk::Pipeline::null());
                    }
                    let after = counters.metrics();
                    assert_eq!(
                        (
                            after.pipelines_created - finished.pipelines_created,
                            after.first_use_waits - finished.first_use_waits,
                        ),
                        (0, 0),
                        "{name} ({tag}): session 3 draws of both forms make nothing and wait for nothing"
                    );
                    drop(state);
                    drop(device);
                    within("teardown", || counters.gauges() == Gauges::default());
                }

                println!(
                    "{name} ({tag}): persisted -form markers deferred and pre-warmed render-pass forms"
                );
            }
        }
    }
}

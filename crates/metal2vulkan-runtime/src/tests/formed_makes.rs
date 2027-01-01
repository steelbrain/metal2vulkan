//! The two render pass object forms of a render content on a device without the attachment
//! feedback loop (`RenderCompiled::bare`): which of their `VkPipeline`s a state's
//! `finish_pipeline` makes, and which a draw.
//!
//! Under a device cfg, on every device of the cfg's kind, opened as one that lists no feedback
//! loop (`DeviceOptions::without`), of the owned fixture `examples/runtime_examples.ll`'s
//! `colored_vertex` with `colored_fragment`, with `own_pixel_fragment`, which reads a texture at
//! its own pixel, and with the owned fixture `engine/exf_fetch_count.ll`'s function, which reads
//! its attachment as `[[color(0)]]`:
//! - `finish_pipeline` makes the own inputs form's main pipeline alone. A draw of that form then
//!   makes nothing and waits for nothing, and a draw of the no inputs form makes its own, a
//!   first-use wait.
//! - On a cache directory, one device after the other: one whose draws of triangles take the own
//!   inputs form alone writes no `-form` file, though it draws lines, and triangles under the depth
//!   clip mode `Clamp`, in the other, which no `finish_pipeline` makes; one with a draw of
//!   triangles in the other writes it, whether that draw comes after `finish_pipeline` or before;
//!   and on the next `finish_pipeline` makes both forms' at once, each form's make meeting the
//!   other's in flight (a call that made one after the other would meet none, each giving up its
//!   wait), and a draw of either form makes nothing and waits for nothing.
//! - Where the device has `DriverBug::InputAttachmentReads`, whose passes take either form as their
//!   attachments decide, `finish_pipeline` makes both forms' at once on every device of a cache
//!   directory, the first among them, no draw of a main pipeline after it makes one or waits, and
//!   no `-form` file is written.
//! - Of two threads' draws of the other form at once, one makes the pipeline and the other takes
//!   it, and while it is made a draw of another state makes its own and returns.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::cache::OTHER_FORM;
    use crate::floor::DriverBug;
    use crate::render::{DepthClip, Raster, RenderCompiled, WAITING};
    use crate::tests::command::on_device::{each_device_with, within};
    use crate::tests::draw::on_device::{descriptor, examples, unfinished};
    use crate::tests::fetch::on_device::fetching;
    use crate::{Counters, Device, DeviceOptions, Gauges, PixelFormat, RenderPipelineDescriptor};
    use ash::vk;
    use std::path::Path;
    use std::sync::mpsc;
    use std::time::Duration;

    /// Each case's name and its fragment function.
    const CASES: [(&str, &str); 3] = [
        ("no read", "colored_fragment"),
        ("a texture read", "own_pixel_fragment"),
        ("a colour read", COLOR_READ),
    ];

    /// The fragment function that reads its attachment as `[[color(0)]]`, and its fixture.
    const COLOR_READ: &str = "exf_fetch_count";

    /// The state of `fragment`, or `another` of it, of another format.
    fn of(fragment: &str, another: bool) -> RenderPipelineDescriptor {
        use PixelFormat::*;
        let formats = match fragment {
            COLOR_READ => [RGBA32Uint, RGBA16Uint],
            _ => [RGBA8Unorm, BGRA8Unorm],
        };
        let format = formats[usize::from(another)];
        match fragment {
            COLOR_READ => fetching(fragment, fragment, format),
            _ => descriptor(&examples(), fragment, format),
        }
    }

    /// How long a make in flight waits for the other threads' draws: a draw held behind the make
    /// never ends its wait, so the make gives up and the test fails rather than hangs.
    const PATIENCE: Duration = Duration::from_secs(10);

    /// A device without the feedback loop, with the bug where `bug` and without it elsewhere, on
    /// the cache directory `dir`.
    fn options(bug: bool, dir: Option<&Path>) -> DeviceOptions {
        let (driver_bugs, lifted_bugs): (&[DriverBug], &[DriverBug]) = match bug {
            true => (&[DriverBug::InputAttachmentReads], &[]),
            false => (&[], &[DriverBug::InputAttachmentReads]),
        };
        DeviceOptions {
            without: &[ash::ext::attachment_feedback_loop_layout::NAME],
            driver_bugs,
            lifted_bugs,
            pipeline_cache_dir: dir.map(Path::to_owned),
            ..DeviceOptions::default()
        }
    }

    /// The pipelines `body` made, those `finish_pipeline` made, and the waits of draws for a main
    /// pipeline.
    fn counted(counters: &Counters, body: impl FnOnce()) -> (u64, u64, u64) {
        let before = counters.metrics();
        body();
        let after = counters.metrics();
        (
            after.pipelines_created - before.pipelines_created,
            after.finished_pipelines - before.finished_pipelines,
            after.first_use_unfinished_waits - before.first_use_unfinished_waits,
        )
    }

    /// The pipeline a draw of `topology` under `raster` takes in a pass of the own inputs form
    /// where `inputs`, else of the no inputs form.
    fn taken(
        what: &str,
        compiled: &RenderCompiled,
        (topology, raster): (vk::PrimitiveTopology, Raster),
        inputs: bool,
    ) -> vk::Pipeline {
        (compiled.pipeline(topology, raster, false, inputs)).unwrap_or_else(|error| {
            panic!(
                "{what}: class {}, own inputs {inputs}: {error}",
                topology.as_raw()
            )
        })
    }

    /// [`taken`] by a draw of triangles at the default raster state.
    fn drawn(what: &str, compiled: &RenderCompiled, inputs: bool) -> vk::Pipeline {
        let main = (vk::PrimitiveTopology::TRIANGLE_LIST, Raster::default());
        taken(what, compiled, main, inputs)
    }

    /// What each `-form` file below the cache directory `dir` holds.
    fn kept(dir: &Path) -> Vec<Vec<u8>> {
        let entries = |dir: &Path| {
            let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
            entries.map(|entry| entry.path()).collect::<Vec<_>>()
        };
        (entries(dir).iter())
            .flat_map(|generation| entries(&generation.join("renders")))
            .filter(|file| file.to_string_lossy().ends_with("-form"))
            .map(|file| std::fs::read(file).expect("a form file"))
            .collect()
    }

    #[test]
    fn a_finish_makes_the_own_inputs_form_and_the_first_draw_of_the_other_makes_that() {
        for (case, fragment) in CASES {
            let of = of(fragment, false);
            each_device_with(
                || options(false, None),
                |name, _, device| {
                    let what = format!("{name}: {case}");
                    assert!(!device.core().capabilities.feedback_loop, "{what}");
                    let counters = device.counters();
                    let state = unfinished(name, &device, &of);
                    let compiled = &*state.inner.compiled;
                    let finish = || state.finish_pipeline().expect("finished");
                    assert_eq!(counted(&counters, finish), (1, 1, 0), "{what}: the finish");
                    let one = || assert_ne!(drawn(&what, compiled, true), vk::Pipeline::null());
                    assert_eq!(counted(&counters, one), (0, 0, 0), "{what}: a draw of it");
                    let both = || {
                        let made = [false, true].map(|inputs| drawn(&what, compiled, inputs));
                        assert_ne!(made[0], made[1], "{what}: each form its own");
                    };
                    assert_eq!(counted(&counters, both), (1, 0, 1), "{what}: the other");
                    assert_eq!(counted(&counters, both), (0, 0, 0), "{what}: once more");
                    assert_eq!(counted(&counters, finish), (0, 0, 0), "{what}: finished");
                },
            );
        }
    }

    /// What a device's program does with its one state.
    #[derive(Clone, Copy, Debug)]
    enum Step {
        /// Calls the state's `finish_pipeline`.
        Finish,
        /// Draws triangles in the own inputs form.
        Own,
        /// Draws triangles in the no inputs form.
        Other,
        /// Draws lines in the no inputs form, and triangles under the depth clip mode `Clamp`.
        Variants,
    }

    /// The devices of one cache directory, one after the other: each one's steps, what each step
    /// counts ([`counted`]), and the form files that stand after it.
    type Lives<'a> = &'a [(&'a [(Step, (u64, u64, u64))], usize)];

    #[test]
    fn a_finish_makes_both_forms_at_once_where_an_earlier_device_drew_in_both() {
        use Step::*;
        let both = (
            &[(Finish, (2, 2, 0)), (Own, (0, 0, 0)), (Other, (0, 0, 0))][..],
            1,
        );
        lives(
            "after",
            false,
            &[
                (
                    &[(Finish, (1, 1, 0)), (Own, (0, 0, 0)), (Variants, (2, 0, 0))],
                    0,
                ),
                (
                    &[(Finish, (1, 1, 0)), (Own, (0, 0, 0)), (Other, (1, 0, 1))],
                    1,
                ),
                both,
            ],
        );
        lives(
            "before",
            false,
            &[
                (
                    &[(Other, (1, 0, 1)), (Finish, (1, 1, 0)), (Own, (0, 0, 0))],
                    1,
                ),
                both,
            ],
        );
    }

    #[test]
    fn a_finish_makes_both_forms_at_once_where_a_pass_takes_either() {
        use Step::*;
        let first = (
            &[
                (Finish, (2, 2, 0)),
                (Own, (0, 0, 0)),
                (Other, (0, 0, 0)),
                (Variants, (2, 0, 0)),
            ][..],
            0,
        );
        lives("either", true, &[first, first]);
        let drawn_ahead = (
            &[(Other, (1, 0, 1)), (Finish, (1, 1, 0)), (Own, (0, 0, 0))][..],
            0,
        );
        lives("either-ahead", true, &[drawn_ahead, first]);
    }

    /// Runs `lives` in each case on each device, with the bug where `bug`, on a cache directory of
    /// its own that `when` names.
    fn lives(when: &str, bug: bool, lives: Lives<'_>) {
        let instance = crate::tests::validation::instance(&[]);
        let devices = crate::tests::devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        let dir = std::env::temp_dir().join(format!("m2v-rt-forms-{when}-{}", std::process::id()));
        for (name, physical) in &devices {
            for (case, fragment) in CASES {
                let of = of(fragment, false);
                let _ = std::fs::remove_dir_all(&dir);
                for (n, (steps, files)) in lives.iter().enumerate() {
                    let what = format!("{name}: {case}: {when}: device {n}");
                    let device = Device::new(physical, options(bug, Some(&dir)))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    live(&what, device, &of, steps);
                    let kept = kept(&dir);
                    assert_eq!(kept.len(), *files, "{what}: the form files");
                    assert!(kept.iter().all(|bytes| bytes == OTHER_FORM), "{what}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A device's life: a state of `of` through `steps`, and then the state and the device gone,
    /// with the last write of the directory. Where a finish makes both forms', their makes meet.
    fn live(
        what: &str,
        device: Device,
        of: &RenderPipelineDescriptor,
        steps: &[(Step, (u64, u64, u64))],
    ) {
        let counters = device.counters();
        let state = unfinished(what, &device, of);
        let compiled = &*state.inner.compiled;
        let clamped = Raster {
            clip: DepthClip::Clamp,
            ..Raster::default()
        };
        for &(step, want) in steps {
            let both = matches!(step, Step::Finish) && want.0 == 2;
            if both {
                compiled.meeting.hold();
            }
            let act = || match step {
                Step::Finish => state.finish_pipeline().expect("finished"),
                Step::Own => assert_ne!(drawn(what, compiled, true), vk::Pipeline::null()),
                Step::Other => assert_ne!(drawn(what, compiled, false), vk::Pipeline::null()),
                Step::Variants => {
                    for of in [
                        (vk::PrimitiveTopology::LINE_LIST, Raster::default()),
                        (vk::PrimitiveTopology::TRIANGLE_LIST, clamped),
                    ] {
                        taken(what, compiled, of, false);
                    }
                }
            };
            assert_eq!(counted(&counters, act), want, "{what}: {step:?}");
            if both {
                assert_eq!(compiled.meeting.met(), 2, "{what}: the makes ran at once");
            }
        }
        drop(state);
        drop(device);
        within("the teardown", || counters.gauges() == Gauges::default());
    }

    #[test]
    fn two_draws_of_the_other_form_make_one_pipeline_and_hold_no_other_state_s_draw() {
        for (case, fragment) in CASES {
            let of = [false, true].map(|another| of(fragment, another));
            each_device_with(
                || options(false, None),
                |name, _, device| {
                    let what = &format!("{name}: {case}");
                    let counters = device.counters();
                    let states = of.each_ref().map(|of| {
                        let state = unfinished(name, &device, of);
                        state.finish_pipeline().expect("finished");
                        state
                    });
                    let [compiled, elsewhere] = states.each_ref().map(|s| &*s.inner.compiled);
                    let class = vk::PrimitiveTopology::TRIANGLE_LIST;
                    let both = || {
                        let (started, start) = mpsc::channel();
                        let (waits, waiting) = mpsc::channel();
                        let (other, other_drawn) = mpsc::channel();
                        std::thread::scope(|scope| {
                            let first = scope.spawn(move || {
                                let mut met = (false, false);
                                let made = compiled.pipeline_during(class, false, || {
                                    started.send(()).expect("the test's channel");
                                    met.0 = waiting.recv_timeout(PATIENCE).is_ok();
                                    met.1 = other_drawn.recv_timeout(PATIENCE).is_ok();
                                });
                                assert_eq!(
                                    met,
                                    (true, true),
                                    "{what}: during the make, the second draw waited and the \
                                     other state's draw returned"
                                );
                                made.expect("the first draw's pipeline")
                            });
                            start.recv().expect("the make began");
                            let second = scope.spawn(move || {
                                WAITING.set(Some(waits));
                                let taken = drawn(what, compiled, false);
                                WAITING.set(None);
                                taken
                            });
                            scope.spawn(move || {
                                drawn(what, elsewhere, false);
                                // A make that gave up listens no more.
                                let _ = other.send(());
                            });
                            let first = first.join().expect("the first draw");
                            assert_eq!(second.join().expect("the second draw"), first, "{what}");
                        });
                    };
                    assert_eq!(
                        counted(&counters, both),
                        (2, 0, 3),
                        "{what}: one pipeline of each state, made by a draw, and one draw's wait"
                    );
                },
            );
        }
    }
}

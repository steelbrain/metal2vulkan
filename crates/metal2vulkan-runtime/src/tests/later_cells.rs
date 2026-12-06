//! A render content's `VkPipeline`s made by the first draw that takes them (`Cells::later` in
//! `crate::render`): the line and the point class's where the descriptor names neither, and those
//! under other raster states.
//!
//! Under a device cfg, on every device of the cfg's kind, of the owned fixture
//! `examples/runtime_examples.ll`'s `colored_vertex` and `colored_fragment`, its descriptor naming
//! no class:
//! - a draw of points makes the point class's pipeline while another thread's draw of lines is
//!   making the line class's, and does not wait for that make: the make of lines holds until the
//!   draw of points has returned, so a draw of points held behind it would never return. Each is
//!   a first-use wait of its own class.
//! - a draw of lines that meets another thread's make of the line class in flight makes nothing:
//!   it waits for that make and takes its pipeline, a first-use wait of the line class as the
//!   make's own draw is.
//!
//! On a device without the attachment feedback loop each make makes the class's pipeline of both
//! render pass object forms (`RenderCompiled::make_formed`), so twice as many are made.
//!
//! `llvm-as` assembles the fixture; without it a device test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::render::{Raster, WAITING};
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples, state};
    use crate::PixelFormat;
    use ash::vk;
    use std::sync::mpsc;
    use std::time::Duration;

    /// The render pass object forms a make makes a class's pipeline of: one with the feedback
    /// loop, two without it.
    fn forms(device: &crate::Device) -> u64 {
        match device.core().feedback_loop {
            true => 1,
            false => 2,
        }
    }

    /// How long a make in flight waits for the other thread's draw: a draw held behind the make
    /// never ends its wait, so the make gives up and the test fails rather than hangs.
    const PATIENCE: Duration = Duration::from_secs(10);

    #[test]
    fn a_draw_of_points_makes_its_pipeline_during_another_threads_make_of_lines() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("later_cells_points", |name, _, device| {
            let counters = device.counters();
            let state = state(name, &device, &plain);
            let compiled = &*state.inner.compiled;
            let forms = forms(&device);
            let before = counters.metrics();
            let (started, start) = mpsc::channel();
            let (drawn, points_drawn) = mpsc::channel();
            let ((lines, met), points) = std::thread::scope(|scope| {
                let lines = scope.spawn(move || {
                    let mut met = false;
                    let made = compiled.pipeline_during(vk::PrimitiveTopology::LINE_LIST, || {
                        started.send(()).expect("the test's channel");
                        met = points_drawn.recv_timeout(PATIENCE).is_ok();
                    });
                    (made, met)
                });
                start.recv().expect("the line class's make began");
                let points = scope.spawn(move || {
                    let made = compiled.pipeline(
                        vk::PrimitiveTopology::POINT_LIST,
                        Raster::default(),
                        false,
                        true,
                    );
                    // A make of lines that gave up listens no more.
                    let _ = drawn.send(());
                    made
                });
                (
                    lines.join().expect("the draw of lines"),
                    points.join().expect("the draw of points"),
                )
            });
            assert!(
                met,
                "{name}: the draw of points returned while the line class's make was in flight"
            );
            let lines = lines.unwrap_or_else(|error| panic!("{name}: lines: {error}"));
            let points = points.unwrap_or_else(|error| panic!("{name}: points: {error}"));
            assert_ne!(lines, points, "{name}: each class its own pipeline");
            let after = counters.metrics();
            assert_eq!(
                (
                    after.pipelines_created - before.pipelines_created,
                    after.first_use_line_waits - before.first_use_line_waits,
                    after.first_use_point_waits - before.first_use_point_waits,
                ),
                (2 * forms, 1, 1),
                "{name}: pipelines made, first-use line waits, first-use point waits"
            );
        });
    }

    #[test]
    fn a_draw_of_lines_during_another_threads_make_of_lines_waits_for_it() {
        let Some(library) = examples() else {
            return;
        };
        let plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device("later_cells_lines", |name, _, device| {
            let counters = device.counters();
            let state = state(name, &device, &plain);
            let compiled = &*state.inner.compiled;
            let forms = forms(&device);
            let before = counters.metrics();
            let (started, start) = mpsc::channel();
            let (waits, waiting) = mpsc::channel();
            let ((first, met), second) = std::thread::scope(|scope| {
                let first = scope.spawn(move || {
                    let mut met = false;
                    let made = compiled.pipeline_during(vk::PrimitiveTopology::LINE_LIST, || {
                        started.send(()).expect("the test's channel");
                        met = waiting.recv_timeout(PATIENCE).is_ok();
                    });
                    (made, met)
                });
                start.recv().expect("the line class's make began");
                let second = scope.spawn(move || {
                    WAITING.set(Some(waits));
                    let made = compiled.pipeline(
                        vk::PrimitiveTopology::LINE_LIST,
                        Raster::default(),
                        false,
                        true,
                    );
                    WAITING.set(None);
                    made
                });
                (
                    first.join().expect("the first draw of lines"),
                    second.join().expect("the second draw of lines"),
                )
            });
            assert!(
                met,
                "{name}: the second draw of lines waited for the first's make in flight"
            );
            let first = first.unwrap_or_else(|error| panic!("{name}: the first: {error}"));
            let second = second.unwrap_or_else(|error| panic!("{name}: the second: {error}"));
            assert_eq!(
                second, first,
                "{name}: the second took the first's pipeline"
            );
            let after = counters.metrics();
            assert_eq!(
                (
                    after.pipelines_created - before.pipelines_created,
                    after.first_use_line_waits - before.first_use_line_waits,
                ),
                (forms, 2),
                "{name}: pipelines made, first-use line waits (the make's and the wait's)"
            );
        });
    }
}

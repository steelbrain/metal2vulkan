//! What a render content's first draw of lines costs after its state was finished as triangles,
//! printed per card and asserting nothing about time, run by hand (`--run-ignored only`) with the
//! driver's disk cache off (`MESA_SHADER_CACHE_DISABLE=true`, `__GL_SHADER_DISK_CACHE=0`).
//!
//! The content: `grd_many_vertex` with `grd_half_many_samples`, 40 samples of each of its eight
//! textures through one runtime sampler, into two `RGBA16Float` colours, its
//! `inputPrimitiveTopology` unset. Each round makes it on a device of its own that keeps nothing
//! on disk (`DeviceOptions::pipeline_cache_dir` `None`), so no cache of an earlier round holds its
//! shaders: the wall time of its `finish_pipeline` call, then of its line class's `VkPipeline` as
//! the content's first draw of lines makes it, with that draw's first-use wait
//! (`Metrics::first_use_line_wait_nanos`) and the pipelines and libraries it made.
//!
//! `llvm-as` assembles the fixture; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::render::Raster;
    use crate::tests::command::on_device::within;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::draw::on_device::{library, unfinished};
    use crate::{
        ColorAttachmentDescriptor, Device, DeviceOptions, FunctionDescriptor, PixelFormat,
        RenderPipelineDescriptor, StageSource,
    };
    use ash::vk;
    use metal2vulkan_devtools::engine_dir;
    use std::time::Instant;

    /// The rounds on each device.
    const ROUNDS: usize = 3;

    #[test]
    #[ignore]
    fn line_first_draw_prints_per_card() {
        let Some(many) = library(&engine_dir().join("grd_half_many_samples.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                many.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("grd_many_vertex"));
        d.fragment = Some(function("grd_half_many_samples"));
        for color in &mut d.color_attachments[..2] {
            *color = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        }
        let instance = crate::tests::validation::instance(&[]);
        for (name, physical) in devices_of_the_cfgs_kind(&instance) {
            for round in 1..=ROUNDS {
                let device = Device::new(&physical, DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                // The device's own first work done, so no internal make runs beside the makes.
                device.core().pool.await_internals();
                within("the seed", || device.core().caches.is_seeded());
                let state = unfinished(&name, &device, &d);
                let began = Instant::now();
                (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: {error}"));
                let finished = began.elapsed();
                let compiled = &state.inner.compiled;
                let counters = device.counters();
                let before = counters.metrics();
                let began = Instant::now();
                let line = vk::PrimitiveTopology::LINE_LIST;
                (compiled.pipeline(line, Raster::default(), false, true))
                    .unwrap_or_else(|error| panic!("{name}: lines: {error}"));
                let lines = began.elapsed();
                let after = counters.metrics();
                let ms = |nanos: u64| nanos as f64 / 1e6;
                println!(
                    "line_first_draw_cost: {name}: round {round}: finish_pipeline {:.2} ms; first \
                     draw of lines {:.2} ms, its first-use wait {:.2} ms, pipelines created {} \
                     (driver {:.2} ms)",
                    finished.as_secs_f64() * 1e3,
                    lines.as_secs_f64() * 1e3,
                    ms(after.first_use_line_wait_nanos - before.first_use_line_wait_nanos),
                    after.pipelines_created - before.pipelines_created,
                    ms(after.pipeline_creation_nanos - before.pipeline_creation_nanos),
                );
                drop(state);
                drop(device);
            }
        }
    }
}

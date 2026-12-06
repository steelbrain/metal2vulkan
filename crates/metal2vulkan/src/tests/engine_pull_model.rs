//! Metal's pull-model interpolation over the owned fixture `engine/pull_model_interpolants`, as
//! render pipelines of `pm_place` and each fragment function at one and four samples on every
//! committed profile:
//!
//! - An `interpolant` read at the center alone compiles everywhere, as a center varying is read:
//!   at four samples through its pixel-center form (`InterpolateAtOffset` at offset 0) where the
//!   device has one.
//! - A read at the centroid, a sample or an offset is `GLSL.std.450`'s `InterpolateAtCentroid`,
//!   `InterpolateAtSample` or `InterpolateAtOffset`, which need `sampleRateShading` (and on a
//!   portability-subset device `shaderSampleRateInterpolationFunctions`): a device without them
//!   refuses the function, `Unsupported(PullModelInterpolation)` naming what it lacks.
//! - A sample's index is masked to the pipeline's sample count (`SpecKey::SampleCount`, which the
//!   plan sets), as Metal reads sample `i mod n`.
//! - An offset is moved to the device's origin, a half, and clamped (`NClamp`) to its interpolation
//!   offset range, requiring `InterpolateAtOffsetCentered`. The function records
//!   `PrecisionNote::DeviceInterpolationOffset`.
//! - A function that reads a perspective interpolant at a sample or an offset records
//!   `PrecisionNote::ExtrapolatedInterpolation` on every profile, and no other does.
//! - A centroid read of a multisampled pixel compiles on every profile whose reads it needs.
//! - An offset read past the first block (`pm_offset_after_discard`, behind a branch to a discard)
//!   compiles as one in the first block does.
//! - An interpolant chosen at run time (a `select` of two) is not lowered,
//!   `NotImplemented(PullModelInterpolation)`.
//!
//! Every pipeline that compiles passes L3 (`spirv-val` and requirements within the profile) for each
//! stage module. `llvm-as` assembles the fixture; a missing tool skips visibly. No GPU is used.

use super::engine_multisample::{description, library, stems};
use crate::budget::Budget;
use crate::device::Device;
use crate::error::{Error, Feature, Needs};
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::spirv::testing::check_words_valid;

const VERTEX: &str = "pm_place";

/// The pipeline of `pm_place` and `fragment` into `count` attachments of `format` at `samples`.
fn render(
    lib: &crate::library::Library,
    fragment: &str,
    (format, count): (PixelFormat, usize),
    samples: u32,
) -> RenderPipelineDescriptor {
    let stage = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            lib.function(name).expect("function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(stage(VERTEX));
    d.fragment = Some(stage(fragment));
    for slot in d.color_attachments.iter_mut().take(count) {
        *slot = Some(ColorAttachmentDescriptor::new(format));
    }
    d.raster_sample_count = samples;
    d
}

/// An interpolant chosen at run time, a `select` of two interpolant handles (`pm_selected`), is
/// not lowered on any profile: `NotImplemented(PullModelInterpolation)`.
#[test]
fn an_interpolant_chosen_at_run_time_is_not_lowered() {
    let Some(lib) = library("pull_model_interpolants") else {
        return;
    };
    let mut checked = 0;
    for stem in stems() {
        let dev = Device::from_queries(description(&stem)).expect("device");
        for samples in [1, 4] {
            let what = format!("{stem} pm_selected at {samples}");
            let d = render(&lib, "pm_selected", (PixelFormat::RGBA32Float, 1), samples);
            match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Err(Error::Unsupported(u)) if u.feature == Feature::RasterSampleCount => {
                    assert!(samples > 1, "{what}: {u:?}");
                }
                result => {
                    let e = result.expect_err(&what);
                    assert!(
                        matches!(&e, Error::Unsupported(u)
                            if u.feature == Feature::PullModelInterpolation
                                && u.needs == Needs::NotImplemented),
                        "{what}: {e:?}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 20, "{checked}");
}

/// An offset read past the function's first block (`pm_offset_after_discard`, whose reads follow a
/// branch to a discard), where some of the quad's invocations may have left, is lowered as the
/// same reads in the first block (`pm_offset`) are: on every profile at one and four samples it
/// compiles where `pm_offset` compiles, each module passing the validator and the profile's
/// requirements, and is refused where `pm_offset` is, as it is. Every profile compiles both at one
/// sample, so a profile that stops compiling either fails the count.
#[test]
fn an_offset_read_where_the_quad_may_have_left_compiles_as_one_in_the_first_block() {
    let Some(lib) = library("pull_model_interpolants") else {
        return;
    };
    let stems = stems();
    let mut compiled = [0; 2];
    for stem in &stems {
        let dev = Device::from_queries(description(stem)).expect("device");
        for (at, samples) in [1, 4].into_iter().enumerate() {
            let what = format!("{stem} pm_offset_after_discard at {samples}");
            let compile = |fragment: &str| {
                let d = render(&lib, fragment, (PixelFormat::RGBA32Float, 2), samples);
                dev.compile_render_pipeline(&d, &Budget::standard())
            };
            let first = compile("pm_offset").map(|_| ());
            match compile("pm_offset_after_discard") {
                Ok(pipeline) => {
                    assert!(
                        first.is_ok(),
                        "{what}: compiled, where pm_offset is {first:?}"
                    );
                    for stage in &pipeline.stages {
                        check_words_valid(&stage.spirv, &pipeline.requirements, dev.profile())
                            .unwrap_or_else(|e| panic!("{what}: {e}"));
                    }
                    compiled[at] += 1;
                }
                Err(e) => match (&e, &first) {
                    (Error::Unsupported(u), Err(Error::Unsupported(f)))
                        if u.feature == f.feature && u.needs == f.needs => {}
                    _ => panic!("{what}: {e:?}, where pm_offset is {first:?}"),
                },
            }
        }
    }
    assert_eq!(compiled[0], stems.len(), "at one sample: {compiled:?}");
    assert!(compiled[1] > 0, "at four samples: {compiled:?}");
}

/// A render pipeline's graphics state states whether its fragment module statically uses
/// `InterpolateAtSample` (`GraphicsState::interpolates_at_sample`), read from the module's
/// instructions: a read at a sample does, by an index the function is given (`pm_sample`) or its
/// own `[[sample_id]]` (`pm_sample_id`); reads at the center, the centroid and an offset do not, at
/// four samples, on every profile that compiles them. Vulkan forbids that instruction in a
/// pipeline drawn at custom sample locations, so a runtime that sets Metal's sample positions reads
/// it before it does.
#[test]
fn the_graphics_state_states_whether_the_fragment_module_interpolates_at_a_sample() {
    let Some(lib) = library("pull_model_interpolants") else {
        return;
    };
    let mut checked = [0; 2];
    for stem in stems() {
        let dev = Device::from_queries(description(&stem)).expect("device");
        for (fragment, want) in [
            ("pm_center", false),
            ("pm_centroid", false),
            ("pm_sample", true),
            ("pm_sample_id", true),
            ("pm_offset", false),
        ] {
            let what = format!("{stem} {fragment}");
            let d = render(&lib, fragment, (PixelFormat::RGBA32Float, 2), 4);
            // A profile without four samples or without the reads' features refuses the
            // pipeline; the module tests every profile that compiles it.
            let Ok(pipeline) = dev.compile_render_pipeline(&d, &Budget::standard()) else {
                continue;
            };
            assert_eq!(pipeline.graphics.interpolates_at_sample, want, "{what}");
            checked[usize::from(want)] += 1;
        }
    }
    assert!(checked.iter().all(|&n| n > 4), "{checked:?}");
}

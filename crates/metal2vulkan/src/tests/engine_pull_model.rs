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
//! - Compiled for a pass that places its samples (`LoweringInputs::placed_samples`), a read at a
//!   sample is `InterpolateAtOffset` at the position the consumer pushes for it
//!   (`PushField::SamplePositions`).
//! - A sample's index is masked to the pipeline's sample count (`SpecKey::SampleCount`, which the
//!   plan sets), as Metal reads sample `i mod n`.
//! - An offset is moved to the device's origin, a half, and clamped (`NClamp`) to its interpolation
//!   offset range, requiring `InterpolateAtOffsetCentered`. The function records
//!   `PrecisionNote::DeviceInterpolationOffset`.
//! - A function that reads a perspective interpolant at a sample or an offset records
//!   `PrecisionNote::ExtrapolatedInterpolation` on every profile, and no other does.
//! - An interpolant chosen at run time is a read of each it may be.
//! - A centroid read of a multisampled pixel compiles on every profile whose reads it needs.
//!
//! Every pipeline that compiles passes L3 (`spirv-val` and requirements within the profile) for
//! each stage module. No GPU is used.

use super::engine_multisample::{library, stems};
use crate::budget::Budget;
use crate::device::Device;
use crate::error::{Error, Feature};
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{
    compile_with, description, engine_fixture, link_and_validate, spirv_insts,
};
use crate::pipeline::PushField;
use crate::spirv::testing::{check_words_valid, committed_profiles};
use crate::spv::{Decoration, GlslStd450Op, Op, StorageClass};
use crate::vk::ShaderStage;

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

/// The inputs of module `words` that have a location.
fn located_inputs(words: &[u32]) -> usize {
    let (mut located, mut inputs) = (Vec::new(), Vec::new());
    let mut at = 5;
    while let Some(&word) = words.get(at) {
        let (count, op) = ((word >> 16) as usize, word & 0xffff);
        let operand = |n: usize| words.get(at + n).copied();
        if op == Op::Decorate as u32 && operand(2) == Some(Decoration::Location as u32) {
            located.extend(operand(1));
        } else if op == Op::Variable as u32 && operand(3) == Some(StorageClass::Input as u32) {
            inputs.extend(operand(2));
        }
        at += count.max(1);
    }
    inputs.iter().filter(|i| located.contains(i)).count()
}

/// An interpolant chosen at run time, a `select` of two interpolant handles (`pm_selected`), is
/// lowered on every profile that rasterizes the sample count, as a read of each: the fragment
/// module has both as inputs, and passes L3.
#[test]
fn an_interpolant_chosen_at_run_time_reads_each_it_may_be() {
    let lib = library("pull_model_interpolants");
    let mut made = 0;
    for stem in stems() {
        let dev = Device::from_queries(description(&stem).expect("description")).expect("device");
        for samples in [1, 4] {
            let what = format!("{stem} pm_selected at {samples}");
            let d = render(&lib, "pm_selected", (PixelFormat::RGBA32Float, 1), samples);
            let pipeline = match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Err(Error::Unsupported(u)) if u.feature == Feature::RasterSampleCount => {
                    assert!(samples > 1, "{what}: {u:?}");
                    continue;
                }
                result => result.unwrap_or_else(|e| panic!("{what}: {e:?}")),
            };
            let mut inputs = 0;
            for m in &pipeline.stages {
                check_words_valid(&m.spirv, &pipeline.requirements, dev.profile())
                    .unwrap_or_else(|e| panic!("{what} {:?}: L3: {e}", m.stage));
                if m.stage == ShaderStage::FRAGMENT {
                    inputs = located_inputs(&m.spirv);
                }
            }
            assert_eq!(inputs, 2, "{what}");
            made += 1;
        }
    }
    assert!(made > 20, "{made}");
}

/// An offset read past the function's first block (`pm_offset_after_discard`, whose reads follow a
/// branch to a discard), where some of the quad's invocations may have left, at a run-time offset
/// (loaded from a buffer), is lowered on every profile: at one sample, and at four samples where it
/// rasterizes four. The module reads each interpolant at an offset in a function's first block
/// alone, its plane's center, and the site evaluates the plane.
#[test]
fn an_offset_read_where_the_quad_may_have_left_evaluates_the_plane_the_entry_read() {
    let lib = library("pull_model_interpolants");
    let stems = stems();
    let mut made = [0; 2];
    for stem in &stems {
        let dev = Device::from_queries(description(stem).expect("description")).expect("device");
        for (at, samples) in [1, 4].into_iter().enumerate() {
            let what = format!("{stem} pm_offset_after_discard at {samples}");
            let d = render(
                &lib,
                "pm_offset_after_discard",
                (PixelFormat::RGBA32Float, 2),
                samples,
            );
            let pipeline = match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Err(Error::Unsupported(u)) if u.feature == Feature::RasterSampleCount => {
                    assert!(samples > 1, "{what}: {u:?}");
                    continue;
                }
                result => result.unwrap_or_else(|e| panic!("{what}: {e:?}")),
            };
            let (mut first, mut later) = (0, 0);
            for m in &pipeline.stages {
                check_words_valid(&m.spirv, &pipeline.requirements, dev.profile())
                    .unwrap_or_else(|e| panic!("{what} {:?}: L3: {e}", m.stage));
                let (f, l) = super::engine_interpolate_flow::interpolations(&m.spirv, false);
                (first, later) = (first + f, later + l);
            }
            assert!(
                first > 0 && later == 0,
                "{what}: {first} reads, {later} past the entry"
            );
            made[at] += 1;
        }
    }
    assert_eq!(made[0], stems.len(), "at one sample: {made:?}");
    assert!(made[1] > 0, "at four samples: {made:?}");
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
    let lib = library("pull_model_interpolants");
    let mut checked = [0; 2];
    for stem in stems() {
        let dev = Device::from_queries(description(&stem).expect("description")).expect("device");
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

/// A read at a sample compiled for a pass that places its samples
/// (`LoweringInputs::placed_samples`) is at the sample's pushed position
/// (`PushField::SamplePositions`) through `InterpolateAtOffset` and names no sample, by an index
/// the function is given (`pm_sample`) or its own `[[sample_id]]` (`pm_sample_id`), on every
/// profile that compiles it; without the input it names one and pushes no position. A function that
/// reads at the center or the centroid compiles alike either way.
#[test]
fn a_read_at_a_sample_of_a_pass_that_places_its_samples_is_at_the_pushed_position() {
    let bc = engine_fixture("pull_model_interpolants");
    let mut checked = [0; 2];
    for (stem, p) in committed_profiles().expect("the committed profiles") {
        for (fragment, at_sample) in [
            ("pm_sample", true),
            ("pm_sample_id", true),
            ("pm_center", false),
            ("pm_centroid", false),
        ] {
            let made = |placed| {
                let mut inputs = LoweringInputs::new();
                inputs.multisampled = true;
                inputs.placed_samples = placed;
                let what = format!("{stem} {fragment}, placed {placed}");
                let a = match compile_with(&bc, fragment, &p, &inputs) {
                    Err(Error::Unsupported(_)) => return None,
                    result => result.unwrap_or_else(|e| panic!("{what}: {e}")),
                };
                let (_, words) =
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                let pushed = (a.interface.push.fields.iter())
                    .any(|field| field.field == PushField::SamplePositions);
                Some((words, pushed))
            };
            let (Some((named, no)), Some((placed, yes))) = (made(false), made(true)) else {
                continue;
            };
            let what = format!("{stem} {fragment}");
            let by_number = |words| holds_ext_inst(words, GlslStd450Op::InterpolateAtSample as u32);
            assert_eq!((by_number(&named), no), (at_sample, false), "{what}");
            assert_eq!((by_number(&placed), yes), (false, at_sample), "{what}");
            assert!(at_sample || named == placed, "{what}: the input changes it");
            checked[usize::from(at_sample)] += 1;
        }
    }
    assert!(checked.iter().all(|&n| n > 4), "{checked:?}");
}

/// Whether `words` holds an `OpExtInst` of instruction `number`. The translator imports one set
/// whose instructions these are, `GLSL.std.450`.
fn holds_ext_inst(words: &[u32], number: u32) -> bool {
    spirv_insts(words)
        .iter()
        .any(|inst| inst[0] & 0xffff == Op::ExtInst as u32 && inst.get(4) == Some(&number))
}

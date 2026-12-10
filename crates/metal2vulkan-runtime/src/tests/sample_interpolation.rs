//! `Metrics::sample_interpolating_states`: a render pipeline state made whose fragment function
//! interpolates an input at a sample counts 1, and one that reads its inputs at the pixel's
//! center counts 0, under a device cfg, on every device of the cfg's kind. The functions are the
//! owned fixture `pull_model_interpolants`' `pm_sample_id` (an input read at the fragment's own
//! `[[sample_id]]`) and `pm_center`, each after `pm_place`, into two `RGBA32Float` attachments at
//! 4 samples. Each state is made once on its device, so each makes its own content.
//!
//! `llvm-as` assembles the fixture; without it the test skips visibly.

use crate::tests::command::on_device::each_device;
use crate::tests::draw::on_device::library;
use crate::tests::labels::Label;
use crate::{
    ColorAttachmentDescriptor, FunctionDescriptor, PixelFormat, RenderPipelineDescriptor,
    StageSource,
};
use metal2vulkan_devtools::engine_dir;

#[test]
fn every_device_counts_the_render_states_that_interpolate_at_a_sample() {
    let Some(library) = library(&engine_dir().join("pull_model_interpolants.ll")) else {
        return;
    };
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    each_device(Label::SampleInterpolation, |name, _, device| {
        for (fragment, want) in [("pm_center", 0), ("pm_sample_id", 1)] {
            let what = format!("{name}: {fragment}");
            let mut d = RenderPipelineDescriptor::new(function("pm_place"));
            d.fragment = Some(function(fragment));
            for slot in d.color_attachments.iter_mut().take(2) {
                *slot = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
            }
            d.raster_sample_count = 4;
            let before = device.counters().metrics().sample_interpolating_states;
            (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let after = device.counters().metrics().sample_interpolating_states;
            assert_eq!(
                after - before,
                want,
                "{what}: the states that interpolate at a sample"
            );
            println!("{what}: counted {}", after - before);
        }
    });
}

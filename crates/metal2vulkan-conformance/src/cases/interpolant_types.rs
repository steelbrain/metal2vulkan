//! `interpolants-of-each-type`: `interpolate_at_center`, `interpolate_at_centroid`,
//! `interpolate_at_sample` and `interpolate_at_offset` of an `interpolant` of every type it has:
//! `float` and `half`, alone and in vectors of two, three and four, with perspective and without.
//!
//! `pull_model_reads` holds what the places are and what a `w` does. Here every vertex has a `w` of
//! 1 and each input holds the pixel place it lies at, so a read is a number of sixteenths of a pixel
//! that names the place, and the function rounds it there itself: nothing rests on the last bits of a
//! device's interpolation. The triangle covers every pixel whole, so a centroid is the center.
//!
//! # Why this family is safe
//!
//! One triangle a row over a target of 4 by 4 pixels, no loop, each pixel at words of its own.

use crate::case::Abort;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
    ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: none, core Metal
        Scene::new("interpolants-of-each-type", each_type).announcing(&[
            Degradation::DeviceFragmentRuns,
            Degradation::DeviceInterpolation,
            Degradation::DeviceInterpolationOffset,
            Degradation::ExtrapolatedInterpolation,
            Degradation::MultisamplePosition,
        ]),
    ]
}

const FIXTURE: &str = "shader_programs/interpolants_of_each_type";
const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
/// The target's side.
const SIDE: u32 = 4;
/// The viewport's side and the triangle's: its long side lies past every pixel of the target, and no
/// vertex lies outside the viewport.
const REACH: f32 = 10.0;
/// The bytes the pixels write: four functions of sixteen inputs, four words each.
const WRITTEN: usize = (SIDE * SIDE) as usize * 4 * 16 * 16;

fn each_type(b: &mut Bench<'_>) {
    for (name, samples, sample, offset) in [
        ("one-sample", 1, 0, [0.25, 0.75]),
        ("the-first-of-four", 4, 0, [0.0, 0.9375]),
        ("the-third-of-four", 4, 2, [0.875, 0.125]),
    ] {
        b.row(name, |b| reads(b, samples, sample, offset));
    }
}

fn reads(b: &mut Bench<'_>, samples: u32, sample: u32, offset: [f32; 2]) -> Result<(), Abort> {
    let out = b.zeroed(WRITTEN)?;
    let target = b.target(&match samples {
        1 => TargetSpec::plain(COLOR, [SIDE; 2]),
        _ => TargetSpec::plain(COLOR, [SIDE; 2]).multisampled(samples),
    })?;
    let colors = [Some(ColorState::new(COLOR))];
    let spec = RenderPipelineSpec::new("iet_place", "iet_reads", &colors).multisampled(samples);
    let steps = vec![
        RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
        RenderStep::Viewport(ViewportRect {
            origin: [0.0; 2],
            size: [f64::from(REACH); 2],
            depth: [0.0, 1.0],
        }),
        RenderStep::VertexBytes {
            bytes: REACH.to_le_bytes().to_vec(),
            index: 0,
        },
        RenderStep::fragment_buffer(out, 0),
        RenderStep::FragmentBytes {
            bytes: sample.to_le_bytes().to_vec(),
            index: 1,
        },
        RenderStep::FragmentBytes {
            bytes: offset.into_iter().flat_map(f32::to_le_bytes).collect(),
            index: 2,
        },
        draw(PrimitiveType::Triangle, 3),
    ];
    let color = PassColor::cleared(target, [0.0; 4]);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![color]).drawing(steps),
    )])?;
    let words = b.read(out, WRITTEN)?;
    b.shows("sixteenths", words, Element::I32, 64);
    Ok(())
}

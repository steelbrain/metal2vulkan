//! What `setColorAttachmentMap:` changes of a draw through a pipeline the device made.
//!
//! `color-attachment-maps-over-a-device-pipeline`: a pass of three attachments that asks for
//! `supportColorAttachmentMapping`, and draws of a fragment function of two outputs behind each
//! kind of map: none, nil, a new one, the outputs exchanged, moved up by one, sent to one
//! attachment, one of them sent to an attachment the pass lacks, a map set between two draws, one
//! set back to nil, and one in a pass that does not ask for the property.
//!
//! An Apple M3 Max under macOS 27.0.1 draws all of them alike: a map changes nothing for a pipeline
//! of `MTLRenderPipelineDescriptor`. It moves the outputs only of a pipeline a Metal 4 compiler
//! makes with `MTL4LogicalToPhysicalColorAttachmentMappingStateInherited` (probe
//! `color_attachment_map.m`), which the runtime has no way to make. So the runtime has no such
//! call, and its side of the suite makes none.
//!
//! # Why this family is safe
//!
//! Each pass draws one or two triangles into attachments of 8 by 8 texels, from buffers that hold
//! a color for each texel.

use crate::case::Abort;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new(
        "color-attachment-maps-over-a-device-pipeline",
        maps,
    )]
}

const FIXTURE: &str = "rt6_pair";
const SIDE: u32 = 8;
const FORMAT: PixelFormat = PixelFormat::RGBA32Float;

/// A call that sets the map: the attachment each output goes to, from output 0, or nil.
fn map(attachments: &[u8]) -> RenderStep {
    RenderStep::ColorAttachmentMap {
        attachments: attachments.to_vec(),
    }
}

fn maps(b: &mut Bench<'_>) {
    let nil: &[u8] = &[];
    for (row, asked, first, second) in [
        ("none", true, vec![], None),
        ("nil", true, vec![map(nil)], None),
        ("new", true, vec![map(&[0, 1])], None),
        ("exchanged", true, vec![map(&[1, 0])], None),
        ("moved-up", true, vec![map(&[1, 2])], None),
        ("to-one-attachment", true, vec![map(&[2, 2])], None),
        ("past-the-pass", true, vec![map(&[0, 7])], None),
        ("between-draws", true, vec![], Some(map(&[1, 0]))),
        ("back-to-nil", true, vec![map(&[1, 0]), map(nil)], None),
        ("not-asked-for", false, vec![map(&[1, 0])], None),
    ] {
        b.row(row, |b| drawn(b, asked, first, second));
    }
}

fn drawn(
    b: &mut Bench<'_>,
    asked: bool,
    first: Vec<RenderStep>,
    second: Option<RenderStep>,
) -> Result<(), Abort> {
    let colors = |base: u32| -> Vec<f32> {
        let count = SIDE * SIDE * 4;
        (0..count).map(|at| (base + at) as f32 * 0.25).collect()
    };
    let (zeros, ones) = (b.floats(&colors(1))?, b.floats(&colors(1000))?);
    let width = b.words(&[SIDE])?;
    let mut targets = Vec::new();
    for _ in 0..3 {
        targets.push(b.target(&TargetSpec::read(FORMAT, [SIDE; 2]))?);
    }
    let states = [Some(ColorState::new(FORMAT)); 3];
    let spec = RenderPipelineSpec::new("rt6_pair_vertex", "rt6_pair_two", &states);
    let pipeline = b.pipeline(FIXTURE, &spec)?;
    let half = u64::from(SIDE / 2);
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(zeros, 0),
        RenderStep::fragment_buffer(width, 1),
        RenderStep::fragment_buffer(ones, 2),
    ];
    steps.extend(first);
    if let Some(second) = second {
        steps.push(RenderStep::Scissor(ScissorBox::new(0, 0, half, half * 2)));
        steps.push(draw(PrimitiveType::Triangle, 3));
        steps.push(second);
        steps.push(RenderStep::Scissor(ScissorBox::new(
            half,
            0,
            half,
            half * 2,
        )));
    }
    steps.push(draw(PrimitiveType::Triangle, 3));
    let cleared = (0..).zip(&targets).map(|(at, target)| {
        let clear = -1.0 - f64::from(at);
        PassColor::cleared(*target, [clear; 4])
    });
    let mut pass = RenderPass::clearing(cleared.collect()).drawing(steps);
    if asked {
        pass = pass.mapping_colors();
    }
    b.render(&[RenderWork::Pass(pass)])?;
    for (at, target) in targets.into_iter().enumerate() {
        b.shows_texels(
            &format!("attachment-{at}"),
            target,
            [SIDE; 2],
            Element::F32,
            4,
        )?;
    }
    Ok(())
}

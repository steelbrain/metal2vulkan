//! What a vertex function that names its slice and its viewport for each triangle draws, where
//! nothing in the function says that a triangle's three vertices agree: it reads both from a buffer
//! at `vertex_id / 3`.
//!
//! `triangles-into-slices-and-viewports`: one draw of six triangles into three slices through two
//! viewports, two of them into one place; and the same in a pass of one slice, which takes no index.
//! Each texel holds the index the triangle read beside the slice and the viewport its fragment
//! function was told. Every edge lies on a viewport's diagonal or outside it, so the sites hold the
//! texels a triangle covers whole and the clear elsewhere.

use crate::case::Abort;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetShape, TargetSpec, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveTopologyClass, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("triangles-into-slices-and-viewports", triangles)]
}

const FIXTURE: &str = "engine/rt6_per_primitive";
const SIZE: [u32; 2] = [8, 4];
const SLICES: u32 = 3;

/// Each triangle's viewport and slice: the last draws again where the first drew.
const PLACES: [[u32; 2]; 6] = [[0, 0], [1, 0], [0, 2], [1, 1], [0, 1], [0, 0]];

fn triangles(b: &mut Bench<'_>) {
    b.row("three-slices", |b| drawn(b, SLICES));
    b.row("one-slice", |b| drawn(b, 0));
}

fn drawn(b: &mut Bench<'_>, layers: u32) -> Result<(), Abort> {
    // A triangle that covers its viewport whole.
    let whole = [
        -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
    ];
    let corners = b.floats(&whole.repeat(PLACES.len()))?;
    let indices = b.words(&PLACES.map(|[viewport, slice]| viewport << 8 | slice))?;
    let format = PixelFormat::R32Uint;
    let target = b.target(&TargetSpec::read(format, SIZE).shaped(TargetShape::array(SLICES)))?;
    let colors = [Some(ColorState::new(format))];
    let spec = RenderPipelineSpec::new("rt6_per_primitive", "rt6_per_primitive_read", &colors)
        .topology_class(PrimitiveTopologyClass::Triangle);
    let pipeline = b.pipeline(FIXTURE, &spec)?;
    let half = [f64::from(SIZE[0] / 2), f64::from(SIZE[1])];
    // Every slice first holds 9; the pass's own clear is 0.
    let marked = RenderPass::clearing(vec![PassColor::cleared(target, [9.0, 0.0, 0.0, 0.0])])
        .layered(SLICES);
    let drawn = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
        .layered(layers)
        .drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::Viewports(vec![
                ViewportRect::new([0.0; 2], half),
                ViewportRect::new([half[0], 0.0], half),
            ]),
            RenderStep::vertex_buffer(corners, 0),
            RenderStep::vertex_buffer(indices, 1),
            draw(PrimitiveType::Triangle, 3 * PLACES.len() as u32),
        ]);
    b.render(&[RenderWork::Pass(marked), RenderWork::Pass(drawn)])?;
    for slice in 0..SLICES {
        let at = (ReadAt::new(0, slice), Plane::Whole);
        let texels = b.texels_at(target, at, SIZE, Element::U32, 1)?;
        b.shows(&format!("slice-{slice}"), texels, Element::U32, SIZE[0]);
    }
    Ok(())
}

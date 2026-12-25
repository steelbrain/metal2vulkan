//! What a fragment input reads whose interpolation is stated both ways.
//!
//! `inputs-keyed-center-and-flat`: a `float` and a `uint` whose AIR states `air.center` and
//! `air.flat`, in one order and in the other, a pair MSL has no spelling for. A list, a later
//! triangle of a list, a strip and an indexed draw each fill a quarter of the target, and every
//! pixel tells whose vertex both inputs came from.
//!
//! Every input is a vertex's ID, and every triangle covers the whole target, so no answer rests on
//! how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each row is one pass of six triangles over a target of 8 by 4 texels.

use super::frame_targets::pass;
use crate::render::{
    ColorState, PassColor, RenderPipelineSpec, RenderStep, ScissorBox, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{IndexType, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("inputs-keyed-center-and-flat", center_and_flat)]
}

const FIXTURE: &str = "shader_programs/center_flat_keys";
const SIZE: [u32; 2] = [8, 4];
const VERTICES: usize = 12;

fn center_and_flat(b: &mut Bench<'_>) {
    for (order, fragment) in [
        ("center-first", "cfk_center_first"),
        ("flat-first", "cfk_flat_first"),
    ] {
        b.row(order, |b| {
            let formats = [PixelFormat::RGBA32Float, PixelFormat::RGBA32Uint];
            let colors = formats.map(|format| Some(ColorState::new(format)));
            let spec = RenderPipelineSpec::new("cfk_vertex", fragment, &colors);
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            // Any three vertices in a row are a triangle over the whole target.
            let corners: [[f32; 4]; 3] = [
                [-1.0, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0],
            ];
            let corners: Vec<f32> = corners
                .into_iter()
                .cycle()
                .take(VERTICES)
                .flatten()
                .collect();
            let corners = b.floats(&corners)?;
            let indices = b.words(&[6, 4, 5])?;
            let draw = |primitive, first, count| RenderStep::Draw {
                primitive,
                first,
                count,
                instances: 1,
            };
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(corners, 0),
            ];
            for (x, draw) in [
                (0, draw(PrimitiveType::Triangle, 1, 3)),
                (2, draw(PrimitiveType::Triangle, 2, 6)),
                (4, draw(PrimitiveType::TriangleStrip, 1, 5)),
                (
                    6,
                    RenderStep::DrawIndexed {
                        primitive: PrimitiveType::Triangle,
                        count: 3,
                        index_type: IndexType::UInt32,
                        indices,
                        offset: 0,
                        instances: 1,
                        base_vertex: 3,
                        base_instance: 0,
                    },
                ),
            ] {
                steps.extend([RenderStep::Scissor(ScissorBox::new(x, 0, 2, 4)), draw]);
            }
            let mut held = Vec::new();
            let mut attached = Vec::new();
            for format in formats {
                let target = b.target(&TargetSpec::read(format, SIZE))?;
                attached.push(PassColor::cleared(target, [99.0; 4]));
                held.push(target);
            }
            b.render(&[pass(attached, None, steps)])?;
            b.shows_texels("as-float", held[0], SIZE, Element::F32, 4)?;
            b.shows_texels("as-uint", held[1], SIZE, Element::U32, 4)
        });
    }
}

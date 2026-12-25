//! `strips-restarted-with-every-offset`: indexed triangle strips whose draw states every offset a
//! draw has at once.
//!
//! Two strips of four vertices behind one restart index, three instances from the second, a base
//! vertex of 4 or of -4, indices that start past the front of their buffer, and an attribute the
//! vertex descriptor steps by instance, at rates of 1, 2 and 3, or not at all. Each draw is encoded
//! with its numbers and with an argument buffer that holds them, over indices of 16 and of 32 bits.
//!
//! A covered texel holds the stepped attribute, the vertex's number with its base, and the
//! instance's with its own, and each instance lies a row lower, so an offset that is dropped or added
//! twice shows in a texel's words or in its place. Every edge lies between pixels.
//!
//! # Why this family is safe
//!
//! Each row is one draw of 27 indices at most, each of a vertex inside its buffer.

use super::frame_targets::pass;
use crate::case::Abort;
use crate::render::{
    ColorState, PassColor, RenderPipelineSpec, RenderStep, TargetSpec, VertexAttribute,
    VertexBufferLayout, VertexLayout,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    IndexType, PixelFormat, PrimitiveType, VertexFormat, VertexStepFunction,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("strips-restarted-with-every-offset", strips)]
}

/// The fixture whose vertex function fetches a place and a mark, and whose fragment function answers
/// the mark and the two numbers.
const FIXTURE: &str = "icb_merged_attributes";
const SIZE: [u32; 2] = [16, 8];
/// The columns of the three rectangles, each of four vertices.
const COLUMNS: [[f32; 2]; 3] = [[0.0, 4.0], [5.0, 9.0], [10.0, 15.0]];
/// The indices before the draw's first.
const SKIPPED: u32 = 2;
const INSTANCES: u32 = 3;
const BASE_INSTANCE: u32 = 2;

/// One draw.
#[derive(Clone, Copy)]
struct Strips {
    step: VertexStepFunction,
    rate: u32,
    index_type: IndexType,
    base_vertex: i32,
    indirect: bool,
}

fn strips(b: &mut Bench<'_>) {
    let steps = [
        ("each-instance", VertexStepFunction::PerInstance, 1),
        ("two-instances", VertexStepFunction::PerInstance, 2),
        ("three-instances", VertexStepFunction::PerInstance, 3),
        ("constant", VertexStepFunction::Constant, 0),
    ];
    for (step_name, step, rate) in steps {
        for (index_name, index_type) in [("16", IndexType::UInt16), ("32", IndexType::UInt32)] {
            for (base_name, base_vertex) in [("4", 4), ("minus-4", -4)] {
                for (form, indirect) in [("direct", false), ("indirect", true)] {
                    let row = format!("{step_name}/{index_name}-bits/base-{base_name}/{form}");
                    let drawn = Strips {
                        step,
                        rate,
                        index_type,
                        base_vertex,
                        indirect,
                    };
                    b.row(&row, |b| drawn.run(b));
                }
            }
        }
    }
}

impl Strips {
    /// The indices, those the draw skips among them: two strips behind their restart index.
    fn indices(&self) -> Vec<u32> {
        let first = if self.base_vertex < 0 { 4 } else { 0 };
        let restart = match self.index_type {
            IndexType::UInt16 => 0xffff,
            _ => u32::MAX,
        };
        let mut indices = vec![0; SKIPPED as usize];
        indices.extend(first..first + 4);
        indices.push(restart);
        indices.extend(first + 4..first + 8);
        indices
    }

    fn run(&self, b: &mut Bench<'_>) -> Result<(), Abort> {
        let places: Vec<f32> = COLUMNS
            .iter()
            .flat_map(|&[left, right]| [left, 0.0, left, 1.0, right, 0.0, right, 1.0])
            .collect();
        let marks: Vec<u32> = (0..8).map(|at| 100 + 11 * at).collect();
        let frame = [SIZE[0] as f32, SIZE[1] as f32, 1.0, 0.0];
        let words = self.indices();
        let count = words.len() as u32 - SKIPPED;
        let (indices, width) = match self.index_type {
            IndexType::UInt16 => {
                let bytes: Vec<u8> = (words.iter())
                    .flat_map(|&word| (word as u16).to_le_bytes())
                    .collect();
                (b.buffer(&bytes)?, 2)
            }
            _ => (b.words(&words)?, 4),
        };
        let attributes = [
            VertexAttribute::new(0, VertexFormat::Float2, 0, 0),
            VertexAttribute::new(1, VertexFormat::UInt, 0, 1),
        ];
        let mut stepped = VertexBufferLayout::constant(1, 4);
        (stepped.step, stepped.rate) = (self.step, self.rate);
        let layouts = [VertexBufferLayout::per_vertex(0, 8), stepped];
        let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
        let mut spec = RenderPipelineSpec::new("ima_vertex", "ima_fragment", &colors);
        spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        let primitive = PrimitiveType::TriangleStrip;
        let draw = if self.indirect {
            RenderStep::DrawIndexedIndirect {
                primitive,
                index_type: self.index_type,
                indices,
                index_offset: 0,
                arguments: b.words(&[
                    count,
                    INSTANCES,
                    SKIPPED,
                    self.base_vertex as u32,
                    BASE_INSTANCE,
                ])?,
                offset: 0,
            }
        } else {
            RenderStep::DrawIndexed {
                primitive,
                count,
                index_type: self.index_type,
                indices,
                offset: u64::from(SKIPPED * width),
                instances: INSTANCES,
                base_vertex: self.base_vertex,
                base_instance: BASE_INSTANCE,
            }
        };
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::vertex_buffer(b.floats(&places)?, 0),
            RenderStep::vertex_buffer(b.words(&marks)?, 1),
            RenderStep::vertex_buffer(b.floats(&frame)?, 2),
            draw,
        ];
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIZE))?;
        let color = PassColor::cleared(target, [9.0; 4]);
        b.render(&[pass(vec![color], None, steps)])?;
        b.shows_texels("drawn", target, SIZE, Element::U32, 4)
    }
}

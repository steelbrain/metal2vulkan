//! `vertex-attributes-the-function-does-not-read`: a vertex descriptor that states more attributes
//! than its vertex function declares, and one that lacks the attribute the function declares.
//!
//! One `MTLVertexDescriptor` often serves many functions, so a descriptor carries attributes a
//! function has no declaration for. `stage-in-unread-attributes` asks a kernel's descriptor that;
//! this asks a draw's. The owned fixture `vertex_fetch_reach` declares `[[attribute(0)]]` alone, a
//! `uint` a word into each element, and writes what it fetched beside its ids' sum. Each row's
//! descriptor states that attribute the same way and other attributes beside it, so every row
//! answers the words of the first, which states no other.
//!
//! The last site is a descriptor with attribute 1 and no attribute 0: whether a pipeline state is
//! made of it.
//!
//! Nothing here can fault a GPU: rasterization is off, each draw is four points of a loop-free
//! function, and both vertex buffers are bound and hold every element an attribute names, the ones
//! nothing reads too.

use super::indirect_commands::{
    first_refused_piece, fixture_inputs, program_node, shaders_of, UNWRITTEN,
};
use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction, VertexAttribute,
    VertexBufferLayout, VertexLayout,
};
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use metal2vulkan::metal::{PrimitiveType, VertexFormat};

const FIXTURE: &str = "vertex_fetch_reach";

/// The vertex buffer index the read attribute comes from, and the one only unread ones name.
const READ: u32 = 1;
const SPARE: u32 = 2;

/// Bytes an element of either buffer takes.
const STRIDE: u32 = 32;

/// Vertices a draw names; the fixture writes a slot of two words for each.
const VERTICES: u32 = 4;
const SEGMENT: u64 = VERTICES as u64 * 8;

/// The attribute the function declares, a word into its element.
const DECLARED: VertexAttribute = VertexAttribute::new(0, VertexFormat::UInt, 4, READ);

const READ_LAYOUT: VertexBufferLayout = VertexBufferLayout::per_vertex(READ, STRIDE);

/// A row: the descriptor's attributes and layouts.
struct Row {
    name: &'static str,
    attributes: &'static [VertexAttribute],
    layouts: &'static [VertexBufferLayout],
}

const ROWS: [Row; 5] = [
    Row {
        name: "declared-alone",
        attributes: &[DECLARED],
        layouts: &[READ_LAYOUT],
    },
    Row {
        name: "beside-others-of-its-buffer",
        attributes: &[
            DECLARED,
            VertexAttribute::new(1, VertexFormat::Float4, 16, READ),
            VertexAttribute::new(2, VertexFormat::UChar4Normalized, 0, READ),
        ],
        layouts: &[READ_LAYOUT],
    },
    Row {
        name: "beside-one-over-its-bytes",
        attributes: &[
            DECLARED,
            VertexAttribute::new(1, VertexFormat::Half2, 4, READ),
        ],
        layouts: &[READ_LAYOUT],
    },
    Row {
        name: "beside-one-of-another-buffer",
        attributes: &[
            DECLARED,
            VertexAttribute::new(3, VertexFormat::Float3, 8, SPARE),
        ],
        layouts: &[READ_LAYOUT, VertexBufferLayout::per_vertex(SPARE, STRIDE)],
    },
    Row {
        name: "beside-the-last-index-at-the-constant-step",
        attributes: &[
            DECLARED,
            VertexAttribute::new(30, VertexFormat::Int4, 0, SPARE),
        ],
        layouts: &[READ_LAYOUT, VertexBufferLayout::constant(SPARE, STRIDE)],
    },
];

/// The descriptor that lacks the declared attribute.
const LACKING: Row = Row {
    name: "lacking",
    attributes: &[VertexAttribute::new(1, VertexFormat::UInt, 4, READ)],
    layouts: &[READ_LAYOUT],
};

fn pipeline(row: &Row) -> RenderPipelineSpec<'static> {
    let mut spec = RenderPipelineSpec::of(StageFunction::named(FIXTURE), None, &[]);
    spec.rasterization = false;
    spec.vertex_layout = Some(VertexLayout::new(row.attributes, row.layouts));
    spec
}

/// A vertex buffer's bytes: `from + w` at word `w`, the four elements a draw names.
fn elements(from: u32) -> Vec<u8> {
    (0..VERTICES * STRIDE / 4)
        .flat_map(|w| (from + w).to_le_bytes())
        .collect()
}

const BUFFERS: [(&str, u32, u32); 2] =
    [("buffer:read", READ, 0x100), ("buffer:spare", SPARE, 0x200)];

fn pass(pipelines: &[Handle], buffers: [Handle; 2], out: Handle) -> RenderPass {
    let mut steps: Vec<_> = (buffers.into_iter().zip(BUFFERS))
        .map(|(buffer, (_, index, _))| RenderStep::vertex_buffer(buffer, index))
        .collect();
    for (at, pipeline) in pipelines.iter().enumerate() {
        steps.extend([
            RenderStep::Pipeline(*pipeline),
            RenderStep::VertexBuffer {
                buffer: out,
                offset: at as u64 * SEGMENT,
                index: 0,
            },
            RenderStep::Draw {
                primitive: PrimitiveType::Point,
                first: 0,
                count: VERTICES,
                instances: 1,
            },
        ]);
    }
    RenderPass::sized([1, 1]).drawing(steps)
}

fn out_bytes() -> usize {
    ROWS.len() * SEGMENT as usize
}

/// The case.
pub struct VertexUnreadAttributes;

impl Case for VertexUnreadAttributes {
    fn name(&self) -> &'static str {
        "vertex-attributes-the-function-does-not-read"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shaders_of(FIXTURE, FIXTURE)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs(FIXTURE)?;
        for row in ROWS.iter().chain([&LACKING]) {
            let words = pipeline(row).words();
            inputs.push(Input::bytes(format!("pipeline:{}", row.name), &words));
        }
        for (name, _, from) in BUFFERS {
            inputs.push(Input::bytes(name, &elements(from)));
        }
        let pass = pass(&[Handle(0); ROWS.len()], [Handle(1); 2], Handle(2));
        inputs.push(Input::bytes("pass", &pass.words()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        let mut pipelines = Vec::new();
        for row in &ROWS {
            let state = side.render_pipeline(library, &pipeline(row));
            pipelines.push(made(sites, &format!("{}/pipeline", row.name), state)?);
        }
        let mut buffers = [Handle(0); 2];
        for (held, (name, _, from)) in buffers.iter_mut().zip(BUFFERS) {
            *held = made(sites, name, side.buffer(&elements(from)))?;
        }
        let unwritten = side.buffer(&vec![UNWRITTEN; out_bytes()]);
        let out = made(sites, "buffer:out", unwritten)?;
        let work = vec![RenderWork::Pass(pass(&pipelines, buffers, out))];
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        sites.push(program_node(&work, &outcome));
        if let Some((at, failure)) = first_refused_piece(&work, &outcome) {
            return Err(Abort { at, failure });
        }
        for (at, row) in ROWS.iter().enumerate() {
            let offset = at as u64 * SEGMENT;
            let read = side.read_buffer(out, offset, SEGMENT as usize);
            let read = made(sites, &format!("{}/read-back", row.name), read)?;
            let layout = ByteLayout::buffer(offset, SEGMENT, Element::U32);
            sites.push(Node::leaf(
                format!("{}/out", row.name),
                Observed::bytes(read, layout),
            ));
        }
        let lacking = side.render_pipeline(library, &pipeline(&LACKING)).is_ok();
        sites.push(Node::leaf(
            "lacking/pipeline-made",
            Observed::value(Value::Bool(lacking)),
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;

    /// Metal's recording: every row fetched the declared attribute, the word a word into each
    /// vertex's element, and no state was made without it.
    #[test]
    fn metal_fetched_the_declared_attribute() {
        let root = only_outcome("vertex-attributes-the-function-does-not-read").root;
        let want: Vec<u8> = (0..VERTICES)
            .flat_map(|vertex| [0x100 + vertex * STRIDE / 4 + 1, vertex])
            .flat_map(u32::to_le_bytes)
            .collect();
        for row in &ROWS {
            let site = format!("{}/out", row.name);
            let Some(Value::Bytes(bytes)) = root.child(&site).map(|node| &node.observed.value)
            else {
                panic!("{site} holds no bytes");
            };
            assert_eq!(*bytes, want, "{site}");
        }
        let lacking = root.child("lacking/pipeline-made").expect("the last site");
        assert_eq!(lacking.observed.value, Value::Bool(false));
    }
}

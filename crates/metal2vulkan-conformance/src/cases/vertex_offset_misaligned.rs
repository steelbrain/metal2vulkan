//! `vertex-offset-misaligned`: a vertex buffer bound at an offset that is no multiple of its
//! attribute's alignment; and `vertex-offset-misaligned-indirect-state`, the same draws with states
//! made for indirect command buffers (`supportIndirectCommandBuffers`), whose vertex function
//! fetches its attributes itself on the runtime.
//!
//! One attribute at offset 0 of a layout of stride 4, of each format of `FETCHES`: components of
//! 4, 2 and 1 bytes. `setVertexBuffer:offset:atIndex:` binds its buffer at 0 (the control), 1, 2 and
//! 3. Metal's headers and its feature-set tables give a layout's stride and an attribute's offset an
//! alignment, and say nothing of the bind's offset; Vulkan forbids a fetch at an address that is no
//! multiple of the component's size (`VUID-vkCmdDraw-format-10389`) without
//! `legacyVertexAttributes`.
//!
//! The owned fixture's vertex function writes `(v, vid)` at `out[vid]` for the attribute's value
//! `v`, and byte `b` of the attribute buffer holds `0x10 + b`, so each word of `out` names the bytes
//! its fetch read. `out` is made holding `UNWRITTEN` and read whole.
//!
//! Rasterization is disabled, each draw is four points of a loop-free function, every fetch lies
//! inside the attribute buffer and every write inside `out`: nothing here can fault a GPU.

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
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites};
use metal2vulkan::metal::{PrimitiveType, VertexFormat};

/// The owned fixture: a rasterization-disabled vertex function that fetches one `uint`
/// `[[stage_in]]` attribute and writes it with its vertex id.
const FIXTURE: &str = "icb_render_stride_template";

/// The vertex buffer index the attribute's layout reads; 0 is the function's own `out`.
const ATTRIBUTES_INDEX: u32 = 1;

/// The attribute buffer's bytes: the furthest element ends at 19.
const ATTRIBUTE_BYTES: u8 = 32;

/// Vertices each draw fetches.
const VERTICES: u32 = 4;

/// Bytes one draw's segment of `out` holds: a `uint2` a vertex.
const SEGMENT_BYTES: u64 = VERTICES as u64 * 8;

/// The offsets the attribute buffer is bound at, one draw each.
const OFFSETS: [u64; 4] = [0, 1, 2, 3];

/// Each fetch's name and attribute format (a value a `uint` input takes), one pipeline each.
const FETCHES: [(&str, VertexFormat); 3] = [
    ("UInt", VertexFormat::UInt),
    ("UShort", VertexFormat::UShort),
    ("UChar", VertexFormat::UChar),
];

/// Bytes `out` holds: one segment a draw, each fetch's draws in turn.
const OUT_BYTES: u64 = SEGMENT_BYTES * (OFFSETS.len() * FETCHES.len()) as u64;

/// The attribute of fetch `at` of [`FETCHES`].
const fn attribute(at: usize) -> [VertexAttribute; 1] {
    [VertexAttribute {
        index: 0,
        format: FETCHES[at].1,
        offset: 0,
        buffer: ATTRIBUTES_INDEX,
    }]
}
const ATTRIBUTES: [[VertexAttribute; 1]; FETCHES.len()] =
    [attribute(0), attribute(1), attribute(2)];
const LAYOUTS: [VertexBufferLayout; 1] = [VertexBufferLayout::per_vertex(ATTRIBUTES_INDEX, 4)];

/// The pipeline of fetch `at` of [`FETCHES`]: the fixture's vertex function, rasterization
/// disabled, made for indirect command buffers where `indirect`.
fn pipeline_spec(at: usize, indirect: bool) -> RenderPipelineSpec<'static> {
    let mut spec = RenderPipelineSpec::of(StageFunction::named(FIXTURE), None, &[]);
    spec.rasterization = false;
    spec.vertex_layout = Some(VertexLayout::new(&ATTRIBUTES[at], &LAYOUTS));
    spec.support_indirect_command_buffers = indirect;
    spec
}

/// The attribute buffer: `0x10 + b` at byte `b`.
fn attribute_bytes() -> Vec<u8> {
    (0..ATTRIBUTE_BYTES).map(|b| 0x10 + b).collect()
}

/// The pass: no attachment at a 1 by 1 extent, and per pipeline and offset `out` bound at
/// its segment, the attributes at the offset, and a draw of [`VERTICES`] points.
fn pass(pipelines: [Handle; FETCHES.len()], out: Handle, attributes: Handle) -> RenderPass {
    let mut steps = Vec::new();
    let mut segment = 0;
    for pipeline in pipelines {
        steps.push(RenderStep::Pipeline(pipeline));
        for offset in OFFSETS {
            steps.push(RenderStep::VertexBuffer {
                buffer: out,
                offset: segment,
                index: 0,
            });
            steps.push(RenderStep::VertexBuffer {
                buffer: attributes,
                offset,
                index: ATTRIBUTES_INDEX,
            });
            steps.push(RenderStep::Draw {
                primitive: PrimitiveType::Point,
                first: 0,
                count: VERTICES,
                instances: 1,
            });
            segment += SEGMENT_BYTES;
        }
    }
    RenderPass::sized([1, 1]).drawing(steps)
}

/// The two cases.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(VertexOffsetMisaligned { indirect: false }),
        Box::new(VertexOffsetMisaligned { indirect: true }),
    ]
}

/// The case of states made for indirect command buffers, or of plain ones.
struct VertexOffsetMisaligned {
    indirect: bool,
}

impl Case for VertexOffsetMisaligned {
    fn name(&self) -> &'static str {
        match self.indirect {
            false => "vertex-offset-misaligned",
            // Row: Indirect command buffers (rendering), from Apple3
            true => "vertex-offset-misaligned-indirect-state",
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shaders_of(FIXTURE, FIXTURE)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs(FIXTURE)?;
        for (at, (name, ..)) in FETCHES.iter().enumerate() {
            inputs.push(Input::bytes(
                format!("render-pipeline:{name}"),
                &pipeline_spec(at, self.indirect).words(),
            ));
        }
        inputs.push(Input::bytes("buffer:attributes", &attribute_bytes()));
        inputs.push(Input::bytes(
            "buffer:out",
            &vec![UNWRITTEN; OUT_BYTES as usize],
        ));
        let pipelines = [Handle(0), Handle(1), Handle(2)];
        inputs.push(Input::bytes(
            "pass",
            &pass(pipelines, Handle(3), Handle(4)).words(),
        ));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        let mut pipelines = [Handle(0); FETCHES.len()];
        for (at, pipeline) in pipelines.iter_mut().enumerate() {
            *pipeline = made(
                sites,
                &format!("pipeline/{}", FETCHES[at].0),
                side.render_pipeline(library, &pipeline_spec(at, self.indirect)),
            )?;
        }
        let attributes = made(sites, "buffer:attributes", side.buffer(&attribute_bytes()))?;
        let out = made(
            sites,
            "buffer:out",
            side.buffer(&vec![UNWRITTEN; OUT_BYTES as usize]),
        )?;
        let work = vec![RenderWork::Pass(pass(pipelines, out, attributes))];
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        sites.push(program_node(&work, &outcome));
        if let Some((at, failure)) = first_refused_piece(&work, &outcome) {
            return Err(Abort { at, failure });
        }
        let read = side
            .read_buffer(out, 0, OUT_BYTES as usize)
            .map_err(|failure| Abort {
                at: "out".to_owned(),
                failure,
            })?;
        sites.push(Node::leaf(
            "out",
            Observed::bytes(read, ByteLayout::buffer(0, OUT_BYTES, Element::U32)),
        ));
        Ok(())
    }
}

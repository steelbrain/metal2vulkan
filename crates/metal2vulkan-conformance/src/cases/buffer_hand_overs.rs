//! `passes-hand-buffers-over`: a buffer one render pass's functions write and the next pass of the
//! command buffer takes, by each way a draw reads one. The program states no barrier between the
//! two: Metal orders the passes of a command buffer by the resources they use.
//!
//! | row | what the first pass writes | what the second takes it as |
//! |---|---|---|
//! | `fragment-to-vertex-function` | a fragment function stores the color it fetches | a buffer the vertex function reads |
//! | `fragment-to-vertex-attributes` | the same, a color a vertex | a vertex buffer the descriptor fetches from |
//! | `vertex-to-indices` | a vertex function without rasterization stores its IDs | an index buffer |
//! | `vertex-to-indirect-arguments` | the same | an indirect draw's arguments |
//! | `fragment-read-then-vertex-write` | nothing: its fragments read a color | the buffer a vertex function then writes |
//! | `drawn-texture-to-vertex-function` | its attachment | a texture the vertex function reads |
//!
//! Each row's second target says which bytes its draw read, and the buffers begin with values that
//! draw nothing or draw elsewhere. Every color is a `float` the case states, and no triangle's edge
//! crosses a pixel's center. The functions are the owned fixtures `tob_renders`, `a8r_targets`,
//! `rvc_draw_bases`, `primitive_ids` and `var_reads`. Nothing here can fault a GPU: 8 by 8 targets,
//! no loop, and an index, a count or a place left at its first value still lies inside its buffer.

use crate::case::{Abort, Case, Handle};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    StageFunction, TargetSpec, VertexAttribute, VertexBufferLayout, VertexLayout,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{IndexType, PixelFormat, PrimitiveType, VertexFormat};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(
        Scene::new("passes-hand-buffers-over", hand_overs).announcing(&[
            Degradation::UnorderedFetchWithinDraw,
            Degradation::UndefinedFetchInHelpers,
        ]),
    )]
}

const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
const SIDE: u32 = 8;
const SIZE: [u32; 2] = [SIDE; 2];
/// The bytes of a `float4` a pixel.
const TEXELS: usize = (SIDE * SIDE * 16) as usize;
/// The clear and the color of each row's second pass.
const CLEAR: [f64; 4] = [-1.0; 4];
const DRAWN: [f32; 4] = [2.0, 3.0, 4.0, 5.0];
/// A rectangle inside the target, and one whose lower left triangle's long edge runs between the
/// pixels' centers.
const RECTANGLE: [f32; 4] = [-0.5, -1.0, 0.75, 0.5];
const TALL: [f32; 4] = [-1.0, -1.0, 1.0, 3.0];
/// Where `draw_bases_in_a_vertex_function` stores vertex 0 of instance 1, in words.
const FIRST_OF_INSTANCE_1: u64 = 8 * 4;
/// The bytes it stores of two instances.
const STORED: usize = 16 * 16;

fn hand_overs(b: &mut Bench<'_>) {
    b.row("fragment-to-vertex-function", |b| {
        let stored = b.zeroed(TEXELS)?;
        let first = fetched_into(b, stored, &[RECTANGLE])?;
        let second = Second::new(b, "tob_rect", stored, 0)?;
        second.shows(b, first, draw(PrimitiveType::Triangle, 6))
    });
    b.row("fragment-to-vertex-attributes", |b| {
        // Three places in pixels, a color's first two lanes each.
        let places = [[0.0, 0.0], [8.0, 0.0], [0.0, 12.0]].map(|[x, y]| [x, y, 0.0, 0.0]);
        let stored = b.zeroed(TEXELS)?;
        let first = fetched_into(b, stored, &places)?;
        let attributes = [VertexAttribute::new(0, VertexFormat::Float2, 0, 0)];
        let layouts = [VertexBufferLayout::per_vertex(0, 16)];
        let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
        let mut spec = RenderPipelineSpec::new("pi_attrib", "pi_ids", &colors);
        spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        let pipeline = b.pipeline("primitive_ids", &spec)?;
        let frame = b.floats(&[SIDE as f32, SIDE as f32, 0.0, 0.0])?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIZE))?;
        let color = PassColor::cleared(target, [9.0; 4]);
        let second = RenderPass::clearing(vec![color]).drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(stored, 0),
            RenderStep::vertex_buffer(frame, 1),
            RenderStep::triangle(),
        ]);
        b.render(&[RenderWork::Pass(first), RenderWork::Pass(second)])?;
        b.shows_texels("second", target, SIZE, Element::U32, 4)
    });
    b.row("vertex-to-indices", |b| {
        let stored = b.zeroed(STORED)?;
        let first = bases_into(b, stored)?;
        let corners = b.floats(&TALL)?;
        let second = Second::new(b, "tob_rect", corners, 0)?;
        // Instance 1's vertex 2 stored 2, 1, 0, 0: a triangle where zeros are none.
        let indexed = RenderStep::DrawIndexed {
            primitive: PrimitiveType::Triangle,
            count: 3,
            index_type: IndexType::UInt32,
            indices: stored,
            offset: (FIRST_OF_INSTANCE_1 + 2 * 4) * 4,
            instances: 1,
            base_vertex: 0,
            base_instance: 0,
        };
        second.shows(b, first, indexed)
    });
    b.row("vertex-to-indirect-arguments", |b| {
        let stored = b.zeroed(STORED)?;
        let first = bases_into(b, stored)?;
        let corners = b.floats(&RECTANGLE)?;
        let second = Second::new(b, "tob_rect", corners, 0)?;
        // Instance 1's vertex 6 stored 6, 1, 0, 0: six vertices and one instance from 0.
        let indirect = RenderStep::DrawIndirect {
            primitive: PrimitiveType::Triangle,
            arguments: stored,
            offset: (FIRST_OF_INSTANCE_1 + 6 * 4) * 4,
        };
        second.shows(b, first, indirect)
    });
    b.row("fragment-read-then-vertex-write", |b| {
        let shared = b.floats(&DRAWN.repeat(STORED / 16))?;
        let corners = b.floats(&RECTANGLE)?;
        let drawn = Second::new(b, "tob_rect", corners, 0)?;
        // The color of the first pass is what the second pass's vertex function writes over.
        let reads = drawn.pass(shared, draw(PrimitiveType::Triangle, 6));
        let writes = bases_into(b, shared)?;
        b.render(&[RenderWork::Pass(reads), RenderWork::Pass(writes)])?;
        b.shows_texels("first", drawn.target, SIZE, Element::F32, 4)?;
        let bytes = b.read(shared, STORED)?;
        b.shows("written", bytes, Element::U32, 4);
        Ok(())
    });
    b.row("drawn-texture-to-vertex-function", texture_to_vertex);
}

/// A pass whose fragments store in `out` the colors of its attachment, a `float4` a pixel from the
/// upper left: `values` along the first row, and zeros.
fn fetched_into(b: &mut Bench<'_>, out: Handle, values: &[[f32; 4]]) -> Result<RenderPass, Abort> {
    const FIXTURE: &str = "a8r_targets";
    let colors = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new("a8r_vertex", "a8r_fill", &colors);
    let fill = b.pipeline(FIXTURE, &spec)?;
    let spec = RenderPipelineSpec::new("a8r_vertex", "a8r_fetch", &colors);
    let fetch = b.pipeline(FIXTURE, &spec)?;
    let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let mut steps = vec![RenderStep::Pipeline(fill)];
    for (x, value) in (0..).zip(values) {
        steps.extend([
            RenderStep::fragment_buffer(b.floats(value)?, 0),
            RenderStep::Scissor(ScissorBox::new(x, 0, 1, 1)),
            RenderStep::triangle(),
        ]);
    }
    let [width, height] = SIZE.map(u64::from);
    steps.extend([
        RenderStep::Pipeline(fetch),
        RenderStep::fragment_buffer(out, 1),
        RenderStep::Scissor(ScissorBox::new(0, 0, width, height)),
        RenderStep::triangle(),
    ]);
    let color = PassColor::cleared(target, [0.0; 4]);
    Ok(RenderPass::clearing(vec![color]).drawing(steps))
}

/// A pass of two instances of eight vertices without rasterization, each of which stores its
/// vertex and instance IDs and zeros in `out`.
fn bases_into(b: &mut Bench<'_>, out: Handle) -> Result<RenderPass, Abort> {
    let vertex = StageFunction::named("draw_bases_in_a_vertex_function");
    let mut spec = RenderPipelineSpec::of(vertex, None, &[]);
    spec.rasterization = false;
    let pipeline = b.pipeline("rvc_draw_bases", &spec)?;
    let target = b.target(&TargetSpec::plain(FORMAT, SIZE))?;
    let color = PassColor::cleared(target, [0.0; 4]);
    Ok(RenderPass::clearing(vec![color]).drawing(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(out, 0),
        RenderStep::Draw {
            primitive: PrimitiveType::Point,
            first: 0,
            count: 8,
            instances: 2,
        },
    ]))
}

/// A pass that draws one color through `tob_renders`.
struct Second {
    pipeline: Handle,
    vertices: (Handle, u32),
    color: Handle,
    target: Handle,
}

impl Second {
    fn new(
        b: &mut Bench<'_>,
        vertex: &'static str,
        vertices: Handle,
        index: u32,
    ) -> Result<Self, Abort> {
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new(vertex, "tob_solid", &colors);
        Ok(Self {
            pipeline: b.pipeline("tob_renders", &spec)?,
            vertices: (vertices, index),
            color: b.floats(&DRAWN)?,
            target: b.target(&TargetSpec::plain(FORMAT, SIZE))?,
        })
    }

    /// The pass of `drawn` in the color `color` holds.
    fn pass(&self, color: Handle, drawn: RenderStep) -> RenderPass {
        let (vertices, index) = self.vertices;
        RenderPass::clearing(vec![PassColor::cleared(self.target, CLEAR)]).drawing(vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::vertex_buffer(vertices, index),
            RenderStep::fragment_buffer(color, 0),
            drawn,
        ])
    }

    /// Runs `first`, then the pass of `drawn`, and emits the second's target.
    fn shows(self, b: &mut Bench<'_>, first: RenderPass, drawn: RenderStep) -> Result<(), Abort> {
        let second = self.pass(self.color, drawn);
        b.render(&[RenderWork::Pass(first), RenderWork::Pass(second)])?;
        b.shows_texels("second", self.target, SIZE, Element::F32, 4)
    }
}

/// A texture a pass cleared and drew over in part, read at two texels by the next pass's vertex
/// function, an instance each.
fn texture_to_vertex(b: &mut Bench<'_>) -> Result<(), Abort> {
    const FIXTURE: &str = "var_reads";
    let corners = b.floats(&RECTANGLE)?;
    let drawn = Second {
        target: b.target(&TargetSpec::read(FORMAT, SIZE))?,
        ..Second::new(b, "tob_rect", corners, 0)?
    };
    let first = drawn.pass(drawn.color, draw(PrimitiveType::Triangle, 6));
    let colors = [Some(ColorState::new(FORMAT)); 2];
    let reads = b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("var_probe_read", "var_seen", &colors),
    )?;
    // A probe: its rectangle, then the texel it reads, its level and a pad. The left one reads a
    // drawn texel, the right one a cleared one.
    let probe = |[left, right]: [f32; 2], texel: [u32; 2]| {
        let rectangle = [left, -1.0, right, 1.0].map(f32::to_bits);
        [rectangle, [texel[0], texel[1], 0, 0]].concat()
    };
    let probes = [probe([-1.0, 0.0], [3, 6]), probe([0.0, 1.0], [0, 0])].concat();
    let probes = b.words(&probes)?;
    let targets = [
        b.target(&TargetSpec::plain(FORMAT, SIZE))?,
        b.target(&TargetSpec::plain(FORMAT, SIZE))?,
    ];
    let cleared = targets.map(|target| PassColor::cleared(target, [0.0; 4]));
    let second = RenderPass::clearing(cleared.to_vec()).drawing(vec![
        RenderStep::Pipeline(reads),
        RenderStep::vertex_buffer(probes, 0),
        RenderStep::VertexTexture {
            texture: drawn.target,
            index: 0,
        },
        RenderStep::fragment_buffer(drawn.color, 0),
        RenderStep::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 6,
            instances: 2,
        },
    ]);
    b.render(&[RenderWork::Pass(first), RenderWork::Pass(second)])?;
    b.shows_texels("seen", targets[1], SIZE, Element::F32, 4)
}

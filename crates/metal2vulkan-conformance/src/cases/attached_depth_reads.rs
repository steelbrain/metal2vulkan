//! A draw that reads its own pass's depth or stencil attachment through a texture, while it writes
//! neither: depth-aware blending, a light volume, a decal.
//!
//! | case | what the pass does after it loads its depth and stencil |
//! |---|---|
//! | `attached-depth-read` | one draw tests the depth, writes none and reads it |
//! | `attached-stencil-read` | one draw tests the stencil, keeps it and reads it through an `X32_Stencil8` view |
//! | `attached-depth-read-by-a-vertex-function` | one draw whose vertex function reads the depth |
//! | `attached-depth-read-beside-stencil-writes` | one draw reads the depth and replaces the stencil |
//! | `attached-depth-read-around-a-depth-write` | a draw reads the depth, a second writes the depth of other pixels, a third reads the depth of pixels no draw of the pass wrote |
//!
//! An earlier pass clears the 16x16 `Depth32Float_Stencil8` attachment to a depth of 0.75 and a
//! stencil of 0x40, and draws its left half at 0.25 with the stencil 0x21. No draw reads a texel a
//! draw of its own pass wrote: Metal leaves that open, and an M3 Max and a Mac2 GPU answer it
//! differently ([`crate::cases::pass_start_reads`]). Each row records the colour target, which
//! holds what the draws read, and both aspects of the attachment after the pass.

use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use crate::values::LoadAction;
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, StencilOperation};

/// The owned fixture and its entries.
const FIXTURE: &str = "attached_depth_reads";
const VERTEX: &str = "adr_vertex";
const SOLID: &str = "adr_solid";
const DEPTH: &str = "adr_depth";
const STENCIL: &str = "adr_stencil";
const DEPTH_VERTEX: &str = "adr_depth_vertex";
const FLAT: &str = "adr_flat";

/// The side of every target.
const SIDE: u32 = 16;

const COMBINED: PixelFormat = PixelFormat::Depth32FloatStencil8;
const COLOR: PixelFormat = PixelFormat::RGBA32Float;
const COLOR_TEXEL: u32 = 16;

/// What the earlier pass leaves: the clears, and its left half's depth and stencil. Each depth is
/// exact in a `float`.
const FAR: f64 = 0.75;
const NEAR: f32 = 0.25;
const CLEARED: u32 = 0x40;
const MARKED: u32 = 0x21;

/// The stencil the draw beside a read replaces with, and the depth the write between two reads
/// writes.
const REPLACED: u32 = 0x52;
const BETWEEN: f32 = 0.125;

/// The pixel the vertex function reads, in the left half.
const AT: [u32; 2] = [3, 9];

/// The runs record mode takes each row over.
const RUNS: u32 = 3;

const LEFT: ScissorBox = ScissorBox::new(0, 0, 8, 16);
const WHOLE: ScissorBox = ScissorBox::new(0, 0, 16, 16);
/// The areas of the three draws of the last row: they share no pixel.
const FIRST: ScissorBox = ScissorBox::new(0, 0, 16, 5);
const SECOND: ScissorBox = ScissorBox::new(2, 5, 12, 5);
const THIRD: ScissorBox = ScissorBox::new(0, 10, 16, 6);
/// Where the draw beside a stencil write draws: across both halves.
const ACROSS: ScissorBox = ScissorBox::new(4, 3, 9, 8);

/// A draw of the pass: its functions, depth, area, tests, the stencil reference, and what its
/// functions read.
#[derive(Clone, Copy, Debug)]
struct Draw {
    vertex: &'static str,
    fragment: &'static str,
    z: f32,
    area: ScissorBox,
    tests: Tests,
    reference: u32,
}

/// A depth and stencil state of the family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tests {
    /// Writes both: the earlier pass's draw.
    WriteBoth,
    /// Depth `LessEqual`, no write; no stencil test.
    DepthTested,
    /// Stencil `Equal`, kept; depth `Always`, no write.
    StencilTested,
    /// Stencil replaced; depth `Always`, no write.
    StencilReplaced,
    /// Depth `Always`, written; no stencil test.
    DepthWritten,
}

const TESTS: [Tests; 5] = [
    Tests::WriteBoth,
    Tests::DepthTested,
    Tests::StencilTested,
    Tests::StencilReplaced,
    Tests::DepthWritten,
];

impl Tests {
    fn descriptor(self) -> DepthStencilDescriptor {
        let (compare, write) = match self {
            Tests::WriteBoth | Tests::DepthWritten => (CompareFunction::Always, true),
            Tests::DepthTested => (CompareFunction::LessEqual, false),
            Tests::StencilTested | Tests::StencilReplaced => (CompareFunction::Always, false),
        };
        let mut face = StencilDescriptor::default();
        match self {
            Tests::WriteBoth | Tests::StencilReplaced => {
                face.depth_stencil_pass_operation = StencilOperation::Replace;
            }
            Tests::StencilTested => face.stencil_compare_function = CompareFunction::Equal,
            Tests::DepthTested | Tests::DepthWritten => {}
        }
        let mut descriptor = DepthStencilDescriptor::default();
        descriptor.front_face_stencil = face;
        descriptor.back_face_stencil = face;
        descriptor.depth_compare_function = compare;
        descriptor.depth_write_enabled = write;
        descriptor
    }
}

/// A row: its name and the draws of its pass.
struct Row {
    case: &'static str,
    draws: &'static [Draw],
}

/// The earlier pass's draw.
const PRIOR: Draw = Draw {
    vertex: VERTEX,
    fragment: SOLID,
    z: NEAR,
    area: LEFT,
    tests: Tests::WriteBoth,
    reference: MARKED,
};

/// A read of the depth over `area`, which tests it and writes nothing.
const fn read(area: ScissorBox, z: f32) -> Draw {
    Draw {
        vertex: VERTEX,
        fragment: DEPTH,
        z,
        area,
        tests: Tests::DepthTested,
        reference: 0,
    }
}

const ROWS: [Row; 5] = [
    Row {
        case: "attached-depth-read",
        draws: &[read(WHOLE, 0.5)],
    },
    Row {
        case: "attached-stencil-read",
        draws: &[Draw {
            vertex: VERTEX,
            fragment: STENCIL,
            z: 0.5,
            area: WHOLE,
            tests: Tests::StencilTested,
            reference: MARKED,
        }],
    },
    Row {
        case: "attached-depth-read-by-a-vertex-function",
        draws: &[Draw {
            vertex: DEPTH_VERTEX,
            fragment: FLAT,
            z: 0.5,
            area: WHOLE,
            tests: Tests::DepthTested,
            reference: 0,
        }],
    },
    Row {
        case: "attached-depth-read-beside-stencil-writes",
        draws: &[Draw {
            vertex: VERTEX,
            fragment: DEPTH,
            z: 0.5,
            area: ACROSS,
            tests: Tests::StencilReplaced,
            reference: REPLACED,
        }],
    },
    Row {
        case: "attached-depth-read-around-a-depth-write",
        draws: &[
            read(FIRST, 0.0),
            Draw {
                vertex: VERTEX,
                fragment: SOLID,
                z: BETWEEN,
                area: SECOND,
                tests: Tests::DepthWritten,
                reference: 0,
            },
            read(THIRD, 0.0),
        ],
    },
];

/// Every pair of functions a draw takes.
const PIPELINES: [(&str, &str); 4] = [
    (VERTEX, SOLID),
    (VERTEX, DEPTH),
    (VERTEX, STENCIL),
    (DEPTH_VERTEX, FLAT),
];

fn combined_target() -> TargetSpec {
    TargetSpec::read(COMBINED, [SIDE; 2]).viewed()
}

fn color_target() -> TargetSpec {
    TargetSpec::plain(COLOR, [SIDE; 2])
}

/// The view a stencil read takes: `X32_Stencil8` of the whole attachment.
fn stencil_view() -> ViewRequest {
    let shape = ParentShape::texture_2d(COMBINED, 1);
    ViewRequest::whole(ViewCall::PixelFormat, &shape, PixelFormat::X32Stencil8)
}

fn colors() -> [Option<ColorState>; 1] {
    [Some(ColorState::new(COLOR))]
}

fn pipeline_spec<'a>(
    (vertex, fragment): (&'a str, &'a str),
    states: &'a [Option<ColorState>],
) -> RenderPipelineSpec<'a> {
    RenderPipelineSpec::new(vertex, fragment, states).depth_stencil(Some(COMBINED), Some(COMBINED))
}

/// What a row's passes name.
#[derive(Clone)]
struct Handles {
    color: Handle,
    combined: Handle,
    stencil: Handle,
    pipelines: Vec<Handle>,
    states: Vec<Handle>,
}

impl Handles {
    /// Every handle zeroed: what a fingerprint is taken over.
    fn fingerprint() -> Self {
        let zero = Handle(0);
        Self {
            color: zero,
            combined: zero,
            stencil: zero,
            pipelines: vec![zero; PIPELINES.len()],
            states: vec![zero; TESTS.len()],
        }
    }

    fn steps(&self, draws: &[Draw]) -> Vec<RenderStep> {
        let mut steps = Vec::new();
        for draw in draws {
            let functions = (draw.vertex, draw.fragment);
            let pipeline = (PIPELINES.iter().position(|p| *p == functions))
                .expect("the family makes every pair its draws take");
            let state = (TESTS.iter().position(|t| *t == draw.tests))
                .expect("the family makes every state its draws take");
            steps.push(RenderStep::Pipeline(self.pipelines[pipeline]));
            steps.push(RenderStep::DepthStencilState(self.states[state]));
            steps.push(RenderStep::StencilReference(draw.reference));
            steps.push(RenderStep::VertexBytes {
                bytes: draw.z.to_le_bytes().to_vec(),
                index: 0,
            });
            match functions {
                (_, DEPTH) => steps.push(RenderStep::FragmentTexture {
                    texture: self.combined,
                    index: 0,
                }),
                (_, STENCIL) => steps.push(RenderStep::FragmentTexture {
                    texture: self.stencil,
                    index: 0,
                }),
                (DEPTH_VERTEX, _) => {
                    steps.push(RenderStep::VertexBytes {
                        bytes: AT.iter().flat_map(|at| at.to_le_bytes()).collect(),
                        index: 1,
                    });
                    steps.push(RenderStep::VertexTexture {
                        texture: self.combined,
                        index: 0,
                    });
                }
                _ => {}
            }
            steps.push(RenderStep::Scissor(draw.area));
            steps.push(RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            });
        }
        steps
    }

    /// The earlier pass, and the row's.
    fn passes(&self, row: &Row) -> [RenderPass; 2] {
        let color = || vec![PassColor::cleared(self.color, [0.0; 4])];
        let depth = PassDepth::cleared(self.combined, FAR);
        let stencil = PassStencil::cleared(self.combined, CLEARED);
        let prior = RenderPass::clearing(color())
            .with_depth(depth)
            .with_stencil(stencil)
            .drawing(self.steps(&[PRIOR]));
        let depth = PassDepth {
            load: LoadAction::Load,
            ..depth
        };
        let stencil = PassStencil {
            load: LoadAction::Load,
            ..stencil
        };
        let read = RenderPass::clearing(color())
            .with_depth(depth)
            .with_stencil(stencil)
            .drawing(self.steps(row.draws));
        [prior, read]
    }
}

/// A read of a target after the passes: its site's name, plane, bytes a texel and layout.
struct Read {
    name: &'static str,
    plane: Plane,
    texel: u32,
    layout: ByteLayout,
}

fn reads() -> [Read; 3] {
    let layout = |aspect, element, texel: u32, each: u32| ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element,
        row_offset: 0,
        row_elements: SIDE * each,
        row_pitch: SIDE * texel,
        rows: SIDE,
        image_pitch: SIDE * SIDE * texel,
        images: 1,
        gaps: Gaps::Compared,
    };
    [
        Read {
            name: "color",
            plane: Plane::Whole,
            texel: COLOR_TEXEL,
            layout: layout(Aspect::Color, Element::F32, COLOR_TEXEL, 4),
        },
        Read {
            name: "depth",
            plane: Plane::Depth,
            texel: 4,
            layout: layout(Aspect::Depth, Element::F32, 4, 1),
        },
        Read {
            name: "stencil",
            plane: Plane::Stencil,
            texel: 1,
            layout: layout(Aspect::Stencil, Element::U8, 1, 1),
        },
    ]
}

/// The module's cases, one a row.
pub fn all() -> Vec<Box<dyn Case>> {
    (ROWS.into_iter())
        .map(|row| Box::new(AttachedRead(row)) as Box<dyn Case>)
        .collect()
}

/// One row.
struct AttachedRead(Row);

impl Case for AttachedRead {
    fn name(&self) -> &'static str {
        self.0.case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn record_runs(&self) -> u32 {
        RUNS
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let held = Fixture::new(FIXTURE);
        let entry: Vec<&str> = (self.0.draws.iter())
            .flat_map(|draw| [draw.vertex, draw.fragment])
            .collect();
        [RUNTIME_TEXT, METAL_TEXT]
            .into_iter()
            .map(|extension| {
                Ok(ShaderRef {
                    fixture: format!("{FIXTURE}{extension}"),
                    entry: entry.join("+"),
                    source_sha256: crate::sha256_hex(held.text(extension)?.as_bytes()),
                })
            })
            .collect()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let held = Fixture::new(FIXTURE);
        let states = colors();
        let mut inputs = vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(held.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(held.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("target:color", &color_target().words()),
            Input::bytes("target:combined", &combined_target().words()),
            Input::bytes("draws", format!("{:?}", self.0.draws).as_bytes()),
        ];
        for functions in PIPELINES {
            inputs.push(Input::bytes(
                format!("render-pipeline:{}+{}", functions.0, functions.1),
                &pipeline_spec(functions, &states).words(),
            ));
        }
        let passes = Handles::fingerprint().passes(&self.0);
        for (name, pass) in ["pass:prior", "pass:read"].into_iter().zip(passes) {
            inputs.push(Input::bytes(name, &pass.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let color_states = colors();
        let mut pipelines = Vec::new();
        for functions in PIPELINES {
            pipelines.push(made(
                sites,
                &format!("render-pipeline:{}+{}", functions.0, functions.1),
                side.render_pipeline(library, &pipeline_spec(functions, &color_states)),
            )?);
        }
        let mut states = Vec::new();
        for tests in TESTS {
            states.push(made(
                sites,
                &format!("state:{tests:?}"),
                side.depth_stencil_state(&tests.descriptor()),
            )?);
        }
        let color = made(sites, "target:color", side.target(&color_target()))?;
        let combined = made(sites, "target:combined", side.target(&combined_target()))?;
        let stencil = made(
            sites,
            "view:stencil",
            side.texture_view(combined, &stencil_view()),
        )?;
        let handles = Handles {
            color,
            combined,
            stencil,
            pipelines,
            states,
        };
        let mut work: Vec<RenderWork> =
            (handles.passes(&self.0).into_iter().map(RenderWork::Pass)).collect();
        let mut names = vec!["pass:prior".to_owned(), "pass:read".to_owned()];
        let mut buffers = Vec::new();
        for read in reads() {
            let into = made(
                sites,
                &format!("buffer:{}", read.name),
                side.zeroed_buffer((SIDE * SIDE * read.texel) as usize),
            )?;
            work.push(RenderWork::ReadTexture {
                texture: if read.name == "color" {
                    color
                } else {
                    combined
                },
                into,
                offset: 0,
                row_pitch: SIDE * read.texel,
                size: [SIDE; 2],
                at: ReadAt::BASE,
                plane: read.plane,
            });
            names.push(format!("read:{}", read.name));
            buffers.push((read, into));
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let mut pieces = Node::branch("pieces", Vec::new());
        let refused = |at: usize| outcome.refused.get(at).and_then(Option::as_ref);
        for (at, what) in names.iter().enumerate() {
            pieces = pieces.with(Node::leaf(
                what.clone(),
                Observed::value(match refused(at) {
                    Some(failure) => failure.recorded(),
                    None => Value::ok(Value::Absent),
                }),
            ));
        }
        sites.push(pieces);
        if let Some((what, failure)) =
            (names.iter().enumerate()).find_map(|(at, what)| refused(at).map(|f| (what, f)))
        {
            return Err(Abort {
                at: format!("pieces/{what}"),
                failure: failure.clone(),
            });
        }
        let mut texels = Node::branch("texels", Vec::new());
        for (read, buffer) in buffers {
            let bytes = call(
                sites,
                &format!("read-back/{}", read.name),
                side.read_buffer(buffer, 0, (SIDE * SIDE * read.texel) as usize),
                |_| Value::Absent,
            )?;
            texels = texels.with(Node::leaf(read.name, Observed::bytes(bytes, read.layout)));
        }
        sites.push(texels);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No draw of a row reads a texel a draw of its own pass writes, which Metal leaves open: the
    /// draws that write an aspect and those that read it share no pixel.
    #[test]
    fn no_draw_reads_what_its_pass_wrote() {
        let overlap = |a: ScissorBox, b: ScissorBox| {
            a.x < b.x + b.width
                && b.x < a.x + a.width
                && a.y < b.y + b.height
                && b.y < a.y + a.height
        };
        for row in &ROWS {
            for write in row.draws.iter().filter(|d| d.tests == Tests::DepthWritten) {
                for read in row.draws.iter().filter(|d| d.fragment != SOLID) {
                    assert!(!overlap(write.area, read.area), "{}", row.case);
                }
            }
            for read in row.draws.iter().filter(|d| d.fragment == STENCIL) {
                assert_eq!(read.tests, Tests::StencilTested, "{}", row.case);
            }
        }
    }
}

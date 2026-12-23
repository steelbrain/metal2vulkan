//! `mesh-lines`: which pixels the lines of a mesh function of `topology::line` draw, beside the
//! same lines from a vertex function.
//!
//! The owned fixture `mesh_lines`: `mesh_lines_vertex`'s eight vertices drawn as four lines
//! (`MTLPrimitiveTypeLine`), and `mesh_lines_mesh`'s one threadgroup of four line primitives, each
//! in a pass of its own over a 16 by 16 `RGBA32Uint` target cleared to zero. Both read the ends
//! from buffer 0, and `mesh_lines_fragment` writes each line's number, from 1. A line rule shows in
//! them by its ends, none at a pixel's centre, and by the pixels a boundary parts:
//!
//! | line | from | to | what it shows |
//! |---|---|---|---|
//! | 1 | (1.75, 1.5) | (5.75, 1.5) | columns 1 to 4 where a line draws the pixels whose diamond it exits, 2 to 5 where a rectangle covers centres |
//! | 2 | (1.25, 4) | (9.25, 4) | the row a line between two rows draws |
//! | 3 | (12.5, 2.75) | (12.5, 8.75) | rows 2 to 7, or 3 to 8, as line 1 |
//! | 4 | (2.25, 8.25) | (10.75, 13.5) | a slope |
//!
//! Apple's headers do not say how a line is rasterized, for either kind of function.
//!
//! Nothing here can fault a GPU: two passes of one draw, four lines inside a small target, no loop
//! in the fixture.

use crate::case::{
    call, made, Abort, Case, Input, MeshFunctions, MeshStep, MetalSource, Side, TARGET_TEXEL,
};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

use super::extended_range_targets::{fixture, fixture_inputs, not_read, program, shader_refs};

/// The owned fixture.
const FIXTURE: &str = "mesh_lines";
const VERTEX: &str = "mesh_lines_vertex";
const MESH: &str = "mesh_lines_mesh";
const FRAGMENT: &str = "mesh_lines_fragment";

/// Each target's side in texels.
const SIDE: u32 = 16;

/// The lines' ends, two a line, in pixels from the target's top-left corner.
const ENDS: [[f32; 2]; 8] = [
    [1.75, 1.5],
    [5.75, 1.5],
    [1.25, 4.0],
    [9.25, 4.0],
    [12.5, 2.75],
    [12.5, 8.75],
    [2.25, 8.25],
    [10.75, 13.5],
];

/// Buffer 0: [`ENDS`] in clip space, each exact in `f32`.
fn ends() -> Vec<u8> {
    let half = SIDE as f32 / 2.0;
    (ENDS.iter())
        .flat_map(|[x, y]| [x / half - 1.0, 1.0 - y / half])
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// A target's whole level.
fn layout() -> ByteLayout {
    let pitch = SIDE * TARGET_TEXEL;
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element: Element::U32,
        row_offset: 0,
        row_elements: pitch / 4,
        row_pitch: pitch,
        rows: SIDE,
        image_pitch: pitch * SIDE,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The case.
pub struct MeshLines;

impl Case for MeshLines {
    fn name(&self) -> &'static str {
        "mesh-lines"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FIXTURE, &[VERTEX, MESH, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("lines", FIXTURE)?;
        inputs.push(Input::bytes("buffer:0", &ends()));
        inputs.push(Input::bytes(
            "render-targets",
            format!("RGBA32Uint {SIDE}x{SIDE} cleared to zero").as_bytes(),
        ));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = (fixture(FIXTURE, VERTEX).loaded()).map_err(|why| not_read("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let buffer = made(sites, "buffer/0", side.buffer(&ends()))?;

        let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
        let drawn = made(
            sites,
            "pipeline/vertex",
            side.render_pipeline(library, &RenderPipelineSpec::new(VERTEX, FRAGMENT, &colors)),
        )?;
        let by_vertex = made(sites, "target/vertex", side.render_target(SIDE, SIDE))?;
        let work = [RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(by_vertex, [0.0; 4])]).drawing(vec![
                RenderStep::Pipeline(drawn),
                RenderStep::vertex_buffer(buffer, 0),
                RenderStep::Draw {
                    primitive: PrimitiveType::Line,
                    first: 0,
                    count: ENDS.len() as u32,
                    instances: 1,
                },
            ]),
        )];
        let outcome = call(sites, "render", side.render(&work), |_| Value::Absent)?;
        program(sites, "program/vertex", &outcome, &work);

        let functions = MeshFunctions {
            object: None,
            mesh: MESH,
            fragment: FRAGMENT,
            attachments: 1,
            depth: false,
        };
        let meshed = made(
            sites,
            "pipeline/mesh",
            side.mesh_pipeline(library, &functions),
        )?;
        let by_mesh = made(sites, "target/mesh", side.render_target(SIDE, SIDE))?;
        let steps = [
            MeshStep::Pipeline(meshed),
            MeshStep::MeshBuffer {
                buffer,
                offset: 0,
                index: 0,
            },
            MeshStep::DrawThreadgroups {
                groups: [1; 3],
                object: [1; 3],
                mesh: [ENDS.len() as u32, 1, 1],
            },
        ];
        let outcome = call(
            sites,
            "mesh-pass",
            side.mesh_pass(&[by_mesh], None, &steps),
            |outcome| outcome.status.clone(),
        )?;
        let mut calls = Node::branch("program/mesh", Vec::new());
        for (step, refused) in steps.iter().zip(&outcome.refused) {
            calls = calls.with(Node::leaf(
                step.call(),
                Observed::value(match refused {
                    Some(failure) => failure.recorded(),
                    None => Value::ok(Value::Absent),
                }),
            ));
        }
        sites.push(calls);

        let mut texels = Node::branch("texels", Vec::new());
        for (name, target) in [("vertex", by_vertex), ("mesh", by_mesh)] {
            let bytes = call(
                sites,
                &format!("read-back/{name}"),
                side.read_texture(target, [SIDE, SIDE], SIDE * TARGET_TEXEL),
                |_| Value::Absent,
            )?;
            texels = texels.with(Node::leaf(name, Observed::bytes(bytes, layout())));
        }
        sites.push(texels);
        Ok(())
    }
}

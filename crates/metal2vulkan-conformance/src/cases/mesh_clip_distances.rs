//! `mesh-clip-distances`: what a mesh function's `[[clip_distance]]` array cuts away.
//!
//! The owned fixture `mesh_clip_distances` emits one triangle over the whole target with two clip
//! distances a vertex, its clip-space x and y each plus a number the row gives. So the first keeps
//! the pixels right of a line and the second those above one, and each line lies between two pixels.
//! A row holds the pixels its fragment function wrote.
//!
//! Nothing here can fault a GPU: a pass a row, one triangle each, no loop in the fixture.

use crate::case::{
    call, made, Abort, Case, Input, MeshFunctions, MeshStep, MetalSource, Side, TARGET_TEXEL,
};
use crate::recording::ShaderRef;
use crate::render::{Plane, ReadAt, RenderWork};
use crate::transcript::{Negative, Node, Observed, Sites, Value};

use super::extended_range_targets::{fixture, fixture_inputs, not_read, shader_refs};
use super::mesh_draws::answers;

/// The owned fixture.
const FIXTURE: &str = "mesh_clip_distances";
const FRAGMENT: &str = "mesh_clip_distances_fragment";

/// The target's side in texels, and the bytes a row of it takes in the read-back.
const SIDE: u32 = 16;
const PITCH: u32 = SIDE * TARGET_TEXEL;

/// Each row's name and what it adds to a vertex's x and y, as buffer 0 holds them: at 4 the distance
/// is above 0 all over the target, at -4 nowhere.
const ROWS: [(&str, [f32; 2]); 6] = [
    ("whole", [4.0, 4.0]),
    ("right", [0.0, 4.0]),
    ("upper", [4.0, 0.0]),
    ("upper-right", [0.0, 0.0]),
    ("right-quarter", [-0.5, 4.0]),
    ("nothing", [4.0, -4.0]),
];

/// The bytes of `row`.
fn bytes(row: [f32; 2]) -> Vec<u8> {
    row.iter().flat_map(|lane| lane.to_le_bytes()).collect()
}

/// The pixels of `texels` the fragment function wrote.
fn coverage(texels: &[u8]) -> Value {
    let covered: Vec<String> = (texels.chunks(TARGET_TEXEL as usize).enumerate())
        .filter(|(_, texel)| texel.iter().any(|&byte| byte != 0))
        .map(|(at, _)| format!("{},{}", at as u32 % SIDE, at as u32 / SIDE))
        .collect();
    match covered.is_empty() {
        true => Value::Nothing(Negative::DrewNothing),
        false => Value::set(covered),
    }
}

/// The case.
pub struct MeshClipDistances;

impl Case for MeshClipDistances {
    fn name(&self) -> &'static str {
        "mesh-clip-distances"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FIXTURE, &[FIXTURE, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("mesh", FIXTURE)?;
        let rows: Vec<u8> = (ROWS.iter())
            .flat_map(|(name, row)| [name.as_bytes(), &bytes(*row)].concat())
            .collect();
        inputs.push(Input::bytes("rows", &rows));
        inputs.push(Input::bytes(
            "render-target",
            format!("RGBA32Uint {SIDE}x{SIDE} cleared to zero").as_bytes(),
        ));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded =
            (fixture(FIXTURE, FRAGMENT).loaded()).map_err(|why| not_read("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let color = made(sites, "target", side.render_target(SIDE, SIDE))?;
        let length = (PITCH * SIDE) as usize;
        let read_back = made(sites, "buffer/read-back", side.zeroed_buffer(length))?;
        let functions = MeshFunctions {
            object: None,
            mesh: FIXTURE,
            fragment: FRAGMENT,
            attachments: 1,
            depth: false,
            constants: None,
        };
        let pipeline = made(sites, "pipeline", side.mesh_pipeline(library, &functions))?;
        for (name, row) in ROWS {
            let steps = [
                MeshStep::Pipeline(pipeline),
                MeshStep::MeshBytes {
                    bytes: bytes(row),
                    index: 0,
                },
                MeshStep::DrawThreadgroups {
                    groups: [1; 3],
                    object: [1; 3],
                    mesh: [3, 1, 1],
                },
            ];
            let outcome = call(
                sites,
                &format!("pass/{name}"),
                side.mesh_pass(&[color], None, &steps),
                |outcome| outcome.status.clone(),
            )?;
            sites.push(answers(&format!("program/{name}"), &steps, &outcome));
            let work = [RenderWork::ReadTexture {
                texture: color,
                into: read_back,
                offset: 0,
                row_pitch: PITCH,
                size: [SIDE; 2],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            }];
            call(
                sites,
                &format!("copy/{name}"),
                side.render(&work),
                |outcome| outcome.status.clone(),
            )?;
            let held = call(
                sites,
                &format!("read-back/{name}"),
                side.read_buffer(read_back, 0, length),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(
                format!("coverage/{name}"),
                Observed::value(coverage(&held)),
            ));
        }
        Ok(())
    }
}

//! `mesh-ids-and-indices`: the `[[primitive_id]]` a mesh function gives each primitive, and indices
//! written four at a time.
//!
//! The owned fixture `mesh_ids_and_indices` emits four triangles, one in each quarter of the target,
//! whose twelve indices three threads write with `set_indices` and whose ids are 100, 107, 114 and
//! 121. The fragment function writes the id it reads. The case holds, a quarter, the ids there and
//! the pixels covered.
//!
//! Nothing here can fault a GPU: one pass, four triangles, no loop in the fixture.

use crate::case::{
    call, made, Abort, Case, Input, MeshFunctions, MeshStep, MetalSource, Side, TARGET_TEXEL,
};
use crate::recording::ShaderRef;
use crate::render::{Plane, ReadAt, RenderWork};
use crate::transcript::{Negative, Node, Observed, Sites, Value};

use super::extended_range_targets::{fixture, fixture_inputs, not_read, shader_refs};
use super::mesh_draws::answers;

/// The owned fixture.
const FIXTURE: &str = "mesh_ids_and_indices";
const FRAGMENT: &str = "mesh_ids_and_indices_fragment";

/// The target's side in texels, and the bytes a row of it takes in the read-back.
const SIDE: u32 = 16;
const PITCH: u32 = SIDE * TARGET_TEXEL;

/// The ids and the count of covered pixels in quarter `quarter` of `texels`, by rows of two.
fn quarter(texels: &[u8], quarter: u32) -> [Value; 2] {
    let half = SIDE / 2;
    let mut ids = Vec::new();
    for (at, texel) in texels.chunks(TARGET_TEXEL as usize).enumerate() {
        let (x, y) = (at as u32 % SIDE, at as u32 / SIDE);
        let words = texel.as_chunks::<4>().0;
        if y / half * 2 + x / half == quarter && u32::from_le_bytes(words[1]) != 0 {
            ids.push(u32::from_le_bytes(words[0]).to_string());
        }
    }
    let covered = Value::Uint(ids.len() as u64);
    match ids.is_empty() {
        true => [Value::Nothing(Negative::DrewNothing), covered],
        false => [Value::set(ids), covered],
    }
}

/// The case.
pub struct MeshIdsAndIndices;

impl Case for MeshIdsAndIndices {
    fn name(&self) -> &'static str {
        "mesh-ids-and-indices"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FIXTURE, &[FIXTURE, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("mesh", FIXTURE)?;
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
        let steps = [
            MeshStep::Pipeline(pipeline),
            MeshStep::DrawThreadgroups {
                groups: [1; 3],
                object: [1; 3],
                mesh: [12, 1, 1],
            },
        ];
        let outcome = call(
            sites,
            "pass",
            side.mesh_pass(&[color], None, &steps),
            |outcome| outcome.status.clone(),
        )?;
        sites.push(answers("program", &steps, &outcome));
        let work = [RenderWork::ReadTexture {
            texture: color,
            into: read_back,
            offset: 0,
            row_pitch: PITCH,
            size: [SIDE; 2],
            plane: Plane::Whole,
            at: ReadAt::BASE,
        }];
        call(sites, "copy", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let held = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, length),
            |_| Value::Absent,
        )?;
        for at in 0..4 {
            let [ids, covered] = quarter(&held, at);
            sites.push(
                Node::branch(format!("triangle-{at}"), Vec::new())
                    .with(Node::leaf("id", Observed::value(ids)))
                    .with(Node::leaf("covered", Observed::value(covered))),
            );
        }
        Ok(())
    }
}

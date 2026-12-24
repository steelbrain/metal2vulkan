//! `mesh-narrower-inputs`: a fragment function that declares fewer components of an input than its
//! mesh function writes.
//!
//! Behind a vertex function Metal refuses to link such a pair (`unmatched-varyings`); behind a mesh
//! function it links, and the input is the first of the output's components. The owned fixture
//! `mesh_narrower_inputs` reads three such inputs: flat and interpolated vertex data, and primitive
//! data (the interpolated one rounded). The case holds the numbers read, a lane a site.
//!
//! Nothing here can fault a GPU: one pass, one triangle, no loop in the fixture.

use crate::allowance::Allowance;
use crate::case::{
    call, made, Abort, Case, Input, MeshFunctions, MeshStep, MetalSource, Side, TARGET_TEXEL,
};
use crate::degradation::Degradation;
use crate::recording::ShaderRef;
use crate::render::{Plane, ReadAt, RenderWork};
use crate::transcript::{Negative, Node, Observed, Sites, Value};

use super::extended_range_targets::{fixture, fixture_inputs, not_read, shader_refs};
use super::mesh_draws::answers;

/// The owned fixture.
const FIXTURE: &str = "mesh_narrower_inputs";
const FRAGMENT: &str = "mesh_narrower_inputs_fragment";

/// The target's side in texels, and the bytes a row of it takes in the read-back.
const SIDE: u32 = 16;
const PITCH: u32 = SIDE * TARGET_TEXEL;

/// What the fragment function's four lanes hold: two of the vertex data's flat input, its
/// interpolated input, and the primitive data's.
const LANES: [&str; 4] = ["flat-x-and-y", "flat-z", "interpolated", "primitive"];

/// The numbers lane `lane` of the covered pixels of `texels` holds.
fn numbers(texels: &[u8], lane: usize) -> Value {
    let held: Vec<String> = (texels.chunks(TARGET_TEXEL as usize))
        .map(|texel| texel.as_chunks::<4>().0[lane])
        .filter(|&word| word != [0; 4])
        .map(|word| f32::from_le_bytes(word).to_string())
        .collect();
    match held.is_empty() {
        true => Value::Nothing(Negative::DrewNothing),
        false => Value::set(held),
    }
}

/// The case.
pub struct MeshNarrowerInputs;

impl Case for MeshNarrowerInputs {
    fn name(&self) -> &'static str {
        "mesh-narrower-inputs"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every coverage and value still compares exactly.
        vec![crate::replay::notice_allowance(
            Degradation::DeviceInterpolation.code(),
        )]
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
                mesh: [3, 1, 1],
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
        for (lane, name) in LANES.iter().enumerate() {
            let numbers = numbers(&held, lane);
            sites.push(Node::leaf(*name, Observed::value(numbers)));
        }
        Ok(())
    }
}

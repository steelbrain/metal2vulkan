//! What SIMD-group and quad-group functions answer in an object and a mesh function.
//!
//! The owned fixture `shader_programs/mesh_groups` has an object function whose every thread writes
//! eight words of its groups' answers (a sum, a prefix sum, a maximum, a ballot, a shuffle, and
//! three quad functions) and launches one mesh threadgroup, whose threads write the same of their
//! own groups. Metal's SIMD groups are 32 threads in both stages. The rows are threadgroups of one
//! SIMD group, of two, and of one and a part, where the last SIMD group holds 16 and 8 threads.
//!
//! Nothing here can fault a GPU: one draw a row of at most 64 threads a threadgroup, one buffer of
//! 12 KiB, no loop, and a mesh of no primitives.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Input, MeshFunctions, MeshStep, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};

use super::mesh_draws::answers;

/// The owned fixture, by its fragment function, which no pixel runs.
const FIXTURE: Fixture = Fixture {
    name: "shader_programs/mesh_groups",
    entry: "mg_fragment",
};

const OBJECT: &str = "mg_object";
const MESH: &str = "mg_mesh";

/// The object threadgroups of a row.
const GROUPS: u32 = 2;

/// The words the buffer holds: 1,024 an object threadgroup, then the mesh threadgroup's.
const WORDS: usize = 3 * 1024;

/// The threads of a row's object threadgroups and of its mesh threadgroup.
const ROWS: [(&str, [u32; 2]); 3] = [
    ("one-group", [32, 32]),
    ("two-groups", [64, 64]),
    ("a-group-and-a-part", [48, 40]),
];

/// The case.
pub struct MeshSimdGroups;

impl Case for MeshSimdGroups {
    fn name(&self) -> &'static str {
        "mesh-simd-groups"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        Vec::new()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[OBJECT, MESH, FIXTURE.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes("words", &(WORDS as u64).to_le_bytes()));
        for (name, threads) in ROWS {
            let words = [GROUPS, threads[0], threads[1]].map(u32::to_le_bytes);
            inputs.push(Input::bytes(format!("row:{name}"), &words.concat()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let functions = MeshFunctions {
            object: Some(OBJECT),
            mesh: MESH,
            fragment: FIXTURE.entry,
            attachments: 1,
            depth: false,
            constants: None,
        };
        let pipeline = made(sites, "pipeline", side.mesh_pipeline(library, &functions))?;
        let target = made(sites, "target", side.render_target(4, 4))?;
        for (name, [object, mesh]) in ROWS {
            let out = made(
                sites,
                &format!("{name}/buffer"),
                side.zeroed_buffer(4 * WORDS),
            )?;
            let steps = [
                MeshStep::Pipeline(pipeline),
                MeshStep::ObjectBuffer {
                    buffer: out,
                    offset: 0,
                    index: 0,
                },
                MeshStep::MeshBuffer {
                    buffer: out,
                    offset: 0,
                    index: 0,
                },
                MeshStep::DrawThreadgroups {
                    groups: [GROUPS, 1, 1],
                    object: [object, 1, 1],
                    mesh: [mesh, 1, 1],
                },
            ];
            let outcome = call(
                sites,
                &format!("{name}/pass"),
                side.mesh_pass(&[target], None, &steps),
                |outcome| outcome.status.clone(),
            )?;
            sites.push(answers(&format!("{name}/program"), &steps, &outcome));
            let words = call(
                sites,
                &format!("{name}/read-back"),
                side.read_buffer(out, 0, 4 * WORDS),
                |_| Value::Absent,
            )?;
            let layout = ByteLayout::buffer(0, words.len() as u64, Element::U32);
            sites.push(Node::leaf(
                format!("{name}/words"),
                Observed::bytes(words, layout),
            ));
        }
        Ok(())
    }
}

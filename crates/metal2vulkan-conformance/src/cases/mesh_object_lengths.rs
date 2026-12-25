//! What an object function finds in the threadgroup memory its render encoder gives it.
//!
//! The owned fixture `mesh_object_lengths` has an object function with two threadgroup memory
//! arguments and a threadgroup variable. Its threads fill the words a draw says each argument
//! holds, add up each other's behind a barrier, and write a record of the sums and of each
//! argument's last word; one mesh threadgroup an object threadgroup then fills a pixel with it. An
//! argument shorter than the encoder said, or two that share memory, changes a sum.
//!
//! One pass, one encoder: draws that change one length, the other and both, a length set again to
//! what it was, a second pipeline state of the same functions set between two draws, which leaves
//! the lengths as they are, and an indirect draw.
//!
//! Nothing here can fault a GPU: 16 threads an object threadgroup, loops bounded by the words the
//! lengths hold, at most 4096, and no access past either.

use crate::allowance::Allowance;
use crate::case::{
    call, made, Abort, Case, Input, MeshFunctions, MeshStep, MetalSource, Side, TARGET_TEXEL,
};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};

use super::mesh_draws::answers;

/// The owned fixture, by its fragment function.
const FIXTURE: Fixture = Fixture {
    name: "mesh_object_lengths",
    entry: "mol_fragment",
};

const OBJECT: &str = "mol_object";
const MESH: &str = "mol_mesh";

/// The pass's side in texels: a row a draw, a column an object threadgroup.
const SIDE: u32 = 8;

/// The object threadgroups of a direct draw, and the records of a row.
const GROUPS: u32 = 4;

/// The object threadgroups the indirect draw's arguments ask for.
const INDIRECT_GROUPS: u32 = 3;

/// One draw of the pass.
struct Draw {
    /// The lengths the encoder sets before it, by argument: none where it keeps the last.
    lengths: [Option<u32>; 2],
    /// The words the object function uses of each argument.
    words: [u32; 2],
    /// Whether the second pipeline state is set before it.
    other_state: bool,
    indirect: bool,
}

const fn draw(lengths: [Option<u32>; 2], words: [u32; 2]) -> Draw {
    Draw {
        lengths,
        words,
        other_state: false,
        indirect: false,
    }
}

const DRAWS: [Draw; 7] = [
    draw([Some(256), Some(64)], [64, 16]),
    // One length alone changes, each in turn.
    draw([Some(2048), None], [512, 16]),
    draw([None, Some(1040)], [512, 260]),
    // Both, the first back at what it was.
    draw([Some(256), Some(16)], [64, 4]),
    // Another state of the same functions: the encoder keeps the lengths.
    Draw {
        other_state: true,
        ..draw([None, None], [64, 4])
    },
    Draw {
        indirect: true,
        ..draw([Some(80), Some(8192)], [20, 2048])
    },
    draw([Some(16384), Some(8192)], [4096, 2048]),
];

/// The bytes of the records: `GROUPS` of four words a draw.
const RECORD_BYTES: usize = DRAWS.len() * GROUPS as usize * 16;

/// The case.
pub struct MeshObjectLengths;

impl Case for MeshObjectLengths {
    fn name(&self) -> &'static str {
        "mesh-object-threadgroup-memory"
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
        let mut words = vec![SIDE, GROUPS, INDIRECT_GROUPS];
        for draw in &DRAWS {
            words.extend(draw.lengths.map(|length| length.unwrap_or(u32::MAX)));
            words.extend(draw.words);
            words.extend([draw.other_state, draw.indirect].map(u32::from));
        }
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        inputs.push(Input::bytes("draws", &bytes));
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
        let other = made(
            sites,
            "other-pipeline",
            side.mesh_pipeline(library, &functions),
        )?;
        let target = made(sites, "target", side.render_target(SIDE, SIDE))?;
        let out = made(sites, "records", side.zeroed_buffer(RECORD_BYTES))?;
        let counts: Vec<u8> = [0, INDIRECT_GROUPS, 1, 1]
            .iter()
            .flat_map(|word: &u32| word.to_le_bytes())
            .collect();
        let arguments = made(sites, "arguments", side.buffer(&counts))?;
        let mut steps = vec![
            MeshStep::Pipeline(pipeline),
            MeshStep::ObjectBuffer {
                buffer: out,
                offset: 0,
                index: 1,
            },
        ];
        for (at, draw) in (0..).zip(&DRAWS) {
            if draw.other_state {
                steps.push(MeshStep::Pipeline(other));
            }
            for (index, length) in (0..).zip(draw.lengths) {
                if let Some(length) = length {
                    steps.push(MeshStep::ObjectThreadgroupMemoryLength { length, index });
                }
            }
            let [first, second] = draw.words;
            let words = [first, second, at * GROUPS, at];
            steps.push(MeshStep::ObjectBytes {
                bytes: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
                index: 0,
            });
            let (object, mesh) = ([16, 1, 1], [1, 1, 1]);
            steps.push(match draw.indirect {
                true => MeshStep::DrawIndirect {
                    buffer: arguments,
                    offset: 4,
                    object,
                    mesh,
                },
                false => MeshStep::DrawThreadgroups {
                    groups: [GROUPS, 1, 1],
                    object,
                    mesh,
                },
            });
        }
        let outcome = call(
            sites,
            "pass",
            side.mesh_pass(&[target], None, &steps),
            |outcome| outcome.status.clone(),
        )?;
        sites.push(answers("program", &steps, &outcome));
        let records = call(
            sites,
            "records-read",
            side.read_buffer(out, 0, RECORD_BYTES),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf(
            "records-words",
            Observed::bytes(
                records,
                ByteLayout::buffer(0, RECORD_BYTES as u64, Element::U32),
            ),
        ));
        let texels = call(
            sites,
            "target-read",
            side.read_texture(target, [SIDE, SIDE], SIDE * TARGET_TEXEL),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf(
            "target-words",
            Observed::bytes(
                texels,
                ByteLayout::image(
                    Aspect::Color,
                    [SIDE, SIDE],
                    Element::U32,
                    SIDE * TARGET_TEXEL / 4,
                    SIDE * TARGET_TEXEL,
                    Gaps::Compared,
                ),
            ),
        ));
        Ok(())
    }
}

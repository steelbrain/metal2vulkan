//! `mesh-members-under-a-function-constant`: vertex and primitive data members of a mesh function
//! that exist only where a function constant holds.
//!
//! The owned fixture `mesh_specialized_members` declares one such member of each kind beside
//! members that always exist, in the mesh function's outputs and in the fragment function's
//! inputs. A row makes both functions with the constant false or true, draws one triangle over the
//! target and holds the target whole: the fragment function writes the members it reads, and a
//! number of its own for each member the constant takes away.
//!
//! Every value is a flat unsigned integer, so every byte compares exactly. Nothing here can fault
//! a GPU: one pass of one mesh threadgroup a row, loop-free.

use crate::case::{
    call, made, Abort, Case, Input, MeshFunctions, MeshStep, MetalSource, Side, TARGET_TEXEL,
};
use crate::fixture::Fixture;
use crate::function_facts::ConstantValue;
use crate::recording::ShaderRef;
use crate::render::{Plane, ReadAt, RenderWork};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};

use super::mesh_draws::answers;

/// The fixture and its mesh function.
const FIXTURE: Fixture = Fixture {
    name: "mesh_specialized_members",
    entry: "mesh_specialized_members",
};
const FRAGMENT: &str = "mesh_specialized_members_fragment";

/// The rows: the site and function constant 0.
const ROWS: [(&str, bool); 2] = [("members-gone", false), ("members-present", true)];

/// The target's side in texels, and the bytes a row of it takes.
const SIDE: u32 = 4;
const PITCH: u32 = SIDE * TARGET_TEXEL;

/// The case.
pub struct MeshMembers;

impl Case for MeshMembers {
    fn name(&self) -> &'static str {
        "mesh-members-under-a-function-constant"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[FIXTURE.entry, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes(
            "render-target",
            format!("RGBA32Uint {SIDE}x{SIDE} cleared to zero").as_bytes(),
        ));
        for (name, on) in ROWS {
            inputs.push(Input::bytes(name, &ConstantValue::bool_at(0, on).words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let color = made(sites, "target", side.render_target(SIDE, SIDE))?;
        let length = (PITCH * SIDE) as usize;
        for (name, on) in ROWS {
            let at = |site: &str| format!("{name}/{site}");
            let read_back = made(sites, &at("read-back"), side.zeroed_buffer(length))?;
            let constants = [ConstantValue::bool_at(0, on)];
            let functions = MeshFunctions {
                object: None,
                mesh: FIXTURE.entry,
                fragment: FRAGMENT,
                attachments: 1,
                depth: false,
                constants: Some(&constants),
            };
            let pipeline = made(
                sites,
                &at("pipeline"),
                side.mesh_pipeline(library, &functions),
            )?;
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
                &at("pass"),
                side.mesh_pass(&[color], None, &steps),
                |outcome| outcome.status.clone(),
            )?;
            sites.push(answers(&at("program"), &steps, &outcome));
            let work = [RenderWork::ReadTexture {
                texture: color,
                into: read_back,
                offset: 0,
                row_pitch: PITCH,
                size: [SIDE; 2],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            }];
            call(sites, &at("copy"), side.render(&work), |outcome| {
                outcome.status.clone()
            })?;
            let texels = call(
                sites,
                &at("bytes"),
                side.read_buffer(read_back, 0, length),
                |_| Value::Absent,
            )?;
            let layout = ByteLayout::image(
                Aspect::Color,
                [SIDE; 2],
                Element::U32,
                SIDE * 4,
                PITCH,
                Gaps::Compared,
            );
            sites.push(Node::leaf(name, Observed::bytes(texels, layout)));
        }
        Ok(())
    }
}

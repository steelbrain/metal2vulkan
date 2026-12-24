//! `mesh-point-sizes`: what a mesh function's point of a size of 0, below 0, NaN, below 1 and from 1
//! up covers.
//!
//! The owned fixture `mesh_point_sizes` emits two points in one threadgroup: the first at the place
//! and of the size the row gives, the second 1 pixel wide at another place, which says whether the
//! first takes anything else with it. The places and sizes are `point-sizes`' (a vertex function's).
//! A row holds the pixels its fragment function wrote. Neither Metal's headers nor the shading
//! language say what a size that is not greater than 0 draws.
//!
//! Nothing here can fault a GPU: a pass a row, two points each, no loop in the fixture.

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
const FIXTURE: &str = "mesh_point_sizes";
const FRAGMENT: &str = "mesh_point_sizes_fragment";

/// The target's side in texels, and the bytes a row of it takes in the read-back.
const SIDE: u32 = 16;
const PITCH: u32 = SIDE * TARGET_TEXEL;

/// The first point's sizes.
const SIZES: [(&str, f32); 9] = [
    ("zero", 0.0),
    ("minus-zero", -0.0),
    ("minus-one", -1.0),
    ("nan", f32::NAN),
    ("least-normal", f32::MIN_POSITIVE),
    ("0.25", 0.25),
    ("0.5", 0.5),
    ("1", 1.0),
    ("2", 2.0),
];

/// The first point's places, in pixels.
const PLACES: [(&str, [f32; 2]); 2] = [("centre", [3.5, 3.5]), ("corner", [4.0, 4.0])];

/// Each row's name and the first point's place and size, as buffer 0 holds them.
fn rows() -> Vec<(String, [f32; 4])> {
    SIZES
        .iter()
        .flat_map(|&(size, value)| {
            PLACES.map(|(place, [x, y])| (format!("{size}/{place}"), [x, y, value, 0.0]))
        })
        .collect()
}

/// The bytes of `row`.
fn bytes(row: [f32; 4]) -> Vec<u8> {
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
pub struct MeshPointSizes;

impl Case for MeshPointSizes {
    fn name(&self) -> &'static str {
        "mesh-point-sizes"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every coverage and value still compares exactly.
        vec![crate::replay::notice_allowance(
            Degradation::DevicePointSize.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FIXTURE, &[FIXTURE, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("mesh", FIXTURE)?;
        let rows: Vec<u8> = (rows().into_iter())
            .flat_map(|(name, row)| [name.into_bytes(), bytes(row)].concat())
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
        for (name, row) in rows() {
            let steps = [
                MeshStep::Pipeline(pipeline),
                MeshStep::MeshBytes {
                    bytes: bytes(row),
                    index: 0,
                },
                MeshStep::DrawThreadgroups {
                    groups: [1; 3],
                    object: [1; 3],
                    mesh: [2, 1, 1],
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

//! Object, mesh and fragment functions drawn by lot, over payloads and outputs of every type.
//!
//! - `mesh-payloads-drawn-by-lot`: twenty-four pipelines. An object function fills a payload of numbers,
//!   vectors, packed vectors, matrices, arrays and structures, an element a thread, and changes some of it
//!   behind barriers. The mesh functions it launches add up what they read of the payload and hand sums of
//!   it to the fragment function, by outputs of drawn types of each vertex and each primitive. Every
//!   seventh pipeline draws its mesh function alone.
//!
//! `scripts/drawn-programs/mesh_payloads.py` draws them, and works each pixel out by a model of its own.
//!
//! # Why this family is safe
//!
//! Each draw has at most two threadgroups of an object function, which launch two of a mesh function each,
//! of four quads at most. Every loop has a bound written in its text and every index lies inside what it
//! names; an element of the payload has one writer between two barriers its whole threadgroup reaches.

use crate::case::Abort;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, MeshPipelineSpec, PassColor, RenderPass, RenderStep, RenderWork, StageFunction,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("mesh-payloads-drawn-by-lot", payloads)
        .announcing(&[Degradation::DeviceInterpolation])]
}

const FIXTURE: &str = "shader_programs/mesh_payloads";
const ROWS: u32 = 24;
/// The texels down a target.
const DOWN: u32 = 4;

/// How a pipeline is drawn: the script's `shape`.
struct Shape {
    launched: bool,
    /// The threadgroups of the draw, and those of a mesh function each launches.
    groups: u32,
    meshes: u32,
    /// The threads of each kind.
    objects: u32,
    threads: u32,
    quads: u32,
}

impl Shape {
    fn of(row: u32) -> Self {
        let launched = row % 7 != 6;
        Self {
            launched,
            groups: match launched {
                true => 1 + row % 2,
                false => 1,
            },
            meshes: 1 + row / 2 % 2,
            objects: [1, 2, 4, 7][(row % 4) as usize],
            threads: [1, 2, 4, 5][(row / 4 % 4) as usize],
            quads: [1, 2, 4][(row % 3) as usize],
        }
    }
}

fn payloads(b: &mut Bench<'_>) {
    for row in 0..ROWS {
        b.row(&format!("makes_{row}"), |b| drawn(b, row));
    }
}

fn drawn(b: &mut Bench<'_>, row: u32) -> Result<(), Abort> {
    let shape = Shape::of(row);
    let words = [ColorState::new(PixelFormat::RGBA32Uint)];
    let [object, mesh, fragment] =
        ["launches", "makes", "tells"].map(|function| format!("{function}_{row}"));
    let mut spec = MeshPipelineSpec::new(
        StageFunction::named(&mesh),
        StageFunction::named(&fragment),
        &words,
    );
    if shape.launched {
        spec = spec.launched_by(StageFunction::named(&object));
    }
    let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
    // What the functions read an index from: each place holds its own number.
    let buffer = b.words(&(0..32).collect::<Vec<u32>>())?;
    let size = [2 * shape.groups * shape.meshes * shape.quads, DOWN];
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, size))?;
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::MeshBuffer {
            buffer,
            offset: 0,
            index: 0,
        },
    ];
    let mesh = [shape.threads, 1, 1];
    if shape.launched {
        steps.push(RenderStep::ObjectBuffer {
            buffer,
            offset: 0,
            index: 0,
        });
        steps.push(RenderStep::DrawObjectThreadgroups {
            groups: [shape.groups, 1, 1],
            object: [shape.objects, 1, 1],
            mesh,
        });
    } else {
        steps.push(RenderStep::DrawMeshThreadgroups {
            groups: [shape.groups * shape.meshes, 1, 1],
            mesh,
        });
    }
    let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
    b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
    b.shows_texels("words", target, size, Element::U32, 4)
}

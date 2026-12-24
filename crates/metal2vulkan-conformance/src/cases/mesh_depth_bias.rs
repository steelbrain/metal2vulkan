//! `mesh-depth-bias`: which primitives of a mesh function a depth bias
//! (`setDepthBias:slopeScale:clamp:`) moves.
//!
//! The owned fixture `mesh_depth_bias` has a mesh function of each topology: a triangle over the
//! whole 16 by 16 target, two horizontal lines and four points, all at depth 0.5. Each is drawn in
//! two passes of its own over a `Depth32Float` attachment cleared to 1, the depth written whatever
//! it is: with no bias, and with a constant bias of -2^20, 1/16 toward the near plane at this
//! depth. A row says where the depths of the pixels its fragment function wrote lie: at the
//! primitive's own depth, nearer, farther or left at the clear value. How far a bias moves a depth
//! is the device's, and no row states it.
//!
//! Apple's headers do not say which primitives a bias moves. Vulkan has a device bias polygons and
//! lets it bias lines and points as well.
//!
//! Nothing here can fault a GPU: six passes of one small draw, no loop in the fixture.

use crate::allowance::Allowance;
use crate::case::{
    call, made, Abort, Case, Input, MeshFunctions, MeshStep, MetalSource, Side, TARGET_TEXEL,
};
use crate::degradation::Degradation;
use crate::recording::ShaderRef;
use crate::render::{DepthBiasValues, Plane, ReadAt, RenderWork, TargetSpec};
use crate::transcript::{Node, Observed, Sites, Value};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, PixelFormat};

use super::extended_range_targets::{fixture, fixture_inputs, not_read, shader_refs};
use super::mesh_draws::answers;

/// The owned fixture.
const FIXTURE: &str = "mesh_depth_bias";
const FRAGMENT: &str = "mesh_depth_bias_fragment";

/// Each mesh function, by the primitives it emits.
const MESHES: [(&str, &str); 3] = [
    ("triangle", "mesh_depth_bias_triangle"),
    ("line", "mesh_depth_bias_line"),
    ("point", "mesh_depth_bias_point"),
];

/// The threads of every mesh threadgroup, which each function's vertices fit.
const THREADS: u32 = 4;

/// The biases: a constant alone, as the primitives' depths have no slope.
const BIASES: [(&str, f32); 2] = [("no-bias", 0.0), ("nearer", -1_048_576.0)];

/// The primitives' depth.
const DEPTH: f32 = 0.5;

/// Each target's side in texels.
const SIDE: u32 = 16;

/// Bytes one row of the colour and of the depth target takes in the read-back.
const COLOR_PITCH: u32 = SIDE * TARGET_TEXEL;
const DEPTH_PITCH: u32 = 256;

/// Where the depths of the pixels `color` says the fragment function wrote lie.
fn depths(color: &[u8], depth: &[u8]) -> Value {
    let mut held = Vec::new();
    for (color, depth) in color
        .chunks(COLOR_PITCH as usize)
        .zip(depth.chunks(DEPTH_PITCH as usize))
    {
        for (color, depth) in color
            .chunks(TARGET_TEXEL as usize)
            .zip(depth.as_chunks::<4>().0)
        {
            if color.iter().any(|byte| *byte != 0) {
                let depth = f32::from_le_bytes(*depth);
                held.push(match depth {
                    _ if depth == DEPTH => "its own",
                    1.0 => "the clear value",
                    _ if depth < DEPTH => "nearer",
                    _ => "farther",
                });
            }
        }
    }
    Value::set(held)
}

/// The case.
pub struct MeshDepthBias;

impl Case for MeshDepthBias {
    fn name(&self) -> &'static str {
        "mesh-depth-bias"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every value still compares exactly.
        vec![crate::replay::notice_allowance(
            Degradation::DevicePointSize.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let [triangle, line, point] = MESHES.map(|(_, mesh)| mesh);
        shader_refs(FIXTURE, &[triangle, line, point, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("mesh", FIXTURE)?;
        let biases = BIASES.map(|(_, bias)| bias.to_bits().to_le_bytes());
        inputs.push(Input::bytes("biases", &biases.concat()));
        inputs.push(Input::bytes(
            "render-targets",
            format!("RGBA32Uint {SIDE}x{SIDE} cleared to zero, Depth32Float cleared to 1")
                .as_bytes(),
        ));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded =
            (fixture(FIXTURE, FRAGMENT).loaded()).map_err(|why| not_read("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let mut state = DepthStencilDescriptor::default();
        state.depth_compare_function = CompareFunction::Always;
        state.depth_write_enabled = true;
        let state = made(sites, "state", side.depth_stencil_state(&state))?;
        let color = made(sites, "target/color", side.render_target(SIDE, SIDE))?;
        let depth = made(
            sites,
            "target/depth",
            side.target(&TargetSpec::plain(PixelFormat::Depth32Float, [SIDE; 2])),
        )?;
        let color_bytes = (COLOR_PITCH * SIDE) as usize;
        let bytes = color_bytes + (DEPTH_PITCH * SIDE) as usize;
        let read_back = made(sites, "buffer/read-back", side.zeroed_buffer(bytes))?;

        for (kind, mesh) in MESHES {
            let functions = MeshFunctions {
                object: None,
                mesh,
                fragment: FRAGMENT,
                attachments: 1,
                depth: true,
                constants: None,
            };
            let pipeline = made(
                sites,
                &format!("pipeline/{kind}"),
                side.mesh_pipeline(library, &functions),
            )?;
            for (biased, bias) in BIASES {
                let at = format!("{kind}/{biased}");
                let steps = [
                    MeshStep::Pipeline(pipeline),
                    MeshStep::DepthStencilState(state),
                    MeshStep::DepthBias(DepthBiasValues::new(bias, 0.0, 0.0)),
                    MeshStep::DrawThreadgroups {
                        groups: [1; 3],
                        object: [1; 3],
                        mesh: [THREADS, 1, 1],
                    },
                ];
                let outcome = call(
                    sites,
                    &format!("pass/{at}"),
                    side.mesh_pass(&[color], Some(depth), &steps),
                    |outcome| outcome.status.clone(),
                )?;
                sites.push(answers(&format!("program/{at}"), &steps, &outcome));
                let read = |texture, offset: usize, row_pitch| RenderWork::ReadTexture {
                    texture,
                    into: read_back,
                    offset: offset as u64,
                    row_pitch,
                    size: [SIDE; 2],
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                };
                let work = [
                    read(color, 0, COLOR_PITCH),
                    read(depth, color_bytes, DEPTH_PITCH),
                ];
                call(
                    sites,
                    &format!("copy/{at}"),
                    side.render(&work),
                    |outcome| outcome.status.clone(),
                )?;
                let held = call(
                    sites,
                    &format!("read-back/{at}"),
                    side.read_buffer(read_back, 0, bytes),
                    |_| Value::Absent,
                )?;
                let (color, depth) = held.split_at(color_bytes);
                sites.push(Node::leaf(
                    format!("depths/{at}"),
                    Observed::value(depths(color, depth)),
                ));
            }
        }
        Ok(())
    }
}

//! The level of a step, asked for before a branch that alone uses the answer.
//!
//! `levels-asked-for-before-a-branch`: `calculate_clamped_lod` and `calculate_unclamped_lod` of a
//! plane, of an array at two steps and of a cube, each function its own row: the answer used by
//! every pixel; by one pixel in sixteen, under a branch, with the coordinate used again after it
//! or not, by the program, by a sample or by the queries of other textures; under two branches;
//! through `quad_max`; and as the level of a sample there. Beside them the derivatives of the
//! coordinate and a sample at the pixels' own level, used under the branch alone. The level is 0,
//! 2, or 4 of 6 whichever pixels use it.
//!
//! # Why this family is safe
//!
//! Each command is one triangle over sixteen by sixteen pixels, without a loop.

use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{RenderPass, RenderPipelineSpec, RenderStep, RenderWork};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, SamplerAddressMode, SamplerMinMagFilter, SamplerMipFilter,
    TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: Query texture LOD, from Apple8
        Scene::new("levels-asked-for-before-a-branch", asked).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::QuadsSplitByClipping,
        ]),
    ]
}

/// The side of level 0, and the levels down to one texel.
const SIDE: u32 = 16;
const LEVELS: u32 = 5;
/// A shape of texture: its type, its array length and its slices.
type Shape = (TextureType, u32, u32);
const PLANE: Shape = (TextureType::Type2D, 1, 1);
const PLANES: Shape = (TextureType::Type2DArray, 3, 3);
const CUBE: Shape = (TextureType::Cube, 1, 6);

/// The texture of `shape` with every level, each texel its level, column, row and slice.
fn chain(b: &mut Bench<'_>, (texture_type, length, slices): Shape) -> Result<Handle, Abort> {
    let places: Vec<(u32, u32)> = (0..LEVELS)
        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
        .collect();
    let bytes: Vec<Vec<u8>> = places
        .iter()
        .map(|&(level, slice)| {
            let side = SIDE >> level;
            (0..side)
                .flat_map(|y| (0..side).map(move |x| [level, x, y, slice]))
                .flatten()
                .flat_map(|n| (n as f32).to_le_bytes())
                .collect()
        })
        .collect();
    let uploads: Vec<Upload<'_>> = (places.iter().zip(&bytes))
        .map(|(&(level, slice), bytes)| {
            let side = SIDE >> level;
            let row_pitch = side * 16;
            Upload {
                level,
                slice,
                origin: [0; 3],
                size: [side, side, 1],
                bytes,
                row_pitch,
                rows: side,
                image_pitch: 0,
            }
        })
        .collect();
    let mut request = TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), SIDE, SIDE)
        .levels(LEVELS)
        .loaded(&uploads);
    request.texture_type = texture_type;
    request.slices = length;
    b.texture(&request)
}

/// A sampler that repeats, nearest between texels and between levels.
fn repeating() -> SamplerSpec {
    let mut spec = SamplerSpec::filtered(SamplerMinMagFilter::Nearest);
    spec.mip_filter = SamplerMipFilter::Nearest;
    spec.s_address_mode = SamplerAddressMode::Repeat;
    spec.t_address_mode = SamplerAddressMode::Repeat;
    spec.r_address_mode = SamplerAddressMode::Repeat;
    spec
}

fn asked(b: &mut Bench<'_>) {
    let forms = ["kept", "branched", "one", "twice", "again", "quad", "steps"];
    let shapes = [
        ("plane", PLANE),
        ("planes", PLANES),
        ("near_planes", PLANES),
        ("cube", CUBE),
    ];
    let mut rows: Vec<(String, Shape)> = shapes
        .iter()
        .flat_map(|&(name, shape)| forms.map(|form| (format!("{name}_{form}"), shape)))
        .collect();
    rows.push(("cube_live".to_owned(), CUBE));
    rows.push(("cube_pair".to_owned(), CUBE));
    rows.push(("cube_four".to_owned(), CUBE));
    rows.push(("plane_sampled".to_owned(), PLANE));
    rows.push(("plane_seen".to_owned(), PLANE));
    rows.push(("planes_sampled".to_owned(), PLANES));
    rows.push(("planes_drawn".to_owned(), PLANES));
    for (name, shape) in rows {
        b.row(&name.replace('_', "-"), |b| row(b, &name, shape));
    }
}

fn row(b: &mut Bench<'_>, name: &str, shape: Shape) -> Result<(), Abort> {
    let texture = chain(b, shape)?;
    let fragment = format!("lq_{name}");
    let pipeline = b.pipeline(
        "forms/level_branches",
        &RenderPipelineSpec::new("lq_cover", &fragment, &[]),
    )?;
    let length = (SIDE * SIDE * 8) as usize;
    let out = b.zeroed(length)?;
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(out, 0),
    ];
    if !name.ends_with("_steps") {
        let sampler = b.sampler(&repeating())?;
        steps.push(RenderStep::FragmentTexture { texture, index: 0 });
        steps.push(RenderStep::FragmentSampler { sampler, index: 0 });
    }
    let more = match name {
        "cube_pair" => 1..2,
        "cube_four" => 1..4,
        _ => 0..0,
    };
    for index in more {
        let texture = chain(b, shape)?;
        steps.push(RenderStep::FragmentTexture { texture, index });
    }
    steps.push(draw(PrimitiveType::Triangle, 3));
    b.render(&[RenderWork::Pass(
        RenderPass::sized([SIDE; 2]).drawing(steps),
    )])?;
    let read = b.read(out, length)?;
    b.shows("levels", read, Element::F32, 2 * SIDE);
    Ok(())
}

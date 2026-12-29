//! Samples, comparisons, gathers and reads of textures whose levels each hold numbers of their own.
//!
//! - `mip-chains-of-planes`, `-of-arrays`, `-of-volumes`, `-of-cubes`: every form of a sample of
//!   the six types of texel: at a named level, at a bias, under a least level, at gradients, and
//!   moved by an offset; the four components of a gather; a read of a lower level. In a kernel and,
//!   where the level is the pixels' own, in a fragment function.
//! - `mip-chains-of-depths`: the same of depths, and each form of a comparison and of its gather,
//!   against the depth of the texel it should find.
//! - `mip-chains-and-the-level-of-a-step`: `calculate_clamped_lod` and `calculate_unclamped_lod` of
//!   each shape.
//!
//! A texel holds its level and its type, its column, its row and its slice or plane, so an answer
//! names what was read. A nearest sample lies in the middle of a texel of level 0, off the edges of
//! the lower levels', and a level is whole or a quarter past one, so that a filter's own rounding
//! decides nothing; a linear one lies at quarters between small whole numbers.
//!
//! # Why this family is safe
//!
//! Each command is one dispatch of sixteen threads, or one triangle over sixteen by sixteen pixels,
//! without a loop. Each place and offset lies in a repeated texture, and each read in its level.

use super::extended_range_targets::half_bits;
use crate::case::{Abort, Handle, SamplerSpec};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{RenderPass, RenderPipelineSpec, RenderStep, RenderWork};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, PrimitiveType, SamplerAddressMode, SamplerMinMagFilter,
    SamplerMipFilter, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    const PIXELS: Degradation = Degradation::PixelSamplerScaling;
    const STEPS: Degradation = Degradation::CubeGradientFootprint;
    const UPLOAD: Degradation = Degradation::RestrictedDepthUpload;
    vec![
        // Row: none, core Metal
        Scene::new("mip-chains-of-planes", planes).announcing(&[PIXELS]),
        // Row: none, core Metal
        Scene::new("mip-chains-of-arrays", arrays).announcing(&[PIXELS]),
        // Row: none, core Metal
        Scene::new("mip-chains-of-volumes", volumes).announcing(&[PIXELS]),
        // Row: none, core Metal
        Scene::new("mip-chains-of-cubes", cubes).announcing(&[STEPS]),
        // Row: none, core Metal
        Scene::new("mip-chains-of-depths", depths).announcing(&[
            PIXELS,
            STEPS,
            Degradation::RestrictedDepthRange,
            UPLOAD,
        ]),
        // Row: Query texture LOD, from Apple8
        Scene::new("mip-chains-and-the-level-of-a-step", steps).announcing(&[PIXELS, UPLOAD]),
    ]
}

const FIXTURE: &str = "forms/mip_chains";
/// The side of level 0, and the levels down to one texel.
pub(super) const SIDE: u32 = 16;
const LEVELS: u32 = 5;
/// The places of an answer, which the fixture's functions write one behind another.
const PLACES: u32 = 16;

/// The texels of a texture: a format, its bytes a texel, and texel `(x, y, z)` of a level, `z` its
/// slice or its plane.
pub(super) struct Texels {
    format: PixelFormat,
    size: u32,
    texel: Box<dyn Fn(u32, [u32; 3]) -> Vec<u8>>,
}

/// Texels of four numbers, each `lane(n)`: `kind` and the level, the column, the row, and `z`.
pub(super) fn numbers<const N: usize>(
    format: PixelFormat,
    kind: u32,
    lane: impl Fn(u32) -> [u8; N] + 'static,
) -> Texels {
    Texels {
        format,
        size: 4 * N as u32,
        texel: Box::new(move |level, [x, y, z]| {
            [8 * kind + level, x, y, z]
                .into_iter()
                .flat_map(&lane)
                .collect()
        }),
    }
}

/// The six types of texel, in the order of the fixture's `SIX`.
fn six() -> [Texels; 6] {
    [
        numbers(PixelFormat::RGBA16Float, 0, |n| {
            half_bits(n as f32).to_le_bytes()
        }),
        numbers(PixelFormat::RGBA32Float, 1, |n| (n as f32).to_le_bytes()),
        numbers(PixelFormat::RGBA16Sint, 2, |n| (n as u16).to_le_bytes()),
        numbers(PixelFormat::RGBA16Uint, 3, |n| (n as u16).to_le_bytes()),
        numbers(PixelFormat::RGBA32Sint, 4, u32::to_le_bytes),
        numbers(PixelFormat::RGBA32Uint, 5, u32::to_le_bytes),
    ]
}

/// Depths, as the fixture's `held` numbers them: one of its own a texel of every level and slice.
fn deep() -> Texels {
    Texels {
        format: PixelFormat::Depth32Float,
        size: 4,
        texel: Box::new(|level, [x, y, slice]| {
            let steps = 1 + x + 16 * y + 256 * (slice + 12 * level);
            (steps as f32 / 16384.0).to_le_bytes().to_vec()
        }),
    }
}

/// A shape of texture: its type, its array length and its slices.
pub(super) type Shape = (TextureType, u32, u32);
pub(super) const PLANE: Shape = (TextureType::Type2D, 1, 1);
pub(super) const PLANES: Shape = (TextureType::Type2DArray, 3, 3);
const BLOCK: Shape = (TextureType::Type3D, 1, 1);
pub(super) const CUBE: Shape = (TextureType::Cube, 1, 6);
const CUBES: Shape = (TextureType::CubeArray, 2, 12);

/// The texture of `shape` with every level, each texel `texels`'.
pub(super) fn chain(
    b: &mut Bench<'_>,
    (texture_type, length, slices): Shape,
    texels: &Texels,
) -> Result<Handle, Abort> {
    let deep = texture_type == TextureType::Type3D;
    let places: Vec<(u32, u32)> = (0..LEVELS)
        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
        .collect();
    let bytes: Vec<Vec<u8>> = places
        .iter()
        .map(|&(level, slice)| {
            let side = SIDE >> level;
            let planes = if deep { side } else { 1 };
            (0..planes)
                .flat_map(|z| (0..side).map(move |y| (y, z)))
                .flat_map(|(y, z)| (0..side).map(move |x| [x, y, z + slice]))
                .flat_map(|at| (texels.texel)(level, at))
                .collect()
        })
        .collect();
    let uploads: Vec<Upload<'_>> = (places.iter().zip(&bytes))
        .map(|(&(level, slice), bytes)| {
            let side = SIDE >> level;
            let row_pitch = side * texels.size;
            Upload {
                level,
                slice,
                origin: [0; 3],
                size: [side, side, if deep { side } else { 1 }],
                bytes,
                row_pitch,
                rows: side,
                image_pitch: if deep { side * row_pitch } else { 0 },
            }
        })
        .collect();
    let mut request = TextureRequest::read_2d(texels.format.as_raw(), SIDE, SIDE)
        .levels(LEVELS)
        .loaded(&uploads);
    request.texture_type = texture_type;
    request.slices = length;
    if deep {
        request.size[2] = SIDE;
    }
    b.texture(&request)
}

/// A sampler that repeats, nearest or linear between texels and between levels.
pub(super) fn repeating(linear: bool) -> SamplerSpec {
    let (filter, between) = if linear {
        (SamplerMinMagFilter::Linear, SamplerMipFilter::Linear)
    } else {
        (SamplerMinMagFilter::Nearest, SamplerMipFilter::Nearest)
    };
    let mut spec = SamplerSpec::filtered(filter);
    spec.mip_filter = between;
    spec.s_address_mode = SamplerAddressMode::Repeat;
    spec.t_address_mode = SamplerAddressMode::Repeat;
    spec.r_address_mode = SamplerAddressMode::Repeat;
    spec
}

/// The fixture's functions `NAME_threads` and `NAME_pixels` with the answers each gives.
struct Forms {
    name: &'static str,
    threads: u32,
    pixels: u32,
}

/// What `forms`' kernel answers of `textures` through `samplers`, and then its fragment function.
fn shows(
    b: &mut Bench<'_>,
    forms: &Forms,
    textures: &[Handle],
    samplers: &[Handle],
) -> Result<(), Abort> {
    let kernel = b.kernel(FIXTURE, &format!("{}_threads", forms.name))?;
    let out = b.zeroed(length(forms.threads))?;
    b.compute(&[
        ComputeStep::Pipeline(kernel),
        ComputeStep::Textures {
            first: 0,
            textures: textures.to_vec(),
        },
        ComputeStep::Samplers {
            first: 0,
            samplers: samplers.to_vec(),
        },
        ComputeStep::Buffer {
            buffer: out,
            offset: 0,
            index: 0,
        },
        ComputeStep::DispatchThreads {
            grid: [PLACES, 1, 1],
            threads: [PLACES, 1, 1],
        },
    ])?;
    let read = b.read(out, length(forms.threads))?;
    b.shows("threads", read, Element::F32, 4 * PLACES);
    let fragment = format!("{}_pixels", forms.name);
    drawn(b, (&fragment, forms.pixels), textures, samplers)
}

/// The bytes of `answers` answers.
fn length(answers: u32) -> usize {
    (answers * PLACES * 16) as usize
}

/// What the fragment function answers of `textures` through `samplers`.
fn drawn(
    b: &mut Bench<'_>,
    (fragment, answers): (&str, u32),
    textures: &[Handle],
    samplers: &[Handle],
) -> Result<(), Abort> {
    let pipeline = b.pipeline(FIXTURE, &RenderPipelineSpec::new("cover", fragment, &[]))?;
    let out = b.zeroed(length(answers))?;
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(out, 0),
    ];
    steps.extend(
        (0..)
            .zip(textures)
            .map(|(index, &texture)| RenderStep::FragmentTexture { texture, index }),
    );
    steps.extend(
        (0..)
            .zip(samplers)
            .map(|(index, &sampler)| RenderStep::FragmentSampler { sampler, index }),
    );
    steps.push(draw(PrimitiveType::Triangle, 3));
    b.render(&[RenderWork::Pass(
        RenderPass::sized([SIDE; 2]).drawing(steps),
    )])?;
    let read = b.read(out, length(answers))?;
    b.shows("pixels", read, Element::F32, 4 * PLACES);
    Ok(())
}

/// The six types of texel of `shape`.
fn of_six(b: &mut Bench<'_>, shape: Shape, forms: &Forms) {
    b.row(forms.name, |b| {
        let mut textures = Vec::new();
        for texels in six() {
            textures.push(chain(b, shape, &texels)?);
        }
        let mut samplers = vec![b.sampler(&repeating(false))?];
        // A cube's functions take the nearest sampler alone.
        if ![CUBE, CUBES].contains(&shape) {
            samplers.push(b.sampler(&repeating(true))?);
        }
        shows(b, forms, &textures, &samplers)
    });
}

fn planes(b: &mut Bench<'_>) {
    let forms = Forms {
        name: "plane",
        threads: 88,
        pixels: 38,
    };
    of_six(b, PLANE, &forms);
}

fn arrays(b: &mut Bench<'_>) {
    let forms = Forms {
        name: "planes",
        threads: 88,
        pixels: 38,
    };
    of_six(b, PLANES, &forms);
}

fn volumes(b: &mut Bench<'_>) {
    let forms = Forms {
        name: "block",
        threads: 64,
        pixels: 38,
    };
    of_six(b, BLOCK, &forms);
}

fn cubes(b: &mut Bench<'_>) {
    for (name, shape) in [("cube", CUBE), ("cubes", CUBES)] {
        let forms = Forms {
            name,
            threads: 66,
            pixels: 24,
        };
        of_six(b, shape, &forms);
    }
}

fn depths(b: &mut Bench<'_>) {
    let shapes = [
        ("deep_plane", PLANE, 18, 8),
        ("deep_planes", PLANES, 18, 8),
        ("deep_cube", CUBE, 14, 6),
        ("deep_cubes", CUBES, 14, 6),
    ];
    for (name, shape, threads, pixels) in shapes {
        let forms = Forms {
            name,
            threads,
            pixels,
        };
        b.row(name, |b| {
            let texture = chain(b, shape, &deep())?;
            let mut same = repeating(false);
            same.compare_function = CompareFunction::Equal;
            let samplers = [b.sampler(&repeating(false))?, b.sampler(&same)?];
            shows(b, &forms, &[texture], &samplers)
        });
    }
}

fn steps(b: &mut Bench<'_>) {
    b.row("levels", |b| {
        let mut textures = Vec::new();
        for shape in [PLANE, PLANES, BLOCK, CUBE, CUBES] {
            let texels = numbers(PixelFormat::RGBA32Float, 0, |n| (n as f32).to_le_bytes());
            textures.push(chain(b, shape, &texels)?);
        }
        for shape in [PLANE, PLANES, CUBE, CUBES] {
            textures.push(chain(b, shape, &deep())?);
        }
        let sampler = b.sampler(&repeating(false))?;
        drawn(b, ("levels_of_steps", 14), &textures, &[sampler])
    });
}

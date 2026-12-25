//! Samples of an extended-range texture that a texel offset moves, through the sampler state bound.
//!
//! A runtime that filters such a texture's colours itself places the offset itself too, by the
//! address mode the bound state holds: the function knows neither the format nor the mode.
//!
//! - `extended-range-samples-a-texel-offset-moves`: six offsets from eight places under each address
//!   mode of a nearest and a linear filter, by a kernel that reads `float`, one that reads `half` and
//!   a fragment function, of `BGR10_XR_sRGB` and `BGR10_XR`; a texture of twelve by ten texels,
//!   which are no powers of two; and halfway between two levels.
//!
//! A channel is 0 or 1, two texels each along the row or the column, and the places are texels'
//! centres and, for the linear filter alone, halfway between two, so every sum is some 32nds. The
//! functions round to those, which leaves out what each device's filter and conversion are off by.
//! Every device takes this path. No axis has fewer than eight texels, below which some of Apple's GPUs drop an
//! offset on a repeating axis.
//!
//! # Why this family is safe
//!
//! Eight threads or a triangle over 8 by 6 pixels a pass, six samples each, of one texture.

use crate::case::{Abort, Handle, SamplerSpec};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, SamplerAddressMode, SamplerMinMagFilter, SamplerMipFilter,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("extended-range-samples-a-texel-offset-moves", moved)
            .announcing(&[Degradation::PixelSamplerScaling]),
    ]
}

const FIXTURE: &str = "offset_samples";
const SIZE: [u32; 2] = [16, 8];
const PLACES: u32 = 8;
const MOVES: u32 = 6;

/// The places, in texels; [`placed`] takes a nearest filter to the texel's centre.
#[rustfmt::skip]
const AT: [[f32; 2]; PLACES as usize] = [
    [0.5, 0.5], [6.0, 3.5], [9.5, 6.0], [15.5, 7.5],
    [2.0, 4.0], [-1.5, 2.5], [17.5, 8.5], [12.5, -2.5],
];

const MODES: [(&str, SamplerAddressMode); 4] = [
    ("clamped", SamplerAddressMode::ClampToEdge),
    ("mirrored-once", SamplerAddressMode::MirrorClampToEdge),
    ("repeated", SamplerAddressMode::Repeat),
    ("mirrored", SamplerAddressMode::MirrorRepeat),
];

/// Where `filter` reads: a nearest one has no answer of its own on the edge of two texels.
fn placed(filter: SamplerMinMagFilter) -> [[f32; 2]; PLACES as usize] {
    match filter {
        SamplerMinMagFilter::Nearest => AT.map(|at| at.map(|texels| texels.floor() + 0.5)),
        _ => AT,
    }
}

/// How a row reads the texture.
#[derive(Clone, Copy)]
enum By {
    Kernel(&'static str),
    Draw,
}

/// A texture of `format`: a channel's code is that of 0 or of 1, by the column and the row, the
/// other one at each next level.
fn blocks(
    b: &mut Bench<'_>,
    format: PixelFormat,
    size: [u32; 2],
    levels: u32,
) -> Result<Handle, Abort> {
    // A component of ten bits holds `510 x + 384`.
    let code = |one: bool| if one { 894u32 } else { 384 };
    let spec = TargetSpec::read(format, size).unrendered();
    let texture = b.target(&spec.shaped(TargetShape::chain(levels)))?;
    for level in 0..levels {
        let [width, height] = TargetShape::level_size(size, level);
        let texels: Vec<u8> = (0..width * height)
            .flat_map(|at| {
                let (x, y) = (at % width / 2 + level, at / width / 2 + level);
                let channels = [x + y, y, x].map(|n| code(n % 2 == 1));
                (channels[0] | channels[1] << 10 | channels[2] << 20).to_le_bytes()
            })
            .collect();
        let from = b.buffer(&texels)?;
        b.render(&[RenderWork::WriteTexturePlane {
            from,
            offset: 0,
            row_pitch: width * 4,
            size: [width, height],
            texture,
            plane: Plane::Whole,
            at: ReadAt::new(level, 0),
        }])?;
    }
    Ok(texture)
}

/// What `by` reads of `texture`, `size` texels, at the places `at` and at `lod` through `sampler`.
fn reads(
    b: &mut Bench<'_>,
    by: By,
    (texture, size): (Handle, [u32; 2]),
    (at, sampler, lod): ([[f32; 2]; PLACES as usize], Handle, f32),
) -> Result<Vec<u8>, Abort> {
    let places: Vec<f32> = (at.iter())
        .flat_map(|at| [at[0] / size[0] as f32, at[1] / size[1] as f32])
        .collect();
    let (places, lod) = (b.floats(&places)?, b.floats(&[lod])?);
    match by {
        By::Kernel(entry) => {
            let length = (16 * PLACES * MOVES) as usize;
            let out = b.zeroed(length)?;
            let mut steps = vec![
                ComputeStep::Pipeline(b.kernel(FIXTURE, entry)?),
                ComputeStep::Texture { texture, index: 0 },
                ComputeStep::Sampler { sampler, index: 0 },
            ];
            for (index, buffer) in (0..).zip([places, out, lod]) {
                steps.push(ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index,
                });
            }
            steps.push(ComputeStep::DispatchThreads {
                grid: [PLACES, 1, 1],
                threads: [PLACES, 1, 1],
            });
            b.compute(&steps)?;
            b.read(out, length)
        }
        By::Draw => {
            let format = PixelFormat::RGBA32Float;
            let target = b.target(&TargetSpec::read(format, [PLACES, MOVES]))?;
            let colors = [Some(ColorState::new(format))];
            let spec = RenderPipelineSpec::new("os_vertex", "os_fragment", &colors);
            let steps = vec![
                RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                RenderStep::FragmentTexture { texture, index: 0 },
                RenderStep::FragmentSampler { sampler, index: 0 },
                RenderStep::fragment_buffer(places, 0),
                RenderStep::fragment_buffer(lod, 2),
                draw(PrimitiveType::Triangle, 3),
            ];
            let color = PassColor::cleared(target, [0.0; 4]);
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![color]).drawing(steps),
            )])?;
            b.texels(target, [PLACES, MOVES], Element::F32, 4)
        }
    }
}

fn moved(b: &mut Bench<'_>) {
    let formats = [
        ("bgr10-xr-srgb", PixelFormat::BGR10XRSRGB),
        ("bgr10-xr", PixelFormat::BGR10XR),
    ];
    let filters = [
        ("nearest", SamplerMinMagFilter::Nearest),
        ("linear", SamplerMinMagFilter::Linear),
    ];
    let ways = [
        ("a-kernel", By::Kernel("os_float")),
        ("a-kernel-of-halves", By::Kernel("os_half")),
        ("a-draw", By::Draw),
    ];
    for (format_name, format) in formats {
        for (way, by) in ways {
            for (size_name, size) in [("", SIZE), ("/of-twelve-by-ten", [12, 10])] {
                b.row(&format!("{way}/{format_name}{size_name}"), |b| {
                    let texture = blocks(b, format, size, 1)?;
                    for (filter_name, filter) in filters {
                        for (mode_name, mode) in MODES {
                            let sampler =
                                b.sampler(&SamplerSpec::filtered(filter).addressed(mode))?;
                            let read =
                                reads(b, by, (texture, size), (placed(filter), sampler, 0.0))?;
                            let name = format!("{filter_name}-{mode_name}");
                            b.shows(&name, read, Element::F32, 4);
                        }
                    }
                    Ok(())
                });
            }
        }
        b.row(&format!("between-two-levels/{format_name}"), |b| {
            let texture = blocks(b, format, SIZE, 2)?;
            for (filter_name, filter) in filters {
                for (mode_name, mode) in MODES {
                    let mut spec = SamplerSpec::filtered(filter).addressed(mode);
                    spec.mip_filter = SamplerMipFilter::Linear;
                    let sampler = b.sampler(&spec)?;
                    let by = By::Kernel("os_float");
                    let read = reads(b, by, (texture, SIZE), (placed(filter), sampler, 0.5))?;
                    b.shows(&format!("{filter_name}-{mode_name}"), read, Element::F32, 4);
                }
            }
            Ok(())
        });
    }
}

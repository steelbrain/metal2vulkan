//! `an-extended-texture-between-two-levels`: a texture of two levels, the first of 0 and the second
//! of 1, sampled at quarters of a level through a constexpr sampler of a linear mip filter.
//!
//! `an-extended-texture-under-one-sampler-after-another`: a texture sampled in one encoder through
//! four sampler states bound by turns, with nothing else bound anew: nearest, linear with the
//! coordinate clamped, linear with it mirrored, and nearest again, by a kernel and by a fragment
//! function.
//!
//! The texture's columns hold 0 and 1, two of each, in formats of extended range whose sampler has
//! to decode a texel before it filters, and in one whose sampler does not. The places read are a
//! column's centre, halfway between two columns, and outside the texture, so a filter's weights
//! are 0, a half and 1.
//!
//! # Why this family is safe
//!
//! One texture of 4 by 4 texels, of two levels at most, sampled eight times a dispatch or a draw.

use crate::case::{Abort, Handle, SamplerSpec};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, SamplerAddressMode, SamplerMinMagFilter};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("an-extended-texture-between-two-levels", between),
        Scene::new(
            "an-extended-texture-under-one-sampler-after-another",
            turned,
        )
        .announcing(&[Degradation::PixelSamplerScaling]),
    ]
}

const FIXTURE: &str = "shader_programs/sampler_turns";
const SIDE: u32 = 4;
#[rustfmt::skip]
const PLACES: [f32; 16] = [
    0.125, 0.375,  0.5, 0.375,  0.875, 0.625,  -0.125, 0.375,
    1.5, 0.375,  0.375, 0.875,  1.0, 0.125,  -0.5, 0.625,
];
const READS: u32 = 8;
const TURNS: u32 = 4;

/// The samplers, in the order they are bound.
fn samplers(b: &mut Bench<'_>) -> Result<[Handle; TURNS as usize], Abort> {
    let nearest = b.sampler(&SamplerSpec::filtered(SamplerMinMagFilter::Nearest))?;
    let linear = SamplerSpec::filtered(SamplerMinMagFilter::Linear);
    let clamped = b.sampler(&linear.clone().addressed(SamplerAddressMode::ClampToEdge))?;
    let mirrored = b.sampler(&linear.addressed(SamplerAddressMode::MirrorRepeat))?;
    Ok([nearest, clamped, mirrored, nearest])
}

/// The texture of `format`, whose texels of 0 and of 1 are `codes`.
fn columns(b: &mut Bench<'_>, format: PixelFormat, codes: [&[u8]; 2]) -> Result<Handle, Abort> {
    let texture = b.target(&TargetSpec::read(format, [SIDE; 2]).unrendered())?;
    let texels: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|at| codes[(at % SIDE / 2) as usize].to_vec())
        .collect();
    let from = b.buffer(&texels)?;
    b.render(&[RenderWork::WriteTexturePlane {
        from,
        offset: 0,
        row_pitch: SIDE * codes[0].len() as u32,
        size: [SIDE; 2],
        texture,
        plane: Plane::Whole,
        at: ReadAt::default(),
    }])?;
    Ok(texture)
}

/// The formats, each with its texels of 0 and of 1.
fn formats() -> [(&'static str, PixelFormat, [Vec<u8>; 2]); 3] {
    // A component of ten bits holds `510 x + 384`.
    let packed = |code: u32| (code | code << 10 | code << 20).to_le_bytes().to_vec();
    let wide = |code: u16| [code << 6; 4].map(u16::to_le_bytes).concat();
    let narrow = [packed(384), packed(894)];
    [
        ("bgr10-xr", PixelFormat::BGR10XR, narrow.clone()),
        ("bgr10-xr-srgb", PixelFormat::BGR10XRSRGB, narrow),
        (
            "bgra10-xr-srgb",
            PixelFormat::BGRA10XRSRGB,
            [wide(384), wide(894)],
        ),
    ]
}

fn between(b: &mut Bench<'_>) {
    for (name, format, codes) in formats() {
        b.row(name, |b| {
            let shape = TargetShape::chain(2);
            let spec = TargetSpec::read(format, [SIDE; 2]).shaped(shape);
            let texture = b.target(&spec.unrendered())?;
            for (level, codes) in (0u32..).zip(&codes) {
                let side = SIDE >> level;
                let from = b.buffer(&codes.repeat((side * side) as usize))?;
                b.render(&[RenderWork::WriteTexturePlane {
                    from,
                    offset: 0,
                    row_pitch: side * codes.len() as u32,
                    size: [side; 2],
                    texture,
                    plane: Plane::Whole,
                    at: ReadAt::new(level, 0),
                }])?;
            }
            let places = b.floats(&PLACES)?;
            let out = b.zeroed(16 * READS as usize)?;
            let kernel = b.kernel("shader_programs/extended_levels", "el_between")?;
            let bound = |buffer, index| ComputeStep::Buffer {
                buffer,
                offset: 0,
                index,
            };
            b.compute(&[
                ComputeStep::Pipeline(kernel),
                ComputeStep::Texture { texture, index: 0 },
                bound(places, 0),
                bound(out, 1),
                ComputeStep::DispatchThreads {
                    grid: [READS, 1, 1],
                    threads: [READS, 1, 1],
                },
            ])?;
            let read = b.read(out, 16 * READS as usize)?;
            b.shows("texels", read, Element::F32, 4);
            Ok(())
        });
    }
}

fn turned(b: &mut Bench<'_>) {
    for (name, format, codes) in formats() {
        let codes = [&codes[0][..], &codes[1][..]];
        b.row(&format!("a-kernel/{name}"), |b| {
            let texture = columns(b, format, codes)?;
            let out = b.zeroed(16 * (READS * TURNS) as usize)?;
            let places = b.floats(&PLACES)?;
            let mut steps = vec![
                ComputeStep::Pipeline(b.kernel(FIXTURE, "st_kernel")?),
                ComputeStep::Texture { texture, index: 0 },
                ComputeStep::Buffer {
                    buffer: places,
                    offset: 0,
                    index: 0,
                },
            ];
            for (turn, sampler) in (0u64..).zip(samplers(b)?) {
                steps.extend([
                    ComputeStep::Sampler { sampler, index: 0 },
                    ComputeStep::Buffer {
                        buffer: out,
                        offset: turn * 16 * u64::from(READS),
                        index: 1,
                    },
                    ComputeStep::DispatchThreads {
                        grid: [READS, 1, 1],
                        threads: [READS, 1, 1],
                    },
                ]);
            }
            b.compute(&steps)?;
            let read = b.read(out, 16 * (READS * TURNS) as usize)?;
            b.shows("texels", read, Element::F32, 4 * READS);
            Ok(())
        });
        b.row(&format!("draws/{name}"), |b| {
            let texture = columns(b, format, codes)?;
            let places = b.floats(&PLACES)?;
            let out = PixelFormat::RGBA32Float;
            let target = b.target(&TargetSpec::read(out, [READS, TURNS]))?;
            let colors = [Some(ColorState::new(out))];
            let spec = RenderPipelineSpec::new("st_vertex", "st_fragment", &colors);
            let mut steps = vec![
                RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                RenderStep::FragmentTexture { texture, index: 0 },
                RenderStep::fragment_buffer(places, 0),
            ];
            for (turn, sampler) in (0u64..).zip(samplers(b)?) {
                steps.extend([
                    RenderStep::FragmentSampler { sampler, index: 0 },
                    RenderStep::Scissor(ScissorBox::new(0, turn, READS.into(), 1)),
                    draw(PrimitiveType::Triangle, 3),
                ]);
            }
            let color = PassColor::cleared(target, [0.0; 4]);
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![color]).drawing(steps),
            )])?;
            b.shows_texels("texels", target, [READS, TURNS], Element::F32, 4)
        });
    }
}

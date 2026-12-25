//! `generateMipmapsForTexture:` over textures that passes draw, in turn with the passes that draw
//! them and the draws that read their levels. [`super::blit_encoder_commands`] holds what the filter
//! makes of a texture the host wrote.
//!
//! - `mipmaps-of-drawn-formats`: a level 0 drawn, its levels made, read level by level by a draw, a
//!   part of level 0 drawn over, and the levels made again, in one command buffer, for eleven formats.
//! - `mipmaps-of-drawn-sizes`: levels of sides that are no power of two, of one texel and of a line.
//! - `mipmaps-of-drawn-slices`: an array's slices, a cube's faces and a 3D texture's planes, each
//!   drawn by a pass of its own.
//!
//! In the formats' case every mean of four texels is a code of its format, or the linear mean of an
//! sRGB format lies clear of half-way between two; in the slices' case a half holds it. In the
//! sizes' case the linear filter's place between texels is a third, a quarter or another part of
//! one, which a device rounds as it does a sampler's: every exact answer is a code, and no such
//! rounding moves it by half of one.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle over textures of 17 by 16 texels at most, whose fragment
//! function reads one element a pixel of a buffer as long as the target.

use super::pass_company::{at_once, boxes, Drawn, FIXTURE};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    AttachmentPlace, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, SamplerMipFilter, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("mipmaps-of-drawn-formats", formats)
            .announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("mipmaps-of-drawn-sizes", sizes),
        Scene::new("mipmaps-of-drawn-slices", slices),
    ]
}

/// What a texel of a level 0 is made from: 0 to 3.
fn step(x: u32, y: u32, turn: u32) -> u32 {
    (x * 3 + y * 5 + x * y + turn) & 3
}

/// 1 for one of each four texels of an 8 x 8 square, 0 for the others, but for the fours that hold no
/// 1: one of them, or a row, by turns from square to square. The mean of the codes of each four
/// texels of each level then lies a third of a code or more from half-way between two codes, whichever
/// of the squares' rows from 2 to 4 are of the next turn.
fn dots(x: u32, y: u32, turn: u32) -> u32 {
    let (four_x, four_y) = (x / 2, y / 2);
    let none = match (x / 8 + turn) % 2 {
        0 => four_y == 2 && four_x % 4 == 0,
        _ => four_y == 1,
    };
    u32::from(!none && x % 2 == 0 && y % 2 == 0)
}

/// The pass that draws `size` texels, `texel` of each, into `place` of `texture`, over what lies there
/// where `over` says so and then in the rows from 2 to 4 alone.
fn drawn(
    b: &mut Bench<'_>,
    pipeline: Handle,
    (texture, place): (Handle, AttachmentPlace),
    size: [u32; 2],
    over: bool,
    texel: impl Fn(u32, u32) -> [f32; 4],
) -> Result<RenderWork, Abort> {
    let texels: Vec<f32> = (0..size[0] * size[1])
        .flat_map(|at| texel(at % size[0], at / size[0]))
        .collect();
    let (at, color) = match over {
        true => ([0, 2, size[0], 2], PassColor::loaded(texture)),
        false => (
            [0, 0, size[0], size[1]],
            PassColor::cleared(texture, [0.0; 4]),
        ),
    };
    let held = boxes(b, size, &[Drawn::new(at, 0.0, 0)])?;
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(b.floats(&texels)?, 0),
        RenderStep::fragment_buffer(b.words(&[size[0]])?, 1),
    ];
    steps.extend(at_once(held, 1));
    let pass = RenderPass::clearing(vec![color.placed(place)]).drawing(steps);
    Ok(RenderWork::Pass(pass))
}

/// The pipeline that draws a level 0 of `format`.
fn drawing(b: &mut Bench<'_>, format: PixelFormat) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(format))];
    b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("pc_boxes", "pc_texels", &colors),
    )
}

/// How a format's texel is made from [`step`]'s four values, and read back.
#[derive(Clone, Copy)]
enum Texel {
    /// 64 codes of 255 a step.
    Codes,
    /// 256 codes of 1,023 a step.
    Tens,
    /// 16 a step.
    Whole,
    /// 0 or 1: an sRGB format's texel ([`dots`]).
    Linear,
}

fn formats(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [16, 8];
    const LEVELS: u32 = 4;
    use {Element as E, PixelFormat as P, Texel as T};
    for (name, format, texel, element, lanes) in [
        ("r8unorm", P::R8Unorm, T::Codes, E::U8, 1),
        ("rg8unorm", P::RG8Unorm, T::Codes, E::U8, 2),
        ("rgba8unorm", P::RGBA8Unorm, T::Codes, E::U8, 4),
        ("bgra8unorm", P::BGRA8Unorm, T::Codes, E::U8, 4),
        ("bgra8unorm-srgb", P::BGRA8UnormSRGB, T::Linear, E::U8, 4),
        ("rgb10a2unorm", P::RGB10A2Unorm, T::Tens, E::U32, 1),
        ("rg11b10float", P::RG11B10Float, T::Whole, E::U32, 1),
        ("r16float", P::R16Float, T::Whole, E::F16, 1),
        ("rgba16float", P::RGBA16Float, T::Whole, E::F16, 4),
        ("r32float", P::R32Float, T::Whole, E::F32, 1),
        ("rgba32float", P::RGBA32Float, T::Whole, E::F32, 4),
    ] {
        b.row(name, |b| {
            let spec = TargetSpec::read(format, SIZE).shaped(TargetShape::chain(LEVELS));
            let texture = b.target(&spec)?;
            let shown = [16, LEVELS];
            let shows = [
                b.target(&TargetSpec::read(format, shown))?,
                b.target(&TargetSpec::read(format, shown))?,
            ];
            let draws = drawing(b, format)?;
            let colors = [Some(ColorState::new(format))];
            let spec = RenderPipelineSpec::new("pc_boxes", "pc_levels", &colors);
            let reads = b.pipeline(FIXTURE, &spec)?;
            let mut sampler = SamplerSpec::new();
            sampler.mip_filter = SamplerMipFilter::Nearest;
            let sampler = b.sampler(&sampler)?;
            let whole = boxes(b, shown, &[Drawn::whole(shown, 0)])?;
            let mut work = Vec::new();
            for (turn, show) in (0u32..).zip(shows) {
                let made = |x: u32, y: u32| {
                    let value = |lane: u32| {
                        let step = step(x, y, turn + lane) as f32;
                        match texel {
                            Texel::Codes => 64.0 * step / 255.0,
                            Texel::Tens => 256.0 * step / 1023.0,
                            Texel::Whole => 16.0 * step,
                            Texel::Linear => dots(x, y, turn + lane) as f32,
                        }
                    };
                    [value(0), value(1), value(2), 1.0]
                };
                work.push(drawn(
                    b,
                    draws,
                    (texture, AttachmentPlace::BASE),
                    SIZE,
                    turn > 0,
                    made,
                )?);
                work.push(RenderWork::GenerateMipmaps(texture));
                let mut steps = vec![
                    RenderStep::Pipeline(reads),
                    RenderStep::FragmentTexture { texture, index: 0 },
                    RenderStep::FragmentSampler { sampler, index: 0 },
                ];
                steps.extend(at_once(whole, 1));
                let pass =
                    RenderPass::clearing(vec![PassColor::cleared(show, [0.0; 4])]).drawing(steps);
                work.push(RenderWork::Pass(pass));
            }
            b.render(&work)?;
            for (name, show) in ["read-first", "read-again"].into_iter().zip(shows) {
                b.shows_texels(name, show, shown, element, lanes)?;
            }
            for level in 0..LEVELS {
                shows_level(
                    b,
                    texture,
                    SIZE,
                    ReadAt::new(level, 0),
                    (element, lanes),
                    "",
                )?;
            }
            Ok(())
        });
    }
}

/// Emit the level, slice or plane `at` of `texture`, whose level 0 is of `size`.
fn shows_level(
    b: &mut Bench<'_>,
    texture: Handle,
    size: [u32; 2],
    at: ReadAt,
    (element, lanes): (Element, u32),
    of: &str,
) -> Result<(), Abort> {
    let size = size.map(|side| (side >> at.level).max(1));
    let bytes = b.texels_at(texture, (at, Plane::Whole), size, element, lanes)?;
    let name = format!("{of}level-{}", at.level);
    b.shows(&name, bytes, element, size[0] * lanes);
    Ok(())
}

/// The format of the slices.
const HALVES: PixelFormat = PixelFormat::RGBA16Float;

/// A texel of [`HALVES`] of place `of`.
fn halves(x: u32, y: u32, of: u32) -> [f32; 4] {
    [64 * step(x, y, of), 16 * (x + 8 * of), 16 * y, 64].map(|value| value as f32)
}

/// The format of the sizes.
const TENS: PixelFormat = PixelFormat::RGB10A2Unorm;

fn sizes(b: &mut Bench<'_>) {
    for (name, size, levels) in [
        ("5-by-7", [5, 7], 3),
        ("1-by-9", [1, 9], 4),
        ("3-by-3", [3, 3], 2),
        ("17-by-6", [17, 6], 5),
        ("12-by-10", [12, 10], 4),
    ] {
        b.row(name, |b| {
            let spec = TargetSpec::read(TENS, size).shaped(TargetShape::chain(levels));
            let texture = b.target(&spec)?;
            let draws = drawing(b, TENS)?;
            let pass = drawn(
                b,
                draws,
                (texture, AttachmentPlace::BASE),
                size,
                false,
                |x, y| {
                    let part = 96 * ((x / 2 + y / 2) % 2);
                    [48 * x, 48 * y, part, 1023].map(|code| code as f32 / 1023.0)
                },
            )?;
            b.render(&[pass, RenderWork::GenerateMipmaps(texture)])?;
            for level in 0..levels {
                let at = ReadAt::new(level, 0);
                shows_level(b, texture, size, at, (Element::U32, 1), "")?;
            }
            Ok(())
        });
    }
}

fn slices(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [8, 8];
    const LEVELS: u32 = 3;
    for (name, texture_type, slices, planes) in [
        ("array", TextureType::Type2DArray, 3, 1),
        ("cube", TextureType::Cube, 6, 1),
        ("volume", TextureType::Type3D, 1, 4),
    ] {
        b.row(name, |b| {
            let shape = TargetShape {
                texture_type,
                levels: LEVELS,
                array_length: match texture_type {
                    TextureType::Cube => 1,
                    _ => slices,
                },
                depth: planes,
            };
            let texture = b.target(&TargetSpec::read(HALVES, SIZE).shaped(shape))?;
            let draws = drawing(b, HALVES)?;
            let mut work = Vec::new();
            for at in 0..slices * planes {
                let place = match planes {
                    1 => AttachmentPlace::slice(at),
                    _ => AttachmentPlace::plane(at),
                };
                let texel = |x, y| halves(x, y, at);
                work.push(drawn(b, draws, (texture, place), SIZE, false, texel)?);
            }
            work.push(RenderWork::GenerateMipmaps(texture));
            b.render(&work)?;
            for level in 0..LEVELS {
                for at in 0..slices * (planes >> level).max(1) {
                    let place = ReadAt {
                        level,
                        slice: if planes == 1 { at } else { 0 },
                        depth_plane: if planes == 1 { 0 } else { at },
                    };
                    let of = format!("place-{at}-");
                    shows_level(b, texture, SIZE, place, (Element::F16, 4), &of)?;
                }
            }
            Ok(())
        });
    }
}

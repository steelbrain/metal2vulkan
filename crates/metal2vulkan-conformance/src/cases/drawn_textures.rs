//! `drawn-textures-*`: what later work reads of a texture that passes drew a part at a time, and
//! what a texture buffer's bytes read as in another format.
//!
//! - `drawn-textures-mip-chain`: each level of a chain drawn by a pass that samples the level above
//!   it through a view of that level alone, added to a clear of its own, twice over: the second
//!   round starts from other texels, in a command buffer of its own.
//! - `drawn-textures-cube-faces`: the faces of a cube and of a cube array, each cleared and drawn in
//!   part by a pass of its own, sampled by direction at two points a face.
//! - `drawn-textures-depth-slices`: the slices of a depth array, each cleared to a depth of its own
//!   and one of them drawn over, compared against references through a view of each slice.
//! - `drawn-textures-integer-samples`: `R16Uint` and `R32Uint` textures of 2 and 4 samples, each
//!   sample drawn a word of its own and read back by sample.
//! - `drawn-textures-texel-buffer-formats`: a texture buffer viewed in another format of its texel's
//!   size, read inside its texels and past them.
//!
//! Every color is a code or a half its format holds, each filter reads one texel, and each depth
//! lies apart from its references, so no answer rests on a device's rounding. The functions are the
//! owned fixtures `tob_renders`, `unk_cube_grad_lod`, `pdc_compare_clamp`, `rt6_samples`,
//! `wsm_samples` and `tbv_read_int`. Nothing here can fault a GPU: 16 by 16 texels at most, no loop,
//! each kernel's grid inside its buffers.

use crate::case::{Abort, Case, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    AttachmentPlace, Blend, ColorState, Dispatch, PassColor, PassDepth, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::TextureRequest;
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, CompareFunction, PixelFormat, PrimitiveType, TextureSwizzleChannels, TextureType,
    TextureUsage,
};

/// Every case of the family. The notices are of what a device's own filter may answer elsewhere:
/// every value here compares exactly.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(
            Scene::new("drawn-textures-mip-chain", mip_chain)
                .announcing(&[Degradation::PixelSamplerScaling]),
        ),
        Box::new(
            Scene::new("drawn-textures-cube-faces", cube_faces)
                .announcing(&[Degradation::CubeGradientFootprint]),
        ),
        Box::new(
            Scene::new("drawn-textures-depth-slices", depth_slices)
                .announcing(&[Degradation::RestrictedDepthRange]),
        ),
        Box::new(Scene::new(
            "drawn-textures-integer-samples",
            integer_samples,
        )),
        Box::new(Scene::new(
            "drawn-textures-texel-buffer-formats",
            texel_buffer_formats,
        )),
    ]
}

/// The functions that draw a rectangle, whose corners buffer 0 holds.
const RENDERS: &str = "tob_renders";
const RECT: &str = "tob_rect";
/// The vertices of a rectangle.
const CORNERS: u32 = 6;
const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];
const LEFT_HALF: [f32; 4] = [-1.0, -1.0, 0.0, 1.0];

/// A one-level, one-slice 2D view.
fn one_plane(format: PixelFormat, level: u32, slice: u32) -> ViewRequest {
    ViewRequest {
        call: ViewCall::LevelsSlices,
        format,
        texture_type: TextureType::Type2D,
        first_level: u64::from(level),
        level_count: 1,
        first_slice: u64::from(slice),
        slice_count: 1,
        swizzle: TextureSwizzleChannels::DEFAULT,
    }
}

// ---- A mip chain ---------------------------------------------------------------------------------

const CHAIN_SIDE: u32 = 16;
const CHAIN_LEVELS: u32 = 4;

/// Level 0's texels in round `round`: each its own code in red and green.
fn base_texels(round: u32) -> Vec<u8> {
    (0..CHAIN_SIDE * CHAIN_SIDE)
        .flat_map(|at| {
            let (x, y) = (at % CHAIN_SIDE, at / CHAIN_SIDE);
            [8 * x + round, 8 * y + round, 5 + 60 * round, 100].map(|code| code as u8)
        })
        .collect()
}

/// The codes the clear of level `level` adds to what its draw samples.
const fn step_codes(level: u32) -> [u32; 4] {
    [3 * level, 1, level, 10]
}

fn mip_chain(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    b.row("two-rounds", |b| {
        let added = Blend::added(BlendFactor::One, BlendFactor::One);
        let colors = [Some(ColorState::new(FORMAT).blended(added))];
        let pipeline = b.pipeline(
            RENDERS,
            &RenderPipelineSpec::new(RECT, "tob_sample", &colors),
        )?;
        let nearest = b.sampler(&SamplerSpec::new())?;
        let corners = b.floats(&WHOLE)?;
        let shape = TargetShape::chain(CHAIN_LEVELS);
        let chain = b.target(&TargetSpec::read(FORMAT, [CHAIN_SIDE; 2]).shaped(shape))?;
        let above: Vec<Handle> = (0..CHAIN_LEVELS - 1)
            .map(|level| b.view(chain, &one_plane(FORMAT, level, 0)))
            .collect::<Result<_, _>>()?;
        for round in 0..2 {
            let base = b.buffer(&base_texels(round))?;
            let mut work = vec![RenderWork::WriteTexture {
                from: base,
                offset: 0,
                row_pitch: 4 * CHAIN_SIDE,
                size: [CHAIN_SIDE; 2],
                texture: chain,
            }];
            work.extend((1..).zip(&above).map(|(level, above)| {
                let clear = step_codes(level).map(|code| f64::from(code) / 255.0);
                let color = PassColor::cleared(chain, clear).placed(AttachmentPlace::level(level));
                RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(corners, 0),
                    RenderStep::FragmentTexture {
                        texture: *above,
                        index: 0,
                    },
                    RenderStep::FragmentSampler {
                        sampler: nearest,
                        index: 0,
                    },
                    draw(PrimitiveType::Triangle, CORNERS),
                ]))
            }));
            b.render(&work)?;
            for level in 0..CHAIN_LEVELS {
                let size = TargetShape::level_size([CHAIN_SIDE; 2], level);
                let at = (ReadAt::new(level, 0), Plane::Whole);
                let texels = b.texels_at(chain, at, size, Element::U8, 4)?;
                let name = format!("round-{round}-level-{level}");
                b.shows(&name, texels, Element::U8, 4 * size[0]);
            }
        }
        Ok(())
    });
}

// ---- Cube faces ----------------------------------------------------------------------------------

const FACES: u32 = 6;
/// Added to a face's value where a draw covers it.
const COVERED: f32 = 0.5;

/// Buffer 0 of `unk_cube_grad_lod`: two directions through each face, off its center to either
/// side on both axes, then gradients of no length.
fn directions() -> Vec<f32> {
    let mut lanes = Vec::new();
    for off in [0.5, -0.5] {
        for face in 0..FACES as usize {
            let mut direction = [off; 4];
            direction[face / 2] = [1.0, -1.0][face % 2];
            direction[3] = 0.0;
            lanes.extend(direction);
        }
    }
    lanes.extend([0.0; 4 * 7]);
    lanes
}

fn cube_faces(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA16Float;
    const SIDE: u32 = 8;
    /// The cubes of the array, whose second the kernel samples.
    const CUBES: u32 = 2;
    b.row("two-points-a-face", |b| {
        let colors = [Some(ColorState::new(FORMAT))];
        let pipeline = b.pipeline(
            RENDERS,
            &RenderPipelineSpec::new(RECT, "tob_solid", &colors),
        )?;
        let corners = b.floats(&LEFT_HALF)?;
        let shaped = |texture_type, array_length| TargetShape {
            texture_type,
            array_length,
            ..TargetShape::chain(1)
        };
        let of = |shape| TargetSpec::read(FORMAT, [SIDE; 2]).shaped(shape);
        let cube = b.target(&of(shaped(TextureType::Cube, 1)))?;
        let array = b.target(&of(shaped(TextureType::CubeArray, CUBES)))?;
        let mut work = Vec::new();
        for (texture, slices, from) in [(cube, FACES, 0.0), (array, CUBES * FACES, 100.0)] {
            for slice in 0..slices {
                let value = from + (slice + 1) as f32;
                let covered = b.floats(&[value + COVERED, 0.0, 0.0, 1.0])?;
                let color = PassColor::cleared(texture, [f64::from(value), 0.0, 0.0, 1.0])
                    .placed(AttachmentPlace::slice(slice));
                work.push(RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(
                    vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::vertex_buffer(corners, 0),
                        RenderStep::fragment_buffer(covered, 0),
                        draw(PrimitiveType::Triangle, CORNERS),
                    ],
                )));
            }
        }
        let kernel = b.kernel("unk_cube_grad_lod", "unk_cube_grad_lod")?;
        let input = b.floats(&directions())?;
        // A `float4` a face: the cube's and the array's red at the first direction, then at the
        // second.
        let length = (FACES * 16) as usize;
        let into = b.zeroed(length)?;
        work.push(RenderWork::Dispatch(Dispatch {
            pipeline: kernel,
            buffers: vec![(input, 0), (into, 0)],
            textures: vec![cube, array],
            grid: [FACES, 1, 1],
            threads: [1, 1, 1],
        }));
        b.render(&work)?;
        let bytes = b.read(into, length)?;
        b.shows("sampled", bytes, Element::F32, 4);
        Ok(())
    });
}

// ---- Depth slices --------------------------------------------------------------------------------

fn depth_slices(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
    const SIDE: u32 = 8;
    /// Each slice's clear, and whether a rectangle at depth 0 is drawn over it.
    const SLICES: [(f64, bool); 4] = [(0.25, false), (0.5, false), (0.75, false), (1.0, true)];
    /// The references `sample_compare` and `gather_compare` take, passing where below the texel.
    const REFERENCES: [f32; 4] = [0.375, 0.625, 0.0, 0.0];
    b.row("compared-through-a-view-of-each", |b| {
        let depth_only = RenderPipelineSpec {
            fragment: None,
            ..RenderPipelineSpec::new(RECT, "tob_solid", &[]).depth_stencil(Some(DEPTH), None)
        };
        let casts = b.pipeline(RENDERS, &depth_only)?;
        let mut state = DepthStencilDescriptor::default();
        state.depth_compare_function = CompareFunction::Always;
        state.depth_write_enabled = true;
        let state = b.depth_state(&state)?;
        let corners = b.floats(&WHOLE)?;
        let shape = TargetShape::array(SLICES.len() as u32);
        let depths = b.target(&TargetSpec::read(DEPTH, [SIDE; 2]).shaped(shape))?;
        let colors = [Some(ColorState::new(COLOR))];
        let spec = RenderPipelineSpec::new("pdc_vertex", "pdc_constexpr", &colors);
        let compares = b.pipeline("pdc_compare_clamp", &spec)?;
        let references = b.floats(&REFERENCES)?;
        let mut work: Vec<_> = (0..)
            .zip(SLICES)
            .map(|(slice, (clear, drawn))| {
                let mut depth = PassDepth::cleared(depths, clear);
                depth.place = AttachmentPlace::slice(slice);
                let steps = vec![
                    RenderStep::Pipeline(casts),
                    RenderStep::DepthStencilState(state),
                    RenderStep::vertex_buffer(corners, 0),
                    draw(PrimitiveType::Triangle, CORNERS),
                ];
                RenderWork::Pass(
                    RenderPass::clearing(Vec::new())
                        .with_depth(depth)
                        .drawing(if drawn { steps } else { Vec::new() }),
                )
            })
            .collect();
        let mut targets = Vec::new();
        for slice in 0..SLICES.len() as u32 {
            let view = b.view(depths, &one_plane(DEPTH, 0, slice))?;
            let target = b.target(&TargetSpec::plain(COLOR, [2, 2]))?;
            let color = PassColor::cleared(target, [0.0; 4]);
            work.push(RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(
                vec![
                    RenderStep::Pipeline(compares),
                    RenderStep::FragmentTexture {
                        texture: view,
                        index: 0,
                    },
                    RenderStep::fragment_buffer(references, 0),
                    draw(PrimitiveType::Triangle, 3),
                ],
            )));
            targets.push(target);
        }
        b.render(&work)?;
        for (slice, target) in targets.into_iter().enumerate() {
            b.shows_texels(&format!("slice-{slice}"), target, [2, 2], Element::U8, 4)?;
        }
        Ok(())
    });
}

// ---- Integer samples -----------------------------------------------------------------------------

fn integer_samples(b: &mut Bench<'_>) {
    const SIDE: u32 = 4;
    for (format, entry, texel) in [
        (PixelFormat::R16Uint, "rt6_fill_r16uint", 2),
        (PixelFormat::R32Uint, "rt6_fill_r32uint", 4),
    ] {
        for samples in [2, 4] {
            b.row(&format!("{format:?}-by-{samples}"), |b| {
                let count = SIDE * SIDE * samples;
                // Each sample's word, the format's highest first.
                let bytes: Vec<u8> = (0..count)
                    .map(|at| u32::MAX.wrapping_sub(at.wrapping_mul(0x1234_5679)))
                    .flat_map(|word| word.to_le_bytes().into_iter().take(texel))
                    .collect();
                let values = b.buffer(&bytes)?;
                let shape = b.words(&[SIDE, samples])?;
                let colors = [Some(ColorState::new(format))];
                let mut spec = RenderPipelineSpec::new("rt6_fill_vertex", entry, &colors);
                spec.samples = samples;
                let pipeline = b.pipeline("rt6_samples", &spec)?;
                let target =
                    b.target(&TargetSpec::read(format, [SIDE; 2]).multisampled(samples))?;
                let kernel = b.kernel("wsm_samples", "wsm_read_u")?;
                let length = (count * 4) as usize;
                let into = b.zeroed(length)?;
                let color = PassColor::cleared(target, [7.0, 0.0, 0.0, 0.0]);
                b.render(&[
                    RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::fragment_buffer(values, 0),
                        RenderStep::fragment_buffer(shape, 1),
                        draw(PrimitiveType::Triangle, 3),
                    ])),
                    RenderWork::Dispatch(Dispatch {
                        pipeline: kernel,
                        buffers: vec![(into, 0)],
                        textures: vec![target],
                        grid: [SIDE, SIDE, 1],
                        threads: [1, 1, 1],
                    }),
                ])?;
                let bytes = b.read(into, length)?;
                b.shows("samples", bytes, Element::U32, SIDE * samples);
                Ok(())
            });
        }
    }
}

// ---- A texture buffer in another format ----------------------------------------------------------

fn texel_buffer_formats(b: &mut Bench<'_>) {
    const TEXELS: u32 = 8;
    /// The threads, each of which reads one texel: the last two past the width.
    const THREADS: u32 = TEXELS + 2;
    for (name, parent, view) in [
        (
            "rgba8sint-of-rgba8unorm",
            PixelFormat::RGBA8Unorm,
            PixelFormat::RGBA8Sint,
        ),
        (
            "r32sint-of-rgba8unorm",
            PixelFormat::RGBA8Unorm,
            PixelFormat::R32Sint,
        ),
        (
            "r32sint-of-r32float",
            PixelFormat::R32Float,
            PixelFormat::R32Sint,
        ),
    ] {
        b.row(name, |b| {
            texel_buffer_viewed(b, parent, view, [TEXELS, THREADS])
        });
    }
}

fn texel_buffer_viewed(
    b: &mut Bench<'_>,
    parent: PixelFormat,
    view: PixelFormat,
    [texels, threads]: [u32; 2],
) -> Result<(), Abort> {
    let length = texels * 4;
    let bytes: Vec<u8> = (0..length).map(|at| (at * 31 + 21) as u8).collect();
    let buffer = b.buffer(&bytes)?;
    let request =
        TextureRequest::texel_buffer(parent.as_raw(), texels, buffer, 0, u64::from(length))
            .used(TextureUsage::SHADER_READ.union(TextureUsage::PIXEL_FORMAT_VIEW));
    let texture = b.texture(&request)?;
    let request = ViewRequest {
        call: ViewCall::PixelFormat,
        texture_type: TextureType::TextureBuffer,
        ..one_plane(view, 0, 0)
    };
    let view = b.view(texture, &request)?;
    let kernel = b.kernel("tbv_read_int", "tbv_read_int")?;
    let length = (threads * 16) as usize;
    let into = b.zeroed(length)?;
    b.render(&[RenderWork::Dispatch(Dispatch {
        pipeline: kernel,
        buffers: vec![(into, 0)],
        textures: vec![view],
        grid: [threads, 1, 1],
        threads: [1, 1, 1],
    })])?;
    let bytes = b.read(into, length)?;
    b.shows("texels", bytes, Element::I32, 4);
    Ok(())
}

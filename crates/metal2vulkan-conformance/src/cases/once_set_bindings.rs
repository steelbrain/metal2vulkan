//! Private calls of a render encoder that do what one or two of its public ones do.
//!
//! - `private-calls-of-a-render-encoder`: `setFragmentTexture:atTextureIndex:samplerState:
//!   atSamplerIndex:`, whose texture and sampler lie at indices of their own, and which leaves
//!   the pair another call bound alone; and `setDepthClipModeSPI:`, under which a triangle before
//!   or past the depth range is dropped or drawn, from the next draw on.
//!
//! Every device takes one path. The samples lie at texels' centres.
//!
//! # Why this family is safe
//!
//! At most three triangles over 8 by 4 pixels a pass.

use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    DepthClipMode, PixelFormat, PrimitiveType, SamplerAddressMode, SamplerMinMagFilter,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("private-calls-of-a-render-encoder", calls)
        .announcing(&[Degradation::PixelSamplerScaling])]
}

const FIXTURE: &str = "once_set_bindings";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SIZE: [u32; 2] = [8, 4];
const SIDE: u32 = 4;

/// A step that binds `texture` and `sampler` by one call.
fn at_once(texture: Handle, texture_index: u32, sampler: Handle, sampler_index: u32) -> RenderStep {
    RenderStep::FragmentTextureSampled {
        texture,
        texture_index,
        sampler,
        sampler_index,
    }
}

/// A triangle over the whole target, `depth` deep.
fn over_all(depth: f32) -> [RenderStep; 2] {
    let bytes = depth.to_le_bytes().to_vec();
    [
        RenderStep::VertexBytes { bytes, index: 0 },
        draw(PrimitiveType::Triangle, 3),
    ]
}

/// A texture of `texels`.
fn filled(b: &mut Bench<'_>, texels: &[u8]) -> Result<Handle, Abort> {
    let texture = b.target(&TargetSpec::read(FORMAT, [SIDE; 2]))?;
    let from = b.buffer(texels)?;
    b.render(&[RenderWork::WriteTexturePlane {
        from,
        offset: 0,
        row_pitch: 4 * SIDE,
        size: [SIDE; 2],
        texture,
        plane: Plane::Whole,
        at: ReadAt::BASE,
    }])?;
    Ok(texture)
}

/// What a pass of `steps` leaves of a new target, cleared to a grey.
fn drawn(b: &mut Bench<'_>, name: &str, steps: Vec<RenderStep>) -> Result<(), Abort> {
    let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let color = PassColor::cleared(target, [0.2, 0.2, 0.2, 1.0]);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![color]).drawing(steps),
    )])?;
    b.shows_texels(name, target, SIZE, Element::U8, 4)
}

fn calls(b: &mut Bench<'_>) {
    let colors = [Some(ColorState::new(FORMAT))];
    b.row("a-texture-and-a-sampler", |b| {
        let mut textures = Vec::new();
        for of in 0..3u8 {
            let texels: Vec<u8> = (0..SIDE * SIDE)
                .flat_map(|at| [16 * at as u8, 64 * of, 255 - 16 * at as u8, 255])
                .collect();
            textures.push(filled(b, &texels)?);
        }
        let mut sampler =
            |mode| b.sampler(&SamplerSpec::filtered(SamplerMinMagFilter::Nearest).addressed(mode));
        let clamped = sampler(SamplerAddressMode::ClampToEdge)?;
        let repeated = sampler(SamplerAddressMode::Repeat)?;
        let state = b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("osb_vertex", "osb_two", &colors),
        )?;
        let pairs = [
            RenderStep::Pipeline(state),
            at_once(textures[0], 1, clamped, 3),
            at_once(textures[1], 4, repeated, 0),
        ];
        let mut steps = pairs.to_vec();
        steps.extend(over_all(0.5));
        drawn(b, "two-pairs", steps)?;
        let mut steps = pairs.to_vec();
        steps.push(at_once(textures[2], 1, repeated, 3));
        steps.extend(over_all(0.5));
        drawn(b, "one-pair-again", steps)?;
        let mut steps = pairs.to_vec();
        steps.push(RenderStep::FragmentSampler {
            sampler: clamped,
            index: 0,
        });
        steps.extend(over_all(0.5));
        drawn(b, "a-sampler-behind-them", steps)
    });
    b.row("a-clip-mode", |b| {
        let state = b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("osb_vertex", "osb_solid", &colors),
        )?;
        let colored = |color: [f32; 4], depth: f32| {
            let bytes = color.iter().flat_map(|c| c.to_le_bytes()).collect();
            let [placed, draws] = over_all(depth);
            [RenderStep::FragmentBytes { bytes, index: 0 }, placed, draws]
        };
        let (red, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
        let (clip, clamp) = (DepthClipMode::Clip, DepthClipMode::Clamp);
        for (name, modes, depth) in [
            ("clipped-past-the-range", [clip, clip], 1.5),
            ("clamped-past-the-range", [clamp, clamp], 1.5),
            ("clamped-before-the-range", [clamp, clamp], -0.5),
            ("clamped-then-clipped", [clamp, clip], 1.5),
            ("clipped-then-clamped", [clip, clamp], 1.5),
        ] {
            let mut steps = vec![RenderStep::Pipeline(state)];
            for (mode, color) in modes.into_iter().zip([red, blue]) {
                steps.push(RenderStep::DepthClipPrivately(mode));
                steps.extend(colored(color, depth));
            }
            drawn(b, name, steps)?;
        }
        Ok(())
    });
}

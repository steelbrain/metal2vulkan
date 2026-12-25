//! Functions that hold their textures in a structure and fill as many of its members as they are
//! made for.
//!
//! A program that lays pictures over one another keeps them so, and a function constant says how
//! many there are. The other members hold the null texture. The code that reads them is there all
//! the same, behind a count the program binds.
//!
//! - `layers-a-function-is-made-without`: a kernel samples, gathers and reads the second layer,
//!   through a sampler at a slot, one the shader states and one an argument buffer names, and asks
//!   which members are null; a fragment function lays the second over the first at the level its draw
//!   works out. Each is made with the second picture and without it.
//!
//! No read of the null texture runs: Metal answers one with nothing it promises (on an Apple M3 Max
//! zeros in a kernel, and in a fragment function a pixel of zeros whatever else it adds). Every
//! device takes this path.
//!
//! # Why this family is safe
//!
//! One thread, or one triangle over 8 by 8 pixels, reads two textures of 8 by 8 texels.

use crate::case::{Abort, ArgumentSlot, SamplerSpec};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, SamplerMinMagFilter};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("layers-a-function-is-made-without", layers).announcing(&[
            Degradation::ArgumentPixelSamplerScaling,
            Degradation::DeviceInterpolation,
            Degradation::PixelSamplerScaling,
        ]),
    ]
}

const FIXTURE: &str = "nil_layers";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SIDE: u32 = 8;
/// The kernel's answers.
const READS: usize = 8;

/// A picture whose channels are 0 or 1, by `turn` another one.
fn picture(b: &mut Bench<'_>, turn: u32) -> Result<crate::case::Handle, Abort> {
    let texture = b.target(&TargetSpec::read(FORMAT, [SIDE; 2]).unrendered())?;
    let texels: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|at| {
            let (x, y) = (at % SIDE, at / SIDE);
            [x + turn, y, x / 2 + y + turn, x * y + 1].map(|n| if n % 2 == 0 { 0 } else { 255 })
        })
        .collect();
    let from = b.buffer(&texels)?;
    b.render(&[RenderWork::WriteTexturePlane {
        from,
        offset: 0,
        row_pitch: SIDE * 4,
        size: [SIDE; 2],
        texture,
        plane: Plane::Whole,
        at: ReadAt::default(),
    }])?;
    Ok(texture)
}

fn layers(b: &mut Bench<'_>) {
    for (name, second) in [("one-layer", false), ("two-layers", true)] {
        let constants = [ConstantValue::bool_at(0, second)];
        b.row(&format!("a-kernel/{name}"), |b| {
            let pipeline = b.kernel_with(FIXTURE, "nl_read", &constants)?;
            let spec = SamplerSpec::filtered(SamplerMinMagFilter::Nearest);
            let sampler = b.sampler(&spec)?;
            let named = b.sampler(&spec.for_argument_buffer())?;
            let kept = b.arguments(&[ArgumentSlot::Sampler(named)])?;
            let out = b.zeroed(16 * READS)?;
            let mut steps = vec![
                ComputeStep::Pipeline(pipeline),
                ComputeStep::Sampler { sampler, index: 0 },
                ComputeStep::Texture {
                    texture: picture(b, 0)?,
                    index: 0,
                },
            ];
            if second {
                let texture = picture(b, 1)?;
                steps.push(ComputeStep::Texture { texture, index: 1 });
            }
            let count = b.words(&[1 + u32::from(second)])?;
            for (index, buffer) in [(0, out), (1, kept), (2, count)] {
                steps.push(ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index,
                });
            }
            steps.push(ComputeStep::DispatchThreads {
                grid: [1; 3],
                threads: [1; 3],
            });
            b.compute(&steps)?;
            let read = b.read(out, 16 * READS)?;
            b.shows("reads", read, Element::F32, 4);
            Ok(())
        });
        b.row(&format!("a-draw/{name}"), |b| {
            let target = b.target(&TargetSpec::read(PixelFormat::RGBA32Float, [SIDE; 2]))?;
            let colors = [Some(ColorState::new(PixelFormat::RGBA32Float))];
            let spec = RenderPipelineSpec::of(
                StageFunction::named("nl_vertex"),
                Some(StageFunction::named("nl_drawn").specialized(&constants)),
                &colors,
            );
            let nearest = SamplerSpec::filtered(SamplerMinMagFilter::Nearest);
            let mut steps = vec![
                RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                RenderStep::FragmentSampler {
                    sampler: b.sampler(&nearest)?,
                    index: 0,
                },
                RenderStep::FragmentTexture {
                    texture: picture(b, 0)?,
                    index: 0,
                },
                RenderStep::fragment_buffer(b.words(&[1 + u32::from(second)])?, 2),
            ];
            if second {
                let texture = picture(b, 1)?;
                steps.push(RenderStep::FragmentTexture { texture, index: 1 });
            }
            steps.push(draw(PrimitiveType::Triangle, 3));
            let color = PassColor::cleared(target, [0.5; 4]);
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![color]).drawing(steps),
            )])?;
            b.shows_texels("drawn", target, [SIDE; 2], Element::F32, 4)
        });
    }
}

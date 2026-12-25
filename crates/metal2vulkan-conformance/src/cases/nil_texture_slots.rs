//! `nil-texture-slots`: a draw whose vertex and fragment functions read a texture slot no texture
//! was ever bound at.
//!
//! The Metal Shading Language Specification (section 6.13.18, Null Texture Functions) leaves the
//! value of a member function of a null texture undefined, so what those reads answer is not
//! compared. What is: the command buffer completes, and the rest of both functions answers as it
//! does beside bound slots. The owned fixture `nil_slots` samples, reads and measures slot 0, then
//! reads and measures the live textures of an argument buffer, in one vertex and one pixel, each
//! into a record of its own; the last of those textures' probe and the stage's own word are the
//! case's sites, and the target is the fragment function's colour throughout.
//!
//! Nothing here can fault a GPU: one triangle over 4 by 4 pixels, no loop, every buffer bound.

use crate::allowance::Allowance;
use crate::case::{made, Abort, ArgumentSlot, Case, Handle, Input, MetalSource, SamplerSpec, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StepResource, TargetSpec,
};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites};
use metal2vulkan::metal::{PixelFormat, RenderStages, ResourceUsage};

use super::extended_range_targets::program;

/// The owned fixture and its functions.
const FIXTURE: &str = "nil_slots";
const VERTEX: &str = "nil_vertex";
const FRAGMENT: &str = "nil_fragment";

/// The texture's side, and the target's.
const SIDE: u32 = 4;

/// Bytes of a stage's record, and the place in it of what is compared.
const RECORD: u32 = 80 * 4;
const LIVE: u32 = 4 * 11 * 4;

/// The live texture's every texel.
const TEXEL: [f32; 4] = [0.25, -3.0, 1.0e6, 0.5];

const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];

fn texels() -> Vec<u8> {
    let texel: Vec<u8> = TEXEL.into_iter().flat_map(f32::to_le_bytes).collect();
    texel.repeat((SIDE * SIDE) as usize)
}

fn target() -> TargetSpec {
    TargetSpec::plain(PixelFormat::RGBA8Unorm, [SIDE; 2])
}

/// What the pass names.
#[derive(Clone, Copy)]
struct Bound {
    pipeline: Handle,
    target: Handle,
    sampler: Handle,
    texture: Handle,
    arguments: Handle,
    out: Handle,
}

/// The pass: every argument of both functions but the texture at slot 0.
fn pass(bound: Bound) -> RenderPass {
    let (sampler, index) = (bound.sampler, 0);
    let mut steps = vec![
        RenderStep::Pipeline(bound.pipeline),
        RenderStep::VertexSampler { sampler, index },
        RenderStep::FragmentSampler { sampler, index },
        RenderStep::UseResourceInStages {
            resource: StepResource::Texture(bound.texture),
            usage: ResourceUsage::READ,
            stages: RenderStages::VERTEX | RenderStages::FRAGMENT,
        },
    ];
    for (buffer, index) in [(bound.arguments, 1), (bound.out, 2)] {
        steps.push(RenderStep::vertex_buffer(buffer, index));
        steps.push(RenderStep::fragment_buffer(buffer, index));
    }
    steps.push(RenderStep::triangle());
    RenderPass::clearing(vec![PassColor::cleared(bound.target, [1.0; 4])]).drawing(steps)
}

/// The case.
pub struct NilTextureSlots;

impl Case for NilTextureSlots {
    fn name(&self) -> &'static str {
        "nil-texture-slots"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every value still compares exactly.
        (super::usage_flags::HANDLE_NOTICES.iter())
            .map(|kind| crate::replay::notice_allowance(kind.code()))
            .collect()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Fixture::new(FIXTURE).shaders(&[VERTEX, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Fixture::new(FIXTURE).inputs()?;
        let zero = Handle(0);
        let bound = Bound {
            pipeline: zero,
            target: zero,
            sampler: zero,
            texture: zero,
            arguments: zero,
            out: zero,
        };
        let pipeline = RenderPipelineSpec::new(VERTEX, FRAGMENT, &COLORS);
        inputs.extend([
            Input::bytes("pipeline", &pipeline.words()),
            Input::bytes("target", &target().words()),
            Input::bytes("texels", &texels()),
            Input::bytes("pass", &pass(bound).words()),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        let pipeline = RenderPipelineSpec::new(VERTEX, FRAGMENT, &COLORS);
        let pipeline = side.render_pipeline(library, &pipeline);
        let pipeline = made(sites, "pipeline", pipeline)?;
        let sampler = made(sites, "sampler", side.sampler(&SamplerSpec::new()))?;
        let texels = texels();
        let upload = [Upload::level_0([SIDE; 2], SIDE * 16, SIDE, &texels)];
        let request = TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), SIDE, SIDE);
        let texture = side.texture(&request.loaded(&upload));
        let texture = made(sites, "texture", texture)?;
        let slots = [0; 4].map(|_| ArgumentSlot::Texture(texture));
        let arguments = made(sites, "argument-buffer", side.argument_buffer(&slots))?;
        let out = made(sites, "records", side.zeroed_buffer(2 * RECORD as usize))?;
        let target = made(sites, "target", side.target(&target()))?;
        let pitch = SIDE * 4;
        let level = (pitch * SIDE) as usize;
        let into = made(sites, "read", side.zeroed_buffer(level))?;
        let bound = Bound {
            pipeline,
            target,
            sampler,
            texture,
            arguments,
            out,
        };
        let work = [
            RenderWork::Pass(pass(bound)),
            RenderWork::ReadTexture {
                texture: target,
                into,
                offset: 0,
                row_pitch: pitch,
                size: [SIDE; 2],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
        ];
        let outcome = made(sites, "render", side.render(&work))?;
        program(sites, "program", &outcome, &work);
        for (at, stage) in ["vertex", "fragment"].into_iter().enumerate() {
            let offset = u64::from(at as u32 * RECORD + LIVE);
            let length = u64::from(RECORD - LIVE);
            let bytes = side.read_buffer(out, offset, length as usize);
            let bytes = made(sites, &format!("{stage}-read-back"), bytes)?;
            let layout = ByteLayout::buffer(offset, length, Element::U32);
            sites.push(Node::leaf(stage, Observed::bytes(bytes, layout)));
        }
        let bytes = made(sites, "texels-read-back", side.read_buffer(into, 0, level))?;
        let layout = ByteLayout::image(
            Aspect::Color,
            [SIDE; 2],
            Element::U8,
            pitch,
            pitch,
            Gaps::Compared,
        );
        sites.push(Node::leaf("texels", Observed::bytes(bytes, layout)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;
    use crate::transcript::Value;

    /// Metal's recording: both functions read the live texture beside the empty slot, and every
    /// pixel holds the fragment function's colour.
    #[test]
    fn metal_ran_the_rest_of_both_functions() {
        let root = only_outcome("nil-texture-slots").root;
        let bytes = |site: &str| match root.child(site).map(|node| &node.observed.value) {
            Some(Value::Bytes(bytes)) => bytes.clone(),
            _ => panic!("{site} holds no bytes"),
        };
        for (site, stage) in [("vertex", 1), ("fragment", 3)] {
            let mut want = vec![0u32; ((RECORD - LIVE) / 4) as usize];
            want[4..8].copy_from_slice(&TEXEL.map(f32::to_bits));
            want[8..11].copy_from_slice(&[SIDE, SIDE, 1]);
            want[72 - 44] = stage;
            let want: Vec<u8> = want.into_iter().flat_map(u32::to_le_bytes).collect();
            assert_eq!(bytes(site), want, "{site}");
        }
        assert_eq!(bytes("texels"), [0, 255, 0, 255].repeat(16));
    }
}

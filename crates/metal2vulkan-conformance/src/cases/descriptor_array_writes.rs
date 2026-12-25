//! `descriptor-array-writes`: render pipelines whose descriptor's arrays are written by assignment
//! (`setObject:atIndexedSubscript:`), each checked by what a draw under it does.
//!
//! Metal's headers say of `MTLRenderPipelineColorAttachmentDescriptorArray` that an assignment
//! copies its object and that nil puts the entry back to its defaults; the vertex descriptor's two
//! arrays take the same call. [`RenderPipelineSpec::assigning_arrays`] is the order of calls: every
//! entry is given another value, then nil, then its object, and the object is changed after it is
//! assigned. The vertex descriptor is given entries of two slots no function reads, then `reset`.
//!
//! | row | the arrays | what is read |
//! |---|---|---|
//! | `fetched` | `MTLVertexDescriptor`'s `attributes` and `layouts` | the words four vertices fetched at a stride of 8 |
//! | `blended` | `colorAttachments` 0, with a write mask and a separate blend, and 1, left at nil | the texels of an `RGBA8Unorm` target |
//!
//! An array that kept the first value, that dropped what was assigned or that saw the later change
//! gives another stride, another mask or no pipeline for the pass. The blend subtracts whole
//! 255ths, so nothing here rests on rounding. Nothing here can fault a GPU: one draw a pass and no
//! loop.

use crate::case::{made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, TargetSpec, VertexAttribute, VertexBufferLayout, VertexLayout,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites};
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, PixelFormat, PrimitiveType, VertexFormat,
};

use super::extended_range_targets::program;

/// The owned fixture whose vertex function writes `(attribute 0, vertex id)` a vertex.
const FETCH: &str = "icb_render_stride_template";

/// The owned fixture of a full-screen triangle and a fragment that answers `colors[i] * ones[i]`.
const DRAW: &str = "xrb_computed";
const VERTEX: &str = "xrb_computed_vertex";
const FRAGMENT: &str = "xrb_computed_float";

/// The attribute, and the layout it is fetched under.
const ATTRIBUTES: [VertexAttribute; 1] = [VertexAttribute::new(0, VertexFormat::UInt, 0, 1)];
const LAYOUTS: [VertexBufferLayout; 1] = [VertexBufferLayout::per_vertex(1, 8)];
const VERTICES: u32 = 4;

/// The target's side.
const SIDE: u32 = 4;

/// The target's clear and the fragment's colour, in 255ths.
const CLEAR: [f64; 4] = [153.0, 204.0, 255.0, 51.0];
const DRAWN: [f32; 4] = [102.0, 51.0, 204.0, 153.0];

/// Attachment 0: green kept, the destination less the source, and the larger alpha.
const COLOR: ColorState = ColorState::new(PixelFormat::RGBA8Unorm)
    .masked(
        ColorWriteMask::RED
            .union(ColorWriteMask::BLUE)
            .union(ColorWriteMask::ALPHA),
    )
    .blended(Blend::separate(
        (
            BlendFactor::One,
            BlendFactor::One,
            BlendOperation::ReverseSubtract,
        ),
        (BlendFactor::One, BlendFactor::One, BlendOperation::Max),
    ));

/// Attachment 1 is given a format and put back by nil.
const COLORS: [Option<ColorState>; 2] = [Some(COLOR), None];

fn fetch_spec() -> RenderPipelineSpec<'static> {
    let layout = VertexLayout::new(&ATTRIBUTES, &LAYOUTS);
    RenderPipelineSpec::converting(StageFunction::named(FETCH), layout).assigning_arrays()
}

fn blend_spec() -> RenderPipelineSpec<'static> {
    RenderPipelineSpec::new(VERTEX, FRAGMENT, &COLORS).assigning_arrays()
}

/// The attribute buffer's words.
fn words() -> Vec<u8> {
    (0x10u32..0x20).flat_map(u32::to_le_bytes).collect()
}

/// One `float4` a texel.
fn texels(value: [f32; 4]) -> Vec<u8> {
    let texel: Vec<u8> = value.into_iter().flat_map(f32::to_le_bytes).collect();
    texel.repeat((SIDE * SIDE) as usize)
}

fn target() -> TargetSpec {
    TargetSpec::plain(PixelFormat::RGBA8Unorm, [SIDE; 2])
}

/// The pass that fetches: the attributes `from`, the words into `out`.
fn fetch_pass([pipeline, from, out]: [Handle; 3]) -> RenderPass {
    RenderPass::sized([1, 1]).drawing(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(out, 0),
        RenderStep::vertex_buffer(from, 1),
        RenderStep::Draw {
            primitive: PrimitiveType::Point,
            first: 0,
            count: VERTICES,
            instances: 1,
        },
    ])
}

/// The pass that blends over the clear.
fn blend_pass([pipeline, target, colors, width, ones]: [Handle; 5]) -> RenderPass {
    let clear = CLEAR.map(|channel| channel / 255.0);
    RenderPass::clearing(vec![PassColor::cleared(target, clear)]).drawing(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(colors, 0),
        RenderStep::fragment_buffer(width, 1),
        RenderStep::fragment_buffer(ones, 2),
        RenderStep::triangle(),
    ])
}

/// The case.
pub struct DescriptorArrayWrites;

impl Case for DescriptorArrayWrites {
    fn name(&self) -> &'static str {
        "descriptor-array-writes"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Fixture::new(FETCH).shaders(&[FETCH])?;
        shaders.extend(Fixture::new(DRAW).shaders(&[VERTEX, FRAGMENT])?);
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for (label, fixture) in [("fetch", FETCH), ("draw", DRAW)] {
            inputs.extend(super::extended_range_targets::fixture_inputs(
                label, fixture,
            )?);
        }
        inputs.extend([
            Input::bytes("pipeline:fetched", &fetch_spec().words()),
            Input::bytes("pipeline:blended", &blend_spec().words()),
            Input::bytes("attributes", &words()),
            Input::bytes("colors", &texels(DRAWN.map(|channel| channel / 255.0))),
            Input::bytes("target", &target().words()),
            Input::bytes("pass:fetched", &fetch_pass([Handle(0); 3]).words()),
            Input::bytes("pass:blended", &blend_pass([Handle(0); 5]).words()),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fetch = Fixture::new(FETCH).library(side, sites, "library:fetch")?;
        let draw = Fixture::new(DRAW).library(side, sites, "library:draw")?;
        let fetched = side.render_pipeline(fetch, &fetch_spec());
        let fetched = made(sites, "pipeline:fetched", fetched)?;
        let blended = side.render_pipeline(draw, &blend_spec());
        let blended = made(sites, "pipeline:blended", blended)?;
        let from = made(sites, "attributes", side.buffer(&words()))?;
        let out_bytes = VERTICES as usize * 8;
        let out = made(sites, "out", side.zeroed_buffer(out_bytes))?;
        let drawn = side.buffer(&texels(DRAWN.map(|channel| channel / 255.0)));
        let drawn = made(sites, "colors", drawn)?;
        let ones = made(sites, "ones", side.buffer(&texels([1.0; 4])))?;
        let width = made(sites, "width", side.buffer(&SIDE.to_le_bytes()))?;
        let target = made(sites, "target", side.target(&target()))?;
        let pitch = SIDE * 4;
        let level = (pitch * SIDE) as usize;
        let into = made(sites, "read", side.zeroed_buffer(level))?;
        let work = [
            RenderWork::Pass(fetch_pass([fetched, from, out])),
            RenderWork::Pass(blend_pass([blended, target, drawn, width, ones])),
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
        let words = made(sites, "out-read-back", side.read_buffer(out, 0, out_bytes))?;
        let layout = ByteLayout::buffer(0, out_bytes as u64, Element::U32);
        sites.push(Node::leaf("fetched", Observed::bytes(words, layout)));
        let bytes = made(sites, "texels-read-back", side.read_buffer(into, 0, level))?;
        let layout = ByteLayout::image(
            Aspect::Color,
            [SIDE; 2],
            Element::U8,
            pitch,
            pitch,
            Gaps::Compared,
        );
        sites.push(Node::leaf("blended", Observed::bytes(bytes, layout)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;
    use crate::transcript::Value;

    /// Metal's recorded answers are those of the objects assigned: every second word at the
    /// attribute's stride, and the blend under the mask, not what the entries held before or what
    /// the objects became after.
    #[test]
    fn metal_kept_the_assigned_entries() {
        let root = only_outcome("descriptor-array-writes").root;
        let bytes = |site: &str| match root.child(site).map(|node| &node.observed.value) {
            Some(Value::Bytes(bytes)) => bytes.clone(),
            _ => panic!("{site} holds no bytes"),
        };
        let fetched: Vec<u8> = (0..VERTICES)
            .flat_map(|vertex| [0x10 + 2 * vertex, vertex])
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(bytes("fetched"), fetched);
        let [red, green, blue, alpha] = [153 - 102, 204, 255 - 204, 153];
        let texel: [u8; 4] = [red, green, blue, alpha];
        assert_eq!(bytes("blended"), texel.repeat((SIDE * SIDE) as usize));
    }
}

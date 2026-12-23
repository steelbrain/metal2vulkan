//! What a fragment function's `short4` output stores in signed-integer attachments: the values
//! themselves in one of 16-bit channels, and sign-extended in one of 32-bit channels.
//!
//! The owned fixture `signed_color`: `signed_color_v`'s full-screen triangle and
//! `narrow_signed_color_f`, which returns `short4(-1, 2, -3, x)` at the pixel's column `x`. One
//! case, a site a format, one pass and one pipeline each.
//!
//! Nothing here can fault a GPU: a target of 32 texels, one triangle, no buffer read.

use crate::case::{call, made, Abort, Case, Input, MetalSource, Side};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::PixelFormat;

use super::extended_range_targets::{fixture, fixture_inputs, not_read, program, shader_refs};

/// The texels of a target's one row.
const WIDTH: u32 = 32;

/// A target's format: its site's name, and its channels.
struct Format {
    name: &'static str,
    format: PixelFormat,
    element: Element,
    channels: u32,
}

impl Format {
    /// The bytes of a target's row.
    fn pitch(&self) -> u32 {
        WIDTH * self.texel_bytes()
    }

    fn texel_bytes(&self) -> u32 {
        self.element.size() * self.channels
    }

    /// The layout the stored texels are compared under: a row a texel, so the element a diff names
    /// is the texel and the channel in it.
    fn layout(&self) -> ByteLayout {
        ByteLayout {
            region: Region::Texture {
                level: 0,
                slice: 0,
                aspect: Aspect::Color,
                sample: 0,
                origin: [0, 0, 0],
                size: [WIDTH, 1, 1],
            },
            element: self.element,
            row_offset: 0,
            row_elements: self.channels,
            row_pitch: self.texel_bytes(),
            rows: WIDTH,
            image_pitch: self.pitch(),
            images: 1,
            gaps: Gaps::Ignored,
        }
    }
}

/// A case: one fragment function drawn into a target of each format.
pub struct IntegerColorOutputs {
    name: &'static str,
    fixture: &'static str,
    vertex: &'static str,
    fragment: &'static str,
    formats: &'static [Format],
}

/// Every case of the family.
pub fn all() -> Vec<IntegerColorOutputs> {
    vec![IntegerColorOutputs {
        name: "integer-color-outputs-short",
        fixture: "signed_color",
        vertex: "signed_color_v",
        fragment: "narrow_signed_color_f",
        formats: &[
            Format {
                name: "rgba16i",
                format: PixelFormat::RGBA16Sint,
                element: Element::I16,
                channels: 4,
            },
            Format {
                name: "rgba32i",
                format: PixelFormat::RGBA32Sint,
                element: Element::I32,
                channels: 4,
            },
        ],
    }]
}

impl Case for IntegerColorOutputs {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(self.fixture, &[self.vertex, self.fragment])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("colors", self.fixture)?;
        for format in self.formats {
            let target = TargetSpec::read(format.format, [WIDTH, 1]);
            inputs.push(Input::bytes(
                format!("target:{}", format.name),
                &target.words(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = fixture(self.fixture, self.vertex)
            .loaded()
            .map_err(|why| not_read("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let mut work = Vec::new();
        let mut reads = Vec::new();
        for format in self.formats {
            let colors = [Some(ColorState::new(format.format))];
            let pipeline = made(
                sites,
                &format!("pipeline/{}", format.name),
                side.render_pipeline(
                    library,
                    &RenderPipelineSpec::new(self.vertex, self.fragment, &colors),
                ),
            )?;
            let target = made(
                sites,
                &format!("target/{}", format.name),
                side.target(&TargetSpec::read(format.format, [WIDTH, 1])),
            )?;
            let into = made(
                sites,
                &format!("buffer/texels/{}", format.name),
                side.zeroed_buffer(format.pitch() as usize),
            )?;
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                    .drawing(vec![RenderStep::Pipeline(pipeline), RenderStep::triangle()]),
            ));
            work.push(RenderWork::ReadTexture {
                texture: target,
                into,
                offset: 0,
                row_pitch: format.pitch(),
                size: [WIDTH, 1],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            reads.push((format, into));
        }
        let outcome = call(sites, "render", side.render(&work), |_| Value::Absent)?;
        program(sites, "program", &outcome, &work);
        let mut stored = Node::branch("stored", Vec::new());
        for (format, buffer) in reads {
            let bytes = call(
                sites,
                &format!("read-back/{}", format.name),
                side.read_buffer(buffer, 0, format.pitch() as usize),
                |_| Value::Absent,
            )?;
            stored = stored.with(Node::leaf(
                format.name,
                Observed::bytes(bytes, format.layout()),
            ));
        }
        sites.push(stored);
        Ok(())
    }
}

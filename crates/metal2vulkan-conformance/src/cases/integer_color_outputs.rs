//! What a fragment function's integer colour outputs store in integer attachments: one case an
//! output, a site a format, one pass and one pipeline each.
//!
//! - `integer-color-outputs-short`: a `short4` in signed-integer attachments, the values
//!   themselves in one of 16-bit channels, and sign-extended in one of 32-bit channels. The owned
//!   fixture `signed_color`: `signed_color_v`'s full-screen triangle and `narrow_signed_color_f`,
//!   which returns `short4(-1, 2, -3, x)` at the pixel's column `x`.
//! - `integer-color-outputs-wide`: a `uint4` or `int4` past the range of its attachment's
//!   channels, the words and the formats of [`super::integer_storage_writes`], whose fixture's
//!   `icw_color_uint` and `icw_color_int` return buffer 0's element at the pixel's column. The
//!   Metal shading language states no conversion for it; Vulkan leaves such a texel undefined.
//!
//! Nothing here can fault a GPU: targets of 32 texels, one triangle a pass, every fetch inside its
//! buffer.

use crate::case::{call, made, Abort, Case, Input, MetalSource, Side};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::transcript::{Element, Node, Observed, Sites, Value};
use metal2vulkan::metal::PixelFormat;

use super::extended_range_targets::{fixture, fixture_inputs, not_read, program, shader_refs};
use super::integer_storage_writes::{format, value_bytes, Format, FIXTURE, NARROW, WIDTH};

/// A `short4`'s targets.
const SIGNED: [Format; 2] = [
    format("rgba16i", PixelFormat::RGBA16Sint, true, Element::I16, 4),
    format("rgba32i", PixelFormat::RGBA32Sint, true, Element::I32, 4),
];

/// A case: a fragment function drawn into a target of each format.
pub struct IntegerColorOutputs {
    name: &'static str,
    fixture: &'static str,
    vertex: &'static str,
    /// The functions of unsigned and signed formats.
    fragments: [&'static str; 2],
    /// Buffer 0's bytes, where the functions read it.
    values: Option<Vec<u8>>,
    formats: &'static [Format],
}

/// Every case of the family.
pub fn all() -> Vec<IntegerColorOutputs> {
    vec![
        IntegerColorOutputs {
            name: "integer-color-outputs-short",
            fixture: "signed_color",
            vertex: "signed_color_v",
            fragments: ["narrow_signed_color_f"; 2],
            values: None,
            formats: &SIGNED,
        },
        IntegerColorOutputs {
            name: "integer-color-outputs-wide",
            fixture: FIXTURE,
            vertex: "icw_vertex",
            fragments: ["icw_color_uint", "icw_color_int"],
            values: Some(value_bytes()),
            formats: &NARROW,
        },
    ]
}

impl Case for IntegerColorOutputs {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let [unsigned, signed] = self.fragments;
        let mut entries = vec![self.vertex, unsigned, signed];
        entries.dedup();
        shader_refs(self.fixture, &entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("colors", self.fixture)?;
        if let Some(values) = &self.values {
            inputs.push(Input::bytes("buffer:0", values));
        }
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
        let values = match &self.values {
            Some(values) => Some(made(sites, "buffer/0", side.buffer(values))?),
            None => None,
        };
        let mut work = Vec::new();
        let mut reads = Vec::new();
        for format in self.formats {
            let colors = [Some(ColorState::new(format.format))];
            let pipeline = made(
                sites,
                &format!("pipeline/{}", format.name),
                side.render_pipeline(
                    library,
                    &RenderPipelineSpec::new(
                        self.vertex,
                        self.fragments[usize::from(format.signed)],
                        &colors,
                    ),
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
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            steps.extend(values.map(|buffer| RenderStep::FragmentBuffer {
                buffer,
                offset: 0,
                index: 0,
            }));
            steps.push(RenderStep::triangle());
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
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

//! Which vertex formats an attribute of each declared type takes, and what one reads through an
//! integer format of another width.
//!
//! - `formats-an-attribute-takes`: a vertex function whose one attribute is a `float4`, `half4`,
//!   `int4`, `uint4`, `short4` or `ushort4`, under every format of the SDK's table: whether Metal
//!   makes the pipeline state.
//! - `integers-read-by-another-width`: each integer format whose sign is the attribute's, read by
//!   an attribute of 32 bits and by one of 16, which holds a wider component's low bits.
//! - `attributes-stepped-by-instances`: two attributes of a buffer stepped once in one, two and
//!   three instances, from base instance 0 and 5, at a stride of 32 bytes and at ones past the
//!   strides many devices fetch at.
//! - `attributes-stepped-once-in-a-billion`: the two stepped once in 2^30 instances, so that each of
//!   three instances reads the first element.
//! - `attributes-of-a-buffer-the-function-reads`: a vertex function that takes its attributes from
//!   a buffer and reads words of the same buffer itself, at the same strides.
//!
//! The formats, their records and the codes these hold are [`crate::attribute_coding`]'s, so a
//! format the SDK adds joins both.
//!
//! # Why this family is safe
//!
//! The first case makes pipelines and draws nothing. The second draws twelve points a format, with
//! no rasterization, and each fetch lies inside a record. The third draws one point seven
//! times, the fourth one point three times, and the last seven points.

use crate::attribute_coding::{records, shape, stride, Coding, ROWS, SLOT};
use crate::render::{
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction, VertexAttribute,
    VertexBufferLayout, VertexLayout,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{IndexType, PrimitiveType, VertexFormat, VertexStepFunction};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("formats-an-attribute-takes", taken),
        Scene::new("integers-read-by-another-width", widths),
        Scene::new("attributes-stepped-by-instances", stepped),
        Scene::new("attributes-stepped-once-in-a-billion", stepped_rarely),
        Scene::new("attributes-of-a-buffer-the-function-reads", shared),
    ]
}

const FIXTURE: &str = "shader_programs/attribute_classes";
/// The buffer the attribute is fetched from.
const FROM: u32 = 1;

fn taken(b: &mut Bench<'_>) {
    for (name, function) in [
        ("float4", "ac_float4"),
        ("half4", "ac_half4"),
        ("int4", "ac_int4"),
        ("uint4", "ac_uint4"),
        ("short4", "ac_short4"),
        ("ushort4", "ac_ushort4"),
    ] {
        b.row(name, |b| {
            for &format in VertexFormat::ALL {
                if shape(format.name()).is_none() {
                    continue;
                }
                let attributes = [VertexAttribute::new(0, format, 0, FROM)];
                let layouts = [VertexBufferLayout::per_vertex(FROM, SLOT)];
                let layout = VertexLayout::new(&attributes, &layouts);
                let spec = RenderPipelineSpec::converting(StageFunction::named(function), layout);
                b.whether_made(&format!("{format:?}"), FIXTURE, &spec)?;
            }
            Ok(())
        });
    }
}

/// The SDK's integer formats of one sign.
fn integers(signed: bool) -> Vec<VertexFormat> {
    let of = |format: &VertexFormat| match shape(format.name()).map(|shape| shape.coding) {
        Some(Coding::Integer { signed: held, .. }) => held == signed,
        _ => false,
    };
    VertexFormat::ALL.iter().copied().filter(of).collect()
}

fn widths(b: &mut Bench<'_>) {
    for (name, function, signed) in [
        ("int4", "ac_int4", true),
        ("uint4", "ac_uint4", false),
        ("short4", "ac_short4", true),
        ("ushort4", "ac_ushort4", false),
    ] {
        b.row(name, |b| {
            let formats = integers(signed);
            let names: Vec<&str> = formats.iter().map(|format| format.name()).collect();
            let held = b.buffer(&records(&names))?;
            let bytes = 16 * ROWS;
            let out = b.zeroed(bytes * formats.len())?;
            let mut steps = vec![RenderStep::vertex_buffer(held, FROM)];
            for (at, &format) in (0u32..).zip(&formats) {
                let attributes = [VertexAttribute::new(0, format, SLOT * at, FROM)];
                let layouts = [VertexBufferLayout::per_vertex(FROM, stride(&names))];
                let layout = VertexLayout::new(&attributes, &layouts);
                let spec = RenderPipelineSpec::converting(StageFunction::named(function), layout);
                steps.extend([
                    RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                    RenderStep::VertexBuffer {
                        buffer: out,
                        offset: u64::from(at) * bytes as u64,
                        index: 0,
                    },
                    draw(PrimitiveType::Point, ROWS as u32),
                ]);
            }
            b.render(&[RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps))])?;
            let read = b.read(out, bytes * formats.len())?;
            let element = match signed {
                true => Element::I32,
                false => Element::U32,
            };
            for (format, words) in formats.iter().zip(read.chunks(bytes)) {
                b.shows(&format!("{format:?}"), words.to_vec(), element, 4);
            }
            Ok(())
        });
    }
}

fn stepped(b: &mut Bench<'_>) {
    const INSTANCES: u32 = 7;
    const BASES: [u32; 2] = [0, 5];
    /// An instance's record: the first attribute, then the second beside its number.
    const SHOWN: usize = 32;
    let held = (INSTANCES + BASES[1]) as usize;
    for bytes in [32u32, 4096, 8192] {
        for rate in 1..=3 {
            b.row(&format!("{bytes}-bytes/once-in-{rate}"), |b| {
                let mut elements = vec![0u8; bytes as usize * held];
                for (at, element) in elements.chunks_mut(bytes as usize).enumerate() {
                    let of = at as f32;
                    let floats = [of, of + 0.25, -of, 1.0].map(f32::to_le_bytes);
                    element[..16].copy_from_slice(floats.as_flattened());
                    element[16..20].copy_from_slice(&(1000 + at as u32).to_le_bytes());
                }
                let from = b.buffer(&elements)?;
                let indices = b.words(&[0])?;
                let attributes = [
                    VertexAttribute::new(0, VertexFormat::Float4, 0, FROM),
                    VertexAttribute::new(1, VertexFormat::UInt, 16, FROM),
                ];
                let layouts = [VertexBufferLayout {
                    step: VertexStepFunction::PerInstance,
                    rate,
                    ..VertexBufferLayout::per_vertex(FROM, bytes)
                }];
                let layout = VertexLayout::new(&attributes, &layouts);
                let spec = RenderPipelineSpec::converting(StageFunction::named("is_shown"), layout);
                let pipeline = b.pipeline("shader_programs/instance_steps", &spec)?;
                let length = SHOWN * held;
                let mut outs = Vec::new();
                let mut steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(from, FROM),
                ];
                for base_instance in BASES {
                    let out = b.zeroed(length)?;
                    outs.push(out);
                    steps.extend([
                        RenderStep::vertex_buffer(out, 0),
                        RenderStep::DrawIndexed {
                            primitive: PrimitiveType::Point,
                            count: 1,
                            index_type: IndexType::UInt32,
                            indices,
                            offset: 0,
                            instances: INSTANCES,
                            base_vertex: 0,
                            base_instance,
                        },
                    ]);
                }
                b.render(&[RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps))])?;
                for (base, out) in BASES.into_iter().zip(outs) {
                    let read = b.read(out, length)?;
                    b.shows(&format!("from-{base}"), read, Element::U32, 8);
                }
                Ok(())
            });
        }
    }
}

fn shared(b: &mut Bench<'_>) {
    const POINTS: u32 = 7;
    const SHOWN: usize = 32 * POINTS as usize;
    for bytes in [32u32, 4096, 8192] {
        b.row(&format!("{bytes}-bytes"), |b| {
            let words: Vec<u32> = (0..POINTS * bytes / 4).map(|at| at * 3 + 1).collect();
            let from = b.words(&words)?;
            let step = b.words(&[bytes / 4])?;
            let out = b.zeroed(SHOWN)?;
            let attributes = [
                VertexAttribute::new(0, VertexFormat::UShort4Normalized, 0, FROM),
                VertexAttribute::new(1, VertexFormat::UInt, 16, FROM),
            ];
            let layouts = [VertexBufferLayout::per_vertex(FROM, bytes)];
            let layout = VertexLayout::new(&attributes, &layouts);
            let spec = RenderPipelineSpec::converting(StageFunction::named("is_both"), layout);
            let steps = vec![
                RenderStep::Pipeline(b.pipeline("shader_programs/instance_steps", &spec)?),
                RenderStep::vertex_buffer(out, 0),
                RenderStep::vertex_buffer(from, FROM),
                RenderStep::vertex_buffer(step, 2),
                draw(PrimitiveType::Point, POINTS),
            ];
            b.render(&[RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps))])?;
            let read = b.read(out, SHOWN)?;
            b.shows("held", read, Element::U32, 8);
            Ok(())
        });
    }
}

fn stepped_rarely(b: &mut Bench<'_>) {
    const RATE: u32 = 1 << 30;
    const INSTANCES: u32 = 3;
    /// Bytes of an element, and of what an instance stores.
    const ELEMENT: u32 = 32;
    b.row("three-instances", |b| {
        let elements: Vec<u32> = (0..INSTANCES)
            .flat_map(|at| {
                let of = at as f32;
                let [x, y, z, w] = [of, of + 0.25, -of, 1.0].map(f32::to_bits);
                [x, y, z, w, 1000 + at, 0, 0, 0]
            })
            .collect();
        let from = b.words(&elements)?;
        let out = b.zeroed((ELEMENT * INSTANCES) as usize)?;
        let attributes = [
            VertexAttribute::new(0, VertexFormat::Float4, 0, FROM),
            VertexAttribute::new(1, VertexFormat::UInt, 16, FROM),
        ];
        let layouts = [VertexBufferLayout {
            step: VertexStepFunction::PerInstance,
            rate: RATE,
            ..VertexBufferLayout::per_vertex(FROM, ELEMENT)
        }];
        let layout = VertexLayout::new(&attributes, &layouts);
        let spec = RenderPipelineSpec::converting(StageFunction::named("is_shown"), layout);
        let steps = vec![
            RenderStep::Pipeline(b.pipeline("shader_programs/instance_steps", &spec)?),
            RenderStep::vertex_buffer(from, FROM),
            RenderStep::vertex_buffer(out, 0),
            RenderStep::Draw {
                primitive: PrimitiveType::Point,
                first: 0,
                count: 1,
                instances: INSTANCES,
            },
        ];
        b.render(&[RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps))])?;
        let read = b.read(out, (ELEMENT * INSTANCES) as usize)?;
        b.shows("instances", read, Element::U32, 8);
        Ok(())
    });
}

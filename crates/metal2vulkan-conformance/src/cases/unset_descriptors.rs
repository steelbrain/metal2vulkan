//! Pipelines whose vertex or stage input descriptor lays out buffers and sets no attribute.
//!
//! - `layouts-of-no-attribute`: Metal looks at a descriptor's layouts only where some attribute is
//!   set, so each of these makes its state, whatever the stride and the step its layouts give, and
//!   the function reads its own buffers and indices as with no descriptor. A vertex function of no
//!   buffer and one that reads buffer 0 itself, at the index a layout names, each draw a triangle
//!   under every such descriptor; a kernel writes its buffer. An attribute of the format `Invalid`
//!   is unset. Beside them the same functions under a descriptor that is right and that they never
//!   read, whose buffer the reflection lists as unused, where a layout alone lists none; and a
//!   post-tessellation function of no `[[stage_in]]`.
//!
//! A set attribute whose buffer has no layout, and a layout of a stride no set attribute names
//! beside one, end Metal's process, so no row states either.
//!
//! # Why this family is safe
//!
//! One triangle or four threads a row, whose functions read three vertices or write four words of a
//! buffer that holds them.

use crate::case::{Abort, Handle, StageInAttribute, StageInLayout, StageInput};
use crate::compute_pass::ComputeStep;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction,
    TargetSpec, TessellationState, VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element::{U32, U8};
use metal2vulkan::metal::{
    AttributeFormat, DataType, PixelFormat, PrimitiveType, StepFunction, VertexFormat,
    VertexStepFunction,
};

/// The case.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("layouts-of-no-attribute", unset)]
}

const SIZE: [u32; 2] = [4, 4];
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// A layout of buffer 0 stepped by `step` at `rate`.
const fn layout(stride: VertexStride, step: VertexStepFunction, rate: u32) -> VertexBufferLayout {
    VertexBufferLayout {
        index: 0,
        stride,
        step,
        rate,
    }
}

const FLOAT4: VertexAttribute = VertexAttribute::new(0, VertexFormat::Float4, 0, 0);
const UNSET: VertexAttribute = VertexAttribute::new(0, VertexFormat::Invalid, 0, 0);

/// The descriptors, each its row, its attributes and its layout.
#[rustfmt::skip]
const DESCRIPTORS: [(&str, &[VertexAttribute], &[VertexBufferLayout]); 8] = {
    use VertexStepFunction::{Constant, PerInstance, PerVertex};
    use VertexStride::{Bytes, Dynamic};
    [
        ("a-stride", &[], &[layout(Bytes(28), PerVertex, 1)]),
        ("by-instance", &[], &[layout(Bytes(28), PerInstance, 1)]),
        ("a-dynamic-stride", &[], &[layout(Dynamic, PerVertex, 1)]),
        ("a-constant-step-at-a-rate", &[], &[layout(Bytes(28), Constant, 1)]),
        ("a-stride-of-no-words", &[], &[layout(Bytes(30), PerVertex, 1)]),
        ("an-unset-attribute", &[UNSET], &[layout(Bytes(28), PerVertex, 1)]),
        ("nothing", &[], &[]),
        ("an-attribute-never-read", &[FLOAT4], &[layout(Bytes(28), PerVertex, 1)]),
    ]
};

/// The corners `reflection_vertex_plain` reads, of a triangle that covers some of the target's
/// pixels, each centre at least an eighth of the target's side off its edges.
const CORNERS: [[f32; 4]; 3] = [
    [-1.0, -1.0, 0.0, 1.0],
    [2.0, -1.0, 0.0, 1.0],
    [-1.0, 0.5, 0.0, 1.0],
];

/// The target a pipeline of `vertex`, in the fixture `fixture`, leaves of one triangle, its corners
/// at buffer 0 where the function reads them or a layout names the buffer, as Metal's validation
/// layer asks of a layout nothing reads too: with a stride of their own under a layout that leaves
/// it to the encoder.
fn drawn(
    b: &mut Bench<'_>,
    (fixture, vertex, reads): (&'static str, &str, bool),
    layout: VertexLayout<'_>,
) -> Result<(), Abort> {
    let solid: Handle = b.library("reflection/vertex_inputs")?;
    let colors = [Some(ColorState::new(FORMAT))];
    let fragment = StageFunction::of(solid, "reflection_solid");
    let mut spec = RenderPipelineSpec::of(StageFunction::named(vertex), Some(fragment), &colors);
    let dynamic = (layout.layouts.iter()).any(|of| of.stride == VertexStride::Dynamic);
    spec.vertex_layout = Some(layout);
    let mut steps = vec![RenderStep::Pipeline(b.pipeline(fixture, &spec)?)];
    if reads || !layout.layouts.is_empty() {
        let corners = b.floats(&CORNERS.concat())?;
        steps.push(match dynamic {
            true => RenderStep::VertexBufferWithStride {
                buffer: corners,
                offset: 0,
                stride: 16,
                index: 0,
            },
            false => RenderStep::vertex_buffer(corners, 0),
        });
    }
    steps.push(draw(PrimitiveType::Triangle, 3));
    let target = b.target(&TargetSpec::plain(FORMAT, SIZE))?;
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
    )])?;
    b.shows_texels("texels", target, SIZE, U8, 4)?;
    b.shows_pipeline_bindings("bindings", fixture, &spec)
}

fn unset(b: &mut Bench<'_>) {
    const OF: [(&str, (&str, &str, bool)); 2] = [
        (
            "no-buffer",
            ("reflection/leftovers", "reflection_cover", false),
        ),
        (
            "its-own-buffer",
            ("reflection/render", "reflection_vertex_plain", true),
        ),
    ];
    for (function, of) in OF {
        for (name, attributes, layouts) in DESCRIPTORS {
            b.row(&format!("{function}/{name}"), |b| {
                drawn(b, of, VertexLayout::new(attributes, layouts))
            });
        }
    }
    b.row("a-patch/a-stride", |b| {
        let word = |index, value: u32| ConstantValue {
            at: ConstantAt::Index(index),
            data_type: DataType::UInt,
            bytes: value.to_le_bytes().to_vec(),
        };
        let mut constants = vec![word(0, 0), word(7, 0)];
        constants.extend((1..7).map(|index| ConstantValue::bool_at(index, false)));
        let colors = [Some(ColorState::new(FORMAT))];
        let vertex = StageFunction::named("pair_patch").specialized(&constants);
        let solid = StageFunction::of(b.library("reflection/vertex_inputs")?, "reflection_solid");
        let mut spec = RenderPipelineSpec::of(vertex, Some(solid), &colors);
        let step = VertexStepFunction::PerPatchControlPoint;
        let layouts = [layout(VertexStride::Bytes(28), step, 1)];
        spec.vertex_layout = Some(VertexLayout::new(&[], &layouts));
        spec.tessellation = Some(TessellationState::new());
        b.whether_made("made", "forms/option_pairs", &spec)?;
        b.shows_pipeline_bindings("bindings", "forms/option_pairs", &spec)
    });
    let threads = StepFunction::ThreadPositionInGridX;
    for (name, format, step) in [
        ("a-stride", None, threads),
        ("a-vertex-step", None, StepFunction::PerVertex),
        (
            "an-unset-attribute",
            Some(AttributeFormat::Invalid),
            threads,
        ),
        (
            "an-attribute-never-read",
            Some(AttributeFormat::Float4),
            threads,
        ),
    ] {
        b.row(&format!("a-kernel/{name}"), |b| {
            let attributes = (format.into_iter())
                .map(|format| StageInAttribute {
                    index: 0,
                    format,
                    offset: 0,
                    buffer_index: 1,
                })
                .collect();
            let layouts = vec![StageInLayout {
                buffer_index: 1,
                stride: Some(28),
                step_function: step,
                step_rate: 1,
            }];
            let input = StageInput::new(attributes, layouts, 0);
            let kernel = ("reflection/annotations", "reflection_unannotated");
            let pipeline = b.kernel_fetching(kernel, &input)?;
            let out = b.zeroed(16)?;
            b.compute(&[
                ComputeStep::Pipeline(pipeline),
                ComputeStep::Buffer {
                    buffer: out,
                    offset: 0,
                    index: 0,
                },
                ComputeStep::DispatchThreads {
                    grid: [4, 1, 1],
                    threads: [4, 1, 1],
                },
            ])?;
            let words = b.read(out, 16)?;
            b.shows("words", words, U32, 4);
            Ok(())
        });
    }
}

//! Which pipeline states Metal makes of functions and a descriptor that do not match in every
//! point, and for which it answers nil and an error.
//!
//! - `render-pipelines-made-or-not`: a fragment function's outputs against the attachments (another
//!   number class, fewer or more channels, an output with no attachment, an attachment with no
//!   output), depth, stencil and sample mask outputs against the formats and samples, a function that
//!   returns nothing, sample counts, a second blend source, a color read of the attachment, a vertex
//!   descriptor against the function's attributes, and a layer or a point size against the topology.
//! - `compute-pipelines-made-or-not`: a kernel's stage input with no descriptor, more threadgroup
//!   memory than 32 KiB and more threads than Metal's 1,024.
//!
//! - `pipelines-of-a-function-table`: a vertex, a fragment, an object and a mesh function that call
//!   through a visible function table at a buffer index. Metal makes a state of each.
//!
//! A row holds whether the state is made and nothing of the error, whose words are each
//! implementation's. The descriptors that end the process of plain Metal are left out, since no
//! program can hold their answer: no function or one of another stage, a depth format as a color, a
//! color format as a depth, a compressed or 4:2:2 color, integer blending or coverage, and a vertex
//! layout of stride 0 (`probes/pipeline_creations_that_answer_nil.m`, which asks each in a process of
//! its own).
//!
//! # Why this family is safe
//!
//! It makes pipelines and runs nothing.

use crate::render::{
    ColorState, MeshPipelineSpec, RenderPipelineSpec, StageFunction, VertexAttribute,
    VertexBufferLayout, VertexLayout,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Value;
use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveTopologyClass, VertexFormat};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("render-pipelines-made-or-not", render),
        Scene::new("pipelines-of-a-function-table", tables),
        Scene::new("compute-pipelines-made-or-not", |b| {
            for kernel in [
                "pf_kernel",
                "pf_kernel_floats",
                "pf_kernel_long",
                "pf_kernel_many",
            ] {
                b.row(kernel, |b| {
                    b.shows_whether_made("made", |b| b.kernel(FORMS, kernel))
                });
            }
        }),
    ]
}

const FORMS: &str = "shader_programs/pipeline_forms";
const UNORM: PixelFormat = PixelFormat::RGBA8Unorm;
const UINT: PixelFormat = PixelFormat::RGBA8Uint;

/// A row's functions, its color formats, and what else its descriptor states.
type Row = (
    &'static str,
    &'static str,
    Option<&'static str>,
    &'static [PixelFormat],
    fn(&mut RenderPipelineSpec<'_>),
);

const fn as_it_is(_: &mut RenderPipelineSpec<'_>) {}

/// Rows where the functions and the attachments alone differ.
const OUTPUTS: &[Row] = &[
    ("plain", "pf_vertex", Some("pf_float4"), &[UNORM], as_it_is),
    (
        "float-output-into-uint",
        "pf_vertex",
        Some("pf_float4"),
        &[UINT],
        as_it_is,
    ),
    (
        "uint-output-into-unorm",
        "pf_vertex",
        Some("pf_uint4"),
        &[UNORM],
        as_it_is,
    ),
    (
        "uint-output-into-sint",
        "pf_vertex",
        Some("pf_uint4"),
        &[PixelFormat::RGBA8Sint],
        as_it_is,
    ),
    (
        "int-output-into-uint",
        "pf_vertex",
        Some("pf_int4"),
        &[UINT],
        as_it_is,
    ),
    (
        "one-channel-into-four",
        "pf_vertex",
        Some("pf_float"),
        &[UNORM],
        as_it_is,
    ),
    (
        "two-channels-into-four",
        "pf_vertex",
        Some("pf_float2"),
        &[UNORM],
        as_it_is,
    ),
    (
        "four-channels-into-one",
        "pf_vertex",
        Some("pf_float4"),
        &[PixelFormat::R8Unorm],
        as_it_is,
    ),
    (
        "output-with-no-attachment",
        "pf_vertex",
        Some("pf_two"),
        &[UNORM],
        as_it_is,
    ),
    (
        "output-past-the-attachments",
        "pf_vertex",
        Some("pf_far"),
        &[UNORM],
        as_it_is,
    ),
    (
        "attachment-with-no-output",
        "pf_vertex",
        Some("pf_float4"),
        &[UNORM, UNORM],
        as_it_is,
    ),
    (
        "fragment-that-returns-nothing",
        "pf_vertex",
        Some("pf_void"),
        &[UNORM],
        as_it_is,
    ),
    (
        "no-attachment",
        "pf_vertex",
        Some("pf_float4"),
        &[],
        as_it_is,
    ),
    (
        "no-fragment-and-no-attachment",
        "pf_vertex",
        None,
        &[],
        as_it_is,
    ),
    (
        "no-fragment-and-an-attachment",
        "pf_vertex",
        None,
        &[UNORM],
        as_it_is,
    ),
    (
        "vertex-that-returns-nothing",
        "pf_vertex_void",
        Some("pf_float4"),
        &[UNORM],
        as_it_is,
    ),
    (
        "vertex-that-returns-nothing-and-no-fragment",
        "pf_vertex_void",
        None,
        &[],
        as_it_is,
    ),
    (
        "vertex-that-returns-nothing-unrasterized",
        "pf_vertex_void",
        None,
        &[],
        |spec| spec.rasterization = false,
    ),
    (
        "vertex-that-returns-a-position-unrasterized",
        "pf_vertex",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.rasterization = false,
    ),
    (
        "depth-output-and-no-depth-format",
        "pf_vertex",
        Some("pf_deep"),
        &[UNORM],
        as_it_is,
    ),
    (
        "stencil-output-and-no-stencil-format",
        "pf_vertex",
        Some("pf_stenciled"),
        &[UNORM],
        as_it_is,
    ),
    (
        "sample-mask-of-one-sample",
        "pf_vertex",
        Some("pf_masked"),
        &[UNORM],
        as_it_is,
    ),
    (
        "depth-of-a-combined-format-alone",
        "pf_vertex",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.depth_format = Some(PixelFormat::Depth32FloatStencil8),
    ),
    (
        "coverage-of-one-sample",
        "pf_vertex",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.alpha_to_coverage = true,
    ),
    (
        "three-samples",
        "pf_vertex",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.samples = 3,
    ),
    (
        "no-samples",
        "pf_vertex",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.samples = 0,
    ),
    (
        "sixty-four-samples",
        "pf_vertex",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.samples = 64,
    ),
    (
        "second-output-no-factor-reads",
        "pf_vertex",
        Some("pf_sources"),
        &[UNORM],
        as_it_is,
    ),
    (
        "read-of-no-attachment",
        "pf_vertex",
        Some("pf_fetches"),
        &[],
        |spec| spec.depth_format = Some(PixelFormat::Depth32Float),
    ),
    (
        "read-of-unorm-as-uint",
        "pf_vertex",
        Some("pf_fetches_uint"),
        &[UNORM],
        as_it_is,
    ),
    (
        "layer-of-no-topology",
        "pf_vertex_layered",
        Some("pf_float4"),
        &[UNORM],
        as_it_is,
    ),
    (
        "layer-of-triangles",
        "pf_vertex_layered",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.input_primitive_topology = PrimitiveTopologyClass::Triangle,
    ),
    (
        "point-size-of-triangles",
        "pf_vertex_sized",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.input_primitive_topology = PrimitiveTopologyClass::Triangle,
    ),
    (
        "point-size-of-points",
        "pf_vertex_sized",
        Some("pf_float4"),
        &[UNORM],
        |spec| spec.input_primitive_topology = PrimitiveTopologyClass::Point,
    ),
];

/// Rows of the vertex function's attributes: the function, the format of attribute 0, the offset of
/// attribute 1 (none where the descriptor leaves it out) and the stride; none for no descriptor.
type Fetched = (
    &'static str,
    &'static str,
    Option<(VertexFormat, Option<u32>, u32)>,
);
const FETCHED: &[Fetched] = &[
    (
        "attributes",
        "pf_vertex_floats",
        Some((VertexFormat::Float2, Some(8), 16)),
    ),
    ("attributes-and-no-descriptor", "pf_vertex_floats", None),
    (
        "attribute-the-descriptor-lacks",
        "pf_vertex_floats",
        Some((VertexFormat::Float2, None, 16)),
    ),
    (
        "attribute-of-uint-read-as-float",
        "pf_vertex_floats",
        Some((VertexFormat::UInt2, Some(8), 16)),
    ),
    (
        "attribute-of-float-read-as-uint",
        "pf_vertex_whole",
        Some((VertexFormat::Float2, None, 16)),
    ),
    (
        "attribute-of-one-channel-read-as-two",
        "pf_vertex_floats",
        Some((VertexFormat::Float, Some(8), 16)),
    ),
    (
        "attribute-past-its-stride",
        "pf_vertex_floats",
        Some((VertexFormat::Float2, Some(12), 16)),
    ),
];

/// Each row's state, which Metal makes: a side that makes none answers its refusal.
fn tables(b: &mut Bench<'_>) {
    const TABLES: &str = "shader_programs/table_arguments";
    let colors = [ColorState::new(UNORM)];
    for (name, vertex, fragment) in [
        ("vertex", "ra_vertex_table", "ra_float4"),
        ("fragment", "ra_vertex", "ra_fragment_table"),
    ] {
        b.row(name, |b| {
            b.pipeline(
                TABLES,
                &RenderPipelineSpec::new(vertex, fragment, &colors.map(Some)),
            )?;
            b.shows_value("made", Value::Bool(true));
            Ok(())
        });
    }
    for (name, object, mesh) in [
        ("object", "ra_object_table", "ra_mesh"),
        ("mesh", "ra_object", "ra_mesh_table"),
    ] {
        b.row(name, |b| {
            let of = StageFunction::named;
            let spec = MeshPipelineSpec::new(of(mesh), of("ra_float4"), &colors);
            b.mesh_pipeline_of(TABLES, &spec.launched_by(of(object)))?;
            b.shows_value("made", Value::Bool(true));
            Ok(())
        });
    }
}

fn render(b: &mut Bench<'_>) {
    for &(name, vertex, fragment, formats, change) in OUTPUTS {
        b.row(name, |b| {
            let colors: Vec<Option<ColorState>> = (formats.iter())
                .map(|&format| Some(ColorState::new(format)))
                .collect();
            let fragment = fragment.map(StageFunction::named);
            let mut spec = RenderPipelineSpec::of(StageFunction::named(vertex), fragment, &colors);
            change(&mut spec);
            b.whether_made("made", FORMS, &spec).map(|_| ())
        });
    }
    for (name, fragment) in [
        ("second-source-the-function-lacks", "pf_float4"),
        ("second-source", "pf_sources"),
    ] {
        b.row(name, |b| {
            let blend =
                crate::render::Blend::added(BlendFactor::SourceAlpha, BlendFactor::Source1Color);
            let colors = [Some(ColorState::new(UNORM).blended(blend))];
            let spec = RenderPipelineSpec::new("pf_vertex", fragment, &colors);
            b.whether_made("made", FORMS, &spec).map(|_| ())
        });
    }
    for &(name, vertex, descriptor) in FETCHED {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(UNORM))];
            let mut spec = RenderPipelineSpec::new(vertex, "pf_reads", &colors);
            let (mut attributes, mut layouts) = (Vec::new(), Vec::new());
            if let Some((format, second, stride)) = descriptor {
                attributes.push(VertexAttribute::new(0, format, 0, 0));
                attributes.extend(
                    second.map(|offset| VertexAttribute::new(1, VertexFormat::Float2, offset, 0)),
                );
                layouts.push(VertexBufferLayout::per_vertex(0, stride));
                spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
            }
            b.whether_made("made", FORMS, &spec).map(|_| ())
        });
    }
}

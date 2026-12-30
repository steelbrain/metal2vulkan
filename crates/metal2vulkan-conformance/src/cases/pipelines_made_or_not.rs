//! Which pipeline states Metal makes of functions and a descriptor that do not match in every
//! point, and for which it answers nil and an error.
//!
//! - `render-pipelines-made-or-not`: a fragment function's outputs against the attachments (another
//!   number class, fewer or more channels, an output with no attachment, an attachment with no
//!   output), depth, stencil and sample mask outputs against the formats and samples, a function that
//!   returns nothing, sample counts, a second blend source, a color read of the attachment, a vertex
//!   descriptor against the function's attributes, and a layer or a point size against the topology.
//! - `output-components-a-format-takes`: a fragment function's output of one to four components
//!   against each color format of its number class.
//! - `compute-pipelines-made-or-not`: a kernel's stage input with no descriptor, more threadgroup
//!   memory than 32 KiB and more threads than Metal's 1,024.
//! - `kernels-that-state-their-threadgroups`: a kernel of `[[required_threads_per_threadgroup]]`
//!   under a descriptor that requires no size, the same and others. A state of the first two shows
//!   the size it requires and runs at the size the kernel states.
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
//! It makes pipelines, and runs two kernels without a loop, each at the threadgroup size it states.

use crate::pipeline_facts::ComputeStateSpec;
use crate::render::{
    ColorState, Dispatch, MeshPipelineSpec, RenderPipelineSpec, RenderWork, StageFunction,
    VertexAttribute, VertexBufferLayout, VertexLayout,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveTopologyClass, VertexFormat};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("render-pipelines-made-or-not", render),
        Scene::new("output-components-a-format-takes", components),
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
        Scene::new("kernels-that-state-their-threadgroups", stated_threadgroups),
    ]
}

const STATED: &str = "shader_programs/fixed_threadgroups";

/// The grid of each dispatch.
const GRID: [u32; 3] = [16, 6, 1];

/// The threadgroup size every kernel of the fixture states.
const SIZE: [u32; 3] = [4, 2, 1];

/// A row, its kernel, and the size its descriptor requires.
const STATED_ROWS: [(&str, &str, Option<[u32; 3]>); 5] = [
    ("none", "ft_none", None),
    ("the-same", "ft_same", Some(SIZE)),
    ("another-shape", "ft_shape", Some([2, 4, 1])),
    ("fewer", "ft_fewer", Some([2, 2, 1])),
    ("more", "ft_more", Some([8, 2, 1])),
];

fn stated_threadgroups(b: &mut Bench<'_>) {
    for (row, entry, required) in STATED_ROWS {
        b.row(row, |b| {
            let mut spec = ComputeStateSpec::new(entry);
            spec.required_threads_per_threadgroup = required;
            let mut state = None;
            b.shows_whether_made("made", |b| {
                let made = b.kernel_described(STATED, &spec)?;
                state = Some(made);
                Ok(made)
            })?;
            // MSL says that no state is made of a kernel whose descriptor requires another size.
            let Some(pipeline) = state.filter(|_| required.is_none_or(|size| size == SIZE)) else {
                return Ok(());
            };
            b.shows_required_threads("required", pipeline)?;
            let length = (GRID[0] * GRID[1] * 16) as usize;
            let into = b.zeroed(length)?;
            b.render(&[RenderWork::Dispatch(Dispatch {
                pipeline,
                buffers: vec![(into, 0)],
                textures: Vec::new(),
                grid: GRID,
                threads: SIZE,
            })])?;
            let told = b.read(into, length)?;
            b.shows("threads", told, Element::U32, 4);
            Ok(())
        });
    }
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

/// The color formats of each number class that a pass renders, beside the functions of the class.
const COMPONENTS: [([&str; 4], &[PixelFormat]); 3] = {
    use PixelFormat as P;
    [
        (
            ["ol_float", "ol_float2", "ol_float3", "ol_float4"],
            &[
                P::A8Unorm,
                P::R8Unorm,
                P::R8UnormSRGB,
                P::R8Snorm,
                P::RG8Unorm,
                P::RG8UnormSRGB,
                P::RG8Snorm,
                P::RGBA8Unorm,
                P::RGBA8UnormSRGB,
                P::RGBA8Snorm,
                P::BGRA8Unorm,
                P::BGRA8UnormSRGB,
                P::ARGB8Unorm,
                P::RGBX8Unorm,
                P::B5G6R5Unorm,
                P::A1BGR5Unorm,
                P::ABGR4Unorm,
                P::BGR5A1Unorm,
                P::RGB10A2Unorm,
                P::BGR10A2Unorm,
                P::RG11B10Float,
                P::RGB9E5Float,
                P::BGR10XR,
                P::BGR10XRSRGB,
                P::BGRA10XR,
                P::BGRA10XRSRGB,
                P::RGB10A82PXR10,
                P::R16Unorm,
                P::R16Snorm,
                P::R16Float,
                P::RG16Unorm,
                P::RG16Snorm,
                P::RG16Float,
                P::RGBA16Unorm,
                P::RGBA16Snorm,
                P::RGBA16Float,
                P::RGBX16Float,
                P::R32Float,
                P::RG32Float,
                P::RGBA32Float,
            ],
        ),
        (
            ["ol_uint", "ol_uint2", "ol_uint3", "ol_uint4"],
            &[
                P::R8Uint,
                P::RG8Uint,
                P::RGBA8Uint,
                P::RGB10A2Uint,
                P::R16Uint,
                P::RG16Uint,
                P::RGBA16Uint,
                P::R32Uint,
                P::RG32Uint,
                P::RGBA32Uint,
            ],
        ),
        (
            ["ol_int", "ol_int2", "ol_int3", "ol_int4"],
            &[
                P::R8Sint,
                P::RG8Sint,
                P::RGBA8Sint,
                P::R16Sint,
                P::RG16Sint,
                P::RGBA16Sint,
                P::R32Sint,
                P::RG32Sint,
                P::RGBA32Sint,
            ],
        ),
    ]
};

fn components(b: &mut Bench<'_>) {
    const LANES: &str = "shader_programs/output_lanes";
    for (functions, formats) in COMPONENTS {
        for &format in formats {
            b.row(&format!("{format:?}"), |b| {
                let colors = [Some(ColorState::new(format))];
                for (function, components) in functions.iter().zip(["one", "two", "three", "four"])
                {
                    let spec = RenderPipelineSpec::new("ol_vertex", function, &colors);
                    b.whether_made(components, LANES, &spec)?;
                }
                Ok(())
            });
        }
    }
}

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

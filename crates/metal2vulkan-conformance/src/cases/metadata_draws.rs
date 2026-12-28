//! Patches and mesh draws of the functions of `fixtures/public/metadata/`, whose arguments'
//! metadata takes its less usual forms ([`super::metadata_answers`] lists them; `fixture-NAME` and
//! `drawn-NAME` run the fixtures' kernels and plain draws), and `metadata-open-gl` and
//! `metadata-open-gl-program`, the draws and the kernel of a program in the form Apple's OpenGL
//! front end gives one of GLSL and an assembly program, whose module states fast math both disabled
//! and enabled.
//!
//! Each row draws one triangle over a target of 4 by 4 pixels in one colour, or one colour a side of
//! a clip distance, so nothing here rests on the tessellator's points or the device's
//! interpolation. An argument no instruction uses, or one a constant leaves out, is not bound.

use super::frame_targets::pass;
use super::tessellation_sweeps::Domain;
use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{ArgumentSlot, Handle, SamplerSpec};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::render::{
    ColorState, MeshPipelineSpec, PassColor, RenderPipelineSpec, RenderStep, StageFunction,
    StepResource, TargetSpec, TessellationState, VertexAttribute, VertexBufferLayout, VertexLayout,
    VertexStride,
};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, ResourceUsage, VertexFormat, VertexStepFunction};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("metadata-patches", patches).announcing(&[
            Degradation::DeviceInterpolation,
            Degradation::TessellationWinding,
            Degradation::TessellationFactorEdgeCases,
            Degradation::TessellationTriangleOrder,
        ]),
        Scene::new("metadata-mesh-draws", mesh_draws).announcing(&[
            Degradation::ArgumentPixelSamplerScaling,
            Degradation::DeviceInterpolation,
        ]),
        Scene::new("metadata-open-gl", |b| {
            open_gl(b, "language", "metadata/open_gl_language");
        })
        .announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::DeviceInterpolation,
        ]),
        // Row: none, core Metal
        Scene::new("metadata-open-gl-program", |b| {
            open_gl(b, "program", "metadata/open_gl_program");
            b.row("program-halves", halves);
        })
        .announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::DeviceInterpolation,
            Degradation::HalfOutputFastMathBlend,
        ])
        .or(rounded_halves),
    ]
}

const FORMAT: PixelFormat = PixelFormat::RGBA16Float;
const SIZE: [u32; 2] = [4, 4];

/// The buffers of the control points and of the patch's own data.
const POINTS: u32 = 20;
const OWN: u32 = 21;

const fn stepped(index: u32, stride: u32, step: VertexStepFunction) -> VertexBufferLayout {
    VertexBufferLayout {
        index,
        stride: VertexStride::Bytes(stride),
        step,
        rate: 1,
    }
}

/// Three control points of `stride` bytes whose triangle covers the target, `extra` behind each
/// position.
fn points(extra: &[f32]) -> Vec<f32> {
    let corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
    (corners.into_iter())
        .flat_map(|[x, y]| [&[x, y, 0.5, 1.0], extra].concat())
        .collect()
}

/// What a row of patches draws.
struct Patch {
    row: &'static str,
    fixture: &'static str,
    functions: [&'static str; 2],
    constants: Option<bool>,
    attributes: &'static [VertexAttribute],
    layouts: [VertexBufferLayout; 2],
    /// What lies behind each control point's position, and the patch's own data.
    extra: &'static [f32],
    own: &'static [f32],
}

const UNUSED: Patch = Patch {
    row: "",
    fixture: "",
    functions: ["unused_patch", "shown"],
    constants: None,
    attributes: &[
        VertexAttribute::new(0, VertexFormat::Float4, 0, POINTS),
        VertexAttribute::new(1, VertexFormat::Float4, 0, OWN),
    ],
    layouts: [
        stepped(POINTS, 16, VertexStepFunction::PerPatchControlPoint),
        stepped(OWN, 16, VertexStepFunction::PerPatch),
    ],
    extra: &[],
    own: &[9.0; 4],
};

const GATED: Patch = Patch {
    functions: ["gated_patch", "gated_shown"],
    constants: Some(true),
    attributes: &[
        VertexAttribute::new(0, VertexFormat::Float4, 0, POINTS),
        VertexAttribute::new(1, VertexFormat::Float4, 16, POINTS),
        VertexAttribute::new(4, VertexFormat::Float4, 32, POINTS),
        VertexAttribute::new(2, VertexFormat::Float4, 0, OWN),
        VertexAttribute::new(3, VertexFormat::Float4, 16, OWN),
    ],
    layouts: [
        stepped(POINTS, 48, VertexStepFunction::PerPatchControlPoint),
        stepped(OWN, 32, VertexStepFunction::PerPatch),
    ],
    extra: &[0.125, 0.25, 0.375, 0.5, 9.0, 9.0, 9.0, 9.0],
    own: &[0.0625, 0.125, 0.25, 0.5, 9.0, 9.0, 9.0, 9.0],
    ..UNUSED
};

/// [`GATED`] with all but the positions left out.
const LEFT_OUT: Patch = Patch {
    constants: Some(false),
    attributes: &[VertexAttribute::new(0, VertexFormat::Float4, 0, POINTS)],
    ..GATED
};

const PATCHES: [Patch; 7] = [
    Patch {
        row: "unused-macos11",
        fixture: "metadata/unused_draws_macos11",
        ..UNUSED
    },
    Patch {
        row: "unused-macos12",
        fixture: "metadata/unused_draws_macos12",
        ..UNUSED
    },
    Patch {
        row: "unused-macos26",
        fixture: "metadata/unused_draws_macos26",
        ..UNUSED
    },
    Patch {
        row: "there-macos12",
        fixture: "metadata/gated_draws_macos12",
        ..GATED
    },
    Patch {
        row: "left-out-macos12",
        fixture: "metadata/gated_draws_macos12",
        ..LEFT_OUT
    },
    Patch {
        row: "there-macos26",
        fixture: "metadata/gated_draws_macos26",
        ..GATED
    },
    Patch {
        row: "left-out-macos26",
        fixture: "metadata/gated_draws_macos26",
        ..LEFT_OUT
    },
];

fn patches(b: &mut Bench<'_>) {
    for patch in &PATCHES {
        b.row(patch.row, |b| {
            let constants = patch.constants.map(|on| [ConstantValue::bool_at(0, on)]);
            let of = |entry| {
                let function = StageFunction::named(entry);
                match &constants {
                    Some(constants) => function.specialized(constants),
                    None => function,
                }
            };
            let colors = [Some(ColorState::new(FORMAT))];
            let [vertex, fragment] = patch.functions.map(of);
            let mut spec = RenderPipelineSpec::of(vertex, Some(fragment), &colors);
            let layouts = match patch.attributes.len() {
                1 => &patch.layouts[..1],
                _ => &patch.layouts[..],
            };
            spec.vertex_layout = Some(VertexLayout::new(patch.attributes, layouts));
            spec.tessellation = Some(TessellationState::new());
            let pipeline = b.pipeline(patch.fixture, &spec)?;
            let points = b.floats(&points(patch.extra))?;
            let own = b.floats(patch.own)?;
            let factors = b.buffer(&Domain::Triangle.factors([1.0; 4], [1.0; 2]))?;
            draw(
                b,
                vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(points, POINTS),
                    RenderStep::vertex_buffer(own, OWN),
                    RenderStep::TessellationFactorBuffer {
                        buffer: Some(factors),
                        offset: 0,
                        instance_stride: 0,
                    },
                    RenderStep::DrawPatches {
                        control_points: 3,
                        first: 0,
                        count: 1,
                        patch_indices: None,
                        patch_index_offset: 0,
                        instances: 1,
                        base_instance: 0,
                    },
                ],
            )
        });
    }
}

/// The buffer of the vertices, whose index no uniform takes.
const VERTICES: u32 = 20;

/// What `gl_vertex` fetches.
const OPEN_GL_FETCH: VertexLayout<'static> = VertexLayout::new(
    &[
        VertexAttribute::new(0, VertexFormat::Float4, 0, VERTICES),
        VertexAttribute::new(1, VertexFormat::Float4, 16, VERTICES),
    ],
    &[VertexBufferLayout::per_vertex(VERTICES, 32)],
);

/// The uniforms of `metadata/open_gl.h`: a matrix that takes 0 to 1 over the target's sides, a tint,
/// and `scale`.
fn uniforms(scale: [f32; 4]) -> Vec<f32> {
    let held = [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0, 1.0],
        [2.0, 0.5, 0.125, 1.0],
        scale,
    ];
    held.concat()
}

/// Of `fixture`, a build of `metadata/open_gl.h`: a triangle over the target of one colour, every
/// other pixel discarded; the same with derivatives and a texture read behind the discard; and a
/// kernel over threadgroup memory.
fn open_gl(b: &mut Bench<'_>, build: &str, fixture: &'static str) {
    for (row, fragment, scale) in [
        ("cutout", "gl_cutout", [1.0, 2.0, 4.0, 0.5]),
        ("edge", "gl_cutout_edge", [0.25, 0.25, 0.0, 0.0]),
    ] {
        b.row(&format!("{build}-{row}"), |b| {
            let colors = [Some(ColorState::new(FORMAT))];
            let [vertex, fragment] = ["gl_vertex", fragment].map(StageFunction::named);
            let mut spec = RenderPipelineSpec::of(vertex, Some(fragment), &colors);
            spec.vertex_layout = Some(OPEN_GL_FETCH);
            let pipeline = b.pipeline(fixture, &spec)?;
            let tint = [0.5, 1.0, 2.0, 1.0];
            let corners = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
                .map(|[x, y]| [[x, y, 0.5, 1.0], tint].concat());
            let vertices = b.floats(&corners.concat())?;
            let uniforms = b.floats(&uniforms(scale))?;
            let texels: Vec<u8> = (0..64u8)
                .flat_map(|value| f32::from(value).to_le_bytes())
                .collect();
            let image = b.texture(&TextureRequest {
                uploads: &[Upload {
                    level: 0,
                    slice: 0,
                    origin: [0; 3],
                    size: [4, 4, 1],
                    bytes: &texels,
                    row_pitch: 64,
                    rows: 4,
                    image_pitch: 0,
                }],
                ..TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), 4, 4)
            })?;
            let nearest = b.sampler(&SamplerSpec::new())?;
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(uniforms, 0),
                RenderStep::vertex_buffer(vertices, VERTICES),
                RenderStep::fragment_buffer(uniforms, 0),
            ];
            if row == "edge" {
                steps.extend([
                    RenderStep::FragmentTexture {
                        texture: image,
                        index: 0,
                    },
                    RenderStep::FragmentSampler {
                        sampler: nearest,
                        index: 0,
                    },
                ]);
            }
            steps.push(RenderStep::triangle());
            draw(b, steps)
        });
    }
    b.row(&format!("{build}-kernel"), |b| {
        let pipeline = b.kernel(fixture, "gl_transform")?;
        let uniforms = b.floats(&uniforms([0.0; 4]))?;
        let points: Vec<f32> = (0..32u8).map(f32::from).collect();
        let points = b.floats(&points)?;
        let moved = b.zeroed(128)?;
        let at = |buffer, index| ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        };
        b.compute(&[
            ComputeStep::Pipeline(pipeline),
            at(uniforms, 0),
            at(points, 1),
            at(moved, 2),
            ComputeStep::ThreadgroupMemory {
                length: 32,
                index: 0,
            },
            ComputeStep::DispatchThreadgroups {
                groups: [4, 1, 1],
                threads: [2, 1, 1],
            },
        ])?;
        let bytes = b.read(moved, 128)?;
        b.shows("moved", bytes, Element::F32, 4);
        Ok(())
    });
}

/// A product of two `half`s in a 32-bit float attachment, whose exact value a `half` cannot hold.
/// Metal takes a module that states both math modes as one with fast math: it stores the product
/// unrounded.
fn halves(b: &mut Bench<'_>) -> Result<(), crate::case::Abort> {
    let colors = [Some(ColorState::new(PixelFormat::RGBA32Float))];
    let [vertex, fragment] = ["gl_vertex", "gl_halves"].map(StageFunction::named);
    let mut spec = RenderPipelineSpec::of(vertex, Some(fragment), &colors);
    spec.vertex_layout = Some(OPEN_GL_FETCH);
    let pipeline = b.pipeline("metadata/open_gl_program", &spec)?;
    // The vertex function scales the tint by 2, 0.5, 0.125 and 1.
    let next = 1.0 + 2f32.powi(-10);
    let tint = [0.5 * next, 2.0 * next, 8.0 * next, next];
    let corners =
        [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]].map(|[x, y]| [[x, y, 0.5, 1.0], tint].concat());
    let vertices = b.floats(&corners.concat())?;
    let uniforms = b.floats(&uniforms([next, 3.0 * next, -next, 5.0 * next]))?;
    let target = b.target(&TargetSpec::read(PixelFormat::RGBA32Float, SIZE))?;
    b.render(&[pass(
        vec![PassColor::cleared(target, [0.0; 4])],
        None,
        vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(uniforms, 0),
            RenderStep::vertex_buffer(vertices, VERTICES),
            RenderStep::fragment_buffer(uniforms, 0),
            RenderStep::triangle(),
        ],
    )])?;
    b.shows_texels("target", target, SIZE, Element::F32, 16)
}

/// The products of [`halves`] as the `half`s the function returns, each at most half a step of a
/// `half` of its size from Metal's; the first and the third are `2^-20` from it.
fn rounded_halves() -> Vec<Allowance> {
    const ROW: u32 = 256;
    let apart = [20, 10, 20, 9].map(|bits| 1.0 / f64::from(1u32 << bits));
    let texels = (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| ROW * y + 16 * x));
    texels
        .flat_map(|texel| (texel..).step_by(4).zip(apart))
        .map(|(at, bound)| {
            Allowance::new(
                format!("case/program-halves/target/{at}"),
                Loosening::Absolute(bound),
                Justification::notice(Degradation::HalfOutputFastMathBlend),
            )
        })
        .collect()
}

/// Encode `steps` into a pass over one cleared target, and show it.
fn draw(b: &mut Bench<'_>, steps: Vec<RenderStep>) -> Result<(), crate::case::Abort> {
    let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    b.render(&[pass(
        vec![PassColor::cleared(target, [0.0; 4])],
        None,
        steps,
    )])?;
    b.shows_texels("target", target, SIZE, Element::F16, 8)
}

fn mesh_draws(b: &mut Bench<'_>) {
    b.row("arguments no instruction uses", |b| {
        let colors = [ColorState::new(FORMAT)];
        let functions = [
            StageFunction::named("unused_mesh"),
            StageFunction::named("mesh_shown"),
        ];
        let [mesh, fragment] = functions;
        let spec = MeshPipelineSpec::new(mesh, fragment, &colors)
            .launched_by(StageFunction::named("unused_object"));
        let pipeline = b.mesh_pipeline_of("metadata/unused_mesh_macos26", &spec)?;
        draw(
            b,
            vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::DrawObjectThreadgroups {
                    groups: [1; 3],
                    object: [1; 3],
                    mesh: [1; 3],
                },
            ],
        )
    });
    for (row, on) in [("members", false), ("members and gated arguments", true)] {
        b.row(row, |b| members(b, on));
    }
}

/// A mesh function that reads an argument buffer's members, and with its constant true four more
/// buffers.
fn members(b: &mut Bench<'_>, on: bool) -> Result<(), crate::case::Abort> {
    let constants = [ConstantValue::bool_at(0, on)];
    let colors = [ColorState::new(FORMAT)];
    let spec = MeshPipelineSpec::new(
        StageFunction::named("mesh_of_members").specialized(&constants),
        StageFunction::named("mesh_members_shown").specialized(&constants),
        &colors,
    );
    let pipeline = b.mesh_pipeline_of("metadata/mesh_members_macos26", &spec)?;
    // A `Row` is a `float4` and four words.
    let one = b.floats(&[0.0625, 0.125, 0.1875, 0.25, 0.0, 0.0, 0.0, 0.0])?;
    let two = b.floats(&[
        9.0, 9.0, 9.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.125, 0.0625, 0.0, 0.0625, 0.0, 0.0, 0.0, 0.0,
    ])?;
    let words = b.words(&[1, 2, 3, 4])?;
    let texture = |b: &mut Bench<'_>, texel: [f32; 4]| {
        let bytes: Vec<u8> = (0..16)
            .flat_map(|_| texel)
            .flat_map(f32::to_le_bytes)
            .collect();
        let format = PixelFormat::RGBA32Float.as_raw();
        b.texture(&TextureRequest {
            uploads: &[Upload {
                level: 0,
                slice: 0,
                origin: [0; 3],
                size: [4, 4, 1],
                bytes: &bytes,
                row_pitch: 64,
                rows: 4,
                image_pitch: 0,
            }],
            ..TextureRequest::read_2d(format, 4, 4)
        })
    };
    let [near, far] = [
        texture(b, [1.0, 2.0, 3.0, 4.0])?,
        texture(b, [4.0, 3.0, 2.0, 1.0])?,
    ];
    let sampler = b.sampler(&SamplerSpec::new().for_argument_buffer())?;
    let at = |buffer: Handle| ArgumentSlot::Address { buffer, offset: 0 };
    let pair = |low: f32, high: f32| {
        ArgumentSlot::Plain(u64::from(low.to_bits()) | u64::from(high.to_bits()) << 32)
    };
    // `Held`: four pointers, a texture, a sampler, a `float`, and at byte 64 `Tints`.
    let held = b.arguments(&[
        at(one),
        at(words),
        at(words),
        at(two),
        ArgumentSlot::Texture(near),
        ArgumentSlot::Sampler(sampler),
        pair(3.0, 0.0),
        ArgumentSlot::Plain(0),
        pair(1.0, 2.0),
        pair(3.0, 4.0),
        ArgumentSlot::Texture(far),
        ArgumentSlot::Plain(0),
    ])?;
    let used = |resource| RenderStep::UseResource {
        resource,
        usage: ResourceUsage::READ,
    };
    let mesh_buffer = |buffer, index| RenderStep::MeshBuffer {
        buffer,
        offset: 0,
        index,
    };
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        used(StepResource::Buffer(one)),
        used(StepResource::Buffer(two)),
        used(StepResource::Buffer(words)),
        used(StepResource::Texture(near)),
        used(StepResource::Texture(far)),
        mesh_buffer(held, 0),
    ];
    if on {
        let bound = [(held, 1), (one, 2), (words, 3), (words, 4)];
        steps.extend(bound.map(|(buffer, index)| mesh_buffer(buffer, index)));
    }
    steps.push(RenderStep::DrawMeshThreadgroups {
        groups: [1; 3],
        mesh: [1; 3],
    });
    draw(b, steps)
}

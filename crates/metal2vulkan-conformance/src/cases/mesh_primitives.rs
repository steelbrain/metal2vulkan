//! The order a mesh draw's primitives reach a pixel in, the grids object functions read, and what mesh
//! and object functions made with constant values draw.
//!
//! | case | what its rows read |
//! |---|---|
//! | [`ORDER`] | the primitives that covered each pixel, one after another, by the id the mesh function gave them and by `[[primitive_id]]`: under an object function and without one, some culled, and fewer counted than written |
//! | [`GRIDS`] | how often an object function ran, at which positions, and the grid and the threads it read; and an object function that launches nothing |
//! | [`MEMORY`] | the payload words an object function's 16 threads made of threadgroup memory whose lengths the encoder sets, beside an array of its own |
//! | [`MEMORY_OR_NULL`] | the sums of every word 32 threads left in 512 and 1024 such bytes and in an array, some written through a pointer the run may leave null, with optimization and without |
//! | [`STRUCTS`] | the structs and words of a payload that an object function stored whole and through pointers, read by value and through a pointer a loop moves, with optimization and without |
//! | [`CONSTANTS`] | a triangle a constant's value scales, in the mesh threadgroups another's counts |
//!
//! No row makes a state of a function that declares constants and was made without values, where Metal
//! ends the process.
//!
//! # Why this family is safe
//!
//! Every draw is of at most sixty object threadgroups, which launch at most two mesh threadgroups
//! each, a mesh of at most four vertices and four primitives, every one it counts written. The one
//! loop, of [`STRUCTS`], has three rounds.

use crate::case::{Abort, Case};
use crate::degradation::Degradation;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::render::{
    ColorState, MeshPipelineSpec, PassColor, RenderPass, RenderStep, RenderWork, StageFunction,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{DataType, PixelFormat};

/// The cases' names.
pub const ORDER: &str = "shader-mesh-primitive-order";
pub const GRIDS: &str = "shader-object-grids";
pub const MEMORY: &str = "shader-object-threadgroup-memory";
// Row: none, core Metal
pub const MEMORY_OR_NULL: &str = "shader-object-threadgroup-memory-or-null";
pub const STRUCTS: &str = "shader-mesh-payload-structs";
pub const CONSTANTS: &str = "shader-mesh-function-constants";

/// The notices of [`ORDER`]'s fragment function, which reads interpolated values and its attachment.
const ORDERED: [Degradation; 2] = [
    Degradation::DeviceInterpolation,
    Degradation::UnorderedFetchWithinDraw,
];

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(ORDER, order).announcing(&ORDERED)),
        Box::new(Scene::new(GRIDS, grids)),
        Box::new(Scene::new(MEMORY, memory)),
        Box::new(Scene::new(MEMORY_OR_NULL, memory_or_null)),
        Box::new(Scene::new(STRUCTS, structs)),
        Box::new(Scene::new(CONSTANTS, constants)),
    ]
}

fn order(b: &mut Bench<'_>) {
    const FIXTURE: &str = "mesh_order";
    const SIZE: [u32; 2] = [4, 4];
    /// The interpolated values are sixteenths, which the half format holds.
    const FORMATS: [PixelFormat; 3] = [
        PixelFormat::RGBA32Uint,
        PixelFormat::RGBA32Uint,
        PixelFormat::RGBA16Float,
    ];
    // Each row's threadgroups, and then the primitives written, those counted, the slots culled and
    // the slots whose indices are written, of each mesh threadgroup, and how many each object
    // threadgroup launches.
    for (name, object, groups, control) in [
        ("objects", true, 2, [4, 4, 0, 0b1111, 2]),
        ("no-object", false, 2, [4, 4, 0, 0b1111, 0]),
        ("some-culled", false, 2, [4, 4, 0b0101, 0b1111, 0]),
        ("fewer-counted", false, 1, [4, 2, 0, 0b1111, 0]),
    ] {
        b.row(name, |b| {
            let colors = FORMATS.map(ColorState::new);
            let mesh = match object {
                true => "mesh_order_mesh",
                false => "mesh_order_solo",
            };
            let mut spec = MeshPipelineSpec::new(
                StageFunction::named(mesh),
                StageFunction::named("mesh_order_fragment"),
                &colors,
            );
            if object {
                spec = spec.launched_by(StageFunction::named("mesh_order_object"));
            }
            let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
            let mut words = control.to_vec();
            words.resize(8, 0);
            let control = b.words(&words)?;
            let mut targets = Vec::new();
            for format in FORMATS {
                targets.push(b.target(&TargetSpec::plain(format, SIZE))?);
            }
            let attached = (targets.iter())
                .map(|target| PassColor::cleared(*target, [0.0; 4]))
                .collect();
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::MeshBuffer {
                    buffer: control,
                    offset: 0,
                    index: 0,
                },
            ];
            let (groups, mesh) = ([groups, 1, 1], [4, 1, 1]);
            match object {
                true => steps.extend([
                    RenderStep::ObjectBuffer {
                        buffer: control,
                        offset: 0,
                        index: 0,
                    },
                    RenderStep::DrawObjectThreadgroups {
                        groups,
                        object: [1; 3],
                        mesh,
                    },
                ]),
                false => steps.push(RenderStep::DrawMeshThreadgroups { groups, mesh }),
            }
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(attached).drawing(steps),
            )])?;
            b.shows_texels("ids", targets[0], SIZE, Element::U32, 4)?;
            b.shows_texels("primitive-ids", targets[1], SIZE, Element::U32, 4)?;
            b.shows_texels("last-values", targets[2], SIZE, Element::F16, 4)
        });
    }
}

fn grids(b: &mut Bench<'_>) {
    const WORDS: ColorState = ColorState::new(PixelFormat::RGBA32Uint);
    const FRAGMENT: (&str, &str) = ("mesh_object_grid", "mesh_object_grid_fragment");
    // Each row's functions, its threadgroups, their threads, and the words of its buffer before and
    // after the draw.
    let counted = |groups, threads| {
        let mut words = vec![0; 8];
        words.extend([u32::MAX; 4]);
        let functions = (
            "mesh_object_grid",
            "mesh_object_grid_object",
            "mesh_object_grid_mesh",
        );
        (functions, groups, threads, words)
    };
    for (name, (functions, groups, threads, words)) in [
        ("three-axes", counted([5, 3, 2], [4, 1, 1])),
        ("a-row", counted([60, 1, 1], [1, 1, 1])),
        ("a-column", counted([1, 7, 1], [2, 2, 1])),
        (
            "a-reader",
            (
                (
                    "icb_mesh_template",
                    "icb_object_reader",
                    "icb_mesh_triangle",
                ),
                [1; 3],
                [2, 1, 1],
                vec![5, 6, 7, 8, 0, 0, 0, 0],
            ),
        ),
    ] {
        b.row(name, |b| {
            let (fixture, object, mesh) = functions;
            let fragment = StageFunction::of(b.library(FRAGMENT.0)?, FRAGMENT.1);
            let colors = [WORDS];
            let spec = MeshPipelineSpec::new(StageFunction::named(mesh), fragment, &colors)
                .launched_by(StageFunction::named(object));
            let pipeline = b.mesh_pipeline_of(fixture, &spec)?;
            let buffer = b.words(&words)?;
            let size = [4, 4];
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, size))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            b.render(&[RenderWork::Pass(pass.drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::ObjectBuffer {
                    buffer,
                    offset: 0,
                    index: 0,
                },
                RenderStep::DrawObjectThreadgroups {
                    groups,
                    object: threads,
                    mesh: [1; 3],
                },
            ]))])?;
            let held = b.read(buffer, 4 * words.len())?;
            b.shows("words", held, Element::U32, 4);
            b.shows_texels("texels", target, size, Element::U32, 4)
        });
    }
}

fn memory(b: &mut Bench<'_>) {
    const FRAGMENT: (&str, &str) = ("mesh_object_grid", "mesh_object_grid_fragment");
    const MESH: &str = "mesh_payload_words";
    const SIZE: [u32; 2] = [4, 4];
    b.row("sixteen-threads", |b| {
        let fragment = StageFunction::of(b.library(FRAGMENT.0)?, FRAGMENT.1);
        let mesh = StageFunction::of(b.library("forms/mesh_payload_words")?, MESH);
        let colors = [ColorState::new(PixelFormat::RGBA32Uint)];
        let spec = MeshPipelineSpec::new(mesh, fragment, &colors)
            .launched_by(StageFunction::named("mesh_object_memory_sums"));
        let pipeline = b.mesh_pipeline_of("mesh_object_memory", &spec)?;
        let input: Vec<u32> = (0..16).map(|thread| 2 + 5 * thread).collect();
        let input = b.words(&input)?;
        let words = b.words(&[0; 8])?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIZE))?;
        let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
        b.render(&[RenderWork::Pass(pass.drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::ObjectBuffer {
                buffer: input,
                offset: 0,
                index: 0,
            },
            RenderStep::ObjectThreadgroupMemory {
                length: 64,
                index: 0,
            },
            RenderStep::ObjectThreadgroupMemory {
                length: 256,
                index: 1,
            },
            RenderStep::MeshBuffer {
                buffer: words,
                offset: 0,
                index: 0,
            },
            RenderStep::DrawObjectThreadgroups {
                groups: [1; 3],
                object: [16, 1, 1],
                mesh: [8, 1, 1],
            },
        ]))])?;
        let held = b.read(words, 32)?;
        b.shows("payload", held, Element::U32, 4);
        Ok(())
    });
}

fn memory_or_null(b: &mut Bench<'_>) {
    const FRAGMENT: (&str, &str) = ("mesh_object_grid", "mesh_object_grid_fragment");
    for (row, library) in [
        ("optimized", "shader_programs/object_memory_null"),
        ("unoptimized", "shader_programs/object_memory_null_o0"),
    ] {
        b.row(row, |b| {
            let fragment = StageFunction::of(b.library(FRAGMENT.0)?, FRAGMENT.1);
            let mesh =
                StageFunction::of(b.library("forms/mesh_payload_words")?, "mesh_payload_words");
            let colors = [ColorState::new(PixelFormat::RGBA32Uint)];
            let spec = MeshPipelineSpec::new(mesh, fragment, &colors)
                .launched_by(StageFunction::named("object_memory_null"));
            let pipeline = b.mesh_pipeline_of(library, &spec)?;
            let input: Vec<u32> = (0..32).map(|thread| 2 + 5 * thread).collect();
            let input = b.words(&input)?;
            let words = b.words(&[0; 8])?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, [4, 4]))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            let memory = |length, index| RenderStep::ObjectThreadgroupMemory { length, index };
            b.render(&[RenderWork::Pass(pass.drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::ObjectBuffer {
                    buffer: input,
                    offset: 0,
                    index: 0,
                },
                memory(512, 0),
                memory(1024, 1),
                RenderStep::MeshBuffer {
                    buffer: words,
                    offset: 0,
                    index: 0,
                },
                RenderStep::DrawObjectThreadgroups {
                    groups: [1; 3],
                    object: [32, 1, 1],
                    mesh: [8, 1, 1],
                },
            ]))])?;
            let held = b.read(words, 32)?;
            b.shows("payload", held, Element::U32, 4);
            Ok(())
        });
    }
}

fn structs(b: &mut Bench<'_>) {
    const FRAGMENT: (&str, &str) = ("mesh_object_grid", "mesh_object_grid_fragment");
    const SIZE: [u32; 2] = [4, 4];
    const OPTIMIZED: &str = "shader_programs/payload_structs";
    const UNOPTIMIZED: &str = "shader_programs/payload_structs_unoptimized";
    for (name, fixture, mesh) in [
        ("structs", OPTIMIZED, "payload_structs_mesh"),
        ("structs-unoptimized", UNOPTIMIZED, "payload_structs_mesh"),
        ("words", OPTIMIZED, "payload_words_mesh"),
        ("words-unoptimized", UNOPTIMIZED, "payload_words_mesh"),
    ] {
        b.row(name, |b| {
            let fragment = StageFunction::of(b.library(FRAGMENT.0)?, FRAGMENT.1);
            let colors = [ColorState::new(PixelFormat::RGBA32Uint)];
            let spec = MeshPipelineSpec::new(StageFunction::named(mesh), fragment, &colors)
                .launched_by(StageFunction::named("payload_structs_object"));
            let pipeline = b.mesh_pipeline_of(fixture, &spec)?;
            let input = b.words(&[0x0001_2345, 0x0089_abc0, 77, 0xfedc_ba98])?;
            let words = b.words(&[0; 8])?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIZE))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            b.render(&[RenderWork::Pass(pass.drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::ObjectBuffer {
                    buffer: input,
                    offset: 0,
                    index: 0,
                },
                RenderStep::MeshBuffer {
                    buffer: words,
                    offset: 0,
                    index: 0,
                },
                RenderStep::DrawObjectThreadgroups {
                    groups: [1; 3],
                    object: [4, 1, 1],
                    mesh: [4, 1, 1],
                },
            ]))])?;
            let held = b.read(words, 32)?;
            b.shows("words", held, Element::U32, 4);
            Ok(())
        });
    }
}

fn constants(b: &mut Bench<'_>) {
    const FIXTURE: &str = "unspecialized_stage_functions";
    /// No edge of the triangle, half of the target's upper right quarter or twice as wide, passes a
    /// pixel's centre.
    const SIZE: [u32; 2] = [8, 6];
    const COLOR: ColorState = ColorState::new(PixelFormat::RGBA8Unorm);
    const OBJECT: &str = "unspecialized_object";
    const FREE: &str = "unspecialized_mesh_free";
    const GATED: &str = "unspecialized_mesh";
    let values = [
        ConstantValue {
            at: ConstantAt::Index(5),
            data_type: DataType::Float,
            bytes: 2.0f32.to_le_bytes().to_vec(),
        },
        ConstantValue {
            at: ConstantAt::Index(6),
            data_type: DataType::UInt,
            bytes: 1u32.to_le_bytes().to_vec(),
        },
    ];
    /// The state of `mesh`, launched by `object`, each made with the values beside its name.
    fn state<'a>(
        b: &mut Bench<'_>,
        (mesh, object): (StageFunction<'a>, Option<StageFunction<'a>>),
    ) -> Result<crate::case::Handle, Abort> {
        let red = StageFunction::named("unspecialized_fragment_free");
        let mut spec = MeshPipelineSpec::new(mesh, red, &[COLOR]);
        spec.object = object;
        b.mesh_pipeline_of(FIXTURE, &spec)
    }
    let object = StageFunction::named(OBJECT);
    for (name, stages) in [
        ("no-constants", (StageFunction::named(FREE), None)),
        (
            "mesh-with-values",
            (StageFunction::named(GATED).specialized(&values), None),
        ),
        (
            "both-with-values",
            (
                StageFunction::named(GATED).specialized(&values),
                Some(object.specialized(&values)),
            ),
        ),
    ] {
        b.row(name, |b| {
            let pipeline = state(b, stages)?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            let (groups, mesh) = ([1; 3], [3, 1, 1]);
            let draw = match stages.1 {
                Some(_) => RenderStep::DrawObjectThreadgroups {
                    groups,
                    object: [1; 3],
                    mesh,
                },
                None => RenderStep::DrawMeshThreadgroups { groups, mesh },
            };
            b.render(&[RenderWork::Pass(
                pass.drawing(vec![RenderStep::Pipeline(pipeline), draw]),
            )])?;
            b.shows_texels("texels", target, SIZE, Element::U8, 4)
        });
    }
}

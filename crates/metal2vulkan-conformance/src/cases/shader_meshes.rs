//! What mesh functions hand a fragment function and what object and mesh functions compute: members
//! that exist under a function constant, the amplification's inputs of a draw that amplifies
//! nothing, a primitive's slice and viewport, SIMD-group and quad-group functions, and the vertex a
//! mesh primitive's flat inputs are read from.
//!
//! | case | what its rows read |
//! |---|---|
//! | [`GATED`] | a vertex member and a primitive member under a constant that holds and one that does not |
//! | [`AMPLIFIED`] | `[[amplification_id]]` and `[[amplification_count]]` of a draw of one view, and whether Metal makes the state for two |
//! | [`LAYERED`] | a primitive's `[[render_target_array_index]]` and `[[viewport_array_index]]` |
//! | [`TYPED`] | vertex and primitive data of one to four lanes of numbers of 16 and of 32 bits, and a slice and a viewport named by `uchar`s |
//! | [`BOOLS`] | vertex and primitive data of `bool`s of one to three lanes |
//! | [`BYTES`] | flat data of one to four lanes of `char`s, `uchar`s and `bool`s, and `half`s at the centroid and at each sample, of a vertex function, of a mesh's vertices and of its primitive |
//! | [`SIMD`] | each thread's sum, prefix sum, ballot and shuffles over its simdgroup and its quads |
//! | [`STATED`] | the threads, simdgroups and quadgroups a draw states for a threadgroup, whole and partial, and the amplification count, as arguments and at program scope |
//! | [`SIZES`] | the width an object function and the height and level count a mesh function ask of a texture, another's and the pass's own attachment |
//! | [`PROVOKING`] | the flat inputs and the heaviest barycentric weight of a mesh's shuffled triangles and lines, by `setProvokingVertexMode:` |
//!
//! A threadgroup that uses a SIMD-group function has four threads, so that one simdgroup of any
//! width a device has holds them all.
//!
//! # Why this family is safe
//!
//! Every draw is of at most nine object threadgroups and two mesh threadgroups each, a mesh of at
//! most twelve vertices and six primitives, every one written. Each slice and viewport index is one
//! the pass has. No fixture loops.

use crate::case::{Abort, Case, Handle};
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::render::{
    ColorState, MeshPipelineSpec, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, StageFunction, TargetShape, TargetSpec, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// The cases' names.
pub const GATED: &str = "shader-mesh-gated-members";
pub const AMPLIFIED: &str = "shader-mesh-amplification-inputs";
pub const LAYERED: &str = "shader-mesh-slices-and-viewports";
pub const TYPED: &str = "shader-mesh-output-types";
pub const BOOLS: &str = "shader-mesh-bools";
pub const BYTES: &str = "shader-varyings-of-bytes";
pub const SIMD: &str = "shader-mesh-simd-groups";
pub const STATED: &str = "shader-mesh-dispatch-sizes";
pub const SIZES: &str = "shader-mesh-texture-sizes";
pub const PROVOKING: &str = "shader-mesh-provoking-vertex";

/// The notice of a fragment function that reads an interpolated value.
const INTERPOLATED: [Degradation; 1] = [Degradation::DeviceInterpolation];

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(GATED, gated).announcing(&INTERPOLATED)),
        Box::new(Scene::new(AMPLIFIED, amplified).announcing(&INTERPOLATED)),
        Box::new(Scene::new(LAYERED, layered).announcing(&INTERPOLATED)),
        Box::new(Scene::new(TYPED, typed)),
        Box::new(Scene::new(BOOLS, bools)),
        Box::new(Scene::new(BYTES, bytes).announcing(&INTERPOLATED)),
        Box::new(Scene::new(SIMD, simd)),
        Box::new(Scene::new(STATED, stated)),
        Box::new(Scene::new(SIZES, sizes)),
        Box::new(Scene::new(PROVOKING, provoking).announcing(&INTERPOLATED)),
    ]
}

/// The fragment functions that read what a mesh function's own library reads nowhere.
const READS: &str = "examples/mesh_member_reads";

/// The mesh functions' triangle covers half of the target's upper right quarter: at these sides no
/// edge of it passes a pixel's centre, and the interpolated values, in sixteenths, lie off a half.
const SIZE: [u32; 2] = [8, 6];

/// Attachments whose texels are a fragment function's words.
const WORDS: ColorState = ColorState::new(PixelFormat::RGBA32Uint);

/// One draw of one mesh threadgroup of `threads` threads, no object function before it.
const fn mesh(threads: u32) -> RenderStep {
    RenderStep::DrawMeshThreadgroups {
        groups: [1; 3],
        mesh: [threads, 1, 1],
    }
}

/// Emit at `name` the words of one draw of `pipeline`.
fn shows_drawn(b: &mut Bench<'_>, name: &str, pipeline: Handle) -> Result<(), Abort> {
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIZE))?;
    let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
    b.render(&[RenderWork::Pass(
        pass.drawing(vec![RenderStep::Pipeline(pipeline), mesh(3)]),
    )])?;
    b.shows_texels(name, target, SIZE, Element::U32, 4)
}

fn gated(b: &mut Bench<'_>) {
    const FIXTURE: &str = "mesh_gated";
    for (name, holds, reads) in [
        ("members", true, "mesh_member_reads_tinted"),
        ("members-unread", true, "mesh_member_reads"),
        ("no-members", false, "mesh_member_reads"),
    ] {
        b.row(name, |b| {
            let constants = [ConstantValue::bool_at(0, holds)];
            let reads = StageFunction::of(b.library(READS)?, reads);
            let mesh = StageFunction::named(FIXTURE).specialized(&constants);
            let spec = MeshPipelineSpec::new(mesh, reads, &[WORDS]);
            let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
            shows_drawn(b, "words", pipeline)
        });
    }
}

fn amplified(b: &mut Bench<'_>) {
    const FIXTURE: &str = "mesh_amplified";
    const VIEW: &str = "mesh_member_reads_view";
    const GATED_ENTRY: &str = "mesh_amplified_gated";
    for (name, entry, holds) in [
        ("id-and-count", FIXTURE, None),
        ("id-under-a-constant", GATED_ENTRY, Some(true)),
        ("no-id", GATED_ENTRY, Some(false)),
    ] {
        b.row(name, |b| {
            let constants = holds.map(|holds| [ConstantValue::bool_at(0, holds)]);
            let view = StageFunction::of(b.library(READS)?, VIEW);
            let mut mesh = StageFunction::named(entry);
            mesh.constants = constants.as_ref().map(|values| values.as_slice());
            let spec = MeshPipelineSpec::new(mesh, view, &[WORDS]);
            let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
            shows_drawn(b, "words", pipeline)
        });
    }
    b.row("state-of-two-views", |b| {
        let view = StageFunction::of(b.library(READS)?, VIEW);
        b.library(FIXTURE)?;
        b.shows_whether_made("made", |b| {
            let mesh = StageFunction::named(FIXTURE);
            let spec = MeshPipelineSpec::new(mesh, view, &[WORDS]).amplified(2);
            b.mesh_pipeline_of(FIXTURE, &spec)
        })
    });
}

fn layered(b: &mut Bench<'_>) {
    const FIXTURE: &str = "mesh_amplified";
    const LAYERS: u32 = 3;
    /// Each draw's slice and viewport.
    const PLACES: [[u32; 2]; 3] = [[0, 2], [2, 1], [1, 0]];
    /// Two viewports' worth of [`SIZE`] each way.
    const SIDES: [u32; 2] = [2 * SIZE[0], 2 * SIZE[1]];
    b.row("draws", |b| {
        let reads = StageFunction::of(b.library(READS)?, "mesh_member_reads_layer");
        let entry = StageFunction::named("mesh_layered");
        let pipeline =
            b.mesh_pipeline_of(FIXTURE, &MeshPipelineSpec::new(entry, reads, &[WORDS]))?;
        let spec = TargetSpec::plain(PixelFormat::RGBA32Uint, SIDES);
        let target = b.target(&spec.shaped(TargetShape::array(LAYERS)))?;
        let [width, height] = SIZE.map(f64::from);
        let viewports = [[0.0, 0.0], [width, 0.0], [0.0, height]]
            .map(|origin| ViewportRect::new(origin, [width, height]));
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::Viewports(viewports.to_vec()),
        ];
        for place in PLACES {
            steps.push(RenderStep::MeshBuffer {
                buffer: b.words(&place)?,
                offset: 0,
                index: 0,
            });
            steps.push(mesh(3));
        }
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color])
                .layered(LAYERS)
                .drawing(steps),
        )])?;
        for layer in 0..LAYERS {
            let at = (ReadAt::new(0, layer), Plane::Whole);
            let texels = b.texels_at(target, at, SIDES, Element::U32, 4)?;
            b.shows(
                &format!("slice-{layer}"),
                texels,
                Element::U32,
                4 * SIDES[0],
            );
        }
        Ok(())
    });
}

fn typed(b: &mut Bench<'_>) {
    const FIXTURE: &str = "forms/mesh_output_types";
    const LAYERS: u32 = 3;
    /// A block of the types' texels.
    const BLOCK: [u32; 2] = [4, 4];
    /// The first number of a draw's data, its slice and its viewport.
    const DRAWS: [[u32; 3]; 2] = [[1, 2, 1], [101, 1, 0]];
    b.row("draws", |b| {
        let reads = StageFunction::named("mesh_output_types_fragment");
        let entry = StageFunction::named("mesh_output_types");
        let pipeline =
            b.mesh_pipeline_of(FIXTURE, &MeshPipelineSpec::new(entry, reads, &[WORDS]))?;
        let sides = [2 * BLOCK[0], BLOCK[1]];
        let spec = TargetSpec::plain(PixelFormat::RGBA32Uint, sides);
        let target = b.target(&spec.shaped(TargetShape::array(LAYERS)))?;
        let [width, height] = BLOCK.map(f64::from);
        let viewports = [0.0, width].map(|x| ViewportRect::new([x, 0.0], [width, height]));
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::Viewports(viewports.to_vec()),
        ];
        for draw in DRAWS {
            steps.push(RenderStep::MeshBuffer {
                buffer: b.words(&draw)?,
                offset: 0,
                index: 0,
            });
            steps.push(mesh(3));
        }
        let color = PassColor::cleared(target, [0.0; 4]);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![color])
                .layered(LAYERS)
                .drawing(steps),
        )])?;
        for layer in 0..LAYERS {
            let at = (ReadAt::new(0, layer), Plane::Whole);
            let texels = b.texels_at(target, at, sides, Element::U32, 4)?;
            b.shows(
                &format!("slice-{layer}"),
                texels,
                Element::U32,
                4 * sides[0],
            );
        }
        Ok(())
    });
}

fn bools(b: &mut Bench<'_>) {
    const FIXTURE: &str = "mesh_bools";
    const SIDES: [u32; 2] = [16, 8];
    b.row("draw", |b| {
        let spec = MeshPipelineSpec::new(
            StageFunction::named("mesh_bools"),
            StageFunction::named("mesh_bools_fragment"),
            &[WORDS],
        );
        let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIDES))?;
        let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
        b.render(&[RenderWork::Pass(
            pass.drawing(vec![RenderStep::Pipeline(pipeline), mesh(6)]),
        )])?;
        b.shows_texels("words", target, SIDES, Element::U32, 4)
    });
}

fn bytes(b: &mut Bench<'_>) {
    const FIXTURE: &str = "forms/varyings_of_bytes";
    const SIDES: [u32; 2] = [4, 4];
    /// A vertex's first `char`, its first `uchar` and its truths, then the primitive's.
    const DATA: [i32; 6] = [-60, 200, 0b10_1101_0010, -128, 246, 0b01_0110_1011];
    let data = DATA.map(i32::cast_unsigned);
    b.row("vertex", |b| {
        let colors = [Some(WORDS)];
        let spec = RenderPipelineSpec::new("hands_bytes", "shows_bytes", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let buffer = b.words(&data)?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIDES))?;
        let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
        b.render(&[RenderWork::Pass(pass.drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::VertexBuffer {
                buffer,
                offset: 0,
                index: 0,
            },
            RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            },
        ]))])?;
        b.shows_texels("words", target, SIDES, Element::U32, 4)
    });
    for (name, reads) in [
        ("mesh", "shows_bytes"),
        ("primitive-of-a-mesh", "shows_primitive"),
    ] {
        b.row(name, |b| {
            let entry = StageFunction::named("meshes_bytes");
            let reads = StageFunction::named(reads);
            let pipeline =
                b.mesh_pipeline_of(FIXTURE, &MeshPipelineSpec::new(entry, reads, &[WORDS]))?;
            let buffer = b.words(&data)?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIDES))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            b.render(&[RenderWork::Pass(pass.drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::MeshBuffer {
                    buffer,
                    offset: 0,
                    index: 0,
                },
                mesh(3),
            ]))])?;
            b.shows_texels("words", target, SIDES, Element::U32, 4)
        });
    }
}

fn simd(b: &mut Bench<'_>) {
    const FIXTURE: &str = "mesh_simd";
    /// The bytes of the records a threadgroup writes from: 64 of four words.
    const GROUP: usize = 64 * 16;
    /// The bytes of a threadgroup's four threads' records.
    const THREADS: usize = 4 * 16;
    const COLOR: ColorState = ColorState::new(PixelFormat::RGBA8Unorm);
    // Each row's object function, its threadgroups, and the mesh threadgroups each launches.
    for (name, object, objects, meshes) in [
        ("objects", "mesh_simd_object", 2u32, 0u32),
        ("quads-of-objects", "mesh_simd_quads_object", 2, 0),
        ("meshes", "mesh_simd_object", 1, 2),
    ] {
        b.row(name, |b| {
            let spec = MeshPipelineSpec::new(
                StageFunction::named("mesh_simd_mesh"),
                StageFunction::named("mesh_simd_fragment"),
                &[COLOR],
            )
            .launched_by(StageFunction::named(object));
            let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
            // The mesh threadgroups' records lie past two object threadgroups'.
            let control = b.words(&[meshes, 2 * 64, 0, 0])?;
            let out = b.zeroed(4 * GROUP)?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            for (index, buffer) in [(0, control), (1, out)] {
                let offset = 0;
                steps.push(RenderStep::ObjectBuffer {
                    buffer,
                    offset,
                    index,
                });
                steps.push(RenderStep::MeshBuffer {
                    buffer,
                    offset,
                    index,
                });
            }
            steps.push(RenderStep::DrawObjectThreadgroups {
                groups: [objects, 1, 1],
                object: [4, 1, 1],
                mesh: [4, 1, 1],
            });
            b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
            let records = b.read(out, 4 * GROUP)?;
            for (group, bytes) in records.chunks(GROUP).enumerate() {
                let live = bytes[..THREADS].to_vec();
                b.shows(&format!("threadgroup-{group}"), live, Element::U32, 4);
            }
            let past =
                (records.chunks(GROUP)).all(|bytes| bytes[THREADS..].iter().all(|&v| v == 0));
            b.shows_value("no-thread-past-the-fourth", Value::Bool(past));
            Ok(())
        });
    }
}

fn stated(b: &mut Bench<'_>) {
    const FIXTURE: &str = "examples/mesh_dispatch_sizes";
    /// The words of a threadgroup's record, and the records of each stage.
    const RECORD: u32 = 8;
    const RECORDS: u32 = 16;
    const COLOR: ColorState = ColorState::new(PixelFormat::RGBA8Unorm);
    // Two whole object threadgroups of 45 threads, past a simdgroup; nine over 11 by 5 threads, of
    // which the last of a row and of a column are partial; and a mesh function alone.
    let whole = RenderStep::DrawObjectThreadgroups {
        groups: [2, 1, 1],
        object: [9, 5, 1],
        mesh: [3, 4, 3],
    };
    let partial = RenderStep::DrawObjectThreads {
        threads: [11, 5, 1],
        object: [4, 2, 1],
        mesh: [7, 1, 1],
    };
    let alone = RenderStep::DrawMeshThreadgroups {
        groups: [2, 1, 1],
        mesh: [3, 4, 3],
    };
    for (inputs, object, mesh) in [
        ("uint", "sizes_object", "sizes_mesh"),
        ("ushort", "sizes_object_ushort", "sizes_mesh_ushort"),
        ("program-scope", "sizes_object_global", "sizes_mesh_global"),
    ] {
        for (name, draw) in [("whole", &whole), ("partial", &partial), ("alone", &alone)] {
            b.row(&format!("{inputs}-{name}"), |b| {
                let mut spec = MeshPipelineSpec::new(
                    StageFunction::named(mesh),
                    StageFunction::named("sizes_fragment"),
                    &[COLOR],
                );
                if name != "alone" {
                    spec = spec.launched_by(StageFunction::named(object));
                }
                let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
                let length = (2 * RECORDS * RECORD * 4) as usize;
                let buffer = b.zeroed(length)?;
                let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
                let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
                let (offset, index) = (0, 0);
                let mut steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::MeshBuffer {
                        buffer,
                        offset,
                        index,
                    },
                ];
                if name != "alone" {
                    steps.push(RenderStep::ObjectBuffer {
                        buffer,
                        offset,
                        index,
                    });
                }
                steps.push(draw.clone());
                b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
                let mut records = b.read(buffer, length)?;
                let meshes = records.split_off(length / 2);
                b.shows("object-threadgroups", records, Element::U32, RECORD);
                b.shows("mesh-threadgroups", meshes, Element::U32, RECORD);
                Ok(())
            });
        }
    }
}

fn sizes(b: &mut Bench<'_>) {
    const FIXTURE: &str = "examples/size_queries";
    /// The sides of the texture the functions ask, of three levels.
    const ASKED: [u32; 2] = [7, 5];
    for name in ["another-texture", "the-attachment"] {
        b.row(name, |b| {
            let colors = [ColorState::new(PixelFormat::RGBA8Unorm)];
            let spec = MeshPipelineSpec::new(
                StageFunction::named("size_mesh"),
                StageFunction::named("seen_fragment"),
                &colors,
            )
            .launched_by(StageFunction::named("size_object"));
            let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
            let target = b.target(&TargetSpec::read(PixelFormat::RGBA8Unorm, SIZE))?;
            let texture = match name {
                "the-attachment" => target,
                _ => b.target(
                    &TargetSpec::read(PixelFormat::RGBA8Unorm, ASKED).shaped(TargetShape::chain(3)),
                )?,
            };
            let index = 0;
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            b.render(&[RenderWork::Pass(pass.drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::ObjectTexture { texture, index },
                RenderStep::MeshTexture { texture, index },
                RenderStep::DrawObjectThreadgroups {
                    groups: [1; 3],
                    object: [1; 3],
                    mesh: [1; 3],
                },
            ]))])?;
            b.shows_texels("colors", target, SIZE, Element::U8, 4)
        });
    }
}

fn provoking(b: &mut Bench<'_>) {
    const FIXTURE: &str = "rt6_provoking_mesh";
    const SIDE: u32 = 32;
    /// Pixels well inside the last triangle drawn over them, each near one of its vertices: those
    /// of (0, 1, 2) but the last, which others cover, then of (5, 3, 4), (8, 6, 7) and (10, 11, 9).
    const NEAR: [[u32; 2]; 11] = [
        [3, 28],
        [27, 27],
        [24, 28],
        [29, 2],
        [3, 7],
        [3, 18],
        [13, 29],
        [28, 15],
        [28, 22],
        [8, 25],
        [17, 3],
    ];
    const FORMATS: [PixelFormat; 3] = [
        PixelFormat::RGBA32Float,
        PixelFormat::RGBA32Float,
        PixelFormat::RGBA32Uint,
    ];
    for (name, entry, fragment) in [
        ("triangles", "pm_triangles", "pm_flat"),
        ("triangles-and-weights", "pm_triangles", "pm_both"),
        ("weights-of-triangles", "pm_triangles", "pm_weights"),
        ("lines", "pm_lines", "pm_flat"),
    ] {
        b.row(name, |b| {
            let colors = FORMATS.map(ColorState::new);
            let spec = MeshPipelineSpec::new(
                StageFunction::named(entry),
                StageFunction::named(fragment),
                &colors,
            );
            let pipeline = b.mesh_pipeline_of(FIXTURE, &spec)?;
            for (mode, value) in [("first", 0), ("last", 1)] {
                let mut targets = Vec::new();
                for format in FORMATS {
                    targets.push(b.target(&TargetSpec::plain(format, [SIDE; 2]))?);
                }
                let attached = (targets.iter())
                    .map(|target| PassColor::cleared(*target, [0.0; 4]))
                    .collect();
                b.render(&[RenderWork::Pass(RenderPass::clearing(attached).drawing(
                    vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::ProvokingVertexMode(value),
                        mesh(12),
                    ],
                ))])?;
                let ids = b.texels(targets[2], [SIDE; 2], Element::U32, 4)?;
                if entry == "pm_lines" {
                    // Which pixels a line covers is the device's own; that each of the six covers
                    // some is not, and what each reads there is the mode's.
                    let mut read: Vec<u8> = (ids.chunks(16))
                        .filter(|texel| texel[12] != 0)
                        .map(|texel| texel[0])
                        .collect();
                    read.sort_unstable();
                    read.dedup();
                    read.resize(12, u8::MAX);
                    b.shows(&format!("ids-{mode}"), read, Element::U8, 12);
                    continue;
                }
                let at = |[x, y]: [u32; 2]| ((y * SIDE + x) * 16) as usize;
                if fragment != "pm_weights" {
                    let read = NEAR.iter().map(|&pixel| ids[at(pixel)]).collect();
                    b.shows(&format!("ids-{mode}"), read, Element::U8, 11);
                }
                if fragment != "pm_flat" {
                    let texels = b.texels(targets[0], [SIDE; 2], Element::F32, 4)?;
                    let heaviest = (NEAR.iter())
                        .map(|&pixel| {
                            let words = texels[at(pixel)..at(pixel) + 12].as_chunks::<4>().0;
                            let weight = |lane: u8| f32::from_le_bytes(words[usize::from(lane)]);
                            (0u8..3)
                                .max_by(|&a, &b| weight(a).total_cmp(&weight(b)))
                                .unwrap_or_default()
                        })
                        .collect();
                    b.shows(&format!("heaviest-{mode}"), heaviest, Element::U8, 11);
                }
            }
            Ok(())
        });
    }
}

//! What Metal reflects of functions whose metadata states an argument in a less usual form.
//!
//! The Metal compiler writes one node of metadata for each argument of a function, and the node's
//! form follows the deployment target and how the argument is declared and used. The fixtures of
//! `fixtures/public/metadata/` hold those forms, each source compiled for the targets whose forms
//! differ: before macOS 12 a node says nothing of an argument no instruction uses, and before
//! macOS 13 nothing of a buffer's address space. This family asks of each fixture what
//! [`super::reflection_answers`] asks of its own: every function's facts, the library's own
//! reflection, and the reflection of a pipeline of each function, a function that reads constants
//! made with them false and true. `fixture-NAME` and `drawn-NAME`, by the same fixture's name,
//! run the same functions.
//!
//! | fixture | the arguments |
//! |---|---|
//! | `unused_arguments`, `unused_draws`, `unused_mesh` | arguments of every kind that no instruction uses |
//! | `gated_arguments`, `gated_draws` | arguments of every kind that a constant leaves out |
//! | `placed_by_constants` | textures, buffers and colors whose place is a constant, alone and gated by another |
//! | `nested_structs` | structs four deep, in plain buffers and in argument buffers |
//! | `held_members`, `mesh_members` | argument buffers' members held by reference and by a pointer of no type, and arguments without names |
//! | `output_forms` | outputs that are invariant, shared by the views, ordered or gated |
//! | `tile_forms` | imageblocks and a tile's memory, gated and unused |
//! | `stitched_types`, `linked_types` | a function of each type a stitched function takes |
//! | `intersection_forms` | the values an intersection function takes, unused |
//! | `open_gl_language` | the uniforms, attributes, texture and threadgroup memory of a program in the form Apple's OpenGL front end gives one, in a module that states GLSL as its language |
//!
//! A pipeline here states one color attachment, so a function that reads or writes a second one
//! is asked of alone. Every site compares whole; nothing is dispatched or drawn.

use super::reflection_answers::{
    kernels, of_functions, patches, stage_in, stepped, Pipeline, ReflectionAnswersCase, Specialized,
};
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::reflected_programs::ReflectedProgram;
use crate::render::{TessellationState, VertexAttribute, VertexBufferLayout, VertexLayout};
use metal2vulkan::metal::{
    AttributeFormat, DataType, PrimitiveTopologyClass, VertexFormat, VertexStepFunction,
};

/// Every constant a gated fixture declares, each `value`.
fn gates(value: bool) -> Vec<ConstantValue> {
    vec![
        ConstantValue::bool_at(0, value),
        ConstantValue::bool_at(1, value),
    ]
}

/// The constants of `placed_by_constants`: its two places, and its gate.
fn places(first: u32, second: u32, gate: bool) -> Vec<ConstantValue> {
    let at = |index, value: u32| ConstantValue {
        at: ConstantAt::Index(index),
        data_type: DataType::UInt,
        bytes: value.to_le_bytes().to_vec(),
    };
    vec![at(0, first), at(1, second), ConstantValue::bool_at(2, gate)]
}

/// Each function made with its constants false and true, `$values` of a `bool`.
macro_rules! made_both_ways {
    ($values:expr, $($entry:literal),+ $(,)?) => {
        vec![$(
            (concat!($entry, "-false"), $entry, $values(false)),
            (concat!($entry, "-true"), $entry, $values(true)),
        )+]
    };
}

/// The pipelines of the kernels `made`.
fn kernels_made(made: Vec<Specialized>) -> Vec<Pipeline> {
    (made.into_iter())
        .map(|(site, entry, values)| (site, ReflectedProgram::specialized(entry, values)))
        .collect()
}

const TRIANGLES: PrimitiveTopologyClass = PrimitiveTopologyClass::Triangle;

/// The drawing pipeline of `vertex` and `fragment`, both made with `constants`, for
/// primitives of `topology`: some of the vertex functions write a layer, which Metal wants it for.
fn drawn_with(
    [vertex, fragment]: [&'static str; 2],
    constants: Vec<ConstantValue>,
    inputs: Option<VertexLayout<'static>>,
    topology: PrimitiveTopologyClass,
) -> ReflectedProgram {
    ReflectedProgram::Specialized {
        vertex,
        fragment,
        constants,
        inputs,
        tessellation: None,
        topology,
    }
}

/// What `unused_vertex` fetches.
const UNUSED_FETCH: VertexLayout<'static> = VertexLayout::new(
    &[
        VertexAttribute::new(0, VertexFormat::Float4, 0, 0),
        VertexAttribute::new(1, VertexFormat::Float2, 16, 0),
    ],
    &[VertexBufferLayout::per_vertex(0, 24)],
);

/// What `gated_vertex` fetches, whatever its constant.
const GATED_FETCH: VertexLayout<'static> = VertexLayout::new(
    &[
        VertexAttribute::new(0, VertexFormat::Float4, 0, 0),
        VertexAttribute::new(1, VertexFormat::Float4, 16, 0),
        VertexAttribute::new(2, VertexFormat::Float4, 32, 0),
    ],
    &[VertexBufferLayout::per_vertex(0, 48)],
);

/// The control points and the patch's own data of `unused_patch`.
const PATCH: VertexLayout<'static> = VertexLayout::new(
    &[
        VertexAttribute::new(0, VertexFormat::Float4, 0, 20),
        VertexAttribute::new(1, VertexFormat::Float4, 0, 21),
    ],
    &[
        stepped(20, 16, VertexStepFunction::PerPatchControlPoint),
        stepped(21, 16, VertexStepFunction::PerPatch),
    ],
);

/// The control points and the patch's own data of `gated_patch`.
const GATED_PATCH: VertexLayout<'static> = VertexLayout::new(
    &[
        VertexAttribute::new(0, VertexFormat::Float4, 0, 20),
        VertexAttribute::new(1, VertexFormat::Float4, 16, 20),
        VertexAttribute::new(4, VertexFormat::Float4, 32, 20),
        VertexAttribute::new(2, VertexFormat::Float4, 0, 21),
        VertexAttribute::new(3, VertexFormat::Float4, 16, 21),
    ],
    &[
        stepped(20, 48, VertexStepFunction::PerPatchControlPoint),
        stepped(21, 32, VertexStepFunction::PerPatch),
    ],
);

fn unused_arguments() -> Vec<Pipeline> {
    kernels(&[
        "unused_buffers",
        "unused_argument_buffers",
        "unused_textures",
        "unused_grid",
        "unused_place",
        "unused_ray_arguments",
    ])
}

fn unused_draws() -> Vec<Pipeline> {
    let of = |fragment| ReflectedProgram::drawing(["unused_vertex", fragment], Some(UNUSED_FETCH));
    vec![
        ("vertex", of("shown")),
        ("fragment", of("unused_fragment")),
        ("patch", patches("unused_patch", Some("shown"), PATCH)),
    ]
}

fn gated_arguments_made() -> Vec<Specialized> {
    made_both_ways!(
        gates,
        "gated_buffers",
        "gated_unused_buffers",
        "gated_argument_buffers",
        "gated_textures",
        "gated_grid",
        "gated_ray_arguments",
        "gated_stage_in",
    )
}

fn gated_arguments() -> Vec<Pipeline> {
    let mut held = kernels_made(made_both_ways!(
        gates,
        "gated_buffers",
        "gated_unused_buffers",
        "gated_argument_buffers",
        "gated_textures",
        "gated_grid",
        "gated_ray_arguments",
    ));
    let attributes = [
        (0, AttributeFormat::UInt4, 20),
        (1, AttributeFormat::UInt4, 21),
    ];
    let fed = stage_in(
        "gated_stage_in",
        &attributes,
        &[(20, Some(16)), (21, Some(16))],
    );
    held.push(("stage-in-false", fed.clone().with(gates(false))));
    held.push(("stage-in-true", fed.with(gates(true))));
    held
}

fn gated_draws_made() -> Vec<Specialized> {
    made_both_ways!(
        gates,
        "gated_vertex",
        "gated_patch",
        "gated_vertex_writes",
        "gated_fragment",
        "gated_unused_fragment",
        "gated_fetch",
        "gated_place",
        "gated_view",
    )
}

fn gated_draws() -> Vec<Pipeline> {
    let mut held = Vec::new();
    for (value, sites) in [
        (false, ["unused-false", "patch-false", "view-false"]),
        (true, ["unused-true", "patch-true", "view-true"]),
    ] {
        let of = |fragment| {
            let functions = ["gated_vertex", fragment];
            drawn_with(functions, gates(value), Some(GATED_FETCH), TRIANGLES)
        };
        let patch = ReflectedProgram::Specialized {
            vertex: "gated_patch",
            fragment: "gated_shown",
            constants: gates(value),
            inputs: Some(GATED_PATCH),
            tessellation: Some(TessellationState::new()),
            topology: PrimitiveTopologyClass::Unspecified,
        };
        held.extend([
            (sites[0], of("gated_unused_fragment")),
            (sites[1], patch),
            (sites[2], of("gated_view")),
        ]);
    }
    held
}

/// [`gated_draws`] with the tables of functions, which a draw's function takes from macOS 14.
fn gated_draws_and_tables() -> Vec<Pipeline> {
    let mut held = gated_draws();
    let functions = ["gated_tables_vertex", "gated_tables_fragment"];
    held.push((
        "tables-false",
        drawn_with(functions, gates(false), None, TRIANGLES),
    ));
    held.push((
        "tables-true",
        drawn_with(functions, gates(true), None, TRIANGLES),
    ));
    held
}

/// The functions of `placed_by_constants` at places 1 and 4, their gated arguments left out and
/// there, and at places 3 and 6.
macro_rules! placed {
    ($($entry:literal),+ $(,)?) => {
        vec![$(
            (concat!($entry, "-false"), $entry, places(1, 4, false)),
            (concat!($entry, "-true"), $entry, places(1, 4, true)),
            (concat!($entry, "-elsewhere"), $entry, places(3, 6, true)),
        )+]
    };
}

fn placed_made() -> Vec<Specialized> {
    placed!(
        "placed_textures",
        "placed_texture_arrays",
        "placed_buffers_by_constants",
        "placed_vertex",
        "placed_fragment",
        "placed_fetch",
    )
}

fn placed() -> Vec<Pipeline> {
    kernels_made(placed!(
        "placed_textures",
        "placed_texture_arrays",
        "placed_buffers_by_constants",
    ))
}

fn held_members() -> Vec<Pipeline> {
    let mut held = kernels(&["held_by_kernel", "unnamed"]);
    let drawn = |functions| ReflectedProgram::drawing(functions, None);
    held.push(("drawn", drawn(["held_by_vertex", "held_by_fragment"])));
    held.push((
        "drawn-unnamed",
        drawn(["unnamed_vertex", "unnamed_fragment"]),
    ));
    held
}

fn output_forms_made() -> Vec<Specialized> {
    made_both_ways!(
        gates,
        "clipped_by_two",
        "lessened",
        "ordered",
        "shared_vertex",
        "viewed",
    )
}

fn output_forms() -> Vec<Pipeline> {
    // The vertex function writes a point's size beside its layer.
    let of = |value| {
        let shared = ["shared_vertex", "viewed"];
        drawn_with(shared, gates(value), None, PrimitiveTopologyClass::Point)
    };
    vec![
        (
            "clipped",
            ReflectedProgram::drawing(["clipped_vertex", "tinted"], None),
        ),
        ("shared-false", of(false)),
        ("shared-true", of(true)),
    ]
}

/// What `gl_vertex` fetches.
const OPEN_GL_FETCH: VertexLayout<'static> = VertexLayout::new(
    &[
        VertexAttribute::new(0, VertexFormat::Float4, 0, 20),
        VertexAttribute::new(1, VertexFormat::Float4, 16, 20),
    ],
    &[VertexBufferLayout::per_vertex(20, 32)],
);

fn open_gl() -> Vec<Pipeline> {
    let of = |fragment| ReflectedProgram::drawing(["gl_vertex", fragment], Some(OPEN_GL_FETCH));
    let mut held = kernels(&["gl_transform"]);
    held.push(("cutout", of("gl_cutout")));
    held.push(("edge", of("gl_cutout_edge")));
    held
}

fn tile_forms_made() -> Vec<Specialized> {
    made_both_ways!(gates, "gated_tile", "gated_block", "tile_memory")
}

fn tile_forms() -> Vec<Pipeline> {
    kernels_made(made_both_ways!(gates, "gated_block"))
}

/// The case and the fixture of one source compiled for one deployment target.
macro_rules! at {
    ($name:literal, $fixture:literal, $target:literal) => {
        [$name, concat!("metadata/", $fixture, "_macos", $target)]
    };
}

/// Every case of the family.
pub fn all() -> Vec<ReflectionAnswersCase> {
    const UNUSED: &[&str] = &[
        "unused_buffers",
        "unused_argument_buffers",
        "unused_textures",
        "unused_grid",
        "unused_place",
        "unused_ray_arguments",
    ];
    const UNUSED_DRAWS: &[&str] = &[
        "unused_vertex",
        "unused_vertex_writes",
        "unused_patch",
        "unused_fragment",
        "shown",
    ];
    const GATED: &[&str] = &[
        "gated_buffers",
        "gated_unused_buffers",
        "gated_argument_buffers",
        "gated_textures",
        "gated_grid",
        "gated_ray_arguments",
        "gated_stage_in",
    ];
    const GATED_DRAWS: &[&str] = &[
        "gated_vertex",
        "gated_patch",
        "dotted",
        "gated_vertex_writes",
        "gated_fragment",
        "gated_unused_fragment",
        "gated_shown",
        "gated_fetch",
        "gated_place",
        "gated_view",
    ];
    const PLACED: &[&str] = &[
        "placed_textures",
        "placed_texture_arrays",
        "placed_buffers_by_constants",
        "placed_vertex",
        "placed_fragment",
        "placed_fetch",
    ];
    const NESTED: &[&str] = &["nested_plain", "nested_arguments"];
    const HELD: &[&str] = &[
        "held_by_kernel",
        "held_by_vertex",
        "held_by_fragment",
        "written_by_vertex",
        "unnamed",
        "unnamed_vertex",
        "unnamed_fragment",
    ];
    const OPEN_GL: &[&str] = &["gl_vertex", "gl_cutout", "gl_cutout_edge", "gl_transform"];
    let mut cases = Vec::new();
    for [name, fixture] in [
        at!(
            "metadata-unused-arguments-macos11",
            "unused_arguments",
            "11"
        ),
        at!(
            "metadata-unused-arguments-macos12",
            "unused_arguments",
            "12"
        ),
        at!(
            "metadata-unused-arguments-macos26",
            "unused_arguments",
            "26"
        ),
    ] {
        cases.push(ReflectionAnswersCase {
            pipelines: unused_arguments,
            ..of_functions(name, fixture, UNUSED)
        });
    }
    for [name, fixture] in [
        at!("metadata-unused-draws-macos11", "unused_draws", "11"),
        at!("metadata-unused-draws-macos12", "unused_draws", "12"),
        at!("metadata-unused-draws-macos26", "unused_draws", "26"),
    ] {
        cases.push(ReflectionAnswersCase {
            pipelines: unused_draws,
            ..of_functions(name, fixture, UNUSED_DRAWS)
        });
    }
    for [name, fixture] in [
        at!("metadata-gated-arguments-macos12", "gated_arguments", "12"),
        at!("metadata-gated-arguments-macos26", "gated_arguments", "26"),
    ] {
        cases.push(ReflectionAnswersCase {
            specialized: gated_arguments_made,
            pipelines: gated_arguments,
            ..of_functions(name, fixture, GATED)
        });
    }
    for ([name, fixture], pipelines) in [
        (
            at!("metadata-gated-draws-macos12", "gated_draws", "12"),
            gated_draws as fn() -> Vec<Pipeline>,
        ),
        (
            at!("metadata-gated-draws-macos26", "gated_draws", "26"),
            gated_draws_and_tables,
        ),
    ] {
        cases.push(ReflectionAnswersCase {
            specialized: gated_draws_made,
            pipelines,
            ..of_functions(name, fixture, GATED_DRAWS)
        });
    }
    for [name, fixture] in [
        at!(
            "metadata-placed-by-constants-macos12",
            "placed_by_constants",
            "12"
        ),
        at!(
            "metadata-placed-by-constants-macos26",
            "placed_by_constants",
            "26"
        ),
    ] {
        cases.push(ReflectionAnswersCase {
            // The library's reflection gives a place that a constant decides an index no value of it
            // makes, so there is no answer to hold; the pipelines give each place.
            reflected: &[],
            specialized: placed_made,
            pipelines: placed,
            ..of_functions(name, fixture, PLACED)
        });
    }
    for [name, fixture] in [
        at!("metadata-nested-structs-macos12", "nested_structs", "12"),
        at!("metadata-nested-structs-macos26", "nested_structs", "26"),
    ] {
        cases.push(ReflectionAnswersCase {
            pipelines: || kernels(NESTED),
            ..of_functions(name, fixture, NESTED)
        });
    }
    for [name, fixture] in [
        at!("metadata-held-members-macos11", "held_members", "11"),
        at!("metadata-held-members-macos26", "held_members", "26"),
    ] {
        cases.push(ReflectionAnswersCase {
            pipelines: held_members,
            ..of_functions(name, fixture, HELD)
        });
    }
    cases.extend([
        ReflectionAnswersCase {
            specialized: output_forms_made,
            pipelines: output_forms,
            ..of_functions(
                "metadata-output-forms",
                "metadata/output_forms_macos26",
                &[
                    "clipped_vertex",
                    "clipped_by_two",
                    "shared_vertex",
                    "shared_clip",
                    "tinted",
                    "lessened",
                    "ordered",
                    "viewed",
                ],
            )
        },
        ReflectionAnswersCase {
            specialized: tile_forms_made,
            pipelines: tile_forms,
            ..of_functions(
                "metadata-tile-forms",
                "metadata/tile_forms_macos14",
                &[
                    "corner_vertex",
                    "block_written",
                    "unused_block",
                    "tile_memory",
                    "gated_tile",
                    "unused_tile",
                    "gated_block",
                    "tile_memory_set",
                    "four_colors",
                    "six_colors",
                    "five_written",
                    "five_read",
                    "four_written",
                    "four_read",
                ],
            )
        },
        ReflectionAnswersCase {
            pipelines: open_gl,
            ..of_functions(
                "metadata-open-gl-language",
                "metadata/open_gl_language",
                OPEN_GL,
            )
        },
        of_functions(
            "metadata-mesh-members",
            "metadata/mesh_members_macos26",
            &["mesh_of_members", "mesh_members_shown"],
        ),
        of_functions(
            "metadata-unused-mesh",
            "metadata/unused_mesh_macos26",
            &["unused_object", "unused_mesh", "mesh_shown"],
        ),
        of_functions(
            "metadata-stitched-types",
            "metadata/stitched_types_macos12",
            &[
                "of_vectors",
                "of_scalars",
                "of_structs",
                "of_matrices",
                "of_textures",
                "of_pointers",
                "of_nothing",
                "of_modes",
                "of_packed",
                "of_locals",
                "only_visible",
            ],
        ),
        of_functions(
            "metadata-linked-types",
            "metadata/linked_types_macos12",
            &["of_shapes", "of_constants", "of_void"],
        ),
        of_functions(
            "metadata-intersection-forms",
            "metadata/intersection_forms_macos14",
            &[
                "unused_triangle",
                "unused_box",
                "box_of_data",
                "instanced",
                "levels_box",
                "deep_levels",
                "levels",
            ],
        ),
    ]);
    cases
}

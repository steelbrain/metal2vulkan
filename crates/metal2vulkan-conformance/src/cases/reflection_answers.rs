//! What Metal reflects of the functions and pipelines of the reflection fixtures, whole.
//!
//! The translator derives a function's reflection from its AIR alone, by rules read off Metal's
//! answers over the fixtures of `fixtures/public/reflection/`. [`crate::cases::function_bindings`],
//! [`crate::cases::function_facts`] and the other reflecting families each take one call and a
//! few functions through it. This family takes the rest of those fixtures, one case a fixture,
//! through every call that answers of them:
//!
//! - `function/NAME`: `newFunctionWithName:` and the function's kind, its patch, its attribute
//!   lists and the function constants it reads ([`FunctionFacts::stated_node`]);
//! - `specialized/SITE`: the same of the function made with constant values, whose attributes a
//!   false constant leaves unread are inactive, and gone where it gates them;
//! - `library/NAME`: `reflectionForFunctionWithName:`, the annotation and the bindings;
//! - `pipeline/SITE`: the reflection of a pipeline of the functions, by the vertex or stage input
//!   descriptor and the constant values the site's row states.
//!
//! [`FunctionFacts::stated_node`]: crate::function_facts::FunctionFacts::stated_node
//!
//! # The cases
//!
//! | case | what its fixture is for |
//! |---|---|
//! | `reflection-annotations` | `[[user_annotation]]`, with and without |
//! | `reflection-arrays-of-holders` | structures that hold pointers, references to arrays, a texture and a sampler, taken as an array of no length by reference, which AIR describes as plain data, and by a pointer and a plain reference, which it describes as argument buffers |
//! | `reflection-arrays-in-argument-buffers` | the members of an argument buffer that lead to argument buffers, to handles alone, to an empty structure and to arrays of numbers |
//! | `reflection-arrays-of-pointers` | arrays of pointers in the constant and the device space, whose metadata states a pointer's size beside the members of the structure it leads to |
//! | `reflection-buffers` | struct, matrix, atomic, packed and unused buffers; a gated one; bindings declared out of index order; threadgroup memory |
//! | `reflection-buffers-of-handles` | buffers of textures, samplers, function tables, command buffers and acceleration structures themselves, a rate map's data, and a structure the program only declares |
//! | `reflection-constant-branches`, `-initializers`, `-loops`, `-pointers` | which functions list a constant that a module's initializer reads: by a branch, a definedness query, a loop, a stored pointer |
//! | `reflection-encoders`, `reflection-encoder-reads` | buffers of each plain struct, argument buffers of a texture and each constant type, and argument buffers whose every member is read |
//! | `reflection-filled-tables` | a kernel that binds a buffer to an intersection function table |
//! | `reflection-folded-operations` | a buffer whose every read goes into an operation a constant NaN or zero decides |
//! | `reflection-function-addresses` | a kernel lists no constant of a visible function it calls or takes the address of, and lists those of a plain function it calls |
//! | `reflection-function-kinds` | required and optional constants, and the attributes and patch of triangle and quad patches of 3, 16 and 32 points |
//! | `reflection-leftovers` | explicit imageblocks of a tile function and a kernel, a fragment function's imageblock, pipeline states in an argument buffer, and indices a constant shifts or computes |
//! | `reflection-linked-functions` | a visible and an intersection function, no stages of a pipeline, with a user annotation and without |
//! | `reflection-holders-of-objects` | what `reflection-arrays-of-holders` leaves out of its structures: acceleration structures, function tables, pipeline states, arrays of these, C arrays of pointers and textures, and arrays of numbers |
//! | `reflection-gated-points` | a patch's control points a constant leaves unread, a field of which another gates |
//! | `reflection-more-types` | the texture types of layers, faces and samples together, integer and `half` texels of each access, textures and buffers in raster order groups, and a structure five pointers below its argument buffer |
//! | `reflection-of-a-library-for-macos-N` | one source of a binding of each kind, built for eight versions of macOS: 10.11 to 12 state no address space, 10.11 to 10.15 name an attribute's placeholder, 12 and older call a SIMD group's width otherwise, 10.11 has no constants and 10.12 no argument buffers |
//! | `reflection-open-patch` | a quad patch whose function states no count of control points |
//! | `reflection-pixel-types` | buffers, members, argument buffers and threadgroup memory of the sixteen packed pixel types (`rgba8unorm<half4>`) |
//! | `reflection-references-to-arrays` | references to arrays of a known length, of none and of arrays, and pointers to arrays: one element's size and members of each, of constant, device and threadgroup memory, in kernels, a vertex and a fragment function, and as members of an argument buffer |
//! | `reflection-render` | a vertex descriptor's buffers beside the functions' own: undeclared attributes, shared buffers, buffer order, a dynamic stride, an instance step |
//! | `reflection-specialized-inputs`, `-reads` | what a false constant leaves unread: a stage input, a patch's fields, control points, and a binding of each kind |
//! | `reflection-stage-in` | a stage input descriptor's buffers, its orders and strides |
//! | `reflection-tables` | a visible function table, and the visible function itself |
//! | `reflection-tensors-in-plain-data` | a structure of tensors, by reference to an array of no length |
//! | `reflection-tessellation` | a patch's vertex descriptor, in a pipeline of no fragment function |
//! | `reflection-unstated-sizes` | buffers and threadgroup memory of a named type whose metadata leaves out its size, its alignment or both, as Apple's OpenGL front end leaves both out of a uniform block's (`uchar`, its length in `air.buffer_size` alone) |
//! | `reflection-vertex-inputs` | an attribute no instruction reads, and one a constant gates |
//! | `reflection-without-optimization` | bindings a function reads through its own variables and passes to functions of its own, as a build without optimization keeps them |
//!
//! Two answers of these fixtures are left out. `reflection_computed_indices`' library reflection
//! gives indices no value of its constant makes (28, 4294967236 and 18), so there is no answer to
//! hold; the case compares its pipelines. And a vertex or stage input attribute of a buffer the
//! descriptor lays out nowhere ends Metal's process, so no row states one.
//!
//! # Exactness
//!
//! Every site is a number, a name, a bool or an enumerator, compared whole. Each case makes
//! pipeline states and reads them; nothing is dispatched or drawn.

use crate::case::{
    Abort, Case, Input, MetalSource, Side, StageInAttribute, StageInLayout, StageInput,
    TilePipelineSpec, METAL_TILE_THREADS,
};
use crate::fixture::Fixture;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::recording::ShaderRef;
use crate::reflected_programs::{LibraryReflection, ReflectedProgram, ATTACHMENT};
use crate::render::{
    TessellationState, VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::transcript::{Node, NodeName, Observed, Sites};
use metal2vulkan::metal::{
    AttributeFormat, DataType, PixelFormat, StepFunction, VertexFormat, VertexStepFunction,
};

/// The site the library's make sits at.
const LIBRARY: &str = "library";

/// A function made with constant values: its site, its name and the values.
pub(super) type Specialized = (&'static str, &'static str, Vec<ConstantValue>);

/// A pipeline of a case: its site and what makes it.
pub(super) type Pipeline = (&'static str, ReflectedProgram);

/// Every answer one fixture is asked for.
pub struct ReflectionAnswersCase {
    pub(super) name: &'static str,
    pub(super) fixture: &'static str,
    /// The functions whose own facts the case reads.
    pub(super) functions: &'static [&'static str],
    /// The functions the library's own reflection is asked of.
    pub(super) reflected: &'static [&'static str],
    pub(super) specialized: fn() -> Vec<Specialized>,
    pub(super) pipelines: fn() -> Vec<Pipeline>,
}

/// The `bool` constant at index 0, which every gated fixture reads.
pub(super) fn gate(value: bool) -> Vec<ConstantValue> {
    vec![ConstantValue::bool_at(0, value)]
}

/// Whether a patch's function reads its control points, and whether they hold their second field.
const HELD_POINTS: [(&str, bool, bool); 4] = [
    ("read-both", true, true),
    ("read-one", true, false),
    ("unread-of-two", false, true),
    ("unread-of-one", false, false),
];

/// The two constants of [`HELD_POINTS`]' function.
fn points(read: bool, hold: bool) -> Vec<ConstantValue> {
    vec![
        ConstantValue::bool_at(0, read),
        ConstantValue::bool_at(1, hold),
    ]
}

/// An `int` constant at `index`.
fn int_at(index: u32, value: i32) -> ConstantValue {
    ConstantValue {
        at: ConstantAt::Index(index),
        data_type: DataType::Int,
        bytes: value.to_le_bytes().to_vec(),
    }
}

/// The kernels of `shader_programs/handles_by_value`.
const BY_VALUE: &[&str] = &[
    "handles_returned_and_passed",
    "pointers_nested_and_passed",
    "handles_chosen_and_passed",
    "handles_of_a_buffer_passed",
    "a_table_s_sampler_passed",
    "bindings_of_program_scope",
];

/// The constants of `sfold`: both zeros, a quiet and a signalling NaN, and a NaN of `half`.
fn deciding() -> Vec<ConstantValue> {
    let floats = [0, 0x8000_0000, 0xffc1_2345, 0x7f81_2345];
    let halves = [0, 0x8000, 0x7d01];
    let of = |index: usize, data_type, bytes: &[u8]| ConstantValue {
        at: ConstantAt::Index(index as u32),
        data_type,
        bytes: bytes.to_vec(),
    };
    let floats = floats.map(u32::to_le_bytes).into_iter().enumerate();
    let halves = halves.map(u16::to_le_bytes).into_iter().enumerate();
    (floats.map(|(at, bytes)| of(at, DataType::Float, &bytes)))
        .chain(halves.map(|(at, bytes)| of(4 + at, DataType::Half, &bytes)))
        .collect()
}

/// The kernels `entries`, each a pipeline of its own name.
pub(super) fn kernels(entries: &[&'static str]) -> Vec<Pipeline> {
    entries
        .iter()
        .map(|entry| (*entry, ReflectedProgram::kernel(entry)))
        .collect()
}

/// `program` made with the gate false and with it true.
pub(super) fn gated(sites: [&'static str; 2], program: &ReflectedProgram) -> [Pipeline; 2] {
    let [off, on] = sites;
    [
        (off, program.clone().with(gate(false))),
        (on, program.clone().with(gate(true))),
    ]
}

/// The kernel `entry` fetching `attributes` (index, format, buffer) by `layouts` (buffer, stride).
pub(super) fn stage_in(
    entry: &'static str,
    attributes: &[(u32, AttributeFormat, u32)],
    layouts: &[(u32, Option<u32>)],
) -> ReflectedProgram {
    ReflectedProgram::Kernel {
        entry,
        constants: Vec::new(),
        stage_input: Some(StageInput::new(
            attributes
                .iter()
                .map(|&(index, format, buffer_index)| StageInAttribute {
                    index,
                    format,
                    offset: 0,
                    buffer_index,
                })
                .collect(),
            layouts
                .iter()
                .map(|&(buffer_index, stride)| StageInLayout {
                    buffer_index,
                    stride,
                    step_function: StepFunction::ThreadPositionInGridX,
                    step_rate: 1,
                })
                .collect(),
            0,
        )),
    }
}

/// A buffer layout of `stride` bytes stepped by `step`.
pub(super) const fn stepped(
    index: u32,
    stride: u32,
    step: VertexStepFunction,
) -> VertexBufferLayout {
    VertexBufferLayout {
        index,
        stride: VertexStride::Bytes(stride),
        step,
        rate: 1,
    }
}

/// The three attributes `reflection_vertex` reads: two in buffer 0, one in buffer 2.
const POSITION: VertexAttribute = VertexAttribute::new(0, VertexFormat::Float4, 0, 0);
const UV: VertexAttribute = VertexAttribute::new(1, VertexFormat::Float2, 16, 0);
const COLOR: VertexAttribute = VertexAttribute::new(2, VertexFormat::Half4, 0, 2);
const DRAWN: &[VertexAttribute] = &[POSITION, UV, COLOR];

/// Buffer 0 of 24 bytes and buffer 2 of 8.
const DRAWN_LAYOUTS: &[VertexBufferLayout] = &[
    VertexBufferLayout::per_vertex(0, 24),
    VertexBufferLayout::per_vertex(2, 8),
];

/// A position in buffer 0 and a coordinate in buffer 1.
const TWO: VertexLayout<'static> = VertexLayout::new(
    &[
        POSITION,
        VertexAttribute::new(1, VertexFormat::Float2, 0, 1),
    ],
    &[
        VertexBufferLayout::per_vertex(0, 16),
        VertexBufferLayout::per_vertex(1, 8),
    ],
);

/// A patch's control points in buffer 0 and its own attribute in buffer 1.
const PATCH: VertexLayout<'static> = VertexLayout::new(
    &[
        POSITION,
        VertexAttribute::new(3, VertexFormat::Float4, 0, 1),
    ],
    &[
        stepped(0, 16, VertexStepFunction::PerPatchControlPoint),
        stepped(1, 16, VertexStepFunction::PerPatch),
    ],
);

/// Two attributes a control point in buffer 0 and two a patch in buffer 1.
const GATED_PATCH: VertexLayout<'static> = VertexLayout::new(
    &[
        POSITION,
        VertexAttribute::new(1, VertexFormat::Float4, 16, 0),
        VertexAttribute::new(3, VertexFormat::Float4, 0, 1),
        VertexAttribute::new(4, VertexFormat::Float4, 16, 1),
    ],
    &[
        stepped(0, 32, VertexStepFunction::PerPatchControlPoint),
        stepped(1, 32, VertexStepFunction::PerPatch),
    ],
);

/// The vertex descriptors of the render fixture's pipeline, each its site, its attributes and its
/// layouts: the function's own; one with an attribute it does not declare, alone in its buffer and
/// in one the function reads; one whose buffers are out of index order; and one of a dynamic
/// stride and one of an instance step.
const RENDERED: &[(&str, &[VertexAttribute], &[VertexBufferLayout])] = &[
    ("vertex-descriptor", DRAWN, DRAWN_LAYOUTS),
    (
        "undeclared-attribute",
        &[
            POSITION,
            UV,
            COLOR,
            VertexAttribute::new(5, VertexFormat::Float, 0, 4),
        ],
        &[
            VertexBufferLayout::per_vertex(0, 24),
            VertexBufferLayout::per_vertex(2, 8),
            VertexBufferLayout::per_vertex(4, 4),
        ],
    ),
    (
        "undeclared-attribute-in-a-read-buffer",
        &[
            POSITION,
            UV,
            COLOR,
            VertexAttribute::new(5, VertexFormat::Float, 20, 0),
        ],
        DRAWN_LAYOUTS,
    ),
    (
        "buffer-order",
        &[
            VertexAttribute::new(0, VertexFormat::Float4, 0, 6),
            VertexAttribute::new(1, VertexFormat::Float2, 0, 3),
            VertexAttribute::new(2, VertexFormat::Half4, 8, 3),
        ],
        &[
            VertexBufferLayout::per_vertex(6, 16),
            VertexBufferLayout::per_vertex(3, 16),
        ],
    ),
    (
        "dynamic-stride",
        DRAWN,
        &[
            VertexBufferLayout::dynamic_stride(0),
            VertexBufferLayout::per_vertex(2, 8),
        ],
    ),
    (
        "instance-step",
        DRAWN,
        &[
            VertexBufferLayout::per_vertex(0, 24),
            stepped(2, 8, VertexStepFunction::PerInstance),
        ],
    ),
];

/// The post-tessellation function `vertex` with `fragment`, over `layout`.
pub(super) fn patches(
    vertex: &'static str,
    fragment: Option<&'static str>,
    layout: VertexLayout<'static>,
) -> ReflectedProgram {
    ReflectedProgram::Drawing {
        vertex,
        fragment,
        constants: Vec::new(),
        inputs: Some(layout),
        tessellation: Some(TessellationState::new()),
    }
}

fn no_functions() -> Vec<Specialized> {
    Vec::new()
}

fn no_pipelines() -> Vec<Pipeline> {
    Vec::new()
}

/// A case of functions alone, each asked of itself and of its library.
pub(super) fn of_functions(
    name: &'static str,
    fixture: &'static str,
    functions: &'static [&'static str],
) -> ReflectionAnswersCase {
    ReflectionAnswersCase {
        name,
        fixture,
        functions,
        reflected: functions,
        specialized: no_functions,
        pipelines: no_pipelines,
    }
}

/// The vertex descriptor of `ob_vertex`: its two attributes and the one it leaves unread.
const OLD_DRAWN: VertexLayout<'static> = VertexLayout::new(
    &[
        POSITION,
        VertexAttribute::new(1, VertexFormat::UShort2, 16, 0),
        VertexAttribute::new(4, VertexFormat::Float, 20, 0),
    ],
    &[VertexBufferLayout::per_vertex(0, 24)],
);

/// The functions of `reflection/old_bindings`: the five of every language standard, the three
/// that read function constants, from Metal 1.2, and the three of argument buffers and raster
/// order groups, from Metal 2.0.
const OLD_FUNCTIONS: &[&str] = &[
    "ob_buffers",
    "ob_width",
    "ob_textures",
    "ob_vertex",
    "ob_fragment",
    "ob_gated",
    "ob_staged",
    "ob_gated_vertex",
    "ob_two",
    "ob_table",
    "ob_ordered",
];

/// The pipelines of [`OLD_FUNCTIONS`]' first five.
fn old_plain() -> Vec<Pipeline> {
    let mut held = kernels(&["ob_buffers", "ob_width", "ob_textures"]);
    let drawn = ReflectedProgram::drawing(["ob_vertex", "ob_fragment"], Some(OLD_DRAWN));
    held.push(("drawn", drawn));
    held
}

/// [`old_plain`]'s and those a constant gates.
fn old_gated() -> Vec<Pipeline> {
    let mut held = old_plain();
    let count = ConstantValue {
        data_type: DataType::UInt,
        ..int_at(3, 7)
    };
    let gate = |on| vec![ConstantValue::bool_at(0, on), count.clone()];
    for (site, on) in [("gated-false", false), ("gated-true", true)] {
        held.push((site, ReflectedProgram::specialized("ob_gated", gate(on))));
    }
    held.push((
        "ob_staged",
        stage_in(
            "ob_staged",
            &[
                (0, AttributeFormat::Float4, 1),
                (1, AttributeFormat::UInt, 2),
            ],
            &[(1, Some(16)), (2, Some(4))],
        ),
    ));
    held
}

/// [`old_gated`]'s and those of argument buffers.
fn old_tables() -> Vec<Pipeline> {
    let mut held = old_gated();
    held.extend(kernels(&["ob_two", "ob_table"]));
    held
}

/// `reflection/old_bindings` built for one version of macOS: the first `held` of its functions,
/// and `pipelines` of them.
fn of_an_old_library(
    name: &'static str,
    fixture: &'static str,
    held: usize,
    pipelines: fn() -> Vec<Pipeline>,
) -> ReflectionAnswersCase {
    ReflectionAnswersCase {
        pipelines,
        ..of_functions(name, fixture, OLD_FUNCTIONS.split_at(held).0)
    }
}

/// The kernels whose buffers hold packed pixels.
const PIXEL_TYPES: &[&str] = &[
    "reflection_pixel_buffers",
    "reflection_pixel_members",
    "reflection_pixel_arguments",
    "reflection_pixel_threadgroup",
];

/// The kernels that take structures of pointers.
const HOLDER_KERNELS: &[&str] = &[
    "ah_open",
    "ah_open_device",
    "ah_pointer",
    "ah_reference",
    "ah_rows",
    "ah_shown",
    "ah_alike",
    "ah_alike_pointer",
    "ah_objects",
    "ah_rowed",
];

/// The kernels that take arrays of pointers.
const POINTER_KERNELS: &[&str] = &[
    "follows_wide",
    "follows_wide_in_device",
    "follows_holders",
    "follows_twice",
    "follows_numbers",
];

/// The kernels that take arrays by reference.
const ARRAY_KERNELS: &[&str] = &[
    "reads_records",
    "writes_records",
    "reads_nested",
    "reads_rows",
    "reads_numbers",
    "shares_arrays",
    "follows_pointers",
    "reads_members",
    "takes_many",
];

/// The kernels that take structures of objects and arrays.
const OBJECT_KERNELS: &[&str] = &["ho_traced", "ho_states", "ho_rows", "ho_plain", "ho_packed"];

/// Every case of the family.
pub fn all() -> Vec<ReflectionAnswersCase> {
    vec![
        of_an_old_library(
            "reflection-of-a-library-for-macos-10-11",
            "reflection/old_bindings_10_11",
            5,
            old_plain,
        ),
        of_an_old_library(
            "reflection-of-a-library-for-macos-10-12",
            "reflection/old_bindings_10_12",
            8,
            old_gated,
        ),
        of_an_old_library(
            "reflection-of-a-library-for-macos-10-13",
            "reflection/old_bindings_10_13",
            11,
            old_tables,
        ),
        of_an_old_library(
            "reflection-of-a-library-for-macos-10-15",
            "reflection/old_bindings_10_15",
            11,
            old_tables,
        ),
        of_an_old_library(
            "reflection-of-a-library-for-macos-11",
            "reflection/old_bindings_11",
            11,
            old_tables,
        ),
        of_an_old_library(
            "reflection-of-a-library-for-macos-12",
            "reflection/old_bindings_12",
            11,
            old_tables,
        ),
        of_an_old_library(
            "reflection-of-a-library-for-macos-14",
            "reflection/old_bindings_14",
            11,
            old_tables,
        ),
        of_an_old_library(
            "reflection-of-a-library-for-macos-26",
            "reflection/old_bindings",
            11,
            old_tables,
        ),
        ReflectionAnswersCase {
            pipelines: || kernels(HOLDER_KERNELS),
            ..of_functions(
                "reflection-arrays-of-holders",
                "reflection/arrays_of_holders",
                HOLDER_KERNELS,
            )
        },
        ReflectionAnswersCase {
            pipelines: || kernels(POINTER_KERNELS),
            ..of_functions(
                "reflection-arrays-of-pointers",
                "forms/arrays_of_pointers",
                POINTER_KERNELS,
            )
        },
        ReflectionAnswersCase {
            pipelines: || {
                let mut held = kernels(ARRAY_KERNELS);
                // Both fragment functions return a `uint4`.
                let into = |vertex, fragment| ReflectedProgram::Into {
                    vertex,
                    fragment,
                    format: PixelFormat::RGBA32Uint,
                };
                held.push(("drawn", into("places_corners", "shows_cells")));
                held.push(("drawn-of-many", into("places_many", "shows_many")));
                held
            },
            ..of_functions(
                "reflection-references-to-arrays",
                "forms/references_to_arrays",
                ARRAY_KERNELS,
            )
        },
        ReflectionAnswersCase {
            pipelines: || kernels(OBJECT_KERNELS),
            ..of_functions(
                "reflection-holders-of-objects",
                "reflection/holders_of_objects",
                OBJECT_KERNELS,
            )
        },
        // A pipeline answers as the library does, so these ask the library alone.
        of_functions(
            "reflection-buffers-of-handles",
            "reflection/buffers_of_handles",
            &["bh_images", "bh_objects", "bh_rate_map", "bh_unseen"],
        ),
        ReflectionAnswersCase {
            pipelines: || {
                let mut held = kernels(&["us_blocks", "us_words", "us_held"]);
                let drawn = ReflectedProgram::drawing(["us_vertex", "us_fragment"], None);
                held.push(("drawn", drawn));
                held
            },
            ..of_functions(
                // Row: none, core Metal
                "reflection-unstated-sizes",
                "reflection/unstated_sizes",
                &[
                    "us_blocks",
                    "us_words",
                    "us_held",
                    "us_vertex",
                    "us_fragment",
                ],
            )
        },
        of_functions(
            "reflection-arrays-in-argument-buffers",
            "reflection/arrays_in_argument_buffers",
            &["ai_counted", "ai_little", "ai_counted_open"],
        ),
        of_functions(
            "reflection-tensors-in-plain-data",
            "reflection/tensors_in_plain_data",
            &["tp_open"],
        ),
        ReflectionAnswersCase {
            pipelines: || kernels(&["reflection_annotated", "reflection_unannotated"]),
            ..of_functions(
                "reflection-annotations",
                "reflection/annotations",
                &["reflection_annotated", "reflection_unannotated"],
            )
        },
        ReflectionAnswersCase {
            pipelines: || {
                // `reflection_scale` is set too, and `reflection_offset` is asked about alone.
                let extra = |value| {
                    ReflectedProgram::specialized(
                        "reflection_buffers",
                        vec![ConstantValue::bool_at(0, value), int_at(1, 3)],
                    )
                };
                let mut held = kernels(&["reflection_order", "reflection_threadgroup"]);
                held.extend([("extra-false", extra(false)), ("extra-true", extra(true))]);
                held
            },
            ..of_functions(
                "reflection-buffers",
                "reflection/buffers",
                &[
                    "reflection_buffers",
                    "reflection_order",
                    "reflection_threadgroup",
                ],
            )
        },
        of_functions(
            "reflection-constant-branches",
            "reflection/constant_branches",
            &["cb_read_div", "cb_read_called", "cb_none"],
        ),
        of_functions(
            "reflection-constant-initializers",
            "reflection/constant_initializers",
            &[
                "ci_defined_global",
                "ci_defined_and_read",
                "ci_branch",
                "ci_choice",
                "ci_none",
            ],
        ),
        of_functions(
            "reflection-constant-loops",
            "reflection/constant_loops",
            &["cl_read_after", "cl_read_plain", "cl_read_fixed", "cl_none"],
        ),
        of_functions(
            "reflection-constant-pointers",
            "reflection/constant_pointers",
            &["cp_pointer", "cp_value"],
        ),
        ReflectionAnswersCase {
            pipelines: || kernels(&["encoder_reads"]),
            ..of_functions(
                "reflection-encoder-reads",
                "reflection/encoder_reads",
                &["encoder_reads"],
            )
        },
        ReflectionAnswersCase {
            pipelines: || kernels(&["encoders_plain", "encoders_args"]),
            ..of_functions(
                "reflection-encoders",
                "reflection/encoders",
                &["encoders_plain", "encoders_args"],
            )
        },
        of_functions(
            "reflection-function-addresses",
            "reflection/function_addresses",
            &["fa_pointers", "fa_direct", "fa_plain"],
        ),
        ReflectionAnswersCase {
            specialized: || {
                vec![
                    (
                        "constants-gate-false",
                        "kinds_constants",
                        vec![
                            ConstantValue::bool_at(1, false),
                            ConstantValue::bool_at(0, true),
                        ],
                    ),
                    (
                        "constants-undefined",
                        "kinds_constants",
                        vec![ConstantValue::bool_at(1, true)],
                    ),
                    ("values", "kinds_values", vec![int_at(2, 5)]),
                ]
            },
            ..of_functions(
                "reflection-function-kinds",
                "reflection/function_kinds",
                &[
                    "kinds_constants",
                    "kinds_values",
                    "kinds_none",
                    "kinds_triangle",
                    "kinds_quad16",
                    "kinds_triangle32",
                    "kinds_order",
                    "kinds_stage_in",
                ],
            )
        },
        ReflectionAnswersCase {
            name: "reflection-leftovers",
            fixture: "reflection/leftovers",
            functions: &[
                "reflection_tile_explicit",
                "reflection_kernel_explicit",
                "reflection_cover",
                "reflection_fragment_data",
                "reflection_pipeline_states",
                "reflection_gated_indices",
                "reflection_computed_indices",
            ],
            reflected: &[
                "reflection_tile_explicit",
                "reflection_kernel_explicit",
                "reflection_cover",
                "reflection_fragment_data",
                "reflection_pipeline_states",
                "reflection_gated_indices",
            ],
            specialized: no_functions,
            pipelines: || {
                let computed = |base| {
                    ReflectedProgram::specialized(
                        "reflection_computed_indices",
                        vec![int_at(1, base)],
                    )
                };
                let mut held =
                    kernels(&["reflection_kernel_explicit", "reflection_pipeline_states"]);
                held.extend([
                    (
                        "tile-explicit",
                        ReflectedProgram::Tile(
                            TilePipelineSpec::new(
                                "reflection_tile_explicit",
                                &[ATTACHMENT],
                                METAL_TILE_THREADS,
                            )
                            .tile_sized(),
                        ),
                    ),
                    (
                        "fragment-data",
                        ReflectedProgram::drawing(
                            ["reflection_cover", "reflection_fragment_data"],
                            None,
                        ),
                    ),
                    ("computed-indices-0", computed(0)),
                    ("computed-indices-3", computed(3)),
                ]);
                held.extend(gated(
                    ["gated-indices-false", "gated-indices-true"],
                    &ReflectedProgram::kernel("reflection_gated_indices"),
                ));
                held
            },
        },
        ReflectionAnswersCase {
            pipelines: || {
                let mut held = kernels(&["rty_layers", "rty_texels", "rty_deep"]);
                let drawn = ReflectedProgram::drawing(["rty_vertex", "rty_ordered"], None);
                held.push(("rty_ordered", drawn));
                held
            },
            ..of_functions(
                "reflection-more-types",
                "reflected_types",
                &[
                    "rty_layers",
                    "rty_texels",
                    "rty_deep",
                    "rty_vertex",
                    "rty_ordered",
                ],
            )
        },
        ReflectionAnswersCase {
            pipelines: || kernels(PIXEL_TYPES),
            ..of_functions(
                "reflection-pixel-types",
                "reflection/pixel_types",
                PIXEL_TYPES,
            )
        },
        ReflectionAnswersCase {
            pipelines: || {
                let plain = ["reflection_vertex_plain", "reflection_fragment_solid"];
                let mut held = vec![("plain", ReflectedProgram::drawing(plain, None))];
                held.extend((RENDERED.iter()).map(|(site, attributes, layouts)| {
                    let layout = VertexLayout::new(attributes, layouts);
                    let drawn = ["reflection_vertex", "reflection_fragment"];
                    (*site, ReflectedProgram::drawing(drawn, Some(layout)))
                }));
                held
            },
            ..of_functions(
                "reflection-render",
                "reflection/render",
                &[
                    "reflection_vertex",
                    "reflection_fragment",
                    "reflection_vertex_plain",
                    "reflection_fragment_solid",
                ],
            )
        },
        ReflectionAnswersCase {
            specialized: || {
                let mut held = Vec::new();
                for (sites, entry) in [
                    (
                        ["stage-in-false", "stage-in-true"],
                        "reflection_gated_stage_in",
                    ),
                    (
                        ["tessellation-false", "tessellation-true"],
                        "reflection_gated_tessellation",
                    ),
                    (
                        ["control-points-false", "control-points-true"],
                        "reflection_gated_control_points",
                    ),
                ] {
                    let [off, on] = sites;
                    held.extend([(off, entry, gate(false)), (on, entry, gate(true))]);
                }
                held
            },
            pipelines: || {
                [
                    gated(
                        ["stage-in-false", "stage-in-true"],
                        &stage_in(
                            "reflection_gated_stage_in",
                            &[
                                (0, AttributeFormat::Float4, 1),
                                (1, AttributeFormat::UInt, 2),
                            ],
                            &[(1, Some(16)), (2, Some(4))],
                        ),
                    ),
                    gated(
                        ["tessellation-false", "tessellation-true"],
                        &patches(
                            "reflection_gated_tessellation",
                            Some("reflection_gated_solid"),
                            GATED_PATCH,
                        ),
                    ),
                    gated(
                        ["resources-false", "resources-true"],
                        &ReflectedProgram::kernel("reflection_gated_resources"),
                    ),
                ]
                .concat()
            },
            ..of_functions(
                "reflection-specialized-inputs",
                "reflection/specialized_inputs",
                &[
                    "reflection_gated_stage_in",
                    "reflection_gated_tessellation",
                    "reflection_gated_control_points",
                    "reflection_gated_resources",
                    "reflection_gated_solid",
                ],
            )
        },
        ReflectionAnswersCase {
            specialized: || {
                HELD_POINTS
                    .map(|(site, read, hold)| (site, "reflection_held_points", points(read, hold)))
                    .to_vec()
            },
            pipelines: || {
                HELD_POINTS
                    .map(|(site, read, hold)| {
                        let mut program = patches("reflection_held_points", None, GATED_PATCH);
                        if let ReflectedProgram::Drawing { constants, .. } = &mut program {
                            *constants = points(read, hold);
                        }
                        (site, program)
                    })
                    .to_vec()
            },
            ..of_functions(
                "reflection-gated-points",
                "reflection/gated_points",
                &["reflection_held_points"],
            )
        },
        ReflectionAnswersCase {
            specialized: || {
                vec![
                    ("branch-false", "reflection_branch_read", gate(false)),
                    ("branch-true", "reflection_branch_read", gate(true)),
                ]
            },
            pipelines: || {
                gated(
                    ["branch-false", "branch-true"],
                    &ReflectedProgram::drawing(
                        ["reflection_branch_read", "reflection_branch_solid"],
                        Some(TWO),
                    ),
                )
                .to_vec()
            },
            ..of_functions(
                "reflection-specialized-reads",
                "reflection/specialized_reads",
                &["reflection_branch_read", "reflection_branch_solid"],
            )
        },
        ReflectionAnswersCase {
            pipelines: || {
                let of = |attributes: &[(u32, AttributeFormat, u32)], layouts: &[_]| {
                    stage_in("reflection_stage_in", attributes, layouts)
                };
                let two = [
                    (0, AttributeFormat::Float4, 1),
                    (1, AttributeFormat::UInt, 2),
                ];
                vec![
                    ("descriptor", of(&two, &[(1, Some(16)), (2, Some(4))])),
                    (
                        "undeclared-attribute",
                        of(
                            &[two[0], two[1], (4, AttributeFormat::Float, 5)],
                            &[(1, Some(16)), (2, Some(4)), (5, Some(4))],
                        ),
                    ),
                    (
                        "buffer-order",
                        of(
                            &[
                                (0, AttributeFormat::Float4, 7),
                                (1, AttributeFormat::UInt, 3),
                            ],
                            &[(7, Some(16)), (3, Some(4))],
                        ),
                    ),
                    ("dynamic-stride", of(&two, &[(1, None), (2, Some(4))])),
                ]
            },
            ..of_functions(
                "reflection-stage-in",
                "reflection/stage_in",
                &["reflection_stage_in"],
            )
        },
        ReflectionAnswersCase {
            pipelines: || {
                let program = ReflectedProgram::specialized("sfold", deciding());
                vec![("decided", program)]
            },
            ..of_functions(
                "reflection-folded-operations",
                "engine/sfold_fast",
                &["sfold"],
            )
        },
        ReflectionAnswersCase {
            pipelines: || kernels(BY_VALUE),
            ..of_functions(
                "reflection-without-optimization",
                "shader_programs/handles_by_value",
                BY_VALUE,
            )
        },
        ReflectionAnswersCase {
            pipelines: || kernels(&["reflection_filled_table"]),
            ..of_functions(
                "reflection-filled-tables",
                "reflection/filled_tables",
                &["reflection_filled_table"],
            )
        },
        ReflectionAnswersCase {
            pipelines: || kernels(&["reflection_tables"]),
            ..of_functions(
                "reflection-tables",
                "reflection/tables",
                &["reflection_visible", "reflection_tables"],
            )
        },
        ReflectionAnswersCase {
            pipelines: || vec![("patch", patches("reflection_tessellation", None, PATCH))],
            ..of_functions(
                "reflection-tessellation",
                "reflection/tessellation",
                &["reflection_tessellation"],
            )
        },
        ReflectionAnswersCase {
            specialized: || {
                vec![
                    ("gated-false", "reflection_gated", gate(false)),
                    ("gated-true", "reflection_gated", gate(true)),
                ]
            },
            pipelines: || {
                let of =
                    |vertex| ReflectedProgram::drawing([vertex, "reflection_solid"], Some(TWO));
                let mut held = vec![("unread", of("reflection_unread"))];
                held.extend(gated(
                    ["gated-false", "gated-true"],
                    &of("reflection_gated"),
                ));
                held
            },
            ..of_functions(
                "reflection-vertex-inputs",
                "reflection/vertex_inputs",
                &["reflection_unread", "reflection_gated", "reflection_solid"],
            )
        },
        of_functions(
            "reflection-open-patch",
            "reflection/patch_any",
            &["types_quad_any"],
        ),
        of_functions(
            "reflection-linked-functions",
            "reflection/linked_annotations",
            &[
                "reflection_annotated_visible",
                "reflection_unannotated_visible",
                "reflection_annotated_intersection",
                "reflection_unannotated_intersection",
            ],
        ),
    ]
}

impl ReflectionAnswersCase {
    fn loaded(&self) -> Fixture {
        Fixture {
            name: self.fixture,
            entry: self.functions[0],
        }
    }
}

/// `answer` at `at`, or its refusal there; the case goes on either way, since no answer decides
/// what the next call is.
fn answered(
    sites: &mut Sites,
    at: impl Into<NodeName>,
    answer: crate::case::Answer<impl FnOnce(NodeName) -> Node>,
) {
    let at = at.into();
    sites.push(match answer {
        Ok(node) => node(at),
        Err(failure) => Node::leaf(at, Observed::value(failure.recorded())),
    });
}

impl Case for ReflectionAnswersCase {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        self.loaded().shaders(self.functions)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.loaded().inputs()?;
        // Every fact the case reads is one of these functions', made with these values, or of a
        // pipeline these rows state whole.
        let asked = format!(
            "{:?}\n{:?}\n{:?}\n{:?}",
            self.functions,
            self.reflected,
            (self.specialized)(),
            (self.pipelines)()
        );
        inputs.push(Input::bytes("asked", asked.as_bytes()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.loaded().library(side, sites, LIBRARY)?;
        for entry in self.functions {
            let facts = side.function_facts(library, entry, &[]);
            answered(
                sites,
                format!("function/{entry}"),
                facts.map(|facts| move |at| facts.stated_node(at)),
            );
        }
        for (site, entry, constants) in (self.specialized)() {
            let facts = side.function_facts(library, entry, &constants);
            answered(
                sites,
                format!("specialized/{site}"),
                facts.map(|facts| move |at| facts.stated_node(at)),
            );
        }
        match side.library_function_reflections(library, self.reflected) {
            Ok(held) => {
                for (entry, reflection) in self.reflected.iter().zip(&held) {
                    sites.push(LibraryReflection::node(
                        reflection,
                        format!("library/{entry}"),
                    ));
                }
            }
            Err(failure) => sites.push(Node::leaf(
                "library-reflection",
                Observed::value(failure.recorded()),
            )),
        }
        for (site, program) in (self.pipelines)() {
            let held = side.program_reflection(library, &program);
            answered(
                sites,
                format!("pipeline/{site}"),
                held.map(|held| move |at| held.node(at)),
            );
        }
        Ok(())
    }
}

//! What Metal answers of a function that reads a binding the program names at its own scope
//! (`constant T *constant p [[buffer(n)]];`).
//!
//! `program_scope_structs` names buffers of structs and an argument buffer there,
//! `program_scope_order` buffers whose places, names and reads are in three different orders, and
//! `engine/program_scope_resources` textures, samplers and threadgroup memory. Each case asks for
//! every function's facts, the library's own reflection and a pipeline's of each function; the last
//! one how long an argument buffer named there is. Nothing is dispatched or drawn.

use super::reflection_answers::{
    kernels, of_functions, Pipeline, ReflectionAnswersCase, Specialized,
};
use crate::function_facts::ConstantValue;
use crate::reflected_programs::ReflectedProgram;
use crate::scene::{Bench, Scene};

/// Every case that asks for a reflection.
pub fn all() -> Vec<ReflectionAnswersCase> {
    vec![
        ReflectionAnswersCase {
            pipelines: || kernels(&["scope_structs"]),
            ..of_functions(
                "metadata-program-scope-structs",
                "metadata/program_scope_structs_macos15",
                &["scope_structs"],
            )
        },
        ReflectionAnswersCase {
            specialized: gated,
            pipelines: order,
            ..of_functions(
                "metadata-program-scope-order",
                "metadata/program_scope_order_macos15",
                &[
                    "backwards",
                    "through_a_call",
                    "behind_a_constant",
                    "none_of_them",
                    "corners",
                    "shown_alone",
                    "shown_beside",
                ],
            )
        },
        ReflectionAnswersCase {
            pipelines: resources,
            ..of_functions(
                "metadata-program-scope-resources",
                "engine/program_scope_resources",
                &RESOURCES,
            )
        },
    ]
}

/// The case that asks an encoder of an argument buffer how long it is.
pub fn encoded() -> Vec<Scene> {
    vec![Scene::new("metadata-program-scope-encoders", encoders)]
}

/// The kernel of `program_scope_order` that a constant decides, made with it false and true, and
/// with a second one the program does not declare.
fn gated() -> Vec<Specialized> {
    let made = |site, value| {
        let constants = [0, 1].map(|at| ConstantValue::bool_at(at, value)).to_vec();
        (site, "behind_a_constant", constants)
    };
    vec![
        made("behind_a_constant-false", false),
        made("behind_a_constant-true", true),
    ]
}

/// The functions of `program_scope_resources`, its two draw functions last: each names some of the
/// textures, samplers and buffers the program binds at its own scope, one through a function kept
/// out of line, and one beside an argument of the same index.
const RESOURCES: [&str; 12] = [
    "psr_sampled",
    "psr_chosen",
    "psr_second",
    "psr_copied",
    "psr_held",
    "psr_written",
    "psr_from_buffer",
    "psr_exchanged",
    "psr_beside",
    "psr_told",
    "psr_vertex",
    "psr_fragment",
];

fn order() -> Vec<Pipeline> {
    let mut held = kernels(&["backwards", "through_a_call", "none_of_them"]);
    held.extend(
        (gated().into_iter())
            .map(|(site, entry, values)| (site, ReflectedProgram::specialized(entry, values))),
    );
    for (site, fragment) in [("alone", "shown_alone"), ("beside", "shown_beside")] {
        let drawn = ReflectedProgram::drawing(["corners", fragment], None);
        held.push((site, drawn));
    }
    held
}

fn resources() -> Vec<Pipeline> {
    let mut held = kernels(&RESOURCES[..10]);
    let drawn = ReflectedProgram::drawing(["psr_vertex", "psr_fragment"], None);
    held.push(("drawn", drawn));
    held
}

/// How long an argument buffer is that a program names at its own scope, as the encoder of a
/// function that reads it answers.
fn encoders(b: &mut Bench<'_>) {
    for (row, fixture, entry, index) in [
        ("handles", "program_scope_resources", "psr_held", 1),
        (
            "pointers",
            "metadata/program_scope_structs_macos15",
            "scope_structs",
            6,
        ),
    ] {
        b.row(row, |b| {
            b.shows_encoded_length("length", fixture, entry, index)
        });
    }
}

//! Rows whose kernels call visible functions of another library, which the pipeline links: one that
//! calls itself, and one that reads an argument buffer it is given as plain memory. What linking
//! resolves, and functions and tables passed on, are [`super::linked_functions`]'. One whose calls,
//! by name and through an address the thread picks, reach a dynamic library's functions. Kernels
//! in the forms of compilers of AIR other than Metal's front end. And one specialized ahead of its
//! library, without a sampler it still samples with.

use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::replay::notice_allowance;
use crate::shader_programs::{
    answer, given, Buffer, Image, Linked, Row, ShaderPrograms, State, Word,
};
use crate::transcript::Element::{F32, U32};

/// Every case of this module.
pub fn all() -> [ShaderPrograms; 3] {
    CASES
}

/// The cases of this module.
const CASES: [ShaderPrograms; 3] = [
    ShaderPrograms {
        name: "shader-linked-calls",
        rows: calls,
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "shader-converter-forms",
        rows: converted,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-reads-beside-a-removed-sampler",
        rows: beside_a_removed_sampler,
        allowances: Vec::new,
    },
];

/// A thread-local global, which each thread of each dispatch finds at its initializer; and a loop
/// whose back edge is an inner loop's branch too, which runs the inner loop's four turns in each of
/// its three.
fn converted() -> Vec<Row> {
    const FORMS: &str = "shader_programs/converter_forms";
    vec![
        Row::new("cv_kept", FORMS, &["cv_kept", "cv_kept"], 32).buffers([answer(0, 64, U32)]),
        Row::new("cv_latch", FORMS, &["cv_latch"], 8).buffers([
            given(0, [0, 1, 2, 7, 100, 255, 4096, 65_535]),
            answer(1, 8, U32),
        ]),
    ]
}

/// The texels a kernel reads beside a sample that no thread runs, whose sampler a function constant
/// removed before the library was made: its AIR holds `undef` in the sampler's place.
fn beside_a_removed_sampler() -> Vec<Row> {
    const GONE: &str = "shader_programs/sampler_gone";
    vec![Row::new("sampler_gone", GONE, &["sampler_gone"], 16)
        .textures([(0, Image::Square)])
        .buffers([answer(0, 64, F32), given(1, [0])])]
}

/// The notice of a sample through an argument buffer's sampler.
fn argument_samplers() -> Vec<Allowance> {
    vec![notice_allowance(
        Degradation::ArgumentPixelSamplerScaling.code(),
    )]
}

/// The rows.
fn calls() -> Vec<Row> {
    const CALLS: &str = "shader_programs/linked_calls";
    let linked = |functions, depth| Linked {
        fixture: "shader_programs/linked_functions",
        functions,
        depth,
    };
    vec![
        // At most five calls below the first, which is six in all.
        Row::new("lc_descend", CALLS, &["lc_descend"], 8)
            .linking(linked(&["lf_descend"], 8))
            .buffers([given(0, [0, 1, 2, 3, 4, 5, 3, 1]), answer(1, 8, U32)]),
        Row::new("lc_shade", CALLS, &["lc_shade"], 4)
            .linking(linked(&["lf_shade"], 2))
            .buffers([
                Buffer::argument([Word::Texture(Image::Colour(3)), Word::Sampler(State::Clamp)])
                    .at(0, 0),
                answer(1, 16, F32),
            ]),
        Row::new(
            "dc_calls",
            "shader_programs/dynamic_calls",
            &["dc_calls"],
            6,
        )
        // The kernel calls a function of its own that calls one of the library's.
        .loading("shader_programs/dynamic_functions", 2)
        .buffers([answer(0, 24, U32)]),
    ]
}

//! Vertex and fragment functions with a fence of the threadgroup's scope.
//!
//! `fences-of-a-threadgroup-in-stages`: an `atomic_thread_fence` of `thread_scope_threadgroup` in a
//! vertex and in a fragment function, that names a buffer's memory, or the threadgroup's, of which
//! such a function has none. Each thread writes words of its own and reads them back behind the fence.
//! The vertices or fragments that share a threadgroup are Metal's own affair, and no word depends on
//! them. A thread writes each of its words once, from its own number, so a vertex that a device shades
//! twice leaves the same words.
//!
//! The fixture's functions that fence a texture's memory are the translator's test's alone.

use crate::shader_programs::{answer, Row, ShaderPrograms, Stage, Turn};
use crate::transcript::Element::U32;

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![ShaderPrograms {
        name: "fences-of-a-threadgroup-in-stages",
        rows,
        allowances: Vec::new,
    }]
}

/// The threads of a draw: its points, or the pixels of its target.
const THREADS: u32 = 64;
/// The words of all threads, four each.
const WORDS: usize = 256;
/// The functions and their stages.
const FUNCTIONS: [([&str; 1], Stage); 4] = [
    (["vertex_buffer"], Stage::Vertex),
    (["fragment_buffer"], Stage::Fragment),
    (["vertex_threadgroup"], Stage::Vertex),
    (["fragment_threadgroup"], Stage::Fragment),
];

fn rows() -> Vec<Row> {
    let row = |(entry, stage): &'static ([&'static str; 1], Stage)| {
        let turn = Turn {
            stage: *stage,
            entry: entry[0],
            buffers: vec![0],
            textures: Vec::new(),
            samplers: Vec::new(),
        };
        let fixture = "shader_programs/stage_fences";
        Row::new(entry[0], fixture, entry, THREADS)
            .buffers([answer(0, WORDS, U32)])
            .turns([turn])
    };
    FUNCTIONS.iter().map(row).collect()
}

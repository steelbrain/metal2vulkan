//! Functions of a SIMD group and of a quad in the short arms of a branch
//! (`shader_programs/short_arms`).
//!
//! `group-functions-in-short-arms`: twenty-nine functions (broadcasts of the first, votes, ballots,
//! masks, reductions and running sums), each in an arm of its own that two threads of three take:
//! alone, as a choice (`c ? f() : x`), beside a store, with another function in the other arm, with a
//! second one behind it, and setting a variable that a function changes; and one or two of them in an
//! arm of an arm, in the arms of a loop, behind a loop's break, behind three instructions to 36, in an
//! arm that calls a function, and in the arms of visible functions. Each kernel is one of four
//! libraries: optimized as the compiler does by itself, for size, and not at all, with its functions
//! marked so (`metal -O0`) and unmarked; and the visible functions of three.
//!
//! Metal's compiler runs a short arm of an optimized library for every thread that reaches its branch
//! and chooses the result after it, so some of these functions answer for the threads of the branch
//! and not for those of the arm alone; a store in the arm, or another function, keeps the arm's. The
//! translator does the same (`canon::speculate`), and Metal's words here say where it is so.
//!
//! One row is recorded and not compared, `arms_behind_a_break, optimized`: Metal writes a loop of a
//! stated trip count out and speculates some of its last trips together, how many of which nothing
//! states. The translator keeps each trip's threads there and says so
//! (`unmeasured-group-speculation`). Under `-Os` and `-O0` Metal keeps the loop, and the row compares.
//!
//! # Why this family is safe
//!
//! Every loop ends after a number of trips the source states, 32 at most, and every read and write is
//! inside its buffer. No function reads a named thread, so none reads one that is not in the arm.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::degradation::Degradation;
use crate::replay::notice_allowance;
use crate::shader_programs::{answer, given, Linked, Row, ShaderPrograms};
use crate::transcript::Element::U32;

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![ShaderPrograms {
        name: "group-functions-in-short-arms",
        rows,
        allowances: notices,
    }]
}

/// The row whose loops Metal writes out.
const WRITTEN_OUT: &str = "arms_behind_a_break, optimized";

/// The notice of a device without maximal reconvergence, whose threads meet where it lets them, and
/// that of a shape the translator does not decide as Metal does, with the one row that holds it.
fn notices() -> Vec<Allowance> {
    let undecided = Degradation::UnmeasuredGroupSpeculation;
    vec![
        notice_allowance(Degradation::DeviceReconvergence.code()),
        notice_allowance(undecided.code()),
        Allowance::new(
            format!("case/{WRITTEN_OUT}/buffer/0"),
            Loosening::Unchecked,
            Justification::notice(undecided),
        ),
    ]
}

const KERNELS: [&[&str; 1]; 10] = [
    &["arms_of_one_function"],
    &["arms_of_a_choice"],
    &["arms_with_a_store"],
    &["arms_of_two_ways"],
    &["arms_of_two_functions"],
    &["arms_that_set_a_variable"],
    &["arms_in_other_forms"],
    &["choices_of_each_length"],
    &["arms_behind_a_break"],
    &["arms_with_a_call"],
];

/// The libraries of the kernels: how each is optimized.
const LIBRARIES: [(&str, &str); 4] = [
    ("optimized", "shader_programs/short_arms"),
    ("for size", "shader_programs/short_arms_os"),
    ("unoptimized", "shader_programs/short_arms_o0"),
    (
        "unoptimized and marked",
        "shader_programs/short_arms_optnone",
    ),
];

/// The libraries of the visible functions.
const CALLEES: [(&str, &str); 3] = [
    ("optimized", "shader_programs/short_arms_callees"),
    ("unoptimized", "shader_programs/short_arms_callees_o0"),
    (
        "unoptimized and marked",
        "shader_programs/short_arms_callees_optnone",
    ),
];

/// The words that say which threads take an arm.
const GIVEN: [u32; 8] = [7, 1, 0x10, 3, 0x8000_0001, 12, 0xFFFF, 5];
/// The threads, two SIMD groups of one threadgroup, and the words each writes.
const THREADS: u32 = 64;
const WORDS: u32 = 32;

fn row(name: String, fixture: &'static str, entries: &'static [&'static str; 1]) -> Row {
    let words = (THREADS * WORDS) as usize;
    let mut buffers = vec![answer(0, words, U32), given(1, GIVEN)];
    if entries[0] == "arms_with_a_store" {
        buffers.push(answer(2, words, U32));
    }
    Row::new(name, fixture, entries, THREADS)
        .over([THREADS, 1, 1], [THREADS, 1, 1])
        .buffers(buffers)
}

fn rows() -> Vec<Row> {
    let mut rows = Vec::new();
    for (how, fixture) in LIBRARIES {
        for entries in KERNELS {
            // Metal's compiler reads the variables of an unmarked library as values and writes its
            // loops out, as no setting of the compiler's own has it.
            let own = ["arms_in_other_forms", "arms_behind_a_break"].contains(&entries[0]);
            if how == "unoptimized" && own {
                continue;
            }
            rows.push(row(format!("{}, {how}", entries[0]), fixture, entries));
        }
    }
    // An optimized kernel and an unoptimized one, each with the functions of every library.
    for (how, fixture) in [LIBRARIES[0], LIBRARIES[3]] {
        for (theirs, callees) in CALLEES {
            let name = format!("{how} kernel, functions {theirs}");
            let row = row(name, fixture, &["arms_of_a_visible_function"]);
            rows.push(row.linking(Linked {
                fixture: callees,
                functions: &["broadcast_in_an_arm", "first_in_an_arm"],
                depth: 1,
            }));
        }
    }
    rows
}

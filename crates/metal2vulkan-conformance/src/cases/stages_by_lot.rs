//! The programs the other lots draw for kernels, as the vertex and the fragment functions of draws
//! (`scripts/drawn-programs/stage_functions.py`).
//!
//! - `textures-sampled-by-lot-in-fragments`, `-in-vertices`: eight functions each, of
//!   [`textures_by_lot`]'s kind: textures of every type but the multisampled
//!   ones sampled, gathered, compared with and read.
//! - `argument-graphs-drawn-by-lot-in-fragments`, `-in-vertices`: seven each of
//!   [`argument_graphs`]'s kind, which walk argument buffers to numbers,
//!   textures and samplers.
//! - `programs-drawn-by-lot-in-fragments`, `-in-vertices`: seven each of
//!   [`drawn_by_lot`]'s kind, whole small programs, without threadgroup memory.
//! - `textures-written-by-lot-in-fragments`, `-in-turns-of-stages`: six rows each of
//!   [`textures_written_by_lot`](super::textures_written_by_lot)'s kind. Where a kernel's threads wait at
//!   a barrier the pass ends, and the next pass's function goes on with the same textures: a texel one
//!   draw wrote another reads or counts in, and a kernel reads all of them at the end. In the second
//!   case each pass is a draw of vertices, a draw of fragments or a dispatch.
//! - `buffers-counted-by-lot-in-fragments`, `-in-turns-of-stages`: six rows each of passes over three
//!   arrays of atomic numbers in device memory. A thread works on an element of its own by every atomic
//!   function and keeps what it answers, joins its number to elements it shares by the pass's one
//!   operation there, and reads what earlier passes left of others.
//!
//! - `textures-sampled-by-lot-in-draws-of-macos-10-13`,
//!   `argument-graphs-drawn-by-lot-in-draws-of-macos-11`,
//!   `programs-drawn-by-lot-in-draws-of-macos-12`, `buffers-counted-by-lot-in-draws-of-macos-13`,
//!   `textures-written-by-lot-in-draws-of-macos-14`: the rows of both cases of the family, their
//!   library compiled for that release in its language, as an older program's is. Two sampled rows
//!   compare at a level, which Metal 2.0 has not on a Mac.
//!
//! No word of the counted buffers depends on the order of a pass's threads. An element of its own is
//! one thread's alone, whose operations answer in the order of the text. On the elements threads share
//! a pass does one operation, of those whose result no order changes (`and`, `or`, `xor`, `min`, `max`,
//! and sums that wrap or, of floats, of whole numbers far below 2^24), and drops what it answers. What
//! another thread or all of them left is read in a later pass. A pixel lies in one of the two
//! triangles, so it does its operations once; a helper thread's would show in the sums.
//!
//! A vertex function draws points with no rasterization, a vertex a thread. A fragment function covers
//! a target of eight pixels a row by two triangles, a pixel a thread, in a pass without attachments; the
//! pixels along the triangles' shared edge bring helper threads, which must leave nothing. A draw may
//! run a vertex more than once, so what a vertex function does leaves the same words done twice.
//!
//! `stage-lots.tsv` holds the rows, which the script writes. Every word has one answer; the script works
//! out all but the small programs', whose kernels it takes as they are.
//!
//! # Why this family is safe
//!
//! It is the other lots' own: every loop has its bound in the text, every index, texel and address lies
//! inside its buffer or texture, and every resource a pass reaches is bound or told of.

use std::sync::LazyLock;

use super::argument_graphs::{number, word};
use super::textures_by_lot::GIVEN;
use super::{argument_graphs, drawn_by_lot, textures_by_lot};
use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::replay::notice_allowance;
use crate::shader_programs::{
    answer, given, Buffer, Image, Row, ShaderPrograms, Stage, State, Turn,
};
use crate::transcript::Element::{F32, I32, U32};

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![
        ShaderPrograms {
            name: "textures-sampled-by-lot-in-fragments",
            rows: || rows("textures-sampled-by-lot-in-fragments"),
            allowances: textures_by_lot::notices,
        },
        ShaderPrograms {
            name: "textures-sampled-by-lot-in-vertices",
            rows: || rows("textures-sampled-by-lot-in-vertices"),
            allowances: textures_by_lot::notices,
        },
        ShaderPrograms {
            name: "argument-graphs-drawn-by-lot-in-fragments",
            rows: || rows("argument-graphs-drawn-by-lot-in-fragments"),
            allowances: argument_graphs::notices,
        },
        ShaderPrograms {
            name: "argument-graphs-drawn-by-lot-in-vertices",
            rows: || rows("argument-graphs-drawn-by-lot-in-vertices"),
            allowances: argument_graphs::notices,
        },
        ShaderPrograms {
            name: "programs-drawn-by-lot-in-fragments",
            rows: || rows("programs-drawn-by-lot-in-fragments"),
            allowances: depths,
        },
        ShaderPrograms {
            name: "programs-drawn-by-lot-in-vertices",
            rows: || rows("programs-drawn-by-lot-in-vertices"),
            allowances: depths,
        },
        ShaderPrograms {
            name: "textures-written-by-lot-in-fragments",
            rows: || rows("textures-written-by-lot-in-fragments"),
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "textures-written-by-lot-in-turns-of-stages",
            rows: || rows("textures-written-by-lot-in-turns-of-stages"),
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "buffers-counted-by-lot-in-fragments",
            rows: || rows("buffers-counted-by-lot-in-fragments"),
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "buffers-counted-by-lot-in-turns-of-stages",
            rows: || rows("buffers-counted-by-lot-in-turns-of-stages"),
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "textures-sampled-by-lot-in-draws-of-macos-10-13",
            rows: || {
                older(
                    "textures-sampled-by-lot-in-",
                    "old_targets/stage_sampled_10_13",
                )
            },
            allowances: textures_by_lot::notices,
        },
        ShaderPrograms {
            name: "argument-graphs-drawn-by-lot-in-draws-of-macos-11",
            rows: || {
                older(
                    "argument-graphs-drawn-by-lot-in-",
                    "old_targets/stage_graphs_11",
                )
            },
            allowances: argument_graphs::notices,
        },
        ShaderPrograms {
            name: "programs-drawn-by-lot-in-draws-of-macos-12",
            rows: || older("programs-drawn-by-lot-in-", "old_targets/stage_programs_12"),
            allowances: depths,
        },
        ShaderPrograms {
            name: "buffers-counted-by-lot-in-draws-of-macos-13",
            rows: || older("buffers-counted-by-lot-in-", "old_targets/stage_counted_13"),
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "textures-written-by-lot-in-draws-of-macos-14",
            rows: || {
                older(
                    "textures-written-by-lot-in-",
                    "old_targets/stage_written_14",
                )
            },
            allowances: Vec::new,
        },
    ]
}

/// The depth texture the small programs read.
fn depths() -> Vec<Allowance> {
    vec![notice_allowance(Degradation::RestrictedDepthUpload.code())]
}

/// A line a pass and a line a buffer, each after its case and its row.
const LIST: &str = include_str!("../../stage-lots.tsv");

/// A row of the list: its case, its name, its functions, and its lines past the first two fields.
struct Listed {
    case: &'static str,
    name: &'static str,
    entries: Vec<&'static str>,
    lines: Vec<Vec<&'static str>>,
}

/// The rows of the list, in its order.
static ROWS: LazyLock<Vec<Listed>> = LazyLock::new(|| {
    let mut rows: Vec<Listed> = Vec::new();
    for line in LIST.lines() {
        let mut fields = line.split('\t');
        let mut field = || fields.next().expect("a case and a row");
        let (case, name) = (field(), field());
        let rest: Vec<_> = fields.collect();
        if rows
            .last()
            .is_none_or(|row| (row.case, row.name) != (case, name))
        {
            rows.push(Listed {
                case,
                name,
                entries: Vec::new(),
                lines: Vec::new(),
            });
        }
        let row = rows.last_mut().expect("a row, just pushed");
        if rest[0] == "run" {
            row.entries.push(rest[2]);
        }
        row.lines.push(rest);
    }
    rows
});

/// The parts of a field, `-` being none.
fn parts(field: &'static str) -> impl Iterator<Item = &'static str> {
    field.split(' ').filter(|part| *part != "-")
}

/// A pass as the list writes it: `run`, its stage, its function, and what it is bound.
fn turn(line: &[&'static str]) -> Turn {
    let &[_, stage, entry, buffers, textures, samplers] = line else {
        panic!("a pass has six fields: {line:?}");
    };
    Turn {
        stage: match stage {
            "vertex" => Stage::Vertex,
            "fragment" => Stage::Fragment,
            _ => Stage::Kernel,
        },
        entry,
        buffers: parts(buffers).map(|at| number(at) as u32).collect(),
        textures: parts(textures)
            .map(|part| {
                let (index, image) = part.split_once('=').expect("an index and a texture");
                let (table, at) = image.split_at(1);
                let at = number(at) as u32;
                let image = match table {
                    "t" => Image::Lot(at),
                    "w" => Image::Stored(at),
                    _ => drawn_by_lot::TEXTURES[at as usize],
                };
                (number(index) as u32, image)
            })
            .collect(),
        samplers: parts(samplers)
            .map(|at| {
                (
                    number(at) as u32,
                    [State::Repeat, State::Clamp][number(at) as usize],
                )
            })
            .collect(),
    }
}

/// A buffer as the list writes it: `buffer`, where it is bound, and its words.
fn buffer(line: &[&'static str]) -> Buffer {
    let words: Vec<_> = line[2].split(' ').map(word).collect();
    let bound = line[1].split(',').filter(|at| *at != "-");
    bound.fold(Buffer::argument(words), |buffer, at| {
        let (index, offset) = at.split_once('+').expect("an index and an offset");
        buffer.at(number(index) as u32, number(offset))
    })
}

fn rows(case: &'static str) -> Vec<Row> {
    ROWS.iter()
        .filter(|row| row.case == case)
        .map(row)
        .collect()
}

/// The rows of every case whose name begins with `family`, with the functions of `fixture`. A line
/// `later` is a row's whose function the language of an older program has not.
fn older(family: &str, fixture: &'static str) -> Vec<Row> {
    ROWS.iter()
        .filter(|row| row.case.starts_with(family))
        .filter(|row| row.lines.iter().all(|line| line[0] != "later"))
        .map(|of| row(of).of_fixture(fixture))
        .collect()
}

/// The row of a case as it runs. The family the case's name begins with decides the fixture, the threads
/// and the buffers that no line of the list states.
fn row(of: &'static Listed) -> Row {
    let turns: Vec<Turn> = (of.lines.iter())
        .filter(|line| line[0] == "run")
        .map(|line| turn(line))
        .collect();
    let (fixture, threads, mut buffers) = match of.case {
        case if case.starts_with("textures-sampled") => (
            "shader_programs/stage_sampled",
            32,
            vec![answer(0, 32 * 8, U32), given(1, GIVEN)],
        ),
        case if case.starts_with("argument-graphs") => (
            "shader_programs/stage_graphs",
            32,
            vec![answer(0, 32 * 8, U32)],
        ),
        case if case.starts_with("programs-drawn") => {
            let used = |at: &u32| turns.iter().any(|turn| turn.buffers.contains(at));
            let held = (0..)
                .zip(drawn_by_lot::buffers())
                .filter(|(at, _)| used(at));
            (
                "shader_programs/stage_programs",
                32,
                held.map(|(_, buffer)| buffer).collect(),
            )
        }
        case if case.starts_with("textures-written") => (
            "shader_programs/stage_written",
            64,
            vec![answer(0, 64 * (8 + 4), U32), given(1, GIVEN)],
        ),
        _ => (
            "shader_programs/stage_counted",
            64,
            vec![
                answer(0, 64 * 8, U32),
                given(1, GIVEN),
                answer(2, 64 + 16, U32),
                answer(3, 64 + 16, I32),
                answer(4, 64 + 16, F32),
            ],
        ),
    };
    let stated = of.lines.iter().filter(|line| line[0] == "buffer");
    buffers.extend(stated.map(|line| buffer(line)));
    Row::new(of.name, fixture, &of.entries, threads)
        .buffers(buffers)
        .turns(turns)
}

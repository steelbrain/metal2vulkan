//! Kernels drawn by lot that read their way through argument buffers
//! (`scripts/drawn-programs/argument_graphs.py`).
//!
//! - `argument-graphs-drawn-by-lot`: seventeen kernels of eight steps over two to four drawn
//!   structures of numbers of any width, textures, samplers, structures, pointers to later structures and
//!   to numbers, lists, and arrays of these. The kernel is bound one or two of the buffers and reaches the
//!   others by addresses. A step walks to a number, a texture or a sampler: by indices the run picks,
//!   beside what a pointer names, along a list, through a reference, a copy, a function, a choice of two
//!   pointers or an array of them.
//! - `argument-graphs-drawn-by-lot-without-optimization`: the same of a library built without
//!   optimization.
//!
//! `argument-graphs.tsv` holds the buffers, which the script writes; its words say what each names.
//! Every value read is whole and every index in range, so each word has one answer, which the script
//! works out too.
//!
//! # Why this family is safe
//!
//! The one loop, along a list, takes three steps at most by its own text, and a list's end is a null
//! pointer the loop tests. Every address lies inside a buffer the pass is told of.

use std::sync::LazyLock;

use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::replay::notice_allowance;
use crate::shader_programs::{answer, Buffer, Image, Row, ShaderPrograms, State, Word};
use crate::transcript::Element::U32;

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![
        ShaderPrograms {
            name: "argument-graphs-drawn-by-lot",
            rows: || rows("shader_programs/argument_graphs"),
            allowances: notices,
        },
        ShaderPrograms {
            name: "argument-graphs-drawn-by-lot-without-optimization",
            rows: || rows("shader_programs/argument_graphs_o0"),
            allowances: notices,
        },
    ]
}

/// What a device may answer otherwise and none of these words shows: a coordinate in texels lies well
/// inside one, and a depth lies in `[0, 1]`.
pub(super) fn notices() -> Vec<Allowance> {
    [
        Degradation::ArgumentPixelSamplerScaling,
        Degradation::RestrictedDepthUpload,
    ]
    .map(|kind| notice_allowance(kind.code()))
    .into()
}

/// A line a buffer: its kernel, the index and the offset it is bound at or `-`, and its words.
const LIST: &str = include_str!("../../argument-graphs.tsv");
/// The threads of a kernel, and the words each writes.
const THREADS: u32 = 32;
const WORDS: u32 = 8;

/// The kernels the list names, each once, in its order.
static KERNELS: LazyLock<Vec<[&'static str; 1]>> = LazyLock::new(|| {
    let mut kernels: Vec<_> = LIST.lines().map(|line| [fields(line)[0]]).collect();
    kernels.dedup();
    kernels
});

fn fields(line: &'static str) -> [&'static str; 3] {
    let mut fields = line.split('\t');
    [(); 3].map(|()| fields.next().expect("a line has three fields"))
}

fn rows(fixture: &'static str) -> Vec<Row> {
    let row = |entries: &'static [&'static str; 1]| {
        let mut buffers = vec![answer(0, (THREADS * WORDS) as usize, U32)];
        for [_, bound, words] in LIST.lines().map(fields).filter(|of| of[0] == entries[0]) {
            let words: Vec<_> = words.split(' ').map(word).collect();
            let mut buffer = Buffer::argument(words);
            for at in bound.split(',').filter(|at| *at != "-") {
                let (index, offset) = at.split_once('+').expect("an index and an offset");
                buffer = buffer.at(number(index) as u32, number(offset));
            }
            buffers.push(buffer);
        }
        Row::new(entries[0], fixture, entries, THREADS).buffers(buffers)
    };
    KERNELS.iter().map(row).collect()
}

pub(super) fn number(text: &str) -> u64 {
    text.parse().expect("a number")
}

/// Eight bytes of a buffer as the list writes them.
pub(super) fn word(text: &str) -> Word {
    match text.as_bytes()[0] {
        b'w' => Word::Texture(Image::Stored(number(&text[1..]) as u32)),
        b't' => Word::Texture(Image::Lot(number(&text[1..]) as u32)),
        b's' => Word::Sampler(match &text[1..] {
            "0" => State::Repeat,
            _ => State::Clamp,
        }),
        b'@' => {
            let (of, offset) = text[1..].split_once('+').expect("a buffer and a byte");
            Word::Address(number(of) as usize, number(offset))
        }
        _ => Word::Plain(u64::from_str_radix(text, 16).expect("a word")),
    }
}

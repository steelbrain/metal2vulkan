//! Kernels drawn by lot over function constants, each made with three sets of values
//! (`scripts/drawn-programs/specialized_functions.py`).
//!
//! - `functions-specialized-by-lot`: twenty-four kernels, each over four to nine function constants, scalars
//!   and vectors of every type, and program-scope constants worked out from them, one of them standing in
//!   for a constant left without a value. They are a loop's count, a switch's or a branch's condition, an
//!   index, a shift, an operand; and a constant declares a buffer or a texture that the kernel may take.
//! - `functions-specialized-by-lot-without-optimization`: ten of them of a library built without
//!   optimization. Metal makes no pipeline of the others there: what stands in for a constant without a
//!   value, a comparison of vectors, or a place of a vector of `bool` that is itself worked out, stays a
//!   constructor there.
//!
//! `specialized-functions.tsv` holds each set: a constant's index, type and bytes, and what of the buffer
//! and the texture the kernel takes with it. Every number is whole and every index masked to its array,
//! so each word has one answer, which the script works out too.
//!
//! # Why this family is safe
//!
//! Every loop takes seven steps at most by its own text, and every read and write lies in its buffer.

use std::sync::LazyLock;

use crate::function_facts::{ConstantAt, ConstantValue};
use crate::shader_programs::{answer, given, Image, Row, ShaderPrograms};
use crate::transcript::Element::U32;
use metal2vulkan::metal::DataType;

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![
        ShaderPrograms {
            name: "functions-specialized-by-lot",
            rows: || rows("shader_programs/specialized_lots", |_| true),
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "functions-specialized-by-lot-without-optimization",
            rows: || {
                rows("shader_programs/specialized_lots_o0", |kernel| {
                    PLAIN.contains(&kernel)
                })
            },
            allowances: Vec::new,
        },
    ]
}

/// A line a set of values: the kernel, its constants, and which of the buffer and the texture it takes.
const LIST: &str = include_str!("../../specialized-functions.tsv");
/// The kernels Metal's compiler makes of a library built without optimization, with each of their sets.
const PLAIN: [&str; 10] = [
    "special_0",
    "special_1",
    "special_2",
    "special_3",
    "special_7",
    "special_9",
    "special_15",
    "special_17",
    "special_22",
    "special_23",
];
/// The words the kernels read through buffer 1, and through the buffer a constant declares.
const GIVEN: [u32; 8] = [7, 1, 0x10, 3, 0x8000_0001, 12, 0xFFFF, 5];
const MORE: u32 = 0x9E37_79B9;
/// The threads of a kernel, and the words each writes.
const THREADS: u32 = 16;
const WORDS: u32 = 4;

type Set = (String, [&'static str; 1], Vec<ConstantValue>, &'static str);

static SETS: LazyLock<Vec<Set>> = LazyLock::new(|| {
    let set = |(at, line): (usize, &'static str)| {
        let mut fields = line.split('\t');
        let [kernel, constants, takes] =
            [(); 3].map(|()| fields.next().expect("a line has three fields"));
        let constants = constants.split(' ').map(constant).collect();
        (
            format!("{kernel}, set {}", at % 3),
            [kernel],
            constants,
            takes,
        )
    };
    LIST.lines().enumerate().map(set).collect()
});

/// The constant `text` states as `INDEX:TYPE:BYTES`, the type in the language's words.
fn constant(text: &str) -> ConstantValue {
    let mut parts = text.split(':');
    let [index, of, bytes] = [(); 3].map(|()| parts.next().expect("a constant has three parts"));
    let named = |one: &&DataType| {
        let name = one.name().strip_prefix("MTLDataType");
        name.is_some_and(|name| name.eq_ignore_ascii_case(of))
    };
    ConstantValue {
        at: ConstantAt::Index(index.parse().expect("an index")),
        data_type: *DataType::ALL.iter().find(named).expect("a type"),
        bytes: (0..bytes.len() / 2)
            .map(|at| u8::from_str_radix(&bytes[2 * at..2 * at + 2], 16).expect("a byte"))
            .collect(),
    }
}

fn rows(fixture: &'static str, takes_part: fn(&str) -> bool) -> Vec<Row> {
    let row = |(name, entries, constants, takes): &'static Set| {
        let mut buffers = vec![answer(0, (THREADS * WORDS) as usize, U32), given(1, GIVEN)];
        if takes.contains("more") {
            buffers.push(given(2, (1..9).map(|at| (0x0101_0101 * at) ^ MORE)));
        }
        Row::new(name, fixture, entries, THREADS)
            .buffers(buffers)
            .textures(takes.contains("image").then_some((0, Image::Lot(2))))
            .constants(constants.iter().cloned())
    };
    (SETS.iter().filter(|(_, [kernel], ..)| takes_part(kernel)))
        .map(row)
        .collect()
}

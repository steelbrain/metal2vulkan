//! Kernels drawn by lot whose functions hand each other addresses, objects and handles
//! (`scripts/drawn-programs/functions_handed.py`).
//!
//! - `functions-drawn-by-lot`: eight kernels of three to six functions that the compiler does not
//!   lay in line. They take pointers into thread, threadgroup, device and constant memory,
//!   structures of such pointers and of numbers by reference, one that points to another among
//!   them, and textures and samplers out of an argument buffer; some answer with a pointer or
//!   none. Half of the kernels hold more than 131,072 instructions once their calls are in line,
//!   where the translator gives a kernel another form, half fewer.
//!
//! Every word has one answer, which the script works out too.
//!
//! # Why this family is safe
//!
//! No wrong word makes a loop endless or an index leave its array: every loop has a bound fixed in
//! the text, no function calls itself, every pointer has eight words behind it that the kernel has
//! set, and every index is masked to them. A pointer that may be none is compared before it is read
//! through.

use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::replay::notice_allowance;
use crate::shader_programs::{given, u32s, Buffer, Image, Row, ShaderPrograms, State, Word};
use crate::transcript::Element::U32;

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![ShaderPrograms {
        // Row: Argument buffers tier 2, from Apple6
        name: "functions-drawn-by-lot",
        rows,
        allowances: notices,
    }]
}

/// The notices of a sample through an argument buffer's sampler, and of a pointer into thread memory
/// held as its integer: `handed_2` reads one at an address in either of two structures, which hold
/// pointers into different memories at one offset, and the translator does not tell them apart.
fn notices() -> Vec<Allowance> {
    vec![
        notice_allowance(Degradation::ArgumentPixelSamplerScaling.code()),
        notice_allowance(Degradation::ThreadPointerBits.code()),
    ]
}

const HANDED: [&[&str; 1]; 8] = [
    &["handed_0"],
    &["handed_1"],
    &["handed_2"],
    &["handed_3"],
    &["handed_4"],
    &["handed_5"],
    &["handed_6"],
    &["handed_7"],
];

const FIXTURE: &str = "shader_programs/functions_handed";
const THREADS: u32 = 8;
/// The words a thread writes, and those of threadgroup memory it has.
const WORDS: u32 = 16;

fn rows() -> Vec<Row> {
    let words = |factor: u32, from: u32, count: u32| {
        (from..from + count).map(move |n| n.wrapping_mul(factor))
    };
    let row = |entries: &&'static [&'static str; 1]| {
        // Two tables, two lists, four textures and two samplers.
        let table = |t: u32| Buffer::of(u32s(words(0xc2b2_ae35, 5 + 64 * t, 16)));
        let list = |t: u32| Buffer::of(u32s(words(0x27d4_eb2f, 7 + 64 * t, 16)));
        let named = (3..7).map(|at| Word::Address(at, 0));
        let pictures = (0..4).map(|n| Word::Texture(Image::Words(n)));
        let how = [Word::Sampler(State::Clamp), Word::Sampler(State::Repeat)];
        let args: Vec<Word> = named.chain(pictures).chain(how).collect();
        let first = (0..THREADS * WORDS).map(|n| n.wrapping_mul(0x0101_0101).wrapping_add(1));
        let out = Buffer::of(u32s(first));
        Row::new(entries[0], FIXTURE, *entries, THREADS)
            .buffers([
                out.at(0, 0).compared(U32),
                given(1, words(0x9e37_79b1, 1, 64)),
                given(2, words(0x85eb_ca6b, 3, 64)),
                table(0),
                table(1),
                list(0),
                list(1),
                Buffer::argument(args).at(3, 0),
            ])
            .threadgroup_memory(4 * WORDS * THREADS)
    };
    HANDED.iter().map(row).collect()
}

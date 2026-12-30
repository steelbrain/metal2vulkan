//! Kernels drawn by lot from what MSL holds, whose words any right compiler agrees on.
//!
//! - `programs-drawn-by-lot`: seven kernels, each a dozen statements over scalars and vectors of every
//!   type, structures, tables, threadgroup memory, atomics and textures, with a hash of all it kept.
//! - `programs-drawn-by-lot-unoptimized`: three more, of a library built without optimization.
//! - `programs-drawn-by-lot-structures`: fourteen that also pass structures by value, by reference and
//!   by pointer, and hold packed vectors, matrices, compare-and-exchange loops and textures they write
//!   and read.
//! - `programs-drawn-by-lot-structures-unoptimized`: six such of a library built without optimization.
//! - `programs-drawn-by-lot-specialized`: four such that take function constants of five types.
//!
//! No kernel was written for a form: together they put side by side what the cases of one form each
//! hold apart. Every float is a multiple of 1/8 below 16 and each step exact in its type, so nothing
//! rounds.
//!
//! # Why this family is safe
//!
//! One dispatch of 32 threads a row. Each loop runs three or four times, each index is taken within
//! its buffer, table or texture, each shift within its type, no divisor is zero, and no thread waits
//! but at a barrier its whole threadgroup reaches. A word or texel that a kernel writes and reads back
//! is the thread's own.

use metal2vulkan::metal::DataType;

use crate::case::Case;
use crate::degradation::Degradation;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::replay::notice_allowance;
use crate::shader_programs::{answer, f32s, u32s, Buffer, Image, Row, ShaderPrograms};
use crate::transcript::Element::U32;

/// A case's name and its rows.
type Program = (&'static str, fn() -> Vec<Row>);

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    let programs: [Program; 5] = [
        ("programs-drawn-by-lot", optimized),
        ("programs-drawn-by-lot-unoptimized", plain),
        ("programs-drawn-by-lot-structures", structures),
        (
            "programs-drawn-by-lot-structures-unoptimized",
            structures_plain,
        ),
        ("programs-drawn-by-lot-specialized", specialized),
    ];
    (programs.into_iter())
        .map(|(name, rows)| -> Box<dyn Case> {
            Box::new(ShaderPrograms {
                name,
                rows,
                // The depth texture the kernels sample.
                allowances: || vec![notice_allowance(Degradation::RestrictedDepthUpload.code())],
            })
        })
        .collect()
}

const THREADS: usize = 32;
/// The words of the buffer read and of each one updated atomically.
const WORDS: usize = 64;
/// The words of the fixtures' `Rec`.
const RECORD: usize = 48;
/// The word of a `Rec` whose high half is the padding of its `half3`.
const PADDED: usize = 3;

/// A `Rec` a kernel reads, the `n`th of them: every number an eighth of a whole one below 16.
fn record(n: u32) -> Vec<u8> {
    let whole = |k: u32| (n * 7 + k * 5) % 61;
    let eighth = |k: u32| (whole(k) as f32 - 30.0) / 8.0;
    // The bits of the half that is `k / 8`, for `k` of 8 to 63.
    let half = |k: u32| {
        let eighths = 8 + whole(k) % 56;
        let exponent = eighths.ilog2();
        ((exponent + 12) << 10) | ((eighths - (1 << exponent)) << (10 - exponent))
    };
    let halves = |k: u32| half(k) | half(k + 1) << 16;
    let mut words: Vec<u8> = Vec::new();
    // `a`, `b` and `c`.
    words.extend(f32s([eighth(0), 0.0]));
    words.extend(u32s([halves(1), half(3)]));
    words.extend(f32s([eighth(4), eighth(5)]));
    // `d`, `e` and `g`.
    words.extend(u32s([half(6)]));
    words.extend(f32s([eighth(7), eighth(8), eighth(9), 0.0, 0.0]));
    words.extend(u32s((10..14).map(|k| whole(k).wrapping_sub(30))));
    // `h`, `i` and `m`.
    words.extend(u32s([halves(14), halves(16)]));
    words.extend(f32s([eighth(18), eighth(19), eighth(20), 0.0, 0.0, 0.0]));
    words.extend(f32s((21..33).map(eighth)));
    // `n`, `q`, `r`, `s` and `u`.
    words.extend(u32s([whole(33) * 0x0403_0201, 0, half(34), 0]));
    words.extend(f32s([eighth(35), eighth(36)]));
    words.extend(u32s((37..40).map(|k| whole(k) * 0x0101_0003)));
    words.extend(u32s([0, whole(40).wrapping_mul(0x1357_9bdf), whole(41)]));
    words
}

/// A kernel of a fixture, and the buffers and textures it uses: Metal's validation stops a program that
/// binds another.
struct Drawn {
    entry: [&'static str; 1],
    buffers: &'static [u32],
    textures: &'static [u32],
}

const fn drawn(
    entry: [&'static str; 1],
    buffers: &'static [u32],
    textures: &'static [u32],
) -> Drawn {
    Drawn {
        entry,
        buffers,
        textures,
    }
}

/// The buffers of the kernels, each at its index.
pub(super) fn buffers() -> [Buffer; 6] {
    let words = (0..WORDS).map(|n| ((n * 37 % 121) as f32 - 60.0) / 8.0);
    let records: Vec<u8> = (0..16).flat_map(record).collect();
    let padding = (0..THREADS).map(|n| n * RECORD + PADDED);
    [
        Buffer::of(f32s(words)).at(0, 0),
        Buffer::of(records).at(1, 0),
        answer(2, RECORD * THREADS, U32).except(padding),
        answer(3, THREADS, U32),
        answer(4, WORDS, U32),
        answer(5, WORDS, U32),
    ]
}

/// The textures of the kernels, each at its index.
pub(super) const TEXTURES: [Image; 5] = [
    Image::Square,
    Image::Colour(0),
    Image::Depth,
    Image::Stacked,
    Image::Line,
];

fn rows(fixture: &'static str, kernels: &'static [Drawn]) -> Vec<Row> {
    let buffers = buffers();
    (kernels.iter())
        .map(|kernel| {
            let used = kernel
                .buffers
                .iter()
                .map(|&at| buffers[at as usize].clone());
            Row::new(kernel.entry[0], fixture, &kernel.entry, THREADS as u32)
                .over([THREADS as u32, 1, 1], [16, 1, 1])
                .buffers(used)
                .textures((kernel.textures.iter()).map(|&at| (at, TEXTURES[at as usize])))
        })
        .collect()
}

fn optimized() -> Vec<Row> {
    rows(
        "shader_programs/drawn_by_lot",
        const {
            &[
                drawn(["drawn_0"], &[0, 2, 3, 4], &[]),
                drawn(["drawn_1"], &[0, 3], &[]),
                drawn(["drawn_2"], &[0, 3], &[0]),
                drawn(["drawn_3"], &[0, 1, 3], &[]),
                drawn(["drawn_4"], &[0, 3, 5], &[0, 1]),
                drawn(["drawn_5"], &[0, 2, 3], &[]),
                drawn(["drawn_6"], &[0, 2, 3, 4], &[2]),
            ]
        },
    )
}

fn plain() -> Vec<Row> {
    rows(
        "shader_programs/drawn_by_lot_plain",
        const {
            &[
                drawn(["drawn_0"], &[0, 3], &[2]),
                drawn(["drawn_1"], &[0, 3], &[]),
                drawn(["drawn_2"], &[0, 1, 2, 3, 4, 5], &[0]),
            ]
        },
    )
}

fn structures() -> Vec<Row> {
    rows(
        "shader_programs/drawn_by_lot_structures",
        const {
            &[
                drawn(["drawn_0"], &[0, 1, 2, 3, 5], &[4]),
                drawn(["drawn_1"], &[0, 1, 2, 3, 4, 5], &[0, 1]),
                drawn(["drawn_2"], &[0, 1, 2, 3, 4, 5], &[1, 3]),
                drawn(["drawn_3"], &[0, 1, 2, 3, 4, 5], &[0, 1, 2, 4]),
                drawn(["drawn_4"], &[0, 1, 2, 3, 4, 5], &[0, 2]),
                drawn(["drawn_5"], &[0, 1, 2, 3], &[1]),
                drawn(["drawn_6"], &[0, 1, 2, 3, 4], &[3, 4]),
                drawn(["drawn_7"], &[0, 1, 2, 3, 4, 5], &[0, 2, 4]),
                drawn(["drawn_8"], &[0, 3, 4, 5], &[4]),
                drawn(["drawn_9"], &[0, 1, 2, 3, 4], &[0]),
                drawn(["drawn_10"], &[0, 1, 3, 4], &[]),
                drawn(["drawn_11"], &[0, 1, 2, 3, 4, 5], &[3]),
                drawn(["drawn_12"], &[0, 1, 3], &[]),
                drawn(["drawn_13"], &[0, 3], &[1]),
            ]
        },
    )
}

fn structures_plain() -> Vec<Row> {
    rows(
        "shader_programs/drawn_by_lot_structures_plain",
        const {
            &[
                drawn(["drawn_0"], &[0, 2, 3, 5], &[1]),
                drawn(["drawn_1"], &[0, 2, 3, 4, 5], &[0]),
                drawn(["drawn_2"], &[0, 2, 3, 4, 5], &[0, 2]),
                drawn(["drawn_3"], &[0, 1, 3, 5], &[3]),
                drawn(["drawn_4"], &[0, 1, 3], &[0, 1, 2, 4]),
                drawn(["drawn_5"], &[0, 3, 4, 5], &[]),
            ]
        },
    )
}

fn specialized() -> Vec<Row> {
    rows(
        "shader_programs/drawn_by_lot_specialized",
        const {
            &[
                drawn(["drawn_0"], &[0, 1, 2, 3], &[2]),
                drawn(["drawn_1"], &[0, 1, 2, 3], &[2, 3]),
                drawn(["drawn_2"], &[0, 3], &[4]),
                drawn(["drawn_3"], &[0, 1, 3, 4], &[2]),
            ]
        },
    )
    .into_iter()
    .map(|row| row.constants(constants()))
    .collect()
}

/// The function constants of the specialized kernels, one of each type.
fn constants() -> Vec<ConstantValue> {
    let constants = [
        (DataType::UInt, u32s([0x8000_0007])),
        (DataType::Short, (-300i16).to_le_bytes().to_vec()),
        (DataType::UChar, vec![200]),
        (DataType::Float, f32s([-2.625])),
        (DataType::Float2, f32s([11.5, -7.125])),
    ];
    (0..)
        .zip(constants)
        .map(|(at, (data_type, bytes))| ConstantValue {
            at: ConstantAt::Index(at),
            data_type,
            bytes,
        })
        .collect()
}

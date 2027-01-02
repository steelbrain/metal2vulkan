//! Rows that compute words: from the program's own constant tables and initializers, through
//! SIMD-group operations beside threadgroup arrays, through pointers a kernel moves, keeps or
//! picks, through functions called from many places, into packed pixels, and in the forms of the
//! older and the newest front ends; structures passed by value in a library built without
//! optimization; the integer functions and operators where one operand is a literal; and the
//! expressions a compiler's pattern tables look for; 64-bit shifts of narrower words; unsigned
//! differences held at 0 beside other conditions; and joins a path reaches with a value left out.

use crate::allowance::Allowance;
use crate::case::{StageInAttribute, StageInLayout, StageInput};
use crate::degradation::Degradation;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::replay::notice_allowance;
use crate::shader_programs::{
    answer, f32s, given, reconvergence_notice, u32s, Buffer, Image, Row, ShaderPrograms, State,
    Word,
};
use crate::transcript::Element::{self, F32, U32, U8};
use metal2vulkan::metal::{AttributeFormat, DataType, StepFunction};

/// Every case of this module.
pub fn all() -> [ShaderPrograms; 27] {
    CASES
}

/// The cases of this module.
const CASES: [ShaderPrograms; 27] = [
    ShaderPrograms {
        name: "shader-constant-tables",
        rows: tables,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-static-initializers",
        rows: initializers,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-simdgroup-words",
        rows: simdgroups,
        allowances: reconvergence_notice,
    },
    ShaderPrograms {
        name: "shader-buffer-pointers",
        rows: pointers,
        allowances: matrix_products,
    },
    ShaderPrograms {
        name: "shader-shared-functions",
        rows: shared_functions,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-exclusive-calls",
        rows: exclusive_calls,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-exclusive-unions",
        rows: exclusive_unions,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-packed-words",
        rows: packed,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "lanes-of-packed-vectors",
        rows: || packed_lanes("shader_programs/packed_lanes"),
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "lanes-of-packed-vectors-without-optimization",
        rows: || packed_lanes("shader_programs/packed_lanes_o0"),
        allowances: Vec::new,
    },
    // Row: none, core Metal
    ShaderPrograms {
        name: "structures-walked-by-their-bytes",
        rows: || {
            const LEFT: [&str; 4] = ["shorts", "halves", "words", "table"];
            walked_bytes("shader_programs/walked_bytes", &LEFT)
        },
        allowances: Vec::new,
    },
    // Row: none, core Metal
    ShaderPrograms {
        name: "structures-walked-by-their-bytes-without-optimization",
        rows: || walked_bytes("shader_programs/walked_bytes_o0", &["flags", "table"]),
        allowances: Vec::new,
    },
    // Row: none, core Metal
    ShaderPrograms {
        name: "a-structure-with-a-pointer-walked-by-its-bytes",
        rows: walked_beside,
        allowances: Vec::new,
    },
    // Row: none, core Metal
    ShaderPrograms {
        name: "sampler-tables-walked-by-their-numbers",
        rows: || walked_sampler_tables("shader_programs/walked_sampler_tables"),
        allowances: Vec::new,
    },
    // Row: none, core Metal
    ShaderPrograms {
        name: "sampler-tables-walked-by-their-numbers-without-optimization",
        rows: || walked_sampler_tables("shader_programs/walked_sampler_tables_o0"),
        allowances: Vec::new,
    },
    ShaderPrograms {
        // Row: none, core Metal
        name: "differences-held-at-zero",
        rows: held_differences,
        allowances: Vec::new,
    },
    ShaderPrograms {
        // Row: none, core Metal
        name: "joins-a-path-leaves-empty",
        rows: joins_left_empty,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "six-bytes-of-a-vector-of-three",
        rows: six_bytes,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "unions-of-a-functions-own",
        rows: || own_unions("shader_programs/own_unions"),
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "unions-of-a-functions-own-without-optimization",
        rows: || own_unions("shader_programs/own_unions_o0"),
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-imageblock-integers",
        rows: imageblocks,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-front-ends",
        rows: front_ends,
        allowances: front_end_notices,
    },
    ShaderPrograms {
        name: "structures-passed-by-value-without-optimization",
        rows: by_value,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "integer-functions-of-literals",
        rows: literals,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "long-products-of-literals",
        rows: products,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "expressions-compilers-match",
        rows: idioms,
        allowances: Vec::new,
    },
    // Row: none, core Metal
    ShaderPrograms {
        name: "shifts-of-widened-words",
        rows: widened_shifts,
        allowances: Vec::new,
    },
];

/// Lanes the run picks of packed vectors of 8- and 16-bit numbers, written, changed in place and
/// read: a record of nine words a thread or, in threadgroup memory, for four of them.
fn packed_lanes(fixture: &'static str) -> Vec<Row> {
    const RECORD: usize = 9;
    let values = || given(2, (0..24).map(|n| n * 7 % 31));
    vec![
        Row::new("device", fixture, &["pl_device"], 16).buffers([
            answer(0, 16 * RECORD, U32),
            answer(1, 16, U32),
            values(),
        ]),
        Row::new("threadgroup", fixture, &["pl_threadgroup"], 16)
            .threadgroup_memory(16 * RECORD as u32)
            .buffers([answer(0, 4 * RECORD, U32), values()]),
        Row::new("own", fixture, &["pl_own"], 16).buffers([answer(0, 16 * RECORD, U32), values()]),
    ]
}

/// Structures read and written through pointers to their bytes, or to the one kind of number they
/// hold, past the member each pointer starts at: a function's own, a constant table and threadgroup
/// memory. The first eight words are where each thread starts; the rest are the row's own places, each
/// a byte that a member holds.
///
/// Without the rows of `left`, for which Metal's own compiler (seen on the M3 Max) gives other words
/// than the bytes that lie there: `flags` and `table`, which the language defines, and `shorts`,
/// `halves` and `words`, which it does not. A device test of the runtime holds ours of all five
/// (`walked_structures`).
fn walked_bytes(fixture: &'static str, left: &[&str]) -> Vec<Row> {
    let row = |name, functions: &'static [&'static str], places: [u32; 4], words: usize| {
        let starts = [3, 0, 7, 19, 2, 11, 40, 5];
        Row::new(name, fixture, functions, 8).buffers([
            answer(0, 8 * words, U32),
            given(1, starts.into_iter().chain(places)),
        ])
    };
    let mut rows = vec![
        row("chars", &["chars"], [16, 2, 18, 33], 16),
        row("shorts", &["shorts"], [1, 0, 0, 0], 11),
        row("halves", &["halves"], [1, 0, 0, 0], 7),
        row("words", &["words"], [1, 0, 0, 0], 9),
        row("flags", &["flags"], [4, 0, 0, 0], 8),
        row("inner", &["inner"], [8, 5, 13, 0], 11),
        row("member", &["member"], [5, 0, 1, 0], 12),
        row("table", &["table"], [1, 5, 9, 0], 6),
        row("shared", &["shared"], [0, 33, 20, 0], 9).threadgroup_memory(384),
    ];
    rows.retain(|row| !left.contains(&row.name.as_str()));
    rows
}

/// A function's own structure of numbers, a pointer and a texture: bytes of its numbers written past
/// the array their pointer starts at, then each member read; and members written again, each time read
/// by their bytes.
fn walked_beside() -> Vec<Row> {
    let row = |name, functions| {
        let picture = Buffer::argument([Word::Texture(Image::Square)]);
        let places = [3, 0, 7, 19, 2, 11, 40, 5, 1, 16, 16, 0];
        Row::new(name, "shader_programs/walked_beside", functions, 8).buffers([
            answer(0, 8 * 8, U32),
            given(1, places),
            picture.at(2, 0),
        ])
    };
    vec![
        row("beside", &["beside"]),
        row("written again", &["written_again"]),
    ]
}

/// Constant tables of numbers beside samplers: the numbers read past the array their pointer starts at,
/// by the word and by the byte, and each table's samplers used.
fn walked_sampler_tables(fixture: &'static str) -> Vec<Row> {
    let row = |name, functions, places: &[u32], words: usize| {
        let picture = Buffer::argument([Word::Texture(Image::Square)]);
        let threads = places.len();
        Row::new(name, fixture, functions, threads as u32).buffers([
            answer(0, threads * words, U32),
            given(1, places.iter().copied()),
            picture.at(2, 0),
        ])
    };
    // Each word and byte a member holds; the sampler is words 4 and 5 of eight.
    let bytes: Vec<u32> = (0..12).chain(16..22).chain(24..26).collect();
    vec![
        row("words", &["words"], &[0, 2, 6, 1, 2, 6, 1, 0], 3),
        row("bytes", &["bytes"], &bytes, 2),
    ]
}

/// The words that [`six_bytes`] and [`own_unions`] read, four a thread. Each is a plain number as a
/// `float`, and as the two `half`s of its 16 bits; its low bits differ from thread to thread.
fn plain_words() -> Buffer {
    given(0, (0..32).map(|n| 0x4100_0800 + n * 0x0001_0107))
}

/// Six bytes, as three shorts, three halves and themselves: the compiler casts a vector of three to
/// one of six, and one of six to three.
fn six_bytes() -> Vec<Row> {
    let row = |name, functions: &'static [&'static str], words: usize| {
        Row::new(name, "shader_programs/six_bytes", functions, 8)
            .buffers([plain_words(), answer(1, 8 * words, U32)])
    };
    vec![row("split", &["sb_split"], 3), row("join", &["sb_join"], 4)]
}

/// Unions whose members the compiler reads out of one integer of 96, 128 or 256 bits.
fn own_unions(fixture: &'static str) -> Vec<Row> {
    let row = |name, functions: &'static [&'static str], words: usize| {
        Row::new(name, fixture, functions, 8).buffers([plain_words(), answer(1, 8 * words, U32)])
    };
    vec![
        row("rows", &["ou_rows"], 10),
        row("picked", &["ou_picked"], 7),
        row("again", &["ou_again"], 4),
    ]
}

/// The notice of a matrix product, whose sums a device adds in an order of its own; these are of
/// small integers, exact in any order.
fn matrix_products() -> Vec<Allowance> {
    vec![notice_allowance(Degradation::ReductionOrder.code())]
}

/// The notices of a sample through an argument buffer's sampler and of a `Depth32Float` texture
/// loaded with values, here of 0 to 1, which every device keeps.
fn front_end_notices() -> Vec<Allowance> {
    vec![
        notice_allowance(Degradation::ArgumentPixelSamplerScaling.code()),
        notice_allowance(Degradation::RestrictedDepthUpload.code()),
    ]
}

/// Each integer function and operator of each integer type with one operand a literal: about 300
/// expressions a type and 240 bit fields, over sixteen pairs of operands, one word each.
fn literals() -> Vec<Row> {
    const ENTRIES: [[&str; 1]; 10] = [
        ["int_literals"],
        ["uint_literals"],
        ["short_literals"],
        ["ushort_literals"],
        ["char_literals"],
        ["uchar_literals"],
        ["long_literals"],
        ["ulong_literals"],
        ["int_fields"],
        ["uint_fields"],
    ];
    // The low bits are each narrower type's operand.
    let edges = [
        0u64,
        1,
        u64::MAX,
        1 << 63,
        !(1 << 63),
        5,
        0x8000_8000_8000_8080,
        90,
    ];
    let mixed = |k: u64| (k + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k << 7;
    let first = (edges.into_iter()).chain((0..8).map(mixed));
    let second = (0..8).map(|k| edges[(k * 3 + 1) % 8]);
    let second = second.chain((8..16).map(|k| {
        if k % 2 == 0 {
            mixed(k)
        } else {
            edges[k as usize % 8]
        }
    }));
    let pairs: Vec<u8> = (first.zip(second))
        .flat_map(|(a, b)| [a, b])
        .flat_map(u64::to_le_bytes)
        .collect();
    (ENTRIES.iter())
        .map(|entry| {
            Row::new(entry[0], "shader_programs/functions_of_literals", entry, 16)
                .buffers([Buffer::of(pairs.clone()).at(0, 0), answer(1, 16 * 320, U32)])
        })
        .collect()
}

/// The high halves of 64-bit products of two literals, and of a literal and each of eight numbers.
fn products() -> Vec<Row> {
    let values = [
        0,
        1,
        u64::MAX,
        1 << 63,
        !(1 << 63),
        5,
        0x9E37_79B9_7F4A_7C15,
        90,
    ];
    let bytes: Vec<u8> = values.into_iter().flat_map(u64::to_le_bytes).collect();
    const ENTRIES: [[&str; 1]; 2] = [["of_unsigned"], ["of_signed"]];
    (ENTRIES.iter())
        .map(|entry| {
            Row::new(entry[0], "shader_programs/products_of_literals", entry, 8)
                .buffers([Buffer::of(bytes.clone()).at(0, 0), answer(1, 8 * 128, U32)])
        })
        .collect()
}

/// 64-bit shifts, a rotate and a bit field of words widened from 32 and 16 bits, and shifts of 1, by
/// sixteen amounts: each alone, beside its top bit, beside every bit above the low six and beside
/// the seventh. The Metal Shading Language shifts by the low six bits.
fn widened_shifts() -> Vec<Row> {
    const THREADS: usize = 64;
    let low = [0, 1, 7, 16, 31, 32, 33, 34, 40, 47, 48, 50, 56, 61, 62, 63];
    let high = [0, 0x8000_0000, 0xFFFF_FFC0, 0x40];
    let words = [1, u32::MAX, 0x8000_0001, 0x9E37_79B9];
    let pairs = (0..THREADS).flat_map(|i| [words[(i + i / 16) % 4], low[i % 16] | high[i / 16]]);
    vec![Row::new(
        "shifts",
        "shader_programs/shifts_of_widened_words",
        &["shifts"],
        THREADS as u32,
    )
    .buffers([given(0, pairs), answer(1, THREADS * 7 * 2, U32)])]
}

/// `subsat` of unsigned numbers of 32 and 16 bits, of a vector and of a constant, and the same as a
/// comparison and a choice or a branch, alone, beside other work and in a function: each between a
/// condition worked out before it and the choice or the branch that reads it behind, in a library
/// built with optimization and in one without.
fn held_differences() -> Vec<Row> {
    const THREADS: usize = 64;
    let pairs: [[u32; 2]; 16] = [
        [0, 0],
        [7, 3],
        [3, 7],
        [99, 100],
        [100, 99],
        [0x1_0005, 6],
        [5, 0x1_0006],
        [0x8000_0000, 0x7FFF_FFFF],
        [0x7FFF_FFFF, 0x8000_0000],
        [u32::MAX, 0],
        [0, u32::MAX],
        [u32::MAX, 1],
        [1, u32::MAX],
        [0xFFFF, 0xFFFE],
        [0x1_FFFE, 0xFFFF],
        [0x9E37_79B9, 0x3C6E_F372],
    ];
    let numbers = [[3, 0], [9, 5], [6, 7], [4, 2]];
    let four = (0..THREADS).flat_map(|i| {
        let ([a, b], [x, y]) = (pairs[i % 16], numbers[(i + i / 16) % 4]);
        [a, b, x, y]
    });
    let four: Vec<u32> = four.collect();
    let row = |name, fixture| {
        Row::new(name, fixture, &["differences"], THREADS as u32)
            .buffers([given(0, four.iter().copied()), answer(1, THREADS * 10, U32)])
    };
    vec![
        row("optimized", "shader_programs/differences_held_at_zero"),
        row("unoptimized", "shader_programs/differences_held_at_zero_o0"),
    ]
}

/// A kernel of four kinds that stores a word a thread: three make a colour and join at its packing,
/// the fourth makes a hash and comes by it, and all join at the store; four trips of a loop
/// around the same, one kind of which leaves the trip early; and four trips that each store. Each
/// kind in threadgroups whose sides are powers of two and in ones whose are not.
fn joins_left_empty() -> Vec<Row> {
    // Each kernel's grid is a square of a side, over which a thread stores some words.
    const KERNELS: [([&str; 1], u32, u32); 3] =
        [(["pattern"], 48, 1), (["rows"], 48, 1), (["trips"], 32, 4)];
    let mut rows = Vec::new();
    for (entries, side, each) in &KERNELS {
        for group in [[16, 16, 1], [12, 6, 1]] {
            rows.extend((0..4).map(|kind| {
                let name = format!("{}-{kind}-by-{}", entries[0], group[0]);
                Row::new(name, "shader_programs/joins_left_empty", entries, 1)
                    .over([*side, *side, 1], group)
                    .buffers([
                        answer(0, (side * side * each) as usize, U32),
                        given(1, [*side, kind]),
                    ])
            }));
        }
    }
    rows
}

/// The expressions compilers' pattern tables look for, some thousand of them, each over sixteen
/// sets of computed operands a thread and folded to one word: bit fields, rotates and bytes made of
/// shifts and masks, sums and products that are one instruction, clamps, choices, divisions by a
/// constant, and floats whose every step is exact.
fn idioms() -> Vec<Row> {
    const THREADS: usize = 32;
    const WORDS: usize = 48;
    const FIXTURES: [(&str, &[[&str; 1]]); 4] = [
        (
            "shader_programs/idioms_of_integers",
            &[
                ["integers_0"],
                ["integers_1"],
                ["integers_2"],
                ["integers_3"],
                ["integers_4"],
                ["integers_5"],
                ["integers_6"],
                ["integers_7"],
            ],
        ),
        (
            "shader_programs/idioms_of_longs",
            &[["longs_0"], ["longs_1"], ["longs_2"]],
        ),
        (
            "shader_programs/idioms_of_narrow",
            &[["narrow_0"], ["narrow_1"], ["narrow_2"], ["narrow_3"]],
        ),
        (
            "shader_programs/idioms_of_floats",
            &[
                ["floats_0"],
                ["floats_1"],
                ["floats_2"],
                ["floats_3"],
                ["floats_4"],
                ["floats_5"],
                ["floats_6"],
            ],
        ),
    ];
    let mut rows = Vec::new();
    for (fixture, entries) in FIXTURES {
        for entry in entries {
            let mut buffers = vec![given(0, [0]), answer(1, THREADS * WORDS, U32)];
            if fixture.ends_with("floats") {
                // Eighths of a whole number, below 8.
                let eighths = (0..64).map(|n| ((n * 37 % 121) as f32 - 60.0) / 8.0);
                buffers.push(Buffer::of(f32s(eighths)).at(2, 0));
            }
            rows.push(Row::new(entry[0], fixture, entry, THREADS as u32).buffers(buffers));
        }
    }
    rows
}

/// Program-scope constant tables: past 16 KiB, walked, stepped, picked, beside a buffer's
/// pointer or a loaded one, and in a struct passed by value.
fn tables() -> Vec<Row> {
    const TABLES: &str = "shader_programs/constant_tables";
    let run = |entries: &'static [&'static str], at: Vec<u32>| {
        let threads = at.len();
        Row::new(entries[0], TABLES, entries, threads as u32)
            .buffers([given(0, at), answer(1, threads, U32)])
    };
    let weights = || (0..17).map(|k| 77 + 1009 * k);
    let mut rows = vec![
        run(&["ct_large"], vec![0, 1, 15, 4095, 4096, 4351, 4607, 2048]),
        run(&["ct_walk"], vec![0, 1, 5, 16, 17, 100, 1000, 4608]),
        run(&["ct_stepped"], vec![0, 1, 2, 7, 4095, 4088, 4570, 2047]),
        run(&["ct_pick"], (0..12).map(|i| 5 * i + 3).collect()),
        run(&["ct_either"], (0..8).map(|i| 9 * i + 5).collect()),
        run(&["ct_exchanged_rows"], (0..8).collect()),
        Row::new("ct_table_or_buffer", TABLES, &["ct_table_or_buffer"], 8).buffers([
            given(0, [1, 3, 15, 0, 4, 28, 5, 2]),
            answer(1, 16, U32),
            given(2, weights()),
        ]),
    ];
    for swapped in [false, true] {
        for entries in [&["ct_references"], &["ct_returned"]] {
            let mut row =
                run(entries, (0..8).collect()).constants([ConstantValue::bool_at(0, swapped)]);
            row.name = format!("{}/{swapped}", entries[0]);
            rows.push(row);
        }
    }
    let mut beside = |entries: &'static [&'static str], held: bool, at: [u32; 8]| {
        rows.push(
            Row::new(format!("{}/{held}", entries[0]), TABLES, entries, 8).buffers([
                Buffer::of(u32s(weights())),
                given(0, at),
                answer(1, 8, U32),
                Buffer::argument([match held {
                    true => Word::Address(0, 0),
                    false => Word::Plain(0),
                }])
                .at(2, 0),
            ]),
        );
    };
    let places = [0, 1, 7, 15, 16, 21, 30, 9];
    beside(&["ct_table_or_loaded"], false, places);
    beside(&["ct_table_or_loaded"], true, places);
    // Of the loaded pointer and the table, each thread reads the one its word names; where the
    // pointer is null, no thread reads it.
    beside(&["ct_kept_beside_loaded"], false, places.map(|at| at & !1));
    beside(&["ct_kept_beside_loaded"], true, places);
    rows
}

/// Kernels whose few functions are called from ten places each, through one to four functions down
/// to one they all end at: with their caller's words or their own, from a loop with a value kept
/// over each call, with one call's answer given to the next, and with an early return. With every
/// call's function copied into it, the last's body has ten million instructions.
fn shared_functions() -> Vec<Row> {
    const SHARED: &str = "shader_programs/shared_functions";
    const THREADS: u32 = 64;
    let given = || given(0, (0..THREADS).map(|id| id.wrapping_mul(0x9e37_79b9)));
    let entries: [&[&str]; 4] = [
        &["sf_one_level"],
        &["sf_two_levels"],
        &["sf_three_levels"],
        &["sf_four_levels"],
    ];
    (entries.into_iter())
        .map(|entries| {
            // Of each thread's eight words, the kernel leaves two as they were.
            Row::new(entries[0], SHARED, entries, THREADS)
                .buffers([given(), answer(1, THREADS as usize * 8, U32)])
        })
        .collect()
}

/// Kernels whose functions are called from the arms of a few switches, of which a thread takes one
/// each: from arms of unequal depth, in loops with a value kept over each call, with several
/// answers live at once, with words of the caller's and of an arm's own, and with early returns.
/// With every call's function copied into it, each body has over 130,000 instructions.
fn exclusive_calls() -> Vec<Row> {
    const EXCLUSIVE: &str = "shader_programs/exclusive_calls";
    // The 8 images of 64 words the kernels read, and the 64 words that name what each arm calls.
    const TABLE: u32 = 512 + 64;
    const THREADS: u32 = 256;
    let table = || {
        let word =
            |i: u32| i.wrapping_mul(0x9e37_79b9) ^ i.wrapping_mul(0x85eb_ca6b).rotate_left(13);
        given(0, (0..TABLE).map(word))
    };
    let entries: [&[&str]; 3] = [
        &["xc_one_after_another"],
        &["xc_in_a_loop"],
        &["xc_in_four_loops"],
    ];
    (entries.into_iter())
        .map(|entries| {
            Row::new(entries[0], EXCLUSIVE, entries, THREADS)
                .buffers([table(), answer(1, THREADS as usize * 4, U32)])
        })
        .collect()
}

/// A kernel whose functions are called from the arms of switches as in [`exclusive_calls`], each arm
/// with unions of its own that the caller and the function both read and write through either
/// member, at bytes the type one member gives the union has nothing at.
fn exclusive_unions() -> Vec<Row> {
    const TABLE: u32 = 512;
    const THREADS: u32 = 256;
    let word = |i: u32| i.wrapping_mul(0x9e37_79b9) ^ i.wrapping_mul(0x85eb_ca6b).rotate_left(13);
    let table = given(0, (0..TABLE).map(word));
    vec![Row::new(
        "xu_unions",
        "shader_programs/exclusive_unions",
        &["xu_unions"],
        THREADS,
    )
    .buffers([table, answer(1, THREADS as usize * 4, U32)])]
}

/// The 32-bit constant of `value` at `index`.
fn constant(index: u32, data_type: DataType, value: [u8; 4]) -> ConstantValue {
    ConstantValue {
        at: ConstantAt::Index(index),
        data_type,
        bytes: value.to_vec(),
    }
}

/// Program-scope constants computed from function constants, and some no value is supplied for.
fn initializers() -> Vec<Row> {
    const INITIALIZERS: &str = "shader_programs/static_initializers";
    let mut rows = Vec::new();
    // `x` divides, so 0 makes infinities and a NaN; `n` counts the bits of a `half`'s divisor,
    // which is 0, a normal number, and past the largest `half`.
    for (name, x, n) in [
        ("zero", 0.0_f32, 0_u32),
        ("negative-zero", -0.0, 1),
        ("two", 2.0, 15),
        ("many", 510.0, 16),
        ("large", 3e38, 17),
        ("infinity", f32::INFINITY, 31),
    ] {
        rows.push(
            Row::new(format!("floats/{name}"), INITIALIZERS, &["si_floats"], 1)
                .constants([
                    constant(0, DataType::Float, x.to_le_bytes()),
                    constant(1, DataType::UInt, n.to_le_bytes()),
                    constant(2, DataType::UInt, 5_u32.to_le_bytes()),
                    constant(3, DataType::UInt, 6_u32.to_le_bytes()),
                ])
                .buffers([answer(0, 8, U32)]),
        );
    }
    let supplied = |b: Option<u32>| {
        let mut constants = vec![constant(2, DataType::UInt, 5_u32.to_le_bytes())];
        constants.extend(b.map(|b| constant(3, DataType::UInt, b.to_le_bytes())));
        // The words `b` itself reaches, whose value is undefined where none is supplied.
        let own = match b {
            None => vec![1, 6, 8, 12, 17],
            Some(_) => Vec::new(),
        };
        Row::new(
            ["unsupplied", "supplied"][usize::from(b.is_some())],
            INITIALIZERS,
            &["si_unsupplied"],
            1,
        )
        .constants(constants)
        .buffers([answer(0, 20, U32).except(own), given(1, [0])])
    };
    rows.extend([supplied(None), supplied(Some(6))]);
    rows
}

/// SIMD-group operations beside a threadgroup array of Metal's whole 32 KiB, threadgroup arrays
/// picked at run time, and minimums and maximums over NaN lanes.
fn simdgroups() -> Vec<Row> {
    const WORDS: &str = "shader_programs/simdgroup_words";
    let mut rows = Vec::new();
    for threads in [64, 96, 128] {
        rows.push(
            Row::new(
                format!("full-array-sums/{threads}"),
                WORDS,
                &["sw_full_array_sums"],
                threads,
            )
            .buffers([answer(0, threads as usize, U32)]),
        );
        rows.push(
            Row::new(
                format!("full-array-exchanges/{threads}"),
                WORDS,
                &["sw_full_array_exchanges"],
                threads,
            )
            .buffers([answer(0, 8 * threads as usize, U32)]),
        );
    }
    for pick in 0..3 {
        rows.push(
            Row::new(
                format!("picked-array/{pick}"),
                WORDS,
                &["sw_picked_array"],
                32,
            )
            .buffers([answer(0, 64, U32), given(1, [pick])]),
        );
    }
    // Each SIMD group's lanes: some NaN, none, all but one, every one.
    let nan = f32::NAN;
    let lanes = (0..128).map(|t| match (t / 32, t % 32) {
        (0, lane) if lane % 3 == 0 => nan,
        (1, lane) => ((5 * lane) % 17) as f32 - 8.0,
        (2, 7) => 3.0,
        (0, lane) => (lane % 13) as f32 - 4.0,
        _ => nan,
    });
    rows.push(
        Row::new("nan-lanes", WORDS, &["sw_nan_lanes"], 128)
            .buffers([Buffer::of(f32s(lanes)).at(0, 0), answer(1, 512, U32)]),
    );
    rows
}

/// Bytes moved within one buffer around an address it is bound at, pointers stored, compared and
/// converted, a pointer of a table or a loaded one, and SIMD-group matrices loaded and stored
/// through an argument buffer's pointers.
fn pointers() -> Vec<Row> {
    const POINTERS: &str = "shader_programs/buffer_pointers";
    // The bytes, bound at byte 256, and at byte 240 as the second argument.
    let bytes = || Buffer::of((0..1024_u32).map(|i| (i % 251) as u8).collect::<Vec<_>>());
    let ints = |words: &[i32]| {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        Buffer::of(bytes).at(1, 0)
    };
    let mut rows = Vec::new();
    // A length, and the displacements it is moved to and from, which overlap.
    for args in [
        [300, -64, 0],
        [301, 0, -64],
        [200, -101, -60],
        [200, -60, -101],
        [300, 37, 90],
    ] {
        rows.push(
            Row::new(
                format!("move/{}/{}/{}", args[0], args[1], args[2]),
                POINTERS,
                &["bp_move"],
                1,
            )
            .buffers([bytes().at(0, 256).compared(U8), ints(&args)]),
        );
    }
    for args in [[301, -64, 0], [301, 0, -64], [301, 40, 0]] {
        rows.push(
            Row::new(
                format!("move-between/{}/{}/{}", args[0], args[1], args[2]),
                POINTERS,
                &["bp_move_between"],
                1,
            )
            .buffers([bytes().at(0, 256).at(2, 240).compared(U8), ints(&args)]),
        );
    }
    for args in [
        [0, 0],
        [40, 96],
        [-64, 0],
        [0, -64],
        [-128, -32],
        [-32, -128],
        [-8, 40],
    ] {
        // The addresses themselves are the run's own; what the second kernel makes of them is
        // their distances, their order and the byte one names.
        rows.push(
            Row::new(
                format!("kept/{}/{}", args[0], args[1]),
                POINTERS,
                &["bp_store", "bp_read"],
                1,
            )
            .buffers([
                bytes().at(0, 256).at(2, 240),
                ints(&args),
                Buffer::of(vec![0; 40]).at(3, 0).scratch(),
                Buffer::of(vec![0; 40]).at(4, 0).compared(Element::U64),
            ]),
        );
    }
    rows.push(
        Row::new("table-or-loaded", POINTERS, &["bp_table_or_loaded"], 8).buffers([
            given(0, 100..108),
            given(1, 200..208),
            given(2, 300..308),
            Buffer::of(u32s(400..408)),
            Buffer::argument([Word::Plain(0), Word::Plain(0), Word::Address(3, 0)]).at(3, 0),
            answer(4, 8, U32),
            given(5, [0, 1, 2, 3, 3, 2, 1, 0]),
        ]),
    );
    // Four threadgroups of one SIMD group, each with an 8 by 8 block of 16 by 16 floats.
    rows.push(
        Row::new("matrices", POINTERS, &["bp_matrix"], 32)
            .over([64, 2, 1], [32, 1, 1])
            .buffers([
                Buffer::of(f32s((0..256).map(|k| ((k * k + k / 16) % 13) as f32))),
                Buffer::of(vec![0; 1024]).compared(F32),
                Buffer::argument([Word::Address(0, 0), Word::Address(1, 0), Word::Plain(0)])
                    .at(0, 0),
            ]),
    );
    // Every code of a ten-bit field, three a thread, as `[[stage_in]]` fetches it, with the
    // program-scope origin and size of the grid.
    rows.push(
        Row::new("ten-bits", POINTERS, &["bp_ten_bits"], 1)
            .over([342, 1, 1], [38, 1, 1])
            .stage_input(StageInput::new(
                vec![StageInAttribute {
                    index: 0,
                    format: AttributeFormat::UInt1010102Normalized,
                    offset: 0,
                    buffer_index: 0,
                }],
                vec![StageInLayout {
                    buffer_index: 0,
                    stride: Some(4),
                    step_function: StepFunction::ThreadPositionInGridX,
                    step_rate: 1,
                }],
                0,
            ))
            .buffers([
                given(
                    0,
                    (0..342).map(|i| {
                        let code = |k: u32| (3 * i + k) % 1024;
                        code(0) | code(1) << 10 | code(2) << 20 | (i & 3) << 30
                    }),
                ),
                answer(1, 4 * 342, U32),
                answer(2, 8, U32).except([3, 7]),
            ]),
    );
    rows
}

/// An imageblock's slices of 16-bit integers, written to textures of 8-bit ones, which take the
/// nearest value each holds. The last row of texels is written without a slice: the runtime refuses
/// an integer slice to a texture no other operation types (docs/runtime/TEXTURE-GAPS.md).
fn imageblocks() -> Vec<Row> {
    vec![Row::new(
        "ii_slices",
        "shader_programs/imageblock_integers",
        &["ii_slices"],
        16,
    )
    .over([4, 4, 1], [4, 4, 1])
    .imageblock([4, 4])
    .textures([(0, Image::WrittenSigned), (1, Image::WrittenUnsigned)])]
}

/// The value of a `half`'s bits, a NaN's excepted.
fn half_value(bits: u16) -> f32 {
    let (exponent, fraction) = (i32::from(bits >> 10 & 31), f32::from(bits & 0x3ff));
    let value = match exponent {
        0 => fraction * 2.0_f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1024.0 + fraction) * 2.0_f32.powi(exponent - 25),
    };
    value.copysign(if bits >> 15 == 0 { 1.0 } else { -1.0 })
}

/// Packed pixels stored to a buffer, and OpenCL C's `mad`.
fn packed() -> Vec<Row> {
    const PIXELS: &str = "shader_programs/packed_pixels";
    // Zeros, ties and near-ties of each channel's fraction, denormals, the largest finite values
    // and past them, infinities and negative values.
    let channels = [
        0.0,
        1.0,
        0.5,
        1.0 / 3.0,
        1.0 + 1.0 / 128.0,
        1.0 + 3.0 / 128.0,
        1.0 + 1.0 / 64.0,
        1.0 + 3.0 / 64.0,
        3.0e-5,
        6.1e-5,
        1.0e-6,
        65024.0,
        65280.0,
        65504.0,
        1.0e6,
        f32::INFINITY,
        -1.0,
        -0.0,
        f32::NEG_INFINITY,
        511.5,
        255.75,
        0.1,
        2.0e-8,
        1000.0,
    ];
    // The same shapes at the `half` nearest each, so that the kernel's own conversion is exact.
    let halves: [u16; 24] = [
        0x0000, 0x3c00, 0x3800, 0x3555, 0x3c08, 0x3c18, 0x3c10, 0x3c30, 0x01f7, 0x03ff, 0x0011,
        0x7bf0, 0x7bf8, 0x7bff, 0x7bf7, 0x7c00, 0xbc00, 0x8000, 0xfc00, 0x5ffe, 0x5bfe, 0x2e66,
        0x0001, 0x63d0,
    ];
    let count = channels.len();
    let pixels = |channels: [f32; 24]| {
        f32s((0..count).flat_map(|i| {
            [
                channels[i],
                channels[(i + 5) % count],
                channels[(i + 11) % count],
                1.0,
            ]
        }))
    };
    let mut rows = Vec::new();
    for (entries, pixels) in [
        (&["pp_rg11b10f"], pixels(channels)),
        (&["pp_rg11b10f_half"], pixels(halves.map(half_value))),
        (&["pp_rgb9e5"], pixels(channels)),
        (&["pp_rgb9e5_half"], pixels(halves.map(half_value))),
    ] {
        rows.push(
            Row::new(entries[0], PIXELS, entries, count as u32)
                .buffers([Buffer::of(pixels).at(0, 0), answer(1, count, U32)]),
        );
    }
    // `a b + c` where a fused and an unfused sum differ, for `float`, for `half`, and where they
    // agree.
    let (single, half) = (2.0_f32.powi(-12), 2.0_f32.powi(-6));
    rows.push(
        Row::new("mad", PIXELS, &["pp_mad"], 4).buffers([
            Buffer::of(f32s([
                1.0 + single,
                1.0 + single,
                -(1.0 + 2.0 * single),
                0.0,
                1.0 + half,
                1.0 + half,
                -(1.0 + 2.0 * half),
                0.0,
                3.0,
                5.0,
                -7.0,
                0.0,
                1.0 - half,
                1.0 + half,
                -1.0,
                0.0,
            ]))
            .at(0, 0),
            answer(1, 32, U32),
        ]),
    );
    rows
}

/// Structures and matrices passed by value and returned, in a library built without optimization.
fn by_value() -> Vec<Row> {
    const FIXTURE: &str = "shader_programs/structs_by_value";
    let run = |entries: &'static [&'static str]| {
        Row::new(entries[0], FIXTURE, entries, 8)
            .over([8, 1, 1], [4, 1, 1])
            .buffers([answer(0, 8, F32)])
    };
    // Two of the fixture's `Part`: its place, its count, its three lanes and whether it is kept.
    let parts = [
        [
            0.5_f32.to_bits(),
            2.0_f32.to_bits(),
            11,
            0x0002_0001,
            0x0001_0003,
            0,
        ],
        [4.0_f32.to_bits(), 6.0_f32.to_bits(), 22, 0x0005_0004, 6, 0],
    ];
    let from_memory = Row::new(
        "struct_passed_from_memory",
        FIXTURE,
        &["struct_passed_from_memory"],
        8,
    )
    .over([8, 1, 1], [4, 1, 1])
    .threadgroup_memory(96)
    .buffers([answer(0, 8, F32), Buffer::of(u32s(parts.concat())).at(1, 0)]);
    vec![
        run(&["struct_passed"]),
        run(&["struct_of_structs_passed"]),
        from_memory,
        run(&["struct_chosen_and_passed"]),
        run(&["matrices_listed_and_passed"]),
    ]
}

/// Kernels in the forms earlier and later compilers write: AIR 1.8, 2.1, 2.4 and 2.9, and with
/// full debug info.
fn front_ends() -> Vec<Row> {
    use Image::{Colour, Depth, Square, Written};
    let mut rows = vec![
        // The counter starts past every texel, so that the greatest of it and a texel is its own
        // in whatever order the threads run.
        Row::new("air-1-8", "air_1_8_front_end", &["a18_blit"], 2)
            .threadgroup_memory(16)
            .buffers([
                Buffer::of(u32s([1000])).at(0, 0).compared(U32),
                answer(1, 2, U32),
            ])
            .textures([(0, Colour(0)), (1, Written(0)), (2, Depth)]),
        Row::new(
            "air-2-9-floats",
            "air_2_9_front_end",
            &["a29_split_floats"],
            3,
        )
        .buffers([
            Buffer::of(f32s([
                1.0, -2.0, 3.5, 0.0, 1024.0, 0.375, -1.0e10, 7.0, 255.0, 1.0e-10, 65504.0, -0.5,
            ]))
            .at(0, 0),
            answer(1, 12, F32),
            answer(2, 12, U32),
            answer(3, 12, F32),
        ]),
        Row::new(
            "air-2-9-atomics",
            "air_2_9_front_end",
            &["a29_atomics_and_barrier"],
            1,
        )
        .threadgroup_memory(16)
        .buffers([
            Buffer::of(u32s([40])).at(0, 0).compared(U32),
            answer(1, 1, U32),
        ]),
        Row::new(
            "air-2-9-texels",
            "air_2_9_front_end",
            &["a29_read_texels"],
            2,
        )
        .textures([(0, Colour(1)), (1, Written(0))]),
        Row::new(
            "debug-info",
            "debug_info/debug_locals_g",
            &["dbg_gather"],
            8,
        )
        .buffers([
            Buffer::of(f32s((0..64).map(|k| k as f32))).at(0, 0),
            answer(1, 8, F32),
            given(2, [5]),
        ]),
    ];
    for flip in [None, Some(false), Some(true)] {
        rows.push(
            Row::new(
                format!("air-2-1/{flip:?}"),
                "air_2_1_front_end",
                &["a21_mip"],
                1,
            )
            .over([2, 2, 1], [2, 2, 1])
            .constants(flip.map(|flip| ConstantValue::bool_at(0, flip)))
            .buffers([answer(0, 3, U32)])
            .textures([(0, Square), (1, Written(0))]),
        );
    }
    for mode in [None, Some(3_i32)] {
        rows.push(
            Row::new(
                format!("air-2-4/{mode:?}"),
                "air_2_4_front_end",
                &["a24_bundle_read"],
                2,
            )
            .constants(mode.map(|mode| constant(0, DataType::Int, mode.to_le_bytes())))
            .buffers([
                Buffer::of(f32s((1..9).map(|k| k as f32))).compared(F32),
                Buffer::of(f32s([10.0, 20.0, 30.0, 40.0])),
                Buffer::argument([
                    Word::Texture(Colour(2)),
                    Word::Sampler(State::Clamp),
                    Word::Address(0, 0),
                    Word::Address(1, 0),
                    Word::Plain(2),
                ])
                .at(0, 0),
                answer(1, 8, F32),
            ]),
        );
    }
    rows
}

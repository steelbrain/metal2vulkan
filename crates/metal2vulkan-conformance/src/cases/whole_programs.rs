//! Small programs as people write them, whose control flow, classes and structures no drawing makes.
//!
//! - `programs-that-jump-into-loops`: a `switch` into a loop, past its test and into the loop inside
//!   it, one that takes four steps a round, states, falls and early returns.
//! - `small-programs-of-pointers`: tables, rings, lists, search trees, arenas, unions, a heap, a maze's
//!   shortest way, a number of 160 bits and a sum read from text, each in a thread's own memory, and
//!   structures that lead to one another in the threadgroup's.
//! - `functions-picked-from-a-table`: pointers to functions of the source, in a table a thread keeps,
//!   picked by words.
//! - `classes-and-lambdas`: members through pointers to members, lambdas that keep references and other
//!   lambdas, methods, templates, operators, references a condition picks, and structures by value.
//! - `structures-without-padding`: structures packed to the byte, their numbers at odd places, in
//!   device, threadgroup and thread memory.
//! - `atomics-of-kinds`: atomics of flags, of 64 bits and of floats, in structures and lists, and behind
//!   a pointer a condition picks.
//! - `memory-read-as-other-types`: views of a pointer and a length, and bytes, halves, floats and
//!   structures read through pointers of another type, over each kind of memory.
//! - `volatile-memory`: volatile structures, lists, pointers and bytes.
//! - `pointers-of-any-memory`: generic pointers chosen, listed, walked and handed to methods.
//! - `the-compiler-s-own-integers`: counts, turns, overflows and choices under the compiler's names.
//! - `a-kernel-beside-one-of-128-bits`: a library in which another kernel counts the zeros of 128 bits,
//!   of which Metal makes no pipeline.
//! - `integers-held-by-their-bounds`: products by a large constant, its own, a table's or a turn's,
//!   whose bits wrap, shifted, masked, compared and held to a least or a most, and numbers of 16 and 8
//!   bits shifted right with their sign: what a driver's compiler drops where it takes the largest such
//!   number too low.
//! - `structures-by-value`: lists, matrices, pointers and 40 numbers that functions take and hand back.
//! - `memory-every-thread-sees`: coherent device memory, read by one thread as another wrote it.
//!
//! Each program runs twice: as Metal's compiler optimized it, and as it did not; those of coherent
//! memory once, as Metal's compiler makes no pipeline of them without optimization, and the kernel
//! beside one of 128 bits once.
//!
//! # Why this family is safe
//!
//! One threadgroup of 32 threads a row. Every loop's bound is in the source, every index is masked, a
//! thread writes its own elements alone, and no pointer leaves the memory it was made of.

use crate::degradation::Degradation;
use crate::replay::notice_allowance;
use crate::shader_programs::{answer, given, Row, ShaderPrograms};
use crate::transcript::Element::U32;

const THREADS: u32 = 32;

/// Every case of the family.
pub fn all() -> [ShaderPrograms; 14] {
    let case = |name, rows| ShaderPrograms {
        name,
        rows,
        allowances: Vec::new,
    };
    [
        case("programs-that-jump-into-loops", || {
            each(
                [
                    "shader_programs/programs_that_jump",
                    "shader_programs/programs_that_jump_o0",
                ],
                &[
                    &["pj_into_a_loop"],
                    &["pj_into_two_loops"],
                    &["pj_out_of_loops"],
                    &["pj_switch_into_a_loop"],
                    &["pj_states"],
                    &["pj_falls"],
                    &["pj_leaves"],
                    &["pj_asked_in_turn"],
                    &["pj_two_counts"],
                ],
            )
        }),
        ShaderPrograms {
            // The ring's length is the distance of two pointers.
            allowances: || vec![notice_allowance(Degradation::ThreadPointerBits.code())],
            ..case("small-programs-of-pointers", || {
                let rows = each(
                    SMALL,
                    &[
                        &["sp_table"],
                        &["sp_ring"],
                        &["sp_list"],
                        &["sp_tree"],
                        &["sp_arena"],
                        &["sp_eithers"],
                        &["sp_maze"],
                        &["sp_heap"],
                        &["sp_digits"],
                        &["sp_text"],
                    ],
                );
                // A node a thread: a pointer and a number.
                let hops = each(SMALL, &[&["sp_hops"]]).into_iter();
                rows.into_iter()
                    .chain(hops.map(|row| row.threadgroup_memory(16 * THREADS)))
                    .collect()
            })
        },
        case("functions-picked-from-a-table", || {
            each(SMALL, &[&["sp_steps"]])
        }),
        case("classes-and-lambdas", || {
            each(
                [
                    "shader_programs/classes_and_lambdas",
                    "shader_programs/classes_and_lambdas_o0",
                ],
                &[
                    &["cl_members"],
                    &["cl_captures"],
                    &["cl_methods"],
                    &["cl_templates"],
                    &["cl_operators"],
                    &["cl_references"],
                    &["cl_handed_back"],
                    &["cl_tables"],
                ],
            )
        }),
        case("structures-without-padding", || {
            let fixtures = [
                "shader_programs/packed_structures",
                "shader_programs/packed_structures_o0",
            ];
            let bytes = || answer(2, 10 * THREADS as usize, U32);
            let own = each(fixtures, &[&["pk_device"], &["pk_thread"], &["pk_lists"]]);
            let shared = each(fixtures, &[&["pk_threadgroup"]]).into_iter();
            // A structure of 38 bytes a thread.
            let shared =
                shared.map(|row| row.threadgroup_memory((38 * THREADS).next_multiple_of(16)));
            (own.into_iter().chain(shared))
                .map(|row| row.buffers([bytes()]))
                .collect()
        }),
        case("atomics-of-kinds", || {
            let fixtures = [
                "shader_programs/atomics_of_kinds",
                "shader_programs/atomics_of_kinds_o0",
            ];
            let entries: [&'static [&'static str]; 5] = [
                &["ak_flags"],
                &["ak_structures"],
                &["ak_wide"],
                &["ak_floats"],
                &["ak_wanted"],
            ];
            // 32 bytes a thread of each memory at most.
            let rows = each(fixtures, &entries).into_iter();
            rows.map(|row| {
                let device_alone = ["ak_wide", "ak_floats"].map(|name| row.name.starts_with(name));
                let row = row.buffers([answer(2, 8 * THREADS as usize, U32)]);
                match device_alone.contains(&true) {
                    true => row,
                    false => row.threadgroup_memory(32 * THREADS),
                }
            })
            .collect()
        }),
        case("memory-read-as-other-types", || {
            let fixtures = [
                "shader_programs/memory_read_as",
                "shader_programs/memory_read_as_o0",
            ];
            let mut rows = each(fixtures, &[&["ra_device"], &["ra_thread"]]);
            let constant = each(fixtures, &[&["ra_constant"]]).into_iter();
            rows.extend(constant.map(|row| row.buffers([given(2, (64..128).map(word))])));
            let shared = each(fixtures, &[&["ra_threadgroup"]]).into_iter();
            rows.extend(shared.map(|row| row.threadgroup_memory(8 * THREADS)));
            rows
        }),
        case("volatile-memory", || {
            let fixtures = [
                "shader_programs/volatile_memory",
                "shader_programs/volatile_memory_o0",
            ];
            let mut rows = each(fixtures, &[&["vm_structure"], &["vm_pointers"]]);
            let lists = each(fixtures, &[&["vm_lists"]]).into_iter();
            rows.extend(lists.map(|row| row.threadgroup_memory(16 * THREADS)));
            rows
        }),
        case("pointers-of-any-memory", || {
            let fixtures = [
                "shader_programs/generic_walks",
                "shader_programs/generic_walks_o0",
            ];
            let own = each(fixtures, &[&["gw_walks"], &["gw_writes"]]);
            let methods = each(fixtures, &[&["gw_methods"]]).into_iter();
            let methods = methods.map(|row| row.buffers([answer(2, THREADS as usize, U32)]));
            (own.into_iter().chain(methods))
                .map(|row| row.threadgroup_memory(16 * THREADS))
                .collect()
        }),
        case("the-compiler-s-own-integers", || {
            each(
                [
                    "shader_programs/compiler_integers",
                    "shader_programs/compiler_integers_o0",
                ],
                &[
                    &["ci_counts"],
                    &["ci_reversed"],
                    &["ci_turned"],
                    &["ci_overflows"],
                    &["ci_lanes"],
                ],
            )
        }),
        case("a-kernel-beside-one-of-128-bits", || {
            each(["shader_programs/beside_wide_counts"], &[&["bw_words"]])
        }),
        case("integers-held-by-their-bounds", || {
            each(
                [
                    "shader_programs/integer_bounds",
                    "shader_programs/integer_bounds_o0",
                ],
                &[
                    &["ib_golden"],
                    &["ib_golden_even"],
                    &["ib_prime"],
                    &["ib_congruent"],
                    &["ib_mixed"],
                    &["ib_rounds"],
                    &["ib_carried"],
                    &["ib_table"],
                    &["ib_twice"],
                    &["ib_long"],
                    &["ib_lanes"],
                    &["ib_short_products"],
                    &["ib_shorts"],
                    &["ib_chars"],
                    &["ib_short_lanes"],
                ],
            )
        }),
        case("structures-by-value", || {
            each(
                [
                    "shader_programs/structures_by_value",
                    "shader_programs/structures_by_value_o0",
                ],
                &[
                    &["bv_lists"],
                    &["bv_matrices"],
                    &["bv_pointers"],
                    &["bv_deep"],
                    &["bv_forty"],
                ],
            )
        }),
        case("memory-every-thread-sees", || {
            let rows = each(
                ["shader_programs/coherent_memory"],
                &[&["ch_words"], &["ch_structures"]],
            )
            .into_iter();
            let bytes = || answer(2, 16 * THREADS as usize, U32);
            rows.map(|row| row.buffers([bytes()])).collect()
        }),
    ]
}

const SMALL: [&str; 2] = [
    "shader_programs/small_programs",
    "shader_programs/small_programs_o0",
];

/// A row for each of `entries` in each of `fixtures`, the first built with optimization and a second
/// without.
fn each<const N: usize>(
    fixtures: [&'static str; N],
    entries: &[&'static [&'static str]],
) -> Vec<Row> {
    let mut rows = Vec::new();
    for (fixture, optimized) in fixtures.into_iter().zip(["", " without optimization"]) {
        rows.extend(entries.iter().map(|entry| {
            Row::new(format!("{}{optimized}", entry[0]), fixture, entry, THREADS).buffers([
                answer(0, 4 * THREADS as usize, U32),
                given(1, (0..64).map(word)),
            ])
        }));
    }
    rows
}

/// Word `at` of the input, whose low bits are as mixed as its high ones.
fn word(at: u32) -> u32 {
    let word = at.wrapping_mul(0x9e37_79b9).wrapping_add(0x0123_4567);
    let word = (word ^ word >> 15).wrapping_mul(0x85eb_ca6b);
    word ^ word >> 13
}

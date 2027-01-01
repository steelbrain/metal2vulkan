//! Program-scope constants Metal makes no function with, structs of pointers of any address space
//! that a function returns or a word chooses, and generic pointers made integers.
//!
//! - `constants-metal-makes-no-function-with`: whether a kernel is made that reads a constant
//!   worked out from function constants: a struct copied whole from another, one of two by a
//!   constant, a table with one element a library function works out, a sine, a table a loop fills,
//!   and reads that take more than one member at once. Metal refuses each, "cannot have global
//!   constructors", so there is nothing here to build. A kernel that reads none of them is made,
//!   and one whose constant calls a routine on the way not taken.
//! - `constants-converted-from-other-types`: floats made integers and halves, integers made floats,
//!   within what the type holds and past it, and a comparison of two values below the normal ones.
//! - `constants-of-sums-written-out`: sums that stop at the type's end, differences that stop at 0,
//!   turned words and absolute values, each written out in plain arithmetic, of numbers and of
//!   vectors: Metal's compiler makes one operation of each, and a kernel that reads them.
//! - `constants-divided-by-zero`: quotients and remainders of vectors by a function constant that is
//!   0, or that divides the least number by -1: a kernel that reads them only where the constant is
//!   not 0, and one that reads the lanes other numbers divide. MSL states no fault for such a lane and
//!   an unspecified value, so no row reads one.
//! - `addresses-of-constants`: pointers to a program's constants kept in structs, passed between
//!   threads, compared with null and with a buffer's, the distance of two, and in a library built
//!   without optimization how far one lies past the start. Not one that another constant holds,
//!   which an Apple M3 Max compares and measures by another number than its address.
//! - `buffers-compared-and-never-read`: a buffer that a kernel only compares, against a pointer that
//!   may be it, a table of the program, null, another such buffer, or one that memory holds.
//! - `halves-of-a-constant-s-lanes`: such a constant's 32-bit lanes read as 16 and 8 bits.
//! - `constants-worked-out-beside-one-another`: of one library, a table that a function clears whole
//!   or starts from a list, and writes at an index worked out from a function constant, and beside
//!   them an array of vectors, a sum by a loop, an element of a table, the address of another, and a
//!   vector chosen lane by lane.
//! - `constants-of-a-library-without-optimization`: vectors, a table and a structure of a library
//!   built with `-O0`, whose one listed initializer calls a function for each constant.
//! - `constants-of-steps-without-optimization`: whether a kernel of such a library is made that reads a
//!   constant a loop, a branch or a switch works out of a function constant: a number, a table and a
//!   vector; and the numbers' words.
//! - `constants-that-point-at-constants`: a table of tables, structures that hold a table and its
//!   length, those inside another structure, a list of four nodes, and addresses held as integers;
//!   none names itself.
//! - `structs-of-pointers-returned-or-chosen`: an empty or a filled struct, returned, and one of an
//!   array of three, by a word.
//! - `generic-pointers-made-integers`: how far apart two generic pointers that a thread keeps in an
//!   array are, and which comes first, each two into one buffer or one threadgroup's memory.
//! - `threadgroup-pointers-that-may-be-null`: a search that finds nothing, one of several arrays or
//!   none, a list through threadgroup memory, an optional argument, and structs of two such pointers,
//!   each compared with null and with another, optimized and not. None is read where it is null.
//! - `places-of-one-table-compared`: a pointer that marks a place in a program's table, or in
//!   memory its threads share, moved by loops and branches and only compared, optimized and not.
//! - `structs-of-many-numbers-returned`: a struct of more than 256 numbers that a function returns by
//!   value: read, one of two chosen, and passed on and returned with places replaced, optimized and
//!   not.
//!
//! # Why this family is safe
//!
//! The kernels of `constants-metal-makes-no-function-with` are never run. The others are dispatches of
//! eight threads, without a loop and each read and write inside its buffer, but for the sums over the
//! constants, which take five rounds at most and one list's four nodes, and the kernels of
//! `structs-of-many-numbers-returned`, which go over a struct's 40 members twice at most.

use crate::case::{Abort, Handle};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::DataType;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("constants-metal-makes-no-function-with", constants),
        Scene::new("constants-converted-from-other-types", converted),
        Scene::new("constants-of-sums-written-out", summed),
        Scene::new("constants-divided-by-zero", divided),
        Scene::new("addresses-of-constants", addresses),
        Scene::new("buffers-compared-and-never-read", compared),
        Scene::new("halves-of-a-constant-s-lanes", halves),
        Scene::new("constants-worked-out-beside-one-another", beside),
        Scene::new("constants-of-a-library-without-optimization", unoptimized),
        Scene::new("constants-of-steps-without-optimization", stepped),
        Scene::new("constants-that-point-at-constants", pointing),
        Scene::new("structs-of-pointers-returned-or-chosen", structs),
        Scene::new("generic-pointers-made-integers", integers)
            .announcing(&[Degradation::ThreadPointerBits]),
        Scene::new("threadgroup-pointers-that-may-be-null", nulls)
            .announcing(&[Degradation::ThreadPointerBits]),
        Scene::new("places-of-one-table-compared", places),
        Scene::new("structs-of-many-numbers-returned", returned).costing(65),
    ]
}

const CONSTANTS: &str = "shader_programs/refused_constants";
/// The fixture's constants, by its kernels' names, and the kernel that reads none.
const READ: [&str; 12] = [
    "copied",
    "chosen",
    "one_worked_out",
    "sine",
    "by_a_loop",
    "two_words",
    "four_bytes",
    "a_half_and_a_short",
    "bytes_of_a_word",
    "by_a_way",
    "twice",
    "none",
];
const THREADS: u32 = 8;

/// The words that the threads of `pipeline`, `each` a thread, write into slot 0, with `buffers` from
/// slot 1 on.
fn words(
    b: &mut Bench<'_>,
    (pipeline, each): (Handle, u32),
    buffers: &[Handle],
    element: Element,
) -> Result<(), Abort> {
    words_beside(b, (pipeline, each), buffers, &[], element)
}

/// [`words`], after `given`'s steps.
fn words_beside(
    b: &mut Bench<'_>,
    (pipeline, each): (Handle, u32),
    buffers: &[Handle],
    given: &[ComputeStep],
    element: Element,
) -> Result<(), Abort> {
    let length = (4 * each * THREADS) as usize;
    let out = b.zeroed(length)?;
    let mut steps = vec![ComputeStep::Pipeline(pipeline)];
    steps.extend(given.iter().cloned());
    for (index, &buffer) in (0..).zip(std::iter::once(&out).chain(buffers)) {
        steps.push(ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        });
    }
    steps.push(ComputeStep::DispatchThreads {
        grid: [THREADS, 1, 1],
        threads: [THREADS, 1, 1],
    });
    b.compute(&steps)?;
    let read = b.read(out, length)?;
    b.shows("told", read, element, each.max(2));
    Ok(())
}

/// The kernels of `threadgroup_nulls`, and the bytes the encoder gives each `[[threadgroup(n)]]`
/// argument.
const NULLS: [(&str, &[u32]); 16] = [
    ("found", &[32]),
    ("found_own", &[]),
    ("arrays", &[16, 16]),
    ("held", &[16]),
    ("passed", &[16]),
    ("halved", &[32]),
    ("best", &[32]),
    ("list", &[]),
    ("list_given", &[80]),
    ("list_head", &[]),
    ("returned", &[16]),
    ("emptied", &[16]),
    ("never", &[16]),
    ("whole", &[]),
    ("counted", &[16]),
    ("rounds", &[16]),
];

fn nulls(b: &mut Bench<'_>) {
    for (library, fixture) in [
        ("optimized", "shader_programs/threadgroup_nulls"),
        (
            "unoptimized",
            "shader_programs/threadgroup_nulls_unoptimized",
        ),
    ] {
        for (entry, lengths) in NULLS {
            b.row(&format!("{library}-{entry}"), |b| {
                let word = b.words(&[3])?;
                let pipeline = b.kernel(fixture, &format!("tn_{entry}"))?;
                let given = (0..).zip(lengths);
                let given = given
                    .map(|(index, &length)| ComputeStep::ThreadgroupMemory { length, index })
                    .collect::<Vec<_>>();
                words_beside(b, (pipeline, 1), &[word], &given, Element::U32)
            });
        }
    }
}

fn places(b: &mut Bench<'_>) {
    for (library, fixture) in [
        ("optimized", "shader_programs/places_marked"),
        ("unoptimized", "shader_programs/places_marked_unoptimized"),
    ] {
        for entry in ["moved", "branched", "found", "shared"] {
            b.row(&format!("{library}-{entry}"), |b| {
                let word = b.words(&[1])?;
                let pipeline = b.kernel(fixture, &format!("pm_{entry}"))?;
                words(b, (pipeline, 2), &[word], Element::U32)
            });
        }
    }
}

fn returned(b: &mut Bench<'_>) {
    // Without optimization `rs_copied` holds four such structs in memory, and is past the size this
    // project's runtime makes a stage of without a cache directory. `rs_looped` has no row: Metal on
    // an Apple M3 Max answers other words than its source's, and others again without optimization.
    let optimized: &[&str] = &["picked", "copied", "changed"];
    for (library, fixture, entries) in [
        ("optimized", "shader_programs/returned_structs", optimized),
        (
            "unoptimized",
            "shader_programs/returned_structs_unoptimized",
            &["picked", "changed"],
        ),
    ] {
        for entry in entries {
            b.row(&format!("{library}-{entry}"), |b| {
                // Two structs of 1,232 bytes.
                let given: Vec<u32> = (0..616u32).map(|i| i.wrapping_mul(0x9E37_79B1)).collect();
                let given = b.words(&given)?;
                let pipeline = b.kernel(fixture, &format!("rs_{entry}"))?;
                words(b, (pipeline, 1), &[given], Element::U32)
            });
        }
    }
}

/// The function constants of `values`, from index 0 on.
fn from_zero(values: Vec<(DataType, Vec<u8>)>) -> Vec<ConstantValue> {
    (0..)
        .zip(values)
        .map(|(index, (data_type, bytes))| ConstantValue {
            at: ConstantAt::Index(index),
            data_type,
            bytes,
        })
        .collect()
}

fn constants(b: &mut Bench<'_>) {
    for (name, x) in [("made", 3.0f32), ("made-below-a-quarter", 0.125)] {
        let constants = from_zero(vec![
            (DataType::Float, x.to_le_bytes().to_vec()),
            (DataType::UInt, 4u32.to_le_bytes().to_vec()),
            (DataType::Bool, vec![1]),
        ]);
        b.row(name, |b| {
            for name in READ {
                b.shows_whether_made(name, |b| {
                    b.kernel_with(CONSTANTS, &format!("rc_{name}"), &constants)
                })?;
            }
            Ok(())
        });
    }
}

/// Values the integers hold: past that, and for no number at all, Metal's lanes of one vector differ
/// from the scalar.
fn converted(b: &mut Bench<'_>) {
    for (name, x, n) in [
        ("in-range", 2.75f32, 16_777_217u32),
        ("a-half", 0.5, 5),
        ("a-tie", 100.75, 2049),
    ] {
        let constants = from_zero(vec![
            (DataType::Float, x.to_le_bytes().to_vec()),
            (DataType::UInt, n.to_le_bytes().to_vec()),
        ]);
        b.row(name, |b| {
            let pipeline =
                b.kernel_with("shader_programs/converted_constants", "cv_read", &constants)?;
            words(b, (pipeline, 3), &[], Element::U32)
        });
    }
}

fn summed(b: &mut Bench<'_>) {
    for (name, x, y, z) in [
        ("within", 1_000u32, 77u32, -5i32),
        ("past-the-end", 4_000_000_000, 400_000_000, 1 << 30),
        ("at-0", 0, u32::MAX, 0),
        ("at-the-end", u32::MAX, 0, i32::MAX),
    ] {
        let constants = from_zero(vec![
            (DataType::UInt, x.to_le_bytes().to_vec()),
            (DataType::UInt, y.to_le_bytes().to_vec()),
            (DataType::Int, z.to_le_bytes().to_vec()),
        ]);
        b.row(name, |b| {
            let pipeline =
                b.kernel_with("shader_programs/sums_in_constants", "sc_read", &constants)?;
            words(b, (pipeline, 2), &[], Element::U32)
        });
    }
}

fn addresses(b: &mut Bench<'_>) {
    const KEPT: (&str, &str) = ("shader_programs/constant_addresses", "ca");
    const MEASURED: (&str, &str) = ("shader_programs/constants_measured", "cm");
    let rows = ["kept", "passed", "either", "found", "span"].map(|entry| (KEPT, entry));
    let measured = ["bytes", "start"].map(|entry| (MEASURED, entry));
    for ((library, prefix), entry) in rows.into_iter().chain(measured) {
        for word in [2u32, 0x65] {
            b.row(&format!("{entry}/{word}"), |b| {
                let own = b.floats(&[0.5, 100.0, 3.0, 200.0, 0.0, 16.0, 64.0, 128.0])?;
                let word = b.words(&[word & if entry == "passed" { 3 } else { !0 }])?;
                let pipeline = b.kernel(library, &format!("{prefix}_{entry}"))?;
                words(b, (pipeline, 1), &[own, word], Element::F32)
            });
        }
    }
}

fn divided(b: &mut Bench<'_>) {
    for (name, entry, a, n) in [
        ("guarded/by-three", "dc_guarded", 1000, 3),
        ("guarded/by-zero", "dc_guarded", 1000, 0),
        ("other-lanes/by-three", "dc_lanes", 1000, 3),
        ("other-lanes/by-zero", "dc_lanes", 1000, 0),
        (
            "other-lanes/the-least-by-minus-one",
            "dc_lanes",
            i32::MIN,
            -1,
        ),
    ] {
        let of = |n: i32| (DataType::Int, n.to_le_bytes().to_vec());
        let constants = from_zero(vec![of(a), of(n)]);
        b.row(name, |b| {
            let fixture = "shader_programs/divided_constants";
            let pipeline = b.kernel_with(fixture, entry, &constants)?;
            words(b, (pipeline, 2), &[], Element::U32)
        });
    }
}

fn compared(b: &mut Bench<'_>) {
    for entry in ["table", "null", "two", "held", "walk"] {
        b.row(entry, |b| {
            let never_read = b.words(&[1, 2, 3, 4])?;
            // Another such buffer to `bc_two`, and to the others two null pointers.
            let other = b.words(&[0; 4])?;
            let pipeline = b.kernel("shader_programs/buffers_compared", &format!("bc_{entry}"))?;
            let bound = [never_read, other];
            let bound = &bound[..if matches!(entry, "table" | "null") {
                1
            } else {
                2
            }];
            words(b, (pipeline, 1), bound, Element::U32)
        });
    }
}

/// `entry` of `fixture`, whose function constant 0 is each of three words, each row named `name`.
fn by_a_word(b: &mut Bench<'_>, name: &str, fixture: &'static str, entry: &str) {
    for n in [4u32, 0x4200_3c00, 0x8421_0f35] {
        b.row(&format!("{name}/{n:08x}"), |b| {
            let constants = from_zero(vec![(DataType::UInt, n.to_le_bytes().to_vec())]);
            let pipeline = b.kernel_with(fixture, entry, &constants)?;
            words(b, (pipeline, 1), &[], Element::U32)
        });
    }
}

fn halves(b: &mut Bench<'_>) {
    by_a_word(b, "halves", "shader_programs/split_lanes", "sl_split");
}

fn beside(b: &mut Bench<'_>) {
    let fixture = "shader_programs/filled_table";
    by_a_word(b, "a-table", fixture, "ft_table");
    by_a_word(b, "a-list", fixture, "ft_list");
    by_a_word(b, "pairs", fixture, "ft_pairs");
    by_a_word(b, "the-rest", fixture, "ft_beside");
}

fn unoptimized(b: &mut Bench<'_>) {
    for given in [3u32, 100] {
        b.row(&format!("given-{given}"), |b| {
            let constants = from_zero(vec![(DataType::UInt, given.to_le_bytes().to_vec())]);
            let fixture = "shader_programs/unoptimized_constants";
            let pipeline = b.kernel_with(fixture, "uc_reads", &constants)?;
            words(b, (pipeline, 1), &[], Element::U32)
        });
    }
}

/// The kernels of `constants_by_steps`, by the constant each reads, and the one that reads none.
const STEPPED: [&str; 7] = [
    "counted", "stepped", "branched", "switched", "none", "table", "vector",
];
/// How many of them, from the first, read a number or none.
const NUMBERS: usize = 5;

fn stepped(b: &mut Bench<'_>) {
    let fixture = "shader_programs/constants_by_steps";
    for given in [3i32, 0] {
        b.row(&format!("given-{given}"), |b| {
            let constants = from_zero(vec![(DataType::Int, given.to_le_bytes().to_vec())]);
            for name in STEPPED {
                b.shows_whether_made(name, |b| {
                    b.kernel_with(fixture, &format!("by_{name}"), &constants)
                })?;
            }
            Ok(())
        });
        for name in &STEPPED[..NUMBERS] {
            b.row(&format!("{name}-of-{given}"), |b| {
                let constants = from_zero(vec![(DataType::Int, given.to_le_bytes().to_vec())]);
                let pipeline = b.kernel_with(fixture, &format!("by_{name}"), &constants)?;
                words(b, (pipeline, 1), &[], Element::I32)
            });
        }
    }
}

fn pointing(b: &mut Bench<'_>) {
    for entry in ["tables", "entries", "halves", "pairs", "list", "places"] {
        b.row(entry, |b| {
            let which = b.words(&[0, 1, 2, 1, 1, 0, 2, 0])?;
            let pipeline =
                b.kernel("shader_programs/pointing_constants", &format!("pc_{entry}"))?;
            words(b, (pipeline, 1), &[which], Element::F32)
        });
    }
}

fn structs(b: &mut Bench<'_>) {
    for (name, entry) in [("returned", "cs_returned"), ("chosen", "cs_chosen")] {
        b.row(name, |b| {
            let from: Vec<f32> = (0..16).map(|at| at as f32 + 0.5).collect();
            let from = b.floats(&from)?;
            let mut buffers = vec![from];
            if name == "chosen" {
                buffers.push(b.words(&[0, 1, 2, 4, 3, 8, 5, 1])?);
            }
            let pipeline = b.kernel("shader_programs/chosen_slots", entry)?;
            words(b, (pipeline, 1), &buffers, Element::F32)
        });
    }
}

fn integers(b: &mut Bench<'_>) {
    b.row("apart", |b| {
        let from = b.words(&[11, 13, 17, 19, 23, 29, 31, 37])?;
        // The overwriting pointer, the two read, of one memory whichever that is, and the element.
        let which = [
            [0, 0, 0, 3],
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [1, 1, 0, 3],
            [0, 0, 0, 0],
            [0, 1, 1, 2],
            [1, 0, 0, 2],
            [1, 0, 1, 0],
        ];
        let which = b.words(&which.concat())?;
        let pipeline = b.kernel("shader_programs/generic_words", "gw_apart")?;
        words(b, (pipeline, 4), &[from, which], Element::U32)
    });
}

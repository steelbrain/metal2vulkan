//! Kernels drawn by lot whose threads work together (`scripts/drawn-programs/threads_together.py`,
//! `simd_flow.py`).
//!
//! - `threads-together-by-lot`: sixteen kernels. The threads of a group share arrays of numbers, of
//!   packed vectors and of structures, one element a thread, in threadgroup memory or in device
//!   memory, so that bytes of one word are different threads'; and atomics, and a list with its count.
//!   Between two barriers a thread writes elements of its own or reads any that nobody writes, copies
//!   whole ones, passes numbers round the group, joins numbers by atomics and by compare and exchange,
//!   and appends to the list, alone or for its SIMD group. The last groups of most grids are smaller.
//! - `threads-together-by-lot-without-optimization`: the same of a library built without
//!   optimization.
//! - `simd-groups-part-and-meet`: twenty-four kernels whose threads part at branches, switches, loops
//!   that end for some threads first, breaks and continues, one in another and in functions, and work
//!   with those of their SIMD group and quad that came the same way: sums, minima, bits, running sums,
//!   votes, ballots, broadcasts and shuffles between them, and again behind the place they meet at.
//! - `simd-groups-part-and-meet-without-optimization`: the same of a library built without
//!   optimization.
//!
//! What the order of threads or a SIMD group's width decides is joined by an operation that no order
//! changes, so every word has one answer, which the script works out too.
//!
//! # Why this family is safe
//!
//! No wrong word makes a loop endless or an index leave its array: every loop has a bound fixed in the
//! text, which the script holds each module to, a compare and exchange that failed 65,536 times gives up
//! and says so in the thread's last word, and a place in the list is held inside it. Every other index
//! is taken modulo the group's threads, and a barrier stands where every thread of a group reaches it.

use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::replay::notice_allowance;
use crate::shader_programs::{answer, given, reconvergence_notice, Buffer, Row, ShaderPrograms};
use crate::transcript::Element::U32;

/// Every case of the family.
pub fn all() -> Vec<ShaderPrograms> {
    vec![
        ShaderPrograms {
            name: "threads-together-by-lot",
            rows: || rows("shader_programs/threads_together"),
            allowances: reconvergence_notice,
        },
        ShaderPrograms {
            name: "threads-together-by-lot-without-optimization",
            rows: || rows("shader_programs/threads_together_o0"),
            allowances: reconvergence_notice,
        },
        ShaderPrograms {
            name: "simd-groups-part-and-meet",
            rows: || parted("shader_programs/simd_flow", 11),
            allowances: noticed,
        },
        ShaderPrograms {
            name: "simd-groups-part-and-meet-without-optimization",
            rows: || parted("shader_programs/simd_flow_o0", 4),
            allowances: noticed,
        },
    ]
}

/// The notice of a sum whose order is the device's; these are of small whole numbers, exact in any.
/// And that of a short arm Metal was not measured to run for all threads of its branch, nor not to:
/// two of the optimized kernels hold one and three of the others, and their words are compared all the
/// same.
/// And, on a device without maximal reconvergence, that of threads that meet again.
fn noticed() -> Vec<Allowance> {
    let mut noticed = reconvergence_notice();
    noticed.extend([
        notice_allowance(Degradation::ReductionOrder.code()),
        notice_allowance(Degradation::UnmeasuredGroupSpeculation.code()),
    ]);
    noticed
}

/// The kernels, each with its grid, its threadgroup and the bytes of the memory the encoder gives it.
type Together = (&'static [&'static str; 1], [u32; 2], [u32; 2], u32);

const TOGETHER: [Together; 16] = [
    (&["together_0"], [40, 1], [16, 1], 2048),
    (&["together_1"], [40, 1], [16, 1], 64),
    (&["together_2"], [32, 1], [16, 1], 0),
    (&["together_3"], [40, 1], [16, 1], 384),
    (&["together_4"], [24, 1], [12, 1], 144),
    (&["together_5"], [40, 1], [16, 1], 0),
    (&["together_6"], [9, 4], [4, 4], 0),
    (&["together_7"], [21, 1], [7, 1], 32),
    (&["together_8"], [40, 1], [16, 1], 0),
    (&["together_9"], [40, 1], [16, 1], 128),
    (&["together_10"], [64, 1], [32, 1], 1280),
    (&["together_11"], [21, 1], [7, 1], 0),
    (&["together_12"], [8, 8], [4, 4], 128),
    (&["together_13"], [40, 1], [16, 1], 16),
    (&["together_14"], [8, 8], [4, 4], 0),
    (&["together_15"], [32, 1], [16, 1], 32),
];

/// The words the kernels read through buffer 1.
const GIVEN: [u32; 8] = [7, 1, 0x10, 3, 0x8000_0001, 12, 0xFFFF, 5];
/// The words a thread writes, and the device memory of a grid's groups, four at most.
const WORDS: u32 = 8;
const ROOM: usize = 4 * 16384;

fn rows(fixture: &'static str) -> Vec<Row> {
    let row = |(entries, grid, group, memory): &Together| {
        let threads = grid[0] * grid[1];
        let row = Row::new(entries[0], fixture, *entries, threads)
            .over([grid[0], grid[1], 1], [group[0], group[1], 1])
            .buffers([
                answer(0, (threads * WORDS) as usize, U32),
                given(1, GIVEN),
                Buffer::of(vec![0; ROOM]).at(2, 0).scratch(),
            ]);
        match memory {
            0 => row,
            memory => row.threadgroup_memory(*memory),
        }
    };
    TOGETHER.iter().map(row).collect()
}

/// The kernels whose SIMD groups part and meet, and the threads and the threadgroup of each by turns:
/// whole SIMD groups, and a last one cut short.
const PARTED: [&[&str; 1]; 24] = [
    &["parts_0"],
    &["parts_1"],
    &["parts_2"],
    &["parts_3"],
    &["parts_4"],
    &["parts_5"],
    &["parts_6"],
    &["parts_7"],
    &["parts_8"],
    &["parts_9"],
    &["parts_10"],
    &["parts_11"],
    &["parts_12"],
    &["parts_13"],
    &["parts_14"],
    &["parts_15"],
    &["parts_16"],
    &["parts_17"],
    &["parts_18"],
    &["parts_19"],
    &["parts_20"],
    &["parts_21"],
    &["parts_22"],
    &["parts_23"],
];
const SHAPES: [(u32, u32); 6] = [(64, 32), (128, 64), (96, 64), (80, 40), (64, 64), (70, 48)];
/// The lanes of a SIMD group, and the words each thread writes at its lane's place.
const LANES: u32 = 32;
const KEPT: u32 = 4;

fn parted(fixture: &'static str, cost: u32) -> Vec<Row> {
    let row = |(entries, (threads, group)): (&&'static [&'static str; 1], &(u32, u32))| {
        let lanes = threads.div_ceil(*group) * group.div_ceil(LANES) * LANES;
        Row::new(entries[0], fixture, *entries, *threads)
            .over([*threads, 1, 1], [*group, 1, 1])
            .buffers([answer(0, (lanes * KEPT) as usize, U32), given(1, GIVEN)])
            .costing(cost)
    };
    (PARTED.iter().zip(SHAPES.iter().cycle()))
        .map(row)
        .collect()
}

//! Kernels drawn by lot whose threads work together (`scripts/drawn-programs/threads_together.py`).
//!
//! - `threads-together-by-lot`: sixteen kernels. The threads of a group share arrays of numbers, of
//!   packed vectors and of structures, one element a thread, in threadgroup memory or in device
//!   memory, so that bytes of one word are different threads'; and atomics, and a list with its count.
//!   Between two barriers a thread writes elements of its own or reads any that nobody writes, copies
//!   whole ones, passes numbers round the group, joins numbers by atomics and by compare and exchange,
//!   and appends to the list, alone or for its SIMD group. The last groups of most grids are smaller.
//! - `threads-together-by-lot-without-optimization`: the same of a library built without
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
    ]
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

//! What a kernel does with the cells of its explicit imageblock.
//!
//! - `lanes-of-packed-vectors-in-an-imageblock`: every thread writes lanes the run picks of packed
//!   vectors of 8- and 16-bit numbers in its cell of an imageblock, and behind a barrier reads its
//!   neighbour's.
//! - `cells-beside-a-null-threadgroup-pointer`: every thread writes its cell and reads its
//!   neighbour's in a kernel that also has a pointer into threadgroup memory the run may leave null;
//!   from the compiler with its optimizations and without.
//! - `pointers-to-cells-of-an-imageblock`: pointers to two cells and to members of them compared,
//!   and a cell or null the run chooses; in the same two forms.
//!
//! # Why this family is safe
//!
//! One threadgroup of 8 by 8 or 16 by 8 threads, whose imageblock has a cell for each. Every lane
//! is taken modulo the vector's length, every cell named lies in the imageblock, nothing is read or
//! written through null, each thread writes its own word of the threadgroup's memory alone, and
//! each word a thread writes and each value it reads lies in its buffer.

use crate::compute_pass::ComputeStep;
use crate::scene::{Bench, Scene};
use crate::transcript::Element;

/// Every case of the family.
pub fn all() -> [Scene; 3] {
    [
        Scene::new("lanes-of-packed-vectors-in-an-imageblock", lanes),
        // Row: none, core Metal
        Scene::new("cells-beside-a-null-threadgroup-pointer", beside_null),
        // Row: none, core Metal
        Scene::new("pointers-to-cells-of-an-imageblock", pointers),
    ]
}

const SIDE: u32 = 8;
const THREADS: u32 = SIDE * SIDE;
/// The words each thread writes.
const WORDS: u32 = 6;

fn lanes(b: &mut Bench<'_>) {
    b.row("neighbours", |b| {
        let length = (THREADS * WORDS * 4) as usize;
        let out = b.zeroed(length)?;
        // Three more than the threads: each reads the three behind its own too.
        let values: Vec<u32> = (0..THREADS + 3).map(|n| n * 7 % 31).collect();
        let values = b.words(&values)?;
        let pipeline = b.kernel("shader_programs/imageblock_lanes", "il_neighbours")?;
        let buffer = |buffer, index| ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        };
        b.compute(&[
            ComputeStep::Pipeline(pipeline),
            buffer(out, 0),
            buffer(values, 1),
            ComputeStep::ImageblockSize {
                width: SIDE,
                height: SIDE,
            },
            ComputeStep::DispatchThreads {
                grid: [SIDE, SIDE, 1],
                threads: [SIDE, SIDE, 1],
            },
        ])?;
        let words = b.read(out, length)?;
        b.shows("words", words, Element::U32, WORDS);
        Ok(())
    });
}

fn beside_null(b: &mut Bench<'_>) {
    for (fixture, form) in [
        ("shader_programs/imageblock_beside_null", ""),
        (
            "shader_programs/imageblock_beside_null_o0",
            "-without-optimization",
        ),
    ] {
        // Every word of the threadgroup's memory is written and read: 256 bytes of it, 512, and
        // 512 of the kernel's own.
        for (entry, row, width, passed) in [
            ("ib_beside_null", "neighbours", SIDE, true),
            ("ib_beside_null", "neighbours-of-512-bytes", 2 * SIDE, true),
            (
                "ib_beside_null_own",
                "neighbours-of-its-own",
                2 * SIDE,
                false,
            ),
        ] {
            b.row(&format!("{row}{form}"), |b| {
                let threads = width * SIDE;
                let length = (threads * 4 * 4) as usize;
                let out = b.zeroed(length)?;
                // Odd where the thread has a pointer, and the thread's own index in some.
                let picks: Vec<u32> = (0..threads).map(|n| (n * 5 + 4) % 16).collect();
                let picks = b.words(&picks)?;
                let pipeline = b.kernel(fixture, entry)?;
                let buffer = |buffer, index| ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index,
                };
                let mut steps = vec![
                    ComputeStep::Pipeline(pipeline),
                    buffer(out, 0),
                    buffer(picks, 1),
                    ComputeStep::ImageblockSize {
                        width,
                        height: SIDE,
                    },
                ];
                if passed {
                    steps.push(ComputeStep::ThreadgroupMemory {
                        length: 4 * threads,
                        index: 0,
                    });
                }
                steps.push(ComputeStep::DispatchThreads {
                    grid: [width, SIDE, 1],
                    threads: [width, SIDE, 1],
                });
                b.compute(&steps)?;
                let words = b.read(out, length)?;
                b.shows("words", words, Element::U32, 4);
                Ok(())
            });
        }
    }
}

fn pointers(b: &mut Bench<'_>) {
    for (fixture, form) in [
        ("shader_programs/imageblock_pointers", ""),
        (
            "shader_programs/imageblock_pointers_o0",
            "-without-optimization",
        ),
    ] {
        for (entry, name) in [("ip_compared", "compared"), ("ip_chosen", "chosen-or-null")] {
            b.row(&format!("{name}{form}"), |b| {
                let length = (THREADS * 4 * 4) as usize;
                let out = b.zeroed(length)?;
                let picks: Vec<u32> = (0..THREADS).map(|n| (n * 5 + 4) % 16).collect();
                let picks = b.words(&picks)?;
                let pipeline = b.kernel(fixture, entry)?;
                let buffer = |buffer, index| ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index,
                };
                b.compute(&[
                    ComputeStep::Pipeline(pipeline),
                    buffer(out, 0),
                    buffer(picks, 1),
                    ComputeStep::ImageblockSize {
                        width: SIDE,
                        height: SIDE,
                    },
                    ComputeStep::DispatchThreads {
                        grid: [SIDE, SIDE, 1],
                        threads: [SIDE, SIDE, 1],
                    },
                ])?;
                let words = b.read(out, length)?;
                b.shows("words", words, Element::U32, 4);
                Ok(())
            });
        }
    }
}

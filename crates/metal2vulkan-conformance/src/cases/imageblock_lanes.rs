//! `lanes-of-packed-vectors-in-an-imageblock`: every thread writes lanes the run picks of packed
//! vectors of 8- and 16-bit numbers in its cell of an imageblock, and behind a barrier reads its
//! neighbour's.
//!
//! # Why this family is safe
//!
//! One threadgroup of 8 by 8 threads, whose imageblock has a cell for each. Every lane is taken
//! modulo the vector's length, and each word a thread writes and each value it reads lies in its
//! buffer.

use crate::compute_pass::ComputeStep;
use crate::scene::{Bench, Scene};
use crate::transcript::Element;

/// Every case of the family.
pub fn all() -> [Scene; 1] {
    [Scene::new(
        "lanes-of-packed-vectors-in-an-imageblock",
        lanes,
    )]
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

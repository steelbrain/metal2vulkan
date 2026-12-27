//! Copies and fills of a kilobyte and more in one step, inside a loop.
//!
//! - `copies-and-fills-of-a-kilobyte-in-loops`: a struct of 256, 257 or 1000 words copied three times
//!   by each thread, each time from another place: from a buffer to a buffer, a buffer or constant
//!   memory to a variable, a variable to a buffer, a buffer to threadgroup memory and back; and a
//!   variable and a buffer's struct made zero in each round before a word of it is written. In a
//!   library built with optimization and in one without.
//!
//! # Why this family is safe
//!
//! Each row is one dispatch of eight threads, each a threadgroup of its own. A thread copies three
//! structs of 4,000 bytes at most and sums their words, each inside the one buffer they lie in, and
//! writes only its own.

use crate::case::Abort;
use crate::compute_pass::ComputeStep;
use crate::scene::{Bench, Scene};
use crate::transcript::Element;

/// The threads of a dispatch.
const THREADS: u32 = 8;

/// The words each thread tells, one a round of its loop.
const ROUNDS: u32 = 3;

/// What each kernel copies or fills.
const KERNELS: [&str; 7] = [
    "moved", "held", "given", "kept", "shared", "made", "cleared",
];

/// The words of a struct.
const WORDS: [u32; 3] = [256, 257, 1000];

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new(
        "copies-and-fills-of-a-kilobyte-in-loops",
        copies,
    )]
}

fn copies(b: &mut Bench<'_>) {
    for (library, fixture) in [
        ("optimized", "shader_programs/long_copies_in_loops"),
        (
            "unoptimized",
            "shader_programs/long_copies_in_loops_unoptimized",
        ),
    ] {
        for kernel in KERNELS {
            for words in WORDS {
                b.row(&format!("{library}-{kernel}-{words}"), |b| {
                    row(b, fixture, &format!("lc_{kernel}_{words}"), words)
                });
            }
        }
    }
}

/// One dispatch of `entry`, whose structs are of `words` words: two that are read, and three of each
/// thread's.
fn row(b: &mut Bench<'_>, fixture: &'static str, entry: &str, words: u32) -> Result<(), Abort> {
    let given: Vec<u32> = (0..words * (2 + ROUNDS * THREADS))
        .map(|i| i.wrapping_mul(0x9E37_79B1))
        .collect();
    let length = (4 * ROUNDS * THREADS) as usize;
    let (out, given) = (b.zeroed(length)?, b.words(&given)?);
    let pipeline = b.kernel(fixture, entry)?;
    let mut steps = vec![ComputeStep::Pipeline(pipeline)];
    for (index, buffer) in [(0, out), (1, given)] {
        steps.push(ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        });
    }
    steps.push(ComputeStep::DispatchThreads {
        grid: [THREADS, 1, 1],
        threads: [1, 1, 1],
    });
    b.compute(&steps)?;
    let read = b.read(out, length)?;
    b.shows("told", read, Element::U32, ROUNDS);
    Ok(())
}

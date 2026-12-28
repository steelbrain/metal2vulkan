//! What the threads of a threadgroup longer than 64 along one axis see of it.
//!
//! `long-threadgroups`: `dispatchThreads:` of grids whose threadgroups are up to 600 threads long
//! along x, along y and along z, of whole threadgroups and of a smaller last one. Each thread leaves
//! its place, its threadgroup and that threadgroup's threads, and the place the thread of the index
//! before its own left in threadgroup memory; a kernel that asks nothing of its threadgroup leaves
//! its place in the grid; and each threadgroup's simdgroups add up its threads and their indices.
//!
//! Vulkan promises a workgroup 64 threads along z, so the runtime runs a deeper threadgroup in a
//! shape of its own, which a program must not see.
//!
//! # Why this family is safe
//!
//! Each command is one dispatch of at most 900 threads and no loop, over buffers that hold every
//! word it writes.

use crate::case::Abort;
use crate::degradation::Degradation;
use crate::render::{Dispatch, RenderWork};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("long-threadgroups", threadgroups)
        .announcing(&[Degradation::DeviceReconvergence])]
}

const FIXTURE: &str = "engine/long_threadgroups";

/// A grid's threads, and a threadgroup's.
const GRIDS: [([u32; 3], [u32; 3]); 7] = [
    ([1, 1, 192], [1, 1, 96]),
    ([1, 1, 150], [1, 1, 96]),
    ([3, 2, 130], [3, 1, 65]),
    ([2, 3, 100], [2, 2, 80]),
    ([1, 700, 1], [1, 500, 1]),
    ([2, 1, 300], [1, 1, 256]),
    ([900, 1, 1], [600, 1, 1]),
];

fn threadgroups(b: &mut Bench<'_>) {
    for (grid, threads) in GRIDS {
        let [x, y, z] = grid;
        let [w, h, d] = threads;
        b.row(&format!("{x}x{y}x{z}-by-{w}x{h}x{d}"), |b| {
            let held = grid.iter().product();
            let groups = [0, 1, 2].map(|axis: usize| grid[axis].div_ceil(threads[axis]));
            run(b, "lgt_places", (grid, threads), held, 4)?;
            run(b, "lgt_grid", (grid, threads), held, 1)?;
            run(
                b,
                "lgt_simdgroups",
                (grid, threads),
                groups.iter().product(),
                4,
            )
        });
    }
}

/// One dispatch of `entry`, and the `rows` rows of `across` words it writes.
fn run(
    b: &mut Bench<'_>,
    entry: &str,
    (grid, threads): ([u32; 3], [u32; 3]),
    rows: u32,
    across: u32,
) -> Result<(), Abort> {
    let length = (rows * across * 4) as usize;
    let into = b.zeroed(length)?;
    let pipeline = b.kernel(FIXTURE, entry)?;
    b.render(&[RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: vec![(into, 0)],
        textures: Vec::new(),
        grid,
        threads,
    })])?;
    let words = b.read(into, length)?;
    b.shows(entry, words, Element::U32, across);
    Ok(())
}

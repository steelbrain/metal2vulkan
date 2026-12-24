//! What a dispatch's threads see of their grid, and in which order the dispatches of one encoder
//! run.
//!
//! | case | what it holds |
//! |---|---|
//! | [`RAGGED_GRIDS`] | `dispatchThreads:` over grids that are not whole threadgroups, one of them smaller than a threadgroup: each thread's positions, sizes and index, and how many threads of its threadgroup met it at a barrier |
//! | [`LONG_GRIDS`] | 70,000 threadgroups along each axis, and as `dispatchThreads:` of one thread a threadgroup: every threadgroup runs once, at its own position |
//! | [`EMPTY_GRIDS`] | a grid with an axis of 0, direct and indirect: nothing runs, and the dispatch after it does |
//! | [`GRID_JUST_WRITTEN`] | an indirect dispatch whose counts the dispatch before it wrote, in a serial encoder, four times over |
//! | [`GRID_BEHIND_A_BARRIER`] | the same in a concurrent encoder, where `memoryBarrierWithScope:` stands between them and a direct dispatch comes first after it |
//! | [`READ_THROUGH_AN_ADDRESS`] | a serial encoder's dispatch that reads a buffer through an argument buffer's pointer, before the next dispatch writes that buffer |
//! | [`OVERLAPPING_BUFFERS`] | two buffers of a tracked placement heap that share half their bytes, written and read in turn in a serial encoder |
//! | [`BUFFERS_OVER_ONE_RANGE`] | two buffers made over one range of the program's own pages (`newBufferWithBytesNoCopy:`), written through each and read through the other in a serial encoder |
//! | [`LONG_INLINE_BYTES`] | `setBytes:length:atIndex:` of 16 KiB, past the 4 KB it is documented for, twice |
//!
//! Each order row repeats its pair of dispatches, so a side that ran two of them at once has several
//! chances to show it, and every word a pair leaves is told apart from the one before.
//!
//! What the order rows cannot show: with the runtime's ordering of the pair taken out, an AMD Radeon
//! RX 550 still answers Metal's words in [`GRID_JUST_WRITTEN`], [`READ_THROUGH_AN_ADDRESS`] and
//! [`OVERLAPPING_BUFFERS`], and only [`GRID_BEHIND_A_BARRIER`] differs. A card that agrees with
//! Metal in those three may so be running its dispatches in turn by itself.
//!
//! # Safety
//!
//! Every threadgroup holds at most 64 threads, every kernel's loop is bounded by a constant, and
//! the longest grid is 70,000 threads of a few instructions. Every read and write lies inside its
//! buffer. The only counts the GPU writes are the four small grids
//! [`GRID_JUST_WRITTEN`]'s kernel raises by 1.

use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::compute_pass::{
    ComputePass, ComputeStep, Dispatching, PassResource, SCOPE_BUFFERS, USAGE_READ,
};
use crate::fixture::Fixture;
use crate::heap_query::{HeapBufferSpec, HeapSpec};
use crate::host_pages::{HostBufferSpec, PAGE_MULTIPLE};
use crate::recording::ShaderRef;
use crate::texture_query::Storage;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use crate::values::HazardTrackingMode;

/// The fixture every row runs.
const FIXTURE: &str = "compute_orders";

/// The words of a buffer an order row copies, and the threads of the dispatch that copies them.
const COPIED: u32 = 64;

/// The bytes of [`COPIED`] words.
const COPIED_BYTES: u64 = COPIED as u64 * 4;

/// How often an order row repeats its pair of dispatches.
const ROUNDS: u32 = 8;

/// Where an indirect grid's counts lie in their buffer.
const GRID_AT: u64 = 16;

/// The counts the grid starts at, and what each round raises them by.
const FIRST_GRID: [u32; 3] = [1, 1, 1];
const RAISED_BY: [u32; 3] = [1, 2, 0];

/// The rounds an indirect grid is raised and dispatched.
const GRID_ROUNDS: u32 = 4;

/// The threadgroups along the long axis of [`LONG_GRIDS`].
const LONG: u32 = 70_000;

/// The words `group_census` writes: two for each of 32 stretches of 4,096 threadgroups.
const CENSUS_WORDS: u32 = 64;

/// The threads of [`LONG_INLINE_BYTES`]'s dispatches, each of which folds 256 words.
const FOLDS: u32 = 16;

/// The ragged grids: a grid's threads, and a threadgroup's.
const GRIDS: [([u32; 3], [u32; 3]); 4] = [
    ([37, 1, 1], [16, 1, 1]),
    ([10, 7, 1], [4, 4, 1]),
    ([5, 3, 3], [2, 2, 2]),
    ([5, 3, 1], [8, 4, 1]),
];

/// The bytes `grid_words` writes for a thread.
const GRID_ROW: u32 = 32;

/// A buffer a row makes.
enum Buffer {
    /// `newBufferWithBytes:length:options:`.
    Bytes(Vec<u8>),
    /// A buffer of a placement heap at an offset, nothing written yet.
    Placed { offset: u64, length: u64 },
    /// `newBufferWithBytesNoCopy:length:options:deallocator:` over 16 KiB of the side's own pages.
    Pages,
    /// The same over the pages of the row's buffer of this number.
    SamePages(usize),
    /// The argument buffer of `copy_held`, whose pointer names the row's buffer of this number.
    Pointer(usize),
}

/// A site a row reads back: its name, the buffer, the offset and the length.
struct Read {
    site: String,
    buffer: usize,
    offset: u64,
    length: u64,
}

impl Read {
    fn new(site: impl Into<String>, buffer: usize, offset: u64, length: u64) -> Self {
        Self {
            site: site.into(),
            buffer,
            offset,
            length,
        }
    }
}

/// What a row's pass is built from: the pipeline of an entry point, and the buffers.
struct Made {
    pipelines: Vec<Handle>,
    buffers: Vec<Handle>,
}

impl Made {
    /// The handles a pass is built from where only its words are read.
    fn unmade(row: &Row) -> Self {
        Self {
            pipelines: vec![Handle(0); row.entries.len()],
            buffers: vec![Handle(0); (row.buffers)().len()],
        }
    }

    /// `setComputePipelineState:` of the row's entry `at`.
    fn pipeline(&self, at: usize) -> ComputeStep {
        ComputeStep::Pipeline(self.pipelines[at])
    }

    /// `setBuffer:offset:atIndex:` of the row's buffer `at`.
    fn buffer(&self, at: usize, offset: u64, index: u32) -> ComputeStep {
        ComputeStep::Buffer {
            buffer: self.buffers[at],
            offset,
            index,
        }
    }
}

/// `setBytes:length:atIndex:` of `words`.
fn bytes(words: &[u32], index: u32) -> ComputeStep {
    ComputeStep::Bytes {
        bytes: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        index,
    }
}

/// A dispatch of `threads` threads, one threadgroup along x for each 32.
fn threads(threads: u32) -> ComputeStep {
    ComputeStep::DispatchThreads {
        grid: [threads, 1, 1],
        threads: [32, 1, 1],
    }
}

/// A buffer of `length` zero bytes.
fn zeroed(length: u64) -> Buffer {
    Buffer::Bytes(vec![0; length as usize])
}

/// `count` words, no two alike.
fn words(count: u32) -> Vec<u32> {
    (0..count)
        .map(|at| at.wrapping_mul(2_654_435_761))
        .collect()
}

/// [`words`] as a buffer.
fn filled(count: u32) -> Buffer {
    Buffer::Bytes(words(count).iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// One case.
struct Row {
    name: &'static str,
    /// The kernels, in the order [`Made::pipeline`] numbers them.
    entries: &'static [&'static str],
    buffers: fn() -> Vec<Buffer>,
    pass: fn(&Made) -> (Dispatching, Vec<ComputeStep>),
    reads: fn() -> Vec<Read>,
}

/// The offset of a ragged grid's rows in the output buffer.
fn grid_offset(at: usize) -> u64 {
    GRIDS[..at].iter().map(|(grid, _)| grid_bytes(*grid)).sum()
}

/// The bytes a grid's rows take.
fn grid_bytes(grid: [u32; 3]) -> u64 {
    u64::from(grid.iter().product::<u32>() * GRID_ROW)
}

/// Grids that are not whole threadgroups.
pub const RAGGED_GRIDS: &str = "compute-ragged-grids";

static RAGGED: Row = Row {
    name: RAGGED_GRIDS,
    entries: &["grid_words"],
    buffers: || vec![zeroed(grid_offset(GRIDS.len()))],
    pass: |made| {
        let mut steps = vec![
            made.pipeline(0),
            ComputeStep::ThreadgroupMemory {
                length: 256,
                index: 0,
            },
        ];
        for (at, (grid, threads)) in GRIDS.into_iter().enumerate() {
            steps.push(made.buffer(0, grid_offset(at), 0));
            steps.push(ComputeStep::DispatchThreads { grid, threads });
        }
        (Dispatching::Serial, steps)
    },
    reads: || {
        let sites = GRIDS.iter().enumerate().map(|(at, (grid, threads))| {
            let [x, y, z] = grid;
            let [w, h, d] = threads;
            let site = format!("{x}x{y}x{z}-by-{w}x{h}x{d}");
            Read::new(site, 0, grid_offset(at), grid_bytes(*grid))
        });
        sites.collect()
    },
};

/// More threadgroups along an axis than 16 bits count.
pub const LONG_GRIDS: &str = "compute-long-grids";

static LONG_ROW: Row = Row {
    name: LONG_GRIDS,
    entries: &["group_census"],
    buffers: || vec![zeroed(4 * CENSUS_BYTES)],
    pass: |made| {
        let mut steps = vec![made.pipeline(0)];
        for axis in 0..3 {
            let mut groups = [1; 3];
            groups[axis] = LONG;
            steps.push(made.buffer(0, axis as u64 * CENSUS_BYTES, 0));
            steps.push(bytes(&[axis as u32], 1));
            steps.push(ComputeStep::DispatchThreadgroups {
                groups,
                threads: [1, 1, 1],
            });
        }
        steps.push(made.buffer(0, 3 * CENSUS_BYTES, 0));
        steps.push(bytes(&[0], 1));
        steps.push(ComputeStep::DispatchThreads {
            grid: [LONG, 1, 1],
            threads: [1, 1, 1],
        });
        (Dispatching::Serial, steps)
    },
    reads: || {
        let sites = ["along x", "along y", "along z", "threads along x"];
        let read = |(at, site): (u64, &str)| Read::new(site, 0, at * CENSUS_BYTES, CENSUS_BYTES);
        (0..).zip(sites).map(read).collect()
    },
};

/// The bytes a census takes.
const CENSUS_BYTES: u64 = CENSUS_WORDS as u64 * 4;

/// Grids with an axis of no threadgroups.
pub const EMPTY_GRIDS: &str = "compute-empty-grids";

/// The empty grids the row dispatches, directly and from the buffer.
const EMPTY: [[u32; 3]; 3] = [[0, 2, 2], [3, 0, 1], [2, 2, 0]];

/// The words the row's threads are counted in: one a dispatch.
const EMPTY_COUNTS: u64 = 3 * EMPTY.len() as u64 + 1;

static EMPTY_ROW: Row = Row {
    name: EMPTY_GRIDS,
    entries: &["count_threads"],
    buffers: || {
        let grids = EMPTY.iter().flatten().flat_map(|count| count.to_le_bytes());
        vec![zeroed(EMPTY_COUNTS * 4), Buffer::Bytes(grids.collect())]
    },
    pass: |made| {
        let mut steps = vec![made.pipeline(0)];
        let mut count = 0;
        let mut counted = |dispatch: ComputeStep| {
            steps.push(made.buffer(0, count * 4, 0));
            steps.push(dispatch);
            count += 1;
        };
        for (at, grid) in (0u64..).zip(EMPTY) {
            counted(ComputeStep::DispatchThreadgroups {
                groups: grid,
                threads: [2, 1, 1],
            });
            counted(ComputeStep::DispatchThreads {
                grid,
                threads: [2, 1, 1],
            });
            counted(ComputeStep::DispatchThreadgroupsIndirect {
                buffer: made.buffers[1],
                offset: at * 12,
                threads: [2, 1, 1],
            });
        }
        counted(ComputeStep::DispatchThreadgroups {
            groups: [3, 1, 1],
            threads: [2, 1, 1],
        });
        (Dispatching::Serial, steps)
    },
    reads: || vec![Read::new("threads that ran", 0, 0, EMPTY_COUNTS * 4)],
};

/// The bytes of an indirect grid's buffer: the counts at [`GRID_AT`], zeros before them.
fn grid_buffer() -> Buffer {
    let mut bytes = vec![0; GRID_AT as usize];
    bytes.extend(FIRST_GRID.iter().flat_map(|count| count.to_le_bytes()));
    Buffer::Bytes(bytes)
}

/// The steps that raise the row's grid, buffer 0, and leave `count_threads` set.
fn raise_the_grid(made: &Made) -> [ComputeStep; 4] {
    [
        made.pipeline(0),
        made.buffer(0, GRID_AT, 0),
        bytes(&[RAISED_BY[0], RAISED_BY[1], RAISED_BY[2], 0], 1),
        ComputeStep::DispatchThreadgroups {
            groups: [1, 1, 1],
            threads: [1, 1, 1],
        },
    ]
}

/// The steps that count the threads of the row's grid into word `count` of buffer 1.
fn count_the_grid(made: &Made, count: u32) -> [ComputeStep; 3] {
    [
        made.pipeline(1),
        made.buffer(1, u64::from(count) * 4, 0),
        ComputeStep::DispatchThreadgroupsIndirect {
            buffer: made.buffers[0],
            offset: GRID_AT,
            threads: [2, 1, 1],
        },
    ]
}

/// An indirect dispatch behind the dispatch that wrote its counts, in a serial encoder.
pub const GRID_JUST_WRITTEN: &str = "compute-indirect-grid-just-written";

static JUST_WRITTEN: Row = Row {
    name: GRID_JUST_WRITTEN,
    entries: &["raise_grid", "count_threads"],
    buffers: || vec![grid_buffer(), zeroed(u64::from(GRID_ROUNDS) * 4)],
    pass: |made| {
        let mut steps = Vec::new();
        for round in 0..GRID_ROUNDS {
            steps.extend(raise_the_grid(made));
            steps.extend(count_the_grid(made, round));
        }
        (Dispatching::Serial, steps)
    },
    reads: || {
        vec![Read::new(
            "threads that ran",
            1,
            0,
            u64::from(GRID_ROUNDS) * 4,
        )]
    },
};

/// The same behind a barrier of a concurrent encoder, a direct dispatch first after it.
pub const GRID_BEHIND_A_BARRIER: &str = "compute-indirect-grid-behind-a-barrier";

static BEHIND_A_BARRIER: Row = Row {
    name: GRID_BEHIND_A_BARRIER,
    entries: &["raise_grid", "count_threads"],
    buffers: || vec![grid_buffer(), zeroed(u64::from(GRID_ROUNDS) * 8)],
    pass: |made| {
        let barrier = ComputeStep::BarrierScope {
            scope: SCOPE_BUFFERS,
        };
        let mut steps = Vec::new();
        for round in 0..GRID_ROUNDS {
            steps.extend(raise_the_grid(made));
            steps.push(barrier.clone());
            steps.push(made.pipeline(1));
            steps.push(made.buffer(1, u64::from(round) * 8, 0));
            steps.push(ComputeStep::DispatchThreadgroups {
                groups: [1, 1, 1],
                threads: [3, 1, 1],
            });
            steps.extend(count_the_grid(made, 2 * round + 1));
            steps.push(barrier.clone());
        }
        (Dispatching::Concurrent, steps)
    },
    reads: || {
        vec![Read::new(
            "threads that ran",
            1,
            0,
            u64::from(GRID_ROUNDS) * 8,
        )]
    },
};

/// The sites of the copies an order row makes, one a round, out of buffer `buffer`.
fn copies(buffer: usize) -> Vec<Read> {
    (0..ROUNDS)
        .map(|round| {
            Read::new(
                format!("copy {round}"),
                buffer,
                u64::from(round) * COPIED_BYTES,
                COPIED_BYTES,
            )
        })
        .collect()
}

/// A dispatch that reads through an argument buffer's pointer before the next one writes there.
pub const READ_THROUGH_AN_ADDRESS: &str = "compute-read-through-an-address";

static THROUGH_AN_ADDRESS: Row = Row {
    name: READ_THROUGH_AN_ADDRESS,
    entries: &["copy_held", "raise_words"],
    buffers: || {
        vec![
            filled(COPIED),
            Buffer::Pointer(0),
            zeroed(u64::from(ROUNDS) * COPIED_BYTES),
        ]
    },
    pass: |made| {
        let mut steps = vec![ComputeStep::UseResource {
            resource: PassResource::Buffer(made.buffers[0]),
            usage: USAGE_READ,
        }];
        for round in 0..ROUNDS {
            steps.push(made.pipeline(0));
            steps.push(made.buffer(1, 0, 0));
            steps.push(made.buffer(2, u64::from(round) * COPIED_BYTES, 1));
            steps.push(threads(COPIED));
            steps.push(made.pipeline(1));
            steps.push(made.buffer(0, 0, 0));
            steps.push(bytes(&[round + 1], 1));
            steps.push(threads(COPIED));
        }
        (Dispatching::Serial, steps)
    },
    reads: || copies(2),
};

/// Two buffers of one heap that share half their bytes.
pub const OVERLAPPING_BUFFERS: &str = "compute-overlapping-heap-buffers";

/// The pages of [`BUFFERS_OVER_ONE_RANGE`].
const PAGES: HostBufferSpec = HostBufferSpec::writable(PAGE_MULTIPLE, 0xa5);

/// The heap's bytes.
const HEAP_BYTES: u64 = 65_536;

static OVERLAPPING: Row = Row {
    name: OVERLAPPING_BUFFERS,
    entries: &["copy_words", "raise_words"],
    buffers: || {
        vec![
            filled(2 * COPIED),
            Buffer::Placed {
                offset: 0,
                length: 2 * COPIED_BYTES,
            },
            Buffer::Placed {
                offset: COPIED_BYTES,
                length: 2 * COPIED_BYTES,
            },
            zeroed(u64::from(ROUNDS) * COPIED_BYTES),
        ]
    },
    pass: |made| {
        // The first buffer whole, whose second half is the second buffer's first.
        (Dispatching::Serial, in_turn(made, 2 * COPIED, COPIED_BYTES))
    },
    reads: || copies(3),
};

/// The steps that copy buffer 0's first `count` words into buffer 1 and then, each round, raise
/// [`COPIED`] words through one of buffers 1 and 2 and copy them into buffer 3 through the other.
/// The two share those words, which lie at `at` in buffer 1 and at the start of buffer 2.
fn in_turn(made: &Made, count: u32, at: u64) -> Vec<ComputeStep> {
    let mut steps = vec![
        made.pipeline(0),
        made.buffer(0, 0, 0),
        made.buffer(1, 0, 1),
        threads(count),
    ];
    for round in 0..ROUNDS {
        let (raised, read) = match round % 2 {
            0 => ((1, at), (2, 0)),
            _ => ((2, 0), (1, at)),
        };
        steps.push(made.pipeline(1));
        steps.push(made.buffer(raised.0, raised.1, 0));
        steps.push(bytes(&[round + 1], 1));
        steps.push(threads(COPIED));
        steps.push(made.pipeline(0));
        steps.push(made.buffer(read.0, read.1, 0));
        steps.push(made.buffer(3, u64::from(round) * COPIED_BYTES, 1));
        steps.push(threads(COPIED));
    }
    steps
}

/// Two buffers over one range of the program's own pages, which name the same bytes though each is
/// a resource of its own.
pub const BUFFERS_OVER_ONE_RANGE: &str = "compute-buffers-over-one-range";

static OVER_ONE_RANGE: Row = Row {
    name: BUFFERS_OVER_ONE_RANGE,
    entries: &["copy_words", "raise_words"],
    buffers: || {
        vec![
            filled(COPIED),
            Buffer::Pages,
            Buffer::SamePages(1),
            zeroed(u64::from(ROUNDS) * COPIED_BYTES),
        ]
    },
    pass: |made| (Dispatching::Serial, in_turn(made, COPIED, 0)),
    reads: || copies(3),
};

/// `setBytes:length:atIndex:` of 16 KiB, past the 4 KB it is documented for. An Apple M3 Max takes
/// 16,384 bytes and ends the process at 32,768 (`probes/set_bytes_length.m`).
pub const LONG_INLINE_BYTES: &str = "compute-long-inline-bytes";

static LONG_BYTES: Row = Row {
    name: LONG_INLINE_BYTES,
    entries: &["fold_words"],
    buffers: || vec![zeroed(2 * FOLD_BYTES)],
    pass: |made| {
        let first = words(FOLDS * 256);
        let second: Vec<u32> = first.iter().map(|word| !word).collect();
        let steps = vec![
            made.pipeline(0),
            made.buffer(0, 0, 1),
            bytes(&first, 0),
            threads(FOLDS),
            made.buffer(0, FOLD_BYTES, 1),
            bytes(&second, 0),
            threads(FOLDS),
        ];
        (Dispatching::Serial, steps)
    },
    reads: || {
        vec![
            Read::new("first", 0, 0, FOLD_BYTES),
            Read::new("second", 0, FOLD_BYTES, FOLD_BYTES),
        ]
    },
};

/// The bytes a dispatch of `fold_words` writes.
const FOLD_BYTES: u64 = FOLDS as u64 * 4;

/// Every row, in the order the report lists them.
static ROWS: [&Row; 9] = [
    &RAGGED,
    &LONG_ROW,
    &EMPTY_ROW,
    &JUST_WRITTEN,
    &BEHIND_A_BARRIER,
    &THROUGH_AN_ADDRESS,
    &OVERLAPPING,
    &OVER_ONE_RANGE,
    &LONG_BYTES,
];

/// A case of the family.
pub struct ComputeOrders {
    row: &'static Row,
}

/// Every case of the family.
pub fn all() -> impl Iterator<Item = ComputeOrders> {
    ROWS.into_iter().map(|row| ComputeOrders { row })
}

impl Case for ComputeOrders {
    fn name(&self) -> &'static str {
        self.row.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Fixture::new(FIXTURE).shaders(self.row.entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Fixture::new(FIXTURE).inputs()?;
        for (at, buffer) in (self.row.buffers)().into_iter().enumerate() {
            let words = match buffer {
                Buffer::Bytes(bytes) => bytes,
                Buffer::Placed { offset, length } => [offset, length]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect(),
                Buffer::Pages => PAGES.words(),
                Buffer::Pointer(to) | Buffer::SamePages(to) => (to as u64).to_le_bytes().to_vec(),
            };
            inputs.push(Input::bytes(format!("buffer:{at}"), &words));
        }
        let (dispatching, steps) = (self.row.pass)(&Made::unmade(self.row));
        let pass = ComputePass {
            dispatching,
            steps: &steps,
        };
        inputs.push(Input::bytes("pass", &pass.words()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let row = self.row;
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        let mut held = Made {
            pipelines: Vec::new(),
            buffers: Vec::new(),
        };
        for entry in row.entries {
            let at = format!("pipeline/{entry}");
            let pipeline = made(sites, &at, side.compute_pipeline(library, entry))?;
            held.pipelines.push(pipeline);
        }
        let mut heap = None;
        for (at, buffer) in (row.buffers)().into_iter().enumerate() {
            let site = format!("buffer/{at}");
            let answered = match buffer {
                Buffer::Bytes(bytes) => side.buffer(&bytes),
                Buffer::Placed { offset, length } => {
                    let heap = match heap {
                        Some(heap) => heap,
                        None => {
                            let spec = HeapSpec::placement(HEAP_BYTES, Storage::Shared)
                                .tracked(HazardTrackingMode::Tracked);
                            *heap.insert(made(sites, "heap", side.heap(&spec))?)
                        }
                    };
                    side.heap_buffer(heap, &HeapBufferSpec::at(offset, length))
                }
                Buffer::Pages => side.host_buffer(&PAGES),
                Buffer::SamePages(of) => side.host_buffer_again(held.buffers[of]),
                Buffer::Pointer(to) => side.buffer_of_address(held.buffers[to]),
            };
            held.buffers.push(made(sites, &site, answered)?);
        }
        let (dispatching, steps) = (row.pass)(&held);
        let pass = ComputePass {
            dispatching,
            steps: &steps,
        };
        let outcome = made(sites, "pass", side.compute_pass(&pass))?;
        sites.push(outcome.work("outcome", &steps));
        if let Some((at, failure)) = outcome.first_refusal() {
            return Err(Abort {
                at: format!("outcome/step/{at}/{}", steps[at].call()),
                failure: failure.clone(),
            });
        }
        for read in (row.reads)() {
            let bytes = call(
                sites,
                &format!("read-back/{}", read.site),
                side.read_buffer(held.buffers[read.buffer], read.offset, read.length as usize),
                |_| Value::Absent,
            )?;
            let layout = ByteLayout::buffer(0, read.length, Element::U32);
            sites.push(Node::leaf(read.site, Observed::bytes(bytes, layout)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words Metal's recording of `case` holds at `site`.
    fn recorded(case: &ComputeOrders, site: &str) -> Vec<u32> {
        let recording = crate::recording::read(case.name()).unwrap_or_else(|why| panic!("{why}"));
        let root = &recording.answers[0].outcomes[0].transcript.root;
        let node = (root.child(site)).unwrap_or_else(|| panic!("{}: no {site}", case.name()));
        let Value::Bytes(bytes) = &node.observed.value else {
            panic!("{}: {site} is not bytes", case.name());
        };
        let words = bytes.as_chunks::<4>().0.iter();
        words.map(|word| u32::from_le_bytes(*word)).collect()
    }

    fn packed(axes: [u32; 3]) -> u32 {
        axes[0] | axes[1] << 10 | axes[2] << 20
    }

    /// A ragged grid's words: a threadgroup at the grid's end holds the threads left, and each of
    /// its threads counts the others at the barrier.
    fn grid_words(grid: [u32; 3], threads: [u32; 3]) -> Vec<u32> {
        let mut out = Vec::new();
        for z in 0..grid[2] {
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    let at = [x, y, z];
                    let group = [0, 1, 2].map(|axis: usize| at[axis] / threads[axis]);
                    let place = [0, 1, 2].map(|axis: usize| at[axis] % threads[axis]);
                    let own = [0, 1, 2].map(|axis: usize| {
                        threads[axis].min(grid[axis] - group[axis] * threads[axis])
                    });
                    let groups = [0, 1, 2].map(|axis: usize| grid[axis].div_ceil(threads[axis]));
                    out.extend([
                        packed(group),
                        packed(place),
                        (place[2] * own[1] + place[1]) * own[0] + place[0],
                        packed(own),
                        packed(threads),
                        packed(grid),
                        packed(groups),
                        own.iter().product(),
                    ]);
                }
            }
        }
        out
    }

    /// The words an order row's copies hold: the shared words as round `round` left them.
    fn raised(first: &[u32], rounds: u32) -> Vec<u32> {
        let raise = |at: u32, word: u32| {
            (1..=rounds).fold(word, |word, by| word.wrapping_add(by).wrapping_add(at))
        };
        (0..)
            .zip(first)
            .map(|(at, word)| raise(at, *word))
            .collect()
    }

    /// What Metal answers of a row, worked out from its program.
    fn expected(name: &str) -> Vec<Vec<u32>> {
        match name {
            RAGGED_GRIDS => (GRIDS.iter())
                .map(|(grid, threads)| grid_words(*grid, *threads))
                .collect(),
            LONG_GRIDS => {
                let mut census = vec![0u32; CENSUS_WORDS as usize];
                for at in 0..LONG {
                    let bucket = (at as usize >> 12) * 2;
                    census[bucket] += 1;
                    census[bucket + 1] = census[bucket + 1].wrapping_add(at);
                }
                vec![census; 4]
            }
            EMPTY_GRIDS => {
                let mut counts = vec![0; EMPTY_COUNTS as usize];
                counts[EMPTY_COUNTS as usize - 1] = 6;
                vec![counts]
            }
            GRID_JUST_WRITTEN => vec![(1..=GRID_ROUNDS).map(counted).collect()],
            GRID_BEHIND_A_BARRIER => {
                vec![(1..=GRID_ROUNDS)
                    .flat_map(|round| [3, counted(round)])
                    .collect()]
            }
            READ_THROUGH_AN_ADDRESS => {
                let first = words(COPIED);
                (0..ROUNDS).map(|round| raised(&first, round)).collect()
            }
            OVERLAPPING_BUFFERS => {
                let shared = words(2 * COPIED).split_off(COPIED as usize);
                (1..=ROUNDS).map(|round| raised(&shared, round)).collect()
            }
            BUFFERS_OVER_ONE_RANGE => {
                let shared = words(COPIED);
                (1..=ROUNDS).map(|round| raised(&shared, round)).collect()
            }
            LONG_INLINE_BYTES => {
                let first = words(FOLDS * 256);
                let second: Vec<u32> = first.iter().map(|word| !word).collect();
                vec![folded(&first), folded(&second)]
            }
            _ => panic!("{name}: no such row"),
        }
    }

    /// The threads of the grid after `rounds` raises, in threadgroups of 2.
    fn counted(rounds: u32) -> u32 {
        let count = |axis: usize| FIRST_GRID[axis] + rounds * RAISED_BY[axis];
        2 * count(0) * count(1) * count(2)
    }

    /// Each 256 words folded into one, as `fold_words` folds them.
    fn folded(words: &[u32]) -> Vec<u32> {
        let fold = |sum: u32, word: &u32| sum.wrapping_mul(31).wrapping_add(*word);
        words
            .chunks(256)
            .map(|own| own.iter().fold(0, fold))
            .collect()
    }

    /// Metal's words are the ones each row's program gives.
    #[test]
    fn metals_words_are_the_programs() {
        for case in all() {
            let reads = (case.row.reads)();
            let expected = expected(case.name());
            assert_eq!(reads.len(), expected.len(), "{}", case.name());
            for (read, want) in reads.iter().zip(&expected) {
                let held = recorded(&case, &read.site);
                assert_eq!(&held, want, "{}: {}", case.name(), read.site);
            }
        }
    }

    /// Every read-back lies inside a buffer whose bytes the row states.
    #[test]
    fn every_read_back_lies_inside_its_buffer() {
        for row in ROWS {
            let buffers = (row.buffers)();
            for read in (row.reads)() {
                let Buffer::Bytes(bytes) = &buffers[read.buffer] else {
                    panic!(
                        "{}: {} reads a buffer it does not state",
                        row.name, read.site
                    );
                };
                assert!(
                    read.offset + read.length <= bytes.len() as u64,
                    "{}",
                    row.name
                );
            }
        }
    }

    /// Every threadgroup holds at most 64 threads.
    #[test]
    fn every_threadgroup_is_small() {
        for row in ROWS {
            for step in (row.pass)(&Made::unmade(row)).1 {
                if let ComputeStep::DispatchThreadgroups { threads, .. }
                | ComputeStep::DispatchThreadgroupsIndirect { threads, .. }
                | ComputeStep::DispatchThreads { threads, .. } = step
                {
                    let held: u32 = threads.iter().product();
                    assert!((1..=64).contains(&held), "{}: {threads:?}", row.name);
                }
            }
        }
    }
}

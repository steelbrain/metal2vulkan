//! A kernel's grid positions and sizes read as `ushort`, on a grid of 70,000 threads: what Metal
//! gives a thread whose position, or a grid whose size, does not fit 16 bits.
//!
//! One case over the owned fixture `kernel_ushort_grid`: `ushort_positions` reads
//! `thread_position_in_grid` and `threads_per_grid` as scalars, in threadgroups of 64, and
//! `ushort_groups` reads `threadgroup_position_in_grid` and `threadgroups_per_grid` as vectors, in
//! threadgroups of one thread, so all four pass 65535. MSL lets each of them be a `ushort` and does
//! not say what a position past the type's range reads as. The 64 threads from 65520 on write what
//! they read, 16 of them below 65536.
//!
//! Nothing here can fault a GPU: two compute passes, a buffer each, no texture, no loop, and each
//! thread that writes finds its row by a `uint` position.

use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value};

/// The grid's threads along x.
const THREADS: u32 = 70_000;

/// The threads that write a row.
const ROWS: u32 = 64;

/// The words a row holds: a position and a size.
const WORDS: u32 = 2;

/// The bytes a pass writes.
const OUTPUT_BYTES: usize = (ROWS * WORDS * 4) as usize;

/// A pass: a kernel, its threadgroup's threads along x, and what its two words are.
struct Pass {
    fixture: Fixture,
    threadgroup: u32,
    columns: [&'static str; WORDS as usize],
}

const PASSES: [Pass; 2] = [
    Pass {
        fixture: Fixture {
            name: "kernel_ushort_grid",
            entry: "ushort_positions",
        },
        threadgroup: 64,
        columns: ["thread-position-in-grid", "threads-per-grid"],
    },
    Pass {
        fixture: Fixture {
            name: "kernel_ushort_grid",
            entry: "ushort_groups",
        },
        threadgroup: 1,
        columns: ["threadgroup-position-in-grid", "threadgroups-per-grid"],
    },
];

impl Pass {
    /// The layout word `column` of each row is read under.
    fn layout(column: u32) -> ByteLayout {
        let pitch = WORDS * 4;
        ByteLayout {
            region: Region::Buffer {
                offset: u64::from(column) * 4,
                length: OUTPUT_BYTES as u64,
            },
            element: Element::U32,
            row_offset: column * 4,
            row_elements: 1,
            row_pitch: pitch,
            rows: ROWS,
            image_pitch: pitch * ROWS,
            images: 1,
            // The columns are read apart, so each leaves the other's words outside its elements;
            // the two together cover every byte.
            gaps: Gaps::Ignored,
        }
    }

    /// The node of the pass's `bytes`: one child per word.
    fn output(&self, bytes: &[u8]) -> Node {
        let leaf = |(column, name): (u32, &&'static str)| {
            Node::leaf(*name, Observed::bytes(bytes.to_vec(), Pass::layout(column)))
        };
        let columns = (0..WORDS).zip(&self.columns).map(leaf);
        Node::branch(self.fixture.entry, columns.collect())
    }
}

/// The case.
pub struct UshortGrid;

/// The case of the family.
pub fn case() -> UshortGrid {
    UshortGrid
}

impl Case for UshortGrid {
    fn name(&self) -> &'static str {
        "ushort-grid"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for Pass { fixture, .. } in &PASSES {
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{}{extension}", fixture.name),
                    entry: fixture.entry.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let text = |name: &str, extension| {
            Ok::<_, String>(Input {
                name: name.to_owned(),
                digest: Digest::sha256(PASSES[0].fixture.text(extension)?.as_bytes()),
            })
        };
        let threads: Vec<u8> = PASSES
            .iter()
            .flat_map(|pass| [THREADS, pass.threadgroup])
            .flat_map(u32::to_le_bytes)
            .collect();
        Ok(vec![
            text("air", RUNTIME_TEXT)?,
            text("air-typed", METAL_TEXT)?,
            Input::bytes("threads", &threads),
            // The output buffers start zeroed on both sides, so a word no thread wrote is part of
            // the answer rather than whatever was there.
            Input::bytes("buffer:0", &[0u8; OUTPUT_BYTES]),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = PASSES[0].fixture.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        for pass in &PASSES {
            let entry = pass.fixture.entry;
            let at = |what: &str| format!("{entry}/{what}");
            let pipeline = made(
                sites,
                &at("pipeline"),
                side.compute_pipeline(library, entry),
            )?;
            let output = made(sites, &at("buffer"), side.zeroed_buffer(OUTPUT_BYTES))?;
            let command_buffer = made(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::buffers(&[output]),
                    &[],
                    [THREADS, 1, 1],
                    [pass.threadgroup, 1, 1],
                ),
            )?;
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let bytes = call(
                sites,
                &at("read-back"),
                side.read_buffer(output, 0, OUTPUT_BYTES),
                |_| Value::Absent,
            )?;
            sites.push(pass.output(&bytes));
        }
        Ok(())
    }
}

//! A kernel whose threadgroup words only a simdgroup's lockstep orders.
//!
//! The owned fixture `rtl_lockstep`'s kernel `rtl_lockstep_divergent_loop` runs over one 64-thread
//! threadgroup (two simdgroups) in a loop each thread leaves after its own count, with no barrier
//! inside: thread `t` reads another thread's word of its own simdgroup and writes its own from it.
//! Nothing but the simdgroup running its lanes in lockstep decides what those words come to. The
//! Metal Shading Language calls such accesses a data race, and the runtime gives the threads of a
//! SIMD-group no order between barriers (docs/API.md, accepted differences, "The threads of a
//! SIMD-group run in no order between barriers").
//!
//! The case therefore records no raced word. It records the dispatch's status and the notices, and
//! that the second half of its output buffer, which the kernel does not write, is still the `0xee`
//! the buffer was made with: no order of the threads changes which words a thread writes, so that
//! half compares exactly.
//!
//! Nothing here can fault a GPU: one compute pass, one 64-thread threadgroup, two shared buffers,
//! no texture, and a loop bounded by a buffer word's count.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::transcript::{Digest, Negative, Observed, Sites, Value};

/// The kernel and the fixture it lives in.
const FIXTURE: Fixture = Fixture {
    name: "rtl_lockstep",
    entry: "rtl_lockstep_divergent_loop",
};

/// The threads the one threadgroup holds: two 32-lane simdgroups.
const THREADS: u32 = 64;

/// The words the output buffer holds: the kernel's `out[t]`, then as many it leaves alone.
const WORDS: u32 = 2 * THREADS;

/// The byte the output buffer is made with, so what a kernel leaves alone is a recorded value
/// rather than whatever the allocator left.
const FILL: u8 = 0xee;

/// The input buffer's bytes: each thread's iteration count, 1 to 5.
fn counts() -> Vec<u8> {
    (0..THREADS)
        .flat_map(|t| (1 + (t * 7 + 3) % 5).to_le_bytes())
        .collect()
}

/// The case.
pub struct Lockstep;

impl Case for Lockstep {
    fn name(&self) -> &'static str {
        "simdgroup-lockstep-divergent-loop"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // One declaration, loosening the notices site alone: the kernel holds simdgroup-scoped
        // accesses inside a divergent loop, so on a device whose answer lacks maximal reconvergence
        // (`shaderMaximalReconvergence`, the SIMD groups' query form) the stage carries its static
        // note, `DeviceReconvergence`, which the sides announce as `device-reconvergence`. The
        // device's answer decides it: a device with maximal reconvergence announces nothing, and
        // this declaration then holds nowhere.
        vec![crate::replay::notice_allowance(
            crate::degradation::Degradation::DeviceReconvergence.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{}{extension}", FIXTURE.name),
                entry: FIXTURE.entry.to_owned(),
                source_sha256: crate::sha256_hex(FIXTURE.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(FIXTURE.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(FIXTURE.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("buffer:0", &counts()),
            Input::bytes("buffer:1", &vec![FILL; (WORDS * 4) as usize]),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = FIXTURE.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, FIXTURE.entry),
        )?;
        let input = made(sites, "buffer/0", side.buffer(&counts()))?;
        let made_with = vec![FILL; (WORDS * 4) as usize];
        let output = made(sites, "buffer/1", side.buffer(&made_with))?;
        let command_buffer = made(
            sites,
            "dispatch",
            side.dispatch(
                pipeline,
                &Bindings::buffers(&[input, output]),
                [1, 1, 1],
                [THREADS, 1, 1],
            ),
        )?;
        call(sites, "status", side.wait(command_buffer), Clone::clone)?;
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(output, 0, made_with.len()),
            |_| Value::Absent,
        )?;
        // The kernel leaves the second half of the buffer as it was made, which is a fact about what
        // the dispatch did **not** write and is stated as one.
        let half = (THREADS * 4) as usize;
        let counts_half = if bytes[half..] == made_with[half..] {
            Observed::value(Value::Nothing(Negative::ChangedNothing))
        } else {
            Observed::value(Value::Bool(true))
        };
        sites.leaf("counts-half", counts_half);
        Ok(())
    }
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(Lockstep)]
}

//! A library compiled with full debug info makes a pipeline and computes, as any other does.
//!
//! The owned fixture `debug_info/debug_locals_g` describes its kernel's locals to a debugger with
//! calls to LLVM's debug markers, a local array read at a run-time index among them. The case runs
//! its kernel, `dbg_gather`, over 64 floats: each thread scales eight of them into the array and
//! writes the sum of two entries. No float it reads or writes is inexact, and the kernel's one loop
//! runs eight times.

use crate::case::{call, made, Abort, Bindings, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};

const FIXTURE: Fixture = Fixture {
    name: "debug_info/debug_locals_g",
    entry: "dbg_gather",
};

/// The threads, one threadgroup.
const THREADS: u32 = 8;

/// The entry the kernel's constant picks.
const PICK: u32 = 3;

/// The case.
pub struct DebugInfoLibrary;

/// The floats the kernel reads: 1 to 64.
fn input() -> Vec<u8> {
    (1..=64u8)
        .flat_map(|n| f32::from(n).to_le_bytes())
        .collect()
}

impl Case for DebugInfoLibrary {
    fn name(&self) -> &'static str {
        "debug-info-library"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[FIXTURE.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes("buffer:in", &input()));
        inputs.push(Input::bytes("buffer:pick", &PICK.to_le_bytes()));
        inputs.push(Input::bytes("threads", &THREADS.to_le_bytes()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let pipeline = side.compute_pipeline(library, FIXTURE.entry);
        let pipeline = made(sites, "pipeline", pipeline)?;
        let length = THREADS as usize * 4;
        let from = made(sites, "buffer/in", side.buffer(&input()))?;
        let out = made(sites, "buffer/out", side.zeroed_buffer(length))?;
        let pick = made(sites, "buffer/pick", side.buffer(&PICK.to_le_bytes()))?;
        let grid = [THREADS, 1, 1];
        let bindings = [from, out, pick];
        let dispatched =
            side.dispatch_threads(pipeline, &Bindings::buffers(&bindings), &[], grid, grid);
        let command_buffer = made(sites, "dispatch", dispatched)?;
        call(sites, "status", side.wait(command_buffer), Clone::clone)?;
        let read = side.read_buffer(out, 0, length);
        let bytes = call(sites, "read-back", read, |_| Value::Absent)?;
        let layout = ByteLayout::buffer(0, length as u64, Element::F32);
        sites.push(Node::leaf("sums", Observed::bytes(bytes, layout)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Metal's sums are the kernel's: entry `i` of thread `id`'s array is `in[8 id + i] * (i + 1)`.
    #[test]
    fn metals_sums_are_the_kernels() {
        let recording = crate::recording::read(DebugInfoLibrary.name()).expect("a recording");
        let root = &recording.answers[0].outcomes[0].transcript.root;
        let tap = |id: u32, at: u32| ((id * 8 + at + 1) * (at + 1)) as f32;
        let want: Vec<u8> = (0..THREADS)
            .map(|id| tap(id, (id + PICK) & 7) + tap(id, PICK & 7))
            .flat_map(f32::to_le_bytes)
            .collect();
        let sums = root.child("sums").expect("the sums");
        assert_eq!(sums.observed.value, Value::Bytes(want));
    }
}

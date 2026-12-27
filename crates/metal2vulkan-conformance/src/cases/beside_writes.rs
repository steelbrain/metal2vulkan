//! A host write to a buffer's bytes under a texture's rows that no command names, made while a
//! command buffer that writes other texels of the texture runs ([`crate::beside_writes`]): in Metal
//! the texture is the buffer's memory, so the write stays. Behind a blit into a small region, and
//! behind a render pass whose render target is smaller than the texture.

use crate::beside_writes::{BEFORE, HOST, PITCH, ROWS, SIDE, SIZE, WRITTEN};
use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::event_orders::{LONG_FILLS, LONG_FILL_BYTES, RUNNING_WINDOW};
use crate::recording::ShaderRef;
use crate::transcript::{Node, Observed, Sites};

/// The case's name.
pub const BESIDE_WRITES: &str = "buffer-texture-host-writes-beside-the-gpu-s";

/// [`BESIDE_WRITES`].
pub struct HostWritesBesideTheGpus;

impl Case for HostWritesBesideTheGpus {
    fn name(&self) -> &'static str {
        BESIDE_WRITES
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Ok(Vec::new())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let [width, height] = SIZE;
        let words = [SIDE, width, height, ROWS[0], ROWS[1], LONG_FILLS];
        Ok(vec![
            Input::bytes("bytes", &[BEFORE, WRITTEN, HOST]),
            Input::bytes("shape", &words.map(u32::to_le_bytes).concat()),
            Input::bytes("row-pitch", &PITCH.to_le_bytes()),
            Input::bytes("long-fill-bytes", &LONG_FILL_BYTES.to_le_bytes()),
            Input::bytes(
                "window-millis",
                &(RUNNING_WINDOW.as_millis() as u64).to_le_bytes(),
            ),
        ])
    }

    fn answers_vary(&self) -> bool {
        true
    }

    fn record_runs(&self) -> u32 {
        // Whether the write landed while the command buffer ran is an order: a field that flaps
        // says so.
        5
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match side.host_writes_beside_the_gpus() {
            Ok(seen) => sites.push(seen.node("seen")),
            Err(failure) => sites.push(Node::leaf("seen", Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}

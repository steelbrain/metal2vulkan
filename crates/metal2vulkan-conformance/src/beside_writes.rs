//! What becomes of the host's write to a buffer's bytes while the GPU writes other texels of a
//! texture over the buffer.
//!
//! The texture is the buffer's own memory (`newTextureWithDescriptor:offset:bytesPerRow:`), so a
//! command that writes a region of it writes that region's bytes. The host writes rows of the
//! texture no command names, while the command buffer that writes the region runs. An
//! implementation that keeps such a texture in memory of its own, and copies it back whole, puts
//! those rows back to what they were.
//!
//! One command buffer fills a private buffer of [`LONG_FILL_BYTES`] [`LONG_FILLS`] times, which
//! takes long and loops nowhere, then blits [`SIZE`] texels into one texture and clears the same
//! box of another in a render pass whose render target is that small. A command buffer before it
//! on the queue signals a shared event; [`RUNNING_WINDOW`] behind that signal the host writes
//! [`ROWS`] of each texture's buffer, then reads a second event, which the long command buffer
//! signals behind its last command. Where that one had landed the write raced nothing, and the row
//! says so in place of the bytes.
//!
//! Every byte written, by the host and by the GPU, is of a buffer the probe made. The host waits for
//! the command buffer with [`crate::event_orders::COMPLETION`]'s bound.
//!
//! [`LONG_FILL_BYTES`]: crate::event_orders::LONG_FILL_BYTES
//! [`LONG_FILLS`]: crate::event_orders::LONG_FILLS
//! [`RUNNING_WINDOW`]: crate::event_orders::RUNNING_WINDOW

use crate::event_orders::Status;
use crate::transcript::{ByteLayout, Element, Node, NodeName, Observed, Value};

/// Each texture's width and height, `RGBA8Unorm`: more than one tile of Apple's GPUs a side.
pub const SIDE: u32 = 64;

/// The bytes between its rows: past its own 256, and a multiple of every device's linear texture
/// alignment.
pub const PITCH: u64 = 768;

/// The bytes of a texture's buffer.
pub const BYTES: u64 = PITCH * SIDE as u64;

/// The box the blit and the pass write, from the texture's first texel.
pub const SIZE: [u32; 2] = [8, 4];

/// The rows the host writes whole while the command buffer runs. Neither lies in the box's own tile,
/// which Apple's GPUs clear whole: a write there would race the clear.
pub const ROWS: [u32; 2] = [40, 60];

/// The byte of the whole buffer ahead of the commit, the one the GPU writes, 1 as a normalized
/// channel, and the host's.
pub const BEFORE: u8 = 0x11;
pub const WRITTEN: u8 = 0xFF;
pub const HOST: u8 = 0x77;

/// What each texture's buffer held once the command buffer completed ([`shown`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BesideWrites {
    /// Whether the command buffer had run to its end by the time the host had written.
    pub ended_before_the_write: bool,
    pub status: Status,
    /// The texture the blit wrote.
    pub blit: Vec<u8>,
    /// The texture the pass cleared.
    pub pass: Vec<u8>,
}

/// What the record shows of a buffer's `bytes`, one after another: the box's first and last row of
/// texels, then each row the host wrote and the one behind it, whole.
pub fn shown(bytes: &[u8]) -> Vec<u8> {
    let [width, height] = SIZE;
    let rows = [
        (0, width),
        (height - 1, width),
        (ROWS[0], SIDE),
        (ROWS[0] + 1, SIDE),
        (ROWS[1], SIDE),
        (ROWS[1] + 1, SIDE),
    ];
    (rows.iter())
        .flat_map(|&(row, texels)| {
            let from = (u64::from(row) * PITCH) as usize;
            bytes[from..from + 4 * texels as usize].iter().copied()
        })
        .collect()
}

impl BesideWrites {
    /// The observations as the sites a case emits under one node, so both sides emit one shape.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        let mut node = Node::branch(name, Vec::new())
            .with(Node::leaf(
                "ended-before-the-write",
                Observed::value(Value::Bool(self.ended_before_the_write)),
            ))
            .with(Node::leaf("status", Observed::value(self.status.value())));
        if !self.ended_before_the_write {
            for (name, bytes) in [("blit", &self.blit), ("render-pass", &self.pass)] {
                let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U8);
                node = node.with(Node::leaf(name, Observed::bytes(bytes.clone(), layout)));
            }
        }
        node
    }
}

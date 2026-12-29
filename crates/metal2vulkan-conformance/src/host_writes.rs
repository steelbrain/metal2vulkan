//! What a committed command buffer sees of what the host writes while it waits for a shared event
//! the host then signals: a texture's `replaceRegion:`, an indirect command buffer's commands, and
//! a heap texture the host makes and names in an argument buffer.
//!
//! MTLCommandBuffer.h says of `encodeWaitForEvent:value:` that it "pauses execution of this command
//! buffer until the specified event reaches a given value", so a host write that ends before the
//! host sets `signaledValue` ends before any command behind the wait begins. Each write here is
//! made [`SETTLING`] after the commit, so an implementation that read the host's bytes at the
//! commit, or soon after it, answers those from before.
//!
//! The probe is one [`Side`] call, as every fact is an order between a commit, a host write and a
//! signal. Nothing in it can hang: the host always signals the event, whatever the write answered,
//! and waits for the command buffer with [`crate::event_orders::COMPLETION`]'s bound. The work is
//! one copy of 256 bytes, three draws of a triangle and one dispatch of one thread. A command drawn first
//! behind the commit as another type than a reset one's, triangles, is
//! `indirect-commands-changed-behind-the-commit`'s.
//!
//! [`Side`]: crate::case::Side

use crate::case::Handle;
use crate::event_orders::Status;
use crate::transcript::{ByteLayout, Element, Node, NodeName, Observed};
use std::time::Duration;

/// The pipeline states and the draws' parameters the probe runs, which the case made.
#[derive(Clone, Copy, Debug)]
pub struct States {
    /// A rasterization-disabled render pipeline state for indirect commands, whose vertex `v` of
    /// instance `i` writes `params[0] * (v + 1) + params[1] + 1000 * i` to word `16 * i + v` of
    /// vertex buffer 1, `params` being vertex buffer 0.
    pub draws: Handle,
    /// A compute pipeline state that writes texel (0, 0) of the texture buffer 0 names, as four
    /// floats, to buffer 1.
    pub reads: Handle,
}

/// Each texture's width and height, `RGBA8Unorm`.
pub const SIDE: u32 = 8;

/// The bytes of a texture.
pub const TEXTURE_BYTES: u64 = 4 * (SIDE as u64) * (SIDE as u64);

/// The byte of every texel before the commit, and the byte the host writes behind it: 0 and 1 as
/// a normalized channel, exact on every device.
pub const BEFORE: u8 = 0;
pub const AFTER: u8 = 0xFF;

/// The draws' parameters.
pub const PARAMS: [u32; 2] = [3, 100];

/// The bytes of the draws' output: two instances' 16 words.
pub const DRAWN_BYTES: u64 = 128;

/// The bytes of the dispatch's output, one texel as floats.
pub const READ_BYTES: u64 = 16;

/// How long after the commit the host writes.
pub const SETTLING: Duration = Duration::from_millis(100);

/// One command buffer's status once the host signalled its event, and the bytes it wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen {
    pub status: Status,
    pub bytes: Vec<u8>,
}

/// What the three command buffers saw, each held at its wait while the host wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostWrites {
    /// A copy of a Shared texture the host wrote with [`BEFORE`] ahead of the commit and with
    /// [`AFTER`] behind it.
    pub texture: Seen,
    /// The output of two indirect commands, zeroed: ahead of the commit command 0 draws instance
    /// 0 and command 1 is reset; behind it the host resets command 0 and encodes a draw of
    /// instance 1 into command 1. The encoder's own draw ahead of them writes three other words.
    pub commands: Seen,
    /// The texel a dispatch that declared a heap reads through an argument buffer, zeroed at the
    /// commit: behind it the host makes a Shared texture in the heap, writes it with [`AFTER`] and
    /// writes its resource ID into the argument buffer.
    pub heap_texture: Seen,
}

impl HostWrites {
    /// The observations as the sites a case emits under one node, so both sides emit one shape.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        let rows = [
            ("texture", &self.texture, Element::U8),
            ("indirect-commands", &self.commands, Element::U32),
            ("heap-texture", &self.heap_texture, Element::F32),
        ];
        let mut node = Node::branch(name, Vec::new());
        for (row, seen, element) in rows {
            let layout = ByteLayout::buffer(0, seen.bytes.len() as u64, element);
            node = node.with(
                Node::branch(row, Vec::new())
                    .with(Node::leaf("status", Observed::value(seen.status.value())))
                    .with(Node::leaf(
                        "bytes",
                        Observed::bytes(seen.bytes.clone(), layout),
                    )),
            );
        }
        node
    }
}

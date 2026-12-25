//! Probes of who may read and write memory, and when: programs over the program's own pages handed
//! to Metal as a no-copy buffer, and over textures the host writes and reads.
//!
//! As [`crate::api_probes`], whose [`Facts`] they answer in: each side writes the program out, and
//! the two sides state the same names. Every command buffer is a few dispatches of 64 threads, an
//! 8x8 pass or a copy, no kernel loops, and every wait has a bound.
//!
//! # What no probe here asks
//!
//! - Two no-copy buffers over one range used by command buffers in flight together, which Metal
//!   answers in no order: [`MemoryProbe::InTurn`] waits for each command buffer before the next.
//! - What a Managed texture's `getBytes:` reads after a GPU write and before a synchronize: the old
//!   bytes on a GPU with memory of its own, the new ones on one that shares the host's.
//! - A command buffer of unretained references whose resources are released before it ends, which
//!   Metal's documents forbid.

use crate::api_probes::{ramp, Facts};
use crate::host_pages::PAGE_MULTIPLE;
use std::sync::mpsc::Receiver;
use std::time::Duration;

/// The probes, one a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryProbe {
    /// The GPU reads what the program wrote into its pages before the commit.
    GpuReads,
    /// The program reads what the GPU wrote into its pages, once the command buffer completed.
    GpuWrites,
    /// What holds a no-copy buffer the program released.
    Holders,
    /// The host reads what the GPU wrote, and writes what it reads next, at two events in the
    /// middle of one command buffer.
    AtEvents,
    /// Two no-copy buffers over one range, each used once the other's command buffer completed.
    InTurn,
    /// A no-copy buffer over pages mapped anew at the address of one released before.
    MappedAnew,
    /// `replaceRegion:` ahead of command buffers of two queues.
    ReplaceRegion,
    /// `getBytes:` and `replaceRegion:` while a command buffer waits.
    WhileHeld,
    /// A Managed texture the host and the GPU write in turn.
    ManagedTexture,
    /// A texture over a Shared buffer, whose bytes the host and the GPU write in the middle of the
    /// command buffer that reads the texture.
    TextureAtEvents,
}

/// The words a plain dispatch reads and writes, its threads a threadgroup, and their bytes.
pub const WORDS: usize = 64;
pub const GROUP: u32 = 8;
pub const BYTES: usize = 4 * WORDS;

/// The bytes of the program's pages, two of the largest page any venue has, and the byte they hold
/// before anything is written.
pub const PAGES: usize = 2 * PAGE_MULTIPLE as usize;
pub const PATTERN: u8 = 0xa5;

/// Where [`MemoryProbe::GpuReads`] reads its pages: a kernel at their start and at their last
/// bytes, a blit across the boundary of the two, a pass its rectangle and its colour, and an
/// indirect dispatch its grid.
pub const READ_FIRST: usize = 0;
pub const READ_LAST: usize = PAGES - BYTES;
pub const READ_ACROSS: usize = PAGE_MULTIPLE as usize - BYTES / 2;
pub const READ_DRAWN: usize = 1024;
pub const READ_GRID: usize = 2048;

/// The readers of [`MemoryProbe::GpuReads`], 64 words each of one output buffer, and its rounds:
/// the first over bytes written before the buffer was made, the others over bytes written after the
/// command buffer was encoded and before it was committed.
pub const READERS: [&str; 5] = [
    "kernel/first",
    "kernel/last",
    "blit/across-pages",
    "kernel/indirect-grid",
    "pass/texels",
];
pub const READ_ROUNDS: usize = 3;

/// The first word the program writes at each place in round `round`, and the threadgroups of its
/// indirect dispatch.
pub fn read_words(round: usize) -> [(usize, Vec<u32>); 3] {
    let first = 1_000 * (round as u32 + 1);
    [
        (READ_FIRST, ramp(first, WORDS)),
        (READ_LAST, ramp(first + 100_000, WORDS)),
        (READ_ACROSS, ramp(first + 200_000, WORDS)),
    ]
}

/// The threadgroups of [`GROUP`] threads round `round`'s indirect dispatch runs: 64, 32 and 16
/// threads, so the words past them stay 0.
pub fn read_grid(round: usize) -> [u32; 3] {
    [8 >> round, 1, 1]
}

/// Where the GPU writes the pages of [`MemoryProbe::GpuWrites`], in one command buffer: a kernel's
/// words, a fill's bytes and a copy's words, the last to the pages' end.
pub const WRITTEN_BY_KERNEL: usize = 256;
pub const FILLED: std::ops::Range<usize> = 1024..1088;
pub const FILL: u8 = 0x5a;
pub const COPIED: usize = PAGES - BYTES;
/// The words a second command buffer writes from the ones the host changed after the first.
pub const WRITTEN_AFTER: usize = PAGE_MULTIPLE as usize;

/// The factor and the addend of each dispatch of the probes that take several.
pub const STEPS: [[u32; 2]; 3] = [[3, 1], [5, 2], [7, 3]];

/// What [`MemoryProbe::GpuWrites`]'s pages hold of the first command buffer.
pub fn written(facts: Facts, when: &str, pages: &[u8]) -> Facts {
    let at = |start: usize, length: usize| pages[start..start + length].to_vec();
    facts
        .bytes(format!("{when}/kernel"), at(WRITTEN_BY_KERNEL, BYTES))
        .bytes(format!("{when}/fill"), at(FILLED.start, FILLED.len()))
        .bytes(format!("{when}/copy"), at(COPIED, BYTES))
        .truth(format!("{when}/the-rest-is-as-it-was"), {
            let written = [
                WRITTEN_BY_KERNEL..WRITTEN_BY_KERNEL + BYTES,
                FILLED,
                COPIED..COPIED + BYTES,
            ];
            (pages.iter().enumerate())
                .all(|(at, byte)| *byte == PATTERN || written.iter().any(|w| w.contains(&at)))
        })
}

/// What the second half of [`MemoryProbe::AtEvents`]'s command buffer reads, 64 words each of one
/// output buffer, all written by the host while it waits, and the first word of each.
pub const AT_EVENTS: [(&str, u32); 3] = [
    ("shared", 3_000),
    ("no-copy", 4_000),
    ("write-combined", 6_000),
];

/// Where [`MemoryProbe::InTurn`]'s words lie: the host's, then what each command buffer wrote from
/// the words before it, and the host's again.
pub const TURNS: [usize; 4] = [0, 4096, PAGE_MULTIPLE as usize, PAGES - BYTES];

/// The rounds of [`MemoryProbe::MappedAnew`].
pub const MAPPINGS: usize = 3;

/// The calls of a deallocator, each sent as it is made.
pub struct Calls(pub Receiver<()>);

impl Calls {
    /// Whether one came before now.
    pub fn came_already(&self) -> bool {
        self.0.try_recv().is_ok()
    }

    /// Whether one came within `bound`.
    pub fn came(&self, bound: Duration) -> bool {
        self.0.recv_timeout(bound).is_ok()
    }
}

/// What holds the buffers of [`MemoryProbe::Holders`] once the program released its own hold, by
/// the name its answers go under.
pub const NOTHING: &str = "nothing";
pub const UNCOMMITTED: &str = "an-uncommitted-command-buffer";
pub const TWO_QUEUES: &str = "command-buffers-of-two-queues";
pub const TEXTURE: &str = "a-texture-of-the-buffer";

/// The side of the probes' textures, in texels of `RGBA8Unorm`, and the bytes of a row.
pub const SIDE: u32 = 8;
pub const ROW: u64 = 4 * SIDE as u64;

/// The bytes of a whole texture, each 5 above the one before from `first`.
pub fn texels(first: u8) -> Vec<u8> {
    (0..BYTES)
        .map(|at| first.wrapping_add((at as u8).wrapping_mul(5)))
        .collect()
}

/// The part of a texture a second `replaceRegion:` writes: its first texel and its size, both ways,
/// and its bytes, a row of the source [`ROW`] bytes apart.
pub const PART_AT: u32 = 2;
pub const PART_SIDE: u32 = 4;

/// The byte the host puts over the source of a `replaceRegion:` as soon as it returned.
pub const SPOILT: u8 = 0xee;

/// The rows of [`MemoryProbe::ManagedTexture`]'s texture its blit writes: the lower half.
pub const LOWER: std::ops::Range<u32> = SIDE / 2..SIDE;

/// The rounds of [`MemoryProbe::TextureAtEvents`]: in each the command buffer fills the texture's
/// row of the round's number with [`FILL`], signals, waits and reads the texture, and the host
/// writes the round's texels over every other row while it waits.
pub const OVER_ROUNDS: usize = 3;
/// The bytes from a row of that texture to the next, a multiple of every Mac's linear alignment.
pub const OVER_ROW: usize = 256;

/// The texels the host writes in `round`, the first ones before the commit.
pub fn over_texels(round: usize) -> Vec<u8> {
    texels(40 * round as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The places a probe reads or writes lie in the pages and none over another, so no answer is
    /// one another place's work.
    #[test]
    fn no_place_lies_over_another() {
        let apart = |mut places: Vec<(usize, usize)>| {
            places.sort_unstable();
            assert!(places.iter().all(|(at, length)| at + length <= PAGES));
            assert!(places.windows(2).all(|two| two[0].0 + two[0].1 <= two[1].0));
        };
        apart(vec![
            (READ_FIRST, BYTES),
            (READ_LAST, BYTES),
            (READ_ACROSS, BYTES),
            (READ_DRAWN, 32),
            (READ_GRID, 12),
        ]);
        apart(vec![
            (WRITTEN_BY_KERNEL, BYTES),
            (FILLED.start, FILLED.len()),
            (WRITTEN_AFTER, BYTES),
            (COPIED, BYTES),
        ]);
        apart(TURNS.map(|at| (at, BYTES)).to_vec());
    }

    /// Bytes outside the three places written are told from the pattern, and bytes in them are not
    /// asked about.
    #[test]
    fn a_byte_written_astray_is_told() {
        let told = |at: usize| {
            let mut pages = vec![PATTERN; PAGES];
            pages[at] = 0;
            let node = written(Facts::new(), "x", &pages).node("n");
            let rest = node.children.last().expect("four answers");
            rest.observed.value == crate::transcript::Value::Bool(true)
        };
        assert!(told(WRITTEN_BY_KERNEL));
        assert!(told(FILLED.end - 1));
        assert!(told(PAGES - 1));
        assert!(!told(WRITTEN_BY_KERNEL - 1));
        assert!(!told(FILLED.end));
        assert!(!told(COPIED - 1));
    }
}

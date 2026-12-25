//! Who sees what in memory the host and the GPU share: a no-copy buffer over the program's own
//! pages, and the host's calls on a texture beside command buffers ([`crate::memory_probes`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`GPU_READS`] | a buffer of `newBufferWithBytesNoCopy:length:options:deallocator:` answers the pages as its `contents` and their length; a kernel at the pages' start and at their last bytes, a blit across two pages, a pass's vertex and fragment functions and an indirect dispatch's grid read what the program wrote through its own pointer, before the buffer was made, and between the encoding and the commit |
//! | [`GPU_WRITES`] | what a kernel, a fill and a copy wrote is in the program's pages when the completed handler runs and after it, and no byte beside; a second command buffer reads what the host changed since |
//! | [`HOLDERS`] | the deallocator is not called while the program holds the buffer, nor after its release while an uncommitted command buffer, either of two queues' command buffers or a texture of the buffer holds it, and once when the last of them lets go |
//! | [`AT_EVENTS`] | a command buffer that signals one shared event and then waits for another: at the signal the host reads what a kernel wrote ahead of it into a Shared buffer and into the program's pages, and what the host then writes into both, and into a write-combined buffer, before it sets the other event is what the kernels behind the wait read |
//! | [`IN_TURN`] | two buffers over one range, each used by a queue of its own once the other's command buffer completed: each reads what the other wrote |
//! | [`MAPPED_ANEW`] | once the deallocator ran, the program maps new pages at the same address and makes another buffer of them: the GPU reads the new pages, three times over |
//! | [`REPLACE_REGION`] | `replaceRegion:` has taken its bytes when it returns: the program overwrites the source at once, and `getBytes:` and command buffers of two queues committed after it all read the texture as replaced, whole and then in part |
//! | [`WHILE_HELD`] | while a command buffer that reads a texture waits for an event, `getBytes:` of that texture and `replaceRegion:` and `getBytes:` of another return with their bytes |
//! | [`MANAGED_TEXTURE`] | a Managed texture: a kernel reads what `replaceRegion:` wrote with no other call; after a blit into half of it and `synchronizeResource:`, `getBytes:` reads both writers' texels; a `replaceRegion:` of a part keeps the GPU's texels beside it |
//! | [`OVER_BUFFER`] | a texture over a Shared buffer, in one command buffer: three times over a blit fills a row of the buffer, an event is signalled and another waited for, and a kernel reads the texture. The host reads the filled row at the signal and writes the other rows before the wait ends, and the kernel reads both |
//!
//! No case asks where Metal has no one answer; [`crate::memory_probes`] lists what was left out.
//! Two more answers are each GPU's own and are no site: a Private buffer's `contents`, and Metal's
//! private `isComplete`, `isWriteComplete` and `waitUntilComplete` of a resource.

use crate::api_probes::chain_words;
use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::memory_probes::{
    over_texels, read_grid, read_words, texels, MemoryProbe, AT_EVENTS as READ_AT_EVENTS, BYTES,
    COPIED, FILL, FILLED, LOWER, MAPPINGS, OVER_ROUNDS, OVER_ROW, PAGES, PART_AT, PART_SIDE,
    PATTERN, READ_DRAWN, READ_GRID, READ_ROUNDS, SPOILT, STEPS, TURNS, WRITTEN_AFTER,
    WRITTEN_BY_KERNEL,
};
use crate::recording::ShaderRef;
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const GPU_READS: &str = "no-copy-buffer-read-by-the-gpu";
pub const GPU_WRITES: &str = "no-copy-buffer-written-by-the-gpu";
pub const HOLDERS: &str = "no-copy-buffer-holders";
pub const AT_EVENTS: &str = "shared-memory-at-events";
pub const IN_TURN: &str = "no-copy-buffers-in-turn";
pub const MAPPED_ANEW: &str = "no-copy-pages-mapped-anew";
pub const REPLACE_REGION: &str = "replace-region-ahead-of-two-queues";
pub const WHILE_HELD: &str = "texture-bytes-while-work-waits";
pub const MANAGED_TEXTURE: &str = "managed-texture-in-turn";
pub const OVER_BUFFER: &str = "texture-over-a-buffer-at-events";

/// The fixture every probe takes its functions from.
const FIXTURE: Fixture = Fixture::new("api_probes");

/// The site every case's node sits at.
const AT: &str = "probe";

/// A case of the family: a probe, and the entry points it runs.
pub struct MemoryProbes {
    name: &'static str,
    probe: MemoryProbe,
    entries: &'static [&'static str],
}

/// The family.
pub fn all() -> [MemoryProbes; 10] {
    let case = |name, probe, entries| MemoryProbes {
        name,
        probe,
        entries,
    };
    let words: &[&str] = &["apr_words"];
    let texels: &[&str] = &["apr_texels"];
    [
        case(
            GPU_READS,
            MemoryProbe::GpuReads,
            &["apr_words", "apr_rect", "apr_colour", "apr_texels"],
        ),
        case(GPU_WRITES, MemoryProbe::GpuWrites, words),
        case(HOLDERS, MemoryProbe::Holders, words),
        case(AT_EVENTS, MemoryProbe::AtEvents, words),
        case(IN_TURN, MemoryProbe::InTurn, words),
        case(MAPPED_ANEW, MemoryProbe::MappedAnew, words),
        case(REPLACE_REGION, MemoryProbe::ReplaceRegion, texels),
        case(WHILE_HELD, MemoryProbe::WhileHeld, texels),
        case(MANAGED_TEXTURE, MemoryProbe::ManagedTexture, texels),
        case(OVER_BUFFER, MemoryProbe::TextureAtEvents, texels),
    ]
}

impl MemoryProbes {
    /// The numbers the probe runs with, beside its functions.
    fn numbers(&self) -> Vec<u64> {
        let steps = || STEPS.as_flattened().iter().map(|&n| u64::from(n));
        let of = |places: &[usize]| places.iter().map(|&at| at as u64).collect::<Vec<_>>();
        let part = [PART_AT, PART_SIDE].map(u64::from);
        let first_texels = texels(0).into_iter().map(u64::from);
        match self.probe {
            MemoryProbe::GpuReads => {
                let mut numbers = of(&[PAGES, READ_DRAWN, READ_GRID]);
                for round in 0..READ_ROUNDS {
                    for (at, words) in read_words(round) {
                        numbers.push(at as u64);
                        numbers.extend(words.into_iter().map(u64::from));
                    }
                    numbers.extend(read_grid(round).map(u64::from));
                    numbers.extend(chain_words(round).map(u64::from));
                }
                numbers
            }
            MemoryProbe::GpuWrites => {
                let mut numbers = of(&[
                    PAGES,
                    WRITTEN_BY_KERNEL,
                    FILLED.start,
                    FILLED.end,
                    COPIED,
                    WRITTEN_AFTER,
                ]);
                numbers.extend([PATTERN, FILL].map(u64::from));
                numbers.extend(steps());
                numbers
            }
            MemoryProbe::Holders => of(&[PAGES]),
            MemoryProbe::AtEvents => (of(&[PAGES, WRITTEN_BY_KERNEL, WRITTEN_AFTER]).into_iter())
                .chain(READ_AT_EVENTS.map(|(_, first)| first.into()))
                .chain(steps())
                .collect(),
            MemoryProbe::InTurn => of(&TURNS).into_iter().chain(steps()).collect(),
            MemoryProbe::MappedAnew => of(&[PAGES, MAPPINGS]),
            MemoryProbe::ReplaceRegion => {
                (part.into_iter().chain([SPOILT.into()]).chain(first_texels)).collect()
            }
            MemoryProbe::WhileHeld => first_texels.chain([BYTES as u64]).collect(),
            MemoryProbe::TextureAtEvents => (0..=OVER_ROUNDS)
                .flat_map(over_texels)
                .chain([FILL])
                .map(u64::from)
                .chain([OVER_ROW as u64])
                .collect(),
            MemoryProbe::ManagedTexture => {
                let rows = [LOWER.start, LOWER.end].map(u64::from);
                (part.into_iter().chain(rows).chain(first_texels)).collect()
            }
        }
    }
}

impl Case for MemoryProbes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(self.entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        let numbers: Vec<u8> = (self.numbers().iter())
            .flat_map(|number| number.to_le_bytes())
            .collect();
        inputs.push(Input::bytes("numbers", &numbers));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        match side.memory_probe(self.probe, library) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}

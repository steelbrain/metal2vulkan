//! What kernels wrote through heaps, argument buffers and a compute encoder's state, in programs no
//! other family makes ([`crate::resource_probes`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`HEAP_PLACES`] | two textures and a buffer at the program's offsets of one placement heap, each written by a dispatch and the first one anew: each keeps its own words |
//! | [`ALIASES_OF_ONE`], [`ALIASES_OF_THEIR_OWN`], [`ALIASES_OF_TWO_QUEUES`] | two textures and a buffer over the same bytes of an untracked placement heap, each written and read behind a barrier before the next, twice around: ordered by one fence in one command buffer and in one a step, and by an event between two queues |
//! | [`RELEASED_IN_USE`] | a command buffer held behind an event reads and writes a heap's texture and buffer, a texture and a buffer the program released after encoding, while the program fills new memory |
//! | [`ARGUMENT_BUFFERS`] | a kernel follows a chain of three pointers, reads one texture and writes another through an argument buffer the host wrote, one a kernel copied member by member into Private memory, and one a blit copied there |
//! | [`CONSTANTS`] | `setBytes:` of 4 KiB; one slot set to bytes, to a buffer, to that buffer's other offset and to bytes again, a dispatch after each; 256 dispatches with constants of their own |
//! | [`THREADGROUP_LENGTHS`] | `setThreadgroupMemoryLength:atIndex:` changed between the dispatches of one encoder, the last more than its threads use |
//! | [`RAGGED_GROUPS`] | threadgroups of 3 threads more than a SIMD group and a last one of 5: how the threads divide into SIMD groups and what `simd_sum` counts |
//! | [`DEEP_THREADGROUP`] | a threadgroup of 1x1x1,024 |
//! | [`TEXTURE_BARRIERS`] | concurrent dispatches that read and write one texture, with `memoryBarrierWithScope:` of textures and `memoryBarrierWithResources:` between them |
//! | [`UNBOUND_TEXTURES`] | a kernel whose textures are bound, set to nil and never set: what a read, a sample and `is_null_texture` answer, and that a write to one not set does no harm |
//! | [`DEALLOCATOR`] | the deallocator of `newBufferWithBytesNoCopy:length:options:deallocator:`: not called while a command buffer holds the buffer the program released, called once after it, with the pages |
//! | [`MANAGED_IN_TURN`] | a Managed buffer the host writes a part of and names with `didModifyRange:`, a kernel changes whole and `synchronizeResource:` brings back, three times over |
//! | [`NILS`] | which creations answer nil: a buffer of no bytes and one past `maxBufferLength`, a buffer over and past a placement heap's end, a texture past it |
//!
//! A SIMD group's width is each GPU's own, so [`RAGGED_GROUPS`] compares what holds for any width.
//! Where a texture is nil, Metal's documents leave a read's value to the GPU: the recording holds
//! the M3 Max's. A Private buffer's `contents` is no site: the M3 Max answers a pointer, where a GPU
//! of its own memory has none to answer.

use crate::api_probes::Encoders;
use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::resource_probes::{
    held_bytes, link_bytes, written, InTurn, ResourceProbe, ADDED, BOUND_TEXEL, CONSTANTS as WORDS,
    DEPTH, HEAP_BYTES, LAST_THREADS, LENGTHS, MANAGED_ROUNDS, MANAGED_WORDS, OVERWRITERS,
    OVERWRITTEN, PAST_A_WIDTH, READ_TEXELS, ROUNDS, SECOND_RANGE, SHORT_DISPATCHES, SIDE,
    SLOT_FIRST, SLOT_WORDS, STEPS,
};
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const HEAP_PLACES: &str = "placement-heap-places";
pub const ALIASES_OF_ONE: &str = "heap-aliases-in-one-command-buffer";
pub const ALIASES_OF_THEIR_OWN: &str = "heap-aliases-in-several-command-buffers";
pub const ALIASES_OF_TWO_QUEUES: &str = "heap-aliases-of-two-queues";
pub const RELEASED_IN_USE: &str = "resources-released-in-use";
pub const ARGUMENT_BUFFERS: &str = "argument-buffers-written-by-the-gpu";
pub const CONSTANTS: &str = "constants-set-between-dispatches";
pub const THREADGROUP_LENGTHS: &str = "threadgroup-lengths-in-one-encoder";
pub const RAGGED_GROUPS: &str = "simd-groups-of-ragged-threadgroups";
pub const DEEP_THREADGROUP: &str = "threadgroup-1024-deep";
pub const TEXTURE_BARRIERS: &str = "texture-barriers-between-dispatches";
pub const UNBOUND_TEXTURES: &str = "dispatch-with-textures-unbound";
pub const DEALLOCATOR: &str = "no-copy-buffer-deallocator";
pub const MANAGED_IN_TURN: &str = "managed-buffer-in-turn";
pub const NILS: &str = "creations-that-answer-nil";

/// The fixture every probe takes its kernels from.
const FIXTURE: Fixture = Fixture::new("api_resources");

/// The site every case's node sits at.
const AT: &str = "probe";

/// A case of the family: a probe, and the entry points it runs.
pub struct ResourceProbes {
    name: &'static str,
    probe: ResourceProbe,
    entries: &'static [&'static str],
}

/// The kernels a heap's resources are written and read with.
const HEAP: &[&str] = &["arp_fill", "arp_texels", "arp_words"];

/// The family.
pub fn all() -> [ResourceProbes; 15] {
    let case = |name, probe, entries| ResourceProbes {
        name,
        probe,
        entries,
    };
    let aliases = |name, in_turn| case(name, ResourceProbe::HeapAliases(in_turn), HEAP);
    [
        case(HEAP_PLACES, ResourceProbe::HeapPlaces, HEAP),
        aliases(ALIASES_OF_ONE, InTurn::OneQueue(Encoders::OfOne)),
        aliases(ALIASES_OF_THEIR_OWN, InTurn::OneQueue(Encoders::OfTheirOwn)),
        aliases(ALIASES_OF_TWO_QUEUES, InTurn::TwoQueues),
        case(RELEASED_IN_USE, ResourceProbe::ReleasedInUse, HEAP),
        case(
            ARGUMENT_BUFFERS,
            ResourceProbe::ArgumentBuffers,
            &["arp_fill", "arp_texels", "arp_held", "arp_hand_on"],
        ),
        case(
            CONSTANTS,
            ResourceProbe::ConstantsSet,
            &["arp_constants", "arp_words"],
        ),
        case(
            THREADGROUP_LENGTHS,
            ResourceProbe::ThreadgroupLengths,
            &["arp_passed"],
        ),
        case(RAGGED_GROUPS, ResourceProbe::RaggedGroups, &["arp_lanes"]),
        case(
            DEEP_THREADGROUP,
            ResourceProbe::DeepThreadgroup,
            &["arp_depth"],
        ),
        case(
            TEXTURE_BARRIERS,
            ResourceProbe::TextureBarriers,
            &["arp_fill", "arp_step", "arp_texels"],
        ),
        case(
            UNBOUND_TEXTURES,
            ResourceProbe::UnboundTextures,
            &["arp_unbound"],
        ),
        case(DEALLOCATOR, ResourceProbe::Deallocator, &["arp_words"]),
        case(
            MANAGED_IN_TURN,
            ResourceProbe::ManagedInTurn,
            &["arp_words"],
        ),
        case(NILS, ResourceProbe::Nils, &["arp_words"]),
    ]
}

/// Words as numbers.
fn numbers_of(words: &[u32]) -> Vec<u64> {
    words.iter().map(|&word| word.into()).collect()
}

impl ResourceProbes {
    /// The numbers the probe runs with, beside its kernels.
    fn numbers(&self) -> Vec<u64> {
        let written_with = |rounds: usize| -> Vec<u64> {
            (0..rounds)
                .flat_map(|round| (0..3).flat_map(move |at| written(round, at)))
                .map(u64::from)
                .collect()
        };
        match self.probe {
            ResourceProbe::HeapPlaces | ResourceProbe::HeapAliases(_) => written_with(ROUNDS),
            ResourceProbe::ReleasedInUse => {
                let mut numbers = written_with(1);
                numbers.extend([OVERWRITTEN.into(), OVERWRITERS as u64]);
                numbers
            }
            ResourceProbe::ArgumentBuffers => {
                let bytes = [held_bytes([0; 4], ADDED[0]), link_bytes(0)].concat();
                let mut numbers: Vec<u64> = bytes.into_iter().map(u64::from).collect();
                numbers.extend(numbers_of(&ADDED));
                numbers.extend(numbers_of(&READ_TEXELS));
                numbers
            }
            ResourceProbe::ConstantsSet => {
                let mut numbers = numbers_of(&SLOT_FIRST);
                numbers
                    .extend([WORDS, SLOT_WORDS, SECOND_RANGE, SHORT_DISPATCHES].map(|n| n as u64));
                numbers
            }
            ResourceProbe::ThreadgroupLengths => (LENGTHS.into_iter())
                .flat_map(|(threads, bytes)| [threads.into(), bytes.into()])
                .collect(),
            ResourceProbe::RaggedGroups => vec![PAST_A_WIDTH.into(), LAST_THREADS.into()],
            ResourceProbe::DeepThreadgroup => vec![DEPTH.into()],
            ResourceProbe::TextureBarriers | ResourceProbe::Deallocator => {
                numbers_of(STEPS.as_flattened())
            }
            ResourceProbe::UnboundTextures => BOUND_TEXEL.map(u64::from).to_vec(),
            ResourceProbe::ManagedInTurn => {
                let mut numbers = numbers_of(MANAGED_ROUNDS.as_flattened());
                numbers.push(MANAGED_WORDS as u64);
                numbers
            }
            ResourceProbe::Nils => vec![HEAP_BYTES, SIDE.into()],
        }
    }
}

impl Case for ResourceProbes {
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
        match side.resource_probe(self.probe, library) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}

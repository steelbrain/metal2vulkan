//! Whole programs over queues, heaps, argument buffers and SIMD groups that no other family makes
//! ([`crate::program_probes`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`IN_TURN`] | four command buffers, each made and enqueued by a thread of its own, one thread after another, and committed in the reverse of that order: they work on one buffer in the enqueue order |
//! | [`DROPPED`] | whether a command buffer committed behind one that was enqueued and dropped with no commit runs, and that the dropped one's work does not |
//! | [`AWAITED`] | command buffers of four queues, committed first, that wait for one value of one event, which a fifth queue signals behind the work they read |
//! | [`HEAP_ARGUMENTS`] | a heap's buffer and texture, written by one encoder and read by the next through an argument buffer, which knows of them by `useHeap:` alone, beside a texture `useResource:usage:` names as sampled |
//! | [`ONE_RANGE`] | two buffers over the same bytes of a placement heap: each reads what the other wrote behind a barrier, in one serial encoder |
//! | [`DRAWN_RANGE`] | the commands of an indirect command buffer whose execution range a fragment of the pass before wrote, one range a frame, the last of no command |
//! | [`LANES`] | threadgroup, buffer and texture words each lane of a SIMD group writes and the lane beside it reads behind `simdgroup_barrier`; the answers hold whatever the width |
//! | [`COUNTED`] | `atomic_fetch_add` and `atomic_fetch_max` on a texture an argument buffer names, and the level count and a level's extent of another |
//! | [`RESET`] | function constants set, reset and set again, of which a value set before the reset is unset, and stage inputs, their arrays' descriptors and a buffer's mutability given by `setObject:atIndexedSubscript:` after `reset` |
//! | [`DIRECT`] | a compute state made with `supportIndirectCommandBuffers`, dispatched by an encoder |
//! | [`ALIASED_KINDS`] | a texture array, a render target and a buffer read through a texture over it, each over the same bytes of an untracked heap, written and read in turn behind one fence |

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::program_probes::{
    aliased, staged_words, ProgramProbe, ADDED, AFTER_RESET, BEFORE_RESET, COLUMNS, EACH, EXTENT,
    LAYERS, LEVELS, RANGES, READ_TEXELS, ROUNDS, SAMPLED_TEXELS, SOURCE, STAGED_ADDED, WORDS,
};
use crate::recording::ShaderRef;
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const IN_TURN: &str = "enqueued-in-turn-by-several-threads";
pub const DROPPED: &str = "behind-an-enqueued-command-buffer-dropped";
pub const AWAITED: &str = "event-awaited-by-several-queues";
pub const HEAP_ARGUMENTS: &str = "heap-resources-through-an-argument-buffer";
pub const ONE_RANGE: &str = "buffers-over-one-heap-range";
pub const DRAWN_RANGE: &str = "indirect-range-written-by-a-draw";
pub const LANES: &str = "barriers-inside-a-simd-group";
pub const COUNTED: &str = "atomics-through-an-argument-buffer";
pub const RESET: &str = "descriptors-reset-and-replaced";
pub const DIRECT: &str = "indirect-state-dispatched-directly";
pub const ALIASED_KINDS: &str = "heap-aliases-of-arrays-targets-and-buffers";

/// The fixtures the probes take their functions from.
const PROGRAMS: Fixture = Fixture::new("api_programs");
const FORMS: Fixture = Fixture::new("api_forms");

/// The site every case's node sits at.
const AT: &str = "probe";

/// A case of the family: a probe, and the entry points it runs.
pub struct ProgramProbes {
    name: &'static str,
    probe: ProgramProbe,
    entries: &'static [&'static str],
}

/// The family.
pub fn all() -> [ProgramProbes; 11] {
    let case = |name, probe, entries| ProgramProbes {
        name,
        probe,
        entries,
    };
    [
        case(IN_TURN, ProgramProbe::EnqueuedInTurn, &["apg_words"]),
        case(DROPPED, ProgramProbe::BehindADropped, &["apg_words"]),
        case(AWAITED, ProgramProbe::AwaitedBySeveral, &["apg_words"]),
        case(
            HEAP_ARGUMENTS,
            ProgramProbe::HeapThroughArguments,
            &["apg_fill", "apg_words", "apg_reached"],
        ),
        case(ONE_RANGE, ProgramProbe::OverOneRange, &["apg_words"]),
        case(
            DRAWN_RANGE,
            ProgramProbe::RangeOfADraw,
            &["apg_column", "apg_drawn", "apg_ranged", "apg_texels"],
        ),
        case(LANES, ProgramProbe::LaneBarriers, &["apg_neighbours"]),
        case(
            COUNTED,
            ProgramProbe::CountedThroughArguments,
            &["apg_fill", "apg_counted", "apg_texels"],
        ),
        case(
            RESET,
            ProgramProbe::ResetDescriptors,
            &["apf_constants", "apf_staged"],
        ),
        case(DIRECT, ProgramProbe::DispatchedDirectly, &["apf_words"]),
        case(
            ALIASED_KINDS,
            ProgramProbe::AliasedKinds,
            &[
                "apf_fill_layers",
                "apf_layers",
                "apf_cover",
                "apf_shade",
                "apf_texels",
                "apf_words",
            ],
        ),
    ]
}

impl ProgramProbes {
    /// The fixture of the probe's functions.
    fn fixture(&self) -> &'static Fixture {
        match self.probe {
            ProgramProbe::ResetDescriptors
            | ProgramProbe::DispatchedDirectly
            | ProgramProbe::AliasedKinds => &FORMS,
            _ => &PROGRAMS,
        }
    }

    /// The words the probe runs with, beside its functions.
    fn words(&self) -> Vec<u32> {
        let mut words = vec![WORDS as u32];
        match self.probe {
            ProgramProbe::EnqueuedInTurn | ProgramProbe::OverOneRange => {
                words.extend(EACH.as_flattened());
            }
            ProgramProbe::BehindADropped => words.extend(EACH[..2].as_flattened()),
            ProgramProbe::AwaitedBySeveral => {
                words.extend(SOURCE);
                words.extend(EACH.as_flattened());
            }
            ProgramProbe::HeapThroughArguments => {
                words.extend([EACH[0], READ_TEXELS, SAMPLED_TEXELS].concat());
                words.push(ADDED);
            }
            ProgramProbe::RangeOfADraw => {
                words.push(COLUMNS);
                words.extend(RANGES.as_flattened());
            }
            ProgramProbe::LaneBarriers => {}
            ProgramProbe::CountedThroughArguments => {
                words.push(LEVELS);
                words.extend(EXTENT);
            }
            ProgramProbe::ResetDescriptors => {
                words.extend(BEFORE_RESET);
                words.push(AFTER_RESET);
                words.extend(staged_words().concat());
                words.push(STAGED_ADDED);
            }
            ProgramProbe::DispatchedDirectly => words.extend(EACH[0]),
            ProgramProbe::AliasedKinds => {
                words.push(LAYERS);
                words.extend((0..3 * ROUNDS).flat_map(aliased));
            }
        }
        words
    }
}

impl Case for ProgramProbes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        self.fixture().shaders(self.entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture().inputs()?;
        let words: Vec<u8> = (self.words().iter())
            .flat_map(|word| word.to_le_bytes())
            .collect();
        inputs.push(Input::bytes("words", &words));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture().library(side, sites, "library")?;
        match side.program_probe(self.probe, library) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}

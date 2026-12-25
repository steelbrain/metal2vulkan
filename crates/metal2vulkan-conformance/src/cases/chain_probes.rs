//! What one part of a program leaves to the next: the children of a parallel render encoder,
//! chains of events, an error between two command buffers, a heap's place used again and objects
//! made on several threads ([`crate::chain_probes`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`CHILDREN_DRAW`] | six children of one parallel render encoder draw in the order they were made, whichever is encoded or ended first and on whichever thread, and each starts from the encoder's default state: none sees the viewport, the scissor rectangle or the cull mode another set |
//! | [`STORES`] | a pass whose store actions are `Unknown`, set on the parallel render encoder: the next pass loads its colour and tests its depth |
//! | [`THREE_QUEUES`] | six turns of three queues' command buffers, each waiting for the event value the one before signals, the last queue's committed first, by an `MTLEvent` and by an `MTLSharedEvent` |
//! | [`TWICE`] | an event signalled twice in one command buffer: a wait for the first value, two for the second and one for a value the completed handler sets, all committed first, read what the signal before them left |
//! | [`ERROR_BETWEEN`] | three command buffers of one queue, each committed once the one before it ended, whose middle one ends with an error (a blit from a memoryless texture): their statuses, the order of their completed handlers, the words of the first and the last and of the dispatch ahead of the failing blit, and another queue's command buffer committed behind the error |
//! | [`ALIASABLE`] | a heap with room for one buffer: a second is nil until the first is made aliasable, and what the GPU then writes into the second is read back |
//! | [`ON_THREADS`] | eight threads at once each make a specialised function, its pipeline, buffers and a command buffer of the one queue, and commit it: each reads its own words |
//!
//! The runtime has no parallel render encoder (its README, Known gaps of render encoders). So the
//! replay of the first two cases makes no such call: it joins the children itself, each one's draws
//! behind the last one's in one render encoder, from an encoder's default state. What they compare
//! with Metal is that join, and no call of the runtime's.
//!
//! Nothing here can fault a GPU: every access lies inside its resource, no function loops, and the
//! one error is Metal's answer to a blit its header disallows (`command_buffer_errors`).

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::chain_probes::{
    constant, handed_on, ChainProbe, AROUND, CHILDREN, OVER_THEM, PLACED, PLACED_BYTES, QUEUES,
    REGIONS, STORED, THREADS, TURNS, WAITED, WORDS,
};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const CHILDREN_DRAW: &str = "parallel-render-encoders-draw-as-made";
pub const STORES: &str = "parallel-render-encoder-store-actions";
pub const THREE_QUEUES: &str = "events-hand-a-buffer-around-three-queues";
pub const TWICE: &str = "event-signalled-twice-in-a-command-buffer";
pub const ERROR_BETWEEN: &str = "error-between-two-command-buffers";
pub const ALIASABLE: &str = "aliasable-buffers-place-taken";
pub const ON_THREADS: &str = "objects-made-on-many-threads";

/// The fixture every probe takes its functions from.
const FIXTURE: Fixture = Fixture::new("api_probes");

/// The site every case's node sits at.
const AT: &str = "probe";

/// A case of the family: a probe, and the entry points it runs.
pub struct ChainProbes {
    name: &'static str,
    probe: ChainProbe,
    entries: &'static [&'static str],
}

/// The family.
pub fn all() -> [ChainProbes; 7] {
    let case = |name, probe, entries| ChainProbes {
        name,
        probe,
        entries,
    };
    const DRAWN: &[&str] = &["apr_rect", "apr_colour", "apr_texels"];
    const DISPATCHED: &[&str] = &["apr_words"];
    [
        case(CHILDREN_DRAW, ChainProbe::ParallelChildren, DRAWN),
        case(STORES, ChainProbe::ParallelStores, DRAWN),
        case(THREE_QUEUES, ChainProbe::ThreeQueues, DISPATCHED),
        case(TWICE, ChainProbe::SignalledTwice, DISPATCHED),
        case(ERROR_BETWEEN, ChainProbe::ErrorBetween, DISPATCHED),
        case(ALIASABLE, ChainProbe::MadeAliasable, DISPATCHED),
        case(ON_THREADS, ChainProbe::MadeOnThreads, &["apr_constant"]),
    ]
}

impl ChainProbes {
    /// The numbers the probe runs with, beside its functions.
    fn words(&self) -> Vec<u32> {
        let mut words = vec![WORDS as u32];
        let floats = |values: &[[f32; 4]]| -> Vec<u32> {
            (values.as_flattened().iter())
                .map(|value| value.to_bits())
                .collect()
        };
        match self.probe {
            ChainProbe::ParallelChildren => {
                for child in CHILDREN {
                    words.extend([u32::from(child.left_half), child.culls]);
                    words.extend(floats(child.draws.as_ref().map_or(&[], |drawn| &drawn[..])));
                }
            }
            ChainProbe::ParallelStores => {
                words.extend(floats(STORED.as_flattened()));
                words.extend(floats(&OVER_THEM));
            }
            ChainProbe::ThreeQueues => {
                let each = (0..TURNS).flat_map(|turn| (0..QUEUES).map(move |queue| (turn, queue)));
                words.extend(each.flat_map(|(turn, queue)| handed_on(turn, queue)));
            }
            ChainProbe::SignalledTwice => {
                words.extend(REGIONS.as_flattened());
                words.extend(
                    WAITED
                        .iter()
                        .flat_map(|&(value, from)| [value as u32, from as u32]),
                );
            }
            ChainProbe::ErrorBetween => words.extend(AROUND.as_flattened()),
            ChainProbe::MadeAliasable => {
                words.push(PLACED_BYTES as u32);
                words.extend(PLACED.as_flattened());
            }
            ChainProbe::MadeOnThreads => words.extend((0..THREADS).map(constant)),
        }
        words
    }
}

impl Case for ChainProbes {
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
        let words: Vec<u8> = (self.words().iter())
            .flat_map(|word| word.to_le_bytes())
            .collect();
        inputs.push(Input::bytes("words", &words));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        match side.chain_probe(self.probe, library) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}

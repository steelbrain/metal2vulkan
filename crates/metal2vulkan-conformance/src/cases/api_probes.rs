//! What a program sees of Metal's queues, encoders, events, libraries and pipelines through calls
//! no other family makes ([`crate::api_probes`]).
//!
//! | case | what it holds |
//! |---|---|
//! | [`FENCES`], [`FENCES_ACROSS`] | `updateFence:` and `waitForFence:` of a compute encoder, `updateFence:afterStages:` and `waitForFence:beforeStages:` of a render encoder and a blit encoder's wait order a chain over untracked resources: a kernel writes a rectangle and a colour, a pass draws them, a kernel reads the target's texels, a blit copies them out; in one command buffer, and in one a step; two frames over the same fences |
//! | [`STAGE_BARRIERS`], [`STAGE_BARRIERS_ACROSS`] | the same chain ordered by `barrierAfterQueueStages:beforeStages:` alone, each step waiting for the stage of the one before |
//! | [`COMPUTE_PASSES`] | `computeCommandEncoderWithDescriptor:` with the descriptor as made, with each `dispatchType`: three dispatches that read each other's words, with a barrier between them where they are concurrent |
//! | [`QUEUE_FORMS`] | `newCommandQueueWithDescriptor:`, whose `maxCommandBufferCount` the queue holds to; `commandBufferWithUnretainedReferences`; a command buffer encoded and dropped uncommitted, which writes nothing |
//! | [`LISTENERS`] | `notifyListener:atValue:block:` for a value the event has passed, one a GPU signal passes, three a single host set passes, two of them the same, and one it never reaches: which blocks run, and the value each is handed, which is the one it asked for and not the event's |
//! | [`ARGUMENTS`] | a compute and a render pipeline's `arguments`, `vertexArguments`, `fragmentArguments` and `tileArguments`: every property of each `MTLArgument` |
//! | [`LIBRARY_REFLECTION`] | `reflectionForFunctionWithName:` of a kernel, a vertex and a fragment function, and of a name the library has none of |
//! | [`EXECUTION_WIDTH`] | `threadExecutionWidth` is the `threads_per_simdgroup` a kernel reads, and a threadgroup of twice that width is two whole SIMD groups |
//! | [`DEVICE_QUERIES`] | the sample counts every Mac GPU takes and none takes, function pointers, and what holds of each GPU's own `minimumTextureBufferAlignmentForPixelFormat:` and `maxThreadgroupMemoryLength` |
//! | [`DEVICE_AND_TYPES`] | `programmableSamplePositionsSupported`, `hasUnifiedMemory` and `supports32BitFloatFiltering`, which each GPU answers of itself; `MTLCopyAllDevices` lists the device once; and the `dataType` every type object of an argument buffer's structs, arrays, pointers and textures answers as the `MTLType` it is |
//! | [`FUNCTION_HANDLERS`] | `newFunctionWithName:constantValues:completionHandler:` and `newFunctionWithDescriptor:completionHandler:`: the function each hands over runs with its constant, and a name the library lacks hands over none |
//! | [`HANDLER_COMMITS`] | a completed handler makes, encodes and commits a command buffer of its own queue, whose own completed handler sets the event a third one, committed before, waits for |
//! | [`MODIFIED_RANGES`] | a Managed buffer the host writes and names with `didModifyRange:`: whole for a kernel, then a part of it for a kernel and a blit |
//! | [`HANDLER_RELEASES`] | a completed handler lets go of the last references to its own queue and pipeline state, then sets the event a second queue's command buffer waits for, whose signal calls a listener's block; four queues, one after another |
//!
//! Three answers are each GPU's own and are not compared: `threadExecutionWidth` itself, the
//! alignments and lengths of [`DEVICE_QUERIES`] beyond the relations its sites name, and whether 2
//! and 8 are sample counts. A GPU whose own answer differs in [`DEVICE_AND_TYPES`] has a row of the
//! ledger that says so.

use crate::api_probes::{
    chain_words, ApiProbe, Encoders, ADDED, ASKED_OF_THE_GPU, ASKED_REACHED, ASKED_TOGETHER,
    CHANGED, FRAMES, GPU_SIGNALS, HELD_AT, HOST_SETS, MANAGED_BYTES, NESTED, NEVER_REACHED,
    QUEUE_MAX, RELEASES, SAMPLE_COUNTS, SIDE, STEPS, WORDS,
};
use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{Node, Observed, Sites};

/// The cases' names.
pub const FENCES: &str = "fences-between-encoders";
pub const FENCES_ACROSS: &str = "fences-between-command-buffers";
pub const STAGE_BARRIERS: &str = "queue-stage-barriers";
pub const STAGE_BARRIERS_ACROSS: &str = "queue-stage-barriers-between-command-buffers";
pub const COMPUTE_PASSES: &str = "compute-pass-dispatch-types";
pub const QUEUE_FORMS: &str = "queue-and-command-buffer-forms";
pub const LISTENERS: &str = "shared-event-listeners";
pub const ARGUMENTS: &str = "deprecated-arguments";
pub const LIBRARY_REFLECTION: &str = "library-function-reflection";
pub const EXECUTION_WIDTH: &str = "thread-execution-width";
pub const DEVICE_QUERIES: &str = "device-queries-of-every-gpu";
pub const DEVICE_AND_TYPES: &str = "device-answers-and-types";
pub const FUNCTION_HANDLERS: &str = "functions-through-handlers";
pub const HANDLER_COMMITS: &str = "commits-from-a-completed-handler";
pub const MODIFIED_RANGES: &str = "managed-ranges-modified";
pub const HANDLER_RELEASES: &str = "queues-released-in-their-handlers";

/// The fixture every probe takes its functions from but [`DEVICE_AND_TYPES`].
const FIXTURE: Fixture = Fixture::new("api_probes");

/// The one [`DEVICE_AND_TYPES`] reads the types of.
const NESTED_MEMBERS: Fixture = Fixture::new("reflection/nested_members");

/// The site every case's node sits at.
const AT: &str = "probe";

/// A case of the family: a probe, and the entry points it runs or reads.
pub struct ApiProbes {
    name: &'static str,
    fixture: Fixture,
    probe: ApiProbe,
    entries: &'static [&'static str],
}

/// The entry points of the chain.
const CHAIN: &[&str] = &["apr_words", "apr_rect", "apr_colour", "apr_texels"];

/// The family.
pub fn all() -> [ApiProbes; 16] {
    let case = |name, probe, entries| ApiProbes {
        name,
        fixture: FIXTURE,
        probe,
        entries,
    };
    [
        case(FENCES, ApiProbe::Fences(Encoders::OfOne), CHAIN),
        case(FENCES_ACROSS, ApiProbe::Fences(Encoders::OfTheirOwn), CHAIN),
        case(
            STAGE_BARRIERS,
            ApiProbe::StageBarriers(Encoders::OfOne),
            CHAIN,
        ),
        case(
            STAGE_BARRIERS_ACROSS,
            ApiProbe::StageBarriers(Encoders::OfTheirOwn),
            CHAIN,
        ),
        case(COMPUTE_PASSES, ApiProbe::ComputePasses, &["apr_words"]),
        case(QUEUE_FORMS, ApiProbe::QueueForms, &["apr_words"]),
        case(LISTENERS, ApiProbe::Listeners, &["apr_words"]),
        case(
            ARGUMENTS,
            ApiProbe::Arguments,
            &["apr_arguments", "apr_vertex", "apr_fragment"],
        ),
        case(
            LIBRARY_REFLECTION,
            ApiProbe::LibraryReflection,
            &["apr_arguments", "apr_vertex", "apr_fragment"],
        ),
        case(EXECUTION_WIDTH, ApiProbe::ExecutionWidth, &["apr_width"]),
        case(DEVICE_QUERIES, ApiProbe::DeviceQueries, &["apr_words"]),
        case(
            FUNCTION_HANDLERS,
            ApiProbe::FunctionHandlers,
            &["apr_constant"],
        ),
        ApiProbes {
            fixture: NESTED_MEMBERS,
            ..case(DEVICE_AND_TYPES, ApiProbe::DeviceAndTypes, &[NESTED])
        },
        case(HANDLER_COMMITS, ApiProbe::HandlerCommits, &["apr_words"]),
        case(MODIFIED_RANGES, ApiProbe::ModifiedRanges, &["apr_words"]),
        case(HANDLER_RELEASES, ApiProbe::HandlerReleases, &["apr_words"]),
    ]
}

impl ApiProbes {
    /// The numbers the probe runs with, beside its functions.
    fn numbers(&self) -> Vec<u64> {
        match self.probe {
            ApiProbe::Fences(_) | ApiProbe::StageBarriers(_) => {
                let words = (0..FRAMES).flat_map(|frame| chain_words(frame).map(u64::from));
                words.chain([u64::from(SIDE)]).collect()
            }
            ApiProbe::ComputePasses => STEPS.as_flattened().iter().map(|&n| n.into()).collect(),
            ApiProbe::QueueForms => vec![QUEUE_MAX.into(), WORDS as u64],
            ApiProbe::Listeners => [HELD_AT, ASKED_REACHED, ASKED_OF_THE_GPU, GPU_SIGNALS]
                .into_iter()
                .chain(ASKED_TOGETHER)
                .chain([HOST_SETS, NEVER_REACHED])
                .collect(),
            ApiProbe::DeviceQueries => SAMPLE_COUNTS.map(u64::from).to_vec(),
            ApiProbe::FunctionHandlers => vec![ADDED.into(), WORDS as u64],
            ApiProbe::ModifiedRanges => vec![MANAGED_BYTES, CHANGED.start, CHANGED.end],
            ApiProbe::HandlerCommits => vec![WORDS as u64],
            ApiProbe::HandlerReleases => vec![WORDS as u64, RELEASES as u64],
            ApiProbe::Arguments
            | ApiProbe::LibraryReflection
            | ApiProbe::ExecutionWidth
            | ApiProbe::DeviceAndTypes => Vec::new(),
        }
    }
}

impl Case for ApiProbes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        self.fixture.shaders(self.entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture.inputs()?;
        let numbers: Vec<u8> = (self.numbers().iter())
            .flat_map(|number| number.to_le_bytes())
            .collect();
        inputs.push(Input::bytes("numbers", &numbers));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture.library(side, sites, "library")?;
        match side.api_probe(self.probe, library) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}

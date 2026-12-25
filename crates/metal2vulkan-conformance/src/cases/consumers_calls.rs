//! What a program sees of calls metal2vulkan-runtime does not have, which are left to the program
//! that uses it ([`crate::consumers_calls`]): Metal's answers, for whoever implements them. The
//! runtime's side of each case is a refusal the ledger holds.
//!
//! | case | what it holds |
//! |---|---|
//! | [`FAMILIES`] | what one answer of a device says of the others: an Apple, Common or Metal family holds the ones below it; what every device of family Mac2, Apple6 or Apple7 answers of its feature queries; the least a limit is; `currentAllocatedSize` rises by a buffer's length; `MTLCopyAllDevices` lists the default device once |
//! | [`RESIDENCY`] | a residency set's count, members and size through adds, a second add of a member, removes and commits, and a kernel that reads a buffer by its address alone, made resident by its queue's set, its command buffer's set, or a set of the buffer's heap |
//! | [`ERRORS`] | the domain and the code of a refused source, a missing file, bytes that are no library, a function the library lacks, a function constant of another type or of none, an argument whose index no constant decides, two arguments at one index, a dynamic library of an executable one, an archive and a dynamic library at no file; and that a pipeline refused for its archives or its stages comes with an error, whose domain is the driver's own |
//! | [`SOURCE_OPTIONS`] | what a kernel compiled by `newLibraryWithSource:options:error:` tells of its options: a macro's value, a macro not given, the language version, and a call into the dynamic library `libraries` names |
//! | [`LIBRARY_URLS`] | `newLibraryWithURL:error:` opens the file at the URL's path, whatever the scheme, one of none and a path of a percent-encoded space included |
//! | [`PURGED`] | `setPurgeableState:` of a buffer and a texture of 1 MiB through `Empty` and back to `NonVolatile`: the state each call answers, and what a copy reads of the words written after |
//! | [`ROUNDING`] | private: `supportsTextureWriteRoundingMode:`, and the half floats a colour attachment and a texture write store under each mode the device takes: the default rounds toward zero, mode 2 to the nearest even |
//! | [`STITCHED`] | `newLibraryWithStitchedDescriptor:error:` of a graph of three calls of two `[[stitchable]]` functions, whose function a kernel calls by name |
//! | [`COUNTERS`] | the timestamp counter set, and the timestamps of two passes, the second reading what the first wrote, sampled where the device samples: each pass ends no earlier than it starts, the second starts and ends no earlier than the first, a later command buffer's blit resolves what the host reads, and `sampleTimestamps:gpuTimestamp:` does not fall |
//! | [`SUBMISSION`] | private: `commitAndWaitUntilSubmitted` returns with its buffer committed; `finish` returns with every committed buffer complete and its handler run; `setCompletionQueue:` names the dispatch queue the handlers run on; and `encodeSignalEventScheduled:value:` has signalled its event before the buffer's scheduled handler runs |
//! | [`PRIORITIES`] | private: a queue's `getGPUPriority` and `getBackgroundGPUPriority` as made and after each setter, and its work completes under each |
//! | [`STATE_MEMBER`] | a depth-stencil state's place in a kernel's reflection, and the buffer beside it, which the kernel reads whether the state is set, nil or left out |
//! | [`PURGEABLE_KINDS`] | what each `setPurgeableState:` answers of a buffer over the program's own pages, a texture's view, a texture over a buffer and an indirect command buffer, through `Volatile` and `Empty` |
//! | [`ARCHIVED`] | a stitched library is found in a binary archive by its graph and its functions, in either order; a graph of another name, other arguments or another attribute is missed, and so is every one before the add, each with an error |
//! | [`PROGRESS`] | what a compute descriptor answers of `forwardProgressUsage`, `contentionRelief` and `optimizeForPersistentKernel` as made, set and reset; what a pipeline of each answers of its progress, and the words it writes, which are the same |
//! | [`DRAWABLE`] | private: `isFramebufferOnly` and `isDrawable` of a texture over a surface as its descriptor's private setters say, and of its views, which answer their texture's |
//! | [`LINEAR_ARRAY`] | private: where the slices of a 2D array over a buffer lie, each behind the rows of the one before, rounded up to 128 bytes, whatever `bytesPerImage` says; written by the host and read by a blit, whole and through a view of one slice |
//! | [`FUNCTION_ARRAY`] | private: a library of two functions names both and hands out the very functions it was given, refuses a name it lacks and one name twice, and is no file |
//! | [`ARCHITECTURE`] | private: a device answers one architecture object, of a CPU type |
//! | [`SURFACE_ORDER`] | private: once `commitAndWaitUntilSubmitted` of a queue's command buffer returned, another queue's command buffer reads through another texture of the same surface what the first one wrote |
//! | [`DESCRIPTORS`] | function constants set, reset and set again, by what a kernel tells of them; a stage-in descriptor's attribute, layout and index fields, and a pipeline's buffer, as made, set by a whole object, with that object changed after, set to nil and reset; and the data type each type of a reflection answers |
//! | [`NAMES`] | the device and the label of a fence and of a depth-stencil state, as made and named; and `programmableSamplePositionsSupported` |
//! | [`SURFACE_CELLS`] | which textures an Apple GPU makes over a surface and which it answers nil: compressed formats, two-plane formats of an odd side read, drawn into and written, over a surface of one plane and either plane of two; the shapes that end a process are left out |
//! | [`PLACES`] | `bufferOffset`, `bufferBytesPerRow`, `iosurfacePlane`, `buffer` and `rootResource` of a texture over a buffer, one over a surface's second plane, one of its own memory, and a view of each; private: `numFaces`, and `isCompressed` of the two over memory of another object |
//! | [`DESCRIBED`] | `commandBufferWithDescriptor:`: what a descriptor answers as made, and what a buffer answers of its `retainedReferences` and `errorOptions`, whatever the descriptor is set to later; and `blitCommandEncoderWithDescriptor:`, by the words it copies |
//! | [`BY_HANDLER`] | `newLibraryWithSource:options:completionHandler:` and `newLibraryWithStitchedDescriptor:completionHandler:` call their handler once, with a library or an error; a source that compiles with a warning gives no error |
//! | [`LIBRARY_PLACES`] | `newLibraryWithFile:error:` and `newDefaultLibraryWithBundle:error:`, of a file and a bundle that are there and that are not; and `newArgumentEncoderWithBufferBinding:`, which encodes as the function's own encoder does |
//! | [`DRAWABLES`] | a `CAMetalLayer` in no window: its drawables' textures, numbers and texels, presented by each of three calls of a command buffer and by the drawable itself; and three held at once, of another size |
//! | [`ALIASED`] | private: which resources of one heap, of another and of none answer `doesAliasResource:`, a view and a texture over a buffer's bytes among them, the forms over a list, and `isAliasable` before and after `makeAliasable`; and `isPurgeable` through each state |
//! | [`SWITCHES`] | private: `setExecutionEnabled:` and `setSkipRender:` of a queue, by what each of five command buffers wrote, counted, copied and signalled. With execution off, a buffer committed meanwhile completes, runs nothing and signals nothing, whenever it was made; with rendering skipped, one made meanwhile completes and signals, and none of its passes run, its blits and its kernel's among them, whenever it is committed |
//! | [`HELD`] | private: a buffer of `commitAndHold` waits for the queue's next commit; `encodeWaitForEvent:value:timeout:` of values that are reached; an event's `enableBarrier`; and `newSharedEventWithMachPort:` of a shared event's `eventPort`, which is the same event through another object, by the host, a signal and a wait |
//! | [`VIEW_INDEX`] | private: a texture's views made with `resourceIndex:` 0 are those of the public forms |
//! | [`RATE_RESET`] | private: a rate map's `minFactor` is its descriptor's; `resetUsingDescriptor:` gives it another screen and other rates, and leaves its label and its least factor |
//! | [`FUNCTION_SAYS`] | private: `renderTargetArrayIndexType`, `returnType`, which only a stitchable function names, `bitCodeHash` and `reflectionWithOptions:` of a function of each kind |
//! | [`STORED_POSITIONS`] | samples at the program's positions, stored with `setColorStoreActionOptions:atIndex:` and without, and resolved by a later pass |
//! | [`TWO_PLANES`] | which textures of a two-plane format an Apple GPU makes in memory of its own, of the device and of a private heap: those of the extended-range formats and no Y'CbCr one, nor of the unspecialized format |
//!
//! A residency set's label is not told: Metal's documentation gives it the descriptor's, and an
//! Apple GPU's set answers nil. The order of `allAllocations` is each run's own.

use crate::case::{Abort, Case, Input, MetalSource, Side};
use crate::consumers_calls::{rounded_texels, ConsumersCall, COUNT, STEP, VERSIONS, WORDS};
use crate::recording::ShaderRef;
use crate::transcript::{Node, Observed, Sites};

pub const FAMILIES: &str = "device-families-and-limits";
pub const RESIDENCY: &str = "residency-set-bookkeeping";
pub const ERRORS: &str = "error-domains-and-codes";
pub const SOURCE_OPTIONS: &str = "library-source-options";
pub const LIBRARY_URLS: &str = "library-urls-of-every-scheme";
pub const PURGED: &str = "purgeable-contents-taken-back";
pub const STITCHED: &str = "stitched-function";
pub const COUNTERS: &str = "counter-samples-of-two-passes";
pub const SUBMISSION: &str = "private-queue-submission";
pub const PRIORITIES: &str = "private-queue-priorities";
pub const ROUNDING: &str = "private-texture-write-rounding";
pub const STATE_MEMBER: &str = "argument-buffer-depth-stencil-state";
pub const PURGEABLE_KINDS: &str = "purgeable-states-of-other-kinds";
pub const ARCHIVED: &str = "stitched-library-in-an-archive";
pub const PROGRESS: &str = "compute-progress-and-relief";
pub const DRAWABLE: &str = "private-drawable-textures";
pub const LINEAR_ARRAY: &str = "private-linear-array-over-buffer";
pub const FUNCTION_ARRAY: &str = "private-function-array-library";
pub const ARCHITECTURE: &str = "private-target-architecture";
pub const SURFACE_ORDER: &str = "private-surface-of-two-queues";
pub const DESCRIPTORS: &str = "descriptors-set-by-object-and-reset";
pub const NAMES: &str = "fence-and-depth-state-names";
pub const SURFACE_CELLS: &str = "textures-an-apple-gpu-makes-over-a-surface";
pub const PLACES: &str = "what-a-texture-says-of-its-memory";
pub const DESCRIBED: &str = "command-buffers-of-a-descriptor";
pub const BY_HANDLER: &str = "libraries-made-with-a-handler";
pub const LIBRARY_PLACES: &str = "libraries-of-a-file-and-a-bundle";
pub const DRAWABLES: &str = "drawables-of-a-layer-in-no-window";
pub const ALIASED: &str = "private-aliasing-of-heap-resources";
pub const SWITCHES: &str = "private-queue-that-runs-nothing";
pub const HELD: &str = "private-held-commits-and-event-waits";
pub const VIEW_INDEX: &str = "private-view-at-a-resource-index";
pub const RATE_RESET: &str = "private-rate-map-set-again";
pub const FUNCTION_SAYS: &str = "private-answers-of-a-function";
pub const STORED_POSITIONS: &str = "samples-stored-with-their-positions";
pub const TWO_PLANES: &str = "two-plane-textures-an-apple-gpu-makes";

/// The site every case's node sits at.
const AT: &str = "call";

/// A case of the family.
pub struct ConsumersCalls {
    name: &'static str,
    call: ConsumersCall,
}

/// The family.
pub fn all() -> [ConsumersCalls; 36] {
    [
        (FAMILIES, ConsumersCall::FamiliesAndLimits),
        (RESIDENCY, ConsumersCall::ResidencySet),
        (ERRORS, ConsumersCall::Errors),
        (SOURCE_OPTIONS, ConsumersCall::SourceOptions),
        (LIBRARY_URLS, ConsumersCall::LibraryUrls),
        (PURGED, ConsumersCall::PurgeableContents),
        (ROUNDING, ConsumersCall::WriteRounding),
        (STITCHED, ConsumersCall::StitchedFunction),
        (COUNTERS, ConsumersCall::CounterSamples),
        (SUBMISSION, ConsumersCall::Submission),
        (PRIORITIES, ConsumersCall::QueuePriorities),
        (STATE_MEMBER, ConsumersCall::DepthStencilMember),
        (PURGEABLE_KINDS, ConsumersCall::PurgeableKinds),
        (ARCHIVED, ConsumersCall::StitchedInArchive),
        (PROGRESS, ConsumersCall::ProgressAndRelief),
        (DRAWABLE, ConsumersCall::DrawableTextures),
        (LINEAR_ARRAY, ConsumersCall::LinearArray),
        (FUNCTION_ARRAY, ConsumersCall::FunctionArray),
        (ARCHITECTURE, ConsumersCall::TargetArchitecture),
        (SURFACE_ORDER, ConsumersCall::SurfaceOfTwoQueues),
        (DESCRIPTORS, ConsumersCall::DescriptorObjects),
        (NAMES, ConsumersCall::ObjectNames),
        (SURFACE_CELLS, ConsumersCall::SurfaceCells),
        (PLACES, ConsumersCall::TexturePlaces),
        (DESCRIBED, ConsumersCall::DescribedCommandBuffers),
        (BY_HANDLER, ConsumersCall::LibrariesByHandler),
        (LIBRARY_PLACES, ConsumersCall::LibraryPlaces),
        (DRAWABLES, ConsumersCall::LayerDrawables),
        (ALIASED, ConsumersCall::AliasedResources),
        (SWITCHES, ConsumersCall::QueueSwitches),
        (HELD, ConsumersCall::HeldAndTimed),
        (VIEW_INDEX, ConsumersCall::ViewAtAnIndex),
        (RATE_RESET, ConsumersCall::RateMapReset),
        (FUNCTION_SAYS, ConsumersCall::FunctionAnswers),
        (STORED_POSITIONS, ConsumersCall::StoredPositions),
        (TWO_PLANES, ConsumersCall::TwoPlaneTextures),
    ]
    .map(|(name, call)| ConsumersCalls { name, call })
}

impl Case for ConsumersCalls {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Ok(Vec::new())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs: Vec<Input> = (self.call.sources().iter().enumerate())
            .map(|(at, source)| match at {
                0 => Input::bytes("source", source.as_bytes()),
                _ => Input::bytes(format!("source-{}", at + 1), source.as_bytes()),
            })
            .collect();
        let numbers: Vec<u8> = (STEP
            .into_iter()
            .chain([WORDS as u32, COUNT])
            .chain(VERSIONS))
        .flat_map(u32::to_le_bytes)
        .collect();
        inputs.push(Input::bytes("numbers", &numbers));
        if self.call == ConsumersCall::WriteRounding {
            let texels: Vec<u8> = (rounded_texels().into_iter())
                .flat_map(u32::to_le_bytes)
                .collect();
            inputs.push(Input::bytes("texels", &texels));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match side.consumers_call(self.call) {
            Ok(facts) => sites.push(facts.node(AT)),
            Err(failure) => sites.push(Node::leaf(AT, Observed::value(failure.recorded()))),
        }
        Ok(())
    }
}

//! Probes of Metal's own objects: programs of a few calls whose answers are the words a kernel
//! wrote, the values a handler was handed and what an object says of itself.
//!
//! A probe is a host program over the queue, the encoders, the events and the libraries that no
//! list of steps in [`crate::case::Side`] states, so each side writes it out ([`ApiProbe`]) and
//! answers it as [`Facts`], under the names it states. The two sides state the same names: a name
//! one of them leaves out is a site of the comparison with one answer.
//!
//! Every probe's work is a few threads or an 8x8 target, no shader loops, and every wait a probe
//! makes has a bound ([`BOUND`]).

use crate::event_orders::Status;
use crate::function_bindings::BindingFacts;
use crate::transcript::{ByteLayout, Element, Node, NodeName, Observed, Value};
use std::time::Duration;

/// The longest a probe waits for a call or a handler its answer says came: ten seconds, so a loaded
/// machine does not turn one that came into one that did not.
pub const BOUND: Duration = Duration::from_secs(10);

/// How long a call must stay unanswered to count as blocked, and a handler uncalled as not called.
pub const SETTLING: Duration = Duration::from_millis(300);

/// The probes, one a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApiProbe {
    /// A kernel writes a rectangle and a colour, a pass draws them, a kernel reads the target's
    /// texels and a blit copies them out, all through untracked resources that one fence a step
    /// orders.
    Fences(Encoders),
    /// The same steps, ordered by `barrierAfterQueueStages:beforeStages:` alone.
    StageBarriers(Encoders),
    /// Three dispatches, each reading what the one before wrote, in an encoder of each kind of
    /// compute pass descriptor.
    ComputePasses,
    /// A queue made from a descriptor, a command buffer of unretained references, and one encoded
    /// and dropped uncommitted.
    QueueForms,
    /// Blocks a shared event calls at values the host or the GPU reached.
    Listeners,
    /// A pipeline's arguments through the reflection's deprecated `MTLArgument`s.
    Arguments,
    /// A library's functions reflected without a pipeline.
    LibraryReflection,
    /// A pipeline's `threadExecutionWidth` against what its kernel reads.
    ExecutionWidth,
    /// Device queries whose answers hold on every GPU.
    DeviceQueries,
    /// Device queries whose answers each GPU gives of itself, and what each type object of a
    /// kernel's argument buffer says it is.
    DeviceAndTypes,
    /// Functions made through completion handlers.
    FunctionHandlers,
    /// Work a completed handler commits.
    HandlerCommits,
    /// The ranges `didModifyRange:` names of a Managed buffer.
    ModifiedRanges,
    /// A queue and a pipeline state whose last references a completed handler lets go, beside a
    /// second queue's work that waits for it and a listener behind that.
    HandlerReleases,
}

/// Where a chain's encoders lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoders {
    /// All in one command buffer.
    OfOne,
    /// Each in a command buffer of its own, committed in order.
    OfTheirOwn,
}

/// The words of a chain's kernel input, a frame: the rectangle's corners and its colour, as the
/// bits of eight floats. Every channel is a whole number of 255ths, so the target's bytes are exact
/// on every GPU.
pub fn chain_words(frame: usize) -> [u32; 8] {
    let floats: [f32; 8] = match frame {
        // The left half in red and a fifth of blue, then the lower right quarter in green.
        0 => [-1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.2, 1.0],
        _ => [0.0, -1.0, 1.0, 0.0, 0.0, 1.0, 0.4, 0.6],
    };
    floats.map(f32::to_bits)
}

/// The frames a chain draws, each over the same fences and the same resources.
pub const FRAMES: usize = 2;

/// The side of a chain's target, in pixels, and the words its texels take.
pub const SIDE: u32 = 8;
pub const TEXEL_WORDS: usize = (SIDE * SIDE) as usize;

/// The threads of the probes' plain kernels, and the words each of their buffers holds.
pub const WORDS: usize = 64;

/// `count` words from `first`, each 7 above the one before.
pub fn ramp(first: u32, count: usize) -> Vec<u32> {
    (first..).step_by(7).take(count).collect()
}

/// The factor and the addend of each dispatch of [`ApiProbe::ComputePasses`].
pub const STEPS: [[u32; 2]; 3] = [[3, 1], [5, 2], [7, 3]];

/// The most command buffers the queue of [`ApiProbe::QueueForms`] is made for.
pub const QUEUE_MAX: u32 = 2;

/// The value [`ApiProbe::Listeners`]'s event holds before any listener asks, the values its
/// listeners ask for, and the values the GPU signals and the host sets.
pub const HELD_AT: u64 = 3;
pub const ASKED_REACHED: u64 = 2;
pub const ASKED_OF_THE_GPU: u64 = 5;
pub const GPU_SIGNALS: u64 = 6;
pub const ASKED_TOGETHER: [u64; 3] = [7, 8, 8];
pub const HOST_SETS: u64 = 9;
pub const NEVER_REACHED: u64 = 100;

/// The functions whose bindings are read, of the fixture `api_probes`.
pub const KERNEL: &str = "apr_arguments";
pub const DRAWING: [&str; 2] = ["apr_vertex", "apr_fragment"];

/// The kernel whose argument buffer [`ApiProbe::DeviceAndTypes`] walks, of the fixture
/// `reflection/nested_members`, and the buffer's name.
pub const NESTED: &str = "reflection_nested_members";
pub const NESTED_BUFFER: &str = "args";

/// The value [`ApiProbe::FunctionHandlers`] gives the kernel's constant.
pub const ADDED: u32 = 41;

/// The queues [`ApiProbe::HandlerReleases`] makes and lets go, one after another.
pub const RELEASES: usize = 4;

/// The bytes of [`ApiProbe::ModifiedRanges`]'s buffer, and the range changed after the GPU read it.
pub const MANAGED_BYTES: u64 = 4 * WORDS as u64;
pub const CHANGED: std::ops::Range<u64> = 32..96;

/// The sample counts [`ApiProbe::DeviceQueries`] asks for whose answer is one on every Mac GPU: 2
/// and 8 are the GPU's own.
pub const SAMPLE_COUNTS: [u32; 9] = [0, 1, 3, 4, 5, 6, 7, 16, 64];

/// A probe's answers, in the order it took them.
#[derive(Clone, Debug, Default)]
pub struct Facts(Vec<Node>);

impl Facts {
    /// No answer yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// The answers as one node.
    pub fn node(self, name: impl Into<NodeName>) -> Node {
        Node::branch(name, self.0)
    }

    /// One more node.
    #[must_use]
    pub fn with(mut self, node: Node) -> Self {
        self.0.push(node);
        self
    }

    /// One more value.
    pub fn value(self, name: impl Into<NodeName>, value: Value) -> Self {
        self.with(Node::leaf(name, Observed::value(value)))
    }

    pub fn truth(self, name: impl Into<NodeName>, value: bool) -> Self {
        self.value(name, Value::Bool(value))
    }

    pub fn count(self, name: impl Into<NodeName>, value: u64) -> Self {
        self.value(name, Value::Uint(value))
    }

    /// Words a kernel or a blit wrote.
    pub fn words(self, name: impl Into<NodeName>, words: &[u32]) -> Self {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.bytes(name, bytes)
    }

    /// The same, as bytes.
    pub fn bytes(self, name: impl Into<NodeName>, bytes: Vec<u8>) -> Self {
        let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U32);
        self.with(Node::leaf(name, Observed::bytes(bytes, layout)))
    }

    /// A function's bindings, each at its place in the list.
    pub fn bindings(self, name: &str, bindings: &[BindingFacts]) -> Self {
        let mut facts = self.count(format!("{name}/count"), bindings.len() as u64);
        for (at, binding) in bindings.iter().enumerate() {
            facts = facts.with(binding.node(format!("{name}/{at}")));
        }
        facts
    }

    /// What a kernel's threads read of their SIMD groups, four words a thread
    /// (`threads_per_simdgroup`, `simdgroups_per_threadgroup`, `thread_index_in_simdgroup`,
    /// `simdgroup_index_in_threadgroup`), against the pipeline's `threadExecutionWidth`, in one
    /// threadgroup of twice that width. The width itself is each GPU's own, so what is told is
    /// what holds whatever it is.
    pub fn width(self, width: u32, words: &[u32]) -> Self {
        let threads: Vec<[u32; 4]> = words.as_chunks::<4>().0.to_vec();
        let mut places: Vec<(u32, u32)> = threads.iter().map(|t| (t[3], t[2])).collect();
        places.sort_unstable();
        let whole: Vec<(u32, u32)> = (0..2)
            .flat_map(|group| (0..width).map(move |lane| (group, lane)))
            .collect();
        self.truth("width-is-a-power-of-two", width.is_power_of_two())
            .truth(
                "every-thread-reads-the-width",
                threads.iter().all(|t| t[0] == width),
            )
            .truth(
                "every-thread-reads-two-simd-groups",
                threads.iter().all(|t| t[1] == 2),
            )
            .truth("each-place-is-one-threads", places == whole)
    }
}

/// What [`ApiProbe::Listeners`] heard: the listener called for the value already reached and for the
/// one the GPU signalled, each with its place among the listeners and the value it was handed; the
/// ones a single host set called, in the order they were asked; whether one more was called; and
/// the event's value at the end.
pub fn listened(
    alone: [Option<(usize, u64)>; 2],
    status: Status,
    together: &[Option<(usize, u64)>],
    after: bool,
    signaled: u64,
) -> Facts {
    let mut facts = Facts::new().value("signalling/status", status.value());
    let names = ["already-reached", "reached-by-the-gpu"].map(str::to_owned);
    let passed = (0..together.len()).map(|at| format!("passed-by-the-host/{at}"));
    let heard = alone.iter().chain(together);
    for (place, (name, heard)) in names.into_iter().chain(passed).zip(heard).enumerate() {
        facts = facts.truth(
            format!("{name}/called"),
            heard.is_some_and(|(at, _)| at == place),
        );
        if let Some((_, value)) = heard {
            facts = facts.count(format!("{name}/handed"), *value);
        }
    }
    (facts.truth("one-more-called", after)).count("signaled-value", signaled)
}

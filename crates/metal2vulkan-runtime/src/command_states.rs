//! What the CPU sets of the commands of an indirect command buffer that no record holds: each
//! command's pipeline state, of a buffer made without `inheritPipelineState`
//! (`-[MTLIndirectRenderCommand setRenderPipelineState:]`,
//! `-[MTLIndirectComputeCommand setComputePipelineState:]`), the primitive type its draw names, its
//! barrier (`setBarrier`), and of a dispatch what its kernel's pipeline is made for
//! ([`Dispatched`]).
//!
//! A graphics pipeline a command would name lies in an indirect execution set, which few drivers
//! offer, and a primitive topology in none. The CPU sets them all, so the buffer keeps them here,
//! by command, and an execution draws the range as runs of neighbouring commands alike in them,
//! each an execution of its own (`RenderCommandEncoder::execute_commands_in_buffer`), and a command
//! with a barrier begins one. Where a strip's indices lie is kept here too, as an execution of
//! indexed strips binds their index buffer itself ([`StripIndices`]). Commands of triangles that
//! inherit the encoder's state are one run, for which nothing is kept.
//!
//! Where a function gave a command an indexed strip, or copied one, its record alone says where the
//! indices lie, as its record alone says which state a function gave it: the CPU reads both before
//! the execution is recorded ([`CommandStates::read_first`], `crate::render_encoder::chosen_states`).
//!
//! The runs are the ones the commands had when the execution was encoded, where Metal reads each
//! command as the GPU reaches it. So a command that a command buffer executes, copies or copies over
//! keeps what it had there until that command buffer is committed and waits for nothing the program
//! has not done yet, as an event's value that the host has not set and no command buffer that can
//! run signals ([`Uncommitted::may_follow`]): setting another is refused
//! ([`IndirectCommandsKind::StateAfterExecution`]), as is what a function or a blit gives it. A
//! blit's copy gives its commands what their sources hold as it is encoded, for what is encoded
//! after it. An execution of dispatches over a command that holds none reads the commands at the
//! commit instead (`crate::deferred`), and until then each may change.
//!
//! A function names a draw's primitive type too, and which command it gives one only the GPU knows.
//! So a buffer keeps the types functions may give its commands ([`Types`]), and a run of commands
//! that may be of several says so ([`Run::types`]): each is drawn under every one, of which its
//! record counts its own alone.
//!
//! Commands of a buffer of dispatches go in runs too
//! (`ComputeCommandEncoder::execute_commands_in_buffer`), of neighbours whose kernel's pipeline is
//! one: each keeps its own. A run's commands may run at once, as Metal's do, and so may two runs of
//! which the second begins with no barrier. What functions encode of them that no record holds
//! (`crate::command_functions`) is kept once, for all of them.

use std::cmp::Reverse;
use std::ops::{Deref, Range};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use metal2vulkan::metal::{IndexType, PrimitiveType};

use crate::command_functions::{Encoded, Types};
use crate::device::{lock, Core};
use crate::error::{Error, Gap, IndirectCommandsKind};
use crate::memory::Block;
use crate::pipeline::ComputePipelineState;
use crate::render::RenderPipelineState;

/// The least reads a buffer's list holds before it is swept ([`States::reads`]).
const SWEEP: usize = 16;

/// What a command buffer holds from its first execution or copy of commands until its commit ends
/// it, or its drop does. Of one that what is committed by then does not let run, the submit thread
/// holds it on, until the command buffer goes to the GPU
/// ([`WorkState::commit`](crate::submit::WorkState::commit)).
pub(crate) struct Uncommitted {
    pub(crate) running: Arc<Running>,
    /// The device it is made on, whose submit thread it goes to.
    core: Weak<Core>,
    /// Its queue's number and its command buffer's: their addresses, which live as long as this
    /// does.
    pub(crate) queue: usize,
    pub(crate) owner: usize,
    /// How many events' values the commands it records now wait for.
    waits: AtomicU32,
    committed: AtomicBool,
}

impl Uncommitted {
    /// That of the command buffer that `owner` numbers, of the queue that `queue` does, whose
    /// commands wait for `waits` events' values so far.
    pub(crate) fn new(
        core: Weak<Core>,
        (queue, owner): (usize, usize),
        waits: u32,
    ) -> Arc<Uncommitted> {
        Arc::new(Uncommitted {
            running: Arc::new(Running),
            core,
            queue,
            owner,
            waits: AtomicU32::new(waits),
            committed: AtomicBool::new(false),
        })
    }

    /// One of no device, of the queue `queue` numbers.
    #[cfg(test)]
    pub(crate) fn of(queue: usize) -> Arc<Uncommitted> {
        Uncommitted::new(Weak::new(), (queue, 0), 0)
    }

    /// The commands recorded from here on wait for `waits` events' values.
    pub(crate) fn waits_for(&self, waits: u32) {
        self.waits.store(waits, Ordering::Relaxed);
    }

    /// How many events' values all of them wait for.
    pub(crate) fn waits(&self) -> u32 {
        self.waits.load(Ordering::Relaxed)
    }

    /// The command buffer is committed.
    pub(crate) fn commits(&self) {
        self.committed.store(true, Ordering::Release);
    }

    /// Whether the GPU may still reach the command buffer's commands behind its first `waits`
    /// events' values after what `by` records now: always before its commit, and from then on as the
    /// program's calls so far leave it
    /// ([`WorkState::may_follow`](crate::submit::WorkState::may_follow)), which the time the GPU takes
    /// does not change. With no `by`, the CPU does it now: they do where they wait for what the
    /// program has yet to set or commit ([`WorkState::held`](crate::submit::WorkState::held)).
    fn may_follow(&self, waits: u32, by: Option<&Uncommitted>) -> bool {
        if !self.committed.load(Ordering::Acquire) {
            return true;
        }
        self.core.upgrade().is_some_and(|core| {
            let work = core.work.lock();
            match by {
                Some(by) => work.may_follow(self, waits, by),
                None => work.held(self, waits),
            }
        })
    }
}

/// What the record of a command buffer that lets something write commands holds until it retires, or
/// its drop frees it.
pub(crate) struct Running;

/// Commands a command buffer reads, or copies over.
struct Read {
    by: Weak<Uncommitted>,
    range: Range<u32>,
    /// Whether it reads them.
    reads: bool,
    /// How many events' values it waited for before it did last.
    waits: u32,
}

/// The bytes of a `VkBuffer` one index buffer binding reaches from its offset, a multiple of them:
/// 2^31 indices of 16 bits, so a command's first index lies below that in it.
const BOUND: u64 = 1 << 32;

/// Where the indices of an indexed strip lie: what an execution of it binds as its index buffer.
///
/// The all-ones index of its type restarts a strip. Vulkan names that index by the type
/// `vkCmdBindIndexBuffer` was given
/// (`VkPipelineInputAssemblyStateCreateInfo::primitiveRestartEnable`), and an index buffer token is
/// that call with the type the token holds ("Tokenized Command Processing"). RADV (Mesa 26.3.2)
/// takes the index from the last call outside the commands, and before GFX11 restarts no strip of a
/// command layout with such a token. So an execution of indexed strips has no token and reads the
/// index buffer bound before it, and its commands have one in common: each one's draw starts at its
/// own first index there ([`StripIndices::of`]).
///
/// A command's strip whose index buffer is gone draws nothing.
#[derive(Clone)]
pub(crate) struct StripIndices {
    index_type: IndexType,
    lie: Lie,
    /// The offset in the `VkBuffer` that it is bound at: a multiple of [`BOUND`] in a block's.
    at: u64,
}

/// What the indices of a strip lie in.
#[derive(Clone)]
enum Lie {
    /// The block the GPU reads them in, which the CPU's call named. Held weakly: Metal keeps no
    /// command's buffers.
    Block(Weak<Block>),
    /// The buffer their address in a command's record lies in, as the CPU read it for the one
    /// execution being recorded (`crate::memory::Reached`).
    Reached(vk::Buffer),
}

impl StripIndices {
    /// Those whose block is gone, which draw nothing.
    const GONE: StripIndices = StripIndices {
        index_type: IndexType::UInt16,
        lie: Lie::Block(Weak::new()),
        at: 0,
    };

    /// Those of type `index_type` from byte `place` of `block`'s `VkBuffer` on, a multiple of their
    /// size; and the first index of a draw of them.
    pub(crate) fn of(index_type: IndexType, block: Weak<Block>, place: u64) -> (StripIndices, u32) {
        let size = match index_type {
            IndexType::UInt16 => 2,
            IndexType::UInt32 => 4,
        };
        let at = place - place % BOUND;
        let indices = StripIndices {
            index_type,
            lie: Lie::Block(block),
            at,
        };
        // Below 2^31: `BOUND` holds as many of the smaller indices.
        (indices, ((place - at) / size) as u32)
    }

    /// Those of type `index_type` that a command's record names, `buffer` bound at its byte `at`.
    pub(crate) fn reached(index_type: IndexType, buffer: vk::Buffer, at: u64) -> StripIndices {
        StripIndices {
            index_type,
            lie: Lie::Reached(buffer),
            at,
        }
    }

    /// What tells its binding from another of the same block: the index type and the offset.
    #[cfg(test)]
    pub(crate) fn binding(&self) -> (IndexType, u64) {
        (self.index_type, self.at)
    }

    /// The block the CPU's call named; none where it is gone, or a record names the indices.
    pub(crate) fn block(&self) -> Option<Arc<Block>> {
        match &self.lie {
            Lie::Block(block) => block.upgrade(),
            Lie::Reached(_) => None,
        }
    }

    /// What `vkCmdBindIndexBuffer` takes for them; none where the block is gone.
    pub(crate) fn bound(&self) -> Option<(vk::Buffer, u64, vk::IndexType)> {
        let buffer = match self.lie {
            Lie::Block(_) => self.block()?.memory.range(0).0,
            Lie::Reached(buffer) => buffer,
        };
        let ty = metal2vulkan::metal::state::index_type(self.index_type);
        Some((buffer, self.at, vk::IndexType::from_raw(ty.as_raw())))
    }
}

impl PartialEq for StripIndices {
    /// Whether one binding reads both.
    fn eq(&self, other: &StripIndices) -> bool {
        let same = match (&self.lie, &other.lie) {
            (Lie::Block(own), Lie::Block(other)) => own.ptr_eq(other),
            (Lie::Reached(own), Lie::Reached(other)) => own == other,
            _ => false,
        };
        same && (self.index_type, self.at) == (other.index_type, other.at)
    }
}

/// What a command's draw assembles.
#[derive(Clone, PartialEq)]
pub(crate) struct Primitives {
    /// The type the draw names.
    pub(crate) primitive_type: PrimitiveType,
    /// An indexed strip's indices; none for any other draw.
    pub(crate) indices: Option<StripIndices>,
}

impl Primitives {
    /// Those of a command that nothing was set of, and of every one a function encodes.
    const TRIANGLES: Primitives = Primitives {
        primitive_type: PrimitiveType::Triangle,
        indices: None,
    };

    /// Those of a draw of `primitive_type`, of no indexed strip.
    pub(crate) fn new(primitive_type: PrimitiveType) -> Primitives {
        Primitives {
            primitive_type,
            indices: None,
        }
    }

    /// Those of an indexed draw of `primitive_type`, a strip, of `indices`; with none, of a buffer
    /// that is gone.
    pub(crate) fn strip(
        primitive_type: PrimitiveType,
        indices: Option<StripIndices>,
    ) -> Primitives {
        Primitives {
            primitive_type,
            indices: Some(indices.unwrap_or(StripIndices::GONE)),
        }
    }

    /// Those of the draws of `primitive_type` functions encode where none is an indexed strip.
    fn encoded(primitive_type: PrimitiveType) -> Primitives {
        match strips(primitive_type) {
            true => Primitives::strip(primitive_type, None),
            false => Primitives::new(primitive_type),
        }
    }

    /// Takes the indices of `other`, of a command one execution draws with its own. Answers whether
    /// one does.
    pub(crate) fn takes(&mut self, other: &Primitives) -> bool {
        let takes = self.alike(other);
        if takes && self.indices.is_none() {
            self.indices.clone_from(&other.indices);
        }
        takes
    }

    /// Whether one execution draws both `self` and `other`: a strip with no indices reads none
    /// bound for another.
    fn alike(&self, other: &Primitives) -> bool {
        self.primitive_type == other.primitive_type
            && match (&self.indices, &other.indices) {
                (Some(own), Some(other)) => own == other,
                _ => true,
            }
    }
}

/// Whether draws of `primitive_type` assemble strips.
pub(crate) fn strips(primitive_type: PrimitiveType) -> bool {
    matches!(
        primitive_type,
        PrimitiveType::LineStrip | PrimitiveType::TriangleStrip
    )
}

/// What the commands nothing was set of draw.
static TRIANGLES: Primitives = Primitives::TRIANGLES;

/// What the CPU encoded of a dispatch that its kernel's pipeline is made for, and that no record
/// holds.
#[derive(Clone)]
pub(crate) struct Dispatched {
    /// Its own pipeline state; none where none was set, and for a command that inherits the
    /// encoder's.
    pub(crate) state: Option<ComputePipelineState>,
    /// Its threads per threadgroup; none where no dispatch was encoded.
    pub(crate) size: Option<[u32; 3]>,
    /// Whether the last threadgroup along some axis of its grid is partial.
    pub(crate) ragged: bool,
    /// Its imageblock's size (`setImageblockWidth:height:`), 1 by 1 where none was set.
    pub(crate) imageblock: [u32; 2],
    /// Its threadgroup memory lengths by index, in index order, those that are not 0.
    pub(crate) lengths: Vec<(u32, u32)>,
    /// Whether an axis of its grid takes more workgroups than the device dispatches, in tiles and
    /// in its threadgroups: the counts its record holds of each are none it may run.
    pub(crate) beyond: [bool; 2],
}

/// What the commands nothing was set of dispatch.
static NOTHING: Dispatched = Dispatched::NONE;

impl Dispatched {
    /// That of a command nothing was set of.
    const NONE: Dispatched = Dispatched {
        state: None,
        size: None,
        ragged: false,
        imageblock: [1, 1],
        lengths: Vec::new(),
        beyond: [false; 2],
    };

    /// Whether one pipeline runs both `self` and `other`.
    pub(crate) fn alike(&self, other: &Dispatched) -> bool {
        let state = match (&self.state, &other.state) {
            (Some(own), Some(other)) => own.is(other),
            (None, None) => true,
            _ => false,
        };
        state
            && (self.size, self.ragged, self.imageblock)
                == (other.size, other.ragged, other.imageblock)
            && (&self.lengths, self.beyond) == (&other.lengths, other.beyond)
    }

    /// Whether it runs nothing in an execution of commands that `inherits` the encoder's pipeline
    /// state: the CPU encoded no dispatch of it, or gave it no state where each has its own.
    fn runs_nothing(&self, inherits: bool) -> bool {
        self.size.is_none() || !inherits && self.state.is_none()
    }
}

/// Makes `length` the threadgroup memory length at `index` of those a command holds, by index, in
/// index order, those that are not 0.
pub(crate) fn set_length(lengths: &mut Vec<(u32, u32)>, length: u32, index: u32) {
    let at = lengths.binary_search_by_key(&index, |&(at, _)| at);
    match (at, length) {
        (Ok(at), 0) => {
            lengths.remove(at);
        }
        (Ok(at), length) => lengths[at].1 = length,
        (Err(_), 0) => {}
        (Err(at), length) => lengths.insert(at, (index, length)),
    }
}

/// What the CPU encoded of a mesh draw that an execution asks its pipeline state for, and that no
/// record says to it.
#[derive(Clone, PartialEq)]
pub(crate) struct Meshed {
    /// Its threads per object and per mesh threadgroup; none where no draw was encoded.
    pub(crate) sizes: Option<[[u32; 3]; 2]>,
    /// Its object threadgroups, where one draw of the device launches no such grid.
    pub(crate) beyond: Option<[u32; 3]>,
    /// The threadgroup memory lengths of its object function by index, in index order, those that
    /// are not 0.
    pub(crate) lengths: Vec<(u32, u32)>,
}

impl Meshed {
    /// That of a command nothing was set of.
    const NONE: Meshed = Meshed {
        sizes: None,
        beyond: None,
        lengths: Vec::new(),
    };
}

/// Neighbouring commands an execution runs alike.
#[derive(Clone)]
pub(crate) struct Run {
    /// The commands.
    pub(crate) commands: Range<u32>,
    /// Their own pipeline state; none for commands that inherit the encoder's.
    pub(crate) state: Option<RenderPipelineState>,
    /// What their draws assemble.
    pub(crate) primitives: Primitives,
    /// Whether the first of them waits for what was drawn or dispatched before it.
    pub(crate) barrier: bool,
    /// What they are where they are no draws of one type: one word, none, for those that are.
    pub(crate) other: Option<Box<Other>>,
}

/// What commands are that are no draws of one type.
#[derive(Clone)]
pub(crate) enum Other {
    /// Draws that may assemble each of these, each a type of its own, as functions may have given
    /// them others than the run's `primitives`: which one a command's does its record says.
    Types(Vec<Primitives>),
    /// Dispatches.
    Dispatches(Dispatches),
    /// Mesh draws: what the CPU encoded of them, and what functions may have.
    Meshes(Meshed, Option<Arc<Encoded>>),
}

/// What a run of dispatches runs.
#[derive(Clone)]
pub(crate) struct Dispatches {
    /// What the CPU encoded of them.
    pub(crate) dispatched: Dispatched,
    /// The strides of their kernel buffers, by slot; empty where every one is 0.
    pub(crate) strides: Vec<u32>,
    /// What functions may have encoded of them that no record holds.
    pub(crate) encoded: Option<Arc<Encoded>>,
}

/// The runs of a range of commands, in order.
pub(crate) enum Runs {
    /// Commands the buffer keeps nothing of: one run.
    One(Run),
    /// The runs the buffer keeps of the range too ([`States::gathered`]).
    Several(Arc<Vec<Run>>),
}

impl Deref for Runs {
    type Target = [Run];

    fn deref(&self) -> &[Run] {
        match self {
            Runs::One(run) => std::slice::from_ref(run),
            Runs::Several(runs) => runs,
        }
    }
}

impl Run {
    /// The primitive types its draws may each be of, two or more; none for draws of one.
    pub(crate) fn types(&self) -> &[Primitives] {
        match self.other.as_deref() {
            Some(Other::Types(types)) => types,
            _ => &[],
        }
    }

    /// What its dispatches run; none for draws.
    pub(crate) fn dispatches(&self) -> Option<&Dispatches> {
        match self.other.as_deref() {
            Some(Other::Dispatches(dispatches)) => Some(dispatches),
            _ => None,
        }
    }

    /// What the CPU encoded of its mesh draws, and what functions may have; none for other commands.
    pub(crate) fn meshed(&self) -> Option<(&Meshed, Option<&Encoded>)> {
        match self.other.as_deref() {
            Some(Other::Meshes(meshed, encoded)) => Some((meshed, encoded.as_deref())),
            _ => None,
        }
    }

    /// Takes `command`, of `look`, the one after its last, where it draws as the run's do. Answers
    /// whether it did.
    fn takes(&mut self, command: u32, look: &Look<'_>) -> bool {
        let state = match (&self.state, look.state) {
            (Some(own), Some(state)) => own.is(state),
            (None, None) => true,
            _ => false,
        };
        let dispatched = match (self.dispatches(), look.dispatched) {
            (Some(own), Some(dispatched)) => {
                own.dispatched.alike(dispatched) && own.strides == look.strides
            }
            (own, _) => own.is_none(),
        };
        let dispatched = dispatched && self.meshed().map(|(meshed, _)| meshed) == look.meshed;
        let takes = state && dispatched && !look.barrier && self.primitives.takes(look.primitives);
        if takes {
            self.commands.end = command + 1;
        }
        takes
    }
}

/// What the CPU set of a buffer's commands.
pub(crate) struct CommandStates {
    /// Whether they inherit the encoder's pipeline state.
    inherits: bool,
    /// Whether a list of [`States`] holds one: what the CPU set of a command then goes with a copy
    /// of it.
    kept: AtomicBool,
    /// Whether they are draws of primitives or patches. The lists of dispatches and of mesh draws
    /// hold one from the buffer's making on.
    draws: bool,
    /// Whether the CPU, or a function that declared it, drew triangles since the buffer was made,
    /// or since the CPU last reset every command with no function that may write them running.
    triangles: AtomicBool,
    /// Its lock is taken ahead of the work lock ([`Uncommitted::may_follow`]) and never under it:
    /// a commit reads and writes the commands before it takes the work lock, and the submit and the
    /// completion thread give that up before they do.
    states: Mutex<States>,
}

struct States {
    /// By command: its pipeline state, none where none was set since the command was made or
    /// reset. Empty where the commands inherit the encoder's.
    of: Vec<Option<RenderPipelineState>>,
    /// By command: what its draw assembles. Empty until one draws no triangle list.
    primitives: Vec<Primitives>,
    /// By command, `slots` of each: a dispatch's kernel buffers' strides. Empty until one is not 0.
    strides: Vec<u32>,
    /// By command: whether it has a barrier. Empty until one has.
    barriers: Vec<bool>,
    /// By command: what it dispatches. Empty where the commands draw.
    dispatched: Vec<Dispatched>,
    /// By command: what its mesh draw asks of a pipeline state. Empty where the commands are no
    /// mesh draws.
    meshed: Vec<Meshed>,
    /// The kernel buffer slots of a dispatch.
    slots: usize,
    /// The buffer's commands.
    commands: usize,
    /// The commands read, or copied over, by command buffers not yet committed, or committed that
    /// may not run yet, and by some others since the list was last swept
    /// ([`reads`](States::reads)).
    read: Vec<Read>,
    /// The length of the list at which it is next swept.
    sweep: usize,
    /// The commands command buffers not yet committed read at their commit (`crate::deferred`), and
    /// some of dropped ones since an execution was last left.
    deferred: Vec<(Weak<Uncommitted>, Range<u32>)>,
    /// The primitive types functions may give the draws.
    types: Types,
    /// What functions may encode of the dispatches or the mesh draws that no record holds; none
    /// before the first.
    encoded: Option<Arc<Encoded>>,
    /// What functions may have copied to the draws; none before the first copy of anything.
    copied: Option<Box<Copied>>,
    /// What a function's copy may take of the draws, until a command changes.
    held: Option<HeldDraws>,
    /// The command buffers not yet retired that let a function or a copy write the commands, and
    /// some that have retired since the list was last swept ([`writes_with`](States::writes_with)).
    writing: Vec<Weak<Running>>,
    /// The length of the list at which it is next swept.
    sweep_writing: usize,
    /// How often a command buffer let something write the commands.
    writes: u64,
    /// The commands' records name the states the CPU set ([`CommandStates::name`]).
    named: bool,
    /// The runs last gathered, until a command changes ([`change`](States::change)): an execution
    /// of a range each frame looks at its commands once.
    gathered: Option<Gathered>,
    /// The commands looked at to gather runs.
    #[cfg(test)]
    looked: usize,
}

/// What functions copy of draws, or may have copied to a buffer's commands, that no record holds
/// (`render_command::copy_command`), beside the primitive types ([`Types`]), with whether one gave a
/// command a barrier itself (`render_command::set_barrier`).
#[derive(Clone, Default)]
pub(crate) struct Copied {
    /// The commands' pipeline states, in the order they were found: two say all that is asked, that
    /// there are several, of which a command's record names its own ([`CommandStates::chosen`]).
    states: [Option<RenderPipelineState>; 2],
    /// One of them has a barrier.
    barrier: bool,
}

impl Copied {
    /// Whether it holds nothing.
    fn is_empty(&self) -> bool {
        self.states[0].is_none() && !self.barrier
    }

    /// Puts `state` among its states, where it is not among them and they are not two yet.
    fn add(&mut self, state: &RenderPipelineState) {
        if !self.states.iter().flatten().any(|own| own.is(state)) {
            if let Some(free) = self.states.iter_mut().find(|own| own.is_none()) {
                *free = Some(state.clone());
            }
        }
    }

    /// Takes what `other` holds too. Answers whether that is anything more.
    fn take(&mut self, other: &Copied) -> bool {
        let held = |of: &Copied| (of.states.iter().flatten().count(), of.barrier);
        let before = held(self);
        for state in other.states.iter().flatten() {
            self.add(state);
        }
        self.barrier |= other.barrier;
        held(self) != before
    }
}

/// What a function that copies draws may take of a buffer's commands beside their records.
#[derive(Clone, Default)]
pub(crate) struct HeldDraws {
    copied: Copied,
    types: Types,
    /// Whether some of them may be triangles.
    triangles: bool,
}

impl HeldDraws {
    /// Takes what `other` holds too.
    pub(crate) fn join(&mut self, other: &HeldDraws) {
        self.copied.take(&other.copied);
        self.types = self.types.joined(other.types);
        self.triangles |= other.triangles;
    }
}

/// The runs of a range as they were gathered.
struct Gathered {
    range: Range<u32>,
    /// Whether with the commands that have no state where they set their own.
    all: bool,
    /// What [`CommandStates::awaits`] answers of it.
    awaits: bool,
    runs: Arc<Vec<Run>>,
}

/// What one command draws with.
struct Look<'a> {
    state: Option<&'a RenderPipelineState>,
    primitives: &'a Primitives,
    strides: &'a [u32],
    barrier: bool,
    dispatched: Option<&'a Dispatched>,
    meshed: Option<&'a Meshed>,
}

impl Look<'_> {
    /// Whether the command runs nothing in an execution of commands that `inherits` the encoder's
    /// pipeline state: one with no state of its own where each sets its own, and one no dispatch or
    /// mesh draw was encoded of.
    ///
    /// Where functions may have `encoded` dispatches or mesh draws, any command may hold one, and
    /// where they may have given a dispatch its pipeline state, or copied one, any may have it.
    fn runs_nothing(&self, inherits: bool, encoded: Option<&Encoded>) -> bool {
        let encodes = encoded.is_some_and(Encoded::encodes);
        match self.dispatched {
            Some(dispatched) => {
                let states = encoded.is_some_and(Encoded::gives_states);
                dispatched.size.is_none() && !encodes
                    || !inherits && dispatched.state.is_none() && !states
            }
            None => {
                !inherits && self.state.is_none()
                    || !encodes && self.meshed.is_some_and(|own| own.sizes.is_none())
            }
        }
    }
}

/// The pipeline states of `commands` new commands that set their own where not `inherits`.
fn no_states(commands: u32, inherits: bool) -> Vec<Option<RenderPipelineState>> {
    match inherits {
        true => Vec::new(),
        false => vec![None; commands as usize],
    }
}

impl States {
    /// Those of `commands` commands of `slots` kernel buffers each of which nothing is set.
    fn none(commands: u32, slots: usize) -> States {
        States {
            of: Vec::new(),
            primitives: Vec::new(),
            strides: Vec::new(),
            barriers: Vec::new(),
            dispatched: Vec::new(),
            meshed: Vec::new(),
            slots,
            commands: commands as usize,
            read: Vec::new(),
            sweep: SWEEP,
            deferred: Vec::new(),
            types: Types::default(),
            encoded: None,
            copied: None,
            held: None,
            writing: Vec::new(),
            sweep_writing: SWEEP,
            writes: 0,
            named: false,
            gathered: None,
            #[cfg(test)]
            looked: 0,
        }
    }

    /// Asked before each change of what is known of commands `range` beside their records, by what
    /// `but` records, or with none by the CPU: whether they may change, as no other command buffer
    /// that may run after it reads or copies over one of them ([`Uncommitted::may_follow`]).
    /// Where they may, the runs gathered of them before go.
    fn change(&mut self, range: &Range<u32>, but: Option<&Arc<Uncommitted>>) -> bool {
        self.read.retain(|read| read.by.strong_count() > 0);
        let read = (self.read.iter())
            .filter(|read| but.is_none_or(|but| read.by.as_ptr() != Arc::as_ptr(but)))
            .filter(|read| read.range.start < range.end && range.start < read.range.end)
            .any(|read| {
                (read.by.upgrade())
                    .is_some_and(|by| by.may_follow(read.waits, but.map(Arc::as_ref)))
            });
        if !read {
            (self.gathered, self.held) = (None, None);
        }
        !read
    }

    /// `by` executes or copies commands `range`: one that does so to what it did it to last is in
    /// the list already.
    fn reads(&mut self, by: &Arc<Uncommitted>, range: Range<u32>) {
        let last = self.read.last_mut();
        let same = last.filter(|last| {
            last.by.as_ptr() == Arc::as_ptr(by) && last.range == range && last.reads
        });
        match same {
            Some(last) => last.waits = last.waits.max(by.waits()),
            None => self.holds(by, range, true),
        }
    }

    /// `by` reads commands `range`, or, where not `reads`, copies over them. The list is swept of
    /// the command buffers committed and of what it holds twice each time it has doubled, so a read
    /// looks at none of the others.
    fn holds(&mut self, by: &Arc<Uncommitted>, range: Range<u32>, reads: bool) {
        if self.read.len() >= self.sweep {
            let list = &mut self.read;
            list.retain(|read| read.by.strong_count() > 0);
            list.sort_unstable_by_key(|read| {
                let of = &read.range;
                (
                    read.by.as_ptr() as usize,
                    of.start,
                    of.end,
                    read.reads,
                    Reverse(read.waits),
                )
            });
            list.dedup_by(|a, b| a.by.ptr_eq(&b.by) && (&a.range, a.reads) == (&b.range, b.reads));
            self.sweep = (2 * list.len()).max(SWEEP);
        }
        self.read.push(Read {
            by: Arc::downgrade(by),
            range,
            reads,
            waits: by.waits(),
        });
    }

    /// Whether a command buffer not yet committed, other than `by`, reads one of `range` at its
    /// commit.
    fn deferred_by_others(&self, by: &Arc<Uncommitted>, range: &Range<u32>) -> bool {
        (self.deferred.iter())
            .filter(|(of, _)| of.strong_count() > 0 && of.as_ptr() != Arc::as_ptr(by))
            .any(|(_, left)| left.start < range.end && range.start < left.end)
    }

    /// `by` reads commands `range` at its commit for one execution fewer.
    fn drops(&mut self, by: &Arc<Uncommitted>, range: &Range<u32>) {
        let own = |(of, left): &(Weak<Uncommitted>, Range<u32>)| {
            of.as_ptr() == Arc::as_ptr(by) && left == range
        };
        if let Some(at) = self.deferred.iter().position(own) {
            self.deferred.remove(at);
        }
    }

    /// `by` lets something write the commands. The list is swept as the reads' is.
    fn writes_with(&mut self, by: &Arc<Uncommitted>) {
        self.writes += 1;
        let running = &by.running;
        let last = self.writing.last();
        if last.is_some_and(|of| of.as_ptr() == Arc::as_ptr(running)) {
            return;
        }
        if self.writing.len() >= self.sweep_writing {
            let list = &mut self.writing;
            list.retain(|by| by.strong_count() > 0);
            list.sort_unstable_by_key(|by| by.as_ptr() as usize);
            list.dedup_by(|a, b| a.ptr_eq(b));
            self.sweep_writing = (2 * list.len()).max(SWEEP);
        }
        self.writing.push(Arc::downgrade(running));
    }

    /// `by` lets something write dispatches of which functions encoded `encoded`.
    ///
    /// Err: as [`CommandStates::join`].
    fn join(&mut self, by: &Arc<Uncommitted>, encoded: &Encoded) -> Result<(), Error> {
        let none = Encoded::default();
        let held = self.encoded.as_deref().unwrap_or(&none);
        let joined = held.joined(encoded);
        if *held != joined {
            self.adds(by)?;
            self.encoded = Some(Arc::new(joined));
        }
        self.writes_with(by);
        Ok(())
    }

    /// Asked before what functions may encode of any command grows by what `by` encodes.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`] where the GPU may still reach an
    /// execution encoded without it, after the function.
    fn adds(&mut self, by: &Arc<Uncommitted>) -> Result<(), Error> {
        let every = 0..self.commands as u32;
        match self.change(&every, Some(by)) {
            true => Ok(()),
            false => after_execution(),
        }
    }

    /// Makes `run`, of draws, one of what its commands may assemble: what the CPU gave them, unless
    /// that is the triangles of commands no one drew `triangles` with, and what functions may have.
    fn typed(&self, run: &mut Run, triangles: bool) {
        let own = run.primitives.primitive_type;
        if run.dispatches().is_some() || self.types.iter().all(|of| of == own) {
            return;
        }
        let own = (triangles || run.primitives != TRIANGLES).then(|| run.primitives.clone());
        let mut types = Vec::from_iter(own);
        for of in self.types.iter() {
            if !types.iter().any(|own| own.primitive_type == of) {
                types.push(Primitives::encoded(of));
            }
        }
        match types.len() {
            1 => run.primitives = types.remove(0),
            _ => run.other = Some(Box::new(Other::Types(types))),
        }
    }

    /// Whether what the buffer keeps of its commands is their pipeline states alone.
    fn states_alone(&self) -> bool {
        !self.of.is_empty()
            && self.primitives.is_empty()
            && self.strides.is_empty()
            && self.barriers.is_empty()
            && self.meshed.is_empty()
    }

    /// What `command` draws with.
    fn look(&self, command: usize) -> Look<'_> {
        let strides = match self.strides.is_empty() {
            true => &[][..],
            false => &self.strides[command * self.slots..][..self.slots],
        };
        Look {
            state: self.of.get(command).and_then(Option::as_ref),
            primitives: self.primitives.get(command).unwrap_or(&TRIANGLES),
            strides: match strides.iter().any(|&stride| stride != 0) {
                true => strides,
                false => &[],
            },
            barrier: self.barriers.get(command).copied().unwrap_or(false),
            dispatched: self.dispatched.get(command),
            meshed: self.meshed.get(command),
        }
    }
}

/// The refusal of a state that would change what an execution or a copy already encoded reads.
fn after_execution<T>() -> Result<T, Error> {
    Err(Error::Unsupported(Gap::IndirectCommandBuffers {
        kind: IndirectCommandsKind::StateAfterExecution,
    }))
}

/// `range` of commands, as places in a list of them.
fn places(range: &Range<u32>) -> Range<usize> {
    range.start as usize..range.end as usize
}

impl CommandStates {
    /// Those of a new buffer of `commands` draws, which inherit the encoder's pipeline state where
    /// `inherits` says so: none set.
    pub(crate) fn new(commands: u32, inherits: bool) -> CommandStates {
        let states = States {
            of: no_states(commands, inherits),
            ..States::none(commands, 0)
        };
        CommandStates::with(states, inherits, true)
    }

    /// Those of a new buffer of `commands` dispatches of `slots` kernel buffers, as
    /// [`new`](Self::new): none encoded.
    pub(crate) fn of_dispatches(commands: u32, slots: u32, inherits: bool) -> CommandStates {
        let states = States {
            dispatched: vec![Dispatched::NONE; commands as usize],
            ..States::none(commands, slots as usize)
        };
        CommandStates::with(states, inherits, false)
    }

    /// Those of a new buffer of `commands` mesh draws, as [`new`](Self::new): none encoded.
    pub(crate) fn of_meshes(commands: u32, inherits: bool) -> CommandStates {
        let states = States {
            of: no_states(commands, inherits),
            meshed: vec![Meshed::NONE; commands as usize],
            ..States::none(commands, 0)
        };
        CommandStates::with(states, inherits, false)
    }

    fn with(states: States, inherits: bool, draws: bool) -> CommandStates {
        CommandStates {
            inherits,
            kept: AtomicBool::new(!inherits || !draws),
            draws,
            triangles: AtomicBool::new(false),
            states: Mutex::new(states),
        }
    }

    /// The reads its list holds, those of command buffers since committed among them.
    #[cfg(test)]
    pub(crate) fn listed(&self) -> usize {
        lock(&self.states).read.len()
    }

    /// The command buffers its list of those that let something write the commands holds.
    #[cfg(test)]
    pub(crate) fn writing(&self) -> usize {
        lock(&self.states).writing.len()
    }

    /// The commands looked at so far to gather the runs of a range.
    #[cfg(test)]
    pub(crate) fn looked(&self) -> usize {
        lock(&self.states).looked
    }

    /// Whether the commands inherit the encoder's pipeline state.
    pub(crate) fn inherits(&self) -> bool {
        self.inherits
    }

    /// Whether the buffer keeps something of its draws of primitives or patches here, which a
    /// function's copy of one takes where its encoder declares the buffer
    /// (`crate::command_functions`).
    pub(crate) fn kept_of_draws(&self) -> bool {
        self.draws && self.kept()
    }

    /// Whether the buffer keeps something of its commands here.
    pub(crate) fn kept(&self) -> bool {
        self.kept.load(Ordering::Relaxed)
    }

    /// Sets the pipeline state of `command`, one of the buffer's, whose commands set their own.
    /// Answers whether their records name the states ([`name`](Self::name)), as the caller then
    /// writes the command's: `name` has written its own by then.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    pub(crate) fn set(&self, command: u32, state: &RenderPipelineState) -> Result<bool, Error> {
        let mut states = lock(&self.states);
        let at = command as usize;
        if states.of[at].as_ref().is_some_and(|set| set.is(state)) {
            return Ok(states.named);
        }
        if !states.change(&(command..command + 1), None) {
            return after_execution();
        }
        states.of[at] = Some(state.clone());
        Ok(states.named)
    }

    /// The commands' records name the pipeline states the CPU set, from here on: a function may give
    /// a command its state, or something copies commands with theirs, and past that the record alone
    /// says which command has which. The first call has `write` write those set so far; each set
    /// later is written as it is set ([`set`](Self::set)). A program that does neither pays nothing
    /// for the word.
    ///
    /// It comes before what may read or write the words is encoded. `write` runs under the lock, so
    /// that another thread's `set` of a command either is among those it writes or writes behind it.
    pub(crate) fn name(&self, write: impl FnOnce(&[Option<RenderPipelineState>])) {
        if self.inherits {
            return;
        }
        let mut states = lock(&self.states);
        if !states.named {
            states.named = true;
            write(&states.of);
        }
    }

    /// Whether the commands' records name the pipeline states the CPU set.
    pub(crate) fn names(&self) -> bool {
        !self.inherits && lock(&self.states).named
    }

    /// Changes what `command`, one of a buffer's dispatches, dispatches. A change of its workgroups
    /// alone, among those the device takes, is its record's, which an execution reads as the GPU
    /// reaches it.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    pub(crate) fn dispatch(
        &self,
        command: u32,
        change: impl FnOnce(&mut Dispatched),
    ) -> Result<(), Error> {
        let mut states = lock(&self.states);
        let mut changed = states.dispatched[command as usize].clone();
        change(&mut changed);
        let alike = states.dispatched[command as usize].alike(&changed);
        if !alike && !states.change(&(command..command + 1), None) {
            return after_execution();
        }
        states.gathered = None;
        states.dispatched[command as usize] = changed;
        Ok(())
    }

    /// Changes what the mesh draw of `command`, one of a buffer of them, asks of a pipeline state.
    /// A change of its grid alone, among those the device launches, is its record's.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    pub(crate) fn mesh(&self, command: u32, change: impl FnOnce(&mut Meshed)) -> Result<(), Error> {
        let mut states = lock(&self.states);
        let mut changed = states.meshed[command as usize].clone();
        change(&mut changed);
        if states.meshed[command as usize] == changed {
            return Ok(());
        }
        if !states.change(&(command..command + 1), None) {
            return after_execution();
        }
        states.meshed[command as usize] = changed;
        Ok(())
    }

    /// Sets what the draw of `command`, one of the buffer's `commands`, assembles. Answers whether it
    /// is the first the buffer keeps anything for.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    pub(crate) fn set_primitives(
        &self,
        (command, commands): (u32, u32),
        primitives: Primitives,
    ) -> Result<bool, Error> {
        let triangles = primitives == TRIANGLES;
        if triangles && !self.kept() {
            self.triangles.store(true, Ordering::Relaxed);
            return Ok(false);
        }
        let mut states = lock(&self.states);
        let at = command as usize;
        // The first triangles of commands functions give other types alone.
        let first = triangles && !self.triangles.load(Ordering::Relaxed);
        let known = states.types.is_empty() || states.types.triangles();
        if *states.look(at).primitives == primitives && (known || !first) {
            self.triangles.fetch_or(first, Ordering::Relaxed);
            return Ok(false);
        }
        if !states.change(&(command..command + 1), None) {
            return after_execution();
        }
        self.triangles.fetch_or(triangles, Ordering::Relaxed);
        if states.primitives.is_empty() {
            states.primitives = vec![Primitives::TRIANGLES; commands as usize];
        }
        states.primitives[at] = primitives;
        Ok(!self.kept.swap(true, Ordering::Relaxed))
    }

    /// Sets the stride of kernel buffer `slot` of dispatch `command`, one of the buffer's
    /// `commands`. Answers whether it is the first the buffer keeps anything for.
    ///
    /// Err: as [`set_primitives`](Self::set_primitives), of another stride than 0.
    pub(crate) fn set_stride(
        &self,
        (command, commands): (u32, u32),
        slot: u32,
        stride: u32,
    ) -> Result<bool, Error> {
        if stride == 0 && !self.kept() {
            return Ok(false);
        }
        let mut states = lock(&self.states);
        let at = command as usize * states.slots + slot as usize;
        if states.strides.get(at).copied().unwrap_or(0) == stride {
            return Ok(false);
        }
        if !states.change(&(command..command + 1), None) {
            return after_execution();
        }
        if states.strides.is_empty() {
            states.strides = vec![0; commands as usize * states.slots];
        }
        states.strides[at] = stride;
        Ok(!self.kept.swap(true, Ordering::Relaxed))
    }

    /// Gives `command`, one of the buffer's `commands`, a barrier, or takes it away. Answers
    /// whether it is the first the buffer keeps anything for.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    pub(crate) fn set_barrier(
        &self,
        (command, commands): (u32, u32),
        barrier: bool,
    ) -> Result<bool, Error> {
        if !barrier && !self.kept() {
            return Ok(false);
        }
        let mut states = lock(&self.states);
        let at = command as usize;
        if states.look(at).barrier == barrier {
            return Ok(false);
        }
        if !states.change(&(command..command + 1), None) {
            return after_execution();
        }
        if states.barriers.is_empty() {
            states.barriers = vec![false; commands as usize];
        }
        states.barriers[at] = barrier;
        Ok(!self.kept.swap(true, Ordering::Relaxed))
    }

    /// Commands `range` were reset by the CPU: each has no state, draws triangles or dispatches
    /// nothing, binds no stride and has no barrier, but for those a command buffer that may run after
    /// it reads, which keep theirs. A reset command's record runs nothing under any.
    ///
    /// Where they are every command, and no command buffer that lets a function write them runs
    /// still, what functions encoded of them is gone too.
    pub(crate) fn reset(&self, range: Range<u32>) {
        if !self.kept() && !self.triangles.load(Ordering::Relaxed) {
            return;
        }
        let mut states = lock(&self.states);
        if !states.change(&range, None) {
            return;
        }
        let at = places(&range);
        if at.len() == states.commands {
            states.writing.retain(|by| by.strong_count() > 0);
            if states.writing.is_empty() {
                (states.encoded, states.types) = (None, Types::default());
                states.copied = None;
                self.triangles.store(false, Ordering::Relaxed);
            }
        }
        if !states.of.is_empty() {
            states.of[at.clone()].fill(None);
        }
        if !states.primitives.is_empty() {
            states.primitives[at.clone()].fill(Primitives::TRIANGLES);
        }
        if !states.barriers.is_empty() {
            states.barriers[at.clone()].fill(false);
        }
        if !states.dispatched.is_empty() {
            states.dispatched[at.clone()].fill(Dispatched::NONE);
        }
        if !states.meshed.is_empty() {
            states.meshed[at.clone()].fill(Meshed::NONE);
        }
        if !states.strides.is_empty() {
            let slots = states.slots;
            states.strides[at.start * slots..at.end * slots].fill(0);
        }
    }

    /// `by` lets a function write the commands that encodes draws of `types` of them, or gives them
    /// pipeline states where they do not inherit the encoder's, for every
    /// execution encoded after this call. Answers whether it is the first the buffer keeps anything
    /// for.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`], as [`join`](Self::join): an execution
    /// encoded where nothing said what the commands draw drew triangles.
    pub(crate) fn join_draws(&self, by: &Arc<Uncommitted>, types: Types) -> Result<bool, Error> {
        let types = match self.inherits {
            true => types.without_states(),
            false => types,
        };
        let mut states = lock(&self.states);
        let (held, joined) = (states.types, states.types.joined(types));
        if joined != held {
            // Triangles alone change no run where nothing says that a command draws another type.
            let triangles = held.is_empty() || self.triangles.load(Ordering::Relaxed);
            if joined.beyond_triangles() != held.beyond_triangles()
                || !(triangles && states.primitives.is_empty())
            {
                states.adds(by)?;
            }
            states.types = joined;
        }
        self.triangles
            .fetch_or(types.triangles(), Ordering::Relaxed);
        states.writes_with(by);
        let beyond = !joined.beyond_triangles().is_empty();
        Ok(beyond && !self.kept.swap(true, Ordering::Relaxed))
    }

    /// `by` copies commands over some of these that the CPU, or a function, drew triangles with.
    ///
    /// Err: as [`join_draws`](Self::join_draws).
    fn takes_triangles(&self, by: &Arc<Uncommitted>) -> Result<(), Error> {
        let mut states = lock(&self.states);
        if !self.triangles.load(Ordering::Relaxed) {
            if !states.types.is_empty() && !states.types.triangles() {
                states.adds(by)?;
            }
            self.triangles.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// What a function that `by` runs may copy with one of these, draws: what the CPU set of each
    /// and what functions may have. `by` reads them all: none changes until it commits.
    pub(crate) fn draws_copied_from(&self, by: &Arc<Uncommitted>) -> HeldDraws {
        let mut states = lock(&self.states);
        let mut held = match &states.held {
            Some(held) => held.clone(),
            None => {
                let mut held = HeldDraws {
                    copied: states.copied.as_deref().cloned().unwrap_or_default(),
                    types: states.types,
                    triangles: false,
                };
                for state in states.of.iter().flatten() {
                    held.copied.add(state);
                }
                for primitives in &states.primitives {
                    held.types.add(primitives.primitive_type);
                    if primitives.indices.is_some() {
                        held.types.add_strips();
                    }
                }
                held.copied.barrier |= states.barriers.contains(&true);
                states.held = Some(held.clone());
                held
            }
        };
        held.triangles = self.triangles.load(Ordering::Relaxed);
        let every = 0..states.commands as u32;
        states.reads(by, every);
        held
    }

    /// `by` lets a function copy to these, draws, commands of which `held` is what no record holds,
    /// for every execution encoded after this call. Commands that inherit the encoder's pipeline
    /// state take none. Answers whether it is the first the buffer keeps anything for.
    ///
    /// Err: as [`join_draws`](Self::join_draws).
    pub(crate) fn takes_copies(
        &self,
        by: &Arc<Uncommitted>,
        held: &HeldDraws,
    ) -> Result<bool, Error> {
        let first = self.join_draws(by, held.types)?;
        if held.triangles {
            self.takes_triangles(by)?;
        }
        Ok(self.copied_to(by, &held.copied)? || first)
    }

    /// `by` lets a function give any of these, draws or mesh draws, a barrier, for every execution
    /// encoded after this call. Answers whether it is the first the buffer keeps anything for.
    ///
    /// Err: as [`join_draws`](Self::join_draws).
    pub(crate) fn takes_barrier(&self, by: &Arc<Uncommitted>) -> Result<bool, Error> {
        let copied = Copied {
            barrier: true,
            ..Copied::default()
        };
        self.copied_to(by, &copied)
    }

    /// `by` lets something copy commands to these, draws, that hold `copied`. Answers whether it is
    /// the first the buffer keeps anything for.
    ///
    /// Err: as [`join_draws`](Self::join_draws).
    fn copied_to(&self, by: &Arc<Uncommitted>, copied: &Copied) -> Result<bool, Error> {
        let mut copied = copied.clone();
        if self.inherits {
            copied.states = [None, None];
        }
        if copied.is_empty() {
            return Ok(false);
        }
        let mut states = lock(&self.states);
        let mut joined = states.copied.as_deref().cloned().unwrap_or_default();
        if joined.take(&copied) {
            states.adds(by)?;
            states.copied = Some(Box::new(joined));
        }
        Ok(!self.kept.swap(true, Ordering::Relaxed))
    }

    /// Whether the pipeline state of one of commands `range`, draws, is one a function chose, which
    /// its record's word alone names: a function may have given it one, or copied over it a command
    /// of another state than its own or one of several.
    pub(crate) fn chosen(&self, range: &Range<u32>) -> bool {
        if !self.kept() {
            return false;
        }
        let states = lock(&self.states);
        let given = states.types.states();
        let Some(copied) = states.copied.as_deref() else {
            return given;
        };
        let of = states.of.get(places(range)).unwrap_or_default();
        given
            || match &copied.states {
                [None, _] => false,
                [Some(copied), None] => of.iter().flatten().any(|own| !own.is(copied)),
                [Some(_), Some(_)] => true,
            }
    }

    /// Whether one of the draws may be an indexed strip that a function encoded or copied, whose
    /// record alone says where its indices lie.
    pub(crate) fn strips(&self) -> bool {
        self.kept() && lock(&self.states).types.strips()
    }

    /// Whether an execution of commands `range`, draws, is recorded once the CPU read their records
    /// (`crate::render_encoder::chosen_states`).
    pub(crate) fn read_first(&self, range: &Range<u32>) -> bool {
        self.chosen(range) || self.strips()
    }

    /// How often a command buffer let something write the commands, so far.
    pub(crate) fn writes(&self) -> u64 {
        lock(&self.states).writes
    }

    /// `by` lets a function write the dispatches, or the mesh draws, that encodes `encoded` of
    /// them, for every execution encoded after this call.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`] where it encodes what none before it did and
    /// another command buffer that may run after `by` executes or copies the commands
    /// ([`Uncommitted::may_follow`]): it was encoded without.
    pub(crate) fn join(&self, by: &Arc<Uncommitted>, encoded: &Encoded) -> Result<(), Error> {
        let mut states = lock(&self.states);
        match self.inherits && encoded.gives_states() {
            true => states.join(by, &encoded.without_states()),
            false => states.join(by, encoded),
        }
    }

    /// What a kernel that `by` runs may copy with one of these, dispatches: what the CPU encoded
    /// of each and what functions may have. `by` reads them all: none changes until it commits.
    pub(crate) fn copied_from(&self, by: &Arc<Uncommitted>) -> Encoded {
        let mut states = lock(&self.states);
        let own = Encoded::copied((0..states.commands).map(|command| {
            let look = states.look(command);
            let own = look.dispatched.unwrap_or(&NOTHING);
            (own, look.barrier, !look.strides.is_empty())
        }));
        let held = match &states.encoded {
            Some(encoded) => own.joined(encoded),
            None => own,
        };
        let every = 0..states.commands as u32;
        states.reads(by, every);
        held
    }

    /// The runs of commands `range` that `by` executes, in order. A command with no state, of a
    /// buffer whose commands set their own (a reset one), ends no run and begins none, and neither
    /// does one no dispatch was encoded of; the barrier of such a one is the next command's.
    pub(crate) fn runs(&self, by: &Arc<Uncommitted>, range: Range<u32>) -> Runs {
        self.gather(by, range, false)
    }

    /// The [`runs`](Self::runs) of commands `range`, dispatches, that `by` executes.
    ///
    /// Err, with nothing read, where the call that executes them may not know what they dispatch:
    /// what it [awaits](Self::awaits).
    pub(crate) fn runs_known(
        &self,
        by: &Arc<Uncommitted>,
        range: Range<u32>,
    ) -> Result<Runs, (bool, bool)> {
        let mut states = lock(&self.states);
        match self.awaits(&states, &range) {
            (false, false) => {
                let runs = self.gathers(&mut states, &range, false);
                states.reads(by, range);
                Ok(runs)
            }
            awaits => Err(awaits),
        }
    }

    /// Whether one of commands `range`, dispatches, runs nothing now that the CPU may still encode
    /// one of, or a kernel may have given one a state whose ID the program has not asked for yet.
    /// None runs nothing where functions may have encoded some. And whether a function gave one what
    /// it [found](Encoded::found) as it ran.
    fn awaits(&self, states: &States, range: &Range<u32>) -> (bool, bool) {
        let encoded = states.encoded.as_deref();
        let found = encoded.is_some_and(Encoded::found);
        let known = (states.gathered.as_ref()).filter(|g| !g.all && g.range == *range);
        if let Some(gathered) = known {
            return (gathered.awaits, found);
        }
        let awaits = encoded.is_some_and(Encoded::names_states)
            || !encoded.is_some_and(Encoded::encodes)
                && (states.dispatched[places(range)].iter())
                    .any(|command| command.runs_nothing(self.inherits));
        (awaits, found)
    }

    /// The runs of commands `range` as they are, which nothing reads yet.
    pub(crate) fn now(&self, range: Range<u32>) -> Runs {
        self.gathers(&mut lock(&self.states), &range, false)
    }

    /// `by` reads commands `range` at its commit: each may change until then.
    pub(crate) fn defer(&self, by: &Arc<Uncommitted>, range: Range<u32>) {
        let mut states = lock(&self.states);
        states.deferred.retain(|(by, _)| by.strong_count() > 0);
        states.deferred.push((Arc::downgrade(by), range));
    }

    /// `by` recorded an execution of commands `range` that it [`defer`](Self::defer)red, as they
    /// are [`now`](Self::now): none changes until it commits.
    pub(crate) fn deferred(&self, by: &Arc<Uncommitted>, range: Range<u32>) {
        let mut states = lock(&self.states);
        states.drops(by, &range);
        states.reads(by, range);
    }

    /// `by` dropped an execution of commands `range` that it [`defer`](Self::defer)red: it reads
    /// none of them for it.
    pub(crate) fn drops(&self, by: &Arc<Uncommitted>, range: &Range<u32>) {
        lock(&self.states).drops(by, range);
    }

    /// What the CPU set of commands `range` that `by` copies out, in runs, those with no state of
    /// their own among them.
    pub(crate) fn snapshot(&self, by: &Arc<Uncommitted>, range: Range<u32>) -> Runs {
        self.gather(by, range, true)
    }

    /// The runs of commands `range` that `by` reads, in order: with `all`, those of commands with
    /// no state where they set their own too. A range gathered again with no command changed in
    /// between is the runs it was.
    fn gather(&self, by: &Arc<Uncommitted>, range: Range<u32>, all: bool) -> Runs {
        let mut states = lock(&self.states);
        let runs = self.gathers(&mut states, &range, all);
        states.reads(by, range);
        runs
    }

    /// [`gather`](Self::gather), of commands nothing reads yet.
    fn gathers(&self, states: &mut States, range: &Range<u32>, all: bool) -> Runs {
        if !self.kept() {
            return Runs::One(Run {
                commands: range.clone(),
                state: None,
                primitives: Primitives::TRIANGLES,
                barrier: false,
                other: None,
            });
        }
        let gathered = (states.gathered.as_ref()).filter(|g| g.range == *range && g.all == all);
        if let Some(runs) = gathered.map(|gathered| Arc::clone(&gathered.runs)) {
            return Runs::Several(runs);
        }
        #[cfg(test)]
        {
            states.looked += range.len();
        }
        let mut runs: Vec<Run> = Vec::new();
        // Commands with a state of their own and nothing else differ in that alone.
        let states_alone = states.states_alone() && states.copied.is_none();
        let encoded = states.encoded.clone();
        // What a function may have copied over any of them: its state is theirs, where they are not
        // of several (`chosen`), and where one it copied has a barrier each waits for the ones
        // before it.
        let copied = states.copied.clone();
        let copied = copied.as_deref();
        let copied_state = copied.and_then(|copied| copied.states[0].as_ref());
        let encodes = encoded.as_deref().is_some_and(Encoded::encodes);
        let mut barrier = false;
        let mut awaits = encoded.as_deref().is_some_and(Encoded::names_states);
        for command in range.clone() {
            if let (true, Some(run)) = (states_alone, runs.last_mut()) {
                match (&run.state, &states.of[command as usize]) {
                    (Some(own), Some(state)) if own.is(state) => {
                        run.commands.end = command + 1;
                        continue;
                    }
                    _ => {}
                }
            }
            let mut look = states.look(command as usize);
            look.state = look.state.or(copied_state);
            look.barrier |= copied.is_some_and(|copied| copied.barrier);
            if !all && look.runs_nothing(self.inherits, encoded.as_deref()) {
                let mends = look.dispatched.is_some() || look.meshed.is_some();
                barrier |= mends && look.barrier;
                awaits |= !encodes;
                continue;
            }
            look.barrier |= barrier;
            barrier = false;
            if !(runs.last_mut()).is_some_and(|run| run.takes(command, &look)) {
                runs.push(Run {
                    commands: command..command + 1,
                    state: look.state.cloned(),
                    primitives: look.primitives.clone(),
                    barrier: look.barrier,
                    other: match (look.dispatched, look.meshed) {
                        (Some(dispatched), _) => Some(Box::new(Other::Dispatches(Dispatches {
                            dispatched: dispatched.clone(),
                            strides: look.strides.to_vec(),
                            encoded: encoded.clone(),
                        }))),
                        (_, meshed) => {
                            meshed.map(|own| Box::new(Other::Meshes(own.clone(), encoded.clone())))
                        }
                    },
                });
            }
        }
        let triangles = self.triangles.load(Ordering::Relaxed);
        for run in &mut runs {
            states.typed(run, triangles);
        }
        let runs = Arc::new(runs);
        states.gathered = Some(Gathered {
            range: range.clone(),
            all,
            awaits,
            runs: Arc::clone(&runs),
        });
        Runs::Several(runs)
    }

    /// `by` copies commands `range` of `source` over those from `to` on of `destination`, a buffer
    /// of `commands` commands of the same slots whose commands set their own state where the
    /// source's do: they then draw with what the source's do. Answers whether it is the first
    /// `destination` keeps anything for.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`] where another command buffer not yet
    /// committed reads a command the copy gives another state or type: what this one
    /// encoded before the copy has those of then, as the GPU runs it before.
    pub(crate) fn copy(
        by: &Arc<Uncommitted>,
        source: &CommandStates,
        range: Range<u32>,
        (destination, commands): (&CommandStates, u32),
        to: u32,
    ) -> Result<bool, Error> {
        let into = to..to + (range.end - range.start);
        // The records it copies may be ones a function wrote.
        let (encoded, types, held) = {
            let states = lock(&source.states);
            (states.encoded.clone(), states.types, states.copied.clone())
        };
        // One that another command buffer reads at its commit, which may come before this one's.
        if lock(&destination.states).deferred_by_others(by, &into) {
            return after_execution();
        }
        if let Some(encoded) = encoded {
            lock(&destination.states).join(by, &encoded)?;
        }
        let mut first = source.draws && destination.join_draws(by, types)?;
        if source.triangles.load(Ordering::Relaxed) {
            destination.takes_triangles(by)?;
        }
        if let Some(held) = held {
            first |= destination.copied_to(by, &held)?;
        }
        if source.kept() || destination.kept() {
            let copied = lock(&source.states).part(&range);
            let mut states = lock(&destination.states);
            let kept = (0..places(&into).len()).all(|at| {
                let (old, new) = (states.look(into.start as usize + at), copied.look(at));
                let state = match (old.state, new.state) {
                    (Some(old), Some(new)) => old.is(new),
                    (None, None) => true,
                    _ => false,
                };
                let dispatched = match (old.dispatched, new.dispatched) {
                    (Some(old), Some(new)) => old.alike(new),
                    (old, new) => old.is_none() && new.is_none(),
                };
                state
                    && dispatched
                    && old.meshed == new.meshed
                    && old.primitives == new.primitives
                    && old.strides == new.strides
                    && old.barrier == new.barrier
            });
            if !kept {
                if !states.change(&into, Some(by)) {
                    return after_execution();
                }
                states.take(&copied, places(&into), commands as usize);
                first |= !destination.kept.swap(true, Ordering::Relaxed);
            }
        }
        {
            let mut states = lock(&destination.states);
            states.holds(by, into, false);
            states.writes += 1;
        }
        lock(&source.states).reads(by, range);
        Ok(first)
    }
}

impl States {
    /// What the CPU set of commands `range`.
    fn part(&self, range: &Range<u32>) -> States {
        fn of<T: Clone>(list: &[T], at: Range<usize>) -> Vec<T> {
            list.get(at).map(<[T]>::to_vec).unwrap_or_default()
        }
        let at = places(range);
        let slots = at.start * self.slots..at.end * self.slots;
        States {
            of: of(&self.of, at.clone()),
            primitives: of(&self.primitives, at.clone()),
            strides: of(&self.strides, slots),
            barriers: of(&self.barriers, at.clone()),
            dispatched: of(&self.dispatched, at.clone()),
            meshed: of(&self.meshed, at),
            ..States::none(range.end - range.start, self.slots)
        }
    }

    /// Commands `into`, of `commands`, take what `copied`'s commands hold, in order.
    fn take(&mut self, copied: &States, into: Range<usize>, commands: usize) {
        if !copied.of.is_empty() {
            self.of[into.clone()].clone_from_slice(&copied.of);
        }
        if !copied.dispatched.is_empty() {
            self.dispatched[into.clone()].clone_from_slice(&copied.dispatched);
        }
        if !copied.meshed.is_empty() {
            self.meshed[into.clone()].clone_from_slice(&copied.meshed);
        }
        if !copied.primitives.is_empty() && self.primitives.is_empty() {
            self.primitives = vec![Primitives::TRIANGLES; commands];
        }
        if !self.primitives.is_empty() {
            for (at, command) in into.clone().enumerate() {
                self.primitives[command].clone_from(copied.look(at).primitives);
            }
        }
        if !copied.barriers.is_empty() && self.barriers.is_empty() {
            self.barriers = vec![false; commands];
        }
        if !self.barriers.is_empty() {
            for (at, command) in into.clone().enumerate() {
                self.barriers[command] = copied.look(at).barrier;
            }
        }
        if !copied.strides.is_empty() && self.strides.is_empty() {
            self.strides = vec![0; commands * self.slots];
        }
        if !self.strides.is_empty() {
            let slots = into.start * self.slots..into.end * self.slots;
            match copied.strides.is_empty() {
                true => self.strides[slots].fill(0),
                false => self.strides[slots].copy_from_slice(&copied.strides),
            }
        }
    }
}

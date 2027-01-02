//! What functions encode of an indirect command buffer's dispatches that no record holds
//! (`compute_command`): the threadgroup sizes, the threadgroup memory and whether a barrier
//! ([`Named`]), which the translator states of a kernel
//! (`metal2vulkan::pipeline::RuntimeFact::EncodedDispatch` and the facts beside it).
//!
//! Which commands a kernel encodes, and how, only the GPU knows, where the pipeline that runs a
//! command is made for its threadgroup's size. So a dispatch of such a kernel joins what it states
//! to each buffer its encoder declares written (`useResource:usage:`), for every execution encoded
//! after it, whichever command buffer or queue that is of ([`CommandStates::join`]), and an
//! execution runs its commands once for each size its buffer was given: where there is more than
//! one, the range kernel (`crate::command_dispatch`) gives each run the counts of the commands
//! whose record holds its size, and none of the others. Nothing is asked of the program's order
//! that Metal does not ask: a join that would change what an execution already encoded runs is
//! refused where the GPU may still reach that execution after the encoding
//! ([`IndirectCommandsKind::StateAfterExecution`]).
//!
//! A buffer keeps its sizes until the CPU resets every command of it ([`CommandStates::reset`]):
//! each is a run of every command of an execution. They are constants of the program's kernels.
//!
//! A kernel copies commands too (`compute_command::copy_command`), of which only the GPU knows the
//! source: at its dispatch each buffer its encoder declares written takes what every buffer of
//! dispatches the encoder declares holds ([`Written::copies`]), the CPU's among it, each one's
//! pipeline state too ([`Encoded::states`]). A kernel gives a command a state itself
//! (`compute_command::set_compute_pipeline_state`), any whose ID the program asked for
//! ([`NamedStates`]). A command's record names its state by a word
//! (`IndirectDispatchLayout::state`), so commands that may be of several run once under each, the
//! range kernel giving each run the counts of the commands of its state, as of its size, or, where
//! the program asked many for their ID, under the one its word names once the CPU has read it
//! (`crate::deferred`).
//!
//! A function copies draws so too (`render_command::copy_command`,
//! [`Written::copies_draws`]): the types, the barriers and the pipeline states of the ones it may
//! copy go to the buffers it may write. It gives one a state too
//! (`render_command::set_render_pipeline_state`, [`Types::states`]). Draws keep their order, so
//! commands that may be of several states are not run once under each: an execution of them is
//! recorded once the GPU wrote which is whose (`crate::render_encoder::chosen_states`). And it gives
//! one a barrier (`render_command::set_barrier`), which no record holds: any command of the buffers
//! it may write may have it ([`CommandStates::takes_barrier`]).
//!
//! A draw's primitive type is the one thing of a function's draw that a pipeline is made for: the
//! types ([`Types`], `RuntimeFact::EncodedDraw`) join a buffer of draws the same way, and an
//! execution of commands of several draws each under every one, its record's word of the type its
//! count (`IndirectDrawLayout::draws`).
//!
//! A mesh draw's pipeline runs any threadgroup size its device does, which its record holds. So of
//! a function's mesh draws an execution asks no more of its state than of the CPU's, that its
//! device runs each size the functions name, and gives each command the longest object threadgroup
//! memory they set.
//!
//! [`CommandStates::join`]: crate::command_states::CommandStates::join
//! [`CommandStates::takes_barrier`]: crate::command_states::CommandStates::takes_barrier
//! [`CommandStates::reset`]: crate::command_states::CommandStates::reset

use std::collections::HashSet;
use std::sync::{Arc, Mutex, Weak};

use metal2vulkan::metal::PrimitiveType;
use metal2vulkan::pipeline::{RuntimeFact, Stage};

use crate::command::Building;
use crate::command_states::{strips, Dispatched, HeldDraws, Uncommitted};
use crate::device::lock;
use crate::error::{Error, Gap, IndirectCommandsKind, Refusal};
use crate::indirect::{IndirectCommandBuffer, Records};
use crate::pipeline::ComputePipelineState;
use crate::program::{Lives, Program};

/// The primitive types functions may give the draws of a buffer: a bit for each
/// `MTLPrimitiveType`. And whether one may be an indexed strip, and whether they may give one its
/// pipeline state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Types(u8);

impl Types {
    /// The bit of triangles, the type of a command nothing else is known of.
    const TRIANGLES: u8 = 1 << PrimitiveType::Triangle as u8;
    /// The bit of an indexed strip, past every type's: only its record says where its indices lie.
    const STRIPS: u8 = 1 << 6;
    /// The bit of a pipeline state.
    const STATE: u8 = 1 << 7;

    /// Takes `fact`, of a function. Answers whether it is of a draw the function encodes.
    pub(crate) fn state(&mut self, fact: RuntimeFact) -> bool {
        let (primitive_type, indexed) = match fact {
            RuntimeFact::EncodedDraw {
                primitive_type,
                indexed,
            } => (primitive_type, indexed),
            RuntimeFact::EncodedDrawState => {
                self.0 |= Self::STATE;
                return true;
            }
            _ => return false,
        };
        for of in PrimitiveType::ALL {
            if primitive_type.is_none_or(|own| own == *of) {
                self.add(*of);
                if indexed && strips(*of) {
                    self.add_strips();
                }
            }
        }
        true
    }

    /// Both what `self` and what `other` hold.
    pub(crate) fn joined(self, other: Types) -> Types {
        Types(self.0 | other.0)
    }

    /// Takes `primitive_type` too.
    pub(crate) fn add(&mut self, primitive_type: PrimitiveType) {
        self.0 |= 1 << primitive_type.as_raw();
    }

    /// Takes an indexed strip too, whose type it holds.
    pub(crate) fn add_strips(&mut self) {
        self.0 |= Self::STRIPS;
    }

    /// Whether one of them may be an indexed strip.
    pub(crate) fn strips(self) -> bool {
        self.0 & Self::STRIPS != 0
    }

    /// Whether a function may give a draw its pipeline state.
    pub(crate) fn states(self) -> bool {
        self.0 & Self::STATE != 0
    }

    /// Whether a function may give a draw its pipeline state, and none of the types.
    fn states_alone(self) -> Types {
        Types(self.0 & Self::STATE)
    }

    /// The types alone.
    pub(crate) fn without_states(self) -> Types {
        Types(self.0 & !Self::STATE)
    }

    /// Those that are not triangles.
    pub(crate) fn beyond_triangles(self) -> Types {
        Types(self.0 & !Self::TRIANGLES)
    }

    /// Whether triangles are among them.
    pub(crate) fn triangles(self) -> bool {
        self.0 & Self::TRIANGLES != 0
    }

    /// Whether it holds none.
    pub(crate) fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Each type it holds.
    pub(crate) fn iter(self) -> impl Iterator<Item = PrimitiveType> {
        (PrimitiveType::ALL.iter().copied()).filter(move |of| self.0 & 1 << of.as_raw() != 0)
    }
}

/// What functions encode of an indirect command buffer's commands that no record holds, by the
/// kind of buffer it goes to.
#[derive(Clone, Default)]
pub(crate) struct Stated {
    /// Of dispatches; none where they encode none of it.
    dispatches: Option<Named>,
    /// Of mesh draws, likewise: the sizes of its mesh threadgroups, and its object function's
    /// threadgroup memory.
    meshes: Option<Named>,
    /// The primitive types of the other draws; none where they encode none.
    draws: Types,
    /// Whether they give a draw, or a mesh draw, a barrier.
    barrier: bool,
}

impl Stated {
    /// Takes `fact`, of a function. Answers whether it is one of what the function encodes.
    pub(crate) fn state(&mut self, fact: RuntimeFact) -> bool {
        if self.draws.state(fact) {
            return true;
        }
        if fact == RuntimeFact::EncodedDrawBarrier {
            self.barrier = true;
            return true;
        }
        let of = match fact {
            RuntimeFact::EncodedMeshThreadgroup { .. }
            | RuntimeFact::EncodedObjectMemory { .. } => &mut self.meshes,
            RuntimeFact::EncodedDispatch { .. }
            | RuntimeFact::EncodedThreadgroupMemory { .. }
            | RuntimeFact::EncodedDispatchState
            | RuntimeFact::EncodedBarrier => &mut self.dispatches,
            _ => return false,
        };
        of.get_or_insert_default().state(fact)
    }

    /// Whether it holds nothing.
    pub(crate) fn is_empty(&self) -> bool {
        self.dispatches.is_none() && self.meshes.is_none() && self.draws.is_empty() && !self.barrier
    }

    /// Takes what `other` holds.
    fn join(&mut self, other: &Stated) {
        for (own, other) in [
            (&mut self.dispatches, &other.dispatches),
            (&mut self.meshes, &other.meshes),
        ] {
            if let Some(other) = other {
                *own = Some(match &*own {
                    Some(own) => own.joined(other),
                    None => other.clone(),
                });
            }
        }
        self.draws = self.draws.joined(other.draws);
        self.barrier |= other.barrier;
    }

    /// `commands`, which `building`'s command buffer lets functions write that encode these, take
    /// those of their kind.
    fn joins(
        &self,
        building: &mut Building,
        commands: &IndirectCommandBuffer,
    ) -> Result<(), Error> {
        let strips = self.draws.strips() && commands.check_draws().is_ok();
        if strips || self.draws.states() && commands.dispatches().is_err() {
            building.chooses(commands, strips);
        }
        let by = building.uncommitted();
        if self.barrier && commands.dispatches().is_err() {
            commands.keeps(commands.states().takes_barrier(by)?);
        }
        let named = match commands.layout() {
            Records::Draws(_) => {
                let first = commands.states().join_draws(by, self.draws)?;
                commands.keeps(first);
                return Ok(());
            }
            Records::Dispatches(_) => &self.dispatches,
            Records::Meshes(_) => {
                if self.draws.states() {
                    let states = self.draws.states_alone();
                    commands.keeps(commands.states().join_draws(by, states)?);
                }
                &self.meshes
            }
        };
        match named {
            Some(named) => commands.states().join(by, &Encoded::of(named)),
            None => Ok(()),
        }
    }
}

/// The indirect command buffers an encoder's functions may write, and what its functions encode of
/// their commands that no record holds: each buffer takes all of it, whatever the order the program
/// declared the buffers and called the functions in.
#[derive(Clone, Default)]
pub(crate) struct Written {
    buffers: Vec<IndirectCommandBuffer>,
    /// The buffers the encoder declares read alone.
    read: Vec<IndirectCommandBuffer>,
    stated: Stated,
    /// Whether a kernel copies dispatches.
    copies: bool,
    /// Whether a function copies render commands.
    copies_draws: bool,
}

impl Written {
    /// The encoder that records into `building` declares `commands` written (`useResource:usage:`).
    ///
    /// Err: [`Refusal::OtherDevice`]; as [`encode`](Self::encode) and
    /// [`copies_draws`](Self::copies_draws), of what the encoder's functions encoded before.
    pub(crate) fn declare(
        &mut self,
        building: &mut Building,
        commands: &IndirectCommandBuffer,
    ) -> Result<(), Error> {
        if !commands.is_of(building.device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        self.stated.joins(building, commands)?;
        let by = building.uncommitted();
        if !self.buffers.iter().any(|written| written.is(commands)) {
            self.buffers.push(commands.clone());
        }
        self.copied(by)?;
        self.no_mesh_copies()
    }

    /// The encoder that records into `building` declares `commands` read: a function may copy its
    /// commands.
    ///
    /// Err: as [`declare`](Self::declare).
    pub(crate) fn declare_read(
        &mut self,
        building: &mut Building,
        commands: &IndirectCommandBuffer,
    ) -> Result<(), Error> {
        if !commands.is_of(building.device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if !self.read.iter().any(|read| read.is(commands)) {
            self.read.push(commands.clone());
            self.copied(building.uncommitted())?;
        }
        Ok(())
    }

    /// The same of the encoder's next piece, which records into `building`: it lets its functions
    /// write what the piece before it did.
    ///
    /// Err: as [`encode`](Self::encode).
    pub(crate) fn again(&self, building: &mut Building) -> Result<(), Error> {
        for commands in &self.buffers {
            self.stated.joins(building, commands)?;
        }
        self.copied(building.uncommitted())
    }

    /// A kernel the encoder that records into `building` runs copies dispatches, of any buffer the
    /// encoder declares to any it declares written.
    ///
    /// Err: [`IndirectCommandsKind::UndeclaredCommands`] where it declares no buffer of dispatches
    /// written; as [`CommandStates::join`](crate::command_states::CommandStates::join).
    pub(crate) fn copies(&mut self, building: &mut Building) -> Result<(), Error> {
        if !(self.buffers.iter()).any(|commands| commands.dispatches().is_ok()) {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::UndeclaredCommands,
            }));
        }
        self.copies = true;
        self.copied(building.uncommitted())
    }

    /// A function the encoder that records into `building` runs copies draws, of any buffer the
    /// encoder declares to any it declares written.
    ///
    /// Err: [`IndirectCommandsKind::UndeclaredCommands`] where it declares no buffer of draws
    /// written while one lives in the encoder's program that holds what no record does
    /// ([`undeclared_copies`]);
    /// [`IndirectCommandsKind::CommandCopies`] where one declared written is of mesh draws, whose
    /// sizes, object threadgroup memory and state the copy would leave behind; as
    /// [`CommandStates::takes_copies`](crate::command_states::CommandStates::takes_copies).
    pub(crate) fn copies_draws(&mut self, building: &mut Building) -> Result<(), Error> {
        self.copies_draws = true;
        self.no_mesh_copies()?;
        if !(self.buffers.iter()).any(|commands| commands.check_draws().is_ok()) {
            return undeclared_copies(building.device.program());
        }
        self.copied(building.uncommitted())
    }

    /// Err: as [`copies_draws`](Self::copies_draws).
    fn no_mesh_copies(&self) -> Result<(), Error> {
        match self.copies_draws && self.buffers.iter().any(|own| own.meshes().is_ok()) {
            true => Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::CommandCopies,
            })),
            false => Ok(()),
        }
    }

    /// Where a function copies commands, each buffer `by` lets it write takes what the commands of
    /// each one of their kind it may read hold.
    fn copied(&self, by: &Arc<Uncommitted>) -> Result<(), Error> {
        if self.copies_draws {
            let draws = |of: &&IndirectCommandBuffer| of.check_draws().is_ok();
            let mut held = HeldDraws::default();
            for commands in self.buffers.iter().chain(&self.read).filter(draws) {
                commands.names_states();
                held.join(&commands.states().draws_copied_from(by));
            }
            for commands in self.buffers.iter().filter(draws) {
                commands.keeps(commands.states().takes_copies(by, &held)?);
            }
        }
        if !self.copies {
            return Ok(());
        }
        let mut held = Encoded::default();
        for commands in self.buffers.iter().chain(&self.read) {
            if commands.dispatches().is_ok() {
                held = held.joined(&commands.states().copied_from(by));
            }
        }
        for commands in &self.buffers {
            if commands.dispatches().is_ok() {
                commands.states().join(by, &held)?;
            }
        }
        Ok(())
    }

    /// Functions the encoder that records into `building` runs encode `stated`.
    ///
    /// Err: [`IndirectCommandsKind::UndeclaredCommands`] where the encoder declares no buffer of
    /// their kind written, but for draws of triangles that keep their state and have no barrier; as
    /// [`CommandStates::join`](crate::command_states::CommandStates::join) and
    /// [`CommandStates::join_draws`](crate::command_states::CommandStates::join_draws).
    pub(crate) fn encode(&mut self, building: &mut Building, stated: &Stated) -> Result<(), Error> {
        let declares = |of: fn(&IndirectCommandBuffer) -> bool| self.buffers.iter().any(of);
        if stated.dispatches.is_some() && !declares(|own| own.dispatches().is_ok())
            || stated.meshes.is_some() && !declares(|own| own.meshes().is_ok())
            || !stated.draws.without_states().beyond_triangles().is_empty()
                && !declares(|own| own.check_draws().is_ok())
            || (stated.draws.states() || stated.barrier)
                && !declares(|own| own.dispatches().is_err())
        {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::UndeclaredCommands,
            }));
        }
        for commands in &self.buffers {
            stated.joins(building, commands)?;
        }
        self.stated.join(stated);
        Ok(())
    }
}

/// Whether a function of `program` that copies render commands may run where its encoder declares no
/// buffer of them written: what a buffer the encoder declares takes of the commands copied to it,
/// nothing takes there.
///
/// Err: [`Gap::IndirectCommandBuffers`] of [`IndirectCommandsKind::UndeclaredCommands`] while a
/// buffer the program may name lives whose commands hold what no record does.
pub(crate) fn undeclared_copies(program: &Arc<Program>) -> Result<(), Error> {
    match program.of_commands().live(Lives::KeptCommands) {
        0 => Ok(()),
        _ => Err(Error::Unsupported(Gap::IndirectCommandBuffers {
            kind: IndirectCommandsKind::UndeclaredCommands,
        })),
    }
}

/// What the modules of functions name of the dispatches, or of the mesh draws, they encode.
#[derive(Clone, Default, PartialEq)]
pub(crate) struct Named {
    /// The threadgroup sizes, of a mesh draw its mesh function's, in order, each with whether of a
    /// grid in threads, whose last threadgroup may be partial.
    sizes: Vec<([u32; 3], bool)>,
    /// The sizes of a mesh draw's object threadgroups.
    objects: Vec<[u32; 3]>,
    /// A size a function found as it ran, likewise.
    read: Option<bool>,
    /// By index, in order: the largest threadgroup memory length, of a mesh draw its object
    /// function's.
    lengths: Vec<(u32, u32)>,
    /// A threadgroup memory length, or the index of one, a function found as it ran.
    lengths_read: bool,
    /// A barrier.
    barrier: bool,
    /// A dispatch's pipeline state.
    state: bool,
}

/// The pipeline states whose ID the program asked for
/// ([`ComputePipelineState::gpu_resource_id`], `RenderPipelineState::gpu_resource_id`): the ones a
/// function can give a command, as an ID is all it can take one by. And the render states the CPU
/// gave a command, which a copy may give another. Kept by nothing here: as with Metal, the program
/// keeps the state of a command until the command buffers that run it have completed.
pub(crate) struct NamedStates<T>(Mutex<Asked<T>>);

/// What [`NamedStates`] holds.
struct Asked<T> {
    /// In the order they were asked for.
    states: Vec<Weak<T>>,
    /// One of them lives no more.
    gone: bool,
}

impl<T> Asked<T> {
    /// Leaves those that live.
    fn sweep(&mut self) {
        let asked = self.states.len();
        self.states.retain(|state| state.strong_count() > 0);
        self.gone |= self.states.len() < asked;
    }
}

impl<T> Default for NamedStates<T> {
    fn default() -> Self {
        NamedStates(Mutex::new(Asked {
            states: Vec::new(),
            gone: false,
        }))
    }
}

impl<T> NamedStates<T> {
    /// The program has the ID of `state`, from now on.
    pub(crate) fn add(&self, state: &Arc<T>) {
        let mut asked = lock(&self.0);
        // As the list would grow: it then holds twice as many as lived together, at most.
        if asked.states.len() == asked.states.capacity() {
            asked.sweep();
        }
        asked.states.push(Arc::downgrade(state));
    }

    /// For the device tests: how many it holds, those that live and those that do not.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn held_for_test(&self) -> usize {
        lock(&self.0).states.len()
    }

    /// Those that live, in the order they were asked for.
    pub(crate) fn live(&self) -> Vec<Arc<T>> {
        (lock(&self.0).states.iter())
            .filter_map(Weak::upgrade)
            .collect()
    }

    /// Whether the program may hold the ID of a state that lives no more: of one here, or of one of
    /// an earlier process, whose numbers it granted
    /// ([`Device::grant_pipeline_state_ids`](crate::Device::grant_pipeline_state_ids)). A command
    /// a kernel gives it runs nothing, so an execution looks at each command's state even where
    /// one state alone is left for them.
    pub(crate) fn outlived(&self) -> bool {
        let mut asked = lock(&self.0);
        asked.sweep();
        asked.gone || crate::state_ids::granted()
    }
}

/// What functions may encode of a buffer's dispatches, or of its mesh draws, that no record holds.
#[derive(Clone, Default)]
pub(crate) struct Encoded {
    named: Named,
    /// Kernels copy commands, with what the fields below hold of them beside their dispatches.
    copied: bool,
    /// A command they copy has what an execution takes from the CPU's encoding alone: a kernel
    /// buffer's stride, an imageblock's size, or more workgroups than the device dispatches.
    apart: bool,
    /// The pipeline states of the commands they copy, each once, in the order they were found.
    states: Vec<ComputePipelineState>,
}

impl PartialEq for Encoded {
    fn eq(&self, other: &Encoded) -> bool {
        let Encoded {
            named,
            copied,
            apart,
            states,
        } = self;
        let same = |(own, other): (&ComputePipelineState, &_)| own.is(other);
        *named == other.named
            && [*copied, *apart] == [other.copied, other.apart]
            && states.len() == other.states.len()
            && states.iter().zip(&other.states).all(same)
    }
}

impl Named {
    /// Takes `fact`, of a function. Answers whether it is one of what the function encodes.
    pub(crate) fn state(&mut self, fact: RuntimeFact) -> bool {
        match fact {
            RuntimeFact::EncodedDispatch { size, threads } => match size {
                Some(size) => self.size(size, threads),
                None => self.read = Some(self.read.unwrap_or(false) | threads),
            },
            RuntimeFact::EncodedMeshThreadgroup { stage, size } => match (stage, size) {
                (Stage::Object, Some(size)) => self.object(size),
                (_, Some(size)) => self.size(size, false),
                (_, None) => self.read = Some(false),
            },
            RuntimeFact::EncodedThreadgroupMemory { index, length }
            | RuntimeFact::EncodedObjectMemory { index, length } => match (index, length) {
                (Some(index), Some(length)) => self.length(index, length),
                _ => self.lengths_read = true,
            },
            RuntimeFact::EncodedBarrier => self.barrier = true,
            RuntimeFact::EncodedDispatchState => self.state = true,
            _ => return false,
        }
        true
    }

    fn size(&mut self, size: [u32; 3], threads: bool) {
        match self.sizes.binary_search_by_key(&size, |&(size, _)| size) {
            Ok(at) => self.sizes[at].1 |= threads,
            Err(at) => self.sizes.insert(at, (size, threads)),
        }
    }

    fn object(&mut self, size: [u32; 3]) {
        if let Err(at) = self.objects.binary_search(&size) {
            self.objects.insert(at, size);
        }
    }

    fn length(&mut self, index: u32, length: u32) {
        match self.lengths.binary_search_by_key(&index, |&(at, _)| at) {
            Ok(at) => self.lengths[at].1 = self.lengths[at].1.max(length),
            Err(_) if length == 0 => {}
            Err(at) => self.lengths.insert(at, (index, length)),
        }
    }

    /// Both what `self` and what `other` hold.
    pub(crate) fn joined(&self, other: &Named) -> Named {
        let mut joined = self.clone();
        for &(size, threads) in &other.sizes {
            joined.size(size, threads);
        }
        for &size in &other.objects {
            joined.object(size);
        }
        for &(index, length) in &other.lengths {
            joined.length(index, length);
        }
        joined.read = match (self.read, other.read) {
            (Some(own), Some(other)) => Some(own | other),
            (own, other) => own.or(other),
        };
        joined.lengths_read |= other.lengths_read;
        joined.barrier |= other.barrier;
        joined.state |= other.state;
        joined
    }
}

/// Puts each of `more` among `states` that is not among them: every one once, in the order given.
fn add<'a>(
    states: &mut Vec<ComputePipelineState>,
    more: impl IntoIterator<Item = &'a ComputePipelineState>,
) {
    let mut more = more.into_iter().peekable();
    if more.peek().is_some() {
        let mut held: HashSet<_> = states.iter().map(place).collect();
        states.extend(more.filter(|state| held.insert(place(state))).cloned());
    }
}

/// What tells a pipeline state from every other that lives.
fn place(state: &ComputePipelineState) -> *const () {
    Arc::as_ptr(&state.inner).cast()
}

impl Encoded {
    /// What functions encode whose modules name `named`.
    pub(crate) fn of(named: &Named) -> Encoded {
        Encoded {
            named: named.clone(),
            ..Encoded::default()
        }
    }

    /// What a kernel copies of commands of which the CPU encoded `dispatched`, each with whether it
    /// has a barrier and whether a kernel buffer of it has a stride.
    pub(crate) fn copied<'a>(
        dispatched: impl Iterator<Item = (&'a Dispatched, bool, bool)>,
    ) -> Encoded {
        let mut encoded = Encoded {
            copied: true,
            ..Encoded::default()
        };
        let mut states = Vec::new();
        let given = dispatched.filter_map(|(own, barrier, strides)| {
            if let Some(size) = own.size {
                encoded.named.size(size, own.ragged);
            }
            for &(index, length) in &own.lengths {
                encoded.named.length(index, length);
            }
            encoded.named.barrier |= barrier;
            encoded.apart |= strides || set_apart(own);
            own.state.as_ref()
        });
        add(&mut states, given);
        Encoded { states, ..encoded }
    }

    /// The same, for commands that inherit the encoder's pipeline state, which take none.
    pub(crate) fn without_states(&self) -> Encoded {
        Encoded {
            named: Named {
                state: false,
                ..self.named.clone()
            },
            states: Vec::new(),
            ..self.clone()
        }
    }

    /// Whether a command may have a pipeline state that a kernel copied or gave it.
    pub(crate) fn gives_states(&self) -> bool {
        self.named.state || !self.states.is_empty()
    }

    /// Whether a kernel gives a command its pipeline state, one whose ID the program may ask for
    /// until the command buffer that runs the kernel is committed.
    pub(crate) fn names_states(&self) -> bool {
        self.named.state
    }

    /// The pipeline states commands may have of which the CPU encoded `own`, with kernel buffers
    /// of `strides`, each once: its own, those a kernel may have copied to them and, where one may
    /// have given them another, those `named`. None where nothing gave them any, or where they
    /// inherit the encoder's.
    ///
    /// Err: [`IndirectCommandsKind::CommandCopies`] where a copy may have brought or taken what no
    /// record holds of a command.
    pub(crate) fn states_of(
        &self,
        own: &Dispatched,
        strides: &[u32],
        named: &[ComputePipelineState],
    ) -> Result<Vec<ComputePipelineState>, Error> {
        if self.copied && (self.apart || !strides.is_empty() || set_apart(own)) {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::CommandCopies,
            }));
        }
        let mut states = Vec::from_iter(own.state.clone());
        let named = if self.named.state { named } else { &[] };
        add(&mut states, self.states.iter().chain(named));
        Ok(states)
    }

    /// The one of [`states_of`](Self::states_of) that a command has whose record's word is `word`:
    /// none where the word is another's, that of a state that lives no more.
    pub(crate) fn state_at(
        &self,
        word: u32,
        (own, strides): (&Dispatched, &[u32]),
        named: &[ComputePipelineState],
    ) -> Option<ComputePipelineState> {
        let states = self.states_of(own, strides, named).ok()?;
        (states.into_iter()).find(|state| state.command_word() == word)
    }

    /// Both what `self` and what `other` hold.
    pub(crate) fn joined(&self, other: &Encoded) -> Encoded {
        let mut joined = self.clone();
        joined.named = self.named.joined(&other.named);
        joined.copied |= other.copied;
        joined.apart |= other.apart;
        add(&mut joined.states, &other.states);
        joined
    }

    /// Whether functions may encode a dispatch, or a mesh draw, of a command the CPU encoded none
    /// of.
    pub(crate) fn encodes(&self) -> bool {
        !self.named.sizes.is_empty() || self.named.read.is_some()
    }

    /// Whether a function may give a command a barrier.
    pub(crate) fn barrier(&self) -> bool {
        self.named.barrier
    }

    /// Whether a function gave a command a threadgroup size, a threadgroup memory length or the index
    /// of one that it found as it ran, which the command's record alone says.
    pub(crate) fn found(&self) -> bool {
        self.named.read.is_some() || self.named.lengths_read
    }

    /// Checks that functions named every threadgroup memory length they gave mesh draws' object
    /// functions as a constant.
    ///
    /// Err: [`IndirectCommandsKind::EncodedSizes`] for a length, or the index of one, that a
    /// function found as it ran.
    pub(crate) fn known_lengths(&self) -> Result<(), Error> {
        match self.named.lengths_read {
            true => Err(sizes()),
            false => Ok(()),
        }
    }

    /// The sizes of mesh draws' threadgroups that functions named: the object function's and the
    /// mesh function's.
    ///
    /// Err: [`IndirectCommandsKind::EncodedSizes`] for one a function found as it ran, of a pipeline
    /// that does not run `any` Metal lets a draw name.
    pub(crate) fn mesh_sizes(
        &self,
        any: bool,
    ) -> Result<(&[[u32; 3]], impl Iterator<Item = [u32; 3]> + '_), Error> {
        match self.named.read.is_some() && !any {
            true => Err(sizes()),
            false => Ok((
                &self.named.objects,
                self.named.sizes.iter().map(|&(size, _)| size),
            )),
        }
    }

    /// The threadgroup memory lengths a command runs with to which the CPU gave `own`, by index in
    /// order: the largest that it or a function gave.
    pub(crate) fn lengths(&self, own: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut lengths = self.named.lengths.clone();
        for &(index, length) in own {
            match lengths.binary_search_by_key(&index, |&(at, _)| at) {
                Ok(at) => lengths[at].1 = lengths[at].1.max(length),
                Err(at) => lengths.insert(at, (index, length)),
            }
        }
        lengths
    }

    /// What the pipelines are made for that run commands of which the CPU encoded `own`, whichever
    /// of it and the functions encoded each last: one for each size, or one for all where the
    /// kernel, which takes threadgroup memory where `memory`, runs in `tiles`, whatever the size.
    /// And whether a command may need another, as a function [`found`](Self::found) its size or a
    /// length the kernel takes: none is made for sure where that is a length. No command does where
    /// `found` is false, as of an execution ahead of the function.
    pub(crate) fn runs(
        &self,
        own: &Dispatched,
        tiles: bool,
        memory: bool,
        found: bool,
    ) -> (Vec<Dispatched>, bool) {
        if found && memory && self.named.lengths_read {
            return (Vec::new(), true);
        }
        let mut base = Dispatched {
            lengths: self.lengths(&own.lengths),
            ..own.clone()
        };
        if tiles {
            let size = own.size.or(self.named.sizes.first().map(|&(size, _)| size));
            base.size = Some(size.unwrap_or([1; 3]));
            return (vec![base], false);
        }
        // A size found of a grid in threads may be any of these, its last threadgroup partial.
        let partial = found && self.named.read == Some(true);
        base.ragged |= partial;
        let mut runs = Vec::with_capacity(self.named.sizes.len() + 1);
        if let Some(size) = own.size {
            if !self.named.sizes.iter().any(|&(of, _)| of == size) {
                runs.push(base.clone());
            }
        }
        for &(size, threads) in &self.named.sizes {
            let mut run = base.clone();
            // What the CPU's dispatch of the size asks, it asks beside the functions'.
            let same = own.size == Some(size);
            run.ragged = threads || partial || same && own.ragged;
            run.beyond = [false, same && own.beyond[1]];
            run.size = Some(size);
            runs.push(run);
        }
        (runs, found && self.named.read.is_some())
    }
}

/// Whether the CPU gave a command what only its own encoding tells an execution.
fn set_apart(own: &Dispatched) -> bool {
    own.imageblock != [1, 1] || own.beyond != [false; 2]
}

/// The refusal of sizes no pipeline can be made for as an execution is encoded.
fn sizes() -> Error {
    Error::Unsupported(Gap::IndirectCommandBuffers {
        kind: IndirectCommandsKind::EncodedSizes,
    })
}

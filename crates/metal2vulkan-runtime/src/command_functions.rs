//! What functions encode of an indirect command buffer's dispatches that no record holds
//! (`compute_command`): the threadgroup sizes, the threadgroup memory and whether a barrier
//! ([`Encoded`]), which the translator states of a kernel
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
//! A draw's primitive type is the one thing of a function's draw that a pipeline is made for: the
//! types ([`Types`], `RuntimeFact::EncodedDraw`) join a buffer of draws the same way, and an
//! execution of commands of several draws each under every one, its record's word of the type its
//! count (`IndirectDrawLayout::draws`).
//!
//! [`CommandStates::join`]: crate::command_states::CommandStates::join
//! [`CommandStates::reset`]: crate::command_states::CommandStates::reset

use std::sync::Arc;

use metal2vulkan::metal::PrimitiveType;
use metal2vulkan::pipeline::RuntimeFact;

use crate::command::Building;
use crate::command_states::{Dispatched, Uncommitted};
use crate::error::{Error, Gap, IndirectCommandsKind, Refusal};
use crate::indirect::IndirectCommandBuffer;

/// The primitive types functions may give the draws of a buffer: a bit for each
/// `MTLPrimitiveType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Types(u8);

impl Types {
    /// The bit of triangles, the type of a command nothing else is known of.
    const TRIANGLES: u8 = 1 << PrimitiveType::Triangle as u8;

    /// Takes `fact`, of a function. Answers whether it is of a draw the function encodes.
    pub(crate) fn state(&mut self, fact: RuntimeFact) -> bool {
        let RuntimeFact::EncodedDraw { primitive_type, .. } = fact else {
            return false;
        };
        for of in PrimitiveType::ALL {
            if primitive_type.is_none_or(|own| own == *of) {
                self.0 |= 1 << of.as_raw();
            }
        }
        true
    }

    /// Both what `self` and what `other` hold.
    pub(crate) fn joined(self, other: Types) -> Types {
        Types(self.0 | other.0)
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

/// The indirect command buffers an encoder's functions may write, and what its functions encode of
/// their commands that no record holds: each buffer takes all of it, whatever the order the program
/// declared the buffers and called the functions in.
#[derive(Clone, Default)]
pub(crate) struct Written {
    buffers: Vec<IndirectCommandBuffer>,
    /// Of dispatches; none before the first function that encodes any.
    dispatches: Option<Encoded>,
    draws: Types,
}

impl Written {
    /// The encoder that records into `building` declares `commands` written (`useResource:usage:`).
    ///
    /// Err: [`Refusal::OtherDevice`]; as [`encode`](Self::encode), of what the encoder's functions
    /// encoded before.
    pub(crate) fn declare(
        &mut self,
        building: &mut Building,
        commands: &IndirectCommandBuffer,
    ) -> Result<(), Error> {
        if !commands.is_of(building.device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let by = building.uncommitted();
        joins(by, commands, self.dispatches.as_ref(), self.draws)?;
        if !self.buffers.iter().any(|written| written.is(commands)) {
            self.buffers.push(commands.clone());
        }
        Ok(())
    }

    /// The same of the encoder's next piece, which records into `building`: it lets its functions
    /// write what the piece before it did.
    ///
    /// Err: as [`encode`](Self::encode).
    pub(crate) fn again(&self, building: &mut Building) -> Result<(), Error> {
        for commands in &self.buffers {
            let by = building.uncommitted();
            joins(by, commands, self.dispatches.as_ref(), self.draws)?;
        }
        Ok(())
    }

    /// Functions the encoder that records into `building` runs encode `dispatches` and `draws`.
    ///
    /// Err: [`IndirectCommandsKind::UndeclaredCommands`] where the encoder declares no buffer of
    /// their kind written, but for draws of triangles; as
    /// [`CommandStates::join`](crate::command_states::CommandStates::join) and
    /// [`CommandStates::join_draws`](crate::command_states::CommandStates::join_draws).
    pub(crate) fn encode(
        &mut self,
        building: &mut Building,
        dispatches: Option<&Encoded>,
        draws: Types,
    ) -> Result<(), Error> {
        let declares = |dispatches: bool| {
            (self.buffers.iter()).any(|commands| commands.dispatches().is_ok() == dispatches)
        };
        if dispatches.is_some() && !declares(true)
            || !draws.beyond_triangles().is_empty() && !declares(false)
        {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::UndeclaredCommands,
            }));
        }
        let by = building.uncommitted();
        for commands in &self.buffers {
            joins(by, commands, dispatches, draws)?;
        }
        if let Some(dispatches) = dispatches {
            self.dispatches = Some(match &self.dispatches {
                Some(own) => own.joined(dispatches),
                None => dispatches.clone(),
            });
        }
        self.draws = self.draws.joined(draws);
        Ok(())
    }
}

/// `commands`, which `by` lets functions write that encode `dispatches` and `draws`, take those of
/// their kind.
fn joins(
    by: &Arc<Uncommitted>,
    commands: &IndirectCommandBuffer,
    dispatches: Option<&Encoded>,
    draws: Types,
) -> Result<(), Error> {
    match (commands.dispatches().is_ok(), dispatches) {
        (true, Some(dispatches)) => commands.states().join(by, dispatches),
        (true, None) => Ok(()),
        (false, _) => {
            let first = commands.states().join_draws(by, draws)?;
            commands.keeps(first);
            Ok(())
        }
    }
}

/// What functions may encode of a buffer's dispatches that no record holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Encoded {
    /// The threadgroup sizes, in order, each with whether of a grid in threads, whose last
    /// threadgroup may be partial.
    sizes: Vec<([u32; 3], bool)>,
    /// A size a function found as it ran, likewise.
    read: Option<bool>,
    /// By index, in order: the largest threadgroup memory length.
    lengths: Vec<(u32, u32)>,
    /// A threadgroup memory length, or the index of one, a function found as it ran.
    lengths_read: bool,
    /// A barrier.
    barrier: bool,
}

impl Encoded {
    /// Takes `fact`, of a kernel. Answers whether it is one of what the kernel encodes.
    pub(crate) fn state(&mut self, fact: RuntimeFact) -> bool {
        match fact {
            RuntimeFact::EncodedDispatch { size, threads } => match size {
                Some(size) => self.size(size, threads),
                None => self.read = Some(self.read.unwrap_or(false) | threads),
            },
            RuntimeFact::EncodedThreadgroupMemory { index, length } => match (index, length) {
                (Some(index), Some(length)) => self.length(index, length),
                _ => self.lengths_read = true,
            },
            RuntimeFact::EncodedBarrier => self.barrier = true,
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

    fn length(&mut self, index: u32, length: u32) {
        match self.lengths.binary_search_by_key(&index, |&(at, _)| at) {
            Ok(at) => self.lengths[at].1 = self.lengths[at].1.max(length),
            Err(_) if length == 0 => {}
            Err(at) => self.lengths.insert(at, (index, length)),
        }
    }

    /// Both what `self` and what `other` hold.
    pub(crate) fn joined(&self, other: &Encoded) -> Encoded {
        let mut joined = self.clone();
        for &(size, threads) in &other.sizes {
            joined.size(size, threads);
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
        joined
    }

    /// Whether functions may dispatch a command the CPU encoded no dispatch of.
    pub(crate) fn dispatches(&self) -> bool {
        !self.sizes.is_empty() || self.read.is_some()
    }

    /// Whether a function may give a command a barrier.
    pub(crate) fn barrier(&self) -> bool {
        self.barrier
    }

    /// Checks that functions named every threadgroup memory length they gave as a constant.
    ///
    /// Err: [`IndirectCommandsKind::EncodedSizes`] for a length, or the index of one, that a
    /// function found as it ran.
    pub(crate) fn known_lengths(&self) -> Result<(), Error> {
        match self.lengths_read {
            true => Err(sizes()),
            false => Ok(()),
        }
    }

    /// The threadgroup memory lengths a command runs with of which the CPU encoded `own`: by index,
    /// in order, the largest that it or a function gave.
    pub(crate) fn lengths(&self, own: &Dispatched) -> Vec<(u32, u32)> {
        let mut lengths = self.lengths.clone();
        for &(index, length) in &own.lengths {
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
    ///
    /// Err: [`IndirectCommandsKind::EncodedSizes`] for a size, or a length the kernel takes, that a
    /// function found as it ran.
    pub(crate) fn runs(
        &self,
        own: &Dispatched,
        tiles: bool,
        memory: bool,
    ) -> Result<Vec<Dispatched>, Error> {
        if memory {
            self.known_lengths()?;
        }
        let mut base = Dispatched {
            lengths: self.lengths(own),
            ..own.clone()
        };
        if tiles {
            let size = own.size.or(self.sizes.first().map(|&(size, _)| size));
            base.size = Some(size.unwrap_or([1; 3]));
            return Ok(vec![base]);
        }
        if self.read.is_some() {
            return Err(sizes());
        }
        let mut runs = Vec::with_capacity(self.sizes.len() + 1);
        if let Some(size) = own.size {
            if !self.sizes.iter().any(|&(of, _)| of == size) {
                runs.push(base.clone());
            }
        }
        for &(size, threads) in &self.sizes {
            let mut run = base.clone();
            // What the CPU's dispatch of the size asks, it asks beside the functions'.
            let same = own.size == Some(size);
            run.ragged = threads || same && own.ragged;
            run.beyond = [false, same && own.beyond[1]];
            run.size = Some(size);
            runs.push(run);
        }
        Ok(runs)
    }
}

/// The refusal of sizes no pipeline can be made for as an execution is encoded.
fn sizes() -> Error {
    Error::Unsupported(Gap::IndirectCommandBuffers {
        kind: IndirectCommandsKind::EncodedSizes,
    })
}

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
//! [`CommandStates::join`]: crate::command_states::CommandStates::join
//! [`CommandStates::reset`]: crate::command_states::CommandStates::reset

use metal2vulkan::pipeline::RuntimeFact;

use crate::command_states::Dispatched;
use crate::error::{Error, Gap, IndirectCommandsKind};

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
        if memory && self.lengths_read {
            return Err(sizes());
        }
        let mut base = Dispatched {
            lengths: self.lengths.clone(),
            ..own.clone()
        };
        for &(index, length) in &own.lengths {
            match base.lengths.binary_search_by_key(&index, |&(at, _)| at) {
                Ok(at) => base.lengths[at].1 = base.lengths[at].1.max(length),
                Err(at) => base.lengths.insert(at, (index, length)),
            }
        }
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

//! The pipeline states of the commands of an indirect command buffer made without
//! `inheritPipelineState` (`-[MTLIndirectRenderCommand setRenderPipelineState:]`).
//!
//! No record holds a command's state: a graphics pipeline a command would name lies in an
//! indirect execution set, which few drivers offer. The CPU sets every state, so the buffer keeps
//! them here, by command, and an execution draws the range as runs of neighbouring commands of one
//! state, each an execution with that state (`RenderCommandEncoder::execute_commands_in_buffer`).
//!
//! The runs are the ones the commands had when the execution was encoded, where Metal reads each
//! command's state as the GPU reaches it. So a command that a command buffer not yet committed
//! executes, copies or copies over keeps the state it had there: setting another is refused
//! ([`IndirectCommandsKind::StateAfterExecution`]). A blit's copy gives its commands their states
//! as it is encoded, for what is encoded after it.

use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

use crate::device::lock;
use crate::error::{Error, Gap, IndirectCommandsKind};
use crate::render::RenderPipelineState;

/// What a command buffer holds from its first execution or copy of commands of their own state
/// until its commit ends it, or its drop does.
pub(crate) struct Uncommitted;

/// The states of a buffer's commands.
pub(crate) struct CommandStates(Mutex<States>);

struct States {
    /// By command: none where none was set since the command was made or reset.
    of: Vec<Option<RenderPipelineState>>,
    /// The commands read, or copied over, by command buffers not yet committed.
    read: Vec<(Weak<Uncommitted>, Range<u32>)>,
}

impl States {
    /// Whether a command buffer not yet committed, other than `but`, reads or copies over one of
    /// `range`.
    fn read(&mut self, range: &Range<u32>, but: Option<&Arc<Uncommitted>>) -> bool {
        self.read.retain(|(by, _)| by.strong_count() > 0);
        (self.read.iter())
            .filter(|(by, _)| but.is_none_or(|but| by.as_ptr() != Arc::as_ptr(but)))
            .any(|(_, read)| read.start < range.end && range.start < read.end)
    }

    /// `by` reads commands `range`.
    fn reads(&mut self, by: &Arc<Uncommitted>, range: Range<u32>) {
        self.read.retain(|(by, _)| by.strong_count() > 0);
        let by = Arc::downgrade(by);
        if !(self.read.iter()).any(|(read, of)| read.ptr_eq(&by) && *of == range) {
            self.read.push((by, range));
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
    /// Those of a new buffer of `commands` commands: none set.
    pub(crate) fn new(commands: u32) -> CommandStates {
        CommandStates(Mutex::new(States {
            of: vec![None; commands as usize],
            read: Vec::new(),
        }))
    }

    /// Sets the state of `command`, one of the buffer's.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`].
    pub(crate) fn set(&self, command: u32, state: &RenderPipelineState) -> Result<(), Error> {
        let mut states = lock(&self.0);
        let at = command as usize;
        if states.of[at].as_ref().is_some_and(|set| set.is(state)) {
            return Ok(());
        }
        if states.read(&(command..command + 1), None) {
            return after_execution();
        }
        states.of[at] = Some(state.clone());
        Ok(())
    }

    /// Commands `range` were reset by the CPU: each has no state, but for those a command buffer
    /// not yet committed reads, which keep theirs. A reset command draws nothing under any.
    pub(crate) fn reset(&self, range: Range<u32>) {
        let mut states = lock(&self.0);
        if !states.read(&range, None) {
            states.of[places(&range)].fill(None);
        }
    }

    /// The runs of commands `range` that `by` executes, in order: each its commands and their
    /// state. A command with no state, a reset one, ends no run and begins none.
    pub(crate) fn runs(
        &self,
        by: &Arc<Uncommitted>,
        range: Range<u32>,
    ) -> Vec<(Range<u32>, RenderPipelineState)> {
        let mut states = lock(&self.0);
        let mut runs: Vec<(Range<u32>, RenderPipelineState)> = Vec::new();
        for command in range.clone() {
            let Some(state) = &states.of[command as usize] else {
                continue;
            };
            match runs.last_mut() {
                Some((run, of)) if of.is(state) => run.end = command + 1,
                _ => runs.push((command..command + 1, state.clone())),
            }
        }
        states.reads(by, range);
        runs
    }

    /// `by` copies commands `range` of `source` over those from `to` on of `destination`, whose
    /// states they then have.
    ///
    /// Err: [`IndirectCommandsKind::StateAfterExecution`] where another command buffer not yet
    /// committed reads a command the copy gives another state: what this one encoded before the
    /// copy has the states of then, as the GPU runs it before.
    pub(crate) fn copy(
        by: &Arc<Uncommitted>,
        source: &CommandStates,
        range: Range<u32>,
        destination: &CommandStates,
        to: u32,
    ) -> Result<(), Error> {
        let copied: Vec<Option<RenderPipelineState>> = lock(&source.0).of[places(&range)].to_vec();
        let into = to..to + (range.end - range.start);
        {
            let mut states = lock(&destination.0);
            let same = |(old, new): (&Option<RenderPipelineState>, &_)| match (old, new) {
                (Some(old), Some(new)) => old.is(new),
                (None, None) => true,
                _ => false,
            };
            let kept = (states.of[places(&into)].iter()).zip(&copied).all(same);
            if !kept && states.read(&into, Some(by)) {
                return after_execution();
            }
            states.of[places(&into)].clone_from_slice(&copied);
            states.reads(by, into);
        }
        lock(&source.0).reads(by, range);
        Ok(())
    }
}

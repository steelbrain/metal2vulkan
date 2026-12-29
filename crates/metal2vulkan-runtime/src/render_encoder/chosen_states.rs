//! Executions of an indirect command buffer's draws whose pipeline states a function chose
//! (`render_command::set_render_pipeline_state`, or a `copy_command` of commands of several): which
//! command has which only the GPU knows, once it ran the function, and a draw's pipeline is bound
//! before it.
//!
//! So the call cuts the pass in three, in the one command buffer. The first piece ends, storing every
//! attachment, and a blit copies the words that name the commands' states, one each
//! (`IndirectDrawLayout::state`), to memory the CPU reads. The execution is a piece of its own, which
//! the submit thread records once that copy completed (`crate::later`): it finds each command's state
//! by its word, among the ones a function can have named, and draws the range as it draws commands
//! whose states the CPU set, in runs of neighbours alike. The encoder goes on in the third piece. The
//! pieces go on with one another as those of [`RenderCommandEncoder::continue_in`] do.
//!
//! The words of every buffer that functions of the command buffer may have given states are copied at
//! once, so that several executions with no write of their commands in between wait once
//! ([`Metrics::indirect_state_trips`](crate::Metrics::indirect_state_trips)).
//!
//! A command whose word names no state draws nothing. A state no draw of the pass takes refuses the
//! execution as it is recorded, whole: [`CommandBuffer::take_refused_executions`] answers the error.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use super::{recording, RenderCommandEncoder, Source};
use crate::buffer::Buffer;
use crate::command::{Building, CommandBuffer};
use crate::command_functions::Encoded;
use crate::command_states::{Run, Runs};
use crate::counters::{Metric, Site};
use crate::error::{Error, Gap, IndirectCommandsKind};
use crate::indirect::IndirectCommandBuffer;
use crate::kept::Handle as _;
use crate::later::Later;
use crate::memory::Block;
use crate::render::RenderPipelineState;
use crate::{Device, MemoryClass};

/// A buffer of render commands a command buffer executes or lets functions write, of which a
/// function may choose the states.
pub(crate) struct Chosen {
    commands: IndirectCommandBuffer,
    /// The last copy of its states' words, and how often its commands had been written before it.
    words: Option<(u64, Buffer)>,
}

/// A copy of a buffer's words to make: of how many writes, and to where.
type Copy = (IndirectCommandBuffer, u64, Buffer);

impl Building {
    /// `commands` are of those whose states a function may choose, unless they inherit the encoder's.
    pub(crate) fn chooses(&mut self, commands: &IndirectCommandBuffer) {
        commands.names_states();
        let own = commands.size() != 0 && !commands.states().inherits();
        if own && !self.chosen.iter().any(|own| own.commands.is(commands)) {
            self.chosen.push(Chosen {
                commands: commands.clone(),
                words: None,
            });
        }
    }

    /// The words of `commands`' states, where a copy of them stands that no write came after; else
    /// where to copy them, and those of each other buffer with none, first theirs.
    ///
    /// Err: [`Error::Vulkan`] or a limit of the memory's.
    fn chosen_words(&mut self, commands: &IndirectCommandBuffer) -> Result<Vec<Copy>, Error> {
        self.chooses(commands);
        let stale = |own: &&Chosen| {
            let copied = own.words.as_ref().map(|(writes, _)| *writes);
            copied != Some(own.commands.states().writes())
        };
        let (own, others): (Vec<_>, Vec<_>) =
            (self.chosen.iter().filter(stale)).partition(|own| own.commands.is(commands));
        if own.is_empty() {
            return Ok(Vec::new());
        }
        let core = self.device.core();
        let copy = |own: &Chosen| {
            let commands = own.commands.clone();
            let writes = commands.states().writes();
            let length = commands.records_length(commands.size())
                - u64::from(commands.size()) * u64::from(commands.layout().stride());
            let memory = core.take_memory(MemoryClass::Shared, length, Site::SharedTake)?;
            let block = Arc::new(Block::new(memory, Arc::clone(core)));
            let contents = block.memory.mapping;
            let words = (self.device).buffer(block, 0, length, contents, None, None);
            Ok((commands, writes, words))
        };
        own.into_iter().chain(others).map(copy).collect()
    }
}

impl RenderCommandEncoder {
    /// Draws commands `range` of `buffer`, of which a function may have chosen the states, or, where
    /// a buffer holds the range (`held`, its offset beside it), those of `range` in it, once the GPU
    /// wrote what comes before them.
    ///
    /// Err: [`IndirectCommandsKind::ChosenStates`] for a pass that is not cut here;
    /// [`Error::Vulkan`] or a limit of the memory's, with nothing recorded, or where the command
    /// buffer cannot record on: its commit then answers the error too.
    pub(super) fn execute_chosen(
        &mut self,
        buffer: &IndirectCommandBuffer,
        range: Range<u32>,
        held: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        if let Some(reason) = self.whole_in_place() {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::ChosenStates(reason),
            }));
        }
        let runs = (buffer.states()).snapshot(self.building().uncommitted(), range);
        let copies = self.building().chosen_words(buffer)?;
        // The mode set counts the draws of every piece, each adding its own.
        (self.results).split(recording(&mut self.building), &self.core)?;
        let core = Arc::clone(self.building().device.core());
        let aside = self.command_buffer.queue().aside(&core);
        let mut piece = aside.encoder(Source::Continued(self))?;
        if let Err(error) = piece.carry(self) {
            piece.pass.resolving = false;
            return Err(error);
        }
        // Of a pass that would discard the samples it resolved, the next piece loads them.
        self.discard = false;
        self.end();
        let command_buffer = self.command_buffer.clone();
        let next = match next_piece(&command_buffer, &copies, &mut piece) {
            Ok(next) => next,
            Err(error) => {
                // The encoder records on, into what no one commits.
                *self = piece;
                command_buffer.fails(&error);
                return Err(error);
            }
        };
        let (left, next) = next;
        *self = next;
        let building = self.building();
        let waits = !copies.is_empty();
        for (commands, writes, words) in copies {
            let own = (building.chosen.iter_mut()).find(|own| own.commands.is(&commands));
            if let Some(own) = own {
                own.words = Some((writes, words));
            }
        }
        // Held behind the commit, where no handle of the program's device may be.
        let kept = |of: &Buffer| Buffer::of(Arc::clone(of.object()), Device::aside(&core));
        let words = (building.chosen.iter())
            .find(|own| own.commands.is(buffer))
            .and_then(|own| Some(kept(&own.words.as_ref()?.1)));
        building.keep_commands(buffer);
        building.reaches_anything();
        building.count_by(Metric::IndirectStateTrips, u64::from(waits));
        let (buffer, held) = (
            buffer.clone(),
            held.map(|(range, offset)| (kept(range), offset)),
        );
        let command_types = buffer.command_types();
        let record = move |_: &CommandBuffer| {
            let states = buffer.drawn_states();
            let named = words.as_ref().map(|words| StateWords::of(&buffer, words));
            let runs = named.map_or_else(Vec::new, |words| words.runs(&runs, &states));
            let held = held.as_ref().map(|(range, offset)| (range, *offset));
            piece.execute_runs(&buffer, &runs, held)?;
            piece.end_encoding();
            Ok(())
        };
        let later = Later::new(waits, command_types, aside, Box::new(record));
        building.leave_later(left, later);
        Ok(())
    }
}

/// Copies what `copies` says in `command_buffer`, whose encoder has ended, leaves a segment for the
/// pass's `piece` and goes on with the pass behind it: the segment's place and the encoder.
///
/// Err: [`Error::Vulkan`] where the command buffer cannot record.
fn next_piece(
    command_buffer: &CommandBuffer,
    copies: &[Copy],
    piece: &mut RenderCommandEncoder,
) -> Result<(usize, RenderCommandEncoder), Error> {
    if !copies.is_empty() {
        let mut blit = command_buffer.blit_command_encoder()?;
        for (commands, _, words) in copies {
            blit.copy_strips(commands, words)?;
        }
        blit.end_encoding();
    }
    let left = command_buffer.building(|building| building.leaves_segment())?;
    let mut next = command_buffer.encoder(Source::Continued(piece))?;
    if let Err(error) = next.carry(piece) {
        next.pass.resolving = false;
        return Err(error);
    }
    Ok((left, next))
}

/// The words of a buffer's commands' states, as the GPU left them.
struct StateWords<'a> {
    bytes: &'a [u8],
    /// The bytes of a command among them, and the offset of its state's word.
    each: usize,
    at: usize,
}

impl<'a> StateWords<'a> {
    /// Those of `commands` in `words`, a copy the GPU has made.
    fn of(commands: &IndirectCommandBuffer, words: &'a Buffer) -> StateWords<'a> {
        if let Some(coherence) = &commands.core().coherence {
            coherence.signal_seen(commands.core());
        }
        let layout = commands.layout();
        let bytes = words.contents().map_or(&[][..], |contents| {
            // SAFETY: the buffer is one of the runtime's own, mapped, of that length; the copy that
            // wrote it has completed, and nothing writes it again.
            unsafe { crate::readback::state_words(contents, words.length() as usize) }
        });
        StateWords {
            bytes,
            each: layout.strip_bytes() as usize,
            at: (layout.state() - layout.stride()) as usize,
        }
    }

    /// The word of command `command`.
    fn word(&self, command: u32) -> u32 {
        let at = command as usize * self.each + self.at;
        let word = self.bytes.get(at..at + 4).unwrap_or(&[0; 4]);
        u32::from_le_bytes(std::array::from_fn(|i| word[i]))
    }

    /// `runs`, of commands whose states the words name: the runs of neighbours of one of `states`
    /// each, without the commands that name none of them, whose barrier the next command has.
    fn runs(&self, runs: &Runs, states: &HashMap<u32, RenderPipelineState>) -> Vec<Run> {
        let mut named: Vec<Run> = Vec::with_capacity(runs.len());
        let mut last = 0;
        let mut barrier = false;
        for run in runs.iter() {
            barrier |= run.barrier;
            if run.meshed().is_some_and(|(own, encoded)| {
                own.sizes.is_none() && !encoded.is_some_and(Encoded::encodes)
            }) {
                continue;
            }
            let mut goes_on = false;
            for command in run.commands.clone() {
                let word = self.word(command);
                if let (true, true, Some(before)) = (goes_on, word == last, named.last_mut()) {
                    before.commands.end = command + 1;
                    continue;
                }
                goes_on = false;
                let Some(state) = states.get(&word) else {
                    continue;
                };
                named.push(Run {
                    commands: command..command + 1,
                    state: Some(state.clone()),
                    barrier,
                    ..run.clone()
                });
                (last, goes_on, barrier) = (word, true, false);
            }
        }
        named
    }
}

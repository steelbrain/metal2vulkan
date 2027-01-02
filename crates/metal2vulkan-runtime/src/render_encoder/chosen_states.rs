//! Executions of an indirect command buffer's draws that are recorded once the CPU read what
//! functions made of the commands.
//!
//! Of two things a draw needs before it, only the GPU knows which command has which, once it ran the
//! function: the pipeline state a function gave (`render_command::set_render_pipeline_state`, or a
//! `copy_command` of commands of several), and the index buffer of an indexed strip that one encoded
//! or copied (`render_command::draw_indexed_primitives`), by whose type Vulkan names the index that
//! restarts the strip ([`StripIndices`]).
//!
//! So the call cuts the pass in three, in the one command buffer. The first piece ends, storing every
//! attachment, and a blit copies the words that name the commands' states, one each
//! (`IndirectDrawLayout::state`), to memory the CPU reads, or, where one of the commands may be such a
//! strip, their records whole. The execution is a piece of its own, which the submit thread records
//! once that copy completed (`crate::later`): it finds each command's state by its word, among the
//! ones a function can have named, and a strip's indices by their address, among the device's buffers
//! in use, and draws the range as it draws commands the CPU encoded, in runs of neighbours alike. The
//! encoder goes on in the third piece. The pieces go on with one another as those of
//! [`RenderCommandEncoder::continue_in`] do, and as they are of one command buffer an image the pass
//! renders in an attachment's place, a texture's of two planes or a linear surface plane's, goes from
//! one to the next as it is: the first loads it and the last stores it.
//!
//! What the execution needs of every buffer that functions of the command buffer may have written so
//! is copied at once, so that several executions with no write of their commands in between wait once
//! ([`Metrics::indirect_state_trips`](crate::Metrics::indirect_state_trips)).
//!
//! A command whose word names no state draws nothing, and neither does a strip whose indices lie in no
//! buffer in use. A state no draw of the pass takes refuses the
//! execution as it is recorded, whole: [`CommandBuffer::take_refused_executions`] answers the error.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use metal2vulkan::metal::{IndexType, PrimitiveType};
use metal2vulkan::pipeline::IndirectDrawLayout;

use super::{recording, RenderCommandEncoder, Source};
use crate::buffer::Buffer;
use crate::command::{Building, CommandBuffer};
use crate::command_functions::Encoded;
use crate::command_states::{strips, Primitives, Run, Runs, StripIndices};
use crate::counters::{Metric, Site};
use crate::error::{Error, Gap, IndirectCommandsKind};
use crate::indirect::{IndirectCommandBuffer, Records};
use crate::kept::Handle as _;
use crate::later::Later;
use crate::memory::{Block, Reached};
use crate::render::RenderPipelineState;
use crate::{Device, MemoryClass};

/// A buffer of render commands a command buffer executes or lets functions write, of which a
/// function may choose the states or encode indexed strips.
pub(crate) struct Chosen {
    commands: IndirectCommandBuffer,
    /// The last copy of what an execution reads of them.
    copy: Option<Copy>,
}

/// What the CPU reads of a buffer's commands: its memory from the byte `first` on, as `writes`
/// writes of them left it, in `held`.
#[derive(Clone)]
struct Copy {
    writes: u64,
    first: u64,
    held: Buffer,
}

/// The first byte of its memory that an execution of `commands` reads: that of their records, where
/// one may be an indexed strip a function encoded or copied, and else that of what lies past them,
/// their states' words among it.
fn first_read(commands: &IndirectCommandBuffer) -> u64 {
    let layout = commands.layout();
    match commands.states().strips() {
        true => layout.command(0),
        false => layout.strips(commands.size(), 0),
    }
}

impl Building {
    /// `commands` are of those whose states a function may choose, unless they inherit the encoder's,
    /// or, with `strips`, of those it may encode or copy an indexed strip to.
    pub(crate) fn chooses(&mut self, commands: &IndirectCommandBuffer, strips: bool) {
        commands.names_states();
        let own = commands.size() != 0 && (strips || !commands.states().inherits());
        if own && !self.chosen.iter().any(|own| own.commands.is(commands)) {
            self.chosen.push(Chosen {
                commands: commands.clone(),
                copy: None,
            });
        }
    }

    /// The copies an execution of `commands` waits for: none where one of what it reads stands that
    /// no write came after; else theirs, and those of each other buffer with none.
    ///
    /// Err: [`Error::Vulkan`] or a limit of the memory's.
    fn chosen_copies(
        &mut self,
        commands: &IndirectCommandBuffer,
    ) -> Result<Vec<(IndirectCommandBuffer, Copy)>, Error> {
        self.chooses(commands, commands.states().strips());
        let stale = |own: &&Chosen| {
            !own.copy.as_ref().is_some_and(|copy| {
                copy.writes == own.commands.states().writes()
                    && copy.first <= first_read(&own.commands)
            })
        };
        let (own, others): (Vec<_>, Vec<_>) =
            (self.chosen.iter().filter(stale)).partition(|own| own.commands.is(commands));
        if own.is_empty() {
            return Ok(Vec::new());
        }
        let core = self.device.core();
        let copy = |own: &Chosen| {
            let commands = own.commands.clone();
            let (writes, first) = (commands.states().writes(), first_read(&commands));
            let length = commands.layout().bytes(commands.size()) - first;
            let memory = core.take_memory(MemoryClass::Shared, length, Site::SharedTake)?;
            let block = Arc::new(Block::new(memory, Arc::clone(core)));
            let contents = block.memory.mapping;
            let held = (self.device).buffer(block, 0, length, contents, None, None);
            let copy = Copy {
                writes,
                first,
                held,
            };
            Ok((commands, copy))
        };
        own.into_iter().chain(others).map(copy).collect()
    }
}

impl RenderCommandEncoder {
    /// Draws commands `range` of `buffer`, of which a function may have chosen the states or encoded
    /// indexed strips, or, where a buffer holds the range (`held`, its offset beside it), those of
    /// `range` in it, once the GPU wrote what comes before them.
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
        let (chosen, strips) = (buffer.states().chosen(&range), buffer.states().strips());
        let runs = (buffer.states()).snapshot(self.building().uncommitted(), range);
        let copies = self.building().chosen_copies(buffer)?;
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
        (self.pass.behind, piece.pass.behind) = (true, true);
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
        self.boxes_execution();
        let building = self.building();
        let waits = !copies.is_empty();
        for (commands, copy) in copies {
            let own = (building.chosen.iter_mut()).find(|own| own.commands.is(&commands));
            if let Some(own) = own {
                own.copy = Some(copy);
            }
        }
        // Held behind the commit, where no handle of the program's device may be.
        let kept = |of: &Buffer| {
            Buffer::of(
                Arc::clone(of.object()),
                Device::aside(&core, of.device().program()),
            )
        };
        let copied = (building.chosen.iter())
            .find(|own| own.commands.is(buffer))
            .and_then(|own| own.copy.as_ref())
            .map(|copy| (copy.first, kept(&copy.held)));
        building.keep_commands(buffer);
        building.reaches_anything();
        building.count_by(Metric::IndirectStateTrips, u64::from(waits));
        let (buffer, held) = (
            buffer.clone(),
            held.map(|(range, offset)| (kept(range), offset)),
        );
        let command_types = buffer.command_types();
        let record = move |_: &CommandBuffer, place: u64| {
            let states = chosen.then(|| buffer.drawn_states());
            let reached = strips.then(|| piece.core.pool.reached(&piece.core.spans, place));
            let read = (copied.as_ref()).map(|(first, held)| Commands::of(&buffer, *first, held));
            let runs = read.map_or_else(Vec::new, |commands| {
                commands.runs(&runs, states.as_ref(), reached.as_ref())
            });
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

impl RenderCommandEncoder {
    /// Takes the pixels the commands of the piece ahead may draw, which it records later, as those
    /// of a draw of this piece: of a pass that stores a converted attachment's box
    /// (`YCbCrTarget::drew`).
    fn boxes_execution(&mut self) {
        if !self.pass.boxes_draws {
            return;
        }
        let drawn = self.drawn_over(self.viewports.len());
        for t in self.pass.colors.iter_mut().flatten() {
            if let Some(y) = t.ycbcr.as_deref_mut() {
                y.drew(drawn);
            }
        }
    }
}

/// Copies what `copies` says in `command_buffer`, whose encoder has ended, leaves a segment for the
/// pass's `piece` and goes on with the pass behind it: the segment's place and the encoder.
///
/// Err: [`Error::Vulkan`] where the command buffer cannot record.
fn next_piece(
    command_buffer: &CommandBuffer,
    copies: &[(IndirectCommandBuffer, Copy)],
    piece: &mut RenderCommandEncoder,
) -> Result<(usize, RenderCommandEncoder), Error> {
    if !copies.is_empty() {
        let mut blit = command_buffer.blit_command_encoder()?;
        for (commands, copy) in copies {
            blit.copy_records(commands, copy.first, &copy.held)?;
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

/// The commands of a buffer as the GPU left them.
struct Commands<'a> {
    /// The buffer's memory from its byte `first` on.
    bytes: &'a [u8],
    first: u64,
    layout: Records,
    capacity: u32,
    inherits: bool,
}

impl<'a> Commands<'a> {
    /// Those of `commands` in `held`, a copy the GPU has made of its memory from the byte `first` on.
    fn of(commands: &IndirectCommandBuffer, first: u64, held: &'a Buffer) -> Commands<'a> {
        if let Some(coherence) = &commands.core().coherence {
            coherence.signal_seen(commands.core());
        }
        let bytes = held.contents().map_or(&[][..], |contents| {
            // SAFETY: the buffer is one of the runtime's own, mapped, of that length; the copy that
            // wrote it has completed, and nothing writes it again.
            unsafe { crate::readback::render_records(contents, held.length() as usize) }
        });
        Commands {
            bytes,
            first,
            layout: commands.layout(),
            capacity: commands.size(),
            inherits: commands.states().inherits(),
        }
    }

    /// The word at byte `at` of the buffer's memory; 0 of one the copy does not hold.
    fn word(&self, at: u64) -> u32 {
        let held = at.checked_sub(self.first).map(|at| at as usize);
        let word = held.and_then(|at| self.bytes.get(at..at + 4));
        word.map_or(0, |word| {
            u32::from_le_bytes(std::array::from_fn(|i| word[i]))
        })
    }

    /// The word that names the state of command `command`.
    fn state(&self, command: u32) -> u32 {
        let state = self.layout.state() - self.layout.stride();
        self.word(self.layout.strips(self.capacity, command) + u64::from(state))
    }

    /// What the draw of command `command` assembles, its indices those of `reached` its record names
    /// where it is an indexed strip: triangles where its record names no type, as that of a patch
    /// draw does.
    fn primitives(&self, command: u32, reached: &Reached) -> Primitives {
        let Records::Draws(layout) = self.layout else {
            return Primitives::new(PrimitiveType::Triangle);
        };
        let of = (PrimitiveType::ALL.iter().copied())
            .find(|&of| self.word(layout.draws(self.capacity, command, of)) != 0)
            .unwrap_or(PrimitiveType::Triangle);
        let record = layout.command(command);
        let (token, draw) = (
            record + u64::from(layout.index()),
            record + u64::from(layout.draw()),
        );
        let count = self.word(draw);
        if !strips(of) || count == 0 {
            return Primitives::new(of);
        }
        let indices = || {
            let (index_type, size) = match self.word(token + 12) {
                IndirectDrawLayout::INDEX_UINT16 => (IndexType::UInt16, 2),
                IndirectDrawLayout::INDEX_UINT32 => (IndexType::UInt32, 4),
                _ => return None,
            };
            let address = u64::from(self.word(token)) | u64::from(self.word(token + 4)) << 32;
            let (buffer, at) = reached.at(address, u64::from(count) * size)?;
            // The draw's first index, which the token's address is that of, counts from the binding.
            let bound = at.checked_sub(u64::from(self.word(draw + 8)) * size)?;
            (bound % size == 0).then(|| StripIndices::reached(index_type, buffer, bound))
        };
        Primitives::strip(of, indices())
    }

    /// `runs` as the commands are: the runs of neighbours alike, where `states` are the ones a
    /// function can have named, of one of them each, without the commands that name none, whose
    /// barrier the next command has; and, where indexed strips lie in buffers of `reached`, of one
    /// primitive type and one index buffer each.
    fn runs(
        &self,
        runs: &Runs,
        states: Option<&HashMap<u32, RenderPipelineState>>,
        reached: Option<&Reached>,
    ) -> Vec<Run> {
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
                let word = states.map_or(0, |_| self.state(command));
                let primitives = reached.map(|reached| self.primitives(command, reached));
                if let (true, true, Some(before)) = (goes_on, word == last, named.last_mut()) {
                    if (primitives.as_ref()).is_none_or(|own| before.primitives.takes(own)) {
                        before.commands.end = command + 1;
                        continue;
                    }
                }
                goes_on = false;
                let state = match states {
                    Some(states) => states.get(&word).cloned(),
                    None => run.state.clone(),
                };
                if state.is_none() && !self.inherits {
                    continue;
                }
                named.push(Run {
                    commands: command..command + 1,
                    state,
                    barrier,
                    primitives: primitives.unwrap_or_else(|| run.primitives.clone()),
                    // The draws of a run whose types the records say are of one.
                    other: reached.map_or_else(|| run.other.clone(), |_| None),
                });
                (last, goes_on, barrier) = (word, true, false);
            }
        }
        named
    }
}

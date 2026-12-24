//! Render encoders that go on in one rendering, across small copies between buffers.
//!
//! A program that updates a buffer between two draws ends its render encoder, encodes one
//! `copyFromBuffer:` in a blit encoder, and begins a render encoder on the same attachments, which
//! loads what the first stored. Recorded as encoded, each such copy ends a rendering and begins
//! another, with a barrier around the copy and a load and a store of the attachments.
//!
//! So a render encoder's end leaves its rendering open where nothing but the next encoder's draws
//! would find it so ([`OpenPass`]), and a render encoder on the same attachments, which loads them,
//! goes on in it. The first command that is neither ends it ([`Building::settle_pass`]), as the
//! encoder's end would have: every command takes its command buffer from
//! [`Building::current`], which does.
//!
//! Metal orders the two encoders' passes. In one rendering only what they do to their attachments is
//! ordered, so an encoder whose draws write memory leaves none open, and in one that goes on, the
//! first draw that writes memory, which an earlier encoder's may read, ends the rendering for one
//! barrier.
//!
//! A copy between two buffers is none of those commands where its order among the segment's does
//! not matter: no earlier command of the segment reads or writes the bytes it writes, and none
//! writes the bytes it reads. It is then recorded into a command buffer of its own that goes ahead
//! of the segment's in the same submission ([`Segment::ahead`](crate::command::Segment::ahead)),
//! behind the barrier that ends the command buffer before it, as the segment's first command is,
//! and its closing barrier orders it before every command of the segment. What the segment's
//! commands reach is kept as ranges of bytes ([`Uses`]), at most [`RANGES`]; what it cannot tell
//! apart it takes for the whole buffer, and past that no copy goes ahead.
//!
//! A copy that goes ahead shares its segment's end: a segment withdrawn from its submission, or
//! one whose end fails, runs neither.

use crate::blit::{CopyRun, Reach};
use crate::buffer::{Buffer, BufferInner, BufferObject};
use crate::command::Building;
use crate::counters::Metric;
use crate::device::Core;
use crate::error::Error;
use crate::hazard::Access;
use crate::kept::{ByKind, Lent};
use crate::over::Reached;
use crate::pass::{Pass, RenderPassDescriptor};
use crate::render::RenderPipelineState;
use crate::texture::{TextureInner, TextureObject};
use crate::times;
use crate::unordered::Early;
use ash::vk;
use std::sync::Arc;

/// The most ranges of bytes a segment's commands are told apart by. Past it the ranges of one
/// buffer become the one that spans them; where that leaves no room, no later copy of the segment
/// goes ahead.
pub(crate) const RANGES: usize = 128;

/// Bytes of a buffer: from the first offset up to the second, which is not one of them.
pub(crate) type Bytes = (vk::Buffer, u64, u64);

/// Bytes `start..end` of `buffer` that a segment's commands read, or may write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Used {
    buffer: vk::Buffer,
    start: u64,
    end: u64,
    written: bool,
}

impl Used {
    fn meets(&self, reach: &Reach) -> bool {
        self.buffer == reach.buffer && self.start < reach.end && reach.start < self.end
    }
}

/// What the current segment's commands reach of buffers' bytes, as far as it is known.
///
/// Every taking of the segment's command buffer counts ([`counted`](Self::counted)); one whose
/// commands' bytes are listed says so ([`listed`](Self::listed)). While every one is, the ranges
/// are all of them. Else what a command reached is one of the buffers the recording keeps, whole.
#[derive(Default)]
pub(crate) struct Uses {
    /// The times the segment's command buffer was taken for commands, or a render encoder went on in
    /// the rendering left open, and as many of them as are accounted for.
    commands: u64,
    listed: u64,
    /// The commands accounted for reached buffers the ranges do not hold: each buffer the
    /// recording keeps counts whole, the first `buffers` of them in the ranges already.
    whole: bool,
    buffers: usize,
    /// The takings and the buffers kept as the first of the copies that go ahead was recorded behind
    /// the commands so far: the buffers past those are the copies' alone, until another command.
    copied: Option<(u64, usize)>,
    /// The textures and the heaps' blocks of the recording whose memory the ranges hold already.
    textures: usize,
    blocks: usize,
    /// More ranges than are held: nothing is known apart.
    full: bool,
}

impl Uses {
    /// The segment's command buffer is taken for commands nothing is known of yet.
    #[inline]
    pub(crate) fn counted(&mut self) {
        self.commands += 1;
    }

    /// The takings so far, where every one is accounted for.
    pub(crate) fn settled(&self) -> Option<u64> {
        (self.commands == self.listed).then_some(self.commands)
    }

    /// The takings so far.
    pub(crate) fn taken(&self) -> u64 {
        self.commands
    }

    /// The commands so far are accounted for: the ranges hold what they reach, or, where not
    /// `ranges`, they read buffers the recording keeps and write none.
    pub(crate) fn listed(&mut self, ranges: bool) {
        self.listed = self.commands;
        if !ranges && !self.whole {
            (self.whole, self.buffers) = (true, 0);
        }
    }

    /// Adds bytes `start..end` of `buffer` to `ranges`.
    pub(crate) fn add(
        &mut self,
        ranges: &mut Vec<Used>,
        (buffer, start, end): Bytes,
        written: bool,
    ) {
        if start >= end || self.full {
            return;
        }
        let same = |held: &Used| held.buffer == buffer && held.written == written;
        for held in ranges.iter_mut().filter(|held| same(held)) {
            if start <= held.end && held.start <= end {
                held.start = held.start.min(start);
                held.end = held.end.max(end);
                return;
            }
        }
        let mut added = Used {
            buffer,
            start,
            end,
            written,
        };
        if ranges.len() == RANGES {
            ranges.retain(|held| {
                let joins = same(held);
                if joins {
                    added.start = added.start.min(held.start);
                    added.end = added.end.max(held.end);
                }
                !joins
            });
            if ranges.len() == RANGES {
                self.full = true;
                return;
            }
        }
        ranges.push(added);
    }

    /// A render encoder goes on in the rendering left open. It takes no command buffer and counts as
    /// one that does: what it reaches is not known until its end lists it, as an end that leaves
    /// the rendering open again does. The count, where every command before it is accounted for.
    pub(crate) fn goes_on(&mut self) -> Option<u64> {
        let settled = self.settled();
        self.counted();
        settled.map(|taken| taken + 1)
    }

    /// Whether a copy that reads `from` and writes `to` may go ahead of every command of the
    /// segment, `kept` what the recording keeps: none reaches the bytes it writes, and none writes
    /// those it reads.
    fn apart(&mut self, kept: &mut ByKind, [from, to]: &[Reach; 2]) -> bool {
        let ranges = &mut kept.ranges;
        let foreign = self.commands != self.listed;
        if foreign && !self.whole {
            (self.whole, self.buffers) = (true, 0);
        }
        if self.whole {
            let kept_by_commands = match self.copied {
                Some((commands, buffers)) if commands == self.commands => buffers,
                _ => kept.buffers.len(),
            };
            let more = kept_by_commands.saturating_sub(self.buffers);
            for buffer in kept.buffers.iter().skip(self.buffers).take(more) {
                self.add(ranges, whole(buffer), false);
            }
            self.buffers = self.buffers.max(kept_by_commands);
        }
        if foreign {
            // They may have written any buffer kept.
            ranges.iter_mut().for_each(|range| range.written = true);
            self.listed = self.commands;
        }
        for texture in kept.textures.iter().skip(self.textures) {
            match memory(texture) {
                Ok(memory) => {
                    for range in memory.into_iter().flatten() {
                        self.add(ranges, range, true);
                    }
                }
                Err(Unknown) => self.full = true,
            }
        }
        self.textures = kept.textures.len();
        for block in kept.blocks.iter().skip(self.blocks) {
            let (buffer, base) = block.memory.range(0);
            self.add(ranges, (buffer, base, base + block.memory.len), true);
        }
        self.blocks = kept.blocks.len();
        !self.full
            && !(ranges.iter()).any(|held| held.meets(to) || held.written && held.meets(from))
    }
}

/// The bytes shaders reach `buffer` in, whole.
pub(crate) fn whole(buffer: &Arc<BufferInner>) -> Bytes {
    let (reached, base) = buffer.device_range();
    (reached, base, base + buffer.length())
}

/// A texture's memory may lie in a buffer's bytes the texture does not name.
struct Unknown;

/// The bytes of buffers a command that uses `texture` may reach: those of the buffer it lies over,
/// whole, or its image's in a heap's block. None for an image of memory of its own.
fn memory(texture: &Arc<TextureInner>) -> Result<[Option<Bytes>; 2], Unknown> {
    let of = |texture: &Arc<TextureInner>| match texture.over_buffer() {
        Some(buffer) => Ok(Some(whole(buffer))),
        None => match (texture.memory_alone(), texture.bound()) {
            (_, Some(at)) => Ok(Some((at.buffer, at.base, at.base + at.len))),
            (true, None) => Ok(None),
            (false, None) => Err(Unknown),
        },
    };
    let plane = texture.plane_texture().map(of).transpose()?;
    Ok([of(texture)?, plane.flatten()])
}

/// A rendering its encoder's end left open, for a render encoder that goes on in it, with what
/// that one takes over of its state: its draws come after the first one's as after a memory
/// barrier of one encoder.
pub(crate) struct OpenPass {
    pub(crate) pass: Box<Pass>,
    pub(crate) command: vk::CommandBuffer,
    pub(crate) state: PassState,
}

/// What a render encoder's draws left of the state of its pass: the encoder's fields of these
/// names (`crate::render_encoder::RenderCommandEncoder`), an encoder's own at its making.
#[derive(Default)]
pub(crate) struct PassState {
    pub(crate) drew: bool,
    pub(crate) pass_drew: bool,
    pub(crate) took_back: bool,
    pub(crate) pixel_owed: bool,
    pub(crate) cleared: u8,
    pub(crate) unflagged: u8,
    pub(crate) read_alone: u8,
    pub(crate) early: Option<Early>,
    pub(crate) began: Option<Lent<RenderPipelineState>>,
    pub(crate) inputs: Option<vk::DescriptorSet>,
}

impl Building {
    /// Leaves the rendering of `open` open: the next command ends it, but for one that goes ahead
    /// of the segment, and a render encoder that goes on in it ([`rejoin`](Self::rejoin)).
    pub(crate) fn leave_open(&mut self, open: OpenPass) {
        debug_assert!(self.open_pass.is_none(), "one rendering at a time");
        self.open_pass = Some(open);
    }

    /// Ends the rendering an encoder's end left open, if one is.
    #[inline]
    pub(crate) fn settle_pass(&mut self) {
        if let Some(open) = self.open_pass.take() {
            self.end_pass(open);
        }
    }

    #[cold]
    #[inline(never)]
    fn end_pass(&mut self, open: OpenPass) {
        let OpenPass {
            mut pass, command, ..
        } = open;
        crate::render_encoder::end_open(self, &pass, command);
        pass.clear();
        self.gpu_kept().pass = Some(pass);
    }

    /// The rendering left open, for the render encoder `d` describes, where it goes on in it: `d`
    /// names the open pass's attachments and area, loads each or does not care for it, and asks
    /// for nothing a rendering's begin or end records; and no signal came between. It is counted
    /// ([`Metrics::renderings_joined`](crate::Metrics::renderings_joined)).
    pub(crate) fn rejoin(&mut self, d: &RenderPassDescriptor) -> Option<OpenPass> {
        let goes_on = (self.open_pass.as_ref()).is_some_and(|open| open.pass.goes_on(d));
        if !goes_on
            || self.opens_command_buffer()
            || self.owed().is_some()
            || self.unordered().is_memory()
        {
            return None;
        }
        self.count(Metric::RenderingsJoined);
        self.open_pass.take()
    }

    /// The command buffer that goes ahead of the current segment's, for a copy that reads and
    /// writes `sides` of `source` and `destination`: where a rendering is open and the copy's
    /// order among the segment's commands does not matter. Barriers order it among the copies
    /// there. `None` where it goes in its place.
    ///
    /// Err: [`Error::Vulkan`] where that command buffer cannot begin.
    pub(crate) fn goes_ahead(
        &mut self,
        source: &Buffer,
        destination: &Buffer,
        sides: [Reach; 2],
    ) -> Result<Option<vk::CommandBuffer>, Error> {
        let stays = self.open_pass.is_none()
            || self.opens_command_buffer()
            // What a command reached through an address is no buffer's the recording keeps.
            || self.reaches_past_kept()
            // A heap's resources share bytes the ranges do not tell apart (`crate::alias`).
            || source.object().placement().is_some()
            || destination.object().placement().is_some()
            // A Managed buffer's textures owe copies of their own first (`crate::over`).
            || source.managed_overs().is_some()
            || destination.managed_overs().is_some();
        if stays {
            return Ok(None);
        }
        let (uses, kept) = self.uses();
        if !uses.apart(kept, &sides) {
            return Ok(None);
        }
        let command = match &mut self.ahead {
            Some(run) => {
                let command = run.command;
                if !run.takes(sides) {
                    // It meets a copy there, or is one range too many: behind them all.
                    *run = CopyRun::of(command, sides);
                    let core = Arc::clone(self.device.core());
                    copies_between(&core.device, command);
                    self.count(Metric::BlitBarriers);
                }
                command
            }
            None => {
                let command = self.begin_ahead()?;
                self.ahead = Some(CopyRun::of(command, sides));
                command
            }
        };
        let (uses, kept) = self.uses();
        uses.copied = match uses.copied {
            Some((commands, buffers)) if commands == uses.commands => Some((commands, buffers)),
            _ => Some((uses.commands, kept.buffers.len())),
        };
        self.keep(source);
        self.keep(destination);
        self.wrote_buffer(destination);
        if destination.is_shared() {
            self.wrote_host();
        }
        // A texture over the bytes in an image of its own takes them in at its next use.
        self.overs_after(
            [(Reached::Buffer(destination.span()), Access::Write)],
            false,
        );
        self.count(Metric::CopiesAhead);
        Ok(Some(command))
    }

    /// Begins the command buffer that goes ahead of the current segment's. In the first segment
    /// with commands it takes the start timestamp, so the command buffer's pair spans its work too
    /// ([`Pair::ahead`](times::Pair::ahead)).
    fn begin_ahead(&mut self) -> Result<vk::CommandBuffer, Error> {
        let command = self.next_command()?;
        let core = Arc::clone(self.device.core());
        if let Some(pair) = self.first_stamps() {
            pair.ahead = true;
            times::write_start(&core.device, command, pair.pool, pair.ahead_query());
        }
        self.last().ahead = Some(command);
        Ok(command)
    }

    /// As the current segment's command buffer ends: ends the one that goes ahead of it, where it
    /// has one.
    ///
    /// Err: [`Error::Vulkan`] where that end fails, which the commit answers too: neither is
    /// submitted.
    pub(crate) fn end_ahead(&mut self) -> Result<(), Error> {
        let Some(run) = self.ahead.take() else {
            return Ok(());
        };
        let core = Arc::clone(self.device.core());
        self.count(Metric::BlitBarriers);
        end_copies(&core, run.command).map_err(|result| self.unended(result))
    }

    /// A copy command that reaches `sides`, for which `touch` takes the segment's command buffer:
    /// its bytes are listed where that took it for nothing else ([`Uses`]).
    pub(crate) fn listing<T>(
        &mut self,
        sides: [Reach; 2],
        touch: impl FnOnce(&mut Building) -> Result<T, Error>,
    ) -> Result<T, Error> {
        // Once for the copy, and once to begin the segment's command buffer ahead of its marks.
        let expected = match self.opens_command_buffer() {
            true => Some(2),
            false => self.uses().0.settled().map(|taken| taken + 1),
        };
        let touched = touch(self)?;
        let (uses, kept) = self.uses();
        if expected == Some(uses.taken()) {
            for side in sides {
                let bytes = (side.buffer, side.start, side.end);
                uses.add(&mut kept.ranges, bytes, side.written);
            }
            uses.listed(true);
        }
        Ok(touched)
    }
}

/// Orders the copies recorded in `command` before the later ones there.
fn copies_between(device: &ash::Device, command: vk::CommandBuffer) {
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
    let dependency = vk::DependencyInfo::default().memory_barriers(&barrier);
    // SAFETY: the command buffer is recording, and holds copies alone.
    unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
}

/// Ends `command`, its copies ordered before every later command, their writes visible to it.
fn end_copies(core: &Core, command: vk::CommandBuffer) -> Result<(), vk::Result> {
    let written = [crate::blit::copied()];
    let dependency = vk::DependencyInfo::default().memory_barriers(&written);
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    if crate::record::fails(&core.stands.fail_ahead_ends) {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    // SAFETY: the command buffer is recording, and holds copies alone; it ends once.
    unsafe {
        core.device.cmd_pipeline_barrier2(command, &dependency);
        core.device.end_command_buffer(command)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn buffer(n: u64) -> vk::Buffer {
        vk::Buffer::from_raw(n)
    }

    /// Ranges that touch are one; past the bound a buffer's ranges are the one that spans them;
    /// and past that nothing is known.
    #[test]
    fn the_ranges_stay_within_their_bound() {
        let (mut uses, mut ranges) = (Uses::default(), Vec::new());
        for n in 0..1000 {
            uses.add(&mut ranges, (buffer(1), n * 1024, (n + 1) * 1024), false);
        }
        assert_eq!(ranges.len(), 1);
        // Gaps between them, so each is a range of its own until the bound.
        for n in 0..1000 {
            uses.add(&mut ranges, (buffer(2), n * 1024, n * 1024 + 960), false);
            assert!(ranges.len() <= RANGES);
        }
        assert!(!uses.full);
        let spans = |range: &Used| range.buffer == buffer(2) && range.start == 0;
        assert!(ranges.iter().any(spans));
        for n in 3..1000 {
            uses.add(&mut ranges, (buffer(n), 0, 16), true);
        }
        assert!(uses.full && ranges.len() <= RANGES);
    }
}

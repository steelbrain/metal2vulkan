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
//! commands reach is kept as ranges of bytes ([`Uses`]), noted as they come and looked up once a
//! copy may go ahead ([`Ranges`]), at most [`RANGES`]; what it cannot tell apart it takes for the
//! whole buffer, and past that no copy goes ahead.
//!
//! A copy that goes ahead shares its segment's end: a segment withdrawn from its submission, or
//! one whose end fails, runs neither.

use crate::blit::Reach;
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

/// The most ranges noted as the commands reached them, before they are looked up among those told
/// apart ([`Ranges`]): those of 2,048 copies.
const NOTED: usize = 4096;

/// The room for ranges noted that a recording leaves the next one.
const KEPT_NOTES: usize = 256;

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
    fn of((buffer, start, end): Bytes, written: bool) -> Used {
        Used {
            buffer,
            start,
            end,
            written,
        }
    }

    fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    fn meets(&self, reach: &Reach) -> bool {
        self.buffer == reach.buffer && self.start < reach.end && reach.start < self.end
    }

    /// Whether `other` is of the same buffer, reached the same way.
    #[inline]
    fn is_like(&self, other: &Used) -> bool {
        self.buffer == other.buffer && self.written == other.written
    }

    /// Takes in `other`, where it is like this one and touches it: whether it did.
    #[inline]
    fn takes_in(&mut self, other: &Used) -> bool {
        let touches = other.start <= self.end && self.start <= other.end;
        let takes = touches && self.is_like(other);
        if takes {
            self.start = self.start.min(other.start);
            self.end = self.end.max(other.end);
        }
        takes
    }
}

/// The bytes the current segment's commands reach.
///
/// A command's are noted in turn, which costs it one look at the last two, a copy's source and
/// destination. Only a copy that may go ahead looks them all up, so only then, or where as many as
/// [`NOTED`] wait, are they sorted out into the ranges told apart.
#[derive(Default)]
pub(crate) struct Ranges {
    apart: Vec<Used>,
    noted: Vec<Used>,
}

impl Ranges {
    pub(crate) fn clear(&mut self) {
        self.apart.clear();
        self.noted.clear();
    }

    /// As [`clear`](Self::clear), for the next recording: room past [`KEPT_NOTES`] is freed.
    pub(crate) fn retire(&mut self) {
        self.apart.clear();
        crate::kept::empty(&mut self.noted, KEPT_NOTES);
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
    #[inline]
    pub(crate) fn add(&mut self, ranges: &mut Ranges, bytes: Bytes, written: bool) {
        let used = Used::of(bytes, written);
        if used.is_empty() || self.full {
            return;
        }
        let last = ranges.noted.len().saturating_sub(2);
        if (ranges.noted[last..].iter_mut()).any(|noted| noted.takes_in(&used)) {
            return;
        }
        if ranges.noted.len() == NOTED {
            self.sort_out(ranges);
        }
        ranges.noted.push(used);
    }

    /// Takes the ranges noted in among those told apart, in the order noted.
    #[inline(never)]
    fn sort_out(&mut self, ranges: &mut Ranges) {
        for used in ranges.noted.drain(..) {
            self.tell_apart(&mut ranges.apart, used);
        }
    }

    /// Takes `added` in among the ranges told apart.
    fn tell_apart(&mut self, apart: &mut Vec<Used>, mut added: Used) {
        if added.is_empty() || self.full || apart.iter_mut().any(|held| held.takes_in(&added)) {
            return;
        }
        if apart.len() == RANGES {
            apart.retain(|held| {
                let joins = held.is_like(&added);
                if joins {
                    added.start = added.start.min(held.start);
                    added.end = added.end.max(held.end);
                }
                !joins
            });
            if apart.len() == RANGES {
                self.full = true;
                return;
            }
        }
        apart.push(added);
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
        self.sort_out(&mut kept.ranges);
        if self.full {
            return false;
        }
        let ranges = &mut kept.ranges.apart;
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
                self.tell_apart(ranges, Used::of(whole(buffer), false));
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
                        self.tell_apart(ranges, Used::of(range, true));
                    }
                }
                Err(Unknown) => self.full = true,
            }
        }
        self.textures = kept.textures.len();
        for block in kept.blocks.iter().skip(self.blocks) {
            let (buffer, base) = block.memory.range(0);
            let bytes = (buffer, base, base + block.memory.len);
            self.tell_apart(ranges, Used::of(bytes, true));
        }
        self.blocks = kept.blocks.len();
        !self.full
            && !(ranges.iter()).any(|held| held.meets(to) || held.written && held.meets(from))
    }

    /// Whether no command of the segment wrote `bytes`, `kept` what the recording keeps: of
    /// commands that are accounted for, but for those of an open render encoder whose draws wrote
    /// no buffer (`crate::index_copies`). It leaves what is known as it is, since a later draw of
    /// that encoder may write.
    pub(crate) fn unwritten(&mut self, kept: &mut ByKind, (buffer, start, end): Bytes) -> bool {
        self.sort_out(&mut kept.ranges);
        let reach = Reach {
            buffer,
            start,
            end,
            written: false,
        };
        let over = |texture| match memory(texture) {
            Ok(memory) => {
                (memory.into_iter().flatten()).any(|range| Used::of(range, true).meets(&reach))
            }
            Err(Unknown) => true,
        };
        !self.full
            && !(kept.ranges.apart.iter()).any(|held| held.written && held.meets(&reach))
            && !kept.textures.iter().skip(self.textures).any(over)
            && !(kept.blocks.iter().skip(self.blocks)).any(|block| {
                let (buffer, base) = block.memory.range(0);
                Used::of((buffer, base, base + block.memory.len), true).meets(&reach)
            })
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
    pub(crate) unordered: u8,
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
        self.unsettled = true;
    }

    /// Ends the rendering an encoder's end left open, if one is, and takes home the images passes
    /// left in the feedback layout (`crate::loops`), but within a render encoder, whose own that
    /// is.
    #[inline]
    pub(crate) fn settle_pass(&mut self) {
        debug_assert!(
            self.unsettled || self.open_pass.is_none() && !self.loops_held().wait(),
            "a pass a command does not know to settle"
        );
        if self.unsettled {
            self.settle();
        }
    }

    #[cold]
    #[inline(never)]
    fn settle(&mut self) {
        self.unsettled = false;
        self.end_open_pass();
        if self.loops().wait() {
            self.loops_home();
        }
    }

    /// The render encoder's pass ends, as [`Loops::pass_ended`](crate::loops::Loops::pass_ended)
    /// says: the next command that is none takes home what stays.
    pub(crate) fn loops_ended(&mut self, drew: bool) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        let gone = self.loops().pass_ended(drew);
        self.unsettled |= !self.loops_held().is_empty();
        gone
    }

    /// Ends the rendering an encoder's end left open, if one is.
    #[inline]
    pub(crate) fn end_open_pass(&mut self) {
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
        debug_assert!(self.open_pass.is_some(), "a rendering is open");
        let stays = self.opens_command_buffer()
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
        let command = self.copy_ahead(sides)?;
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
    pub(crate) fn begin_ahead(&mut self) -> Result<vk::CommandBuffer, Error> {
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
        sides: &[Reach; 2],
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
pub(crate) fn copies_between(device: &ash::Device, command: vk::CommandBuffer) {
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
    /// and past that nothing is known. The notes stay within theirs.
    #[test]
    fn the_ranges_stay_within_their_bound() {
        let (mut uses, mut ranges) = (Uses::default(), Ranges::default());
        for n in 0..1000 {
            uses.add(&mut ranges, (buffer(1), n * 1024, (n + 1) * 1024), false);
        }
        uses.sort_out(&mut ranges);
        assert_eq!(ranges.apart.len(), 1);
        // Gaps between them, so each is a range of its own until the bound.
        for n in 0..1000 {
            uses.add(&mut ranges, (buffer(2), n * 1024, n * 1024 + 960), false);
            assert!(ranges.apart.len() <= RANGES && ranges.noted.len() <= NOTED);
        }
        uses.sort_out(&mut ranges);
        assert!(!uses.full && ranges.apart.len() <= RANGES);
        let spans = |range: &Used| range.buffer == buffer(2) && range.start == 0;
        assert!(ranges.apart.iter().any(spans));
        // As many more buffers as fill the notes twice over.
        for n in 3..3 + 2 * NOTED as u64 {
            uses.add(&mut ranges, (buffer(n), 0, 16), true);
            assert!(ranges.apart.len() <= RANGES && ranges.noted.len() <= NOTED);
        }
        assert!(uses.full);
        // The room they took is not kept.
        assert!(ranges.noted.capacity() > KEPT_NOTES);
        ranges.retire();
        assert!(ranges.noted.capacity() <= KEPT_NOTES && ranges.apart.capacity() <= RANGES);
    }

    /// Whether ranges of `held` like `used` hold every byte of it.
    fn covered(held: &[Used], used: &Used) -> bool {
        let mut at = used.start;
        while at < used.end {
            let holds = |held: &&Used| held.is_like(used) && held.start <= at && at < held.end;
            match held.iter().filter(holds).map(|held| held.end).max() {
                Some(end) => at = end,
                None => return false,
            }
        }
        true
    }

    /// Noted and sorted out late, a segment's ranges hold every byte its commands reached, and no
    /// byte that they do not hold where each is told apart as it is added.
    #[test]
    fn ranges_noted_first_tell_no_less_apart() {
        let mut state = 7u64;
        let mut below = |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % n
        };
        for round in 0..40 {
            let (mut late, mut noted) = (Uses::default(), Ranges::default());
            let (mut each, mut apart) = (Uses::default(), Vec::new());
            let (buffers, places) = [(3, 400), (40, 8), (100, 3), (1, 900)][round % 4];
            let mut added = Vec::new();
            for _ in 0..below(9000) {
                let start = below(places) * 64;
                let used = Used {
                    buffer: buffer(1 + below(buffers)),
                    start,
                    end: start + [16, 64, 100][below(3) as usize],
                    written: below(2) == 0,
                };
                late.add(
                    &mut noted,
                    (used.buffer, used.start, used.end),
                    used.written,
                );
                each.tell_apart(&mut apart, used);
                added.push(used);
            }
            late.sort_out(&mut noted);
            assert!(!late.full || each.full);
            if late.full {
                continue;
            }
            assert!(added.iter().all(|used| covered(&noted.apart, used)));
            assert!(each.full || noted.apart.iter().all(|held| covered(&apart, held)));
        }
    }
}

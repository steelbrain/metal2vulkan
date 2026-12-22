//! A Managed buffer's changed ranges, copied in at the commit: where a Managed buffer has a device
//! copy (a device whose Vulkan device type is neither integrated nor CPU), `didModifyRange:` only
//! names a range ([`Changes::add`]), and the first commit on any queue of a command buffer whose
//! encoders name the buffer ([`Names`]) takes its ranges named and not yet taken, once each
//! ([`Work::capture`](crate::submit::Work::capture)); a commit that does not name it takes nothing
//! of it. A buffer's first bytes at its making go at the next commit, whatever it names
//! ([`Changes::made`]), as Metal's device copy holds them from the making. Its copy-in
//! ([`copy_in`]) is a command buffer of its own, [`CopyIn`]: GPU copies of each range from the
//! consumer's block into the device copy, then the copies in the textures over the ranges in images
//! of their own take (`crate::over::ManagedOvers`). It waits in [`Captured`] at the capturing
//! commit's number, a point in the commit order, and the first command buffer submitted whose
//! commit number is at or after it takes it ([`taker`]): it goes in that command buffer's
//! submission, as a part of its own ahead of its commands and outside its waits. A command buffer
//! with nothing for the GPU that it waits for ([`Captured::waits_for`]) takes a submission for it
//! alone, and completes once the copies have run. A command buffer committed before the capture
//! leaves it pending, so it never goes ahead of older work of the queue that may write the range.
//! The submission keeps each consumer's block and device copy until it retires. A copy-in records
//! no barrier before its copies: the one that ends every earlier segment, upload, fill and copy-in
//! on the queue puts every earlier command first, as it does for a segment (`record::end`), and the
//! submission that carries it makes the host's writes before it visible to the copies (Vulkan's
//! host write ordering guarantee).
//!
//! A write of such a texture that runs before the copy-in keeps its texels outside the ranges, as
//! Metal's device copy keeps a GPU write outside a `didModifyRange:`'s range: the copies back it
//! owes go ahead of the copy-in's copies, so the consumer's bytes land over them. Which writes run
//! before it is known only as the submission that takes it goes, so that submission's leading
//! upload takes them, those of writes already submitted ([`CopyIn::backs`]), and a command buffer
//! that takes a copy-in over a Managed buffer a texture over which an earlier command buffer of its
//! group wrote leads its own group, the write submitted first ([`Captured::names_written`]). A
//! write of another queue not yet submitted runs after the copy-in, which copies nothing back for
//! it: its copy in follows the copy-in, and its copy back is owed to the readers after it.
//!
//! While no command recorded may have written the device copy, a take copies the whole of a buffer
//! of at most `crate::WHOLE_COPY_IN` bytes in place of the ranges named
//! ([`Buffer::did_modify_range`](crate::Buffer::did_modify_range) says why and what counts as a
//! write), as Metal does on a discrete Mac GPU. Nothing in flight reads what that takes early: the
//! copy runs after every command submitted before it, and bytes the consumer changed and did not
//! name are undefined for the GPU in the header's words, to the command buffers held as to the
//! one that takes them; a range named after the take is taken again. A write is noted as its
//! command is recorded, or, through an address, at its commit ahead of its capture, so a command
//! buffer committed before a take has noted its own.
//!
//! So every command buffer that names the buffer, committed after a range is named, reads the
//! bytes the consumer wrote there before its commit, on any queue and wherever the capturing
//! command buffer waits, which is what Metal owes (`MTLBuffer.h`, `didModifyRange:`): a write makes
//! the range "undefined for any accesses by the GPU" until a `didModifyRange:` "followed by a
//! commit of the MTLCommandBuffer that will access the buffer", which "does not make the contents
//! coherent for any previously committed command buffers". The bytes are those the consumer's
//! block holds when the copy runs, so a write after the `didModifyRange:` and before that commit,
//! which the header leaves undefined, reaches the GPU, as Metal on a discrete Mac GPU answers
//! (`Buffer::did_modify_range`). One committed before that runs after a later one, held at an
//! event wait, may read them too, where the header leaves the contents undefined. The copy reads
//! the consumer's bytes as it runs, so a write after the commit may reach it, where Metal leaves
//! the range undefined. A buffer no command buffer names keeps the bytes its device copy last
//! took, though shaders reach it through its address, as Metal on a discrete Mac GPU answers: its
//! range stays named until a commit names the buffer or the buffer is gone.
//!
//! A range named and not yet captured holds its buffer weakly, and neither of its blocks: once the
//! buffer's last handle is gone, nothing can read its device copy (a command buffer, an encoder's
//! binding or a texture that could holds the buffer), so a sweep forgets its ranges ([`Changes`]),
//! and the buffer's drop lets its blocks go at once, an import's release among them. The ranges of
//! a live buffer are bounded by the buffer: they never overlap or touch. Metal runs a no-copy
//! buffer's deallocator as it deallocates the buffer, and its `didModifyRange:` is owed only to a
//! command buffer that accesses the buffer, which then holds it.

use crate::buffer::{BufferInner, DeviceCopy};
use crate::coherence::Range;
use crate::counters::Metric;
use crate::device::Core;
use crate::error::Error;
use crate::kept::ByKind;
use crate::memory::Block;
use crate::over::{self, Back, ManagedOvers};
use crate::record::{self, Reach, Recorder};
use crate::texture::{Image, OverCopy, TextureInner, TextureObject};
use crate::times;
use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Weak};

/// A Managed buffer's ranges a capture took ([`Changes::take`]), and what its copy-in holds.
#[derive(Clone)]
pub(crate) struct Modified {
    /// The buffer, to name the ranges again where the copy-in never runs
    /// ([`Changes::give_up`]); held weakly, as a range named is.
    pub(crate) buffer: Weak<BufferInner>,
    pub(crate) copy: Arc<DeviceCopy>,
    /// The block of the consumer's bytes, held.
    pub(crate) cpu: Arc<Block>,
    /// The buffer's offset in `cpu`.
    pub(crate) offset: u64,
    /// Its textures over the device copy in images of their own.
    pub(crate) overs: Arc<ManagedOvers>,
    /// What the copy-in copies: `start..end` in the buffer, by start, no two overlapping or
    /// touching.
    pub(crate) ranges: Vec<(u64, u64)>,
    /// Where `ranges` is the whole buffer in place of the ranges named, those.
    pub(crate) named: Option<Vec<(u64, u64)>>,
}

/// A Managed buffer's ranges named and not yet captured, `start..end` in the buffer, by start, no
/// two overlapping or touching. The buffer is held weakly (the module's doc).
struct Named {
    buffer: Weak<BufferInner>,
    ranges: Vec<(u64, u64)>,
    /// A call that named one of them answered the whole buffer as what the copy-in may read
    /// (`crate::ModifiedRange::range`).
    whole: bool,
}

/// What a committing command buffer's encoders named, whose ranges its commit takes
/// ([`Changes::take`]): the Managed buffers with a device copy among each buffer it keeps, which is
/// each buffer an encoder bound in a slot of any stage, declared by `useResource:`, read or wrote in
/// a blit (a copy's source or destination, a fill, a texture copy's buffer, a synchronize) or took
/// as an index, indirect, tessellation factor or visibility result buffer, and among the buffers
/// each texture it keeps lies over (`TextureObject::over_buffer`). The command buffer lists them as
/// its encoders keep each object, the first time (`ByKind::managed`), so a commit visits only them:
/// no other buffer can have a range named. A heap use names none: Metal refuses a Managed heap (an
/// AMD Radeon Pro 5300M and an Intel UHD Graphics 630 under macOS 26.7.1 fail its descriptor's
/// validation, jobs 81602 and 81603).
pub(crate) struct Names<'a> {
    managed: &'a [usize],
}

impl<'a> Names<'a> {
    /// What the encoders of the recording that keeps `kept` named.
    pub(crate) fn of(kept: &'a ByKind) -> Names<'a> {
        Names {
            managed: &kept.managed,
        }
    }

    /// The address of each Managed buffer with a device copy named, which a take looks up among
    /// the ranges named ([`Changes::take`]), once for each object kept that names it.
    pub(crate) fn addresses(&self) -> impl Iterator<Item = usize> + '_ {
        self.managed.iter().copied()
    }
}

/// The device's ranges named and not yet captured. An entry stays until a commit whose encoders
/// name its buffer takes it, or its buffer is gone: then the next sweep drops it.
pub(crate) struct Changes {
    named: Vec<Named>,
    /// Each buffer's place in `named`, by its address, which a weak hold keeps from reuse.
    at: HashMap<usize, usize>,
    /// The first bytes of the buffers made since the last commit, which Metal's device copy holds
    /// from the making: the next commit takes them, whatever its encoders name
    /// ([`made`](Self::made)).
    made: Vec<Named>,
    /// The length of `made` at which the next [`made`](Self::made) first drops the entries of
    /// buffers gone, as `sweep_at` does for `named`.
    made_sweep_at: usize,
    /// The length of `named` at which the next [`add`](Self::add) of a new buffer first drops the
    /// entries of buffers gone: twice the entries left by the last sweep, at least
    /// [`SWEEP_FLOOR`], so the entries never exceed twice the live buffers with ranges named, or
    /// the floor.
    sweep_at: usize,
    /// The copy-ins captured and not yet taken.
    pub(crate) captured: Captured,
}

/// The fewest entries [`Changes`] holds before it first sweeps the entries of buffers gone.
pub(crate) const SWEEP_FLOOR: usize = 64;

impl Default for Changes {
    fn default() -> Changes {
        Changes {
            named: Vec::new(),
            at: HashMap::new(),
            made: Vec::new(),
            made_sweep_at: SWEEP_FLOOR,
            sweep_at: SWEEP_FLOOR,
            captured: Captured::default(),
        }
    }
}

impl Changes {
    /// For the device tests: the entries of the ranges named, of their index by buffer, and of
    /// the buffers made since the last commit.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn entries(&self) -> [usize; 3] {
        [self.named.len(), self.at.len(), self.made.len()]
    }

    /// Names `start..end` of `buffer`, a Managed buffer with a device copy, `whole` where the
    /// copy-in may take all of the buffer in its place.
    pub(crate) fn add(&mut self, buffer: &Arc<BufferInner>, start: u64, end: u64, whole: bool) {
        let key = Arc::as_ptr(buffer) as usize;
        if let Some(&index) = self.at.get(&key) {
            let named = &mut self.named[index];
            merge(&mut named.ranges, start, end);
            named.whole |= whole;
            return;
        }
        if self.named.len() >= self.sweep_at {
            self.sweep();
        }
        self.at.insert(key, self.named.len());
        self.named.push(Named {
            buffer: Arc::downgrade(buffer),
            ranges: vec![(start, end)],
            whole,
        });
    }

    /// Names the first `end` bytes of `buffer`, a Managed buffer with a device copy just made with
    /// them, for the next commit, whatever its encoders name: Metal's device copy holds a buffer's
    /// bytes from its making, before any command names it.
    pub(crate) fn made(&mut self, buffer: &Arc<BufferInner>, end: u64) {
        if self.made.len() >= self.made_sweep_at {
            self.made.retain(|made| made.buffer.strong_count() > 0);
            self.made_sweep_at = (2 * self.made.len()).max(SWEEP_FLOOR);
        }
        self.made.push(Named {
            buffer: Arc::downgrade(buffer),
            ranges: vec![(0, end)],
            whole: false,
        });
    }

    /// The live buffers with ranges named, or made since the last commit, one made and named both
    /// twice.
    pub(crate) fn owing(&self) -> impl Iterator<Item = Arc<BufferInner>> + '_ {
        let named = self.named.iter().chain(&self.made);
        named.filter_map(|named| named.buffer.upgrade())
    }

    /// Drops the entries of buffers gone, whose ranges nothing can take: no command buffer names a
    /// buffer gone.
    fn sweep(&mut self) {
        self.named.retain(|named| named.buffer.strong_count() > 0);
        self.at.clear();
        for (index, named) in self.named.iter().enumerate() {
            self.at.insert(Weak::as_ptr(&named.buffer) as usize, index);
        }
        self.sweep_at = (2 * self.named.len()).max(SWEEP_FLOOR);
    }

    /// The first bytes of the buffers made since the last commit, and the ranges named of the
    /// buffers `names` holds, taken, each holding its buffer's blocks from here; every other
    /// buffer's ranges stay named, for a later commit that names it. A buffer made and named both
    /// is taken once, its ranges merged. It looks up each buffer and texture the command buffer
    /// keeps, and allocates only where it takes a range.
    pub(crate) fn take(&mut self, names: &Names<'_>) -> Vec<Modified> {
        if self.named.is_empty() && self.made.is_empty() {
            return Vec::new();
        }
        let mut taken: Vec<usize> = Vec::new();
        if !self.named.is_empty() {
            taken.extend((names.addresses()).filter_map(|address| self.at.get(&address).copied()));
            taken.sort_unstable();
            taken.dedup();
        }
        let mut modified = Vec::with_capacity(taken.len() + self.made.len());
        for made in self.made.drain(..) {
            let index = self.at.get(&(Weak::as_ptr(&made.buffer) as usize)).copied();
            match index.filter(|index| taken.binary_search(index).is_ok()) {
                Some(index) => {
                    for (start, end) in made.ranges {
                        merge(&mut self.named[index].ranges, start, end);
                    }
                }
                None => {
                    if let Some(buffer) = made.buffer.upgrade() {
                        modified.extend(buffer.modified(made.ranges, made.whole));
                    }
                }
            }
        }
        // The last first, so each index left to take stays where it was; `at` follows each move.
        for &index in taken.iter().rev() {
            let named = self.named.swap_remove(index);
            self.at.remove(&(Weak::as_ptr(&named.buffer) as usize));
            if let Some(moved) = self.named.get(index) {
                self.at.insert(Weak::as_ptr(&moved.buffer) as usize, index);
            }
            if let Some(buffer) = named.buffer.upgrade() {
                modified.extend(buffer.modified(named.ranges, named.whole));
            }
        }
        modified
    }

    /// A capture of `modified` that will not run: its ranges are named again, for the next commit
    /// that names the buffer to capture, where the buffer still lives.
    pub(crate) fn give_up(&mut self, modified: &[Modified]) {
        for modified in modified {
            let Some(buffer) = modified.buffer.upgrade() else {
                continue;
            };
            let whole = modified.named.is_some();
            for &(start, end) in modified.named.as_ref().unwrap_or(&modified.ranges) {
                self.add(&buffer, start, end, whole);
            }
        }
    }

    /// At the device's end: the ranges named are forgotten, and the copy-ins not taken come back,
    /// for their recorders to be given back.
    pub(crate) fn clear(&mut self) -> Vec<CopyIn> {
        self.at.clear();
        self.named.clear();
        self.made.clear();
        let captured = self.captured.0.drain(..).map(|(_, copy_in)| copy_in);
        captured.collect()
    }
}

/// The copy-ins captured and not yet taken (a [`CopyIn`] each but in the tests), each with the
/// commit number of the command buffer whose commit captured it, in commit order.
pub(crate) struct Captured<C = CopyIn>(VecDeque<(u64, C)>);

impl<C> Default for Captured<C> {
    fn default() -> Captured<C> {
        Captured(VecDeque::new())
    }
}

impl<C> Captured<C> {
    /// `copy_in`, captured by the commit numbered `number`.
    pub(crate) fn push(&mut self, number: u64, copy_in: C) {
        self.0.push_back((number, copy_in));
    }

    /// The copy-ins a submission takes, in which command buffers numbered `leads` (in the order
    /// they go in it) go first: each with the index in `leads` of the one that takes it
    /// ([`taker`]). The rest stay.
    pub(crate) fn take(&mut self, leads: &[u64]) -> Vec<(usize, C)> {
        let mut taken = Vec::new();
        while let Some(&(number, _)) = self.0.front() {
            let Some(index) = taker(number, leads) else {
                break;
            };
            if let Some((_, copy_in)) = self.0.pop_front() {
                taken.push((index, copy_in));
            }
        }
        taken
    }

    /// Whether a copy-in waits for the command buffer numbered `number`: the oldest, captured at
    /// or before its commit, goes in that command buffer's submission ([`taker`]).
    pub(crate) fn waits_for(&self, number: u64) -> bool {
        (self.0.front()).is_some_and(|&(captured, _)| taker(captured, &[number]).is_some())
    }
}

impl Captured {
    /// Whether the command buffer numbered `number`, leading in a group whose last command buffer
    /// to lead is numbered `after` (0 for none), takes a copy-in ([`taker`]) of a range of a
    /// Managed buffer that one of `wrote`, the textures the group's command buffers wrote, lies
    /// over: it then leads its own group, so the write is submitted, and owes its copy back, before
    /// the copy-in goes ([`CopyIn::backs`]).
    pub(crate) fn names_written<'a>(
        &self,
        after: u64,
        number: u64,
        wrote: impl Iterator<Item = &'a Arc<TextureInner>> + Clone,
    ) -> bool {
        (self.0.iter())
            .filter(|&&(captured, _)| after < captured && captured <= number)
            .flat_map(|(_, copy_in)| &copy_in.modified)
            .any(|modified| {
                wrote.clone().any(|texture| {
                    (texture.managed_over())
                        .is_some_and(|buffer| Weak::as_ptr(&modified.buffer) == Arc::as_ptr(buffer))
                })
            })
    }
}

/// Which command buffer of a submission takes a copy-in captured by the commit numbered `captured`,
/// of those that go first in it numbered `leads`, in the order they go: the first numbered at or
/// after the capture. None where each was committed before it: the copy-in stays for a later one.
pub(crate) fn taker(captured: u64, leads: &[u64]) -> Option<usize> {
    leads.iter().position(|&lead| lead >= captured)
}

impl Modified {
    /// The bytes the copy-in copies, in all.
    pub(crate) fn bytes(&self) -> u64 {
        self.ranges.iter().map(|&(start, end)| end - start).sum()
    }
}

/// What one capture's command buffer copies: from the consumers' blocks into the device copies
/// and the images over them, recorded into `command` of its own recorder, and the images it
/// copies. The submission that takes it keeps it, with each consumer's block and device copy, until
/// it retires.
pub(crate) struct CopyIn {
    pub(crate) recorder: Recorder,
    pub(crate) command: vk::CommandBuffer,
    pub(crate) modified: Vec<Modified>,
    pub(crate) images: Vec<Arc<Image>>,
    /// Its pair of timestamp queries, its start written first and its end last
    /// ([`times::begin_own`]); None where it runs untimed.
    pub(crate) stamps: Option<times::Pair>,
}

impl CopyIn {
    /// The copies back owed to the textures over its ranges in images of their own by writes
    /// submitted before it goes, taken into `backs`, as the submission that takes it goes: the
    /// upload that leads that submission makes them, ahead of its copies, but for those its
    /// copies overwrite whole where it goes `first` in the submission, ahead of every command
    /// buffer of it (`crate::over::ManagedOvers::backs_before`).
    pub(crate) fn backs(&self, first: bool, backs: &mut Vec<Back>) {
        for modified in self.modified.iter().filter(|modified| modified.overs.any()) {
            modified.overs.backs_before(&modified.ranges, first, backs);
        }
    }

    /// The Shared memory its copies read: each range named, in the block of the consumer's bytes,
    /// widened to whole atoms of `atom` bytes, which the submission that takes it flushes first
    /// (`crate::coherence`).
    pub(crate) fn shared_ranges(&self, atom: u64) -> impl Iterator<Item = Range> + '_ {
        (self.modified.iter()).flat_map(move |modified| {
            (modified.ranges.iter()).filter_map(move |&(start, end)| {
                Range::of_block(
                    &modified.cpu.memory,
                    modified.offset + start,
                    end - start,
                    atom,
                )
            })
        })
    }

    /// Gives its recorder back and drops what it holds, and its pair of timestamp queries
    /// ([`times::read_own`]): where it never went.
    pub(crate) fn retire(self, core: &Core, end: times::OwnEnd) {
        let (_, recycle) = self.answer(core, end);
        recycle.run(core);
    }

    /// Drops what it holds and reads its pair of timestamp queries where its submission completed
    /// (`end`, [`times::read_own`]): once what took it retired, or ended at a loss. Answers its two
    /// timestamps where it completed and both read, and its recorder and pair, which go back once
    /// the completion thread's round ran its handlers ([`Recycle`](crate::complete::Recycle)).
    pub(crate) fn answer(
        self,
        core: &Core,
        end: times::OwnEnd,
    ) -> (Option<(u64, u64)>, crate::complete::Recycle) {
        let CopyIn {
            recorder,
            modified,
            images,
            stamps,
            ..
        } = self;
        let (read, stamps) = times::read_own(core, stamps, end);
        drop((modified, images));
        let recycle = crate::complete::Recycle {
            recorder: Some(recorder),
            stamps,
            semaphores: Vec::new(),
        };
        (read, recycle)
    }
}

/// The copy-in of `named`, the ranges the capture at the commit numbered `number` takes, which it
/// holds: a command buffer of its own, recorded and ended, with one `vkCmdCopyBuffer` for each
/// buffer from the consumer's block into its device copy, then the copies in the textures over the
/// ranges in images of their own take, or a barrier that makes the copies visible to every later
/// command. It begins with no barrier of its own: the one ending each earlier command buffer on the
/// queue, the upload that leads its submission among them, with the copies back owed ahead of it
/// ([`CopyIn::backs`]), puts every earlier command first (`record::end`). Its timestamps are its
/// first command and its last ([`times::begin_own`]).
///
/// Err: [`Error::Vulkan`] where a command pool or buffer cannot be made or ended, with `named`
/// given back, boxed, as it is made only on a failure.
pub(crate) fn copy_in(
    core: &Core,
    named: Vec<Modified>,
    number: u64,
) -> Result<CopyIn, Box<(Error, Vec<Modified>)>> {
    let device = &core.device;
    let mut recorder = match core.recorders.take_primary(device) {
        Ok(recorder) => recorder,
        Err(error) => return Err(Box::new((error, named))),
    };
    let command = match recorder.next(device) {
        Ok(command) => command,
        Err(error) => {
            core.recorders.give_back(core, recorder);
            return Err(Box::new((error, named)));
        }
    };
    let stamps = times::begin_own(core, command);
    let into = copies_in(&named, number);
    let into_copies: Vec<OverCopy> = into.iter().map(|(copy, _)| *copy).collect();
    // SAFETY: the command buffer is recording, and only this thread has it; the consumers'
    // blocks' and the device copies' buffers have transfer usage, each region lies in them, and
    // what takes the copy-in keeps each block and device copy until it retires; each image is in
    // its home layout between commands, and the copy-in holds it.
    unsafe {
        for modified in &named {
            let (from, base) = modified.cpu.memory.range(modified.offset);
            let (to, _) = modified.copy.range(0);
            let regions: Vec<vk::BufferCopy> = (modified.ranges.iter())
                .map(|&(start, end)| vk::BufferCopy {
                    src_offset: base + start,
                    dst_offset: modified.copy.range(start).1,
                    size: end - start,
                })
                .collect();
            device.cmd_copy_buffer(command, from, to, &regions);
        }
        match into_copies.is_empty() {
            true => {
                record::barrier(device, command, Reach::Commands);
                core.counters.count(Metric::UploadBarriers);
            }
            false => {
                over::record_side(
                    device,
                    command,
                    &into_copies,
                    true,
                    Metric::UploadBarriers,
                    &core.counters,
                );
            }
        }
    }
    times::end_own(device, command, stamps);
    // SAFETY: the command buffer is recording, and only this thread has it.
    if let Err(result) = unsafe { device.end_command_buffer(command) } {
        if let Some(pair) = stamps {
            times::recycle(core, pair, 0);
        }
        core.recorders.give_back(core, recorder);
        let error = Error::Vulkan {
            call: "vkEndCommandBuffer",
            result,
        };
        return Err(Box::new((error, named)));
    }
    Ok(CopyIn {
        recorder,
        command,
        modified: named,
        images: into.into_iter().map(|(_, image)| image).collect(),
        stamps,
    })
}

/// The copies in the textures over `named`'s ranges in images of their own take, after the
/// copies of the capture at the commit numbered `number`.
fn copies_in(named: &[Modified], number: u64) -> Vec<(OverCopy, Arc<Image>)> {
    let mut into = Vec::new();
    for modified in named.iter().filter(|modified| modified.overs.any()) {
        modified
            .overs
            .copies_in_after(&modified.ranges, number, &mut into);
    }
    into
}

/// Adds `start..end` to `ranges` (by start, no two overlapping or touching), joining the ranges it
/// overlaps or touches.
pub(crate) fn merge(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    // The first range that ends at or after `start`, and the first that starts after `end`.
    let first = ranges.partition_point(|&(_, stop)| stop < start);
    let last = ranges.partition_point(|&(begin, _)| begin <= end);
    if first == last {
        ranges.insert(first, (start, end));
        return;
    }
    let joined = (start.min(ranges[first].0), end.max(ranges[last - 1].1));
    ranges.drain(first + 1..last);
    ranges[first] = joined;
}

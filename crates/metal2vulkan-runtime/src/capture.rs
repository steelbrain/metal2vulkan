//! A Managed buffer's changed ranges, copied in at the commit: where a Managed buffer has a device
//! copy (a device whose Vulkan device type is neither integrated nor CPU), `didModifyRange:` only
//! names a range ([`Changes::add`]), and the first commit on any queue of a command buffer whose
//! encoders name the buffer ([`Names`]) takes its ranges named and not yet taken, once each
//! ([`Work::capture`](crate::submit::Work::capture)); a commit that does not name it takes nothing
//! of it. A buffer's first bytes at its making ([`Changes::made`]) wait for that commit too, so a
//! program that writes them after the making and names no range has them read, whatever other
//! commits fall between. A shader may reach the buffer by its address before then: the next commit
//! that may ([`ByAddress`]) takes them early, once. They stay owed, unless a commit since may have
//! written there: a later copy would then overwrite the GPU's bytes with the program's. Its copy-in
//! ([`copy_in`]) is a command buffer of its own, [`CopyIn`]: GPU copies of each range from the
//! consumer's block into the device copy, then the copies in the textures over the ranges in images
//! of their own take (`crate::over::ManagedOvers`). It waits in [`Captured`] at the capturing
//! commit's number, a point in the commit order, and the first command buffer submitted whose
//! commit number is at or after it takes it ([`Captured::take`]): it goes in that command buffer's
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
//! A capture of more than [`COPY_RUN`] bytes is cut into pieces of at most that, a copy-in each
//! ([`copy_in`]), so another queue's command buffer waits on the GPU behind a piece or two of it,
//! not behind the whole. A piece goes with the capturing command buffer, or with one submitted
//! before that whose encoders name a buffer of the capture ([`Names`], the test a capture takes
//! ranges by): one that names none goes without them. A piece whose capturing command buffer ends
//! before it goes is any later one's, as a copy-in not cut is ([`Captured::ended`]). A command
//! buffer that takes copy-ins of more than [`COPY_RUN`] bytes has the first of them sent as
//! submissions of their own ahead of it, on its queue, as its queue has room (`crate::submit`).
//! The copies in the textures over the ranges go in the last piece, after every byte: a command
//! buffer that reads such a texture names its buffer, so no reader goes between two pieces.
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
use crate::kept::{AddressHasher, ByKind};
use crate::memory::Block;
use crate::over::{self, Back, ManagedOvers};
use crate::record::{self, Reach, Recorder};
use crate::submit::COPY_RUN;
use crate::texture::{Image, OverCopy, TextureInner, TextureObject};
use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::hash::BuildHasherDefault;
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

/// What a Managed buffer owes the next commit that names it. The buffer is held weakly (the module's
/// doc).
struct Named {
    buffer: Weak<BufferInner>,
    /// Its ranges named and not yet captured, `start..end` in the buffer, by start, no two
    /// overlapping or touching.
    ranges: Vec<(u64, u64)>,
    /// The first bytes it was made with, up to here, where no commit has named it yet: 0 for none.
    first: u64,
    /// [`Changes::written`] as it was made: another one since, and it owes `first` no more.
    since: u64,
    /// Whether no commit has taken them early ([`Changes::made`]).
    fresh: bool,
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
/// validation).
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

    /// Whether a buffer of `modified` is among them.
    pub(crate) fn any_of(&self, modified: &[Modified]) -> bool {
        (modified.iter()).any(|modified| {
            self.managed
                .contains(&(Weak::as_ptr(&modified.buffer) as usize))
        })
    }
}

impl Named {
    /// The first bytes owed, up to here: 0 for none, where `written` is [`Changes::written`].
    fn first(&self, written: u64) -> u64 {
        match self.since == written {
            true => self.first,
            false => 0,
        }
    }

    /// Whether a commit that names the buffer has anything of it to take.
    fn owes(&self, written: u64) -> bool {
        !self.ranges.is_empty() || self.first(written) > 0
    }
}

/// What a committing command buffer may reach through something no encoder named: an address or a
/// resource ID that memory holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ByAddress {
    Nothing,
    /// It may read there.
    Reads,
    /// It may write there, or read.
    Writes,
}

/// The device's ranges named and not yet captured, and the first bytes of the buffers no commit has
/// named. An entry stays until a commit whose encoders name its buffer takes it, or its buffer is
/// gone: then the next sweep drops it.
pub(crate) struct Changes {
    named: Vec<Named>,
    /// Each buffer's place in `named`, by its address, which a weak hold keeps from reuse.
    at: HashMap<usize, usize, BuildHasherDefault<AddressHasher>>,
    /// The buffers made since the last commit that may reach one by its address, but for those
    /// `named` holds no more or a commit named since: each one's first bytes are taken early by the
    /// next such commit ([`made`](Self::made)).
    made: Vec<Weak<BufferInner>>,
    /// The commits so far whose command buffer may write a resource no encoder named: one may have
    /// written any buffer made before it, whose first bytes would then overwrite the GPU's, so each
    /// takes them itself, ahead of its commands, and they are owed no more.
    written: u64,
    /// The length of `made` at which the next [`made`](Self::made) first drops those of which
    /// nothing is to be taken early, as `sweep_at` does for `named`.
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
            at: HashMap::default(),
            made: Vec::new(),
            written: 0,
            made_sweep_at: SWEEP_FLOOR,
            sweep_at: SWEEP_FLOOR,
            captured: Captured::default(),
        }
    }
}

impl Changes {
    /// For the device tests: the entries of what buffers owe, of their index by buffer, and of
    /// the buffers whose first bytes may be taken early.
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
        self.push(Named {
            buffer: Arc::downgrade(buffer),
            ranges: vec![(start, end)],
            first: 0,
            since: self.written,
            fresh: false,
            whole,
        });
    }

    /// Adds the entry of a buffer that has none.
    fn push(&mut self, named: Named) {
        if self.named.len() >= self.sweep_at {
            self.sweep();
        }
        (self.at).insert(Weak::as_ptr(&named.buffer) as usize, self.named.len());
        self.named.push(named);
    }

    /// `buffer`, a Managed buffer with a device copy, was just made with its first `end` bytes: it
    /// owes them to the first commit whose encoders name it, as a range named is owed, with what
    /// they then hold. A shader may reach it by its address before that commit, so the next one
    /// whose command buffer may reach a resource no encoder named takes them early
    /// ([`take`](Self::take)), and they stay owed: the program may write them after that commit,
    /// which may be another program's, and need name no range before a command uses the buffer.
    pub(crate) fn made(&mut self, buffer: &Arc<BufferInner>, end: u64) {
        self.push(Named {
            buffer: Arc::downgrade(buffer),
            ranges: Vec::new(),
            first: end,
            since: self.written,
            fresh: true,
            whole: false,
        });
        if self.made.len() >= self.made_sweep_at {
            let (named, at) = (&self.named, &self.at);
            (self.made).retain(|made| {
                made.strong_count() > 0
                    && (at.get(&(Weak::as_ptr(made) as usize)))
                        .is_some_and(|&index| named[index].fresh)
            });
            self.made_sweep_at = (2 * self.made.len()).max(SWEEP_FLOOR);
        }
        self.made.push(Arc::downgrade(buffer));
    }

    /// The live buffers with ranges named, or that no commit has named since their making, or with
    /// a copy-in no submission has taken: where the command buffer that captured it ended without
    /// running and none came after it. One of several of these is given once for each.
    pub(crate) fn owing(&self) -> impl Iterator<Item = Arc<BufferInner>> + '_ {
        let owes = |named: &&Named| named.owes(self.written);
        let named = (self.named.iter().filter(owes)).map(|named| &named.buffer);
        let captured = (self.captured.0.iter()).flat_map(|waiting| &waiting.copy_in.modified);
        (named.chain(captured.map(|modified| &modified.buffer))).filter_map(Weak::upgrade)
    }

    /// Drops the entries of buffers gone, whose ranges nothing can take, as no command buffer names a
    /// buffer gone, and those that owe nothing more.
    fn sweep(&mut self) {
        let written = self.written;
        (self.named).retain(|named| named.buffer.strong_count() > 0 && named.owes(written));
        self.at.clear();
        for (index, named) in self.named.iter().enumerate() {
            self.at.insert(Weak::as_ptr(&named.buffer) as usize, index);
        }
        self.sweep_at = (2 * self.named.len()).max(SWEEP_FLOOR);
    }

    /// The ranges named of the buffers `names` holds, with the first bytes of those no commit named
    /// before, taken, each holding its buffer's blocks from here; every other buffer's stay owed,
    /// for a later commit that names it. Where the committing command buffer may reach a resource no
    /// encoder named, as `by_address` says, it takes the first bytes of every buffer made since the
    /// last such commit as well. They stay owed to the first commit that names the buffer, but where
    /// it may write there: it may write any buffer made before it, which owes its first bytes no
    /// more. It looks up each buffer and texture the command buffer keeps, and allocates only where
    /// it takes a range.
    pub(crate) fn take(&mut self, names: &Names<'_>, by_address: ByAddress) -> Vec<Modified> {
        if self.named.is_empty() {
            self.made.clear();
            return Vec::new();
        }
        let mut taken: Vec<usize> = (names.addresses())
            .filter_map(|address| self.at.get(&address).copied())
            .collect();
        taken.sort_unstable();
        taken.dedup();
        let mut modified = Vec::with_capacity(taken.len());
        let early = match by_address {
            ByAddress::Nothing => 0,
            ByAddress::Reads | ByAddress::Writes => self.made.len(),
        };
        for made in self.made.drain(..early) {
            let index = self.at.get(&(Weak::as_ptr(&made) as usize)).copied();
            let Some(index) = index.filter(|index| taken.binary_search(index).is_err()) else {
                continue;
            };
            let named = &mut self.named[index];
            let owed = if named.fresh {
                named.first(self.written)
            } else {
                0
            };
            named.fresh = false;
            if let (1.., Some(buffer)) = (owed, made.upgrade()) {
                modified.extend(buffer.modified(vec![(0, owed)], false));
            }
        }
        // The last first, so each index left to take stays where it was; `at` follows each move.
        for &index in taken.iter().rev() {
            let mut named = self.named.swap_remove(index);
            if let owed @ 1.. = named.first(self.written) {
                merge(&mut named.ranges, 0, owed);
            }
            self.at.remove(&(Weak::as_ptr(&named.buffer) as usize));
            if let Some(moved) = self.named.get(index) {
                self.at.insert(Weak::as_ptr(&moved.buffer) as usize, index);
            }
            let owes = !named.ranges.is_empty();
            if let (true, Some(buffer)) = (owes, named.buffer.upgrade()) {
                modified.extend(buffer.modified(named.ranges, named.whole));
            }
        }
        self.written += u64::from(by_address == ByAddress::Writes);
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
        let captured = self.captured.0.drain(..).map(|waiting| waiting.copy_in);
        captured.collect()
    }
}

/// The copy-ins captured and not yet taken (a [`CopyIn`] each but in the tests), in commit order.
pub(crate) struct Captured<C = CopyIn>(VecDeque<Waiting<C>>);

/// A copy-in captured and not yet taken.
struct Waiting<C> {
    /// The commit number of the command buffer whose commit captured it.
    number: u64,
    /// The bytes it copies.
    bytes: u64,
    /// It is a piece of a capture cut, which goes with the command buffer numbered `number` or one
    /// that names a buffer of the capture alone.
    piece: bool,
    copy_in: C,
}

impl<C> Waiting<C> {
    /// Whether it goes with the command buffer numbered `lead`, submitted now, which `names` a
    /// buffer of its capture.
    fn goes(&self, lead: u64, names: impl Fn(&C) -> bool) -> bool {
        self.number == lead || (self.number < lead && (!self.piece || names(&self.copy_in)))
    }
}

impl<C> Default for Captured<C> {
    fn default() -> Captured<C> {
        Captured(VecDeque::new())
    }
}

impl<C> Captured<C> {
    /// Whether none waits.
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `copy_in` of `bytes`, captured by the commit numbered `number`, a `piece` of its capture or
    /// all of it.
    pub(crate) fn push(&mut self, number: u64, bytes: u64, piece: bool, copy_in: C) {
        self.0.push_back(Waiting {
            number,
            bytes,
            piece,
            copy_in,
        });
    }

    /// The copy-ins a submission takes, in which command buffers numbered `leads` (in the order
    /// they go in it) go first: each with the index in `leads` of the one that takes it, the first
    /// numbered at or after its capture, which, for a piece another commit captured, `names` a
    /// buffer of its capture. At most `most` bytes of them, but always the first. The rest stay.
    pub(crate) fn take(
        &mut self,
        leads: &[u64],
        most: u64,
        names: impl Fn(u64, &C) -> bool,
    ) -> Vec<(usize, C)> {
        let (mut taken, mut left, mut at) = (Vec::new(), most, 0);
        while let Some(waiting) = self.0.get(at) {
            // Of the highest number, not of the last: those enqueued may be committed in another
            // order than they go in.
            if leads.iter().all(|&lead| lead < waiting.number) {
                break;
            }
            let lead =
                (leads.iter()).position(|&lead| waiting.goes(lead, |copy_in| names(lead, copy_in)));
            let Some(lead) = lead else {
                at += 1;
                continue;
            };
            if !taken.is_empty() && left < waiting.bytes {
                break;
            }
            left = left.saturating_sub(waiting.bytes);
            taken.extend((self.0.remove(at)).map(|waiting| (lead, waiting.copy_in)));
        }
        taken
    }

    /// Those that the command buffer numbered `lead` takes where it leads in a group whose command
    /// buffers that lead before it are numbered `after` at most (0 for none). A piece an earlier one
    /// of the group takes may be among them.
    fn of<'a>(
        &'a self,
        after: u64,
        lead: u64,
        names: impl Fn(&C) -> bool + 'a,
    ) -> impl Iterator<Item = &'a Waiting<C>> + 'a {
        (self.0.iter())
            .take_while(move |waiting| waiting.number <= lead)
            .filter(move |waiting| {
                (waiting.piece || after < waiting.number) && waiting.goes(lead, &names)
            })
    }

    /// Whether a copy-in goes with the command buffer numbered `lead` ([`take`](Self::take)).
    pub(crate) fn waits_for(&self, lead: u64, names: impl Fn(&C) -> bool) -> bool {
        self.of(0, lead, names).next().is_some()
    }

    /// The bytes of the copy-ins that the command buffer numbered `lead` takes where it leads in a
    /// group whose command buffers that lead before it are numbered `after` at most (0 for none).
    pub(crate) fn bytes(&self, after: u64, lead: u64, names: impl Fn(&C) -> bool) -> u64 {
        (self.of(after, lead, names))
            .map(|waiting| waiting.bytes)
            .sum()
    }

    /// The command buffer numbered `number` ended before it was submitted: the pieces its commit
    /// captured go with the first one submitted after it, whatever it names.
    pub(crate) fn ended(&mut self, number: u64) {
        for waiting in (self.0.iter_mut()).filter(|waiting| waiting.number == number) {
            waiting.piece = false;
        }
    }
}

impl Captured {
    /// Whether the command buffer numbered `number`, which `names` a buffer of a copy-in or not,
    /// leading in a group whose command buffers that lead before it are numbered `after` at most (0
    /// for none), takes a copy-in of a range of a Managed buffer that one of `wrote`, the textures
    /// the group's command buffers wrote, lies over: it then leads its own group, so the write is
    /// submitted, and owes its copy back, before the copy-in goes ([`CopyIn::backs`]).
    pub(crate) fn names_written<'a>(
        &self,
        after: u64,
        number: u64,
        names: impl Fn(&CopyIn) -> bool,
        wrote: impl Iterator<Item = &'a Arc<TextureInner>> + Clone,
    ) -> bool {
        (self.of(after, number, names))
            .flat_map(|waiting| waiting.copy_in.captured())
            .any(|modified| {
                wrote.clone().any(|texture| {
                    (texture.managed_over())
                        .is_some_and(|buffer| Weak::as_ptr(&modified.buffer) == Arc::as_ptr(buffer))
                })
            })
    }

    /// Whether the command buffer numbered `lead` takes a piece of a capture cut.
    pub(crate) fn takes_piece(&self, lead: u64, names: impl Fn(&CopyIn) -> bool) -> bool {
        (self.of(0, lead, names)).any(|waiting| waiting.copy_in.whole.is_some())
    }
}

impl Captured {
    /// Whether a texture of `used`, over a Managed buffer in an image of its own, owes a copy in
    /// that has to follow a copy-in that the command buffer numbered `lead`, which uses it, takes:
    /// one captured before the texture was made. The upload that leads a submission makes that
    /// copy, ahead of the copy-ins, so the copy-in goes in a submission before.
    pub(crate) fn owes_past<'a>(
        &self,
        lead: u64,
        names: impl Fn(&CopyIn) -> bool,
        used: impl Iterator<Item = &'a Arc<TextureInner>> + Clone,
    ) -> bool {
        (self.of(0, lead, names))
            .flat_map(|waiting| &waiting.copy_in.modified)
            .any(|modified| {
                used.clone().any(|texture| {
                    (texture.managed_over()).is_some_and(|buffer| {
                        Weak::as_ptr(&modified.buffer) == Arc::as_ptr(buffer)
                            && modified
                                .overs
                                .owes_past(texture.id(), lead, &modified.ranges)
                    })
                })
            })
    }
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
    /// The recorder of its command buffer, which the pieces of a capture cut share: the last of
    /// them, which retires last, holds it.
    pub(crate) recorder: Option<Recorder>,
    pub(crate) command: vk::CommandBuffer,
    pub(crate) modified: Vec<Modified>,
    pub(crate) images: Vec<Arc<Image>>,
    /// Of a piece, all its capture took.
    pub(crate) whole: Option<Arc<Vec<Modified>>>,
}

impl CopyIn {
    /// What its capture took.
    pub(crate) fn captured(&self) -> &[Modified] {
        self.whole.as_deref().unwrap_or(&self.modified)
    }

    /// The copies back owed to the textures over its ranges in images of their own by writes
    /// submitted before it goes, taken into `backs`, as the submission that takes it goes: the
    /// upload that leads that submission makes them, ahead of its copies, but for those its
    /// copies overwrite whole where it goes `first` in the submission, ahead of every command
    /// buffer of it (`crate::over::ManagedOvers::backs_before`).
    pub(crate) fn backs(&self, first: bool, backs: &mut Vec<Back>) {
        for modified in self.modified.iter().filter(|modified| modified.overs.any()) {
            modified.overs.backs_before(&modified.ranges, first, backs);
        }
        // The last piece of a capture cut copies in every texture over the capture's ranges, whose
        // writes submitted since an earlier piece owe their copies back ahead of it.
        let whole = self.whole.iter().filter(|_| self.recorder.is_some());
        for modified in whole.flat_map(|whole| whole.iter()) {
            modified.overs.backs_before(&modified.ranges, false, backs);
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

    /// Gives its recorder back and drops what it holds: where it never went.
    pub(crate) fn retire(self, core: &Core) {
        self.answer().run(core);
    }

    /// Drops what it holds, once what took it retired, or ended at a loss. Answers its recorder,
    /// which goes back once the completion thread's round ran its handlers
    /// ([`Recycle`](crate::complete::Recycle)).
    pub(crate) fn answer(self) -> crate::complete::Recycle {
        crate::complete::Recycle {
            recorder: self.recorder,
        }
    }
}

/// Pushes to `captured` the copy-in of `named`, the ranges the capture at the commit numbered
/// `number` takes, which it holds: a command buffer of its own, recorded and ended
/// ([`record_in`]), or, past [`COPY_RUN`] bytes, one for each piece of them ([`cut`]), the last
/// with the copies in the textures over the ranges in images of their own take. The bytes and the
/// images they copy are counted.
///
/// Err: [`Error::Vulkan`] where a command pool or buffer cannot be made or ended, with `named`
/// given back, boxed, as it is made only on a failure.
pub(crate) fn copy_in(
    core: &Core,
    named: Vec<Modified>,
    number: u64,
    captured: &mut Captured,
) -> Result<(), Box<(Error, Vec<Modified>)>> {
    let bytes: u64 = named.iter().map(Modified::bytes).sum();
    let mut recorder = match core.recorders.take(core) {
        Ok(recorder) => recorder,
        Err(error) => return Err(Box::new((error, named))),
    };
    let mut pieces = match bytes > COPY_RUN {
        true => cut(&named),
        false => Vec::new(),
    };
    let last = pieces.pop();
    let mut commands = Vec::with_capacity(pieces.len());
    let recorded = (pieces.iter())
        .try_for_each(|piece| {
            commands.push(record_in(core, &mut recorder, piece, &[])?);
            Ok(())
        })
        .and_then(|()| {
            let into = copies_in(&named, number);
            let copies: Vec<OverCopy> = into.iter().map(|(copy, _)| *copy).collect();
            let of = last.as_ref().unwrap_or(&named);
            Ok((record_in(core, &mut recorder, of, &copies)?, into))
        });
    let (command, into) = match recorded {
        Ok(recorded) => recorded,
        Err(error) => {
            core.recorders.give_back(core, recorder);
            return Err(Box::new((error, named)));
        }
    };
    let images: Vec<Arc<Image>> = into.into_iter().map(|(_, image)| image).collect();
    let (modified, whole) = match last {
        Some(last) => (last, Some(Arc::new(named))),
        None => (named, None),
    };
    // Each piece but the last is of [`COPY_RUN`] bytes.
    let left = bytes - COPY_RUN * pieces.len() as u64;
    let mut push = |recorder, command, modified, bytes, images| {
        let whole = whole.clone();
        let copy_in = CopyIn {
            recorder,
            command,
            modified,
            images,
            whole,
        };
        (core.counters).captured(bytes, copy_in.images.len() as u64);
        captured.push(number, bytes, copy_in.whole.is_some(), copy_in);
    };
    for (piece, command) in pieces.into_iter().zip(commands) {
        push(None, command, piece, COPY_RUN, Vec::new());
    }
    push(Some(recorder), command, modified, left, images);
    Ok(())
}

/// `named`, cut in its order into pieces of [`COPY_RUN`] bytes, the last of what is left.
fn cut(named: &[Modified]) -> Vec<Vec<Modified>> {
    let (mut pieces, mut piece, mut left) = (Vec::new(), Vec::<Modified>::new(), COPY_RUN);
    for modified in named {
        for &(mut start, end) in &modified.ranges {
            while start < end {
                if left == 0 {
                    pieces.push(piece);
                    (piece, left) = (Vec::new(), COPY_RUN);
                }
                let range = (start, end.min(start + left));
                match (piece.last_mut()).filter(|last| last.buffer.ptr_eq(&modified.buffer)) {
                    Some(last) => last.ranges.push(range),
                    None => piece.push(Modified {
                        ranges: vec![range],
                        named: None,
                        ..modified.clone()
                    }),
                }
                left -= range.1 - range.0;
                start = range.1;
            }
        }
    }
    pieces.push(piece);
    pieces
}

/// A command buffer of `recorder`, recorded and ended, with one `vkCmdCopyBuffer` for each buffer
/// of `named` from the consumer's block into its device copy, then the copies `into` in textures
/// over them, or a barrier that makes the copies visible to every later command. It begins with
/// no barrier of its own: the one ending each earlier command buffer on the queue, the upload that
/// leads its submission among them, with the copies back owed ahead of it ([`CopyIn::backs`]),
/// puts every earlier command first (`record::end`).
fn record_in(
    core: &Core,
    recorder: &mut Recorder,
    named: &[Modified],
    into: &[OverCopy],
) -> Result<vk::CommandBuffer, Error> {
    let device = &core.device;
    let command = recorder.next(core)?;
    let mut regions: Vec<vk::BufferCopy> = Vec::new();
    // SAFETY: the command buffer is recording, and only this thread has it; the consumers'
    // blocks' and the device copies' buffers have transfer usage, each region lies in them, and
    // what takes the copy-in keeps each block and device copy until it retires; each image is in
    // its home layout between commands, and the copy-in holds it.
    unsafe {
        for modified in named {
            let (from, base) = modified.cpu.memory.range(modified.offset);
            let (to, _) = modified.copy.range(0);
            regions.clear();
            regions.extend(
                (modified.ranges.iter()).map(|&(start, end)| vk::BufferCopy {
                    src_offset: base + start,
                    dst_offset: modified.copy.range(start).1,
                    size: end - start,
                }),
            );
            device.cmd_copy_buffer(command, from, to, &regions);
        }
        match into.is_empty() {
            true => {
                record::barrier(device, command, Reach::Commands);
                core.counters.count(Metric::UploadBarriers);
            }
            false => {
                over::record_side(
                    device,
                    command,
                    into,
                    true,
                    Metric::UploadBarriers,
                    &core.counters,
                );
            }
        }
        device
            .end_command_buffer(command)
            .map_err(|result| Error::Vulkan {
                call: "vkEndCommandBuffer",
                result,
            })?;
    }
    Ok(command)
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

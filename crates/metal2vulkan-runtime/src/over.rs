//! Textures over a buffer in an image of their own: where the device's linear image does not hold a
//! texture over a buffer in place ([`Buffer::new_texture`](crate::Buffer::new_texture)), its texels
//! live in an optimal image of the runtime's, and the device copies the bytes shaders reach (a
//! Managed buffer's device copy, where it has one) into it and back, one `vkCmdCopyBufferToImage`
//! or `vkCmdCopyImageToBuffer` region a texture, with no CPU copy. When each copy is made, by the
//! buffer's storage, and what counts it are "Textures" in docs/runtime/TEXTURES.md; this names what
//! holds it.
//!
//! A copy in writes the image's whole level and slice, so its move starts from the undefined layout
//! and discards what the image held first; a copy back's move starts from the image's home layout,
//! which keeps it. Over a Managed buffer's device copy, only Metal's Managed events copy
//! ([`ManagedOvers`]); over any other buffer, the Shared rules, but for a buffer in a block no host
//! write reaches, whose leading copy waits for an event that changes its bytes ([`PrivateOvers`]).
//!
//! Under the Shared rules a segment leans on the leading copy of its submission for each such
//! texture it uses before any of its commands wrote the buffer. A command that writes the texture
//! whole before anything reads it (a render pass's load action, or a blit from another texture or a
//! buffer) takes neither copy in ([`Reached::Whole`]), nor does a later segment of the submission
//! that leans on the leading copy take it for such a texture: the copy would go ahead of that write
//! ([`Leans::writes_first`]).
//!
//! Two textures over one buffer whose bytes meet alias, as in Metal: a write through one makes the
//! other's image stale, and the other's next use takes the first's copy back, then its own copy in.
//! Textures over bytes that do not meet owe each other nothing. What a command reaches is tracked
//! by the memory it lies in ([`Span`]): a block and the bytes of it, never a buffer's id, so
//! textures over two buffers over the same bytes of a block alias as textures over one buffer do,
//! and a write of a buffer makes stale every such texture whose bytes meet the buffer's, over
//! whichever buffer it lies.
//!
//! A command hands over what it reaches ([`Reached`]): each texture says itself whether it is such
//! a texture, and a buffer it only reads owes nothing while no texture the segment used has an
//! image ahead of its buffer ([`Overs::ahead`]), so a command looks at nothing else. What a segment
//! wrote is kept in a list ([`Written`]), so a write costs a scan of the last few spans, and a place
//! where it is none of them, however many the segment made. A command an encoder runs again with nothing set since finds the
//! writes its last run left, and walks none of its own ([`Overs::changes()`]).

use crate::buffer::{BufferInner, BufferObject};
use crate::command::DeviceLoss;
use crate::copy_out;
use crate::counters::{home_moves, Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::hazard::Access;
use crate::kept::AddressHasher;
use crate::memory::{Block, BlockId};
use crate::pass::moved;
use crate::record::{end_own, memory_barrier, staged, Reach, Recorder};
use crate::texture::{Image, OverCopy, TextureInner, TextureObject};
use crate::unordered::IMAGE_ACCESSES;
use ash::vk;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

/// Bytes of memory a resource lies in: `start..end` of block `block`, from the block's first
/// byte. Buffers over the same bytes of a block lie in the same span, whatever their ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub(crate) block: BlockId,
    pub(crate) start: u64,
    pub(crate) end: u64,
}

impl Span {
    /// Whether the two hold a byte in common.
    pub(crate) fn meets(self, other: Span) -> bool {
        self.block == other.block && meets((self.start, self.end), (other.start, other.end))
    }
}

/// How many of the spans written last [`Written`] looks through ahead of a new one: a command that
/// writes up to this many buffers, recorded again and again in one segment, adds none.
const RECENT: usize = 8;

/// The spans [`Written`] holds before it first looks for those it holds twice.
pub(crate) const FEW: usize = 1024;

/// The spans a segment's commands wrote, in a list: a write costs a scan of the last [`RECENT`] and
/// a place at the end, however many the segment made, and a texture's first use looks through the
/// list. At its bound the list joins overlapping spans ([`once`](Self::once)), so it is never
/// longer than [`FEW`] or twice the spans written, whichever is more.
#[derive(Default)]
pub(crate) struct Written {
    spans: Vec<Span>,
    /// The disjoint prefix left by [`once`](Self::once), in block and byte order. Appending a
    /// span or another list leaves this prefix intact.
    sorted: usize,
}

impl Written {
    pub(crate) fn insert(&mut self, span: Span) {
        let recent = self.spans.len().saturating_sub(RECENT);
        if self.spans[recent..].contains(&span) {
            return;
        }
        if self.spans.len() >= (2 * self.sorted).max(FEW) {
            self.once();
        }
        self.spans.push(span);
    }

    /// Join overlapping writes within a block. The ends then increase with the starts, even
    /// where one write contained several others. Keep the order for the next texture lookups.
    #[inline(never)]
    fn once(&mut self) {
        (self.spans).sort_unstable_by_key(|span| (span.block, span.start, span.end));
        self.spans.dedup_by(|next, last| {
            if next.block == last.block && (next.start < last.end || next.start == last.start) {
                last.end = last.end.max(next.end);
                true
            } else {
                false
            }
        });
        self.sorted = self.spans.len();
    }

    /// Whether a span written meets `span`.
    pub(crate) fn meets(&self, span: Span) -> bool {
        if self.sorted == 0 {
            return self.spans.iter().any(|s| s.meets(span));
        }
        let (sorted, tail) = self.spans.split_at(self.sorted);
        // Skip every write ending at or before the first byte. If the next starts too late,
        // so does the rest of the sorted prefix.
        let at = sorted.partition_point(|s| (s.block, s.end) <= (span.block, span.start));
        sorted.get(at).is_some_and(|s| s.meets(span)) || tail.iter().any(|s| s.meets(span))
    }

    /// Takes the spans of `other` too, its sorted ones as such where this list is empty.
    pub(crate) fn extend(&mut self, other: &Written) {
        if self.spans.is_empty() {
            self.sorted = other.sorted;
        }
        self.spans.extend_from_slice(&other.spans);
        if self.spans.len() > (2 * self.sorted).max(FEW) {
            self.once();
        }
    }

    /// For the tests: the places its list takes.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.spans.len()
    }

    /// For the tests: the spans a lookup looks through one by one.
    #[cfg(test)]
    pub(crate) fn unsorted(&self) -> usize {
        self.spans.len() - self.sorted
    }
}

/// A box of a texture's texels: its first column and row, and the ones past its last.
pub(crate) type TexelBox = [u32; 4];

/// A resource a command reaches, as the copies read it: a texture, which says itself whether it
/// lives in an image of its own over a buffer, or a buffer, by the memory it lies in.
#[derive(Clone, Copy)]
pub(crate) enum Reached<'a> {
    /// A texture: one in place over a buffer reaches the buffer, and an exported surface's plane
    /// in place the surface's.
    Texture(&'a Arc<TextureInner>),
    /// A texture a render pass's load writes whole before anything reads it (`Clear` or
    /// `DontCare` over its level, the one level and slice of a texture over a buffer), or a blit
    /// from another texture or a buffer does (`TextureObject::copied_into`): as `Texture`, but
    /// that one in an image of its own takes no copy in, its image's bytes overwritten, and its
    /// first use in a segment leans on no leading copy. Its second plane, if it has one, is
    /// `Whole` as well, so a blit, which writes the first alone, never reaches a texture of two
    /// planes so.
    Whole(&'a Arc<TextureInner>),
    /// A texture whose texels outside the box the command writes none of, by its own account: a
    /// blit into a region, or a render pass over its render area. One that reads it reads any.
    Part(&'a Arc<TextureInner>, TexelBox),
    /// A buffer, by the bytes of memory it lies in
    /// ([`BufferObject::span`]).
    Buffer(Span),
}

/// What a command reaches memory through, a bound slot or a side of a copy, as the rules of a
/// Managed buffer's device copy ([`ManagedOvers`]) and of what the host reads take it.
#[derive(Clone, Copy)]
pub(crate) enum Through<'a> {
    Buffer(&'a Arc<BufferInner>),
    /// A texture, by its image.
    Texture(&'a Arc<TextureInner>),
    /// A texture, by its image, whose one level and slice a blit writes whole.
    Whole(&'a Arc<TextureInner>),
    /// A texture over a buffer in an image of its own, by its rows in the buffer
    /// (`crate::texture::TexelRows`).
    Rows(&'a Arc<TextureInner>),
}

impl<'a> Through<'a> {
    /// The Managed buffer whose device copy it reaches the bytes of.
    pub(crate) fn device_copy(self) -> Option<&'a Arc<BufferInner>> {
        match self {
            Through::Buffer(buffer) => buffer.held().1.map(|_| buffer),
            // Both planes of a texture over a surface's two lie over one buffer.
            Through::Texture(texture) | Through::Whole(texture) => (texture.managed_in_place())
                .or_else(|| texture.plane_texture().and_then(|p| p.managed_in_place())),
            Through::Rows(texture) => texture.managed_over(),
        }
    }
}

/// Whether a command that reaches `through` reaches a device copy or writes a texture over one: the
/// only commands that may write a device copy through a slot, or owe a Managed buffer's textures
/// over its device copy their copies.
pub(crate) fn reaches_managed<'a>(
    mut through: impl Iterator<Item = (Through<'a>, Access)>,
) -> bool {
    through.any(|(through, access)| is_managed(through, access))
}

/// [`reaches_managed`] of one thing a command reaches, with its access.
#[inline]
pub(crate) fn is_managed(through: Through<'_>, access: Access) -> bool {
    match through {
        Through::Buffer(buffer) => buffer.held().1.is_some(),
        _ => texture_managed(through, access),
    }
}

/// [`is_managed`] of a texture. A call, so that a buffer's answer, which each draw asks of every
/// buffer it reaches, stays part of the draw however long this one grows.
#[inline(never)]
fn texture_managed(through: Through<'_>, access: Access) -> bool {
    through.device_copy().is_some()
        || matches!(through, Through::Texture(texture) | Through::Whole(texture)
            if access.writes() && texture.managed_over().is_some())
}

/// Whether `through` is a texture by an image of its own over a Managed buffer's device copy, its
/// second plane's too: what a command that uses it looks at before it reads or writes the image
/// (`crate::command::Building::managed_use`).
#[inline]
pub(crate) fn managed_image(through: Through<'_>) -> bool {
    match through {
        Through::Texture(texture) | Through::Whole(texture) => {
            texture.managed_over().is_some()
                || (texture.plane_texture()).is_some_and(|plane| plane.managed_over().is_some())
        }
        Through::Buffer(_) | Through::Rows(_) => false,
    }
}

/// Whether `through` is Shared memory: a Shared buffer, or a texture over one or in a Shared heap.
#[inline]
pub(crate) fn is_shared(through: Through<'_>) -> bool {
    match through {
        Through::Buffer(buffer) => buffer.is_shared(),
        Through::Texture(texture) | Through::Whole(texture) | Through::Rows(texture) => {
            texture.shared_block().is_some()
        }
    }
}

/// Whether the Shared rules copy an image over a buffer of its own among a texture's: its own or
/// the second plane's of a texture over a surface's two planes (a two-plane YCbCr texture's
/// chroma plane, or an alpha plane). The same at every call.
pub(crate) fn copied(texture: &Arc<TextureInner>) -> bool {
    texture.copied_shared() || (texture.plane_texture()).is_some_and(|plane| plane.copied_shared())
}

/// The device's live textures over buffers placed in heaps whose texels lie in images of their own
/// that copies fill, this module's and the tiled ones (`crate::tiled`), by the heap's block: what a
/// heap's declaration alone names (`DeclaredResources::add_heap`). Each is held weakly and leaves as
/// it drops.
#[derive(Default)]
pub(crate) struct ByBlock {
    /// How many there are: while none is, a `useHeap:` looks for none.
    live: AtomicUsize,
    textures: Mutex<HashMap<BlockId, Vec<Weak<TextureInner>>>>,
}

impl ByBlock {
    /// `texture`, just made over a heap's buffer in `block`, is one.
    pub(crate) fn hold(&self, block: BlockId, texture: &Arc<TextureInner>) {
        (lock(&self.textures).entry(block).or_default()).push(Arc::downgrade(texture));
        self.live.fetch_add(1, Relaxed);
    }

    /// One over a heap's buffer in `block` is dropping: its last handle is gone.
    pub(crate) fn release(&self, block: BlockId) {
        self.live.fetch_sub(1, Relaxed);
        let mut textures = lock(&self.textures);
        if let Some(held) = textures.get_mut(&block) {
            held.retain(|texture| texture.strong_count() > 0);
            if held.is_empty() {
                textures.remove(&block);
            }
        }
    }

    /// Those over the heaps' buffers in `block`.
    pub(crate) fn within(&self, block: BlockId) -> Vec<Arc<TextureInner>> {
        if self.live.load(Relaxed) == 0 {
            return Vec::new();
        }
        let textures = lock(&self.textures);
        (textures.get(&block).into_iter().flatten())
            .filter_map(Weak::upgrade)
            .collect()
    }
}

/// What a segment does to its textures over a buffer in an image of their own. Once it has
/// ended ([`Overs::end`]), what the submit thread reads of it: the copies the leading copy makes,
/// and the buffers it wrote.
#[derive(Default)]
pub(crate) struct Overs {
    /// The textures it used; once it has ended, those that lean on the leading copy alone.
    used: Vec<Used>,
    /// The images of the textures its first use of wrote whole ([`Reached::Whole`]).
    whole_first: Vec<vk::Image>,
    /// The blocks the used textures lie in.
    under: HashSet<BlockId, BuildHasherDefault<AddressHasher>>,
    /// The memory the segment's commands wrote other than by a copy back.
    wrote: Written,
    /// The memory copies back wrote, each span with the texture whose copy it was: each pair
    /// once.
    backed: Vec<(Span, u32)>,
    /// A command of the segment wrote through an address outside its resources, or was recorded
    /// while no such texture lived, its writes untracked.
    unbound: bool,
    /// A command of the segment was recorded while no such texture lived, its writes untracked
    /// ([`untracked`](Self::untracked)).
    untracked: bool,
    /// The textures used whose images a command wrote since their bytes last went back
    /// (`Used::buffer_stale`).
    ahead: usize,
    /// The commands and barriers that looked at it or changed it: while it stays the same, so does
    /// what a command's writes left ([`changes`](Self::changes())), and what one owes
    /// ([`stands`](Self::stands)).
    changes: u64,
}

/// A texture over a buffer in an image of its own that a segment used.
struct Used {
    /// The texture's id, which its views share.
    texture: u32,
    /// The copy between its buffer and its image, with the memory its texels lie in
    /// ([`OverCopy::memory`]).
    copy: OverCopy,
    /// Its first use in the segment came before any write of the buffer in it: the image holds
    /// the bytes of the submission's leading copy.
    leans: bool,
    /// A command wrote memory its texels lie in, or another such texture's image over bytes this
    /// one holds, after the image last took its bytes: never while `buffer_stale`.
    image_stale: bool,
    /// A command wrote the image after its bytes last went back.
    buffer_stale: bool,
    /// While `buffer_stale`: the texels those commands may have written, which alone go back. What
    /// the host wrote to the others meanwhile stays, as in Metal, whose texture is the buffer's
    /// memory. Every texel where a command names no region: a shader's writes.
    wrote: TexelBox,
    /// Its image is ahead of its buffer by what the open pass wrote as its attachments and
    /// resolves alone, and no memory barrier of the pass came since: Metal orders no read of the
    /// buffer after those writes ([`Overs::attached`], [`Overs::attachments_ordered`]).
    attached: bool,
}

/// The least box that holds `a` and `b`, neither empty.
fn joined([ax, ay, ar, ab]: TexelBox, [bx, by, br, bb]: TexelBox) -> TexelBox {
    [ax.min(bx), ay.min(by), ar.max(br), ab.max(bb)]
}

/// What a command reaches in memory through addresses outside its resources.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outside {
    Nothing,
    /// A draw of the open pass that reads there, and writes nothing there.
    DrawReads,
    Anything,
}

/// What a held group's ended segments wrote, as [`Overs`] keeps it.
#[derive(Default)]
pub(crate) struct Leans {
    /// The images of the textures a segment wrote whole at its first use of them.
    whole_first: Vec<vk::Image>,
    wrote: Written,
    backed: Vec<(Span, u32)>,
    unbound: bool,
    untracked: bool,
}

impl Leans {
    /// The bytes the copies back these made of their textures over a buffer wrote.
    pub(crate) fn backs(&self) -> impl Iterator<Item = Span> + '_ {
        self.backed.iter().map(|&(span, _)| span)
    }

    /// Whether `later`, an ended segment after these in one submission, leans on the leading copy
    /// for memory these wrote (a texture's own copy back aside): where so, it leads a new group.
    pub(crate) fn conflicts(&self, later: &Overs) -> bool {
        (later.used.iter()).any(|used| {
            let memory = used.copy.memory;
            self.unbound
                || self.wrote.meets(memory)
                || (self.backed.iter()).any(|&(span, by)| span.meets(memory) && by != used.texture)
        })
    }

    /// Whether a segment of these wrote `image` whole before it read it, so that a leading copy
    /// into it for a segment after that one ([`conflicts`](Self::conflicts) not) would be
    /// overwritten unread.
    pub(crate) fn writes_first(&self, image: vk::Image) -> bool {
        self.whole_first.contains(&image)
    }

    /// Adds the writes of `later`, an ended segment.
    pub(crate) fn join(&mut self, later: &Overs) {
        self.whole_first.extend_from_slice(&later.whole_first);
        self.wrote.extend(&later.wrote);
        self.backed.extend_from_slice(&later.backed);
        self.unbound |= later.unbound;
        self.untracked |= later.untracked;
    }
}

/// The copies a command needs first: each stale buffer back from its image, then each stale image
/// in from its buffer.
#[derive(Default)]
pub(crate) struct Copies {
    pub(crate) back: Vec<OverCopy>,
    pub(crate) into: Vec<OverCopy>,
}

impl Copies {
    pub(crate) fn is_empty(&self) -> bool {
        self.back.is_empty() && self.into.is_empty()
    }
}

impl Overs {
    /// The copies a command that reaches `reached` needs first, in order: each texture over a
    /// buffer in an image of its own taking its image in where a command of the segment wrote
    /// memory its texels lie in since, and each buffer reached (a texture in place over one
    /// reaches it) taking back the images a command wrote since of the textures whose bytes meet
    /// its, every one where the command reaches memory through an address outside its resources
    /// (`outside`), but for a draw that only reads there: that one owes none for an image that
    /// the draw's own pass alone wrote, as an attachment, since the pass's last memory barrier,
    /// as Metal orders no read of the buffer after those writes. While no image is ahead of its
    /// buffer ([`ahead`](Self::ahead)), a buffer reached owes nothing. A texture over a surface's
    /// two planes reaches its second plane as well: a two-plane YCbCr texture's chroma plane
    /// (read by shaders or written by a pass's store), or an alpha plane, which a pass writes as
    /// an attachment of its own and so reaches itself.
    pub(crate) fn before<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
        outside: Outside,
    ) -> Copies {
        let unbound = |used: &Used| match outside {
            Outside::Nothing => false,
            Outside::DrawReads => !used.attached,
            Outside::Anything => true,
        };
        self.changes += 1;
        let mut copies = Copies::default();
        for (reached, _) in reached {
            let spans = match reached {
                Reached::Texture(texture) | Reached::Whole(texture) | Reached::Part(texture, _) => {
                    let whole = matches!(reached, Reached::Whole(_));
                    [Some(texture), texture.plane_texture()].map(|plane| {
                        let plane = plane?;
                        match self.uses(plane, whole, &mut copies) {
                            true => None,
                            false => plane.in_place_span(),
                        }
                    })
                }
                Reached::Buffer(span) => [Some(span), None],
            };
            for span in spans.into_iter().flatten() {
                if self.ahead > 0 {
                    self.backs(&mut copies.back, |used| {
                        unbound(used) || used.copy.memory.meets(span)
                    });
                }
            }
        }
        if outside != Outside::Nothing && self.ahead > 0 {
            self.backs(&mut copies.back, unbound);
        }
        copies
    }

    /// Whether [`before`](Self::before) of `reached` and `outside` owes no copy and marks nothing:
    /// the segment used each texture over a buffer in an image of its own that is reached, each
    /// such image is up to date, and no other image ahead of its buffer lies over memory reached.
    pub(crate) fn stands<'a>(
        &self,
        mut reached: impl Iterator<Item = (Reached<'a>, Access)>,
        outside: Outside,
    ) -> bool {
        let ahead = |owes: &dyn Fn(&Used) -> bool| {
            self.ahead > 0 && (self.used.iter()).any(|used| used.buffer_stale && owes(used))
        };
        let clear = |span| !ahead(&|used| used.copy.memory.meets(span));
        let unbound = match outside {
            Outside::Nothing => false,
            Outside::DrawReads => ahead(&|used| !used.attached),
            Outside::Anything => ahead(&|_| true),
        };
        !unbound
            && reached.all(|(reached, _)| {
                let planes = match reached {
                    Reached::Buffer(span) => return clear(span),
                    Reached::Whole(_) => return false,
                    Reached::Texture(texture) | Reached::Part(texture, _) => {
                        [Some(texture), texture.plane_texture()]
                    }
                };
                planes.into_iter().flatten().all(|plane| {
                    if !plane.copied_shared() {
                        return plane.in_place_span().is_none_or(clear);
                    }
                    let id = plane.id();
                    // Its image is stale since any write of another over the same bytes.
                    (self.used.iter().rfind(|used| used.texture == id))
                        .is_some_and(|held| !held.image_stale)
                })
            })
    }

    /// A command uses `texture`: where it is a texture over a buffer in an image of its own, first
    /// the copy back of each other such texture whose image over bytes this one holds a command
    /// wrote since they last went back, then its copy in where its image is stale, or, at its
    /// first use in the segment, where a command of the segment wrote memory its texels lie in;
    /// false for any other texture. Where the command writes its image `whole` before reading it,
    /// no copy in: the image is up to date once written, and a first use leans on no leading
    /// copy.
    fn uses(&mut self, texture: &Arc<TextureInner>, whole: bool, copies: &mut Copies) -> bool {
        if !texture.copied_shared() {
            return false;
        }
        let id = texture.id();
        let found = self.used.iter().rposition(|used| used.texture == id);
        if self.ahead > 0 {
            let memory = match found {
                Some(at) => self.used[at].copy.memory,
                None => match texture.copied_over() {
                    Some((_, copy)) => copy.memory,
                    None => return false,
                },
            };
            // The other image goes back to the memory, which the copy in reads: this texture's
            // image is stale since that write (`after`), or takes its first copy in after it.
            self.backs(&mut copies.back, |used| {
                used.texture != id && used.copy.memory.meets(memory)
            });
        }
        if let Some(at) = found {
            let used = &mut self.used[at];
            if used.image_stale {
                if !whole {
                    copies.into.push(used.copy);
                }
                used.image_stale = false;
            }
            return true;
        }
        let Some((_, copy)) = texture.copied_over() else {
            return false;
        };
        let wrote = self.unbound
            || self.wrote.meets(copy.memory)
            || (self.backed.iter()).any(|&(span, _)| span.meets(copy.memory));
        if wrote && !whole {
            copies.into.push(copy);
        }
        if whole {
            self.whole_first.push(copy.image);
        }
        self.under.insert(copy.memory.block);
        self.used.push(Used {
            texture: id,
            copy,
            leans: !wrote && !whole,
            image_stale: false,
            buffer_stale: false,
            wrote: [0; 4],
            attached: false,
        });
        true
    }

    /// The copies back a command owes ahead of the moves from undefined of the heap textures it
    /// writes, whose memory is `taken` (`crate::alias`): of each texture whose image is ahead of
    /// its buffer over bytes one of those takes. The bytes are the heap texture's from the move
    /// on, and a copy back behind it, the segment's end's at the latest, would write over what it
    /// holds.
    ///
    /// Any such write is behind a move: the image's own write left the heap texture stale, or, of
    /// one placed after that write, opened a segment for its check, and the one before took its
    /// copies back at its end.
    pub(crate) fn taken(&mut self, taken: impl Iterator<Item = Span>) -> Copies {
        self.changes += 1;
        let mut copies = Copies::default();
        for span in taken {
            self.backs(&mut copies.back, |used| used.copy.memory.meets(span));
        }
        copies
    }

    /// Each used texture's copy back, into `back`, where its image is ahead of its buffer and
    /// `reaches` holds of it.
    fn backs(&mut self, back: &mut Vec<OverCopy>, reaches: impl Fn(&Used) -> bool) {
        for used in &mut self.used {
            if used.buffer_stale && reaches(used) {
                back.push(used.copy.of(used.wrote));
                used.buffer_stale = false;
                self.ahead -= 1;
                let pair = (used.copy.memory, used.texture);
                if !self.backed.contains(&pair) {
                    self.backed.push(pair);
                }
            }
        }
    }

    /// After a command that reached `reached`: a texture it wrote is to go back to its buffer,
    /// and every other such texture whose bytes meet its is to take them in again; a buffer it
    /// wrote (a texture in place over one writes it) is to go into every texture whose bytes meet
    /// the buffer's, all where it wrote through an address outside its resources (`unbound`). The
    /// image of a texture it wrote holds the newest texels whatever else it wrote, as over a
    /// Managed buffer (`Building::wrote_texture_managed`): what it wrote under them by an address
    /// in the same command is lost, as no call says which of the two bytes came last.
    pub(crate) fn after<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
        unbound: bool,
    ) {
        self.written(reached, unbound, false);
    }

    /// [`after`](Self::after) for `reached`, the attachments and resolve textures the open pass
    /// writes as such: until its next memory barrier, a read of the pass's own draws through an
    /// address outside their resources owes no copy back of one that was not ahead of its buffer
    /// already.
    pub(crate) fn attached<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
    ) {
        self.written(reached, false, true);
    }

    /// A memory barrier of the open pass, or its end: every later read of memory comes after what
    /// it wrote so far.
    pub(crate) fn attachments_ordered(&mut self) {
        self.changes += 1;
        for used in &mut self.used {
            used.attached = false;
        }
    }

    /// What [`after`](Self::after) and [`attached`](Self::attached) share.
    fn written<'a>(
        &mut self,
        reached: impl IntoIterator<Item = (Reached<'a>, Access)>,
        unbound: bool,
        attached: bool,
    ) {
        self.changes += 1;
        // A function's write of a texture held as its two planes stores into the chroma plane too.
        let each = |reached: Reached<'a>| {
            let plane = match reached {
                Reached::Texture(texture) | Reached::Whole(texture) | Reached::Part(texture, _) => {
                    texture.stored_plane().map(Reached::Texture)
                }
                Reached::Buffer(_) => None,
            };
            [Some(reached), plane].into_iter().flatten()
        };
        let written = (reached.into_iter()).filter(|(_, access)| access.writes());
        for reached in written.flat_map(|(reached, _)| each(reached)) {
            let span = match reached {
                Reached::Texture(texture) | Reached::Whole(texture) | Reached::Part(texture, _) => {
                    let id = texture.id();
                    if texture.copied_shared() {
                        if let Some(at) = self.used.iter().rposition(|used| used.texture == id) {
                            let memory = self.used[at].copy.memory;
                            let used = &mut self.used[at];
                            used.attached = attached && (used.attached || !used.buffer_stale);
                            let wrote = match reached {
                                Reached::Part(_, texels) => texels,
                                _ => used.copy.texels(),
                            };
                            if used.buffer_stale {
                                used.wrote = joined(used.wrote, wrote);
                            } else {
                                (used.buffer_stale, used.wrote) = (true, wrote);
                                self.ahead += 1;
                            }
                            // The other images over these bytes hold them no longer.
                            for used in &mut self.used {
                                if used.texture != id && used.copy.memory.meets(memory) {
                                    used.image_stale = true;
                                }
                            }
                        }
                        continue;
                    }
                    // A texture of an image of its own writes no buffer.
                    match texture.in_place_span() {
                        Some(span) => span,
                        None => continue,
                    }
                }
                Reached::Buffer(span) => span,
            };
            if self.under.contains(&span.block) {
                for used in &mut self.used {
                    if used.copy.memory.meets(span) {
                        used.image_stale = true;
                    }
                }
            }
            self.wrote.insert(span);
        }
        if unbound {
            self.unbound = true;
            for used in &mut self.used {
                used.image_stale = true;
            }
        }
        // An image still ahead of its buffer here is one the command wrote: `before` took back
        // each other image whose bytes it reached.
        if self.ahead > 0 {
            for used in self.used.iter_mut().filter(|used| used.buffer_stale) {
                used.image_stale = false;
            }
        }
    }

    /// A command recorded while no such texture lived: its writes, untracked, count as a write
    /// through an address that reaches every block. Where one was already, with no such texture
    /// used in the segment since its begin, that leaves nothing to mark.
    #[inline]
    pub(crate) fn untracked(&mut self) {
        if self.untracked && self.used.is_empty() {
            return;
        }
        self.after([], true);
        self.untracked = true;
    }

    /// Whether a command's writes went untracked through an address, or images are ahead, for the device
    /// tests and a build that checks its draws (`crate::render_encoder::checked`).
    #[cfg(any(all(test, any(m2v_gpu, m2v_cpu_icd)), m2v_draws_checked))]
    pub(crate) fn standing(&self) -> (bool, bool, usize) {
        (self.untracked, self.unbound, self.ahead)
    }

    /// The commands and barriers that looked at it or changed it. What [`after`](Self::after)
    /// leaves of a command's writes, the same command's again leaves as it is: each mark it makes
    /// is made and each span it keeps is kept, where nothing came between. And a command that owed
    /// no copy owes none ([`stands`](Self::stands)).
    pub(crate) fn changes(&self) -> u64 {
        self.changes
    }

    /// For the checks of an unoptimised build: whether [`after`](Self::after) of the same writes
    /// would leave it as it is.
    #[cfg(debug_assertions)]
    pub(crate) fn holds<'a>(
        &self,
        mut reached: impl Iterator<Item = (Reached<'a>, Access)>,
        unbound: bool,
    ) -> bool {
        let stale = |memory: Span, but: Option<u32>| {
            (self.used.iter())
                .filter(|used| Some(used.texture) != but && used.copy.memory.meets(memory))
                .all(|used| used.image_stale || used.buffer_stale)
        };
        let written = reached.all(|(reached, access)| {
            let span = match reached {
                _ if !access.writes() => None,
                Reached::Buffer(span) => Some(span),
                Reached::Texture(texture) | Reached::Whole(texture) | Reached::Part(texture, _) => {
                    if texture.copied_shared() {
                        let used = self.used.iter().rfind(|used| used.texture == texture.id());
                        return used.is_none_or(|used| {
                            let wrote = match reached {
                                Reached::Part(_, texels) => texels,
                                _ => used.copy.texels(),
                            };
                            used.buffer_stale
                                && joined(used.wrote, wrote) == used.wrote
                                && stale(used.copy.memory, Some(used.texture))
                        });
                    }
                    texture.in_place_span()
                }
            };
            span.is_none_or(|span| stale(span, None) && self.wrote.spans.contains(&span))
        });
        let every = || (self.used.iter()).all(|used| used.image_stale || used.buffer_stale);
        written && (!unbound || (self.unbound && every()))
    }

    /// Whether a texture the segment used has an image ahead of its buffer: a command wrote it
    /// since its bytes last went back. While none has, a command's reads of buffers owe nothing.
    pub(crate) fn ahead(&self) -> bool {
        self.ahead > 0
    }

    /// A continued pass keeps its images in attachment layout. Leave the leading copy
    /// on the original segment, but defer the copy back until the pass restores home layout.
    pub(crate) fn resume_pass(&mut self, pass: &crate::pass::Pass) -> Overs {
        let mut next = Overs::default();
        for used in &mut self.used {
            let holds = |texture: &crate::texture::Texture| {
                texture.id() == used.texture
                    || texture
                        .object()
                        .plane_texture()
                        .is_some_and(|p| p.id() == used.texture)
            };
            if pass.targets().any(|t| holds(&t.texture))
                || (pass.resolving && pass.resolves().any(|r| holds(&r.texture)))
            {
                next.under.insert(used.copy.memory.block);
                next.used.push(Used {
                    leans: false,
                    ..*used
                });
                if used.buffer_stale {
                    used.buffer_stale = false;
                    self.ahead -= 1;
                    next.ahead += 1;
                }
            }
        }
        next
    }

    /// At the segment's end: every image a command wrote goes back to its buffer (the copies,
    /// which the caller records), and the textures kept are those that lean on the leading copy.
    pub(crate) fn end(&mut self) -> Vec<OverCopy> {
        let mut back = Vec::new();
        self.backs(&mut back, |_| true);
        self.used.retain(|used| used.leans);
        back
    }

    /// Of an ended segment: the copies of the textures whose images the leading copy fills.
    pub(crate) fn leaning(&self) -> impl Iterator<Item = OverCopy> + '_ {
        self.used.iter().map(|used| used.copy)
    }
}

/// Records `copies` into `command`, a command buffer's, after every earlier command and before
/// every later one: first each buffer's bytes back from its image, then each image's bytes in from
/// its buffer, each set between a pair of barriers; counted, the barriers in
/// `Metrics::other_barriers`. Whether a copy back wrote a Shared buffer, which the host reads, is
/// the answer.
///
/// # Safety
///
/// `command` is recording outside any render pass, and holds each image and buffer until it
/// retires; each image is in its home layout between commands.
pub(crate) unsafe fn record(
    device: &ash::Device,
    command: vk::CommandBuffer,
    copies: &Copies,
    counters: &Counters,
) -> bool {
    // SAFETY: the caller's contract.
    unsafe {
        let cause = Metric::OtherBarriers;
        record_side(device, command, &copies.back, false, cause, counters);
        record_side(device, command, &copies.into, true, cause, counters);
    }
    copies.back.iter().any(|copy| copy.shared)
}

/// Records `copies` into `command`: each buffer's bytes into its image (`into`), or back, between
/// one pair of barriers, counted in `cause`, one of the barrier causes; each copy counted. A copy
/// into an image moves it from the undefined layout, discarding what it held: its one region writes
/// the image's whole level and slice, of its only aspect, the colour one (`texture::over_texel`
/// refuses any other texture over a buffer). A copy back moves it from the layout it is in
/// (`OverCopy::layout`), which keeps its texels; both leave it in that layout. Answers how many
/// barriers it recorded: none where `copies` is empty, else the two.
///
/// # Safety
///
/// As [`record`].
pub(crate) unsafe fn record_side(
    device: &ash::Device,
    command: vk::CommandBuffer,
    copies: &[OverCopy],
    into: bool,
    cause: Metric,
    counters: &Counters,
) -> u64 {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    if copies.is_empty() {
        return 0;
    }
    counters.count(Metric::OverCopyBatches);
    let access = match into {
        true => A::TRANSFER_WRITE,
        false => A::TRANSFER_READ,
    };
    // The transfer layout of the side, or home under unified image layouts
    // (`OverCopy::into_layout`).
    let layout = |copy: &OverCopy| match into {
        true => copy.into_layout,
        false => copy.back_layout,
    };
    let image = |copy: &OverCopy, old, new| {
        let first = vk::ImageSubresourceRange {
            aspect_mask: copy.aspects,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        moved(copy.image, first, old, new)
    };
    let from = |copy: &OverCopy| match into {
        true => vk::ImageLayout::UNDEFINED,
        false => copy.layout,
    };
    let away: Vec<_> = (copies.iter())
        .map(|copy| {
            image(copy, from(copy), layout(copy))
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(access)
        })
        .collect();
    let back: Vec<_> = (copies.iter())
        .map(|copy| {
            image(copy, layout(copy), copy.layout)
                .src_stage_mask(S::COPY)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(IMAGE_ACCESSES)
        })
        .collect();
    // Every earlier command runs first, its writes visible to the copies and to every later
    // command, as a blit's first barrier makes them; the copies' writes are visible to every
    // later command. A copy into an image writes memory of the image's own, which its image
    // barrier reaches whole.
    let earlier = [memory_barrier(Reach::Commands)];
    let later = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COPY)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
    // SAFETY: the caller's contract; each region lies in its buffer and image, checked at the
    // texture's creation.
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default()
                .memory_barriers(&earlier)
                .image_memory_barriers(&away),
        );
        for copy in copies {
            match into {
                true => device.cmd_copy_buffer_to_image(
                    command,
                    copy.buffer,
                    copy.image,
                    layout(copy),
                    &[copy.region],
                ),
                false => device.cmd_copy_image_to_buffer(
                    command,
                    copy.image,
                    layout(copy),
                    copy.buffer,
                    copy_out::regions(&copy.unit, copy.region).as_slice(),
                ),
            }
            counters.over_copied(copy.bytes, copy.imported, copy.class, copy.kind);
        }
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default()
                .memory_barriers(&later[usize::from(into)..])
                .image_memory_barriers(&back),
        );
    }
    counters.count(cause);
    counters.count(cause);
    counters.count_by(Metric::HomeMoves, home_moves(&away) + home_moves(&back));
    2
}

/// A copy back a reader of a Managed buffer's device copy takes ([`ManagedOvers::backs`]): the
/// texture's id, its copy and its image, which the reader's command buffer or upload keeps.
pub(crate) type Back = (u32, OverCopy, Arc<Image>);

/// The copies a command takes first between a Managed buffer's device copy and the textures over it
/// in images of their own, recorded in this order.
#[derive(Default)]
pub(crate) struct Sides {
    /// The copies back owed by textures the command buffer wrote.
    pub(crate) backs: Vec<Back>,
    /// The copies in of textures the command uses whose bytes the command buffer wrote since their
    /// images last took them.
    pub(crate) into: Vec<OverCopy>,
}

impl Sides {
    pub(crate) fn is_empty(&self) -> bool {
        self.backs.is_empty() && self.into.is_empty()
    }

    /// Records them into `command`, the copies back and then those in, each side ordered as a
    /// blit's copy is.
    ///
    /// # Safety
    ///
    /// `command` records outside any render pass and is externally synchronized; its command buffer
    /// keeps each image, and each buffer, until it retires; between commands each image is in its
    /// home layout, or in the one its copy names ([`OverCopy::layout`]).
    pub(crate) unsafe fn record(&self, core: &Core, command: vk::CommandBuffer) {
        let backs: Vec<OverCopy> = self.backs.iter().map(|(_, copy, _)| *copy).collect();
        for (copies, into) in [(&backs, false), (&self.into, true)] {
            let cause = Metric::OtherBarriers;
            // SAFETY: the caller's contract.
            unsafe { record_side(&core.device, command, copies, into, cause, &core.counters) };
        }
    }

    /// As the submit thread stages a segment that needs them first (`crate::submit`): they, recorded
    /// into a command buffer of `recorder` that goes ahead of the segment's. It records under the
    /// work lock, as [`crate::alias::stage`] does.
    ///
    /// Err: the Vulkan call that failed, which loses the device.
    pub(crate) fn stage(
        &self,
        core: &Core,
        recorder: &mut Option<Recorder>,
    ) -> Result<vk::CommandBuffer, DeviceLoss> {
        let command = staged(core, recorder)?;
        // SAFETY: the command buffer is recording outside a rendering, and only the submit thread
        // has it; the command buffer it leads keeps the image of each copy back, and each texture
        // copied in or over the buffer copied into, until it retires; between commands each image
        // is in its home layout.
        unsafe { self.record(core, command) };
        end_own(core, command).map_err(DeviceLoss::of("vkEndCommandBuffer"))?;
        Ok(command)
    }
}

/// Bytes of a Managed buffer's device copy that a command buffer wrote since it last signalled an
/// event: by a command that writes the buffer (all of it), or by a texture's copy back (the
/// texture's range).
pub(crate) struct DeviceWrite {
    pub(crate) buffer: u32,
    pub(crate) range: (u64, u64),
    /// The textures over them in images of their own whose images hold them: they took them since,
    /// or wrote over them.
    pub(crate) current: Vec<u32>,
}

/// A texture over a Managed buffer's device copy in an image of its own that holds what the segments
/// of its submission wrote of its bytes: the submission owes it no copy in for those writes.
#[derive(Clone, Copy)]
pub(crate) struct Current {
    pub(crate) texture: u32,
    pub(crate) buffer: u32,
    pub(crate) range: (u64, u64),
}

/// A texture over a Managed buffer's device copy in an image of its own, as its buffer keeps it
/// ([`ManagedOvers`]): the copies Metal's Managed events owe it.
struct Entry {
    /// The texture's id.
    texture: u32,
    /// Its image, held while the entry lives.
    image: Arc<Image>,
    /// Its copies, whose `range` is its bytes in the buffer: `start..end`.
    copy: OverCopy,
    /// An event named its range since its last copy in: its making, or submitted device work that
    /// wrote the buffer or another texture over a range that meets its.
    into: bool,
    /// The commit number of the first capture that copied it in while `into` held: that copy in
    /// runs ahead of every command buffer numbered at or after it (`crate::capture`), which then
    /// takes none, while one numbered before it may run first and still takes its own.
    captured: Option<u64>,
    /// Submitted device work wrote it since its last copy back: the upload that leads a later
    /// submission takes the copy. A segment's submission makes it owed, unless a later command of
    /// its own command buffer took the copy: the upload that leads that submission runs before the
    /// segment, and one that never runs owes nothing.
    back: bool,
    /// The texture is released: the entry lives for its copy back alone, and its id may name a
    /// texture made since, which a lookup by id finds instead.
    released: bool,
}

impl Entry {
    /// Whether it is live texture `texture`'s entry.
    fn of(&self, texture: u32) -> bool {
        self.texture == texture && !self.released
    }

    /// Its copy back, for the upload that makes it to take, with its image. A released texture's
    /// release counts as waiting from here, as the entry leaves
    /// [`Gauges::managed_overs_released`](crate::Gauges::managed_overs_released).
    fn taken(&self) -> Back {
        if self.released {
            self.image.release_waits();
        }
        (self.texture, self.copy, Arc::clone(&self.image))
    }
}

/// A Managed buffer's textures over its device copy in an image of their own (`Entry`), each owing
/// copies only at Metal's own Managed events:
///
/// - **In** after a didModifyRange over its range: the capture of the range at the first commit
///   that names the buffer (`crate::capture`) makes it, after its copies into the device copy, in
///   the same command buffer. And at its making, or where device work wrote the buffer (a binding
///   whose compiled interface writes it, a `use_resource` for writing where a function may write
///   past its slots, a blit or fill into it, a write of a texture in place over
///   it) or another texture over a range
///   that meets its, before the next command that uses the texture. One in the write's own command
///   buffer, recorded after it with no event signalled between them, makes it in its own commands
///   ([`DeviceWrite`]), but for one that writes the texture whole; the write's submission then owes
///   the texture nothing ([`Current`]). One in a command buffer that goes in the write's submission,
///   behind it, has it made ahead of its segment, in a command buffer the submit thread records
///   ([`Sides::stage`]). For any other the upload that leads the first
///   submission that uses the texture makes it, taken as that submission goes, as the device's one
///   `VkQueue` runs submissions in the order they go, so a command buffer of another queue that
///   passes a group held takes it ahead of the group. A capture over its range settles that copy
///   only for the command buffers committed at or after the capture, which run behind its copy in;
///   one committed before it may run first, and takes its own. Both copy from the device copy,
///   never from the consumer's bytes a second time. Apple GPUs may alias Managed memory; the
///   documented contract, not one GPU's answer, is the rule here.
/// - **Back** where device work wrote the texture since the last copy back: before the next
///   reader of the device copy (a binding whose interface reads the buffer, a blit from it, a use
///   of a texture in place over it, a copy into another texture over a range that meets its, a use
///   of that one, a synchronize, a capture of a range over it), not after each write. A reader in the write's own
///   command buffer, recorded after it, takes it in its own commands. One in a
///   command buffer that goes in the write's submission, behind it, has it made ahead of its
///   segment, as a copy in is. Any other reader
///   runs after the write only where the write was submitted first, Metal running a queue's
///   command buffers in the order they are committed, whichever was encoded first: the upload that
///   leads the reader's submission takes it once the write's segment was submitted, as the upload
///   runs before the submission's commands. A capture's is taken by the upload that leads
///   the submission that takes its copy-in, a write in the same group held going first in a
///   submission of its own (`crate::capture`), and settled with no copy where the capture's
///   ranges cover the texture's whole range and its copy-in goes first in the submission
///   ([`backs_before`](ManagedOvers::backs_before)). A texture released while its copy back is owed
///   leaves its image with the buffer for that copy alone: the upload that leads the next
///   submission takes it, whatever that submission reads, unless a reader took it first, and the
///   entry goes with it ([`released_backs`](ManagedOvers::released_backs)). The buffer's release
///   drops it uncopied. So the released entries a buffer keeps are those released since the last
///   submission, counted in
///   [`Gauges::managed_overs_released`](crate::Gauges::managed_overs_released). A texture written
///   only by a command buffer never committed owes nothing for that write.
pub(crate) struct ManagedOvers {
    entries: Mutex<Vec<Entry>>,
    /// The entries' count, read without the lock.
    count: AtomicUsize,
    /// The released entries' count, which the device's gauge holds
    /// ([`Gauges::managed_overs_released`](crate::Gauges::managed_overs_released)).
    released: AtomicUsize,
    /// The device lists its buffer among those with such a texture made since they were
    /// (`crate::submit::Work::list_over`).
    listed: AtomicBool,
    counters: Counters,
}

/// A texture over a buffer no host write reaches in an image of its own, as the submissions keep
/// it ([`PrivateOvers`]).
struct Kept {
    /// The texture, whose image is its key while it lives.
    texture: Weak<TextureInner>,
    id: u32,
    memory: Span,
    /// The block its texels lie in: once an unseen writer is placed over them
    /// (`crate::memory::Block::unseen_writer`), the texture takes the Shared rules. The texture
    /// holds its buffer, and so the block, while it lives.
    block: Weak<Block>,
    /// Of an exported block: whether a public call handed out an address of its memory
    /// (`crate::memory::Block::address_out`), only after which a write through an address
    /// reaches it. `None` for a block of the pool, whose handle states its address from the take
    /// ([`crate::BlockInfo::gpu_address`]): a write through an address may reach it at any time.
    addressed: Option<Arc<AtomicBool>>,
    /// An event changed its bytes since its image last took them: the commit number from which
    /// every command buffer runs behind that event (0 for a submitted write).
    owed: Option<u64>,
}

/// The textures in an image of their own over a buffer in a block no host write reaches
/// (`crate::memory::Memory::host_unwritten`): a Private block of the pool, which no one maps, or
/// an exported block ([`crate::Device::new_exported_block`]), Private too. Only the device's
/// commands, and for an exported block the other API, whose writes
/// [`crate::Block::external_writes_done`] announces, change such a block's bytes. So such a
/// texture is copied in once after each event that changes its bytes, by the upload that leads
/// the next submission that leans on the leading copy for it, and a submission that only reads
/// it copies nothing. The events: the texture's making; the other API's writes, which
/// `external_writes_done` marks on the host side for every command buffer committed after the
/// call; a zero fill of the block's bytes ([`crate::Device::zero_block_range`], or
/// [`crate::Device::new_buffer`]'s of a buffer in it), which goes ahead of every command buffer
/// committed after it; and a submitted command's write of memory its texels lie in, a write
/// through an address that may reach the block (every such texture), or another texture's copy
/// back over those bytes. An address of a block of the pool is out from the take, its handle
/// stating it; an exported block's goes out by a public call alone:
/// [`crate::Buffer::gpu_address`] of a buffer whose bytes shaders reach in the block, and a
/// texture buffer's storage element at an index over such bytes. A surface's block in the copy
/// form is the surface's own, whose address never goes out. The acquire and release that hand an
/// exported block over in each submission part that uses it (`crate::handed`) change no byte and
/// are no event. Within a segment the Shared rules stand.
///
/// A heap texture's image or a Managed buffer's device copy placed in a block of the pool writes
/// its bytes unseen by these events (`crate::memory::Block::unseen_writer`): from its placing
/// on, each texture whose texels' bytes meet its own takes the Shared rules, copied in by every
/// submission that leans on the leading copy for it, read as the submission goes. An exported
/// block takes neither (`Gap::HeapTexture`, `Refusal::ManagedCopyExported`).
#[derive(Default)]
pub(crate) struct PrivateOvers {
    /// By image.
    kept: HashMap<vk::Image, Kept, BuildHasherDefault<AddressHasher>>,
}

impl PrivateOvers {
    /// Keeps `texture`, whose copy is `copy`, over a buffer in `block`, owing its first copy in.
    pub(crate) fn add(&mut self, texture: &Arc<TextureInner>, copy: &OverCopy, block: &Arc<Block>) {
        self.kept.retain(|_, kept| kept.texture.strong_count() > 0);
        let kept = Kept {
            texture: Arc::downgrade(texture),
            id: texture.id(),
            memory: copy.memory,
            block: Arc::downgrade(block),
            addressed: block.addressed.clone(),
            owed: Some(0),
        };
        self.kept.insert(copy.image, kept);
    }

    /// An event ahead of every command buffer numbered `number` or later changed the bytes
    /// `range` of block `block` (a zero fill the upload records, or the other API's writes that
    /// [`crate::Block::external_writes_done`] marks): each texture over them owes its copy in.
    pub(crate) fn owe(&mut self, block: BlockId, range: (u64, u64), number: u64) {
        let span = Span {
            block,
            start: range.0,
            end: range.1,
        };
        for kept in self.kept.values_mut() {
            if kept.memory.meets(span) {
                kept.owed = Some(kept.owed.map_or(number, |owed| owed.max(number)));
            }
        }
    }

    /// Whether the submission whose command buffers are numbered `through` at most copies `copy` in:
    /// where an event owes it, settled where every such event runs ahead of the submission,
    /// and always once an unseen writer was placed over its bytes. A texture this does not keep
    /// takes its copy, as the Shared rules have it.
    pub(crate) fn takes(&mut self, copy: &OverCopy, through: u64) -> bool {
        let found = (self.kept.get_mut(&copy.image)).filter(|kept| kept.texture.strong_count() > 0);
        let Some(kept) = found else {
            return true;
        };
        // The submission holds the texture, which holds its block: never the block's last hold.
        let bytes = (kept.memory.start, kept.memory.end);
        let unseen = (kept.block.upgrade()).is_none_or(|block| block.written_unseen(bytes));
        if unseen {
            return true;
        }
        let Some(owed) = kept.owed else {
            return false;
        };
        if owed <= through {
            kept.owed = None;
        }
        true
    }

    /// A submission went whose segments wrote `leans`, its first command buffer that leads numbered
    /// `first`: each texture whose bytes they changed owes its copy in to every later submission.
    /// A texture whose own image alone went back over its bytes owes none: the bytes are the
    /// image's, so what an event ahead of the whole submission owed is settled (a pass that
    /// cleared it whole leaned on no copy in, which [`takes`](Self::takes) would have settled).
    /// An event behind a command buffer of the submission keeps what it owes, as the copy back
    /// may have come before it. A write through an address reaches an exported
    /// block's bytes only where an address of it went out before this submission; the flag read
    /// here covers every call made before the commits it holds, and Metal leaves undefined an
    /// address taken after a commit and written for that command buffer to read.
    pub(crate) fn wrote(&mut self, leans: &Leans, first: u64) {
        self.kept.retain(|_, kept| kept.texture.strong_count() > 0);
        for kept in self.kept.values_mut() {
            let memory = kept.memory;
            let addressed = (kept.addressed.as_ref()).is_none_or(|flag| flag.load(Relaxed));
            let changed = leans.untracked
                || (leans.unbound && addressed)
                || leans.wrote.meets(memory)
                || (leans.backed.iter()).any(|&(span, by)| span.meets(memory) && by != kept.id);
            if changed {
                kept.owed = Some(kept.owed.unwrap_or(0));
            } else if leans.backed.contains(&(memory, kept.id)) {
                kept.owed = kept.owed.filter(|&owed| owed > first);
            }
        }
    }
}

impl Drop for ManagedOvers {
    /// Its released entries go uncopied with it, with the buffer.
    fn drop(&mut self) {
        let released = *self.released.get_mut() as u64;
        self.counters.fall_by(Gauge::ManagedOversReleased, released);
        let count = *self.count.get_mut() as u64;
        self.counters.fall_by(Gauge::ManagedOvers, count);
    }
}

/// Whether two ranges meet.
pub(crate) fn meets(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Whether `range` meets one of `ranges`.
fn meets_any(ranges: &[(u64, u64)], range: (u64, u64)) -> bool {
    ranges.iter().any(|&other| meets(other, range))
}

impl ManagedOvers {
    /// A buffer's, with no entry, whose released entries count in `counters`.
    pub(crate) fn new(counters: Counters) -> ManagedOvers {
        ManagedOvers {
            entries: Mutex::new(Vec::new()),
            count: AtomicUsize::new(0),
            released: AtomicUsize::new(0),
            listed: AtomicBool::new(false),
            counters,
        }
    }

    /// Whether the device already lists its buffer; it does from here.
    pub(crate) fn listed(&self) -> bool {
        self.listed.swap(true, Relaxed)
    }

    /// Whether a texture over it, live or released, owes its copy back for a submitted write.
    pub(crate) fn owes_back(&self) -> bool {
        self.any() && lock(&self.entries).iter().any(|entry| entry.back)
    }

    /// Whether the buffer has an entry.
    pub(crate) fn any(&self) -> bool {
        self.count.load(Relaxed) > 0
    }

    /// Notes `entries` as they now stand: their count, and it and the released ones' in the
    /// device's gauges. Under the entries' lock, so the gauges move in the order the entries
    /// change.
    fn counted(&self, entries: &[Entry]) {
        let released = entries.iter().filter(|entry| entry.released).count();
        for (held, now, gauge) in [
            (&self.count, entries.len(), Gauge::ManagedOvers),
            (&self.released, released, Gauge::ManagedOversReleased),
        ] {
            let was = held.swap(now, Relaxed);
            match now > was {
                true => self.counters.rise_by(gauge, (now - was) as u64),
                false => self.counters.fall_by(gauge, (was - now) as u64),
            }
        }
    }

    /// Keeps texture `texture`'s entry: its image and its copy, owing its first copy in.
    pub(crate) fn add(&self, texture: u32, image: Arc<Image>, copy: OverCopy) {
        let mut entries = lock(&self.entries);
        entries.push(Entry {
            texture,
            image,
            copy,
            into: true,
            captured: None,
            back: false,
            released: false,
        });
        self.counted(&entries);
    }

    /// Texture `texture` is released: its entry goes, but for a copy back owed. Answers whether
    /// it stays for one, which the next submission takes
    /// ([`released_backs`](Self::released_backs)). Its drop calls this, which comes after every
    /// write of it was settled or never runs: each segment that wrote it holds it
    /// (`crate::command::Segment::managed_wrote`) until its submission settles the write
    /// ([`settle`](Self::settle)) or its command buffer ends without it. So a released entry stays
    /// for a copy back alone, and is never settled.
    pub(crate) fn release(&self, texture: u32) -> bool {
        let mut entries = lock(&self.entries);
        let mut stays = false;
        entries.retain_mut(|entry| {
            if entry.of(texture) {
                entry.released = true;
                stays = entry.back;
            }
            !entry.released || entry.back
        });
        self.counted(&entries);
        stays
    }

    /// The upload that leads a submission, whatever the submission reads: each copy back owed by
    /// a released texture, for a write submitted before, taken into `backs`, and its entry gone.
    /// Answers whether it took any, the copies writing the buffer's device copy, which the upload
    /// then keeps. A live texture's copy back waits for a reader ([`backs`](Self::backs)).
    pub(crate) fn released_backs(&self, backs: &mut Vec<Back>) -> bool {
        let mut entries = lock(&self.entries);
        let mut took = false;
        for entry in entries
            .iter_mut()
            .filter(|entry| entry.released && entry.back)
        {
            backs.push(entry.taken());
            entry.back = false;
            took = true;
        }
        entries.retain(|entry| !entry.released || entry.back);
        self.counted(&entries);
        took
    }

    /// A segment that wrote texture `texture` was submitted: the texture owes its copy back where
    /// `owes`, no later command of its command buffer having taken it, and each other texture
    /// whose range meets its owes its copy in, which takes that copy back first, but those that
    /// are `current`: their images took the write's bytes in the submission.
    pub(crate) fn settle(&self, texture: u32, owes: bool, current: impl Fn(u32) -> bool) {
        let mut entries = lock(&self.entries);
        let Some(range) = (entries.iter_mut())
            .find(|entry| entry.of(texture))
            .map(|entry| {
                entry.back |= owes;
                entry.copy.range
            })
        else {
            return;
        };
        for entry in entries.iter_mut() {
            if !entry.of(texture) && !current(entry.texture) && meets(entry.copy.range, range) {
                entry.into = true;
                entry.captured = None;
            }
        }
    }

    /// A command buffer that was to write texture `texture` whole, in place of the copy in it owed
    /// ([`take_into`](Self::take_into)), was withdrawn from its submission: it owes that copy.
    pub(crate) fn owe_into(&self, texture: u32) {
        if let Some(entry) = lock(&self.entries).iter_mut().find(|e| e.of(texture)) {
            entry.into = true;
            entry.captured = None;
        }
    }

    /// Device work wrote the buffer: each texture owes its copy in, but those that are `current`,
    /// whose images took the bytes in the submission or wrote over them.
    pub(crate) fn written(&self, current: impl Fn(u32) -> bool) {
        for entry in (lock(&self.entries).iter_mut()).filter(|entry| !current(entry.texture)) {
            entry.into = true;
            entry.captured = None;
        }
    }

    /// The upload that leads a submission that reads the device copy over `range` of the buffer
    /// (all of it where `None`): each copy back owed by a submitted write of a texture whose range
    /// meets it, taken, into `backs`. A released texture's entry goes once nothing is owed.
    pub(crate) fn backs(&self, range: Option<(u64, u64)>, backs: &mut Vec<Back>) {
        let mut entries = lock(&self.entries);
        for entry in entries.iter_mut() {
            if entry.back && range.is_none_or(|range| meets(entry.copy.range, range)) {
                backs.push(entry.taken());
                entry.back = false;
            }
        }
        entries.retain(|entry| !entry.released || entry.back);
        self.counted(&entries);
    }

    /// A command of the command buffer that wrote `textures` and reads the device copy after
    /// those writes: their copies back, into `backs`, for its own commands to make first. The
    /// copies back owed by other command buffers' writes wait for its submission
    /// ([`backs`](Self::backs)), where the order of the two is known.
    pub(crate) fn own_backs(&self, textures: &[u32], backs: &mut Vec<Back>) {
        let entries = lock(&self.entries);
        for entry in entries
            .iter()
            .filter(|entry| textures.iter().any(|&t| entry.of(t)))
        {
            backs.push((entry.texture, entry.copy, Arc::clone(&entry.image)));
        }
    }

    /// A submission takes the copy-in of a capture of `ranges` of the consumer's bytes into the
    /// device copy (`crate::capture`): the copies back owed by writes submitted before it of
    /// textures whose ranges meet one of `ranges`, or meet a live texture's that does, taken into
    /// `backs`, for the upload that leads the submission to make ahead of the copy-in's copies, so
    /// the consumer's bytes land over them.
    ///
    /// Where the copy-in goes `first` in its submission, after its upload and ahead of every
    /// command buffer of it, a copy back over a range one of `ranges` covers whole is settled and
    /// not made: nothing reads the device copy between the upload and the copy-in, whose copies
    /// then overwrite every byte it would write, and a texture's copy in after them
    /// ([`copies_in_after`](Self::copies_in_after)) reads theirs. One taken behind a command
    /// buffer of its submission, which may read the device copy ahead of it, makes each.
    pub(crate) fn backs_before(&self, ranges: &[(u64, u64)], first: bool, backs: &mut Vec<Back>) {
        let mut entries = lock(&self.entries);
        if !entries.iter().any(|entry| entry.back) {
            return;
        }
        let targets: Vec<(u64, u64)> = (entries.iter())
            .filter(|entry| !entry.released && meets_any(ranges, entry.copy.range))
            .map(|entry| entry.copy.range)
            .collect();
        for entry in entries.iter_mut() {
            if entry.back
                && (meets_any(ranges, entry.copy.range) || meets_any(&targets, entry.copy.range))
            {
                entry.back = false;
                let (start, end) = entry.copy.range;
                let covered = (ranges.iter()).any(|&(from, to)| from <= start && end <= to);
                if !(first && covered) {
                    backs.push(entry.taken());
                }
            }
        }
        entries.retain(|entry| !entry.released || entry.back);
        self.counted(&entries);
    }

    /// A capture copied `ranges` of the consumer's bytes into the device copy (`crate::capture`),
    /// at the commit numbered `number`: each live texture whose range meets one of them takes its
    /// copy in after those copies, in the same command buffer, its copy and image going to
    /// `into`. A copy in it owed for an event before stays owed to the command buffers numbered
    /// before `number`, which may run ahead of the capture's ([`take_into`](Self::take_into)).
    pub(crate) fn copies_in_after(
        &self,
        ranges: &[(u64, u64)],
        number: u64,
        into: &mut Vec<(OverCopy, Arc<Image>)>,
    ) {
        for entry in lock(&self.entries).iter_mut() {
            if !entry.released && meets_any(ranges, entry.copy.range) {
                if entry.into {
                    entry.captured.get_or_insert(number);
                }
                into.push((entry.copy, Arc::clone(&entry.image)));
            }
        }
    }

    /// Whether texture `texture` owes a copy in that a capture of `ranges`, committed before the
    /// command buffer numbered `number` that uses the texture, does not make: the texture was
    /// made after it, and its range meets one of them.
    pub(crate) fn owes_past(&self, texture: u32, number: u64, ranges: &[(u64, u64)]) -> bool {
        lock(&self.entries).iter().any(|entry| {
            entry.of(texture)
                && entry.into
                && entry.captured.is_none_or(|at| at > number)
                && meets_any(ranges, entry.copy.range)
        })
    }

    /// The copy in texture `texture` owes, taken, for the upload that leads the submission of a
    /// command buffer numbered `number` that reads it, as that submission goes: after the copies
    /// back owed by submitted writes of textures whose ranges meet its, its own among them, into
    /// `backs`. Taken as a submission goes, not as a command buffer joins a group held, so the
    /// first submission on the device's one `VkQueue` that reads the texture makes it, of
    /// whichever queue. None where it owes none, or where a capture numbered at or before
    /// `number` copies it in ahead of that command buffer, which settles it
    /// ([`copies_in_after`](Self::copies_in_after)).
    pub(crate) fn take_into(
        &self,
        texture: u32,
        number: u64,
        backs: &mut Vec<Back>,
    ) -> Option<OverCopy> {
        let copy = {
            let mut entries = lock(&self.entries);
            let entry = entries.iter_mut().find(|entry| entry.of(texture))?;
            if !entry.into {
                return None;
            }
            let captured = entry.captured.is_some_and(|at| at <= number);
            entry.into = false;
            entry.captured = None;
            if captured {
                return None;
            }
            entry.copy
        };
        self.backs(Some(copy.range), backs);
        Some(copy)
    }
}

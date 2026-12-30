//! Heap resources whose bytes meet, and the moves of heap textures' images from
//! `VK_IMAGE_LAYOUT_UNDEFINED` that Vulkan's memory aliasing asks for: an image over bytes another
//! resource wrote holds undefined contents, and moves from undefined before it is used again
//! (vkspec "Memory Aliasing"). A device that keeps a compression state beside an image's bytes
//! needs the move, as a write through an alias leaves that state the alias's.
//!
//! Each resource placed in a heap is a [`Placement`], linked at placement with the others of its heap
//! whose bytes meet its, both ways and weakly, but for two buffers: only a texture is ever moved,
//! so a buffer's bytes matter only where a texture's meet them, and a buffer looks only at its
//! heap's textures. A placement keeps its links to textures apart from its links to buffers: a
//! write makes only its texture links stale, and a buffer whose bytes meet no texture's takes part
//! in nothing. A release drops its links and its own entry in its heap's [`Places`]. A heap with
//! no meeting placements holds no links, and its resources' uses pay one test.
//!
//! A use that writes a placement makes its texture links stale. A stale texture's next use that
//! writes it moves its whole image from undefined to its home layout first, and its second plane,
//! where it has one, to the plane's own home layout ([`Moved`]), in a barrier that orders every
//! earlier command before it and every later one after it. Reads of a texture that has moved once
//! move nothing. A buffer is never moved; its writes make its texture links stale. A stale
//! texture takes part until that write, whether or not a link is left: the release of what wrote
//! over its bytes leaves them written over. A host write of a texture
//! (`Texture::replace_region`) is such a use: as its call records its upload, under the work lock,
//! the move it owes goes in the upload ahead of its copy, and its write applies ([`host_write`]).
//! A command buffer committed after the call is staged after it and runs after the upload; one
//! submitted before the call was staged before it and runs before the upload. A host write while
//! a command buffer committed before it, and not yet completed, writes the texture's bytes or a
//! resource's over them is the program's race, as Metal's `replaceRegion` makes it: the upload
//! may run ahead of that command buffer, and the texture's next write may move it.
//!
//! A texture placed over another's bytes is unmoved ([`Placement::unmoved`]): no upload moves its
//! image out of the undefined layout it is made in, as a move may write the image's memory (a
//! compression state's initialization), which the other's earlier reads may still need. Its
//! first use in the command stream moves it instead, read or write, as a write of a stale one
//! does: a read is checked as a write is, below. A host read of it (`Texture::get_bytes`) moves
//! it in the read's upload, ahead of its copy, as a host write's does ([`host_read`]).
//! A `useHeap:` is a read of each unmoved texture of the heap ([`unmoved`]), as a kernel or a draw
//! may then reach it through an address with no declaration, but for one whose bytes a link was
//! written over since it was placed: they are the other's, and a read of the texture there finds
//! what Metal leaves undefined. Each heap lists its unmoved textures,
//! and each leaves the list as it moves or is released, so a `useHeap:` of a heap with none looks
//! at no texture, and one on a device with none locks nothing.
//!
//! Inside a command buffer, encode order is the order its commands run in: [`Marks`] keeps what
//! the command buffer did to the placements it touched, and a write of one that a link was
//! written over since moves it in place. An event wait ends the marks, as another queue's command
//! buffer or a host write may run before it is over: the commands behind it start with none, as
//! a command buffer's first do. A write of one that nothing in the command buffer wrote
//! since, nor any of its links, depends on the placement as the segment starts: a check at the
//! head of its segment ([`Aliased`]), which the submit thread resolves as it stages the segment,
//! in the order the device's one queue runs segments, a move it finds owed going in a command
//! buffer of its own ahead of the segment's, in its submit info ([`stage`]). The first use in the
//! command buffer of a texture unmoved as it is encoded, a read among them, is such a check too,
//! which finds a move owed where the texture is still unmoved as the segment is staged. A segment
//! that used one of the placement's links before the use ends first, so the move never goes ahead
//! of that use. A check inside a rendering can end a segment too: the rendering resumes in
//! the new segment after the move. Each heap placement keeps the number of the last commands that used it
//! ([`Placement::used_by`]), linked or not, so a use made before the link is found too. Commands
//! keep them only while a placement of the device takes part (`crate::hazard::HeapIds::look`), so a
//! program none of whose heap resources meet pays one test a command. A segment with a command from
//! before that, or from between two such times, has uses nothing kept: any link may have been used
//! in it, and a check ends it. Then the segment's writes apply, in their order.
//!
//! A texture over a heap's buffer is its buffer's placement, in place or in an image of its own
//! that copies fill (`crate::over`), whose bytes its writes change as they are recorded, or as the
//! copy back is. That copy goes ahead of the move of a texture that takes the bytes
//! ([`Overs::taken`](crate::over::Overs::taken)): behind it, it would write over what the texture
//! holds from then on.
//!
//! A `use_resource` names what a function may reach through a handle or an address, and says of none
//! that a command reached it: Metal's words are "may be accessed". So an access declared reads a
//! placement as a `useHeap:` does, and writes it only where a function of the command may write
//! what is declared so, a texture through a handle or a buffer through an address, and nothing else
//! declared written, or named and written by the command, lies over the same bytes ([`Touch`]). Where
//! two placements over the same bytes are declared written, as an encoder that declares every member
//! of a residency set declares them, no declaration says which of them holds what the program wrote.
//! Each counts as a read of its heap then ([`Use::Beside`]): a move of either would leave undefined
//! what the program wrote through the other, or through the same one a command before. What that
//! leaves is a program that turns from one of the two to the other through handles or addresses
//! alone: Vulkan asks for a move from undefined there, and none is made, as nothing tells the turn.
//! The barrier between the two is then one of every write of memory, as a move's is ([`turns`]).
//!
//! A buffer's write over a texture's moves nothing, but the barrier before it must reach every
//! write of memory and not a shader's alone: [`takes_over`] finds such a write by the numbers the
//! placements keep, one number for the commands between two barriers that do.
//!
//! A segment whose submission the submit thread withdraws, its calls having failed for want of
//! memory (`CommandBufferError::OutOfMemory`), never runs, though its writes applied as it was
//! staged: the moves its commands record in place go instead in a command buffer of the
//! runtime's at its place in the submission (`crate::submit`), so every texture the staging marks
//! moved is in its home layout. The bytes of each are then undefined.

use crate::command::DeviceLoss;
use crate::counters::Metric;
use crate::device::{lock, Core};
use crate::hazard::{Access, HeapId};
use crate::kept::AddressHasher;
use crate::memory::BlockId;
use crate::over::Span;
use crate::pass::layout_barrier;
use crate::record::{end_own, memory_barrier, staged, Reach, Recorder};
use crate::texture::{whole, Image};
use ash::vk;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, DefaultHasher};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

/// One image of a heap texture, which its move from undefined names: the image, the home layout
/// it moves to and every aspect of its format, each the image's own.
#[derive(Clone, Copy)]
pub(crate) struct Homed {
    pub(crate) image: vk::Image,
    pub(crate) home: vk::ImageLayout,
    pub(crate) aspects: vk::ImageAspectFlags,
}

impl Homed {
    /// The move of the whole image from undefined to its home layout, after every earlier
    /// command's writes and before every later command's reads and writes.
    fn barrier(self) -> vk::ImageMemoryBarrier2<'static> {
        let undefined = vk::ImageLayout::UNDEFINED;
        layout_barrier(self.image, whole(self.aspects), undefined, self.home)
    }
}

/// A heap texture's images, which its move from undefined names: its own, and its second plane
/// (`metal::format::second_plane`), which lies in the texture's heap range past it, where it has
/// one. Each moves to its own home layout and names its own aspects: the plane's home is its own
/// plan's (`crate::texture`'s `Plan::second_plane`), which may differ from the image's: the
/// attachment feedback layout under `Plan::plane_loop`, where the image's is another, and on a
/// device without the loop the attachment layout of a render target that shaders do not read,
/// whose image is at home in the general layout where it takes the input attachment usage.
#[derive(Clone, Copy)]
pub(crate) struct Moved {
    pub(crate) own: Homed,
    pub(crate) plane: Option<Homed>,
}

impl Moved {
    /// The moves of each of its images ([`Homed::barrier`]).
    fn barriers(self) -> impl Iterator<Item = vk::ImageMemoryBarrier2<'static>> {
        std::iter::once(self.own)
            .chain(self.plane)
            .map(Homed::barrier)
    }
}

/// What a placement shares with the placements its bytes meet, which reach it through their links.
#[derive(Default)]
struct Shared {
    /// As the submit thread has staged the segments: a link was written since its own last write,
    /// or it was placed over another's bytes and is not yet written. A texture's alone is read.
    stale: AtomicBool,
    /// As the submit thread has staged the segments: a link was written since it was placed. Read
    /// only of a texture still unmoved.
    over: AtomicBool,
    /// The last segment whose commands used it, by [`HeapIds::number`], the highest
    /// where several command buffers use it; 0 before the first.
    ///
    /// [`HeapIds::number`]: crate::hazard::HeapIds::number
    used: AtomicU64,
    /// Of a texture: the last such number whose commands may have written it, kept as `used` is.
    written: AtomicU64,
}

/// A link to a placement whose bytes meet another's: the placement, held weakly, and what it
/// shares.
struct Link {
    place: Weak<Placement>,
    shared: Arc<Shared>,
}

/// A placement's links: to textures, which its writes make stale, and a texture's to buffers,
/// which only its checks look at (a read of one before its move). By the linked placement's
/// address, so one released among many over the same bytes looks once at each of them, and not at
/// all their links. A link holds its placement's memory, so the address names no other meanwhile.
#[derive(Default)]
struct Links {
    textures: ByAddress<Link>,
    buffers: ByAddress<Link>,
}

impl Links {
    fn push(&mut self, link: Link, texture: bool) {
        let key = link.place.as_ptr() as usize;
        match texture {
            true => self.textures.insert(key, link),
            false => self.buffers.insert(key, link),
        };
    }

    fn all(&self) -> impl Iterator<Item = &Link> {
        self.textures.values().chain(self.buffers.values())
    }

    /// Drops the link to the placement at `key`, a texture where `texture`.
    fn drop_to(&mut self, key: usize, texture: bool) {
        match texture {
            true => self.textures.remove(&key),
            false => self.buffers.remove(&key),
        };
    }

    /// Whether one is to the placement of address `key`.
    fn meets(&self, key: usize) -> bool {
        self.textures.contains_key(&key) || self.buffers.contains_key(&key)
    }

    /// Whether its placement takes part: it has a link, which a buffer has only to a texture.
    fn take_part(&self) -> bool {
        !self.textures.is_empty() || !self.buffers.is_empty()
    }
}

/// A placement in its heap's [`Places`]: its first and past-last byte in the heap's block, and
/// itself held weakly.
struct Entry {
    start: u64,
    end: u64,
    place: Weak<Placement>,
}

/// By a placement's address ([`Placement::key`]). Its hasher takes no seed.
type ByAddress<T> = HashMap<usize, T, BuildHasherDefault<DefaultHasher>>;

/// A heap's live placements, its textures' apart from its buffers', by address: a placement
/// removes its own as it is released, so the heap holds its live placements alone.
#[derive(Default)]
pub(crate) struct Places {
    textures: ByAddress<Entry>,
    buffers: ByAddress<Entry>,
    /// Its unmoved textures ([`Placement::unmoved`]), held weakly: each leaves as it moves or is
    /// released, so the list holds at most the heap's live textures, and none once each moved.
    unmoved: Vec<Weak<Placement>>,
    /// For the device tests: the entries the heap's last placement looked at.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    examined: usize,
}

impl Places {
    fn of(&mut self, texture: bool) -> &mut ByAddress<Entry> {
        match texture {
            true => &mut self.textures,
            false => &mut self.buffers,
        }
    }
}

/// A resource's bytes in its heap: a heap texture's or a heap buffer's.
pub(crate) struct Placement {
    heap: Arc<HeapId>,
    /// A texture's image; `None` for a buffer.
    moved: Option<Moved>,
    /// Of a texture, the owner of `moved`'s images, held weakly: set as it is made, after the
    /// placement is ([`imaged`](Self::imaged)).
    image: OnceLock<Weak<Image>>,
    /// The placements of its heap whose bytes meet its, a buffer's textures alone, changed under
    /// its heap's lock.
    links: Mutex<Links>,
    /// It takes part: it has a link ([`Links::take_part`]), or it is a stale texture
    /// ([`Placement::owes_move`]). The one test a placement that does not pays, read without the
    /// lock, and changed under its links' lock.
    linked: AtomicBool,
    shared: Arc<Shared>,
    /// A texture placed over another's bytes whose image has not yet moved from the undefined
    /// layout it is made in, as the submit thread has staged the segments (or as a host read or
    /// write recorded its upload): its first use moves it. Clear for every other placement, and
    /// never set again once clear. An unmoved texture is stale.
    unmoved: AtomicBool,
    /// Its bytes `[start, end)` in its heap's block, out to whole [`GRAIN`]s.
    bytes: [u64; 2],
}

/// The bytes a placement's range is taken out to at both ends for the hazard sets
/// ([`Placement::bytes`]): the alignment heap buffers are placed at, so an access of a whole
/// word at a resource's end stays in its own grains.
const GRAIN: u64 = 256;

impl Placement {
    /// A resource placed at bytes `[start, end)` of `heap`'s block, an image where `moved`,
    /// linked with the placements of the heap whose bytes meet those, a buffer with textures
    /// alone. A texture with links is stale and unmoved from the start: its bytes may hold
    /// another's writes, which that one's reads may still need.
    pub(crate) fn new(
        heap: &Arc<HeapId>,
        start: u64,
        end: u64,
        moved: Option<Moved>,
    ) -> Arc<Placement> {
        let place = Arc::new(Placement {
            heap: Arc::clone(heap),
            moved,
            image: OnceLock::new(),
            links: Mutex::new(Links::default()),
            linked: AtomicBool::new(false),
            shared: Arc::default(),
            unmoved: AtomicBool::new(false),
            bytes: [
                start / GRAIN * GRAIN,
                end.div_ceil(GRAIN).saturating_mul(GRAIN),
            ],
        });
        let texture = moved.is_some();
        let mut places = lock(heap.places());
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            places.examined =
                places.textures.len() + if texture { places.buffers.len() } else { 0 };
        }
        let buffers = texture.then_some(places.buffers.values());
        // Held until the heap's lock is let go: the last handle of one dropped here would take it.
        let met: Vec<Arc<Placement>> = (places.textures.values())
            .chain(buffers.into_iter().flatten())
            .filter(|other| other.start < end && start < other.end)
            .filter_map(|other| other.place.upgrade())
            .collect();
        let mut links = Links::default();
        for other in &met {
            let mut theirs = lock(&other.links);
            let link = Link {
                place: Arc::downgrade(&place),
                shared: Arc::clone(&place.shared),
            };
            theirs.push(link, texture);
            if !other.linked.swap(true, Relaxed) {
                heap.linked(true);
            }
            let link = Link {
                place: Arc::downgrade(other),
                shared: Arc::clone(&other.shared),
            };
            links.push(link, other.moved.is_some());
        }
        if !met.is_empty() {
            place.shared.stale.store(texture, Relaxed);
            place.linked.store(true, Relaxed);
            heap.linked(true);
            *lock(&place.links) = links;
            if texture {
                place.unmoved.store(true, Relaxed);
                places.unmoved.push(Arc::downgrade(&place));
                heap.unmoved(true);
            }
        }
        let entry = Entry {
            start,
            end,
            place: Arc::downgrade(&place),
        };
        places.of(texture).insert(place.key(), entry);
        drop(places);
        drop(met);
        place
    }

    /// The texture placed here is made, its image `image`.
    pub(crate) fn imaged(&self, image: &Arc<Image>) {
        // Set once: a placement is of one texture.
        let _ = self.image.set(Arc::downgrade(image));
    }

    /// Its bytes `[start, end)` in its heap's block, out to whole [`GRAIN`]s: two resources of the
    /// heap whose bytes do not meet conflict nowhere in the hazard sets
    /// ([`Hazards::meets`](crate::hazard::Hazards::meets)).
    pub(crate) fn bytes(&self) -> [u64; 2] {
        self.bytes
    }

    /// Of a texture, the memory it lies in, as the copies over buffers track it (`crate::over`):
    /// [`bytes`](Self::bytes) of its heap's block. `None` of a buffer.
    pub(crate) fn texture_span(&self) -> Option<Span> {
        let block = self.moved.and_then(|_| self.heap.block())?;
        let [start, end] = self.bytes;
        Some(Span { block, start, end })
    }

    /// Whether it takes part: a texture whose bytes another placement of its heap meets, or
    /// whose next write owes a move ([`owes_move`](Self::owes_move)), or a buffer whose bytes a
    /// texture's meet.
    pub(crate) fn linked(&self) -> bool {
        self.linked.load(Relaxed)
    }

    /// A texture that is stale, as the submit thread has staged the segments: its next write
    /// moves it, whether or not a link is left.
    pub(crate) fn owes_move(&self) -> bool {
        self.moved.is_some() && self.shared.stale.load(Relaxed)
    }

    /// A texture placed over another's bytes whose image has not yet moved from the undefined
    /// layout it is made in: its first use moves it, and no upload does.
    pub(crate) fn unmoved(&self) -> bool {
        self.unmoved.load(Relaxed)
    }

    /// A command numbered `number` uses it, writing it where `writes` ([`Shared::used`],
    /// [`Shared::written`]): a load or two where a command of the number did so before. True where
    /// it writes a texture.
    #[inline]
    pub(crate) fn used_by(&self, number: u64, writes: bool) -> bool {
        let keep = |last: &AtomicU64| {
            if last.load(Relaxed) < number {
                last.fetch_max(number, Relaxed);
            }
        };
        keep(&self.shared.used);
        let texture = writes && self.moved.is_some();
        if texture {
            keep(&self.shared.written);
        }
        texture
    }

    /// Whether one of the placements at the addresses `keys` lies over its bytes.
    pub(crate) fn beside(&self, keys: &HashSet<usize, BuildHasherDefault<AddressHasher>>) -> bool {
        (lock(&self.links).all()).any(|link| keys.contains(&(link.place.as_ptr() as usize)))
    }

    /// For an unoptimised build's checks: whether it takes no part, or began to since the device
    /// counted `joins` such times (`HeapIds::joins`), which another thread may do at any time. The
    /// flag is raised and counted under the links' lock.
    #[cfg(debug_assertions)]
    pub(crate) fn apart(&self, joins: u64) -> bool {
        let _links = lock(&self.links);
        !self.linked() || self.heap.joins() != joins
    }

    /// For an unoptimised build's checks: whether it keeps a use by a command of the segment that
    /// began with number `segment`, and, a texture written where `writes`, a write by one of number
    /// `number` or later.
    #[cfg(debug_assertions)]
    pub(crate) fn kept(&self, [segment, number]: [u64; 2], writes: bool) -> bool {
        self.shared.used.load(Relaxed) >= segment
            && (!writes || self.moved.is_none() || self.shared.written.load(Relaxed) >= number)
    }

    pub(crate) fn key(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }

    /// Its image's move from undefined is recorded, in the order the device's one queue runs it:
    /// it is unmoved no more, and leaves its heap's list.
    fn left_undefined(&self) {
        if self.unmoved.swap(false, Relaxed) {
            let me: *const Placement = self;
            (lock(self.heap.places()).unmoved).retain(|place| !std::ptr::eq(place.as_ptr(), me));
            self.heap.unmoved(false);
        }
    }

    /// A texture whose bytes were written by no use the runtime sees, as a consumer that gives a
    /// heap's bytes back writes them (`Texture::import_nothing`): it is stale, as after another
    /// placement's write, so its next write moves it. Under the work lock, with no command buffer
    /// in flight.
    pub(crate) fn overwritten(&self) {
        let _links = lock(&self.links);
        self.shared.stale.store(true, Relaxed);
        if !self.linked.swap(true, Relaxed) {
            self.heap.linked(true);
        }
    }

    /// Its write, in the order the device's one queue runs it, after its move where it owed one:
    /// it is unmoved no more, its staleness clears and its texture links turn stale. A texture
    /// that took part only for the move it owed takes none once written.
    fn written(&self) {
        self.left_undefined();
        self.shared.stale.store(false, Relaxed);
        let links = lock(&self.links);
        for link in links.textures.values() {
            link.shared.stale.store(true, Relaxed);
            link.shared.over.store(true, Relaxed);
        }
        if !links.take_part() && self.linked.swap(false, Relaxed) {
            self.heap.linked(false);
        }
    }
}

impl Drop for Placement {
    fn drop(&mut self) {
        let me: *const Placement = self;
        let texture = self.moved.is_some();
        let unmoved = *self.unmoved.get_mut();
        let met: Vec<Arc<Placement>> = {
            let mut places = lock(self.heap.places());
            places.of(texture).remove(&self.key());
            if unmoved {
                (places.unmoved).retain(|place| !std::ptr::eq(place.as_ptr(), me));
            }
            drop(places);
            let links = self.links.get_mut().unwrap_or_else(PoisonError::into_inner);
            links
                .all()
                .filter_map(|link| link.place.upgrade())
                .collect()
        };
        if *self.linked.get_mut() {
            self.heap.linked(false);
        }
        if unmoved {
            self.heap.unmoved(false);
        }
        for other in &met {
            let mut links = lock(&other.links);
            links.drop_to(self.key(), texture);
            let linked = links.take_part() || other.owes_move();
            if other.linked.swap(linked, Relaxed) && !linked {
                self.heap.linked(false);
            }
        }
    }
}

/// How a command uses a placement, in the order the checks take them: a check of two uses is the
/// later's.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Use {
    /// A `useHeap:` of its heap, which names no texture: a kernel may read it next through an
    /// address, and may not write it.
    Heap,
    /// A command may write it, as a declaration says, and may write another placement over its bytes
    /// instead ([`Touch::Beside`]): it is not marked written, and moves where a `useHeap:` would move
    /// it. The caches are as after a write ([`takes_over`]).
    Beside,
    /// A command that names it reads it.
    Read,
    /// A command that names it may write it.
    Write,
}

impl Use {
    /// Whether it writes nothing.
    pub(crate) fn reads(self) -> bool {
        matches!(self, Use::Heap | Use::Read)
    }
}

/// How a command reaches a resource, before it is known what else it reaches.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Touch {
    /// By name: a slot, an attachment, a copy's source or destination.
    Named(Access),
    /// By a `use_resource` alone: the access its functions may make of it so.
    Declared(Access),
    /// As `Declared`, a write, with another resource over its bytes declared written too.
    Beside,
}

impl From<Access> for Touch {
    fn from(access: Access) -> Touch {
        Touch::Named(access)
    }
}

impl Touch {
    /// Whether the command may write the resource.
    pub(crate) fn writes(self) -> bool {
        match self {
            Touch::Named(access) | Touch::Declared(access) => access.writes(),
            Touch::Beside => true,
        }
    }

    fn how(self) -> Use {
        match self {
            Touch::Named(access) | Touch::Declared(access) if access.writes() => Use::Write,
            Touch::Named(_) => Use::Read,
            Touch::Declared(_) => Use::Heap,
            Touch::Beside => Use::Beside,
        }
    }
}

/// Of the uses `uses` of resources, the ones of placements that take part: the uses a command's
/// marks and moves look at. Empty, and nothing allocated, where none does. Each heap placement
/// among them, one that takes no part included, keeps `number`, the command's
/// (`crate::command::Building::number`): a placement over its bytes later finds the use there.
/// `wrote` becomes true where one of them is a texture the command writes. What a declaration alone
/// says is written gives way to what the command names and writes over the same bytes
/// ([`Use::Beside`]).
#[inline(always)]
pub(crate) fn uses<'a, T: Into<Touch>>(
    uses: impl Iterator<Item = (Option<&'a Arc<Placement>>, T)>,
    number: u64,
    wrote: &mut bool,
) -> Vec<(&'a Arc<Placement>, Use)> {
    let mut found = Vec::new();
    // Whether the command names and writes one, and the writes of `found` that declarations alone
    // give, which lie together.
    let (mut named, mut alone) = (false, 0..0);
    // The iterator's own loop: stepped from outside, a chain asks at each step which part it is in.
    uses.for_each(|(place, touch)| {
        let (Some(place), touch) = (place, touch.into()) else {
            return;
        };
        let writes = touch.writes();
        *wrote |= place.used_by(number, writes);
        // A later alias still needs the read's number. Only a texture awaiting its first
        // move needs a mark for the read itself (Marks::checks).
        if !place.linked() || (!writes && !place.unmoved()) {
            return;
        }
        let how = touch.how();
        if how == Use::Write {
            match touch {
                Touch::Declared(_) if alone.is_empty() => alone = found.len()..found.len() + 1,
                Touch::Declared(_) => alone.end = found.len() + 1,
                _ => named = true,
            }
        }
        found.push((place, how));
    });
    if named && !alone.is_empty() {
        give_way(&mut found, alone);
    }
    found
}

/// Of a command's uses `uses`, the writes declarations alone give, those at `alone`, where the
/// command names and writes a placement over the same bytes: the bytes are that one's, and the
/// declared one is [`Use::Beside`].
#[cold]
fn give_way(uses: &mut [(&Arc<Placement>, Use)], alone: Range<usize>) {
    for at in (0..uses.len()).filter(|at| !alone.contains(at)) {
        let (place, how) = uses[at];
        if how != Use::Write {
            continue;
        }
        let links = lock(&place.links);
        for (other, how) in &mut uses[alone.clone()] {
            if *how == Use::Write && links.meets(other.key()) {
                *how = Use::Beside;
            }
        }
    }
}

/// Whether a command whose uses of linked placements are `uses` may write a heap buffer over bytes that
/// a texture's shader writes may still lie in the device's caches for: one of the buffer's linked
/// textures was written by a command of number `since` or later, with no barrier since that is
/// known to reach every write of memory. `None` where the commands before kept no number: any
/// linked texture may have been.
///
/// Vulkan asks no more of the barrier between the two writes than a shader's writes made
/// available. ANV (Mesa 26.2.6) answers that on Gen12 with a flush that leaves a compressed
/// image's lines in the caches beside the buffer's own over the same bytes, and the image's may be
/// written back last. A barrier whose first access is `MEMORY_WRITE` writes them back first, so the
/// one this command owes anyway takes that access ([`Reach::Commands`]). A texture over a texture's
/// bytes needs no such rule where it moves: its move from undefined is in a barrier of that reach
/// already. Where it does not, [`turns`] has one.
pub(crate) fn takes_over(uses: &[(&Arc<Placement>, Use)], since: Option<u64>) -> bool {
    let written =
        |link: &Link| since.is_none_or(|since| link.shared.written.load(Relaxed) >= since);
    (uses.iter())
        .filter(|(place, how)| matches!(how, Use::Beside | Use::Write) && place.moved.is_none())
        .any(|(place, _)| lock(&place.links).textures.values().any(written))
}

/// Whether a command whose uses of linked placements are `uses` may write either of two textures over
/// the same bytes through a handle, for all its declarations say ([`Use::Beside`]). Neither moves,
/// so no move's barrier stands between two such writes, and the one the commands owe takes its
/// place, the command's own and the first one after it: it names every write of memory
/// ([`Unordered::turn`](crate::unordered::Unordered::turn)), for what [`takes_over`] says of the
/// caches. It orders the two writes. The move Vulkan asks for where the program
/// turned from one texture to the other is still not made.
pub(crate) fn turns(uses: &[(&Arc<Placement>, Use)]) -> bool {
    (uses.iter()).any(|(place, how)| *how == Use::Beside && place.moved.is_some())
}

/// What a placement's state is in a command buffer, as its commands so far leave it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Neither it nor a link was written in the command buffer.
    Untouched,
    /// Written, and no link written since.
    Fresh,
    /// A link written since its last write in the command buffer, or with none.
    Stale,
}

/// A placement's mark in a command buffer.
struct Mark {
    /// Held so its address names no other placement while the mark lives.
    _place: Weak<Placement>,
    state: State,
    /// The latest of the ways the command buffer used it: its first use by name, which moves it
    /// where it is unmoved, is behind from [`Use::Read`] on.
    used: Option<Use>,
}

/// What a command buffer's commands did to the linked placements they touched, by placement's
/// address. Its hasher takes no seed, so a command buffer that touches none makes nothing.
#[derive(Default)]
pub(crate) struct Marks {
    marks: ByAddress<Mark>,
}

impl Marks {
    fn mark(&mut self, key: usize, place: impl FnOnce() -> Weak<Placement>) -> &mut Mark {
        self.marks.entry(key).or_insert_with(|| Mark {
            _place: place(),
            state: State::Untouched,
            used: None,
        })
    }

    fn state(&self, place: &Placement) -> State {
        self.marks
            .get(&place.key())
            .map_or(State::Untouched, |mark| mark.state)
    }

    /// Whether the use `how` of texture `place` adds a check at the head of its segment: a write
    /// of one that nothing in the command buffer wrote, nor any of its links; a read of one
    /// unmoved as it is encoded that no command of the command buffer named before; or the first
    /// declaration of the heap of one unmoved that no link was written over in the command buffer.
    pub(crate) fn checks(&self, place: &Placement, how: Use) -> bool {
        let used = || self.marks.get(&place.key()).and_then(|mark| mark.used);
        match how {
            Use::Write => self.state(place) == State::Untouched,
            Use::Read => place.unmoved() && used() < Some(Use::Read),
            Use::Heap | Use::Beside => {
                place.unmoved() && used().is_none() && self.state(place) != State::Stale
            }
        }
    }

    /// For a command whose uses of linked placements are `uses`: whether a check it adds must go
    /// at the head of a segment of its own, a link of the placement checked having been used in
    /// this one, whose number is `segment`. `None` for a segment with commands that kept no number,
    /// no placement of the device having taken part then: any link may have been used in it.
    pub(crate) fn splits(&self, uses: &[(&Arc<Placement>, Use)], segment: Option<u64>) -> bool {
        let used_here =
            |link: &Link| segment.is_none_or(|segment| link.shared.used.load(Relaxed) >= segment);
        (uses.iter())
            .filter(|(place, how)| place.moved.is_some() && self.checks(place, *how))
            .any(|(place, _)| lock(&place.links).all().any(used_here))
    }

    /// The command's uses `uses` in the segment whose part is `part`: the checks it adds there and
    /// its writes, its marks, and the moves it records in place before it, a texture's once.
    pub(crate) fn used(
        &mut self,
        uses: &[(&Arc<Placement>, Use)],
        part: &mut Aliased,
    ) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        let mut moves: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
        for (place, how) in uses {
            let Some(moved) = place.moved else {
                continue;
            };
            if *how == Use::Write && self.state(place) == State::Stale {
                if !moves.iter().any(|m| m.image == moved.own.image) {
                    moves.extend(moved.barriers());
                }
            } else if self.checks(place, *how) {
                part.check(place, *how);
            }
        }
        for (place, how) in uses {
            if *how == Use::Write && self.state(place) != State::Fresh {
                self.mark(place.key(), || Arc::downgrade(place)).state = State::Fresh;
                let links = lock(&place.links);
                for link in links.textures.values() {
                    let key = link.place.as_ptr() as usize;
                    self.mark(key, || link.place.clone()).state = State::Stale;
                }
                // A buffer moves nothing, but its next write is one after this texture's.
                for link in links.buffers.values() {
                    if let Some(mark) = self.marks.get_mut(&(link.place.as_ptr() as usize)) {
                        mark.state = State::Stale;
                    }
                }
                drop(links);
                part.writes.push(Arc::clone(place));
            }
            let mark = self.mark(place.key(), || Arc::downgrade(place));
            mark.used = mark.used.max(Some(*how));
        }
        part.moves.extend_from_slice(&moves);
        moves
    }
}

/// A segment's part: the checks at its head, each with the use that added it, its writes of linked
/// placements, in order, and the moves its commands record in place ([`Marks::used`]), which the runtime records in its stead where the
/// segment never runs (`crate::submit`'s withdrawal, `CommandBufferError::OutOfMemory`): its
/// writes applied as it was staged.
#[derive(Default)]
pub(crate) struct Aliased {
    checks: Vec<(Arc<Placement>, Use)>,
    writes: Vec<Arc<Placement>>,
    pub(crate) moves: Vec<vk::ImageMemoryBarrier2<'static>>,
}

impl Aliased {
    /// A check of `place` at the segment's head for the use `how`: one for each placement, the
    /// latest of its uses'.
    fn check(&mut self, place: &Arc<Placement>, how: Use) {
        match self.checks.iter_mut().find(|(p, _)| Arc::ptr_eq(p, place)) {
            Some((_, by)) => *by = how.max(*by),
            None => self.checks.push((Arc::clone(place), how)),
        }
    }
}

impl Placement {
    /// For the device tests: whether it keeps a use by a command numbered `number` or later.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn used_since(&self, number: u64) -> bool {
        self.shared.used.load(Relaxed) >= number
    }

    /// For the device tests: its links.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn links(&self) -> usize {
        lock(&self.links).all().count()
    }

    /// For the device tests: the entries its heap's last placement looked at.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn examined(&self) -> usize {
        lock(self.heap.places()).examined
    }

    /// For the device tests: a texture's image, held weakly.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn image(&self) -> Weak<Image> {
        self.image.get().cloned().unwrap_or_default()
    }

    /// For the device tests: each image a texture's move from undefined names, with the layout
    /// it moves that image to and the aspects it names; empty for a buffer.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn moves(&self) -> Vec<(vk::Image, vk::ImageLayout, vk::ImageAspectFlags)> {
        (self.moved.into_iter())
            .flat_map(Moved::barriers)
            .map(|b| (b.image, b.new_layout, b.subresource_range.aspect_mask))
            .collect()
    }
}

impl Marks {
    /// For the device tests: the placements marked.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn count(&self) -> usize {
        self.marks.len()
    }
}

impl Aliased {
    /// For the device tests: its checks.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn checks(&self) -> usize {
        self.checks.len()
    }
}

/// Whether a check of texture `place` for the use `how` finds a move owed, as the submit thread has
/// staged the segments: a write's where it is stale; a read's where it is unmoved; a heap
/// declaration's where it is unmoved and nothing wrote over its bytes since it was placed. Of one
/// written over since, those bytes are the other's, live until a command writes the texture, and
/// a read of it through the heap finds what Metal leaves undefined.
fn owed(place: &Placement, how: Use) -> bool {
    match how {
        Use::Write => place.shared.stale.load(Relaxed),
        Use::Read => place.unmoved(),
        Use::Heap | Use::Beside => place.unmoved() && !place.shared.over.load(Relaxed),
    }
}

/// As the submit thread stages a segment whose part is `part`: the moves its checks find owed
/// ([`owed`]), recorded into a command buffer of `recorder` that goes ahead of the segment's, each counted (`Metrics::heap_moves`);
/// then its writes, applied in order. `None` where nothing is owed. It records under the work lock
/// (`WorkState::step`), which the free of idle memory ahead of a retry takes
/// (`crate::memory::free_ahead_of_retry`), so a call of the recording that fails for want of memory
/// is not made again ([`retried`](crate::record::retried)): it is a loss, as any other failed call.
///
/// Err: the Vulkan call that failed, which loses the device.
pub(crate) fn stage(
    core: &Core,
    recorder: &mut Option<Recorder>,
    part: &Aliased,
) -> Result<Option<vk::CommandBuffer>, DeviceLoss> {
    let owed: Vec<&Arc<Placement>> = (part.checks.iter())
        .filter(|(place, how)| owed(place, *how))
        .map(|(place, _)| place)
        .collect();
    let moves: Vec<vk::ImageMemoryBarrier2<'static>> = (owed.iter())
        .filter_map(|place| place.moved)
        .flat_map(Moved::barriers)
        .collect();
    for place in owed {
        place.left_undefined();
    }
    for place in &part.writes {
        place.written();
    }
    if moves.is_empty() {
        return Ok(None);
    }
    let command = staged(core, recorder)?;
    // SAFETY: the command buffer is recording outside a rendering, and only the submit thread has
    // it; the command buffer it leads keeps, until it retires, each texture its commands name and
    // the image of each a `useHeap:` found (`Building::reads_unmoved`).
    unsafe {
        record(
            &core.device,
            command,
            &moves,
            Metric::OtherBarriers,
            &mut |m| core.counters.count(m),
        )
    };
    end_own(core, command).map_err(DeviceLoss::of("vkEndCommandBuffer"))?;
    Ok(Some(command))
}

/// A host write of the heap texture placed as `place` (`Texture::replace_region`), recorded into
/// `command`, its upload's, under the work lock, ahead of the write's copy: where the texture is
/// stale, as the submit thread has staged the segments, its move from undefined, as [`record`]
/// records it, counted (`Metrics::heap_moves`); then its write ([`Placement::written`]). Nothing
/// where it takes no part.
///
/// # Safety
///
/// `command` is recording outside a rendering, under the work lock, and its upload keeps the
/// texture until it retires.
pub(crate) unsafe fn host_write(core: &Core, command: vk::CommandBuffer, place: &Placement) {
    if !place.linked() {
        return;
    }
    if let Some(moved) = place.moved.filter(|_| place.owes_move()) {
        // SAFETY: the caller's contract.
        unsafe { host_move(core, command, moved) };
    }
    place.written();
}

/// A host read of the heap texture placed as `place` (`Texture::get_bytes`), recorded into
/// `command`, its upload's, under the work lock, ahead of the read's copy: where it is unmoved,
/// its move from undefined, as [`record`] records it, counted (`Metrics::heap_moves`). The read is
/// its first use; the call submits the upload at once, so the move goes ahead of every command
/// buffer committed after the call, as a host write's does ([`host_write`]). Nothing where it owes
/// no move.
///
/// # Safety
///
/// As [`host_write`].
pub(crate) unsafe fn host_read(core: &Core, command: vk::CommandBuffer, place: &Placement) {
    let Some(moved) = place.moved.filter(|_| place.unmoved()) else {
        return;
    };
    // SAFETY: the caller's contract.
    unsafe { host_move(core, command, moved) };
    place.left_undefined();
}

/// Records `moved`'s move from undefined into `command`, an upload's, as [`record`] records it.
///
/// # Safety
///
/// As [`host_write`].
unsafe fn host_move(core: &Core, command: vk::CommandBuffer, moved: Moved) {
    let moves: Vec<_> = moved.barriers().collect();
    let count = &mut |m| core.counters.count(m);
    // SAFETY: the caller's contract.
    unsafe { record(&core.device, command, &moves, Metric::UploadBarriers, count) };
}

/// The unmoved textures of the heaps in `block` (a `useHeap:`'s), each of which a command may read
/// next through the heap with no declaration, each with its image: a placement outlives its
/// texture's image, and a move may name only one that lives. Nothing, with no lock taken, where
/// the device has none.
pub(crate) fn unmoved(core: &Core, block: BlockId) -> Vec<(Arc<Placement>, Arc<Image>)> {
    if !core.heap_ids.any_unmoved() {
        return Vec::new();
    }
    let mut unmoved = Vec::new();
    for heap in core.heap_ids.heaps_in(block) {
        let places = lock(heap.places());
        unmoved.extend(places.unmoved.iter().filter_map(Weak::upgrade));
    }
    // Past the heaps' locks, which the last handle of a placement dropped here takes.
    (unmoved.into_iter())
        .filter_map(|place| {
            let image = place.image.get()?.upgrade()?;
            Some((place, image))
        })
        .collect()
}

/// Records `moves`, heap textures' moves from undefined ([`Marks::used`]), into `command`, in one
/// barrier that orders every earlier command before them and every later one after, counted in
/// `cause`, one of the barrier causes, and each move counted (`Metrics::heap_moves`).
///
/// # Safety
///
/// `command` is recording outside a rendering, and keeps each texture until it retires.
pub(crate) unsafe fn record(
    device: &ash::Device,
    command: vk::CommandBuffer,
    moves: &[vk::ImageMemoryBarrier2<'_>],
    cause: Metric,
    count: &mut impl FnMut(Metric),
) {
    let earlier = [memory_barrier(Reach::Commands)];
    let dependency = vk::DependencyInfo::default()
        .memory_barriers(&earlier)
        .image_memory_barriers(moves);
    // SAFETY: the caller's contract; a move from undefined names no layout the image must be in.
    unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
    count(cause);
    for _ in moves {
        count(Metric::HeapMoves);
    }
}

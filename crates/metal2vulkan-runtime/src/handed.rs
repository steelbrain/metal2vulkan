//! Memory another API shares with rt, which every `vkQueueSubmit2` part that uses it hands over
//! (`crate::submit::parts`): a Direct3D 11 plane's image (`Device::import_d3d11_surface`, on
//! Windows), an exported surface's plane in place and its buffer
//! ([`Device::new_exported_surface`](crate::Device::new_exported_surface)), and an exported block
//! ([`Device::new_exported_block`](crate::Device::new_exported_block)), a copy-form surface's
//! among them. Each part acquires every one it uses from the other API's queue family at its head
//! and releases it to that family at its end, so the other API owns the memory between rt's
//! submissions. Memory rt exported is also released once at its making, after an image's first
//! move within the runtime's queue family ([`moves`]), so that each release and acquire of an
//! image names the general layout, in a command buffer at the head of the submission that takes
//! the make's upload
//! ([`Work::create`](crate::submit::Work::create)): every acquire of it has a release before it
//! (`VUID-vkQueueSubmit2-commandBuffer-03879`). A Direct3D 11 plane is Direct3D 11's from its
//! making, the import's documented case (section 12.10.1, Table 17).
//!
//! An exported surface in place is one memory that its planes' images and its buffer alias
//! ([`Aliases`]): a part that hands one of them over hands over each of them that lives, as
//! Vulkan leaves "the contents of any other resource aliasing the transferred memory" undefined
//! after a release or an acquire (section 7.7.6).
//!
//! An encoder call that binds or uses such a resource notes it for its segment ([`Noted`]), with
//! no count and no lock; the command buffer's commit lists each segment's hand-over from its
//! notes ([`HandedList`]), taking each surface's living resources then, once for the commit
//! ([`Taken`]). A resource that joins the
//! surface's memory before the commit is listed with the others, the part's acquire and release
//! covering that memory, of which every alias is a view; one gone before it is not, and the
//! resource noted stays held by the command buffer, which keeps what holds it.

use crate::device::lock;
use crate::kept::Uncounted;
use crate::memory::Block;
use crate::over::Span;
use crate::submit::Held;
use crate::texture::Image;
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

/// Which of a resource's hand-overs a barrier records.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Hand {
    /// Its making: its release to the other API's queue family, after an image's first move out
    /// of the undefined layout ([`moves`]).
    Make,
    /// Its acquire from the other API's queue family at a part's head.
    Acquire,
    /// Its release to the other API's queue family at a part's end.
    Release,
}

/// One resource in memory another API shares, as a part hands it over.
#[derive(Clone)]
pub(crate) enum Handed {
    /// A plane's image: a Direct3D 11 texture's, or an exported surface's in place.
    Image(Arc<Image>),
    /// An exported block, or an exported surface's buffer, whose one buffer spans it.
    Block(Arc<Block>),
}

/// A resource in memory another API shares that an encoder call of a segment noted for the
/// segment's hand-over (`crate::command`): its image or block, not held. The command buffer keeps
/// what holds it (a texture, a buffer or a block it keeps) until it retires or drops, and its
/// commit lists it in the segment's [`HandedList`], so a note takes no count and no lock.
pub(crate) enum Noted {
    Image(Uncounted<Image>),
    Block(Uncounted<Block>),
}

impl Noted {
    /// Whether it notes `image`.
    pub(crate) fn is_image(&self, image: &Arc<Image>) -> bool {
        matches!(self, Noted::Image(noted) if Arc::ptr_eq(noted, image))
    }

    /// Whether it notes `block`.
    pub(crate) fn is_block(&self, block: &Arc<Block>) -> bool {
        matches!(self, Noted::Block(noted) if Arc::ptr_eq(noted, block))
    }
}

/// A [`Handed`] an upload owes its making's release to, not held: one gone before the upload's
/// submission owes nothing.
pub(crate) enum Owed {
    Image(Weak<Image>),
    Block(Weak<Block>),
}

impl Owed {
    /// Whether the resource still lives.
    pub(crate) fn lives(&self) -> bool {
        match self {
            Owed::Image(image) => image.strong_count() > 0,
            Owed::Block(block) => block.strong_count() > 0,
        }
    }

    /// The resource, where it still lives.
    pub(crate) fn upgrade(&self) -> Option<Handed> {
        match self {
            Owed::Image(image) => image.upgrade().map(Handed::Image),
            Owed::Block(block) => block.upgrade().map(Handed::Block),
        }
    }
}

/// The resources that alias one exported surface's memory in place: its planes' images, from
/// the surface's make, and its buffer, from the buffer's ([`Surface::buffer`](crate::Surface::buffer));
/// in the copy form, its block alone. Each member holds the set; the set holds no member, so one
/// gone is handed over no more.
#[derive(Default)]
pub(crate) struct Aliases {
    members: Mutex<Vec<Owed>>,
    /// The joins so far, raised under `members`' lock: a list that took the set whole at a
    /// version holds every member that had joined by then ([`HandedList`]).
    version: AtomicU64,
    /// The other API's release point the next part that hands the memory over waits for
    /// ([`Surface::wait_for_release`](crate::Surface::wait_for_release)).
    #[cfg(target_os = "linux")]
    pub(crate) release: crate::release::Pending,
    /// Of a surface in place, the memory its planes lie in, as the copies over buffers track it
    /// (`crate::over`): its buffer's block, numbered at the surface's make, whole. `None` for the
    /// copy form and for a surface with no buffer.
    pub(crate) memory: Option<Span>,
    /// For the device tests: the takes of the set whole under its lock ([`living`](Self::living)).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) takes: AtomicU64,
}

impl Aliases {
    /// The set of a surface in place, with no member yet, whose buffer's bytes are `memory`.
    pub(crate) fn within(memory: Option<Span>) -> Aliases {
        Aliases {
            memory,
            ..Aliases::default()
        }
    }

    /// Adds `member`, which lies in the surface's memory, dropping the members gone.
    pub(crate) fn join(&self, member: &Handed) {
        let mut members = lock(&self.members);
        members.retain(Owed::lives);
        members.push(member.owed());
        self.version.fetch_add(1, Relaxed);
    }

    /// The version and living members of the set as one commit took it: from `taken`, where the
    /// commit took it already, else taken now and added there.
    fn taken<'a>(self: &Arc<Self>, taken: &'a mut Taken) -> (u64, &'a [Handed]) {
        let at = match (taken.iter()).position(|(set, ..)| Arc::ptr_eq(set, self)) {
            Some(at) => at,
            None => {
                // Read ahead of the members, so a join between the two is taken again at the
                // next keep past the commit.
                let version = self.version.load(Relaxed);
                taken.push((Arc::clone(self), version, self.living()));
                taken.len() - 1
            }
        };
        let (_, version, members) = &taken[at];
        (*version, members)
    }

    /// The members that live.
    fn living(&self) -> Vec<Handed> {
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.takes.fetch_add(1, Relaxed);
        (lock(&self.members).iter())
            .filter_map(Owed::upgrade)
            .collect()
    }
}

impl Handed {
    /// Whether `self` and `other` are the same resource.
    pub(crate) fn is(&self, other: &Handed) -> bool {
        match (self, other) {
            (Handed::Image(a), Handed::Image(b)) => Arc::ptr_eq(a, b),
            (Handed::Block(a), Handed::Block(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Adds it to `list` where it is not there yet, with each living resource that aliases its
    /// memory ([`Aliases`]) not there yet, as a list keeps it ([`HandedList`]).
    pub(crate) fn keep(&self, list: &mut HandedList) {
        list.keep(self.aliases(), |kept| kept.is(self), || self.clone(), None);
    }

    /// The resources that alias its memory: an exported surface's, in place or, for the copy
    /// form's block, the block alone.
    pub(crate) fn aliases(&self) -> Option<&Arc<Aliases>> {
        match self {
            Handed::Image(image) => image.aliases(),
            Handed::Block(block) => block.aliases.as_ref(),
        }
    }

    /// Not held, for an upload that owes its making's release.
    pub(crate) fn owed(&self) -> Owed {
        match self {
            Handed::Image(image) => Owed::Image(Arc::downgrade(image)),
            Handed::Block(block) => Owed::Block(Arc::downgrade(block)),
        }
    }

    /// Whether it is a Direct3D 11 plane's image (`Metrics::d3d11_plane_submissions`).
    pub(crate) fn d3d11(&self) -> bool {
        matches!(self, Handed::Image(image) if image.d3d11_plane())
    }

    /// It, as a command buffer of the runtime's holds it until it retires.
    pub(crate) fn held(&self) -> Held {
        match self {
            Handed::Image(image) => Held::Texture(Arc::clone(image)),
            Handed::Block(block) => Held::Block(Arc::clone(block)),
        }
    }
}

/// The sets of aliases ([`Aliases`]) one commit's notes reach, each with its version and its
/// living members as the commit took it, once ([`HandedList::keep_noted`]). The commit drops it
/// at its end, so no set is kept from one commit to the next.
pub(crate) type Taken = Vec<(Arc<Aliases>, u64, Vec<Handed>)>;

/// What a segment or a part hands over ([`Handed`]), each resource once, with the version of each
/// set of aliases ([`Aliases`]) at which the list last took it whole: a keep of a listed member of
/// a set whose version has not moved since returns at once, with no lock taken and no member
/// upgraded, as every member that had joined by then is listed; a member that joins moves the
/// version, so the next keep of any member takes it.
#[derive(Clone, Default)]
pub(crate) struct HandedList {
    items: Vec<Handed>,
    sets: Vec<(Arc<Aliases>, u64)>,
}

impl HandedList {
    /// Adds the resource `is` finds, made by `make`, where it is not there yet, and where it has
    /// `aliases`, each of the set's living members not there yet, unless it is there and the
    /// list took the set whole at its version now. With `taken`, the set's version and members
    /// are those its commit took ([`Taken`]).
    fn keep(
        &mut self,
        aliases: Option<&Arc<Aliases>>,
        is: impl Fn(&Handed) -> bool,
        make: impl FnOnce() -> Handed,
        taken: Option<&mut Taken>,
    ) {
        let Some(aliases) = aliases else {
            if !self.items.iter().any(is) {
                self.items.push(make());
            }
            return;
        };
        let at = (self.sets.iter()).position(|(set, _)| Arc::ptr_eq(set, aliases));
        let listed = self.items.iter().any(&is);
        let Some(taken) = taken else {
            // Read ahead of the members, so a join between the two is taken again at the next
            // keep.
            let version = aliases.version.load(Relaxed);
            if listed && at.is_some_and(|at| self.sets[at].1 == version) {
                return;
            }
            if !listed {
                self.items.push(make());
            }
            for member in aliases.living() {
                if !self.items.iter().any(|kept| kept.is(&member)) {
                    self.items.push(member);
                }
            }
            self.took(at, aliases, version);
            return;
        };
        let (version, members) = aliases.taken(taken);
        if listed && at.is_some_and(|at| self.sets[at].1 == version) {
            return;
        }
        if !listed {
            self.items.push(make());
        }
        for member in members {
            if !self.items.iter().any(|kept| kept.is(member)) {
                self.items.push(member.clone());
            }
        }
        self.took(at, aliases, version);
    }

    /// Notes that the list took `aliases` whole at `version`; `at`, where it took it before.
    fn took(&mut self, at: Option<usize>, aliases: &Arc<Aliases>, version: u64) {
        match at {
            Some(at) => self.sets[at].1 = version,
            None => self.sets.push((Arc::clone(aliases), version)),
        }
    }

    /// Adds the resource `noted` notes as [`Handed::keep`] does, cloning it only where it is not
    /// there yet, with the set of aliases its commit took (`taken`).
    pub(crate) fn keep_noted(&mut self, noted: &Noted, taken: &mut Taken) {
        match noted {
            Noted::Image(image) => {
                let is =
                    |kept: &Handed| matches!(kept, Handed::Image(kept) if Arc::ptr_eq(kept, image));
                let make = || Handed::Image(Arc::clone(image));
                self.keep(image.aliases(), is, make, Some(taken));
            }
            Noted::Block(block) => {
                let is =
                    |kept: &Handed| matches!(kept, Handed::Block(kept) if Arc::ptr_eq(kept, block));
                let make = || Handed::Block(Arc::clone(block));
                self.keep(block.aliases.as_ref(), is, make, Some(taken));
            }
        }
    }

    /// The list less what `other` holds, taking no set whole, so a later keep takes each again.
    pub(crate) fn without(&self, other: &[Handed]) -> HandedList {
        let mut items = self.items.clone();
        items.retain(|item| !other.iter().any(|them| them.is(item)));
        HandedList {
            items,
            sets: Vec::new(),
        }
    }
}

impl std::ops::Deref for HandedList {
    type Target = [Handed];

    fn deref(&self) -> &[Handed] {
        &self.items
    }
}

impl<'a> IntoIterator for &'a HandedList {
    type Item = &'a Handed;
    type IntoIter = std::slice::Iter<'a, Handed>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.iter()
    }
}

/// A block's hand-over between the other API's queue family `other` and the runtime's `family`:
/// the whole of its buffer, acquired (`acquire`) and made visible to every later command, or
/// released after every earlier command's writes.
fn block_barrier(
    block: &Block,
    other: u32,
    family: u32,
    acquire: bool,
) -> vk::BufferMemoryBarrier2<'static> {
    let (buffer, _) = block.memory.range(0);
    let barrier = vk::BufferMemoryBarrier2::default()
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE);
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    match acquire {
        true => (barrier.src_queue_family_index(other))
            .dst_queue_family_index(family)
            .dst_stage_mask(all)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE),
        false => (barrier.src_queue_family_index(family))
            .dst_queue_family_index(other)
            .src_stage_mask(all)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE),
    }
}

/// The moves of `handed`'s images that their making still owes, out of the undefined layout they
/// are made in into the general one ([`Image::making_move`]), recorded ahead of the making's
/// releases.
pub(crate) fn moves(handed: &[Handed]) -> Vec<vk::ImageMemoryBarrier2<'static>> {
    (handed.iter())
        .filter_map(|item| match item {
            Handed::Image(image) => image.making_move(),
            Handed::Block(_) => None,
        })
        .collect()
}

/// The barriers of `handed`'s hand-over `hand` to or from the runtime's queue family `family`:
/// its images' and its blocks'. A making is a release, after its images' moves ([`moves`]).
pub(crate) fn barriers(
    handed: &[Handed],
    family: u32,
    hand: Hand,
) -> (
    Vec<vk::ImageMemoryBarrier2<'static>>,
    Vec<vk::BufferMemoryBarrier2<'static>>,
) {
    let mut images = Vec::new();
    let mut buffers = Vec::new();
    for item in handed {
        match item {
            Handed::Image(image) => images.push(image.handed(family, hand == Hand::Acquire)),
            Handed::Block(block) => {
                if let Some(other) = block.memory.handed_family() {
                    let acquire = hand == Hand::Acquire;
                    buffers.push(block_barrier(block, other, family, acquire));
                }
            }
        }
    }
    (images, buffers)
}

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

use crate::device::lock;
use crate::memory::Block;
use crate::submit::Held;
use crate::texture::Image;
use ash::vk;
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
/// the surface's make, and its buffer, from the buffer's ([`Surface::buffer`](crate::Surface::buffer)).
/// Each member holds the set; the set holds no member, so one gone is handed over no more.
#[derive(Default)]
pub(crate) struct Aliases {
    members: Mutex<Vec<Owed>>,
}

impl Aliases {
    /// Adds `member`, which lies in the surface's memory, dropping the members gone.
    pub(crate) fn join(&self, member: &Handed) {
        let mut members = lock(&self.members);
        members.retain(Owed::lives);
        members.push(member.owed());
    }

    /// The members that live.
    fn living(&self) -> Vec<Handed> {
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
    /// memory ([`Aliases`]) not there yet.
    pub(crate) fn keep(&self, list: &mut Vec<Handed>) {
        self.keep_alone(list);
        if let Some(aliases) = self.aliases() {
            for member in aliases.living() {
                member.keep_alone(list);
            }
        }
    }

    /// Adds it alone to `list` where it is not there yet.
    fn keep_alone(&self, list: &mut Vec<Handed>) {
        if !list.iter().any(|kept| kept.is(self)) {
            list.push(self.clone());
        }
    }

    /// The resources that alias its memory: an exported surface's in place.
    fn aliases(&self) -> Option<&Arc<Aliases>> {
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

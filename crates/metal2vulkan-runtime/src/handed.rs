//! Memory another API shares with rt, which every `vkQueueSubmit2` part that uses it hands over
//! (`crate::submit::Part`): a Direct3D 11 plane's image (`Device::import_d3d11_surface`, on
//! Windows), an exported surface's plane in place
//! ([`Device::new_exported_surface`](crate::Device::new_exported_surface)), and an exported block
//! ([`Device::new_exported_block`](crate::Device::new_exported_block)), a copy-form surface's among
//! them, and a block over a dma-buf of a device's own memory (`Device::import_dma_buf`, on Unix),
//! with the images that lie over its bytes in place. Each part acquires every one it uses from the
//! other API's queue family at its head and releases it to that family at its end, so the other API
//! owns the memory between rt's submissions. Memory rt exported is also released once at its
//! making, after an image's first move within the runtime's queue family ([`moves`]), so that each
//! release and acquire of an image names the general layout, in a command buffer at the head of the
//! submission that takes the make's upload ([`Work::create`](crate::submit::Work::create)): every
//! acquire of it has a release before it (`VUID-vkQueueSubmit2-commandBuffer-03879`). A Direct3D 11
//! plane is Direct3D 11's from its making, the import's documented case (section 12.10.1, Table
//! 17), and so is a dma-buf of a device's own memory its exporter's: the first submission that uses
//! it acquires it.
//!
//! An exported surface in place is one memory that its planes' images alias
//! ([`Aliases`]): a part that hands one of them over hands over each of them that lives, as
//! Vulkan leaves "the contents of any other resource aliasing the transferred memory" undefined
//! after a release or an acquire (section 7.7.6).
//!
//! An encoder call that binds or uses such a resource notes it for its segment ([`Noted`]), with
//! no count and no lock; the command buffer's commit lists each segment's hand-over from its
//! notes ([`Noted::keep`]), each surface's living planes with the one noted. A plane gone before
//! the commit is not listed, and the one noted stays held by the command buffer, which keeps what
//! holds it.

use crate::kept::Uncounted;
use crate::memory::Block;
use crate::submit::Held;
use crate::texture::{Image, Texture};
use ash::vk;
use std::sync::{Arc, OnceLock, Weak};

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
    /// An exported block, whose one buffer spans it.
    Block(Arc<Block>),
}

/// A resource in memory another API shares that an encoder call of a segment noted for the
/// segment's hand-over (`crate::command`): its image or block, not held. The command buffer keeps
/// what holds it (a texture, a buffer or a block it keeps) until it retires or drops, and its
/// commit lists it among what the segment hands over, so a note takes no count and no lock.
pub(crate) enum Noted {
    Image(Uncounted<Image>),
    Block(Uncounted<Block>),
}

impl Noted {
    /// Whether it notes what `other` does.
    pub(crate) fn is(&self, other: &Noted) -> bool {
        match (self, other) {
            (Noted::Image(a), Noted::Image(b)) => Arc::ptr_eq(a, b),
            (Noted::Block(a), Noted::Block(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Adds the resource noted to `list` as [`Handed::keep`] does, cloning it only where it is not
    /// there yet.
    pub(crate) fn keep(&self, list: &mut Vec<Handed>) {
        match self {
            Noted::Image(image) => {
                let is =
                    |kept: &Handed| matches!(kept, Handed::Image(kept) if Arc::ptr_eq(kept, image));
                keep(list, is, || Handed::Image(Arc::clone(image)));
            }
            Noted::Block(block) => {
                let is =
                    |kept: &Handed| matches!(kept, Handed::Block(kept) if Arc::ptr_eq(kept, block));
                keep(list, is, || Handed::Block(Arc::clone(block)));
            }
        }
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

/// The planes' images of an exported surface in place, which alias its memory: set once, as the
/// surface's make has its textures. Each holds the set; the set holds none, so one gone is handed
/// over no more.
#[derive(Default)]
pub(crate) struct Aliases(OnceLock<Vec<Weak<Image>>>);

impl Aliases {
    /// The set is the images of `planes`, a surface's in place.
    pub(crate) fn are(&self, planes: &[Texture]) {
        let images = planes.iter().map(Texture::held_image);
        // The one call for the set, by the make of its surface.
        let _ = (self.0).set(images.map(|image| Arc::downgrade(&image)).collect());
    }

    /// The images that live.
    fn living(&self) -> impl Iterator<Item = Arc<Image>> + '_ {
        self.0.get().into_iter().flatten().filter_map(Weak::upgrade)
    }
}

/// Adds the resource `is` finds, made by `make`, to `list` where it is not there yet, and with a
/// surface's plane each other plane of the surface that lives ([`Aliases`]). A plane listed is
/// listed with them, so one that is there adds nothing.
fn keep(list: &mut Vec<Handed>, is: impl Fn(&Handed) -> bool, make: impl FnOnce() -> Handed) {
    if list.iter().any(is) {
        return;
    }
    let item = make();
    if let Handed::Image(image) = &item {
        let others = (image.aliases().into_iter().flat_map(|set| set.living()))
            .filter(|plane| !Arc::ptr_eq(plane, image));
        list.extend(others.map(Handed::Image));
    }
    list.push(item);
}

/// `list` less what `other` holds.
pub(crate) fn without(list: &[Handed], other: &[Handed]) -> Vec<Handed> {
    (list.iter())
        .filter(|item| !other.iter().any(|them| them.is(item)))
        .cloned()
        .collect()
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

    /// Adds it to `list` where it is not there yet, a surface's plane with each other plane of the
    /// surface that lives ([`Aliases`]).
    pub(crate) fn keep(&self, list: &mut Vec<Handed>) {
        keep(list, |kept| kept.is(self), || self.clone());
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
    let (stage, access) = masks(acquire);
    match acquire {
        true => (barrier.src_queue_family_index(other))
            .dst_queue_family_index(family)
            .dst_stage_mask(stage)
            .dst_access_mask(access),
        false => (barrier.src_queue_family_index(family))
            .dst_queue_family_index(other)
            .src_stage_mask(stage)
            .src_access_mask(access),
    }
}

/// The runtime's own half of a hand-over's barrier, a block's or an image's: an acquire is made
/// visible to every later command, and a release follows every earlier command's writes. The other
/// half is the other API's, which Vulkan ignores.
pub(crate) fn masks(acquire: bool) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    let write = vk::AccessFlags2::MEMORY_WRITE;
    let access = match acquire {
        true => write | vk::AccessFlags2::MEMORY_READ,
        false => write,
    };
    (vk::PipelineStageFlags2::ALL_COMMANDS, access)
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

//! A render target that no shader read was asked of, sampled all the same.
//!
//! Metal reads a colour texture made without `ShaderRead` usage; its validation alone stops it. A
//! render target's image has the sampled usage already, for the draws that read an attachment of
//! their own pass, so its sampled element reads it (`TextureInner`'s `unasked`). Under unified
//! image layouts the image is at home in the general layout, which the element names, and nothing
//! more is needed. Elsewhere its home is the attachment layout, which Vulkan lets no sampled-image
//! element name (`VUID-VkWriteDescriptorSet-descriptorType-04149`): the element names the
//! shader-read-only layout, the dispatch or draw that samples the texture, through a slot or a
//! declared read, moves the image there first, and the encoder's end moves it home. So a target
//! nothing samples pays nothing, every encoder finds the image at home, and a command buffer
//! encoded before another and committed after it names the layouts the image is in. In a heap, an
//! image whose bytes another placement's meet stays home, as the other's write leaves it in no
//! layout (`crate::alias`): one that an encoder moved before the other was placed goes home before
//! the encoder's next command.

use crate::alias::Placement;
use crate::pass::layout_barrier;
use crate::texture::{TextureInner, TextureObject};
use ash::vk;
use std::sync::Arc;

/// An image an encoder samples out of its home layout.
pub(crate) struct Sampled {
    pub(crate) image: vk::Image,
    /// Every level and layer of it.
    pub(crate) whole: vk::ImageSubresourceRange,
    pub(crate) home: vk::ImageLayout,
    /// The layout its element names.
    pub(crate) read: vk::ImageLayout,
    /// Its placement, where it lies in a heap.
    pub(crate) place: Option<Arc<Placement>>,
}

impl Sampled {
    /// Whether another placement's bytes meet its.
    pub(crate) fn linked(&self) -> bool {
        self.place.as_ref().is_some_and(|place| place.linked())
    }

    /// Its move home.
    fn back(&self) -> vk::ImageMemoryBarrier2<'static> {
        layout_barrier(self.image, self.whole, self.read, self.home)
    }
}

/// Whether an encoder that samples `texture` may move its image from home first. The same at
/// every call.
pub(crate) fn moves(texture: &Arc<TextureInner>) -> bool {
    texture.read_elsewhere().is_some()
}

/// The images an encoder moved from home to sample them.
#[derive(Default)]
pub(crate) struct Away {
    images: Vec<Sampled>,
}

impl Away {
    /// Of `textures`, which a command samples, the images it moves first: each once, and none the
    /// encoder moved already.
    pub(crate) fn owed<'a>(
        &self,
        textures: impl Iterator<Item = &'a Arc<TextureInner>>,
    ) -> Vec<Sampled> {
        let mut owed: Vec<Sampled> = Vec::new();
        for sampled in textures.filter_map(|t| t.sampled_away()) {
            let held = |images: &[Sampled]| images.iter().any(|s| s.image == sampled.image);
            if !held(&self.images) && !held(&owed) {
                owed.push(sampled);
            }
        }
        owed
    }

    /// The encoder moved `owed`.
    pub(crate) fn moved(&mut self, owed: Vec<Sampled>) {
        self.images.extend(owed);
    }

    /// The moves home of every image the encoder moved, which its end records.
    pub(crate) fn back(&self) -> impl Iterator<Item = vk::ImageMemoryBarrier2<'static>> + '_ {
        self.images.iter().map(Sampled::back)
    }

    /// Whether [`met`](Self::met) has a move to make.
    pub(crate) fn meets(&self) -> bool {
        self.images.iter().any(Sampled::linked)
    }

    /// The moves home of the images it moved whose bytes another placement's have met since,
    /// which go before the encoder's next command, and which it moves no more.
    pub(crate) fn met(&mut self) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        let mut back = Vec::new();
        self.images.retain(|sampled| {
            let met = sampled.linked();
            back.extend(met.then(|| sampled.back()));
            !met
        });
        back
    }
}

/// The moves of `owed` from home to the layouts their elements name.
pub(crate) fn barriers(owed: &[Sampled]) -> Vec<vk::ImageMemoryBarrier2<'static>> {
    (owed.iter())
        .map(|s| layout_barrier(s.image, s.whole, s.home, s.read))
        .collect()
}

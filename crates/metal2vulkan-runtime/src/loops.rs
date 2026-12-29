//! The images passes read through the attachment feedback loop, left in the feedback layout for the
//! passes after them.
//!
//! A draw that reads an attachment of its own pass takes the attachment's image to the feedback
//! layout, and a driver may write the whole image again for that. So the pass's end does not take
//! it home: a later pass renders it where it is, and moves nothing where it reads it so too, and
//! one that samples it through its functions' slots reads it through its texture's second element,
//! as a draw of its own pass does.
//!
//! One a pass clears goes home before the pass's rendering, for the driver to clear it and draw
//! into it the fast way, where the pass's first draw reads none of it: a clear and a draw the slow
//! way cost more than the moves. One a pass loads stays, as a later draw may read it, and goes home
//! at the pass's end where the pass drew and none did.
//!
//! An image goes home too before a command that may reach it in its home layout, and always at its
//! `VkCommandBuffer`'s end, so no other command buffer finds an image anywhere but at home.
//!
//! Only images whose memory nothing else reaches are left, those of no buffer's texture, at most
//! [`LOOPS`] at a time; one more goes home at its pass's end.

use crate::pass::layout_barrier;
use ash::vk;

/// How many images a command buffer leaves in the feedback layout at a time.
pub(crate) const LOOPS: usize = 16;

/// An image in the feedback layout.
#[derive(Clone, Copy)]
pub(crate) struct Loop {
    pub(crate) image: vk::Image,
    /// Every level and layer of it.
    pub(crate) whole: vk::ImageSubresourceRange,
    pub(crate) home: vk::ImageLayout,
    /// The pass being encoded renders it.
    rendered: bool,
    /// A draw of that pass read it through the loop.
    read: bool,
}

impl Loop {
    /// Its move home.
    fn back(&self) -> vk::ImageMemoryBarrier2<'static> {
        let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        layout_barrier(self.image, self.whole, looped, self.home)
    }
}

/// The images of a command buffer in the feedback layout between its passes.
#[derive(Default)]
pub(crate) struct Loops {
    /// At most [`LOOPS`].
    images: Vec<Loop>,
    /// A render encoder is open: it takes them home where its draws need it, and says at its end
    /// which stay.
    passing: bool,
}

impl Loops {
    pub(crate) fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// Whether `image` is in the feedback layout, left there by an earlier pass.
    #[inline]
    pub(crate) fn holds(&self, image: vk::Image) -> bool {
        self.images.iter().any(|l| l.image == image)
    }

    /// Whether some are, with no render encoder open: a command that is none takes them home first.
    #[inline]
    pub(crate) fn wait(&self) -> bool {
        !self.images.is_empty() && !self.passing
    }

    /// Whether some are, with one open.
    #[inline]
    pub(crate) fn passing(&self) -> bool {
        !self.images.is_empty() && self.passing
    }

    /// A render encoder opens.
    pub(crate) fn pass(&mut self) {
        self.passing = true;
    }

    /// The pass being encoded renders `image`: whether it is in the feedback layout, in which the
    /// pass renders it then.
    pub(crate) fn render(&mut self, image: vk::Image) -> bool {
        let held = self.images.iter_mut().find(|l| l.image == image);
        held.map(|l| l.rendered = true).is_some()
    }

    /// A draw of the pass being encoded reads `image`, which the pass renders, through the loop:
    /// whether it is in the feedback layout already.
    pub(crate) fn read(&mut self, image: vk::Image) -> bool {
        let held = self.images.iter_mut().find(|l| l.image == image);
        held.map(|l| l.read = true).is_some()
    }

    /// Whether it holds one that no draw of the pass being encoded read through the loop.
    #[inline]
    pub(crate) fn unread(&self) -> bool {
        self.images.iter().any(|l| !l.read)
    }

    /// Whether the pass being encoded renders one of them.
    pub(crate) fn rendered(&self) -> bool {
        self.images.iter().any(|l| l.rendered)
    }

    /// Takes out those the pass being encoded did not read through the loop, for it to move home.
    pub(crate) fn take_unread(&mut self) -> Vec<Loop> {
        self.take_where(|l| !l.read)
    }

    /// Takes out those the pass being encoded renders that `goes` says, for it to move home.
    pub(crate) fn take_rendered(&mut self, goes: impl Fn(vk::Image) -> bool) -> Vec<Loop> {
        self.take_where(|l| l.rendered && goes(l.image))
    }

    fn take_where(&mut self, goes: impl Fn(&Loop) -> bool) -> Vec<Loop> {
        self.images.extract_if(.., |l| goes(l)).collect()
    }

    /// The moves home of every one, which the caller records: none is held after.
    pub(crate) fn home(&mut self) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        let homes = self.images.iter().map(Loop::back).collect();
        self.images.clear();
        homes
    }

    /// The pass being encoded ends, having moved `image`, every level and layer of it (`whole`),
    /// from `home` to the feedback layout: whether it stays there, one it held already included.
    pub(crate) fn leave(
        &mut self,
        image: vk::Image,
        whole: vk::ImageSubresourceRange,
        home: vk::ImageLayout,
    ) -> bool {
        if self.holds(image) {
            return true;
        }
        if self.images.len() == LOOPS {
            return false;
        }
        self.images.push(Loop {
            image,
            whole,
            home,
            rendered: true,
            read: true,
        });
        true
    }

    /// The pass being encoded ends: the moves home of those it rendered and read none of through
    /// the loop, where it `drew`. The others stay.
    pub(crate) fn pass_ended(&mut self, drew: bool) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        self.passing = false;
        if self.images.is_empty() {
            return Vec::new();
        }
        let gone = self.take_where(|l| drew && l.rendered && !l.read);
        for l in &mut self.images {
            (l.rendered, l.read) = (false, false);
        }
        gone.iter().map(Loop::back).collect()
    }

    /// What it holds, to compare, for a build that checks its draws
    /// (`crate::render_encoder::checked`).
    #[cfg(m2v_draws_checked)]
    pub(crate) fn standing(&self) -> Vec<(vk::Image, bool, bool)> {
        (self.images.iter())
            .map(|l| (l.image, l.rendered, l.read))
            .collect()
    }
}

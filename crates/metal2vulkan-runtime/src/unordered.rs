//! What a command buffer's commands wrote since its last barrier that ordered every command before
//! it: what the next such barrier has to make available.
//!
//! Most passes write their attachments and nothing else. The barrier after one then names those
//! images, in place of all memory: a driver whose shaders and attachments share a coherent cache
//! need not write that cache back and drop it for an image it knows is coherent there, and does
//! for a global barrier of writes it cannot tell apart (Mesa's `radv_src_access_flush`). The
//! execution dependency is the same, every earlier command before every later one, so a write
//! after a read is ordered as it was.
//!
//! An image barrier covers the accesses through its image alone ("limited to only memory accesses
//! to image in the subresource range", vkspec 1.4.366, `VkImageMemoryBarrier2`). So an image is
//! kept only where nothing else reaches its bytes (`TextureObject::memory_alone`); every other
//! write is of memory.
//!
//! What was written is kept to the level, and of a depth or stencil image with several levels the
//! barrier names the level after it too ([`name_next_levels`]). By Vulkan's rules the level written
//! is enough. But on a Radeon 780M (RADV, Mesa 26.3.2) a barrier of the first level of a
//! `D32_SFLOAT` image's mip tail alone leaves every later read the bytes from before the write: by
//! its source the driver takes that level for one its caches agree on, one too many
//! (`radv_image_get_first_mip_pipe_misaligned`), and looks at the last level a barrier names, so
//! one more is right. Behind an image's last level, which a small image's tail may begin at, there
//! is none, and that write is ordered as one of memory. A colour keeps to what was written: levels
//! of twelve colour formats read right behind such a barrier on that GPU.
//!
//! The barrier before a rendering has a lighter form where memory was not written: its later side is
//! the fragment stages alone, so the rendering's vertex work runs beside the fragments of the
//! passes before it. The images it names then wait: a stage before the fragments, a kernel or a
//! copy reads them only behind a barrier of every stage, which names them again. A draw that
//! needs one says so by its pipeline state (`crate::render::Draws`'s `early`), and [`Early`] says
//! why. The visibility results a pass counted are such a copy at its end, which waits for the
//! passes the pass ran ahead of; a pass that has a buffer for them and sets no mode copies none.
//!
//! A rendering that touches nothing the passes before it touched needs no barrier at all
//! ([`Unordered::apart`]): its attachments are images whose memory nothing else reaches, written
//! and read by no pass since the last barrier, and its first draw reads none such a pass wrote. So
//! the images of the textures the passes bound are kept too ([`Unordered::reads`]). What is not
//! known to be apart is not: a pass that may read or write past its slots, a write of memory, a
//! target whose bytes another resource may reach, one image read too many. Later draws of a pass
//! that began so look again where what they read changes, and end the rendering for the barrier
//! where they need it (`crate::render_encoder`).
//!
//! A mesh draw needs one barrier more. By Vulkan's rules none: a barrier's first scope is every
//! command earlier in submission order, across command buffers, and each command buffer and the
//! uploads end with one of every stage, so a draw in the next sees all they wrote. But Mesa's RADV
//! runs the task stage on the compute engine, which starts with the command buffer and waits for
//! the graphics engine only at a barrier of that same command buffer (`radv_gang_barrier` and
//! `radv_flush_gang_leader_semaphore`, 26.3.2). So the first mesh draw of a command buffer that
//! holds no barrier of all memory yet has one there, of the task stage and the indirect read alone
//! ([`Reach::Tasks`](crate::record::Reach::Tasks), [`Unordered::joined`]).

use crate::counters::Metric;
use crate::pass::layout_barrier;
use crate::render_encoder::{InlineBarriers, INLINE_BARRIERS};
use ash::vk;

/// How many images a command buffer's passes may read between two barriers with each known: one
/// more and any image may have been read.
const READS: usize = 32;
/// How many images last asked ([`Unordered::reads`]) are answered by a look at one place.
const ASKED: usize = 8;

/// Every access of an image, but the host's and a presentation's.
pub(crate) const IMAGE_ACCESSES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
        | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
        | vk::AccessFlags2::INPUT_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::TRANSFER_READ.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
);

/// Of [`IMAGE_ACCESSES`], the writes.
pub(crate) const IMAGE_WRITES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
);

/// The stages of a rendering's fragments and attachments.
const FRAGMENT_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw(),
);

/// [`IMAGE_ACCESSES`] of those stages.
const FRAGMENT_ACCESSES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    IMAGE_ACCESSES.as_raw()
        & !(vk::AccessFlags2::TRANSFER_READ.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw()),
);

/// The writes of a rendering to an attachment of `aspects`: a depth or stencil attachment's
/// resolve is a colour attachment's write (vkspec 1.4.366, 8.7, Render Pass Multisample Resolve
/// Operations).
fn attachment_writes(aspects: vk::ImageAspectFlags) -> vk::AccessFlags2 {
    match aspects {
        vk::ImageAspectFlags::COLOR => vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        _ => {
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
        }
    }
}

/// Why a pass waits for the passes before it with every stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Early {
    /// A stage before the fragments of a draw's state uses a texture slot.
    VertexTexture,
    /// One writes memory.
    VertexWrite,
    /// One reads through something other than its slots.
    VertexAddress,
    /// An execution of indirect commands, whose stages are not looked at.
    Execution,
    /// The state of the pass's first draw began an earlier pass that came to need it.
    Remembered,
    /// The pass's resolves are transfers, with no rendering.
    Resolve,
}

impl Early {
    /// What counts a pass that waits so from its start, `None` for one that begins no rendering
    /// (`Metrics::renderings_not_begun` counts it).
    pub(crate) fn metric(self) -> Option<Metric> {
        Some(match self {
            Early::VertexTexture => Metric::EarlyPassesVertexTexture,
            Early::VertexWrite => Metric::EarlyPassesVertexWrite,
            Early::VertexAddress => Metric::EarlyPassesVertexAddress,
            Early::Execution => Metric::EarlyPassesExecution,
            Early::Remembered => Metric::EarlyPassesRemembered,
            Early::Resolve => return None,
        })
    }
}

/// A range of an image that was written, and how many levels the image has.
pub(crate) type Written = (vk::Image, vk::ImageSubresourceRange, u32);

/// The writes no barrier made available yet: none, those of renderings to the images it holds, or
/// any write of memory.
#[derive(Default)]
pub(crate) struct Unordered {
    memory: bool,
    /// Among them may be a write of either of two textures over the same bytes
    /// ([`turn`](Self::turn)).
    turned: bool,
    /// The first `len` are held.
    images: [Written; INLINE_BARRIERS],
    len: usize,
    /// The images whose writes the fragment stages of later commands wait for and no other stage
    /// does, the first `waiting_len`.
    waiting: [Written; INLINE_BARRIERS],
    waiting_len: usize,
    /// A stage before the fragments may read what one of those waits for: an earlier rendering's
    /// writes, or a move of an image to a layout a shader reads it in ([`readable`]).
    behind: bool,
    /// The command buffer holds a barrier a task stage waits at ([`joined`](Self::joined)).
    joined: bool,
    /// The images the passes since the last barrier read, the first `read_len`, and from `open` on
    /// those the pass being encoded reads, which stay behind a barrier within it: its later draws
    /// may read them again.
    read: [vk::Image; READS],
    read_len: usize,
    open: usize,
    /// Whether an earlier pass, and the one being encoded, may have read more than those.
    read_more: [bool; 2],
    /// Images the pass being encoded reads that no earlier rendering wrote, each at the place its
    /// texture's id gives it ([`reads`](Self::reads)).
    asked: [vk::Image; ASKED],
    /// Whether a draw since the last barrier blends a colour ([`blended`](Self::blended)).
    blended: bool,
}

/// What an [`Unordered`] holds ([`Unordered::standing`]).
#[cfg(m2v_draws_checked)]
#[derive(PartialEq)]
pub(crate) struct Standing {
    /// Whether any memory, a turn's write, a stage before the fragments and a task stage wait.
    waits: [bool; 4],
    /// Whether a draw since the last barrier blends a colour.
    blended: bool,
    /// The images written, each with its range.
    written: Vec<(vk::Image, [u32; 5])>,
    /// Those the fragment stages alone wait for.
    waiting: Vec<(vk::Image, [u32; 5])>,
    /// The images read, those of the pass being encoded last, how many earlier passes read, and
    /// whether either may have read more.
    read: (Vec<vk::Image>, usize, [bool; 2]),
}

impl Unordered {
    /// What it holds, to compare, for a build that checks its draws
    /// (`crate::render_encoder::checked`).
    #[cfg(m2v_draws_checked)]
    pub(crate) fn standing(&self) -> Standing {
        let images = |held: &[Written]| {
            (held.iter())
                .map(|&(image, r, _)| {
                    let (levels, layers) = (r.level_count, r.layer_count);
                    let first = [r.aspect_mask.as_raw(), r.base_mip_level, levels];
                    (
                        image,
                        [first[0], first[1], first[2], r.base_array_layer, layers],
                    )
                })
                .collect()
        };
        Standing {
            waits: [self.memory, self.turned, self.behind, self.joined],
            blended: self.blended,
            written: images(&self.images[..self.len]),
            waiting: images(&self.waiting[..self.waiting_len]),
            read: (
                self.read[..self.read_len].to_vec(),
                self.open,
                self.read_more,
            ),
        }
    }

    /// A command may have written, or read, anything.
    pub(crate) fn memory(&mut self) {
        self.memory = true;
    }

    /// A command may write either of two textures over the same bytes, or the next one may, and no
    /// move stands between two such writes (`crate::alias::turns`): the next barrier between two
    /// dispatches names every write of memory too, where it would name a shader's alone. It stands
    /// until a barrier that does is recorded, whatever asks for it ([`clear`](Self::clear)).
    pub(crate) fn turn(&mut self) {
        (self.memory, self.turned) = (true, true);
    }

    /// Whether such a write is among those no barrier made available yet.
    pub(crate) fn turned(&self) -> bool {
        self.turned
    }

    /// A command buffer begins, behind the barrier that ended the one before it, of every stage:
    /// no draw of an earlier one runs beside a draw of this one, a blended one neither. The device
    /// has one Vulkan queue, so every earlier command buffer is one before it.
    pub(crate) fn begin(&mut self) {
        self.clear();
        self.joined = false;
        self.blended = false;
    }

    /// A draw of a pipeline that blends a colour, or of one that blends none (`blends`).
    #[inline(always)]
    pub(crate) fn draws(&mut self, blends: bool) {
        self.blended |= blends;
    }

    /// Whether a draw since the last barrier blends a colour, which may still run
    /// ([`DriverBug::UnblendedBetweenBlends`](crate::floor::DriverBug::UnblendedBetweenBlends)).
    pub(crate) fn blended(&self) -> bool {
        self.blended
    }

    /// A barrier has the colour writes of every later command wait for every earlier draw's. It
    /// stands outside every rendering, and the first draw of the next says what it blends.
    pub(crate) fn colors_wait(&mut self) {
        self.blended = false;
    }

    /// Whether the command buffer holds a barrier of all memory that a task stage and an indirect
    /// read wait at, which a mesh draw needs before it there (the module docs).
    pub(crate) fn joined(&self) -> bool {
        self.joined
    }

    /// Such a barrier was recorded ([`joined`](Self::joined)).
    pub(crate) fn join(&mut self) {
        self.joined = true;
    }

    /// Whether the next barrier has to order more than renderings' writes to the images held.
    pub(crate) fn is_memory(&self) -> bool {
        self.memory
    }

    /// A draw of the pass being encoded may read `image`, of a texture of hazard id `id` just
    /// bound: notes it for the passes after, and answers whether an earlier rendering wrote it,
    /// with no barrier since. One bound a moment ago costs one look.
    #[inline]
    pub(crate) fn reads(&mut self, id: u32, image: vk::Image) -> bool {
        let place = id as usize % ASKED;
        if self.asked[place] == image {
            return false;
        }
        self.read(image);
        let wrote = self.wrote(image);
        if !wrote {
            self.asked[place] = image;
        }
        wrote
    }

    fn read(&mut self, image: vk::Image) {
        if self.read[self.open..self.read_len].contains(&image) {
            return;
        }
        match self.read.get_mut(self.read_len) {
            Some(slot) => {
                *slot = image;
                self.read_len += 1;
            }
            None => self.read_more[1] = true,
        }
    }

    /// A draw of the pass being encoded may read any image.
    pub(crate) fn read_any(&mut self) {
        self.read_more[1] = true;
    }

    /// The pass being encoded ended: what it read is an earlier pass's.
    pub(crate) fn pass_ended(&mut self) {
        self.asked = Default::default();
        self.open = self.read_len;
        self.read_more = [self.read_more[0] || self.read_more[1], false];
    }

    /// Whether an earlier rendering wrote `image`, with no barrier since.
    fn wrote(&self, image: vk::Image) -> bool {
        self.images[..self.len]
            .iter()
            .any(|(held, ..)| *held == image)
    }

    /// Whether a rendering into `images`, each an image whose memory nothing else reaches, may run
    /// beside every earlier command: none wrote memory, and no earlier pass wrote or read one of
    /// them, with no barrier since. What the rendering's draws read is the caller's to ask
    /// ([`reads`](Self::reads)).
    pub(crate) fn apart(&self, mut images: impl Iterator<Item = vk::Image>) -> bool {
        !self.memory
            && !self.read_more[0]
            && images.all(|image| !self.wrote(image) && !self.read[..self.open].contains(&image))
    }

    /// A barrier before the fragment stages of every later command, or before every stage, orders
    /// what the passes that ended read before every later write by a rendering.
    fn reads_ordered(&mut self) {
        self.read.copy_within(self.open..self.read_len, 0);
        self.read_len -= self.open;
        self.open = 0;
        self.read_more[0] = false;
    }

    /// Whether a rendering that writes nothing may load `range` of `image` with no barrier first:
    /// what earlier commands wrote there is ordered before the fragment stages already.
    pub(crate) fn may_load(&self, image: vk::Image, range: &vk::ImageSubresourceRange) -> bool {
        !self.memory
            && !(self.images[..self.len].iter()).any(|(i, r, _)| *i == image && meets(r, range))
    }

    /// Whether every earlier command runs before every later one already, every write visible to
    /// it: a barrier that moves nothing has nothing to do.
    pub(crate) fn is_ordered(&self) -> bool {
        !self.memory && self.len == 0 && self.waiting_len == 0
    }

    /// A barrier ordered every earlier command before every later one, their writes available and
    /// visible.
    pub(crate) fn clear(&mut self) {
        (self.memory, self.turned) = (false, false);
        (self.len, self.waiting_len) = (0, 0);
        self.behind = false;
        self.reads_ordered();
    }

    /// Whether a stage before the fragments, a kernel or a copy still has to wait for a rendering
    /// whose images the fragment stages wait for already, or for the move of an image to a layout a
    /// shader reads it in, the feedback layout among them: a move is a write of the image. Not where
    /// a barrier found nothing unordered and only moved the coming rendering's own images to the
    /// attachment layout, or to the general one for its fragments' input attachments, or a resolve's
    /// image from undefined: every earlier command runs before every stage already, no stage before
    /// the fragments reads an image in either layout ([`readable`]), so one that reads it comes
    /// behind another move, and what an image from undefined holds is written by the
    /// rendering's end, which counts as its writes.
    pub(crate) fn waits(&self) -> bool {
        self.behind
    }

    /// Whether renderings wrote images that no barrier has ordered. Inside a rendering: it began
    /// beside them ([`apart`](Self::apart)), and what a draw of it needs of them waits for a
    /// barrier.
    pub(crate) fn beside(&self) -> bool {
        self.len > 0
    }

    /// A rendering wrote `range` of `image`, which has `levels` levels and whose memory nothing
    /// else reaches. One more image than it holds counts as memory.
    pub(crate) fn image(
        &mut self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        levels: u32,
    ) {
        let held = &self.images[..self.len];
        if held
            .iter()
            .any(|(i, r, _)| *i == image && covers(r, &range))
        {
            return;
        }
        match self.images.get_mut(self.len) {
            Some(slot) => {
                *slot = (image, range, levels);
                self.len += 1;
                self.asked = Default::default();
            }
            None => self.memory = true,
        }
    }

    /// Pushes onto `named`, empty until now, the image barriers that order every earlier command
    /// before every later one and make `moves`: one for each image held that no move takes whole,
    /// in the general layout on both sides, which moves nothing whatever layout it is in ("the
    /// layout values are ignored", vkspec 1.4.366, `VkImageMemoryBarrier2`, of two equal layouts),
    /// and the moves, each after renderings' writes alone where it named every write; one between
    /// equal layouts of an image not held is left out. None at all where nothing is held and
    /// nothing moves. Each of a depth or stencil names the level after the last written too
    /// ([`name_next_levels`]). False, and `named` is no use, where they are not enough: memory was
    /// written, or the last of such an image's several levels, or a move takes a part of what a
    /// rendering wrote of its image. A move that takes an image held is the only barrier of it, so
    /// it names every earlier write (`MEMORY_WRITE`, after every command) even from the undefined
    /// layout.
    pub(crate) fn barriers(
        &self,
        moves: &[vk::ImageMemoryBarrier2<'static>],
        named: &mut InlineBarriers,
    ) -> bool {
        let waiting = &self.waiting[..self.waiting_len];
        let wrote = self.images[..self.len].iter().chain(waiting);
        self.naming(waiting, moves, named) && name_next_levels(named, wrote.copied())
    }

    /// [`barriers`](Self::barriers), of the images held and `waiting`, each of what was written
    /// alone.
    fn naming(
        &self,
        waiting: &[Written],
        moves: &[vk::ImageMemoryBarrier2<'static>],
        named: &mut InlineBarriers,
    ) -> bool {
        if self.memory {
            return false;
        }
        let images = &self.images[..self.len];
        let held = |image| images.iter().chain(waiting).any(|(i, ..)| *i == image);
        let waiting = (waiting.iter()).filter(|(image, range, _)| {
            !images
                .iter()
                .any(|(i, r, _)| i == image && covers(r, range))
        });
        for (image, range, _) in images.iter().chain(waiting) {
            if moves.is_empty() {
                named.push(rendered(*image, *range));
                continue;
            }
            let mut same = moves.iter().filter(|m| m.image == *image).peekable();
            debug_assert!(
                (same.clone()).all(|m| {
                    m.src_access_mask.contains(vk::AccessFlags2::MEMORY_WRITE)
                        && m.src_stage_mask == vk::PipelineStageFlags2::ALL_COMMANDS
                }),
                "a move of an image a rendering wrote names no write before it"
            );
            if same.clone().any(|m| covers(&m.subresource_range, range)) {
                continue;
            }
            if same.peek().is_some() {
                return false;
            }
            named.push(rendered(*image, *range));
        }
        for m in moves {
            // In its layout already, and nothing of it is unordered.
            if m.old_layout != m.new_layout || held(m.image) {
                named.push(narrowed(m));
            }
        }
        true
    }

    /// Pushes onto `named` the image barriers that order every earlier command before the fragment
    /// stages of every later one and make `moves`, as [`barriers`](Self::barriers) but for the
    /// images that wait already, which the fragment stages need no more; all it names wait from
    /// here on. False where a barrier of every stage has to go in its place, and nothing changes:
    /// where `barriers` is, and where more images would wait than it holds.
    pub(crate) fn fragment_barriers(
        &mut self,
        moves: &[vk::ImageMemoryBarrier2<'static>],
        named: &mut InlineBarriers,
    ) -> bool {
        let waited = self.waiting_len;
        if !self.naming(&[], moves, named) {
            return false;
        }
        let wrote = &self.images[..self.len];
        for barrier in named.as_slice() {
            let (image, range) = (barrier.image, barrier.subresource_range);
            let waiting = &self.waiting[..self.waiting_len];
            if !(waiting.iter()).any(|(i, r, _)| *i == image && covers(r, &range)) {
                let Some(slot) = self.waiting.get_mut(self.waiting_len) else {
                    self.waiting_len = waited;
                    return false;
                };
                // The level after one a move takes is named here for good.
                let levels = (wrote.iter()).find(|(i, r, _)| *i == image && covers(r, &range));
                *slot = (image, range, levels.map_or(1, |(.., levels)| *levels));
                self.waiting_len += 1;
            }
        }
        if !name_next_levels(named, wrote.iter().copied()) {
            self.waiting_len = waited;
            return false;
        }
        for barrier in named.as_mut_slice() {
            barrier.dst_stage_mask = FRAGMENT_STAGES;
            barrier.dst_access_mask = FRAGMENT_ACCESSES;
        }
        self.behind |= self.len > 0 || named.as_slice().iter().any(readable);
        self.len = 0;
        self.reads_ordered();
        true
    }
}

/// Whether [`name_next_levels`] looks at a written range: depths or stencils in an image of several
/// levels.
pub(crate) fn takes_next_level((_, range, levels): &Written) -> bool {
    let packed = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    *levels > 1 && range.aspect_mask.intersects(packed)
}

/// Has `named`, the image barriers of one command, name the level after the last one of each range
/// of `wrote` with it where the range is of depths or stencils in an image of several levels, as
/// the module docs say why: in the range's own barrier where that moves nothing, else in one of its
/// own with the same scopes, which moves nothing. False where all memory has to be named beside
/// them: the range ends at the image's last level, where a driver may begin its mip tail, or
/// another of `named` changes the layout of the level after it.
pub(crate) fn name_next_levels(
    named: &mut InlineBarriers,
    wrote: impl Iterator<Item = Written>,
) -> bool {
    for (image, range, levels) in wrote.filter(takes_next_level) {
        let end = range.base_mip_level.saturating_add(range.level_count);
        if end >= levels {
            return false;
        }
        let next = vk::ImageSubresourceRange {
            base_mip_level: end,
            level_count: 1,
            ..range
        };
        let still = |b: &vk::ImageMemoryBarrier2| b.old_layout == b.new_layout;
        let barriers = named.as_mut_slice();
        let of = |b: &vk::ImageMemoryBarrier2| {
            b.image == image
                && b.src_access_mask.intersects(IMAGE_WRITES)
                && covers(&b.subresource_range, &range)
        };
        let Some(at) = barriers.iter().position(of) else {
            return false;
        };
        let own = barriers[at].subresource_range;
        if covers(&own, &next) {
            continue;
        }
        let moves = |b: &vk::ImageMemoryBarrier2| {
            b.image == image && !still(b) && meets(&b.subresource_range, &next)
        };
        if barriers.iter().any(moves) {
            return false;
        }
        let barrier = &mut barriers[at];
        // Only its own level and layers are known to change no layout in another barrier.
        if still(barrier) && covers(&range, &own) {
            barrier.subresource_range.level_count += 1;
            continue;
        }
        let general = vk::ImageLayout::GENERAL;
        let beside = layout_barrier(image, next, general, general)
            .src_stage_mask(barrier.src_stage_mask)
            .src_access_mask(barrier.src_access_mask)
            .dst_stage_mask(barrier.dst_stage_mask)
            .dst_access_mask(barrier.dst_access_mask);
        named.push(beside);
    }
    true
}

/// The barrier of a rendering's writes to `range` of `image`, which moves nothing, before an image's
/// accesses.
fn rendered(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
) -> vk::ImageMemoryBarrier2<'static> {
    let general = vk::ImageLayout::GENERAL;
    layout_barrier(image, range, general, general)
        .src_access_mask(attachment_writes(range.aspect_mask))
        .dst_access_mask(IMAGE_ACCESSES)
}

/// `barrier`, whose writes before it are renderings' alone, naming those in place of every write,
/// and an image's accesses after it in place of every access.
fn narrowed(barrier: &vk::ImageMemoryBarrier2<'static>) -> vk::ImageMemoryBarrier2<'static> {
    let mut narrow = *barrier;
    if (narrow.src_access_mask).contains(vk::AccessFlags2::MEMORY_WRITE) {
        narrow.src_access_mask = attachment_writes(barrier.subresource_range.aspect_mask);
    }
    if (narrow.dst_access_mask).contains(vk::AccessFlags2::MEMORY_READ) {
        narrow.dst_access_mask = IMAGE_ACCESSES;
    }
    narrow
}

/// Whether a stage before the fragments may read its image where `barrier` leaves it, with no
/// other barrier of the image first: neither in the attachment layout nor in the general one, to
/// which a rendering moves its colour attachments where its fragments read them as input
/// attachments (`Pass::input_layouts`; every other shader reads the image's shadow, behind the
/// barriers of its copy), nor with its contents discarded.
fn readable(barrier: &vk::ImageMemoryBarrier2<'static>) -> bool {
    use vk::ImageLayout as L;
    barrier.old_layout != L::UNDEFINED
        && ![L::ATTACHMENT_OPTIMAL, L::GENERAL].contains(&barrier.new_layout)
}

/// Whether two ranges of an image share a subresource.
fn meets(a: &vk::ImageSubresourceRange, b: &vk::ImageSubresourceRange) -> bool {
    let share = |[a, a_count]: [u32; 2], [b, b_count]: [u32; 2]| {
        a < b.saturating_add(b_count) && b < a.saturating_add(a_count)
    };
    a.aspect_mask.intersects(b.aspect_mask)
        && share(
            [a.base_mip_level, a.level_count],
            [b.base_mip_level, b.level_count],
        )
        && share(
            [a.base_array_layer, a.layer_count],
            [b.base_array_layer, b.layer_count],
        )
}

/// Whether `whole` holds every subresource of `part`.
fn covers(whole: &vk::ImageSubresourceRange, part: &vk::ImageSubresourceRange) -> bool {
    let end = |first: u32, count: u32| first.saturating_add(count);
    whole.aspect_mask.contains(part.aspect_mask)
        && whole.base_mip_level <= part.base_mip_level
        && end(whole.base_mip_level, whole.level_count)
            >= end(part.base_mip_level, part.level_count)
        && whole.base_array_layer <= part.base_array_layer
        && end(whole.base_array_layer, whole.layer_count)
            >= end(part.base_array_layer, part.layer_count)
}

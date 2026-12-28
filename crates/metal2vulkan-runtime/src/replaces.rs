//! The copies of `replaceRegion` calls that share their moves.
//!
//! A copy into a texture's image takes its level and layer from home to the transfer layout and
//! back. An upload keeps the copies its calls ask for ([`Replaces`]) until something else is
//! recorded into it, a copy meets the texels of one kept, or it keeps [`MOST`]: one barrier then
//! moves every level and layer they write away from home, the copies follow in the order of their
//! calls, and one barrier brings them all back. No two of them write the same texel, so nothing
//! orders one before another; and nothing the upload records, nor any command buffer committed
//! after them, comes between a copy's call and its copy.

use crate::blit::{copied, written};
use crate::counters::{home_moves, Metric};
use crate::device::Core;
use ash::vk;

/// The most copies an upload keeps before it records them: a bound on the looks each call makes
/// for one that meets its texels. The two barriers are then a thirty-second of a barrier a copy.
pub(crate) const MOST: usize = 64;

/// One copy from a buffer into a level and layer of an image, and its moves away from home and
/// back.
pub(crate) struct Replace {
    pub(crate) names: Names,
    pub(crate) region: vk::BufferImageCopy,
    pub(crate) away: vk::ImageMemoryBarrier2<'static>,
    pub(crate) back: vk::ImageMemoryBarrier2<'static>,
    /// How many levels the image has.
    pub(crate) levels: u32,
}

/// What one copy command names: its regions' buffer, their image and the layout it is in.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Names {
    pub(crate) buffer: vk::Buffer,
    pub(crate) image: vk::Image,
    pub(crate) layout: vk::ImageLayout,
}

/// The copies an upload keeps, in the order of their calls.
#[derive(Default)]
pub(crate) struct Replaces {
    names: Vec<Names>,
    /// The region of each of `names`.
    regions: Vec<vk::BufferImageCopy>,
    /// The moves of each level and layer they write, once, and `back` the same ones' home.
    away: Vec<vk::ImageMemoryBarrier2<'static>>,
    back: Vec<vk::ImageMemoryBarrier2<'static>>,
    /// How many levels the image of each of `back` has.
    levels: Vec<u32>,
}

impl Replaces {
    /// Whether `replace` may join them: there is room, and none of them writes a texel it writes.
    pub(crate) fn takes(&self, replace: &Replace) -> bool {
        let meets = |(names, region): (&Names, &vk::BufferImageCopy)| {
            names.image == replace.names.image && overlap(region, &replace.region)
        };
        self.names.len() < MOST && !self.names.iter().zip(&self.regions).any(meets)
    }

    /// Keeps `replace`, which they take ([`takes`](Self::takes)).
    pub(crate) fn push(&mut self, replace: Replace) {
        let Replace {
            names,
            region,
            away,
            back,
            levels,
        } = replace;
        let moved = |kept: &vk::ImageMemoryBarrier2<'_>| {
            let (kept_range, range) = (&kept.subresource_range, &away.subresource_range);
            kept.image == away.image
                && kept_range.base_mip_level == range.base_mip_level
                && kept_range.base_array_layer == range.base_array_layer
        };
        if !self.away.iter().any(moved) {
            self.away.push(away);
            self.back.push(back);
            self.levels.push(levels);
        }
        self.names.push(names);
        self.regions.push(region);
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Records them into `command` between their two barriers, one copy command for each run of
    /// one buffer and image, counts the barriers and keeps nothing.
    ///
    /// # Safety
    ///
    /// `command` is recording outside a rendering, on this thread alone, and whatever holds it
    /// keeps each image and buffer until it retires.
    pub(crate) unsafe fn record(&mut self, core: &Core, command: vk::CommandBuffer) {
        if self.is_empty() {
            return;
        }
        let device = &core.device;
        let memory = [copied()];
        let barrier = |moves: &[vk::ImageMemoryBarrier2<'static>], beside: usize| {
            let dependency = vk::DependencyInfo::default()
                .memory_barriers(&memory[..beside])
                .image_memory_barriers(moves);
            // SAFETY: the caller's contract.
            unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
            core.counters.count(Metric::UploadBarriers);
            core.counters.count_by(Metric::HomeMoves, home_moves(moves));
        };
        barrier(&self.away, 0);
        let mut at = 0;
        for run in self.names.chunk_by(|a, b| a == b) {
            let (names, regions) = (run[0], &self.regions[at..at + run.len()]);
            at += run.len();
            // SAFETY: the caller's contract; each region lies in its buffer and its level, which
            // the barrier above moved to the layout named, and no two write one texel (`takes`).
            unsafe {
                device.cmd_copy_buffer_to_image(
                    command,
                    names.buffer,
                    names.image,
                    names.layout,
                    regions,
                )
            };
        }
        let mut named = None;
        let (back, enough) = written(&self.back, |at| self.levels[at], &mut named);
        barrier(back, usize::from(!enough));
        self.names.clear();
        self.regions.clear();
        self.away.clear();
        self.back.clear();
        self.levels.clear();
    }
}

/// Whether two regions of one image share a texel, whatever aspects they name.
fn overlap(a: &vk::BufferImageCopy, b: &vk::BufferImageCopy) -> bool {
    let (of_a, of_b) = (&a.image_subresource, &b.image_subresource);
    let meet = |a: i32, a_len: u32, b: i32, b_len: u32| {
        i64::from(a) < i64::from(b) + i64::from(b_len)
            && i64::from(b) < i64::from(a) + i64::from(a_len)
    };
    let (at_a, at_b) = (a.image_offset, b.image_offset);
    let (size_a, size_b) = (a.image_extent, b.image_extent);
    of_a.mip_level == of_b.mip_level
        && of_a.base_array_layer == of_b.base_array_layer
        && meet(at_a.x, size_a.width, at_b.x, size_b.width)
        && meet(at_a.y, size_a.height, at_b.y, size_b.height)
        && meet(at_a.z, size_a.depth, at_b.z, size_b.depth)
}

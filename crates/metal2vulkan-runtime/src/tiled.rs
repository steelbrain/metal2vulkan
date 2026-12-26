//! Tiled textures ([`Buffer::new_tiled_texture`](crate::Buffer::new_tiled_texture)): a texture of a
//! buffer's bytes held as a copy in an optimal image of its own, as Metal's tiled texture is.
//! Metal's answers, as the conformance crate's probe `linear_texture_pitches.m` records them on an
//! Intel Mac: the texture takes the buffer's bytes as its first use runs on the GPU, and is a copy
//! from then on, which a CPU or GPU write to the buffer does not reach; `didModifyData` and
//! `replaceRegion:` have the next use committed after them take the whole buffer again, wherever it
//! was encoded; a GPU write into the texture stays in it, never reaching the buffer. The take goes
//! ahead of the commands of the first use's command buffer that follow its last event wait before
//! the use: a blit into the buffer ahead of the use with no wait between is not in it.
//!
//! - **Owed.** A tiled texture owes a fill from its make, and again from each
//!   [`Texture::did_modify_data`] and [`Texture::replace_region`] (`Named::owed`, shared by its
//!   views). Nothing is copied at the make or at the call.
//! - **Taken by the first use in queue order.** A command buffer that keeps a tiled texture, as its
//!   encoders name it (`CommandBuffer::keep_texture`, once a command buffer), notes it in the
//!   segment its last event wait opened, its first where it has none: the segments a signal or a
//!   heap placement's check opened since hold commands of the same stretch. As the submit
//!   thread stages that segment, in the device's queue order, it takes the fill of each noted
//!   texture that owes one ([`stage`]) and records the fills into a command buffer of their own
//!   ahead of the segment's, in its submit info, as `crate::alias` records the moves a segment's
//!   checks find owed. A segment is staged only once each of its waits is met, by the host's value
//!   or by a signal submitted earlier on the device's one queue, so the fill runs after them, and
//!   reads the bytes the CPU wrote before the signal. So the first command buffer in queue order
//!   that keeps the texture takes the fill, whether it was encoded before or after another or the
//!   call; one never committed takes nothing.
//! - **From bytes named later.** A texture made with its bytes to come
//!   ([`Device::new_tiled_texture`](crate::Device::new_tiled_texture)) holds them only while it
//!   owes the fill [`Texture::set_tiled_source`](crate::Texture::set_tiled_source) named them for:
//!   as the fill is taken they go to the command buffer it leads, which keeps them until it
//!   retires. A commit is refused while a tiled texture its encoders name was never given any.
//! - **Nothing back.** A GPU write into the texture stays in its image.
//!
//! Each fill is one `vkCmdCopyBufferToImage` of the texture's whole first level from the buffer's
//! own bytes, and, of a texture of more levels, the levels past the first, made at every take as
//! Metal makes them then ([`Lower`]): of a filterable format, one `vkCmdBlitImage` a level with
//! the linear filter, from the level above, as `BlitCommandEncoder::generate_mipmaps` makes them
//! and under its static note (Metal's each a 2x2 mean of the level above, within 1, on the same
//! probe); of an integer format, one `vkCmdBlitImage` a level with the nearest filter, the
//! bottom-right texel of each 2x2 ([`Fill::blit`]), where Metal's is the GPU's own (that pick on
//! one GPU, a rounded mean on another); of `RGB9E5Float`, whose levels Metal leaves to the GPU too, one
//! `vkCmdClearColorImage` of every level past the first to zero. The image moves from the
//! undefined layout as the fill writes every level whole, between a barrier before, one after each
//! blitted level and one after ([`record`]).
//! It is counted in `Metrics::tiled_fills`, its first level's bytes in `Metrics::tiled_fill_bytes`
//! and `Metrics::bytes_copied`. Where the device's Shared memory is not
//! host-coherent, the submission's flush of the Shared memory its command buffers reach covers the
//! buffer, which the command buffer keeping the texture reaches (`crate::coherence`).
//!
//! [`Texture::did_modify_data`]: crate::Texture::did_modify_data
//! [`Texture::replace_region`]: crate::Texture::replace_region

use crate::buffer::BufferObject;
use crate::coherence::Point;
use crate::command::DeviceLoss;
use crate::counters::{home_moves, Counters, Metric};
use crate::device::Core;
use crate::kept::{Kept, Lent};
use crate::pass;
use crate::record::{end_own, staged, Recorder};
use crate::texture::{TextureInner, TextureObject};
use crate::unordered::{IMAGE_ACCESSES, IMAGE_WRITES};
use crate::Buffer;
use ash::vk;
use metal2vulkan::metal::format as formats;
use metal2vulkan::metal::PixelFormat;
use metal2vulkan::pipeline::SampledType;
use std::sync::Arc;

/// How a tiled texture's take makes its levels past the first, by its pixel format alone, on every
/// device ([`Lower::of`]); `Buffer::new_tiled_texture` checks at the make that the device's format
/// query offers what it records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lower {
    /// Each from the one above by a blit with the linear filter, the device's, as
    /// `BlitCommandEncoder::generate_mipmaps` makes them (`PrecisionNote::DeviceFilteredMipmaps`).
    Filtered,
    /// Each from the one above by a blit with the nearest filter, the bottom-right texel of each
    /// 2x2 ([`Fill::blit`], `PrecisionNote::GpuDefinedTiledLevels`).
    Picked,
    /// Each cleared to zero (`PrecisionNote::GpuDefinedTiledLevels`).
    Zeroed,
}

impl Lower {
    /// How a tiled texture of `pixel_format` makes its levels past the first: an integer format's
    /// are picked, as no filter averages integers in a blit; `RGB9E5Float`'s are zero; every other
    /// format's filtered.
    pub(crate) fn of(pixel_format: PixelFormat) -> Lower {
        match formats::sampled_type(pixel_format) {
            _ if pixel_format == PixelFormat::RGB9E5Float => Lower::Zeroed,
            Some(SampledType::Uint | SampledType::Sint | SampledType::Uint64) => Lower::Picked,
            _ => Lower::Filtered,
        }
    }

    /// The filter of the blit that makes a level from the one above.
    fn filter(self) -> vk::Filter {
        match self {
            Lower::Picked => vk::Filter::NEAREST,
            Lower::Filtered | Lower::Zeroed => vk::Filter::LINEAR,
        }
    }
}

/// A tiled texture's fill: the copy of its buffer's bytes into its image's first level, whole,
/// and, of a texture of more levels, each level past the first made at the take ([`Lower`]).
#[derive(Clone, Copy)]
pub(crate) struct Fill {
    pub(crate) image: vk::Image,
    pub(crate) aspects: vk::ImageAspectFlags,
    /// The image's layout outside a fill.
    pub(crate) home: vk::ImageLayout,
    /// The layout a level is written in: the transfer destination layout, or home under unified
    /// image layouts.
    pub(crate) into_layout: vk::ImageLayout,
    /// The layout a level is read in to make the next: the transfer source layout, or home under
    /// unified image layouts.
    pub(crate) from_layout: vk::ImageLayout,
    /// The `VkBuffer` of the buffer's bytes, and the copy's one region, of the first level.
    pub(crate) buffer: vk::Buffer,
    pub(crate) region: vk::BufferImageCopy,
    /// The first level's width and height, and the image's levels.
    pub(crate) extent: [u32; 2],
    pub(crate) levels: u32,
    /// How the levels past the first are made.
    pub(crate) lower: Lower,
    /// The first level's texels' bytes, which the copy takes from the buffer.
    pub(crate) bytes: u64,
}

impl Fill {
    /// The levels the copy and the blits make, each from the one above: every level, or of a
    /// texture whose levels past the first are cleared, the first alone.
    fn chained(&self) -> u32 {
        match self.lower {
            Lower::Zeroed => 1,
            Lower::Filtered | Lower::Picked => self.levels,
        }
    }

    /// A barrier of its image's `levels`, from `old` to `new`.
    fn barrier(
        &self,
        levels: std::ops::Range<u32>,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        let range = vk::ImageSubresourceRange {
            aspect_mask: self.aspects,
            base_mip_level: levels.start,
            level_count: levels.end - levels.start,
            base_array_layer: 0,
            layer_count: 1,
        };
        pass::moved(self.image, range, old, new)
    }

    /// The blit that makes `level` from the one above it, the level whole.
    ///
    /// The source is the level above whole, but of a [`Lower::Picked`] level, along each dimension
    /// the level above holds more than one texel of: there it is the texels from the second to
    /// twice the level's size, `1..2d` of a level `d` texels long. A blit's sample of texel `x` then
    /// lies at `u = 1 + (x + 1/2)(2d - 1)/d = 2x + 2 - (2x + 1)/(2d)`, strictly inside texel
    /// `2x + 1`, so the nearest filter takes the bottom-right texel of each 2x2 on every device,
    /// with no tie left to its rounding: over the whole level above, the sample falls on the corner
    /// the four share, where the device's rounding decides (lavapipe takes either column of a
    /// width that is no power of two). The rounding errors Vulkan allows a blit's coordinates still
    /// apply (its note on `vkCmdBlitImage`); the sample lies at least `1/(2d)` of a texel inside.
    /// An odd level above's last column or row is no texel of any 2x2, as in the plain region.
    fn blit(&self, level: u32) -> vk::ImageBlit {
        let size = |at: u32| self.extent.map(|e| (e >> at).max(1));
        let (above, below) = (size(level - 1), size(level));
        let picked = |axis: usize| self.lower == Lower::Picked && above[axis] > 1;
        // A level's extent is a `u32` the image format query bounds far below 2^31.
        let at = |[x, y]: [u32; 2]| vk::Offset3D {
            x: x as i32,
            y: y as i32,
            z: 0,
        };
        let src_start = std::array::from_fn(|axis| u32::from(picked(axis)));
        let src_end = std::array::from_fn(|axis| match picked(axis) {
            true => 2 * below[axis],
            false => above[axis],
        });
        let end = |offset: vk::Offset3D| vk::Offset3D { z: 1, ..offset };
        let layers = |at: u32| vk::ImageSubresourceLayers {
            aspect_mask: self.aspects,
            mip_level: at,
            base_array_layer: 0,
            layer_count: 1,
        };
        vk::ImageBlit {
            src_subresource: layers(level - 1),
            src_offsets: [at(src_start), end(at(src_end))],
            dst_subresource: layers(level),
            dst_offsets: [vk::Offset3D::default(), end(at(below))],
        }
    }
}

/// Records `fills` into `command`, after every earlier command and before every later one: each
/// image's first level copied from its buffer, and its levels past the first cleared to zero where
/// they are [`Lower::Zeroed`]; then each level past the first of every other made from the one
/// above by one `vkCmdBlitImage` with its filter ([`Lower`]), every fill's level at a time,
/// between a barrier before, one after each blitted level and one after, all counted in `cause`,
/// one of the barrier causes; each fill counted ([`Counters::tiled_filled`]). Nothing where
/// `fills` is empty.
///
/// # Safety
///
/// `command` is recording outside any render pass, nothing in it yet, and it or what it leads keeps
/// each image and buffer until it retires; where an image has more than one level, its format takes
/// the blits of its [`Lower`] (with the linear filter, a filterable one), as its make checked.
pub(crate) unsafe fn record(
    device: &ash::Device,
    command: vk::CommandBuffer,
    fills: &[Fill],
    cause: Metric,
    counters: &Counters,
) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    if fills.is_empty() {
        return;
    }
    let levels = fills.iter().map(Fill::chained).max().unwrap_or(1);
    // Every level is written whole, so each moves from the undefined layout, after every earlier
    // use of the image. Earlier writes of the buffer are visible already: every command buffer ends
    // with a barrier that makes its own so.
    let away: Vec<_> = (fills.iter())
        .map(|fill| {
            fill.barrier(0..fill.levels, vk::ImageLayout::UNDEFINED, fill.into_layout)
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(IMAGE_WRITES)
                .dst_stage_mask(S::COPY | S::BLIT | S::CLEAR)
                .dst_access_mask(A::TRANSFER_WRITE)
        })
        .collect();
    let mut barriers: u64 = 1;
    let mut moved = home_moves(&away);
    // SAFETY: the caller's contract; each region lies in its buffer and image, checked at the
    // texture's creation, and each blit reads one level and writes the next, inside both.
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(&away),
        );
        for fill in fills {
            device.cmd_copy_buffer_to_image(
                command,
                fill.buffer,
                fill.image,
                fill.into_layout,
                &[fill.region],
            );
            counters.tiled_filled(fill.bytes);
            if fill.chained() < fill.levels {
                let zero = vk::ClearColorValue::default();
                let past = [vk::ImageSubresourceRange {
                    aspect_mask: fill.aspects,
                    base_mip_level: 1,
                    level_count: fill.levels - 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }];
                device.cmd_clear_color_image(command, fill.image, fill.into_layout, &zero, &past);
            }
        }
        for level in 1..levels {
            // The level above, written, is read to make this one.
            let above: Vec<_> = (fills.iter())
                .filter(|fill| level < fill.chained())
                .map(|fill| {
                    fill.barrier(level - 1..level, fill.into_layout, fill.from_layout)
                        .src_stage_mask(S::COPY | S::BLIT)
                        .src_access_mask(A::TRANSFER_WRITE)
                        .dst_stage_mask(S::BLIT)
                        .dst_access_mask(A::TRANSFER_READ)
                })
                .collect();
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&above),
            );
            barriers += 1;
            moved += home_moves(&above);
            for fill in fills.iter().filter(|fill| level < fill.chained()) {
                device.cmd_blit_image(
                    command,
                    fill.image,
                    fill.from_layout,
                    fill.image,
                    fill.into_layout,
                    &[fill.blit(level)],
                    fill.lower.filter(),
                );
            }
        }
        // Home: every level read from the layout it was read in, the last blitted and every
        // cleared one from the one it was written in, its writes visible to every later command.
        let back: Vec<_> = (fills.iter())
            .flat_map(|fill| {
                let last = fill.chained() - 1;
                let read = (last > 0).then(|| {
                    fill.barrier(0..last, fill.from_layout, fill.home)
                        .src_stage_mask(S::BLIT)
                        .src_access_mask(A::NONE)
                        .dst_stage_mask(S::ALL_COMMANDS)
                        .dst_access_mask(IMAGE_ACCESSES)
                });
                let written = fill
                    .barrier(last..fill.levels, fill.into_layout, fill.home)
                    .src_stage_mask(S::COPY | S::BLIT | S::CLEAR)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(IMAGE_ACCESSES);
                read.into_iter().chain([written])
            })
            .collect();
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(&back),
        );
        barriers += 1;
        moved += home_moves(&back);
    }
    counters.count_by(cause, barriers);
    counters.count_by(Metric::HomeMoves, moved);
}

/// As the submit thread stages a segment that noted the tiled textures `noted`, kept by its
/// command buffer: the fill of each that owes one, taken now, recorded into a command buffer of
/// `recorder` that goes ahead of the segment's. `None` where none owes one. `kept`, what its
/// command buffer keeps until it retires, takes the buffers named for these fills alone
/// ([`Texture::set_tiled_source`]). It records under the work lock, as [`crate::alias::stage`]
/// does.
///
/// [`Texture::set_tiled_source`]: crate::Texture::set_tiled_source
///
/// Err: the Vulkan call that failed, which loses the device.
pub(crate) fn stage(
    core: &Core,
    recorder: &mut Option<Recorder>,
    kept: &mut Kept<Buffer>,
    noted: &[Arc<TextureInner>],
) -> Result<Option<vk::CommandBuffer>, DeviceLoss> {
    let mut fills = Vec::new();
    for texture in noted {
        let Some((fill, named)) = texture.take_fill() else {
            continue;
        };
        fills.push(fill);
        let Some(buffer) = named else {
            continue;
        };
        // No commit found it among what its command buffer reaches: its bytes, which the CPU may
        // have written until the waits this segment is behind, are flushed here.
        if let Some(coherence) = &core.coherence {
            let range = buffer.shared_range(coherence.atom);
            coherence.flush(core, Point::Reach, range.as_slice());
        }
        // SAFETY: what it lends is not used.
        let _: Lent<Buffer> = unsafe { kept.keep_object(&buffer) };
    }
    if fills.is_empty() {
        return Ok(None);
    }
    let command = staged(core, recorder)?;
    // SAFETY: the command buffer is recording, and only the submit thread has it; the command
    // buffer it leads keeps each texture, which holds its buffer, and each buffer named for a fill,
    // until it retires.
    unsafe {
        record(
            &core.device,
            command,
            &fills,
            Metric::OtherBarriers,
            &core.counters,
        )
    };
    end_own(core, command).map_err(DeviceLoss::of("vkEndCommandBuffer"))?;
    Ok(Some(command))
}

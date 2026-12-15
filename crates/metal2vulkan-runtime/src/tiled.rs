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
//!   segment it is recording, the run of its commands since its last event wait. As the submit
//!   thread stages that segment, in the device's queue order, it takes the fill of each noted
//!   texture that owes one ([`stage`]) and records the fills into a command buffer of their own
//!   ahead of the segment's, in its submit info, as `crate::alias` records the moves a segment's
//!   checks find owed. A segment is staged only once each of its waits is met, by the host's value
//!   or by a signal submitted earlier on the device's one queue, so the fill runs after them, and
//!   reads the bytes the CPU wrote before the signal. So the first command buffer in queue order
//!   that keeps the texture takes the fill, whether it was encoded before or after another or the
//!   call; one never committed takes nothing.
//! - **Nothing back.** A GPU write into the texture stays in its image.
//!
//! Each fill is one `vkCmdCopyBufferToImage` of the texture's whole first level from the buffer's
//! own bytes, and, of a texture of more levels, one `vkCmdBlitImage` a level past the first with
//! the linear filter, from the level above, as `BlitCommandEncoder::generate_mipmaps` makes them
//! and under its static note, as Metal makes them at the take (each a 2x2 mean of the level above,
//! within 1, on the same probe). The image moves from the undefined layout as the fill writes
//! every level whole, between a barrier before, one after each level and one after ([`record`]).
//! It is counted in `Metrics::tiled_fills`, its first level's bytes in `Metrics::tiled_fill_bytes`
//! and `Metrics::bytes_copied`. Where the device's Shared memory is not
//! host-coherent, the submission's flush of the Shared memory its command buffers reach covers the
//! buffer, which the command buffer keeping the texture reaches (`crate::coherence`).
//!
//! [`Texture::did_modify_data`]: crate::Texture::did_modify_data
//! [`Texture::replace_region`]: crate::Texture::replace_region

use crate::command::DeviceLoss;
use crate::counters::{home_moves, Counters, Metric};
use crate::device::Core;
use crate::error::Error;
use crate::record::{end_own, memory_barrier, next_own, Reach, Recorder};
use crate::texture::{TextureInner, TextureObject};
use ash::vk;
use std::sync::Arc;

/// A tiled texture's fill: the copy of its buffer's bytes into its image's first level, whole,
/// and, of a texture of more levels, each level past the first made from the one above it.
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
    /// The first level's texels' bytes, which the copy takes from the buffer.
    pub(crate) bytes: u64,
}

impl Fill {
    /// A barrier of its image's `levels`, from `old` to `new`.
    fn barrier(
        &self,
        levels: std::ops::Range<u32>,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier2<'static> {
        vk::ImageMemoryBarrier2::default()
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: self.aspects,
                base_mip_level: levels.start,
                level_count: levels.end - levels.start,
                base_array_layer: 0,
                layer_count: 1,
            })
    }

    /// The blit that makes `level` from the one above it, each whole.
    fn blit(&self, level: u32) -> vk::ImageBlit {
        let corner = |at: u32| {
            let [width, height] = self.extent.map(|e| (e >> at).max(1));
            // A level's extent is a `u32` the image format query bounds far below 2^31.
            vk::Offset3D {
                x: width as i32,
                y: height as i32,
                z: 1,
            }
        };
        let layers = |at: u32| vk::ImageSubresourceLayers {
            aspect_mask: self.aspects,
            mip_level: at,
            base_array_layer: 0,
            layer_count: 1,
        };
        vk::ImageBlit {
            src_subresource: layers(level - 1),
            src_offsets: [vk::Offset3D::default(), corner(level - 1)],
            dst_subresource: layers(level),
            dst_offsets: [vk::Offset3D::default(), corner(level)],
        }
    }
}

/// Records `fills` into `command`, after every earlier command and before every later one: each
/// image's first level copied from its buffer, then each level past it made from the one above by
/// one `vkCmdBlitImage` with the linear filter, as `BlitCommandEncoder::generate_mipmaps` makes
/// them, every fill's level at a time, between a barrier before, one after each level and one
/// after, all counted in `cause`, one of the barrier causes; each fill counted
/// ([`Counters::tiled_filled`]). Nothing where `fills` is empty.
///
/// # Safety
///
/// `command` is recording outside any render pass, and it or what it leads keeps each image and
/// buffer until it retires; each image's format filters linearly in blits where it has more than
/// one level, as its make checked.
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
    let levels = fills.iter().map(|fill| fill.levels).max().unwrap_or(1);
    // Every level is written whole, so each moves from the undefined layout.
    let away: Vec<_> = (fills.iter())
        .map(|fill| {
            fill.barrier(0..fill.levels, vk::ImageLayout::UNDEFINED, fill.into_layout)
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::COPY | S::BLIT)
                .dst_access_mask(A::TRANSFER_WRITE)
        })
        .collect();
    // Every earlier command runs first, its writes of the buffer visible to the copies and its
    // reads of the image done before they overwrite it.
    let earlier = [memory_barrier(Reach::Commands)];
    let mut barriers: u64 = 1;
    let mut moved = home_moves(&away);
    // SAFETY: the caller's contract; each region lies in its buffer and image, checked at the
    // texture's creation, and each blit reads one level and writes the next, inside both.
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default()
                .memory_barriers(&earlier)
                .image_memory_barriers(&away),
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
        }
        for level in 1..levels {
            // The level above, written, is read to make this one.
            let above: Vec<_> = (fills.iter())
                .filter(|fill| level < fill.levels)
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
            for fill in fills.iter().filter(|fill| level < fill.levels) {
                device.cmd_blit_image(
                    command,
                    fill.image,
                    fill.from_layout,
                    fill.image,
                    fill.into_layout,
                    &[fill.blit(level)],
                    vk::Filter::LINEAR,
                );
            }
        }
        // Home: every level read from the layout it was read in, the last from the one it was
        // written in, its writes visible to every later command.
        let back: Vec<_> = (fills.iter())
            .flat_map(|fill| {
                let last = fill.levels - 1;
                let read = (last > 0).then(|| {
                    fill.barrier(0..last, fill.from_layout, fill.home)
                        .src_stage_mask(S::BLIT)
                        .src_access_mask(A::NONE)
                        .dst_stage_mask(S::ALL_COMMANDS)
                        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
                });
                let written = fill
                    .barrier(last..fill.levels, fill.into_layout, fill.home)
                    .src_stage_mask(S::COPY | S::BLIT)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE);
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
/// `recorder` that goes ahead of the segment's. `None` where none owes one. It records under the
/// work lock, as [`crate::alias::stage`] does.
///
/// Err: the Vulkan call that failed, which loses the device.
pub(crate) fn stage(
    core: &Core,
    recorder: &mut Option<Recorder>,
    noted: &[Arc<TextureInner>],
) -> Result<Option<vk::CommandBuffer>, DeviceLoss> {
    let fills: Vec<Fill> = (noted.iter())
        .filter_map(|texture| texture.take_fill())
        .collect();
    if fills.is_empty() {
        return Ok(None);
    }
    let lost = |error: Error| match error {
        Error::Vulkan { call, result } => DeviceLoss::of(call)(result),
        error => unreachable!("a recorder fails only in a Vulkan call: {error}"),
    };
    let recorder = match recorder {
        Some(recorder) => recorder,
        None => recorder.insert(core.recorders.take(&core.device).map_err(lost)?),
    };
    let command = next_own(core, recorder).map_err(lost)?;
    // SAFETY: the command buffer is recording, and only the submit thread has it; the command
    // buffer it leads keeps each texture, which holds its buffer, until it retires.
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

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
//! Each fill is one `vkCmdCopyBufferToImage` of the texture's whole level from the buffer's own
//! bytes, the image moved from the undefined layout as the copy writes the level whole, between
//! one pair of barriers ([`record`]), counted in `Metrics::tiled_fills`, its bytes in
//! `Metrics::tiled_fill_bytes` and `Metrics::bytes_copied`. Where the device's Shared memory is not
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

/// A tiled texture's fill: the copy of its buffer's bytes into its image's whole level.
#[derive(Clone, Copy)]
pub(crate) struct Fill {
    pub(crate) image: vk::Image,
    pub(crate) aspects: vk::ImageAspectFlags,
    /// The image's layout outside a copy.
    pub(crate) home: vk::ImageLayout,
    /// The layout the copy names the image in: the transfer destination layout, or home under
    /// unified image layouts.
    pub(crate) into_layout: vk::ImageLayout,
    /// The `VkBuffer` of the buffer's bytes, and the copy's one region.
    pub(crate) buffer: vk::Buffer,
    pub(crate) region: vk::BufferImageCopy,
    /// The texels' bytes.
    pub(crate) bytes: u64,
}

/// Records `fills` into `command`, after every earlier command and before every later one, between
/// one pair of barriers counted in `cause`, one of the barrier causes; each fill counted
/// ([`Counters::tiled_filled`]). Nothing where `fills` is empty.
///
/// # Safety
///
/// `command` is recording outside any render pass, and it or what it leads keeps each image and
/// buffer until it retires.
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
    let image = |fill: &Fill, old, new| {
        vk::ImageMemoryBarrier2::default()
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(fill.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: fill.aspects,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
    };
    // The copy writes the level whole, so its move starts from the undefined layout.
    let away: Vec<_> = (fills.iter())
        .map(|fill| {
            image(fill, vk::ImageLayout::UNDEFINED, fill.into_layout)
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(A::TRANSFER_WRITE)
        })
        .collect();
    let back: Vec<_> = (fills.iter())
        .map(|fill| {
            image(fill, fill.into_layout, fill.home)
                .src_stage_mask(S::COPY)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
        })
        .collect();
    // Every earlier command runs first, its writes of the buffer visible to the copies and its
    // reads of the image done before they overwrite it; the copies' writes are visible to every
    // later command.
    let earlier = [memory_barrier(Reach::Commands)];
    // SAFETY: the caller's contract; each region lies in its buffer and image, checked at the
    // texture's creation.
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
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(&back),
        );
    }
    counters.count(cause);
    counters.count(cause);
    counters.count_by(Metric::HomeMoves, home_moves(&away) + home_moves(&back));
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

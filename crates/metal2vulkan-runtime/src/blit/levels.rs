//! `generateMipmapsForTexture:` of a view whose format is not its image's: Vulkan's blit filters
//! an image's own format, so the levels of an sRGB view of a UNORM image, whose texels are encoded,
//! would be means of the codes. Each level is drawn from the one above it by the runtime's own
//! draw (`metal2vulkan::pipeline::own_level_draw`), the source read through the view's element of
//! set 1's sampled-image array, at home, the level written through an attachment view of the
//! view's format: one rendering a slice, a barrier between two levels, as the blit chain has.
//!
//! It takes a view of a 2D texture or 2D array that shaders read, of a format held as it is, read
//! through no swizzle, whose image takes the colour attachment usage: every render target's does,
//! and every other's whose format the device renders at its size (`Plan`'s `resolves`). Any other
//! is [`Gap::MipmapFilter`].

use super::{BlitCommandEncoder, Touched};
use crate::counters::{home_moves, Metric};
use crate::error::{Error, Gap};
use crate::hazard::Access;
use crate::over::Reached;
use crate::render_encoder::record_ycbcr_rendering;
use crate::texture::{Attachment, Texture, TextureObject};
use ash::vk;
use metal2vulkan::metal::format::{self as formats, FormatEmulation};
use metal2vulkan::metal::TextureType;
use metal2vulkan::pipeline::LevelBlock;
use std::sync::Arc;

/// One slice of a level: the view it is drawn through, and its parameter block's address.
struct Slice {
    attachment: Attachment,
    block: u64,
}

/// The parameter block of the draw of slice `slice` of the level `into` texels large, from the
/// level `level` above it, `from` texels large, of the texture's element `element`.
fn block(element: u32, [level, slice]: [u32; 2], from: [u32; 2], into: [u32; 2]) -> Vec<u8> {
    let mut block = vec![0; LevelBlock::BYTES as usize];
    for (at, word) in [
        (LevelBlock::TEXTURE_AT, element),
        (LevelBlock::LEVEL_AT, level),
        (LevelBlock::LAYER_AT, slice),
        (LevelBlock::FROM_AT, from[0]),
        (LevelBlock::FROM_AT + 4, from[1]),
        (LevelBlock::INTO_AT, into[0]),
        (LevelBlock::INTO_AT + 4, into[1]),
    ] {
        block[at as usize..][..4].copy_from_slice(&word.to_le_bytes());
    }
    block
}

impl BlitCommandEncoder {
    /// [`generate_mipmaps`](Self::generate_mipmaps) of a texture of more than one level that the
    /// device's blits do not make: the module docs.
    ///
    /// Err: [`Gap::MipmapFilter`] for one no draw makes either; [`Error::Translation`] or
    /// [`Error::Vulkan`] where the draw's pipeline or a view cannot be made; [`Error::Vulkan`]
    /// where the command buffer cannot record.
    pub(super) fn draw_levels(&mut self, texture: &Texture) -> Result<(), Error> {
        let d = *texture.descriptor();
        let pixel_format = d.pixel_format;
        let refused = Error::Unsupported(Gap::MipmapFilter { pixel_format });
        let arrayed = match d.texture_type {
            TextureType::Type2D => false,
            TextureType::Type2DArray => true,
            _ => return Err(refused),
        };
        let core = Arc::clone(self.parts().0);
        let rendered = (core.format_features(texture.format()).1)
            .contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT);
        if texture.emulation() != FormatEmulation::Direct
            || formats::second_plane(pixel_format).is_some()
            || texture.swizzled()
            || !texture.color_target()
            || !rendered
        {
            return Err(refused);
        }
        let Some(element) = texture.sampled_element()? else {
            return Err(refused);
        };
        let extent = |level: u32| [d.width, d.height].map(|side| (side >> level).max(1));
        // The views, the pipeline and the ring's blocks first: a refusal records nothing.
        let mut drawn = Vec::new();
        for level in 1..d.mipmap_level_count {
            let mut slices = Vec::new();
            for slice in 0..d.array_length {
                slices.push(texture.attachment_view(level, slice, None, 1)?);
            }
            drawn.push(slices);
        }
        let pipeline = core.own.level_draw(&core, (arrayed, texture.format()))?;
        let building = self.building();
        // A segment of its own past a signal, which `touch` marks what the levels do in.
        building.open_segment()?;
        let mut levels = Vec::new();
        for (slices, level) in drawn.into_iter().zip(1..) {
            let (from, into) = (extent(level - 1), extent(level));
            let slices = (slices.into_iter().zip(0..)).map(|(attachment, slice)| {
                let block = block(element, [level - 1, slice], from, into);
                let block = building.write_ring(&block)?;
                Ok(Slice { attachment, block })
            });
            levels.push((into, slices.collect::<Result<Vec<_>, Error>>()?));
        }
        let touched = Touched::Texture(texture, Reached::Texture(texture.object()));
        let command = building.touch(&[(touched, Access::ReadWrite)])?;
        // The attachment layout, or the general one, home, under unified image layouts.
        let target = core.home(vk::ImageLayout::ATTACHMENT_OPTIMAL);
        let whole = |barrier: vk::ImageMemoryBarrier2<'static>| {
            barrier
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        };
        // Every level but the first is written whole, its contents discarded.
        let away = [whole(texture.levels_barrier(
            1..d.mipmap_level_count,
            Some(vk::ImageLayout::UNDEFINED),
            Some(target),
        ))];
        building.order(command, &away, Metric::BlitBarriers);
        let mut moved = home_moves(&away);
        for ((into, slices), level) in levels.into_iter().zip(1..) {
            for Slice { attachment, block } in slices {
                building.hold_attachment_view(&attachment);
                let attachments = [vk::RenderingAttachmentInfo::default()
                    .image_view(attachment.view)
                    .image_layout(target)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                // SAFETY: `command` records outside any rendering; the attachment's level is in
                // `target` since the barrier before the chain; the element holds the texture's
                // view, whose level above is at home, the layout the view is written with: the
                // first level always, another since the barrier behind its draws; the pipeline
                // reads no set 2.
                unsafe {
                    record_ycbcr_rendering(
                        &core,
                        building,
                        command,
                        Some((pipeline, block)),
                        &attachments,
                        into,
                    );
                }
            }
            // The level goes home, where the next one's draws and every later command read it.
            let home = [whole(texture.levels_barrier(
                level..level + 1,
                Some(target),
                None,
            ))];
            building.order(command, &home, Metric::BlitBarriers);
            moved += home_moves(&home);
        }
        building.count_by(Metric::HomeMoves, moved);
        Ok(())
    }
}

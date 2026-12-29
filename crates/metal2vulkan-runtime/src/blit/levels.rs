//! `generateMipmapsForTexture:` of a view whose format is not its image's: Vulkan's blit filters
//! an image's own format, so the levels of an sRGB view of a UNORM image, whose texels are encoded,
//! would be means of the codes. Each level is drawn from the one above it by the runtime's own
//! draw (`metal2vulkan::pipeline::own_level_draw`), the source read through the view's element of
//! set 1's sampled-image array, at home, the level written through an attachment view of the
//! view's format: one rendering a slice, a barrier between two levels, as the blit chain has.
//!
//! A texture the device renders through its word (`metal::format::WordAttachment`) is read as its
//! own format and written as the words of the means, its image's own format, an unsigned integer
//! one, being none a blit filters: a render target, and one of more than one level that shaders
//! read, whose image is one of the word's format for its levels alone (`Plan`'s `levels_word`).
//!
//! The levels of a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture, whose image holds sRGB codes no
//! Vulkan format decodes, are drawn too: the draw decodes and encodes them itself.
//!
//! A cube's faces are read as a 2D array's slices, through a view of the runtime's own in set 1's
//! fetch tail, as Vulkan fetches no texel of a cube. A 3D texture's level is drawn a depth plane at
//! a time.
//!
//! It takes a texture of a format held as it is or of those two, whatever swizzle a shader reads it
//! through, whose image takes the sampled usage and the colour attachment usage: every render
//! target's does, and every other's whose format the device renders at its size, of a 3D texture
//! where it may be viewed in another format (`Plan`'s `resolves`), or renders through its word
//! alone. Any other is [`Gap::MipmapFilter`](crate::Gap::MipmapFilter), and so is one whose own view does not
//! read it, a cube's, a swizzled one or a target shaders do not read, on a device with no fetch
//! tail, or a full one.

use super::{level_size, slices, BlitCommandEncoder, Touched};
use crate::counters::{home_moves, Metric};
use crate::error::Error;
use crate::hazard::Access;
use crate::over::Reached;
use crate::render_encoder::record_ycbcr_rendering;
use crate::texture::{Attachment, Texture, TextureObject};
use ash::vk;
use metal2vulkan::metal::format::{self as formats, FormatEmulation};
use metal2vulkan::metal::TextureType;
use metal2vulkan::pipeline::{LevelBlock, LevelSource, LevelTexels};
use std::sync::Arc;

/// One slice of a level, or one of its depth planes: the view it is drawn through, and its
/// parameter block's address.
struct Slice {
    attachment: Attachment,
    block: u64,
}

/// The parameter block of the draw of slice, or depth plane, `slice` of the level `into` texels
/// large, from the level `level` above it, `from` texels large, of the texture's element `element`.
pub(crate) fn block(
    element: u32,
    [level, slice]: [u32; 2],
    from: [u32; 3],
    into: [u32; 3],
) -> Vec<u8> {
    let mut block = vec![0; LevelBlock::BYTES as usize];
    for (at, word) in [
        (LevelBlock::TEXTURE_AT, element),
        (LevelBlock::LEVEL_AT, level),
        (LevelBlock::LAYER_AT, slice),
        (LevelBlock::FROM_AT, from[0]),
        (LevelBlock::FROM_AT + 4, from[1]),
        (LevelBlock::INTO_AT, into[0]),
        (LevelBlock::INTO_AT + 4, into[1]),
        (LevelBlock::DEPTHS_AT, from[2]),
        (LevelBlock::DEPTHS_AT + 4, into[2]),
    ] {
        block[at as usize..][..4].copy_from_slice(&word.to_le_bytes());
    }
    block
}

impl BlitCommandEncoder {
    /// [`generate_mipmaps`](Self::generate_mipmaps) of a texture of more than one level that the
    /// device's blits do not make: the module docs.
    ///
    /// Err: [`Gap::MipmapFilter`](crate::Gap::MipmapFilter) for one no draw makes either; [`Error::Translation`] or
    /// [`Error::Vulkan`] where the draw's pipeline or a view cannot be made; [`Error::Vulkan`]
    /// where the command buffer cannot record.
    pub(super) fn draw_levels(&mut self, texture: &Texture) -> Result<(), Error> {
        let d = *texture.descriptor();
        let pixel_format = d.pixel_format;
        let refused = crate::blit::unfiltered(&d);
        let source = match d.texture_type {
            TextureType::Type2D => LevelSource::Plane,
            TextureType::Type2DArray | TextureType::Cube | TextureType::CubeArray => {
                LevelSource::Array
            }
            TextureType::Type3D => LevelSource::Volume,
            _ => return Err(refused),
        };
        let core = Arc::clone(self.parts().0);
        let (format, word) = texture.attachment_format();
        let rendered =
            (core.format_features(format).1).contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT);
        let codes = crate::texture::srgb_texels(pixel_format);
        if (texture.emulation() != FormatEmulation::Direct && codes.is_none())
            || formats::second_plane(pixel_format).is_some()
            || !texture.color_target()
            || !rendered
        {
            return Err(refused);
        }
        let texels = match (codes, word) {
            (Some(codes), _) => codes,
            (None, Some(word)) => LevelTexels::Word(word),
            (None, None) => LevelTexels::Format,
        };
        let Some(element) = texture.levels_element()? else {
            return Err(refused);
        };
        let extent = |level: u32| level_size(&d, level);
        // The views, the pipeline and the ring's blocks first: a refusal records nothing.
        let mut drawn = Vec::new();
        for level in 1..d.mipmap_level_count {
            let views = match source {
                LevelSource::Volume => (0..extent(level)[2])
                    .map(|plane| texture.attachment_view(level, 0, Some(plane), 1))
                    .collect::<Result<Vec<_>, Error>>()?,
                _ => (0..slices(&d))
                    .map(|slice| texture.attachment_view(level, slice, None, 1))
                    .collect::<Result<Vec<_>, Error>>()?,
            };
            drawn.push(views);
        }
        let pipeline = core.own.level_draw(&core, (source, format, texels))?;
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
        // The layout the draws read the levels in, home where shaders read the texture.
        let home = texture.home();
        let read = crate::texture::resolved_in(home);
        // Every level but the first is written whole, its contents discarded.
        let away = [
            whole(texture.levels_barrier(
                1..d.mipmap_level_count,
                Some(vk::ImageLayout::UNDEFINED),
                Some(target),
            )),
            whole(texture.levels_barrier(0..1, None, Some(read))),
        ];
        let away = &away[..if read == home { 1 } else { 2 }];
        building.order(command, away, Metric::BlitBarriers);
        let mut moved = home_moves(away);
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
                // view, whose level above is in `read`, the layout the view is written with: the
                // first level since that barrier or always, another since the barrier behind its
                // draws; the pipeline reads no set 2.
                unsafe {
                    record_ycbcr_rendering(
                        &core,
                        building,
                        command,
                        Some((pipeline, block)),
                        &attachments,
                        [into[0], into[1]],
                    );
                }
            }
            // The level goes where the next one's draws read it, home where that is home.
            let there = [whole(texture.levels_barrier(
                level..level + 1,
                Some(target),
                Some(read),
            ))];
            building.order(command, &there, Metric::BlitBarriers);
            moved += home_moves(&there);
        }
        if read != home {
            let back = 0..d.mipmap_level_count;
            let back = [whole(texture.levels_barrier(back, Some(read), None))];
            building.order(command, &back, Metric::BlitBarriers);
            moved += home_moves(&back);
        }
        building.count_by(Metric::HomeMoves, moved);
        Ok(())
    }
}

//! A blit copy between a buffer and the samples of a multisample texture's depth or stencil
//! aspect: `copyFromBuffer:...toTexture:...options:` and `copyFromTexture:...toBuffer:...options:`
//! of a multisample texture, which Vulkan's copy commands do not take (a buffer copy's image is
//! single-sample), recorded as the runtime's own work.
//!
//! Metal's layout, as measured (Apple's documentation says nothing of a multisample texture in
//! either copy): copy unit `i` of a row of the region (a stencil's byte, a 16-bit depth's two) is
//! texel `i / n` of the row, sample `i % n`, for `n` samples, rows `bytesPerRow` apart; the
//! samples outside the region keep what they held, and the copy back out returns the bytes bit for
//! bit (an Apple M3 Max under macOS 27.0.1, a Radeon Pro 5300M and an Intel UHD Graphics 630 under
//! macOS 26.7.1, each plainly and under Metal's API validation layer).
//!
//! - Into the texture: one rendering of the texture's attachment view over the region, loaded and
//!   stored, of the runtime's own draw (`crate::own`), each sample shaded once: its fragment reads
//!   its unit from the buffer at its device address and writes it, a 16-bit depth as `FragDepth`
//!   (`SampleWrite::Depth16`, under [`Texture::SAMPLE_DEPTH_COPY_NOTE`]), a stencil as
//!   `FragStencilRefEXT` where the device exports stencil, and elsewhere bit by bit: one draw that
//!   clears the region's stencil, then one for each of its 8 bits
//!   ([`Metrics::stencil_bit_draws`](crate::Metrics::stencil_bit_draws)), the form a pipeline
//!   state's stencil output takes there.
//! - Into the buffer: one dispatch of the runtime's own kernel (`OwnKernel::SamplesToBytes`), one
//!   invocation a sample, which reads it through the texture's element of set 1's sampled-image
//!   array, its image at home, and stores its unit at its device address.
//!
//! Each copy counts in [`Metrics::sample_copies`](crate::Metrics::sample_copies), and its
//! pipelines, made once a device, in
//! [`Metrics::pipelines_created`](crate::Metrics::pipelines_created).

use super::{BlitCommandEncoder, BlitOption, BufferLayout, Side, Span, TexturePlace};
use crate::buffer::{Buffer, BufferObject};
use crate::counters::{home_moves, Metric};
use crate::error::{Error, Gap, Refusal, TextureBytesCause};
use crate::hazard::Access;
use crate::over::Reached;
use crate::own::DrawKey;
use crate::pipeline::PUSH_STAGES;
use crate::record::{memory_barrier, Reach};
use crate::texture::{place, Attachment, Placed, Region, Texture, TextureObject};
use ash::vk;
use metal2vulkan::metal::format as formats;
use metal2vulkan::metal::TextureType;
use metal2vulkan::pipeline::{OwnKernel, SampleAspect, SampleBytes, SampleWrite};
use std::sync::Arc;

/// A copy between a buffer and a multisample texture's samples, checked.
struct Samples {
    aspect: SampleAspect,
    placed: Placed,
    samples: u32,
    /// The device address of the region's first unit in the buffer.
    first: u64,
    /// The bytes from one row's first unit to the next's.
    row: u32,
    /// The slice in the texture's own view: its element's layer, where the element is arrayed.
    slice: u32,
}

impl Samples {
    /// The parameter block of the runtime's own work over the copy ([`SampleBytes`]): the
    /// texture's element `element` and the bit `bit` in it.
    fn block(&self, element: u32, bit: u32) -> [u8; SampleBytes::BYTES as usize] {
        let mut block = [0; SampleBytes::BYTES as usize];
        let mut put = |at: u32, bytes: &[u8]| {
            block[at as usize..][..bytes.len()].copy_from_slice(bytes);
        };
        put(SampleBytes::ADDRESS_AT, &self.first.to_le_bytes());
        put(SampleBytes::ROW_AT, &self.row.to_le_bytes());
        put(SampleBytes::ORIGIN_AT, &self.placed.origin[0].to_le_bytes());
        put(
            SampleBytes::ORIGIN_AT + 4,
            &self.placed.origin[1].to_le_bytes(),
        );
        put(SampleBytes::WIDTH_AT, &self.placed.size[0].to_le_bytes());
        put(SampleBytes::SAMPLES_AT, &self.samples.to_le_bytes());
        put(SampleBytes::TEXTURE_AT, &element.to_le_bytes());
        put(SampleBytes::BIT_AT, &bit.to_le_bytes());
        put(SampleBytes::LAYER_AT, &self.slice.to_le_bytes());
        put(SampleBytes::HEIGHT_AT, &self.placed.size[1].to_le_bytes());
        block
    }
}

/// The runtime's own work a copy records, its pipeline made.
enum Work {
    /// The kernel into the buffer, and the texture's element it reads.
    Dispatch(vk::Pipeline, u32),
    /// The draw into the texture, its write and the attachment it renders.
    Draw(vk::Pipeline, SampleWrite, Attachment),
}

/// The aspect a copy of `option` moves of a multisample texture of `side`, and the unit it moves
/// a sample as: a plane option's aspect, `None`'s the format's one aspect.
///
/// Err: [`Gap::TextureBytes`] for a plane option of a format without its aspect, `None` of a
/// format of depth and stencil both, a colour format, and a depth but a 16-bit unsigned
/// normalized one.
fn aspect(
    side: &Side<'_>,
    option: BlitOption,
) -> Result<(vk::ImageAspectFlags, SampleAspect), Error> {
    use vk::ImageAspectFlags as A;
    let pixel_format = side.descriptor.pixel_format;
    let refused = |cause| {
        Error::Unsupported(Gap::TextureBytes {
            pixel_format,
            cause,
        })
    };
    let metal = formats::aspects(pixel_format).map(A::from);
    let Some(metal) = metal.filter(|metal| !metal.contains(A::COLOR)) else {
        return Err(refused(TextureBytesCause::Multisample));
    };
    let aspect = match option {
        BlitOption::None if metal == A::DEPTH || metal == A::STENCIL => metal,
        BlitOption::None => return Err(refused(TextureBytesCause::BothAspects)),
        BlitOption::DepthFromDepthStencil => A::DEPTH,
        BlitOption::StencilFromDepthStencil => A::STENCIL,
    };
    if !metal.contains(aspect) {
        return Err(refused(TextureBytesCause::NoSuchAspect));
    }
    match (aspect, side.format) {
        (A::STENCIL, _) => Ok((aspect, SampleAspect::Stencil)),
        (_, vk::Format::D16_UNORM) => Ok((aspect, SampleAspect::Depth16)),
        (_, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT) => {
            Err(refused(TextureBytesCause::MultisampleFloatDepth))
        }
        _ => Err(refused(TextureBytesCause::PackedDepth)),
    }
}

/// Checks a copy of `size` texels at `at` of multisample `texture` and the bytes of `buffer` its
/// `layout` names, of `option`, into the texture where `into_image`: the copy, and for a copy
/// into the buffer the texture's element its kernel reads. `None` where it copies nothing.
///
/// Err: [`Gap::TextureBytes`] as [`aspect`] says; of [`TextureBytesCause::MultisampleUnrendered`]
/// into a texture whose image takes no depth and stencil attachment usage, of
/// [`TextureBytesCause::MultisampleUnread`] out of one with no sampled element, and of
/// [`TextureBytesCause::MultisampleStencilBesideDepth`] out of the stencil of one whose element
/// reads its depth; [`Refusal::TextureRegion`]; [`Refusal::BufferCopyLayout`] for an offset or a
/// row stride that is no whole number of units, a row stride below the region's row, or a region
/// past the buffer's end; [`Refusal::AliasingCopy`] for a texture placed in a heap whose memory
/// meets the region's bytes.
fn check(
    texture: &Texture,
    (at, size): (TexturePlace, [u32; 3]),
    buffer: &Buffer,
    layout: BufferLayout,
    (option, into_image): (BlitOption, bool),
) -> Result<Option<(Samples, Option<u32>)>, Error> {
    use vk::ImageAspectFlags as A;
    let side = Side::of(texture);
    let d = side.descriptor;
    let pixel_format = d.pixel_format;
    let refused = |cause| {
        Error::Unsupported(Gap::TextureBytes {
            pixel_format,
            cause,
        })
    };
    let (vk_aspect, aspect) = aspect(&side, option)?;
    // The texture's element reads its depth where its format has one, else its stencil.
    let metal = formats::aspects(pixel_format).map(A::from);
    let read = match metal.is_some_and(|metal| metal.contains(A::DEPTH)) {
        true => A::DEPTH,
        false => A::STENCIL,
    };
    match into_image {
        true if !texture.depth_stencil_target() => {
            return Err(refused(TextureBytesCause::MultisampleUnrendered))
        }
        true => {}
        false if read != vk_aspect => {
            return Err(refused(TextureBytesCause::MultisampleStencilBesideDepth))
        }
        false if !texture.has_sampled_element() => {
            return Err(refused(TextureBytesCause::MultisampleUnread))
        }
        false => {}
    }
    let mut size = size;
    if size[2] == 0 && d.texture_type != TextureType::Type3D {
        size[2] = 1;
    }
    let region = Region {
        origin: at.origin,
        size,
    };
    let Some(placed) = place(d, side.base, [1, 1], region, at.level, at.slice)? else {
        return Ok(None);
    };
    let BufferLayout {
        offset,
        bytes_per_row,
        bytes_per_image,
    } = layout;
    let len = buffer.length();
    let layout_refused = || {
        Error::Refused(Refusal::BufferCopyLayout {
            offset,
            bytes_per_row,
            bytes_per_image,
            len,
        })
    };
    let unit = u64::from(aspect.unit());
    let samples = d.sample_count;
    let row = u64::from(placed.size[0]) * u64::from(samples) * unit;
    let rows = u64::from(placed.size[1]);
    let stride = match rows {
        1 => row,
        _ => bytes_per_row,
    };
    if offset % unit != 0 || stride % unit != 0 || stride < row {
        return Err(layout_refused());
    }
    let span = (rows - 1)
        .checked_mul(stride)
        .and_then(|span| span.checked_add(row))
        .filter(|span| span.checked_add(offset).is_some_and(|end| end <= len));
    // A row stride past 4 GiB puts a second row past every buffer's end.
    let (Some(span), Ok(row)) = (span, u32::try_from(stride)) else {
        return Err(layout_refused());
    };
    let (vk_buffer, base) = buffer.device_range();
    let bytes = Span {
        buffer: vk_buffer,
        base: base + offset,
        len: span,
    };
    if side.bound.is_some_and(|bound| bound.meets(bytes)) {
        return Err(Error::Refused(Refusal::AliasingCopy { pixel_format }));
    }
    // Allocate any lazy unswizzled fetch-tail slot only after region, layout and alias checks pass.
    let element = match into_image {
        true => None,
        false => Some(
            (texture.sampled_element()?).ok_or(refused(TextureBytesCause::MultisampleUnread))?,
        ),
    };
    let samples = Samples {
        aspect,
        placed,
        samples,
        first: BufferObject::gpu_address(buffer) + offset,
        row,
        slice: at.slice,
    };
    Ok(Some((samples, element)))
}

impl BlitCommandEncoder {
    /// `buffer_copy` of a multisample texture: the module docs.
    ///
    /// Err: as [`check`]; [`Error::Translation`] or [`Error::Vulkan`] where the runtime's own
    /// pipeline cannot be made; [`Error::Vulkan`] where the command buffer cannot record.
    pub(super) fn sample_copy(
        &mut self,
        texture: &Texture,
        (at, size): (TexturePlace, [u32; 3]),
        buffer: &Buffer,
        layout: BufferLayout,
        (option, into_image): (BlitOption, bool),
    ) -> Result<(), Error> {
        let way = (option, into_image);
        let Some((samples, element)) = check(texture, (at, size), buffer, layout, way)? else {
            return Ok(());
        };
        // The pipeline first: a refusal records nothing.
        let core = Arc::clone(self.parts().0);
        let work = match element {
            Some(element) => {
                let texture_type = texture.descriptor().texture_type;
                let kernel = OwnKernel::SamplesToBytes {
                    aspect: samples.aspect,
                    arrayed: texture_type == TextureType::Type2DMultisampleArray,
                };
                Work::Dispatch(core.own.pipeline(&core, kernel)?, element)
            }
            None => {
                let [level, layer] = [samples.placed.level, samples.placed.layer];
                let attachment = texture.attachment_view(level, layer, None, 1)?;
                let write = match samples.aspect {
                    SampleAspect::Depth16 => SampleWrite::Depth16,
                    SampleAspect::Stencil
                        if core.translator.profile().fragment().stencil_export =>
                    {
                        SampleWrite::StencilExport
                    }
                    SampleAspect::Stencil => SampleWrite::StencilBit,
                };
                let key = DrawKey {
                    write,
                    format: attachment.format,
                    samples: attachment.samples,
                };
                Work::Draw(core.own.draw(&core, key)?, write, attachment)
            }
        };
        let building = self.building();
        // The copy's segment marks what it does and takes the copies back owed to it, as a copy
        // command's does (`record_buffer_copies`).
        building.open_segment()?;
        building.keep_texture(texture);
        building.keep(buffer);
        let mut backs = Vec::new();
        building.managed_reach(buffer, &mut backs);
        building.managed_backs(backs)?;
        match into_image {
            true => building.wrote_texture_managed(texture),
            false => building.wrote_managed(buffer),
        }
        let (into, out) = match into_image {
            true => (Access::Write, Access::Read),
            false => (Access::Read, Access::Write),
        };
        if building.aliased() {
            building.places(
                [
                    (texture.object().placement(), into),
                    (buffer.object().placement(), out),
                ]
                .into_iter(),
            )?;
        }
        let overs = match into_image {
            true => [
                (Reached::Texture(texture.object()), Access::ReadWrite),
                (Reached::Buffer(buffer.span()), Access::Read),
            ],
            false => [
                (Reached::Texture(texture.object()), Access::Read),
                (Reached::Buffer(buffer.span()), Access::ReadWrite),
            ],
        };
        building.overs_before(overs, false)?;
        let command = building.ordered_command()?;
        building.overs_after(overs, false);
        let host = match into_image {
            true => texture.host_reads(),
            false => buffer.is_shared(),
        };
        if host {
            building.wrote_host();
        }
        match into_image {
            true => building.wrote_shared_texture(texture),
            false => building.wrote_shared_buffer(buffer),
        }
        let earlier = [memory_barrier(Reach::Commands)];
        let device = &core.device;
        match work {
            Work::Dispatch(pipeline, element) => {
                let placed = building.write_ring_placed(&samples.block(element, 0))?;
                let push = placed.address.to_le_bytes();
                let units = samples.placed.size[0] * samples.samples;
                // SAFETY: the command buffer records outside any rendering and keeps the texture
                // and the buffer until it retires; the pipeline is the device's own kernel, of
                // its layout, its one push field in the layout's push range; its block lies in
                // the ring, which the command buffer keeps; the texture's element is its own,
                // its image at home, the layout the element names; the region lies in the
                // texture and its units in the buffer's device range (`check`).
                unsafe {
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default().memory_barriers(&earlier),
                    );
                    building.bind_compute(&core, command, pipeline);
                    if building.push_needed(&push) {
                        device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
                    }
                    device.cmd_dispatch(
                        command,
                        units.div_ceil(SampleBytes::WORKGROUP),
                        samples.placed.size[1],
                        1,
                    );
                }
                building.count(Metric::BlitBarriers);
                building.barrier(command, Reach::Commands, Metric::BlitBarriers);
            }
            Work::Draw(pipeline, write, attachment) => {
                building.hold_attachment_view(&attachment);
                let stage = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
                let access = vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
                // The attachment layout, or the general one, home, under unified image layouts.
                let layout = core.home(vk::ImageLayout::ATTACHMENT_OPTIMAL);
                let [away, back] = texture.moved(&samples.placed, layout, (stage, access));
                let (away, back) = ([away], [back]);
                // The draw's writes visible to every later command through any resource that
                // shares the texture's memory too, as a copy's are (`close`).
                let written = [vk::MemoryBarrier2::default()
                    .src_stage_mask(stage)
                    .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(
                        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    )];
                // Each draw's bit (8 for none), stencil reference and write mask: for a stencil
                // written by bits the draw that clears it, then one a bit.
                let draws: Vec<(u32, u32, u32)> = match write {
                    SampleWrite::StencilBit => std::iter::once((8, 0, 0xff))
                        .chain((0..8).map(|bit| (bit, 0xff, 1 << bit)))
                        .collect(),
                    _ => vec![(8, 0, 0xff)],
                };
                let mut blocks = Vec::with_capacity(draws.len());
                for &(bit, ..) in &draws {
                    blocks.push(building.write_ring_placed(&samples.block(0, bit))?.address);
                }
                let [x, y, _] = samples.placed.origin;
                let [width, height, _] = samples.placed.size;
                // Inside a level, whose extent the image format query bounds far below 2^31.
                let area = vk::Rect2D {
                    offset: vk::Offset2D {
                        x: x as i32,
                        y: y as i32,
                    },
                    extent: vk::Extent2D { width, height },
                };
                let target = vk::RenderingAttachmentInfo::default()
                    .image_view(attachment.view)
                    .image_layout(layout)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let info = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1);
                let info = match write {
                    SampleWrite::Depth16 => info.depth_attachment(&target),
                    _ => info.stencil_attachment(&target),
                };
                let [level_width, level_height] = attachment.extent;
                let viewport = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: level_width as f32,
                    height: level_height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let faces = vk::StencilFaceFlags::FRONT_AND_BACK;
                // SAFETY: the command buffer records outside any rendering and keeps the texture,
                // its attachment view and the buffer until it retires; the view is of the placed
                // level and layer, every aspect, in `layout` between the barriers, and the render
                // area lies in it; the pipeline is the device's own draw, made for the view's
                // format and samples and the one attachment the rendering sets, of the device's
                // layout, its one push field in the layout's push range; each block lies in the
                // ring, which the command buffer keeps.
                unsafe {
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default()
                            .memory_barriers(&earlier)
                            .image_memory_barriers(&away),
                    );
                    device.cmd_begin_rendering(command, &info);
                    device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    // A program's later draw binds its own pipeline again.
                    building.own_graphics_bound(pipeline);
                    device.cmd_set_viewport(command, 0, &[viewport]);
                    device.cmd_set_scissor(command, 0, &[area]);
                    for (&(_, reference, mask), &block) in draws.iter().zip(&blocks) {
                        if write != SampleWrite::Depth16 {
                            device.cmd_set_stencil_reference(command, faces, reference);
                            device.cmd_set_stencil_write_mask(command, faces, mask);
                        }
                        let push = block.to_le_bytes();
                        if building.push_needed(&push) {
                            device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
                        }
                        device.cmd_draw(command, 3, 1, 0, 0);
                    }
                    device.cmd_end_rendering(command);
                    device.cmd_pipeline_barrier2(
                        command,
                        &vk::DependencyInfo::default()
                            .memory_barriers(&written)
                            .image_memory_barriers(&back),
                    );
                }
                for _ in 1..draws.len() {
                    building.count(Metric::StencilBitDraws);
                }
                building.count(Metric::BlitBarriers);
                building.count(Metric::BlitBarriers);
                building.count_by(Metric::HomeMoves, home_moves(&away) + home_moves(&back));
            }
        }
        building.count(Metric::SampleCopies);
        Ok(())
    }
}

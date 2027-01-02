//! A blit copy between a buffer and the samples of a multisample texture's colour, depth or
//! stencil: `copyFromBuffer:...toTexture:...` and `copyFromTexture:...toBuffer:...` of a
//! multisample texture, with and without options, which Vulkan's copy commands do not take (a
//! buffer copy's image is single-sample), recorded as the runtime's own work.
//!
//! Metal's layout, as measured (Apple's documentation says nothing of a multisample texture in
//! either copy): copy unit `i` of a row of the region (a colour's texel, a stencil's byte, a 16-bit
//! depth's two, a 32-bit float depth's four) is texel `i / n` of the row, sample `i % n`, for `n`
//! samples, rows `bytesPerRow` apart; the samples outside the region keep what they held, and the
//! copy back out returns the bytes bit for bit (depth and stencil: an Apple M3 Max under macOS
//! 27.0.1, a Radeon Pro 5300M and an Intel UHD Graphics 630 under macOS 26.7.1; colour: `R8Uint`
//! and `RGBA8Unorm` at 2 and 4 samples on the Apple M3 Max, the conformance rows
//! `buffer-colour-samples-*`; each plainly and under Metal's API validation layer). A plane option of a colour, which that layer refuses, plain
//! Metal takes as none, and so do these copies.
//!
//! - Into the texture: one rendering of an attachment view of its slice over the region, loaded and
//!   stored, of the runtime's own draw (`crate::own`), each sample shaded once: its fragment reads
//!   its unit from the buffer at its device address and writes it, a colour's texel as unsigned
//!   integers, a 16-bit depth as `FragDepth` (`SampleWrite::Depth16`, under
//!   [`Texture::SAMPLE_DEPTH_COPY_NOTE`]), a 32-bit float depth as the `float` of its bits
//!   (`SampleWrite::Depth32`, under [`Texture::FLOAT_DEPTH_UPLOAD_NOTE`]), a stencil as
//!   `FragStencilRefEXT` where the device exports stencil, and elsewhere bit by bit: one draw that
//!   clears the region's stencil, then one for each of its 8 bits
//!   ([`Metrics::stencil_bit_draws`](crate::Metrics::stencil_bit_draws)), the form a pipeline
//!   state's stencil output takes there.
//! - Into the buffer: one dispatch of the runtime's own kernel (`OwnKernel::SamplesToBytes`), one
//!   invocation a sample, which reads it through an element of set 1's sampled-image array, its
//!   image at home, and stores its unit at its device address. The element of a depth or stencil is
//!   the texture's own, but of the stencil beside a depth: its index's second, which names a view of
//!   the stencil from the first such copy ([`TextureObject::stencil_element`]). A 32-bit float
//!   depth goes out as the bits of the `float` the device's fetch reads.
//! - A colour's draw and kernel take the texture in the unsigned integer format of a texel's bytes
//!   ([`units_format`]), so that no conversion touches a byte. Vulkan views an image so where it is
//!   of that format or was made listing it, as one with `PixelFormatView` usage is, and draws into
//!   it or reads it where its usage takes that ([`TextureObject::units_attachment`],
//!   [`TextureObject::units_element`]). Where the texture's image does not, the region's samples
//!   pass through a texture of the runtime's own, of the image's own format and listing that one,
//!   by the `vkCmdCopyImage` between the two: the texture's format, usage and swizzle decide it, the
//!   same on every device. The copy is between two images of one format, as Intel's driver for
//!   Windows loses the device at one between two (`floor::DriverBug::MultisampleFormatCopy`). A
//!   device whose copy between two images goes by value may write another code of the same value
//!   there ("Known gaps of blit encoders" in docs/runtime/BLIT-ENCODERS.md).
//! - So do a depth's or a stencil's, through a texture of the same format, where the texture's
//!   image takes no attachment usage for the draw or has no element for the kernel: one made without
//!   `RenderTarget` or without `ShaderRead` usage.
//!
//! The host's own copies, `replaceRegion:...` and `getBytes:...` of a multisample texture, whose
//! rows Metal lays out so too (the conformance row `samples-by-the-host`), are these, in a command
//! buffer of the runtime's own the call waits for ([`Texture::replace_samples`],
//! [`Texture::sample_bytes`]).
//!
//! Each copy counts in [`Metrics::sample_copies`](crate::Metrics::sample_copies), and its
//! pipelines, made once a device, in
//! [`Metrics::pipelines_created`](crate::Metrics::pipelines_created).

use super::{
    samples_copied, sides, BlitCommandEncoder, BlitOption, BufferLayout, ImageCopy, Side, Slabs,
    Span, TexturePlace,
};
use crate::bound::Size;
use crate::buffer::{Buffer, BufferObject};
use crate::counters::{home_moves, Metric};
use crate::device::Device;
use crate::error::{Error, Gap, Refusal, TextureBytesCause};
use crate::host_bytes::HostBytes;
use crate::memory::MemoryClass;
use crate::over::Reached;
use crate::own::{sample_write, units_format, DrawKey, SampleRun};
use crate::pipeline::PUSH_STAGES;
use crate::record::{memory_barrier, Reach};
use crate::texture::{place, Attachment, Placed, Region, Texture, TextureObject};
use crate::StorageMode;
use ash::vk;
use metal2vulkan::metal::format as formats;
use metal2vulkan::metal::TextureType;
use metal2vulkan::pipeline::{OwnKernel, SampleAspect, SampleBytes, TexelBytes};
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
        let ([x, y, _], [width, height, _]) = (self.placed.origin, self.placed.size);
        SampleRun {
            address: self.first,
            row: self.row,
            origin: [x, y],
            size: [width, height],
            samples: self.samples,
            element,
            slice: self.slice,
            bit,
        }
        .block()
    }
}

/// How the runtime's own work reaches a multisample texture's samples.
enum SampleWay {
    /// Its kernel reads them through this element of set 1's sampled-image array.
    Read(u32),
    /// Its draw writes them through this attachment.
    Write(Attachment),
}

/// The runtime's own work a copy records, its pipeline made.
enum Work {
    /// The kernel into the buffer, and the texture's element it reads.
    Dispatch(vk::Pipeline, u32),
    /// The draw into the texture, what it is made for and the attachment it renders.
    Draw(vk::Pipeline, DrawKey, Attachment),
}

/// The aspect a copy of `option` moves of a multisample texture of `side`, and the unit it moves
/// a sample as: a plane option's aspect, `None`'s the format's one aspect.
///
/// Err: [`Gap::TextureBytes`] for a plane option of a format without its aspect, `None` of a
/// format of depth and stencil both, a colour texel of two planes or of a length no unsigned
/// integer format has, and a 24-bit depth.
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
    let Some(metal) = formats::aspects(pixel_format).map(A::from) else {
        return Err(refused(TextureBytesCause::Multisample));
    };
    let aspect = match option {
        // Plain Metal copies a colour under a plane option as under none.
        _ if metal == A::COLOR => metal,
        BlitOption::None if metal.as_raw().is_power_of_two() => metal,
        BlitOption::None => return Err(refused(TextureBytesCause::BothAspects)),
        BlitOption::DepthFromDepthStencil => A::DEPTH,
        BlitOption::StencilFromDepthStencil => A::STENCIL,
    };
    if !metal.contains(aspect) {
        return Err(refused(TextureBytesCause::NoSuchAspect));
    }
    match (aspect, side.format) {
        (A::COLOR, format) => {
            let held: metal2vulkan::vk::Format = format.into();
            let texel = (held.block())
                .filter(|_| formats::second_plane(pixel_format).is_none())
                .and_then(|block| TexelBytes::of(block.size))
                .ok_or_else(|| refused(TextureBytesCause::Multisample))?;
            Ok((aspect, SampleAspect::Color(texel)))
        }
        (A::STENCIL, _) => Ok((aspect, SampleAspect::Stencil)),
        (_, vk::Format::D16_UNORM) => Ok((aspect, SampleAspect::Depth16)),
        (_, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT) => {
            Ok((aspect, SampleAspect::Depth32))
        }
        _ => Err(refused(TextureBytesCause::PackedDepth)),
    }
}

/// The refusal of a copy out of `texture`, whose samples the runtime's own kernel has no element to
/// read through.
fn unread(texture: &Texture) -> Error {
    Error::Unsupported(Gap::TextureBytes {
        pixel_format: texture.descriptor().pixel_format,
        cause: TextureBytesCause::MultisampleUnread,
    })
}

/// Checks a copy of `size` texels at `at` of multisample `texture` and the bytes of `buffer` its
/// `layout` names, of `option`, into the texture where `into_image`: the copy, and how its work
/// reaches the samples, no way for a colour whose image has no view in the format of its texel's
/// bytes for that work, into a depth or stencil whose image takes no attachment usage, or out of
/// one with no sampled element. `None` where it copies nothing.
///
/// Err: [`Gap::TextureBytes`] as [`aspect`] says; [`Refusal::TextureRegion`]; [`Refusal::BufferCopyLayout`] for an offset or a row stride that is
/// no whole number of units, a row stride below the region's row, or a region past the buffer's
/// end; [`Refusal::AliasingCopy`] for a texture placed in a heap whose memory meets the region's
/// bytes; [`Error::Vulkan`] where a view of it cannot be made.
fn check(
    texture: &Texture,
    (at, size): (TexturePlace, [u32; 3]),
    buffer: &Buffer,
    layout: BufferLayout,
    (option, into_image): (BlitOption, bool),
) -> Result<Option<(Samples, Option<SampleWay>)>, Error> {
    use vk::ImageAspectFlags as A;
    let side = Side::of(texture);
    let d = side.descriptor;
    let pixel_format = d.pixel_format;
    let (vk_aspect, aspect) = aspect(&side, option)?;
    // The texture's own element reads its depth where its format has one, else its stencil.
    let metal = formats::aspects(pixel_format).map(A::from);
    let beside = vk_aspect == A::STENCIL && metal.is_some_and(|metal| metal.contains(A::DEPTH));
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
    // Any view and any lazy element (the unswizzled fetch tail's, the stencil's), only after the
    // region, layout and alias checks pass.
    let way = match (aspect, into_image) {
        (SampleAspect::Color(texel), true) => texture
            .units_attachment(at.slice, units_format(texel).1)?
            .map(SampleWay::Write),
        (SampleAspect::Color(texel), false) => texture
            .units_element(units_format(texel).1)?
            .map(SampleWay::Read),
        (_, true) if !texture.depth_stencil_target() => None,
        (_, true) => {
            let attachment = texture.attachment_view(at.level, at.slice, None, 1)?;
            Some(SampleWay::Write(attachment))
        }
        (_, false) => {
            let element = match beside {
                true => texture.stencil_element()?,
                false => texture.sampled_element()?,
            };
            element.map(SampleWay::Read)
        }
    };
    let samples = Samples {
        aspect,
        placed,
        samples,
        first: BufferObject::gpu_address(buffer) + offset,
        row,
        slice: at.slice,
    };
    Ok(Some((samples, way)))
}

/// The rows of samples a host's copy moves between its own bytes, rows `stride` apart, and a buffer
/// of the runtime's own, which holds them one after another.
struct HostSamples {
    buffer: Buffer,
    layout: BufferLayout,
    size: [u32; 3],
    at: TexturePlace,
    /// A row's bytes, how many rows, and from one to the next in the host's bytes.
    row: usize,
    rows: usize,
    stride: usize,
}

impl HostSamples {
    /// The copy between `region` of `level` and `slice` of multisample `texture` and `len` bytes
    /// of the host, rows `stride` apart, checked, and its buffer, on a block of its own, which
    /// goes back with it. `None` where it copies nothing.
    ///
    /// Err: [`Refusal::TextureBytesPrivate`]; [`Gap::TextureBytes`] as [`aspect`] says;
    /// [`Refusal::TextureRegion`]; [`Refusal::TextureBytesLayout`]; what [`Device::take_block`]
    /// and [`Device::new_buffer`] return.
    fn checked(
        device: &Device,
        texture: &Texture,
        (region, at): (Region, TexturePlace),
        [len, bytes_per_row, bytes_per_image]: [u64; 3],
    ) -> Result<Option<HostSamples>, Error> {
        let d = texture.descriptor();
        if d.storage_mode == StorageMode::Private || texture.memoryless() {
            return Err(Error::Refused(Refusal::TextureBytesPrivate));
        }
        let side = Side::of(texture);
        let (_, aspect) = aspect(&side, BlitOption::None)?;
        let Some(placed) = place(d, side.base, [1, 1], region, at.level, at.slice)? else {
            return Ok(None);
        };
        let [width, height, _] = placed.size.map(u64::from);
        let row = width * u64::from(d.sample_count) * u64::from(aspect.unit());
        let end = (height - 1)
            .checked_mul(bytes_per_row)
            .and_then(|start| start.checked_add(row));
        if (height > 1 && bytes_per_row < row) || end.is_none_or(|end| end > len) {
            return Err(Error::Refused(Refusal::TextureBytesLayout {
                bytes_per_row,
                bytes_per_image,
                len,
            }));
        }
        let block = device.take_block(MemoryClass::Shared, row * height)?;
        Ok(Some(HostSamples {
            buffer: device.new_buffer(block.id, 0, row * height, None)?,
            layout: BufferLayout {
                offset: 0,
                bytes_per_row: row,
                bytes_per_image: row * height,
            },
            size: placed.size,
            at,
            // Each at most `len`, the bytes of a slice or of memory of one allocation.
            row: row as usize,
            rows: height as usize,
            stride: if height > 1 {
                bytes_per_row as usize
            } else {
                0
            },
        }))
    }

    /// The offset of each row in the host's bytes, in the buffer, and its bytes.
    fn runs(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..self.rows).map(|y| (y * self.stride, y * self.row, self.row))
    }

    /// Where the buffer is mapped.
    fn host(&self) -> *mut u8 {
        let mapped = BufferObject::contents(&self.buffer);
        mapped.expect("a Shared block's buffer is mapped").as_ptr()
    }
}

/// Runs the blit `record` encodes in a command buffer of its own on `device`, and waits for it.
///
/// Err: what `record` returns; [`Error::Vulkan`] where the command buffer cannot be made or
/// submitted, or the device is lost; [`Error::Quiesced`].
fn by_blit(
    device: &Device,
    record: impl FnOnce(&mut BlitCommandEncoder) -> Result<(), Error>,
) -> Result<(), Error> {
    let command_buffer = device.new_command_queue(1)?.command_buffer()?;
    let mut blit = command_buffer.blit_command_encoder()?;
    let recorded = record(&mut blit);
    blit.end_encoding();
    recorded?;
    command_buffer.commit()?;
    command_buffer.wait_until_completed()?;
    device.ran(&command_buffer)
}

impl Texture {
    /// [`Texture::replace_region`] of a multisample texture on `device`, its device.
    ///
    /// Err: as [`HostSamples::checked`], [`BlitCommandEncoder::copy_from_buffer`] and [`by_blit`].
    pub(crate) fn replace_samples(
        &self,
        device: &Device,
        to: (Region, TexturePlace),
        bytes: HostBytes<'_>,
        [bytes_per_row, bytes_per_image]: [u64; 2],
    ) -> Result<(), Error> {
        let layout = [bytes.len() as u64, bytes_per_row, bytes_per_image];
        let Some(moved) = HostSamples::checked(device, self, to, layout)? else {
            return Ok(());
        };
        for (from, to, len) in moved.runs() {
            // SAFETY: `checked` found each row in `bytes`, and the buffer holds every row, mapped,
            // on a block no other call has.
            unsafe { bytes.copy_to(from, moved.host().add(to), len) };
        }
        by_blit(device, |blit| {
            blit.copy_from_buffer(&moved.buffer, moved.layout, moved.size, self, moved.at)
        })
    }

    /// [`Texture::get_bytes`] of a multisample texture on `device`, its device.
    ///
    /// Err: as [`replace_samples`](Self::replace_samples).
    pub(crate) fn sample_bytes(
        &self,
        device: &Device,
        from: (Region, TexturePlace),
        bytes: &mut [u8],
        [bytes_per_row, bytes_per_image]: [u64; 2],
    ) -> Result<(), Error> {
        let layout = [bytes.len() as u64, bytes_per_row, bytes_per_image];
        let Some(moved) = HostSamples::checked(device, self, from, layout)? else {
            return Ok(());
        };
        by_blit(device, |blit| {
            let (at, size) = (moved.at, moved.size);
            blit.copy_from_texture_to_buffer(self, at, size, &moved.buffer, moved.layout)
        })?;
        // SAFETY: `checked` found each row in `bytes`, and the buffer holds every row, mapped, on
        // a block no other call has; the copy into it completed.
        unsafe { crate::readback::texels(moved.host(), bytes, moved.runs()) };
        Ok(())
    }
}

impl BlitCommandEncoder {
    /// `buffer_copy` of a multisample texture: the module docs.
    ///
    /// Err: as [`check`]; where the samples pass through a texture of the runtime's own,
    /// as [`Texture::samples_between`], [`Gap::TextureBytes`] of
    /// [`TextureBytesCause::MultisampleUnread`] out of one where the device has no fetch tail or
    /// it is full, and [`Gap::TextureCopy`] for a stencil the driver copies part of
    /// (`floor::DriverBug::MultisampleStencilCopy`); [`Error::Translation`] or [`Error::Vulkan`] where the runtime's own pipeline
    /// cannot be made; [`Error::Vulkan`] where the command buffer cannot record.
    pub(super) fn sample_copy(
        &mut self,
        texture: &Texture,
        (at, size): (TexturePlace, [u32; 3]),
        buffer: &Buffer,
        layout: BufferLayout,
        (option, into_image): (BlitOption, bool),
    ) -> Result<(), Error> {
        let copied = (option, into_image);
        let Some((samples, way)) = check(texture, (at, size), buffer, layout, copied)? else {
            return Ok(());
        };
        if let Some(way) = way {
            let work = self.sample_work(texture, &samples, way)?;
            return self.record_samples(texture, buffer, (samples, work));
        }
        // Both images and the pipeline first: a refusal records nothing.
        let aspect = match samples.aspect {
            SampleAspect::Color(_) => vk::ImageAspectFlags::COLOR,
            SampleAspect::Stencil => vk::ImageAspectFlags::STENCIL,
            _ => vk::ImageAspectFlags::DEPTH,
        };
        let (region, first) = (samples.placed, TexturePlace::default());
        let between = texture.samples_between(samples.aspect, region.size, into_image)?;
        if between.image_format() != texture.image_format() {
            return Err(unread(texture));
        }
        samples_copied(&self.core, texture, &between)?;
        let Some((samples, way)) = check(&between, (first, region.size), buffer, layout, copied)?
        else {
            return Ok(());
        };
        let way = match way {
            None if !into_image && aspect != vk::ImageAspectFlags::COLOR => {
                between.samples_element(aspect)?.map(SampleWay::Read)
            }
            way => way,
        };
        let way = way.ok_or_else(|| unread(texture))?;
        let work = self.sample_work(&between, &samples, way)?;
        let sides = [(&between, samples.placed), (texture, region)];
        match into_image {
            true => {
                self.record_samples(&between, buffer, (samples, work))?;
                self.copy_samples(sides, aspect)
            }
            false => {
                let [between_side, texture_side] = sides;
                self.copy_samples([texture_side, between_side], aspect)?;
                self.record_samples(&between, buffer, (samples, work))
            }
        }
    }

    /// Records the copy of `aspect` of every sample of the first side's region into the second's, of
    /// colours of one length of texel or of one depth or stencil format.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    fn copy_samples(
        &mut self,
        [(source, from), (destination, to)]: [(&Texture, Placed); 2],
        aspect: vk::ImageAspectFlags,
    ) -> Result<(), Error> {
        let copy = ImageCopy {
            from,
            to,
            aspect,
            shared: false,
            crosses: false,
            slabs: Some(Slabs::whole(from.size)),
        };
        let into = destination.copied_into(&to, copy.aspect);
        let moves = copy.moves(source, destination);
        let commands = copy.regions().map(|region| [region]);
        self.record_texture_copies(source, destination, into, copy.layouts(), &moves, commands)
    }

    /// The work that moves `samples` of `texture` the way `way` says, its pipeline made.
    ///
    /// Err: [`Error::Translation`] or [`Error::Vulkan`] where the pipeline cannot be made.
    fn sample_work(
        &mut self,
        texture: &Texture,
        samples: &Samples,
        way: SampleWay,
    ) -> Result<Work, Error> {
        let core = Arc::clone(self.parts().0);
        match way {
            SampleWay::Read(element) => {
                let texture_type = texture.descriptor().texture_type;
                let kernel = OwnKernel::SamplesToBytes {
                    aspect: samples.aspect,
                    arrayed: texture_type == TextureType::Type2DMultisampleArray,
                };
                Ok(Work::Dispatch(core.own.pipeline(&core, kernel)?, element))
            }
            SampleWay::Write(attachment) => {
                let key = DrawKey {
                    write: sample_write(&core, samples.aspect),
                    format: attachment.format,
                    samples: attachment.samples,
                };
                Ok(Work::Draw(core.own.draw(&core, key)?, key, attachment))
            }
        }
    }

    /// Records `work` over `samples`, between `texture` and `buffer`, and counts the copy.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    fn record_samples(
        &mut self,
        texture: &Texture,
        buffer: &Buffer,
        (samples, work): (Samples, Work),
    ) -> Result<(), Error> {
        let into_image = matches!(work, Work::Draw(..));
        let core = Arc::clone(self.parts().0);
        let building = self.building();
        // A segment of its own past a signal, which `touch` marks what the copy does in.
        building.open_segment()?;
        // The ring's blocks of the kernel, or of each draw, written before anything is marked and
        // before what is owed is paid: the ring may have no more room.
        let blocks: Vec<u64> = match &work {
            Work::Dispatch(_, element) => vec![building.write_ring(&samples.block(*element, 0))?],
            Work::Draw(_, key, _) => (key.draws().iter())
                .map(|&(bit, ..)| building.write_ring(&samples.block(0, bit)))
                .collect::<Result<_, _>>()?,
        };
        let samples_of = (texture, Reached::Texture(texture.object()));
        let command = building.touch(&sides(samples_of, (buffer, None), into_image))?;
        building.wrote_memory();
        let earlier = [memory_barrier(Reach::Commands)];
        let device = &core.device;
        match work {
            Work::Dispatch(pipeline, _) => {
                let push = blocks[0].to_le_bytes();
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
                    building.bind_compute(&core, command, (pipeline, Size::Whole, true));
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
            Work::Draw(pipeline, key, attachment) => {
                let aspect = key.write.aspect();
                let stencil = aspect == SampleAspect::Stencil;
                building.hold_attachment_view(&attachment);
                let (stage, read, write) = match aspect {
                    SampleAspect::Color(_) => (
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_READ,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    ),
                    _ => (
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    ),
                };
                // The attachment layout, or the general one, home, under unified image layouts.
                let layout = core.home(vk::ImageLayout::ATTACHMENT_OPTIMAL);
                let [away, back] = texture.moved(&samples.placed, layout, (stage, read | write));
                let (away, back) = ([away], [back]);
                // The draw's writes visible to every later command through any resource that
                // shares the texture's memory too, as a copy's are (`close`).
                let written = [vk::MemoryBarrier2::default()
                    .src_stage_mask(stage)
                    .src_access_mask(write)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(
                        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    )];
                let draws = key.draws();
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
                let target = [vk::RenderingAttachmentInfo::default()
                    .image_view(attachment.view)
                    .image_layout(layout)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let info = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1);
                let info = match aspect {
                    SampleAspect::Color(_) => info.color_attachments(&target),
                    SampleAspect::Stencil => info.stencil_attachment(&target[0]),
                    _ => info.depth_attachment(&target[0]),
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
                        if stencil {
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

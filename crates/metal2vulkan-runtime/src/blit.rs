//! Blit command encoders: each copy recorded at once into the command buffer's current segment.
//!
//! A copy between textures is one `vkCmdCopyImage` between two barriers. The first moves each
//! texture's level and slice from its home layout to a transfer layout after every earlier command
//! (the destination's from undefined where the copy writes all of it, as a copy from a buffer moves
//! it), and makes every earlier command's writes visible to every later command: it pays the
//! barrier an earlier encoder owed, and the hazard sets start again. The second moves them home
//! once the copy has run, and holds one global memory barrier beside the image barriers, so the
//! copy's writes are visible to every later command through any resource over the same bytes (a
//! heap's aliases), not through the image alone. Under unified image layouts (`Core::home`) each
//! texture stays at home in the general layout, which the copy names, and the two barriers order
//! the copy with no move but the destination's from undefined. Nothing is copied but the region Metal names.
//! A copy of whole slices and levels is one command too, of a region a level, and its two barriers
//! move every slice and level.
//! Regions whose bytes meet, of one level and slice or of two textures in place over one buffer,
//! are the one exception to one command: slabs along one axis, or rows one at a time each cut
//! across, one `vkCmdCopyImage` each, a barrier between two ([`Slabs`]); rows that no such order
//! keeps go through a block of the runtime's own, counted. Memory a
//! texture placed in a heap shares with the other side is an alias of it, which Metal's
//! validation copies between only for entire texture surfaces (`Refusal::AliasingCopy`): whole
//! levels between two heap textures go through a texture of the runtime's own, counted
//! ([`BlitCommandEncoder::copy_through_a_texture`]).
//!
//! A copy between a buffer and a texture is the same: `vkCmdCopyBufferToImage` or
//! `vkCmdCopyImageToBuffer` against the bytes shaders reach (the buffer's range of its block, or a
//! Managed buffer's device copy where it has one), one region per image of
//! the region, between the same two barriers, and in slabs where the region's bytes meet those of
//! the texture in place over them; a write into a Shared buffer is also visible to the host. A
//! mipmap chain ends on the same kind of barrier.
//!
//! A copy between buffers is one `vkCmdCopyBuffer` region between the bytes shaders reach. Copies
//! one after another that write no byte another of them reads or writes run between one pair of
//! barriers ([`CopyRun`]): the first that meets one of them, or any other command, waits for them
//! all. Two ranges meet where they share a byte of one `VkBuffer`. Two blocks imported from one
//! memory are two memories here, as they are in a dispatch's hazards (docs/runtime/MEMORY-GAPS.md).
//!
//! A fill is the commands [`crate::fill::record`] records. Ascending, disjoint fills of one buffer
//! can share their pair of barriers when no alias or texture copies intervene. Adjacent whole-word
//! ranges of the same value are recorded as one fill, and the fill waits in the encoder until the
//! next one cannot extend it, a copy comes, or the encoder ends. The first barrier runs after
//! every earlier command, as a copy's, the second making its writes visible to every later command.
//!
//! The first barrier of any of them is [`Building::order`]'s: after another's second barrier it has
//! nothing to order, and records nothing unless it moves an image. So of N in a row, each run of
//! copies between buffers or of fills one of them, N + 1 barriers are recorded.
//!
//! A synchronize of a Managed buffer with a device copy, or of a texture over one, is one
//! `vkCmdCopyBuffer` of the copy into the consumer's bytes between the same two barriers, which
//! marks the segment so its end reaches the host. Of any other resource it records nothing.
//!
//! A release of an exported block to another API, which Metal has no counterpart of, is one
//! buffer barrier after every earlier command; the barrier that orders it before later commands
//! is owed, as a render pass's is, and the command buffer's end barrier pays it where nothing
//! follows.

use crate::alias::Placement;
use crate::buffer::{Buffer, BufferObject};
use crate::command::{Building, CommandBuffer};
use crate::command_records::CommandRecords;
use crate::command_states::CommandStates;
use crate::copy_out;
use crate::counters::{home_moves, Metric, Site};
use crate::device::Core;
use crate::encoder::{recording, Resource};
use crate::error::{Error, Gap, Limit, Refusal, TextureBytesCause, TwoPlaneGap};
use crate::fence::Fence;
use crate::floor::DriverBug;
use crate::hazard::Access;
use crate::indirect::{command_copy, reset_regions, IndirectCommandBuffer};
use crate::memory::{Block, MemoryClass};
use crate::over::{Reached, Sides, Through};
use crate::pixel_format_info::pixel_format_info;
use crate::render_encoder::InlineBarriers;
use crate::texture::{
    copy_unit, place, slices, CopyUnit, Placed, Region, Rows, Texture, TextureDescriptor,
    TextureObject,
};
use crate::unordered::{name_next_levels, takes_next_level, IMAGE_ACCESSES, IMAGE_WRITES};
use ash::vk;
use metal2vulkan::metal::format::{self as formats, FormatEmulation};
use metal2vulkan::metal::{PixelFormat, TextureType};
use metal2vulkan::pipeline::{PrecisionNote, SampledType};
use std::ops::Range;
use std::sync::Arc;

mod blocks;
pub(crate) mod levels;
mod samples;

/// No Metal counterpart as a type: the slice, mipmap level and origin a blit names in one
/// texture, which Metal's calls take as three arguments (`sourceSlice:sourceLevel:sourceOrigin:`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TexturePlace {
    /// The slice: an array's element, or a cube's face, six a cube; 0 for a texture of one
    /// slice, a 3D texture among them.
    pub slice: u32,
    /// The mipmap level.
    pub level: u32,
    /// The first texel, `[x, y, z]`.
    pub origin: [u32; 3],
}

/// No Metal counterpart as a type: where a texture's region lies in a buffer, which Metal's
/// copies between a buffer and a texture take as three arguments
/// (`sourceOffset:sourceBytesPerRow:sourceBytesPerImage:`, or the destination's).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferLayout {
    /// The region's first byte in the buffer.
    pub offset: u64,
    /// From one row's first byte to the next's: a row of texels, or of blocks of a compressed
    /// format. Unused for a region one row high.
    pub bytes_per_row: u64,
    /// From one image's first byte to the next's, for a region of a 3D texture more than one image
    /// deep; unused for any other.
    pub bytes_per_image: u64,
}

/// `MTLBlitOption`, the option of a copy between a buffer and a texture: which aspect of a depth
/// and stencil format the copy moves. A copy of `None` moves the texture's one aspect. One option
/// a copy, as Metal's validation takes them; Metal's `MTLBlitOptionRowLinearPVRTC` is not offered,
/// the runtime making no PVRTC texture. A plane option of a colour format, which Metal's validation
/// layer refuses, plain Metal ignores and copies the colour (read of an `R8Uint` of one sample and of
/// two on an Apple M3 Max, macOS 27.0.1), and so does the copy here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlitOption {
    /// `MTLBlitOptionNone`.
    #[default]
    None,
    /// `MTLBlitOptionDepthFromDepthStencil`: the depth aspect, its bytes those of the format's
    /// depth alone (4 a texel of `Depth32Float_Stencil8`).
    DepthFromDepthStencil,
    /// `MTLBlitOptionStencilFromDepthStencil`: the stencil aspect, one byte a texel.
    StencilFromDepthStencil,
}

/// The way a copy between a buffer and a texture goes, and the option it takes.
#[derive(Clone, Copy)]
enum Way {
    /// From the buffer into the texture.
    IntoImage(BlitOption),
    /// From the texture into the buffer.
    IntoBuffer(BlitOption),
}

/// `MTLBlitCommandEncoder`: records each copy into its command buffer at once and keeps buffer
/// fills pending until the encoder ends or a copy or a fill that does not extend them comes. The
/// barrier behind copies between buffers waits the same way, until a copy that meets one of them
/// or another command comes: copies apart may run at once.
///
/// A copy runs after every earlier command of its command buffer, and every later command runs
/// after it, with the writes on either side visible across it: a blit needs no hazard tracking of
/// its own and leaves none for the encoders after it. Each texture's level and slice leaves its
/// home layout for the copy and comes back in the same call; no element of set 1 is rewritten.
///
/// Owned: one thread encodes at a time. Dropping it ends it, as
/// [`end_encoding`](Self::end_encoding) does.
pub struct BlitCommandEncoder {
    command_buffer: CommandBuffer,
    /// The device: each call borrows it, taking no reference of its own.
    core: Arc<Core>,
    /// What the command buffer records, held while the encoder is open.
    building: Option<Box<Building>>,
    run: Option<Run>,
}

/// The commands no barrier follows yet: every other command records it first, and the encoder's
/// end. A run of copies into textures' blocks records their unpacks there ([`mod@blocks`]).
enum Run {
    Fills(FillRun),
    Copies(CopyRun),
    Blocks(blocks::BlocksRun),
}

/// Copies between buffers, recorded, that no barrier orders among themselves: each writes no byte
/// another reads or writes.
pub(crate) struct CopyRun {
    pub(crate) command: vk::CommandBuffer,
    /// What the first copy reads and writes.
    first: [Reach; 2],
    /// What they all do, at most [`COPY_REACHES`]; none while the first is alone.
    all: Vec<Reach>,
}

/// The most apart ranges a run of copies holds, reads and writes each their own: one more ends
/// it.
const COPY_REACHES: usize = 32;

/// The bytes `start..end` of `buffer`, which copies read, or write.
#[derive(Clone, Copy)]
pub(crate) struct Reach {
    pub(crate) buffer: vk::Buffer,
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) written: bool,
}

/// What the copy `chunks` between `buffers` reads and what it writes.
fn reaches(buffers: (vk::Buffer, vk::Buffer), chunks: BufferChunks) -> [Reach; 2] {
    [
        (buffers.0, chunks.from, false),
        (buffers.1, chunks.to, true),
    ]
    .map(|(buffer, start, written)| Reach {
        buffer,
        start,
        end: start + chunks.size,
        written,
    })
}

impl CopyRun {
    /// The run of one copy, recorded in `command`, that reaches `sides`.
    pub(crate) fn of(command: vk::CommandBuffer, sides: [Reach; 2]) -> CopyRun {
        CopyRun {
            command,
            first: sides,
            all: Vec::new(),
        }
    }

    /// Whether a copy that reaches `sides` may run at once with those of the run, whose it is from
    /// here on. Not where it writes bytes one of them reads or writes, reads bytes one writes, or
    /// is one range too many.
    pub(crate) fn takes(&mut self, sides: [Reach; 2]) -> bool {
        if self.all.is_empty() {
            self.all.reserve_exact(COPY_REACHES);
            self.all.extend(self.first);
        }
        // The range each side goes on, where the run reached the bytes before it the same way.
        let mut grown = [None; 2];
        for (n, held) in self.all.iter().enumerate() {
            for (side, grown) in sides.iter().zip(&mut grown) {
                if held.buffer != side.buffer {
                    continue;
                }
                if held.start < side.end && side.start < held.end && (held.written || side.written)
                {
                    return false;
                }
                if held.written == side.written && (held.start..=held.end).contains(&side.start) {
                    *grown = Some(n);
                }
            }
        }
        if self.all.len() + grown.iter().filter(|n| n.is_none()).count() > COPY_REACHES {
            return false;
        }
        for (side, grown) in sides.into_iter().zip(grown) {
            match grown {
                Some(n) => self.all[n].end = self.all[n].end.max(side.end),
                None => self.all.push(side),
            }
        }
        true
    }
}

/// The open recording keeps this buffer. Its pending fill is recorded when the next one cannot
/// extend it or the encoder ends.
struct FillRun {
    command: vk::CommandBuffer,
    buffer: vk::Buffer,
    id: u32,
    start: u64,
    end: u64,
    value: u8,
    source: Option<vk::Buffer>,
}

impl FillRun {
    fn record(&self, device: &ash::Device) {
        // SAFETY: the encoder closes the run before changing segments or releasing its
        // transfer destination. Each range passed fill_range. Joining only adjacent whole
        // words preserves the result of zeros_for, whose source lives with the device.
        unsafe {
            crate::fill::record(
                device,
                self.command,
                self.source,
                self.buffer,
                (self.start, self.end),
                self.value,
            );
        }
    }
}

impl CommandBuffer {
    /// `blitCommandEncoder`.
    ///
    /// Err: [`Refusal::Committed`]; [`Refusal::EncoderOpen`] while another encoder of the command
    /// buffer is open.
    pub fn blit_command_encoder(&self) -> Result<BlitCommandEncoder, Error> {
        let mut building = self.open_encoder()?;
        building.shadow_levels = None;
        building.count(Metric::Passes);
        Ok(BlitCommandEncoder {
            command_buffer: self.clone(),
            core: Arc::clone(building.device.core()),
            building: Some(building),
            run: None,
        })
    }
}

impl BlitCommandEncoder {
    /// Records the pending fill and the barrier behind the open run.
    fn finish_run(&mut self) {
        if let Some(run) = self.run.take() {
            let building = self.building.as_deref_mut().expect("an open encoder");
            let command = match run {
                Run::Fills(run) => {
                    run.record(&self.core.device);
                    run.command
                }
                Run::Copies(run) => run.command,
                Run::Blocks(run) => {
                    // SAFETY: as below; the encoder is the recording's, whose command buffer keeps
                    // the images of the textures the run's copies went into.
                    if let Err(error) = unsafe { run.finish(&self.core, building) } {
                        building.fails(&error);
                    }
                    return;
                }
            };
            // SAFETY: parts and end close the run before any other recording or segment change.
            unsafe { close(&self.core, building, command, &[], None) };
        }
    }

    fn building(&mut self) -> &mut Building {
        self.parts().1
    }

    /// Records the executions of dispatches left so far, ahead of what the encoder records next.
    ///
    /// Err: as [`crate::deferred::record`]; [`Error::Vulkan`] where the recording cannot end ahead
    /// of them.
    fn record_deferred(&mut self) -> Result<(), Error> {
        self.building().ends_for_deferred()?;
        let building = self.building.take().expect("an open encoder");
        let (building, recorded) = crate::deferred::record(&self.command_buffer, building);
        self.building = Some(building);
        recorded
    }

    /// The device and the recording, borrowed apart.
    fn parts(&mut self) -> (&Arc<Core>, &mut Building) {
        self.finish_run();
        let building = recording(&mut self.building);
        building.settle_pass();
        (&self.core, building)
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:`
    /// `destinationSlice:destinationLevel:destinationOrigin:`: `size` texels from `from` in
    /// `source` to `to` in `destination`, one `vkCmdCopyImage`. Both textures have one pixel
    /// format and one sample count, as Metal's validation requires; a compressed format's region
    /// is whole blocks or reaches the level's edge on both sides, and whole blocks may end past
    /// the edge inside the level's last block (the one 4 x 4 block of a level of 4 x 2 texels):
    /// plain Metal copies that block whole, and the command's extent stops at the edge, both
    /// sides' at the same one. Where they stop at different ones no one command copies the blocks,
    /// and they go through memory of the runtime's own, by one `vkCmdCopyImageToBuffer` and one
    /// `vkCmdCopyBufferToImage`, counted in
    /// [`Metrics::aside_copies`](crate::Metrics::aside_copies). A region that starts inside the
    /// destination and ends past its edge lands the texels inside it, along each axis, as plain
    /// Metal does where its validation layer stops the call ("(destinationOrigin.y +
    /// destinationSize.height)(2176) must be <= height(2160)."): macOS's viewer of High
    /// Performance Screen Sharing makes such a copy, and a guest's Metal runs without the layer. A
    /// format
    /// of depth and stencil both copies its pixels whole, as Metal's copy takes no plane option: each region of the
    /// command names both aspects. A 3D texture's region one image
    /// deep copies into or out of
    /// a 2D slice, and a 1D texture's row into or out of a row of any other, on a device with
    /// `maintenance5` ([`Gap::TextureCopy`] on one without). A size of 0 on an axis one of the textures lacks (depth on any but a 3D
    /// texture, height on a 1D one) copies one texel there, and a size of 0 on another axis copies
    /// nothing, as plain Metal does where its validation stops the call. Within one level and
    /// slice of one image (the texture into itself, or a texture and its view), regions apart
    /// copy with that subresource in the general layout, and the same region copies nothing and
    /// records no command, every texel already its own. Overlapping regions there, and regions of
    /// two textures in place over one buffer ([`Buffer::new_texture`]) whose bytes meet, which
    /// Metal leaves undefined, copy as if the source were read whole before any texel is written,
    /// the answer an Apple M3 Max gives: in slabs across one axis, each no thicker than the shift
    /// between the regions there (between two textures over one buffer, from each destination
    /// row to each source row on its bytes: in rows along y, in whole texels along x), so that its
    /// two regions share no byte, one `vkCmdCopyImage` a slab and the far end of the shift first,
    /// a barrier between two slabs. The axis is the one of fewest slabs; a shift of one
    /// texel takes one slab a texel. Rows of two textures over one buffer that no cut along one
    /// axis orders (a destination row across the end of its own source row and the start of the
    /// next, or rows of two pitches) go one at a time, each before every row whose source its
    /// destination lies on, and a row that meets its own source is cut across as above. Rows that
    /// no such order keeps (of two pitches that cross: one destination row on a source row before
    /// its own and another on one after its own) go through a block of the runtime's own, and a
    /// whole level into a whole level between two textures placed in a heap
    /// ([`Device::new_heap_texture`](crate::Device::new_heap_texture)) whose memory meets, which
    /// Metal's validation takes as a copy of entire texture surfaces, through a texture of its own:
    /// each is counted in [`Metrics::aside_copies`](crate::Metrics::aside_copies). Two
    /// textures over one buffer whose regions are the same bytes copy nothing, and so does a row
    /// on its own bytes. The command buffer keeps both textures until it retires. A texture
    /// buffer's texels are its buffer's bytes ([`Buffer::new_texture`]): a copy between two
    /// texture buffers, checked as any copy is, copies the region's bytes between their buffers as
    /// [`copy_from_buffer_to_buffer`](Self::copy_from_buffer_to_buffer) does (the same bytes copy
    /// nothing), and one between a texture buffer and another texture copies its row in its
    /// buffer as [`copy_from_buffer`](Self::copy_from_buffer) or
    /// [`copy_from_texture_to_buffer`](Self::copy_from_texture_to_buffer) does. Two textures over
    /// surfaces of two YCbCr planes ([`Buffer::new_ycbcr_texture`]) copy both planes, by a copy
    /// each, their chroma planes the pairs of the region's texels.
    ///
    /// Where either is a texture of `Memoryless` storage, whatever the size, the call records
    /// nothing and answers `Ok`, and the command buffer fails with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource), as
    /// plain Metal's does.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture;
    /// [`Refusal::TextureRegion`] for a level, slice or region outside either texture or off its
    /// format's block grid, but a region past the destination's edge as above; past the source's,
    /// plain Metal repeats the texels of its edge;
    /// [`Refusal::TextureCopyMismatch`]; [`Gap::TextureCopy`]; [`Gap::TextureBytes`] of
    /// [`TextureBytesCause::YCbCrPlanes`] for a region of a texture over two YCbCr planes that
    /// covers a part of a chroma pair's texels; [`Refusal::AliasingCopy`]
    /// for a copy between two textures whose memory meets where one is placed in a heap, but a
    /// whole level's into a whole level, which Metal's validation stops; what making the texture
    /// returns that such a level passes through; with a texture buffer, what those calls refuse;
    /// [`Error::Vulkan`] where the command buffer cannot record.
    pub fn copy_from_texture(
        &mut self,
        source: &Texture,
        from: TexturePlace,
        size: [u32; 3],
        destination: &Texture,
        to: TexturePlace,
    ) -> Result<(), Error> {
        if !source.is_of(&self.core) || !destination.is_of(&self.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        // `MTLResource.h` of memoryless storage: "Blit operations are disallowed".
        if source.memoryless() || destination.memoryless() {
            self.building().invalid_resource();
            return Ok(());
        }
        // A texture buffer's texels are its buffer's bytes: the copy is one of a buffer's bytes.
        let (source_texels, destination_texels) =
            (source.texel_buffer(), destination.texel_buffer());
        if source_texels.is_some() || destination_texels.is_some() {
            return self.texel_texture_copy(
                (source, from, source_texels),
                size,
                (destination, to, destination_texels),
            );
        }
        let same = source.id() == destination.id();
        let sides = (Side::of(source), Side::of(destination));
        if let (None, Some(sides)) = (sides.0.unit, blocks_sides(source, destination)) {
            let copy = texture_copy(&sides.0, from, size, &sides.1, to, same)?;
            return self.blocks_between((source, destination), copy.as_slice(), 1);
        }
        let Some(copy) = texture_copy(&sides.0, from, size, &sides.1, to, same)? else {
            return Ok(());
        };
        let chroma = (
            source.chroma_place(from.origin, copy.from.size)?,
            destination.chroma_place(to.origin, copy.to.size)?,
        );
        if copy.slabs.is_none() && sides.0.rows.is_none() {
            let [from, to] = [(source, from), (destination, to)];
            return self.copy_through_a_texture(from, to, (1, 1));
        }
        self.crosses(&copy, sides.0.descriptor.pixel_format)?;
        // Within one texture the copy reads what it holds, so it owes its copy in.
        let into = match same {
            true => Reached::Texture(destination.object()),
            false => destination.copied_into(&copy.to, copy.aspect),
        };
        let moves = copy.moves(source, destination);
        let whole = copy.from.size != copy.to.size || copy.slabs.is_none();
        if let Some(unit) = sides.0.unit.filter(|_| whole) {
            return self.copy_through_a_block((source, destination), into, &copy, &moves, unit);
        }
        let commands = copy.regions().map(|region| [region]);
        self.record_texture_copies(source, destination, into, copy.layouts(), &moves, commands)?;
        // Two textures held as their planes copy their chroma planes too, as this call does.
        match chroma {
            (Some((source, from, size)), Some((destination, to, _))) => {
                let at = |origin| TexturePlace {
                    slice: 0,
                    level: 0,
                    origin,
                };
                self.copy_from_texture(&source, at(from), size, &destination, at(to))
            }
            _ => Ok(()),
        }
    }

    /// Whether the device copies `copy`, of `pixel_format`, between images of its two textures'
    /// types: one of a 1D image with an image of another type is `vkCmdCopyImage`'s only with
    /// `maintenance5` (`VUID-vkCmdCopyImage-srcImage-07743`).
    ///
    /// Err: [`Gap::TextureCopy`].
    fn crosses(&self, copy: &ImageCopy, pixel_format: PixelFormat) -> Result<(), Error> {
        let maintenance = &self.core.capabilities.features.maintenance5;
        match copy.crosses && maintenance.maintenance5 != vk::TRUE {
            true => Err(Error::Unsupported(Gap::TextureCopy {
                source: pixel_format,
                destination: pixel_format,
            })),
            false => Ok(()),
        }
    }

    /// Copies `slices` slices of `levels` levels, whole, from a texture's place to another's, the
    /// two placed in a heap where their memory meets: out of the source into a texture of the
    /// runtime's own, which the command buffer keeps, and out of it into the destination, so that
    /// every texel is read before any is written. The device lays out each image as it chooses, so
    /// no cut of one copy is known to read no byte it writes
    /// (`VUID-vkCmdCopyImage-pRegions-00124`).
    ///
    /// Err: what making the texture returns, before anything is recorded; as
    /// [`copy_from_texture_slices_and_levels`](Self::copy_from_texture_slices_and_levels).
    fn copy_through_a_texture(
        &mut self,
        (source, from): (&Texture, TexturePlace),
        (destination, to): (&Texture, TexturePlace),
        (slices, levels): (u32, u32),
    ) -> Result<(), Error> {
        let between = source.levels_between(from.level, levels, slices)?;
        let building = self.building();
        building.count(Metric::AsideCopies);
        building.count_by(Metric::AsideCopyBytes, between.memory_bytes());
        self.copy_from_texture_slices_and_levels(
            source,
            from.slice..from.slice + slices,
            from.level..from.level + levels,
            &between,
            0,
            0,
        )?;
        self.copy_from_texture_slices_and_levels(
            &between,
            0..slices,
            0..levels,
            destination,
            to.slice,
            to.level,
        )
    }

    /// Records `copy` of blocks of `unit` between two textures whose places stop at different
    /// edges, which no one `vkCmdCopyImage` extent names, or whose rows meet over one buffer in no
    /// order the slabs keep: every block out of the source into a
    /// Private block the command buffer keeps, and out of it into the destination, a barrier
    /// between the two, between the barriers a copy between two textures has.
    ///
    /// Err: what taking the block returns; [`Error::Vulkan`] where the command buffer cannot
    /// record.
    fn copy_through_a_block(
        &mut self,
        (source, destination): (&Texture, &Texture),
        into: Reached<'_>,
        copy: &ImageCopy,
        moves: &Moves,
        unit: CopyUnit,
    ) -> Result<(), Error> {
        let blocks = blocks(&copy.from, unit);
        let len = blocks.iter().fold(u64::from(unit.bytes), |len, &blocks| {
            len * u64::from(blocks)
        });
        let memory = (self.core).take_memory(MemoryClass::Private, len, Site::PrivateTake)?;
        let block = Arc::new(Block::new(memory, Arc::clone(&self.core)));
        let (through, base) = block.memory.range(0);
        let (core, building) = self.parts();
        let command = building.touch(&[
            (
                Touched::Texture(source, Reached::Texture(source.object())),
                Access::Read,
            ),
            (Touched::Texture(destination, into), Access::Write),
        ])?;
        building.keep_block(&block);
        building.count(Metric::AsideCopies);
        building.count_by(Metric::AsideCopyBytes, len);
        let region = |placed: &Placed| vk::BufferImageCopy {
            buffer_offset: base,
            buffer_row_length: blocks[0] * unit.block[0],
            buffer_image_height: blocks[1] * unit.block[1],
            image_subresource: placed.layers(copy.aspect),
            image_offset: placed.offset(),
            image_extent: placed.extent(),
        };
        let (read, write) = copy.layouts();
        let (away, back) = (moves.away(), moves.back());
        attach_copied(core, building, command, destination, away)?;
        // SAFETY: the command buffer records outside any render pass and keeps both images and
        // the block until it retires; each subresource is in its home layout between commands,
        // and in its copy layout between the barriers; each side's region lies in its image and
        // reaches the edge where it holds no whole block, and its blocks fill the block of memory;
        // the two copies have a barrier between them.
        unsafe {
            building.order(command, away, Metric::BlitBarriers);
            core.device.cmd_copy_image_to_buffer(
                command,
                source.image(),
                source.copy_layout(read),
                through,
                copy_out::regions(&unit, region(&copy.from)).as_slice(),
            );
            staged(core, building, command);
            core.device.cmd_copy_buffer_to_image(
                command,
                through,
                destination.image(),
                destination.copy_layout(write),
                &[region(&copy.to)],
            );
            close(core, building, command, back, destination.levels_alone());
        }
        building.count_by(Metric::HomeMoves, home_moves(away) + home_moves(back));
        Ok(())
    }

    /// Records `commands`, each the regions of one `vkCmdCopyImage` from `source` to
    /// `destination` in the copy's `layouts`, checked, between two barriers: the first after every
    /// earlier command, with `moves` from home, the second with those back, the writes visible to
    /// every later command; and between two commands the barrier of two slabs. `into` is how the
    /// copy reaches the destination.
    ///
    /// Err: [`Gap::TextureCopy`] for the stencil of a multisample texture where the driver copies
    /// part of it (`floor::DriverBug::MultisampleStencilCopy`) and for two multisample images of
    /// two formats of 4 bytes a texel or more on one that loses the device
    /// (`floor::DriverBug::MultisampleFormatCopy`); [`Error::Vulkan`] where the command buffer
    /// cannot record.
    #[inline(always)]
    fn record_texture_copies(
        &mut self,
        source: &Texture,
        destination: &Texture,
        into: Reached<'_>,
        (read, write): (vk::ImageLayout, vk::ImageLayout),
        moves: &Moves,
        commands: impl Iterator<Item = impl AsRef<[vk::ImageCopy]>>,
    ) -> Result<(), Error> {
        let (core, building) = self.parts();
        samples_copied(core, source, destination)?;
        let command = building.touch(&[
            (
                Touched::Texture(source, Reached::Texture(source.object())),
                Access::Read,
            ),
            (Touched::Texture(destination, into), Access::Write),
        ])?;
        let (away, back) = (moves.away(), moves.back());
        attach_copied(core, building, command, destination, away)?;
        let device = &core.device;
        let (named_read, named_write) = (source.copy_layout(read), destination.copy_layout(write));
        // SAFETY: the command buffer records outside any render pass and keeps both images until
        // it retires; each subresource is in its home layout between commands, and in its copy
        // layout between the barriers: subresources of each side, or one in the general layout;
        // each region's two sides share no byte (`texture_copy`), and lie in both.
        unsafe {
            building.order(command, away, Metric::BlitBarriers);
            for (n, regions) in commands.enumerate() {
                if n > 0 {
                    between(core, building, command);
                }
                device.cmd_copy_image(
                    command,
                    source.image(),
                    named_read,
                    destination.image(),
                    named_write,
                    regions.as_ref(),
                );
            }
            close(core, building, command, back, destination.levels_alone());
        }
        building.count_by(Metric::HomeMoves, home_moves(away) + home_moves(back));
        Ok(())
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:`
    /// `sliceCount:levelCount:`: every texel of each of `from_slices` at each of `from_levels` in
    /// `source` to as many slices from `to_slice` and as many levels from `to_level` in
    /// `destination`. A slice is an array's element or a cube's face, six a cube, and a 3D
    /// texture's one slice is its level's whole depth. The ranges' lengths are Metal's two counts.
    /// Each of the levels has one size in both textures, and both have one pixel format and one
    /// sample count, as `MTLBlitCommandEncoder.h` asks. Every slice and level is checked before
    /// any is recorded.
    ///
    /// It is one `vkCmdCopyImage`, a region a level, between the two barriers of
    /// [`copy_from_texture`](Self::copy_from_texture). Within one image (the texture into itself,
    /// or a texture and its view), while two resources of one heap share memory on the device, and
    /// of one level and slice, it is that call for each level and slice. Slices of one texture
    /// onto its own, some of them both read and written, each hold what their source held before
    /// the call, as an Apple M3 Max leaves them.
    ///
    /// No slices or no levels copy nothing, wherever they start and whatever the textures, as
    /// plain Metal does where its validation layer stops the call ("sliceCount must not be 0").
    /// Else, where either is a texture of `Memoryless` storage, the call records nothing and
    /// answers `Ok`, and the command buffer fails with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource).
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture;
    /// [`Refusal::TextureRegion`] for a slice or level past either texture's, which Metal's
    /// validation stops ("sourceSlice(0) + sliceCount(7) must not exceed
    /// sourceTexture.arrayLength(1) x sourceTexture.numFaces(6)");
    /// [`Refusal::TextureCopySize`] for a level of two sizes; [`Refusal::TextureCopyMismatch`] for
    /// two pixel formats or two sample counts; what
    /// [`copy_from_texture`](Self::copy_from_texture) refuses of a whole level into a whole level:
    /// [`Gap::TextureCopy`];
    /// [`Error::Vulkan`] where the command buffer cannot record.
    pub fn copy_from_texture_slices_and_levels(
        &mut self,
        source: &Texture,
        from_slices: Range<u32>,
        from_levels: Range<u32>,
        destination: &Texture,
        to_slice: u32,
        to_level: u32,
    ) -> Result<(), Error> {
        if !source.is_of(&self.core) || !destination.is_of(&self.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if from_slices.is_empty() || from_levels.is_empty() {
            return Ok(());
        }
        if source.memoryless() || destination.memoryless() {
            self.building().invalid_resource();
            return Ok(());
        }
        let slice_count = from_slices.end - from_slices.start;
        let level_count = from_levels.end - from_levels.start;
        let (s, d) = (source.descriptor(), destination.descriptor());
        for (d, slice, level) in [
            (s, from_slices.start, from_levels.start),
            (d, to_slice, to_level),
        ] {
            let last = (
                slice.saturating_add(slice_count - 1),
                level.saturating_add(level_count - 1),
            );
            if last.0 >= slices(d) || last.1 >= d.mipmap_level_count {
                return Err(Error::Refused(Refusal::TextureRegion {
                    level: last.1,
                    slice: last.0,
                }));
            }
        }
        // The places of the call's level `level` and slice `slice`, each counted from its first,
        // and the level's size.
        let places = |level: u32, slice: u32| {
            let at = |slice, level| TexturePlace {
                slice,
                level,
                origin: [0; 3],
            };
            (
                at(from_slices.start + slice, from_levels.start + level),
                level_size(s, from_levels.start + level),
                at(to_slice + slice, to_level + level),
            )
        };
        for level in 0..level_count {
            let (_, size, to) = places(level, 0);
            let into = level_size(d, to.level);
            if size != into {
                return Err(Error::Refused(Refusal::TextureCopySize {
                    source: size,
                    destination: into,
                }));
            }
        }
        if (slice_count, level_count) == (1, 1) {
            let (from, size, to) = places(0, 0);
            return self.copy_from_texture(source, from, size, destination, to);
        }
        let same = source.id() == destination.id();
        let (sides, blocks) = match blocks_sides(source, destination) {
            Some(sides) => (sides, true),
            None => ((Side::of(source), Side::of(destination)), false),
        };
        // Each level's copy, of its first slice: the others lie past it in both textures. A level
        // and slice onto itself is none.
        let mut copies = Vec::with_capacity(level_count as usize);
        for level in 0..level_count {
            let (from, size, to) = places(level, 0);
            copies.extend(texture_copy(&sides.0, from, size, &sides.1, to, same)?);
        }
        if blocks {
            return self.blocks_between((source, destination), &copies, slice_count);
        }
        let Some(first) = copies.first() else {
            return Ok(());
        };
        self.crosses(first, sides.0.descriptor.pixel_format)?;
        // Two textures of one heap's bytes meet at every level: all are read before any is
        // written.
        if first.slabs.is_none() {
            let (from, _, to) = places(0, 0);
            let sides = [(source, from), (destination, to)];
            return self.copy_through_a_texture(sides[0], sides[1], (slice_count, level_count));
        }
        // A copy of each level and slice: within one image, where one barrier would move a slice
        // both read and written to two layouts, and, for a texture of a heap, while heap resources
        // share memory, where each copy marks its own use of it (`crate::alias`).
        let placed = [source, destination]
            .into_iter()
            .any(|texture| TextureObject::object(texture).placement().is_some());
        if same || placed && self.building().aliased() {
            // One image's slices onto its own: the last first where they move up, so that none is
            // written before it is read.
            let up = same && first.to.layer > first.from.layer;
            for level in 0..level_count {
                for slice in 0..slice_count {
                    let slice = if up { slice_count - 1 - slice } else { slice };
                    let (from, size, to) = places(level, slice);
                    self.copy_from_texture(source, from, size, destination, to)?;
                }
            }
            return Ok(());
        }
        // One region a level, of every slice; each level is copied whole, so the first's moves
        // are every level's. A texture over a buffer has one level and one slice, copied above.
        let regions: Vec<vk::ImageCopy> = (copies.iter())
            .flat_map(ImageCopy::regions)
            .map(|mut region| {
                region.src_subresource.layer_count = slice_count;
                region.dst_subresource.layer_count = slice_count;
                region
            })
            .collect();
        let moves = (first.moves(source, destination)).over(level_count, slice_count);
        let into = Reached::Texture(destination.object());
        let commands = std::iter::once(regions);
        self.record_texture_copies(source, destination, into, first.layouts(), &moves, commands)
    }

    /// `copyFromTexture:toTexture:`: "as many whole surfaces as possible between textures", as
    /// `MTLBlitCommandEncoder.h` computes them. The two textures' levels pair from the first level
    /// of one and the level of the other that has its size, down to the last level both have; their
    /// slices pair from the first, down to the fewer slices of the two, a cube's six faces among
    /// them (an Apple M3 Max copies all six, though the header counts `arrayLength`: probe
    /// `whole_surface_copies.m` in the conformance crate). Then it is
    /// [`copy_from_texture_slices_and_levels`](Self::copy_from_texture_slices_and_levels) of those.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture; [`Refusal::TextureCopySize`]
    /// where neither texture has a level of the other's first level's size; what that call
    /// refuses.
    pub fn copy_from_texture_to_texture(
        &mut self,
        source: &Texture,
        destination: &Texture,
    ) -> Result<(), Error> {
        if !source.is_of(&self.core) || !destination.is_of(&self.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let (s, d) = (source.descriptor(), destination.descriptor());
        let Some((from, to)) = paired_levels(s, d) else {
            return Err(Error::Refused(Refusal::TextureCopySize {
                source: level_size(s, 0),
                destination: level_size(d, 0),
            }));
        };
        let levels = (s.mipmap_level_count - from).min(d.mipmap_level_count - to);
        let shared = slices(s).min(slices(d));
        self.copy_from_texture_slices_and_levels(
            source,
            0..shared,
            from..from + levels,
            destination,
            0,
            to,
        )
    }

    /// [`copy_from_texture`](Self::copy_from_texture) with a texture buffer on either side, whose
    /// texels are the bytes of its buffer (each side's [`Texture::texel_buffer`]: its buffer and
    /// its first texel's offset there): checked as Metal checks any copy (one pixel format and one
    /// sample count, the region inside each texture's level and slice), then between two texture
    /// buffers the region's bytes copied as
    /// [`copy_from_buffer_to_buffer`](Self::copy_from_buffer_to_buffer) copies them (the same
    /// bytes copy nothing), and between a texture buffer and another texture as
    /// [`copy_from_buffer`](Self::copy_from_buffer) or
    /// [`copy_from_texture_to_buffer`](Self::copy_from_texture_to_buffer) copies the texture
    /// buffer's one row in its buffer. The command buffer keeps both textures.
    fn texel_texture_copy(
        &mut self,
        (source, from, source_texels): TexelSide<'_>,
        size: [u32; 3],
        (destination, to, destination_texels): TexelSide<'_>,
    ) -> Result<(), Error> {
        let (s, d) = (source.descriptor(), destination.descriptor());
        if s.pixel_format != d.pixel_format || s.sample_count != d.sample_count {
            return Err(Error::Refused(Refusal::TextureCopyMismatch {
                source: s.pixel_format,
                destination: d.pixel_format,
            }));
        }
        let one_d = matches!(
            s.texture_type,
            TextureType::Type1D | TextureType::Type1DArray
        );
        let three_d = |d: &TextureDescriptor| d.texture_type == TextureType::Type3D;
        let mut size = size;
        if size[1] == 0 && one_d {
            size[1] = 1;
        }
        if size[2] == 0 && !(three_d(s) && three_d(d)) {
            size[2] = 1;
        }
        // A texture buffer's region in its one row: its first byte in its buffer and its bytes.
        let row = |texture: &Texture, at: TexturePlace, first: u64| -> Result<_, Error> {
            let region = Region {
                origin: at.origin,
                size,
            };
            let placed = place(
                texture.descriptor(),
                [0, 0],
                [1, 1],
                region,
                at.level,
                at.slice,
            )?;
            // A texture buffer's format is one color texel an element (`texel_form`).
            let bytes = texture.texel_bytes();
            Ok(placed.map(|placed| {
                let start = first + u64::from(placed.origin[0]) * bytes;
                (start, u64::from(placed.size[0]) * bytes)
            }))
        };
        let layout = |offset: u64, len: u64| BufferLayout {
            offset,
            bytes_per_row: len,
            bytes_per_image: 0,
        };
        match (source_texels, destination_texels) {
            (Some((bytes_from, first_from)), Some((bytes_to, first_to))) => {
                let regions = (
                    row(source, from, first_from)?,
                    row(destination, to, first_to)?,
                );
                let (Some((start_from, len)), Some((start_to, _))) = regions else {
                    return Ok(());
                };
                self.copy_from_buffer_to_buffer(&bytes_from, start_from, &bytes_to, start_to, len)?;
            }
            (Some((bytes, first)), None) => {
                let Some((start, len)) = row(source, from, first)? else {
                    return Ok(());
                };
                self.copy_from_buffer(&bytes, layout(start, len), size, destination, to)?;
            }
            (None, Some((bytes, first))) => {
                let Some((start, len)) = row(destination, to, first)? else {
                    return Ok(());
                };
                self.copy_from_texture_to_buffer(source, from, size, &bytes, layout(start, len))?;
            }
            // Two images: the caller copies them, and sends none here.
            (None, None) => return Ok(()),
        }
        let building = self.building();
        building.keep_texture(source);
        building.keep_texture(destination);
        Ok(())
    }

    /// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:`
    /// `toTexture:destinationSlice:destinationLevel:destinationOrigin:`: `size` texels from
    /// `source`, laid out as `layout` says, to `to` in `destination`, one
    /// `vkCmdCopyBufferToImage` a 3D region's image. The options form with no option is this
    /// call. Sizes of 0 copy as [`copy_from_texture`](Self::copy_from_texture)'s do, and a
    /// compressed region takes whole blocks ending inside the level's last block as its does.
    /// Metal's validation layer stops this call's (`(destinationOrigin.y + sourceSize.height)(4)
    /// must be <= height(2)` at a level of 4 x 2) and plain Metal copies the block; a guest's
    /// Metal runs without the layer, so the runtime does what plain Metal does. The command
    /// buffer keeps the texture and the buffer until it retires. A Managed buffer's bytes here are
    /// those shaders reach: its device copy, where the device keeps one. A texture in place over
    /// those bytes ([`Buffer::new_texture`]) whose rows meet the region's, which Metal leaves
    /// undefined, copies as [`copy_from_texture`](Self::copy_from_texture) copies two textures over
    /// one buffer whose bytes meet: in slabs, or rows one at a time, as from the source before the
    /// copy; the region on its own texels copies nothing. Into a 32-bit float depth it carries
    /// [`Texture::FLOAT_DEPTH_UPLOAD_NOTE`]. The part of a region that lies in the buffer where no
    /// Vulkan copy command reaches it, which Metal copies as any other, goes through memory of the
    /// runtime's own, counted in [`Metrics::aside_copies`](crate::Metrics::aside_copies). A texture
    /// buffer's texels are its buffer's bytes
    /// ([`Buffer::new_texture`]): a copy into one, checked as any texture's copy is, is the
    /// region's bytes copied into that buffer as
    /// [`copy_from_buffer_to_buffer`](Self::copy_from_buffer_to_buffer) copies them.
    ///
    /// A texture of `Memoryless` storage, whatever the size, records nothing, answers `Ok`, and
    /// fails the command buffer with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource), as
    /// plain Metal's does.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's buffer or texture;
    /// [`Refusal::TextureRegion`]; [`Refusal::BufferCopyLayout`] for a layout Metal's validation
    /// stops; [`Gap::TextureBytes`]; [`Refusal::AliasingCopy`] for a texture placed in a heap whose
    /// memory meets the region's bytes, as Metal's validation stops a copy between a buffer and a texture that
    /// alias in a placement heap;
    /// for a texture buffer, what the copy between buffers refuses;
    /// [`Error::Vulkan`] where the command buffer cannot record.
    pub fn copy_from_buffer(
        &mut self,
        source: &Buffer,
        layout: BufferLayout,
        size: [u32; 3],
        destination: &Texture,
        to: TexturePlace,
    ) -> Result<(), Error> {
        let option = BlitOption::None;
        self.copy_from_buffer_with_options(source, layout, size, destination, to, option)
    }

    /// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:`
    /// `toTexture:destinationSlice:destinationLevel:destinationOrigin:options:`: as
    /// [`copy_from_buffer`](Self::copy_from_buffer), into the aspect `option` names, one
    /// `vkCmdCopyBufferToImage` region of that aspect alone. Metal takes a plane option of a
    /// format of depth and stencil both, and of a format of the option's aspect alone. Into a
    /// 32-bit float depth, a multisample one too, it carries [`Texture::FLOAT_DEPTH_UPLOAD_NOTE`].
    ///
    /// Into a multisample texture's colour, stencil or depth, which no copy command takes,
    /// it is the runtime's own draw into each sample of the region: unit `i` of a row (a colour's
    /// texel, a stencil's byte, a depth's two or four) is sample `i % n` of texel `i / n`, for `n`
    /// samples, rows `bytesPerRow` apart, the layout Metal's copy was measured to take (Apple's
    /// documentation says nothing of it); samples outside the region keep theirs. A colour is moved
    /// as its bytes, through a texture of the runtime's own where the image has no view as unsigned
    /// integers of them ("Known gaps of blit encoders" in docs/runtime/BLIT-ENCODERS.md name what
    /// that costs, and what a device's own copy may change). Into a 16-bit depth it carries
    /// [`Texture::SAMPLE_DEPTH_COPY_NOTE`]. On a device without `VK_EXT_shader_stencil_export` the
    /// stencil is drawn 9 times, counted in
    /// [`Metrics::stencil_bit_draws`](crate::Metrics::stencil_bit_draws); each such copy counts in
    /// [`Metrics::sample_copies`](crate::Metrics::sample_copies).
    ///
    /// Err: as [`copy_from_buffer`](Self::copy_from_buffer)'s; [`Gap::TextureBytes`] for a plane
    /// option of a depth or stencil format without its aspect, for `None` of a format of depth and stencil both,
    /// and of a multisample texture for a colour held in two planes and a 24-bit depth (its
    /// [`TextureBytesCause`]); for a texture between, what
    /// [`Device::new_texture_for_views`](crate::Device::new_texture_for_views) refuses of it;
    /// [`Error::Translation`] or [`Error::Vulkan`] where the runtime's own draw cannot be made.
    pub fn copy_from_buffer_with_options(
        &mut self,
        source: &Buffer,
        layout: BufferLayout,
        size: [u32; 3],
        destination: &Texture,
        to: TexturePlace,
        option: BlitOption,
    ) -> Result<(), Error> {
        let way = Way::IntoImage(option);
        self.buffer_copy(destination, to, size, source, layout, way)
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:`
    /// `destinationOffset:destinationBytesPerRow:destinationBytesPerImage:`: `size` texels at
    /// `from` in `source` to `destination`, laid out as `layout` says, one
    /// `vkCmdCopyImageToBuffer` a 3D region's image. The options form with no option is this
    /// call. Bytes between the region's rows and images are kept. Sizes of 0 copy as
    /// [`copy_from_texture`](Self::copy_from_texture)'s do. The command buffer keeps the texture
    /// and the buffer until it retires. Out of a texture buffer it is the region's bytes copied
    /// out of its buffer, as [`copy_from_buffer`](Self::copy_from_buffer) copies into one.
    ///
    /// Err: as [`copy_from_buffer`](Self::copy_from_buffer)'s.
    pub fn copy_from_texture_to_buffer(
        &mut self,
        source: &Texture,
        from: TexturePlace,
        size: [u32; 3],
        destination: &Buffer,
        layout: BufferLayout,
    ) -> Result<(), Error> {
        let option = BlitOption::None;
        self.copy_from_texture_to_buffer_with_options(
            source,
            from,
            size,
            destination,
            layout,
            option,
        )
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:`
    /// `destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:`: as
    /// [`copy_from_texture_to_buffer`](Self::copy_from_texture_to_buffer), out of the aspect
    /// `option` names, one `vkCmdCopyImageToBuffer` region of that aspect alone, as
    /// [`copy_from_buffer_with_options`](Self::copy_from_buffer_with_options) takes it. Out of a
    /// multisample texture's colour, stencil, 16-bit depth or 32-bit float depth it is one dispatch
    /// of the runtime's own kernel, which reads each sample of the region through an element of set 1's
    /// sampled-image array and stores it in the layout
    /// [`copy_from_buffer_with_options`](Self::copy_from_buffer_with_options) reads, a 16-bit
    /// depth as the code nearest its value, a 32-bit float depth as its four bytes, counted in
    /// [`Metrics::sample_copies`](crate::Metrics::sample_copies).
    ///
    /// Err: as [`copy_from_buffer_with_options`](Self::copy_from_buffer_with_options)'s, and of a
    /// multisample texture whose samples the device has no element for
    /// ([`TextureBytesCause::MultisampleUnread`]).
    pub fn copy_from_texture_to_buffer_with_options(
        &mut self,
        source: &Texture,
        from: TexturePlace,
        size: [u32; 3],
        destination: &Buffer,
        layout: BufferLayout,
        option: BlitOption,
    ) -> Result<(), Error> {
        let way = Way::IntoBuffer(option);
        self.buffer_copy(source, from, size, destination, layout, way)
    }

    /// `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`: `size` bytes at
    /// `source_offset` in `source` to `destination_offset` in `destination`, one
    /// `vkCmdCopyBuffer` region between the bytes shaders reach (a Managed buffer's device copy,
    /// where the device keeps one), between a fill's two barriers. A size of 0 copies nothing. The
    /// command buffer keeps both buffers until it retires. Any offsets and any size copy, each byte
    /// of the range and no other, as plain Metal's copy does on macOS though its documentation
    /// asks for multiples of 4 there.
    ///
    /// Ranges whose bytes meet, of one buffer or of two (placed over each other in a heap,
    /// [`Device::new_heap_buffer`](crate::Device::new_heap_buffer), or in one block), leave the
    /// source's bytes from before the copy, as memmove does and an Apple M3 Max does. Apple's page
    /// allows one buffer only "if size is less than the distance between sourceOffset and
    /// destinationOffset", yet Metal runs the copy, its validation layer on as well; two buffers
    /// are aliases, which that layer copies between. The copy goes in chunks no longer than the shift
    /// between the two ranges, one `vkCmdCopyBuffer` a chunk, the chunk at the end the shift points
    /// to first, a barrier between two; a shift of `n` bytes takes `size / n` commands, rounded up,
    /// 65,536 at most. The same bytes copy nothing.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's buffer; [`Refusal::BufferCopyRange`] for
    /// a range past either buffer's end; [`Limit::OverlappingCopy`] for ranges that meet so closely
    /// that the copy takes more than 65,536 commands;
    /// [`Error::Vulkan`] where the command buffer cannot record.
    pub fn copy_from_buffer_to_buffer(
        &mut self,
        source: &Buffer,
        source_offset: u64,
        destination: &Buffer,
        destination_offset: u64,
        size: u64,
    ) -> Result<(), Error> {
        let core = &self.core;
        if !source.is_of(core) || !destination.is_of(core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        // A Managed buffer's GPU side is its device copy, where it has one.
        let span = |buffer: &Buffer| {
            let (buffer_of, base) = buffer.device_range();
            Span {
                buffer: buffer_of,
                base,
                len: buffer.length(),
            }
        };
        let (from, to) = (span(source), span(destination));
        let Some(chunks) = buffer_to_buffer(from, source_offset, to, destination_offset, size)?
        else {
            return Ok(());
        };
        let sides = reaches((from.buffer, to.buffer), chunks);
        // SAFETY: as below.
        if unsafe { self.copy_ahead(source, destination, &sides, chunks) }? {
            return Ok(());
        }
        // SAFETY: as below.
        if unsafe { self.copy_beside(source, destination, &sides, chunks) } {
            return Ok(());
        }
        // SAFETY: each chunk's region lies in each buffer's device range and its source and
        // destination share no byte (`buffer_to_buffer`).
        unsafe { self.copy_into(Some(source), destination, &sides, chunks) }
    }

    /// Records the copy `chunks` from `source` to `destination`, which reaches `sides` of them,
    /// ahead of the segment, where an earlier render encoder's rendering is open and the copy's
    /// order among the segment's commands does not matter (`crate::joined`), so that the rendering
    /// goes on: whether it did. Not a copy that takes more than one command.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer it goes in cannot begin.
    ///
    /// # Safety
    ///
    /// As [`copy_into`](Self::copy_into).
    unsafe fn copy_ahead(
        &mut self,
        source: &Buffer,
        destination: &Buffer,
        sides: &[Reach; 2],
        chunks: BufferChunks,
    ) -> Result<bool, Error> {
        let building = recording(&mut self.building);
        if building.open_pass.is_none() || self.run.is_some() || chunks.chunk != chunks.size {
            return Ok(false);
        }
        let Some(command) = building.goes_ahead(source, destination, *sides)? else {
            return Ok(false);
        };
        for region in chunks.regions() {
            // SAFETY: the command buffer records copies alone and its commands keep both buffers
            // until they retire; the rest is the caller's.
            unsafe {
                (self.core.device).cmd_copy_buffer(
                    command,
                    sides[0].buffer,
                    sides[1].buffer,
                    &[region],
                );
            }
        }
        Ok(true)
    }

    /// Records the copy `chunks` from `source` to `destination`, which reaches `sides` of them,
    /// into the open run of copies, with no barrier, where it may run at once with them
    /// ([`CopyRun::takes`]); false, and nothing is recorded, where it may not, where it takes more
    /// than one command, and where a texture over a buffer or a heap's alias may need commands of
    /// its own first, which [`copy_into`](Self::copy_into) records. What a run's first copy did
    /// for the segment holds for this one.
    ///
    /// # Safety
    ///
    /// As [`copy_into`](Self::copy_into).
    unsafe fn copy_beside(
        &mut self,
        source: &Buffer,
        destination: &Buffer,
        sides: &[Reach; 2],
        chunks: BufferChunks,
    ) -> bool {
        let Some(Run::Copies(run)) = &mut self.run else {
            return false;
        };
        let building = self.building.as_deref_mut().expect("an open encoder");
        let apart = chunks.chunk == chunks.size
            && !building.aliased()
            && !building.copies_over()
            && source.managed_overs().is_none()
            && destination.managed_overs().is_none();
        if !apart || !run.takes(*sides) {
            return false;
        }
        let src_offset = chunks.from - source.device_range().1;
        let dst_offset = chunks.to - destination.device_range().1;
        building.keep_ranged(source);
        building.read_buffer_span(source, src_offset, chunks.size);
        building.keep_ranged(destination);
        if destination.is_shared() {
            building.wrote_host();
        }
        building.wrote_buffer_span(destination, dst_offset, chunks.size);
        for region in chunks.regions() {
            // SAFETY: the run's command buffer records outside any render pass and keeps both
            // buffers until it retires; the rest is the caller's.
            unsafe {
                (self.core.device).cmd_copy_buffer(
                    run.command,
                    sides[0].buffer,
                    sides[1].buffer,
                    &[region],
                );
            }
        }
        building.wrote_memory();
        true
    }

    /// Records `chunks` from the first of `buffers` into the second, `destination`'s, behind a
    /// fill's first barrier: from `source`, or, where that is none, from a block the command
    /// buffer keeps already. It keeps both buffers until it retires. The barrier behind it is its
    /// run's, which it opens.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    ///
    /// # Safety
    ///
    /// Each of the chunks' regions lies in both buffers and shares no byte with its other side.
    #[inline(always)]
    unsafe fn copy_into(
        &mut self,
        source: Option<&Buffer>,
        destination: &Buffer,
        sides: &[Reach; 2],
        chunks: BufferChunks,
    ) -> Result<(), Error> {
        let (core, building) = self.parts();
        let dst_span = (chunks.to - destination.device_range().1, chunks.size);
        let into = (Touched::Buffer(destination, Some(dst_span)), Access::Write);
        let command = building.listing(sides, |building| match source {
            Some(source) => {
                let src_span = (chunks.from - source.device_range().1, chunks.size);
                building.touch(&[
                    (Touched::Buffer(source, Some(src_span)), Access::Read),
                    into,
                ])
            }
            None => building.touch(&[into]),
        })?;
        let device = &core.device;
        // SAFETY: the command buffer records outside any render pass and keeps both buffers until
        // it retires; the rest is the caller's.
        unsafe {
            building.order(command, &[], Metric::BlitBarriers);
            for (n, region) in chunks.regions().enumerate() {
                if n > 0 {
                    between(core, building, command);
                }
                device.cmd_copy_buffer(command, sides[0].buffer, sides[1].buffer, &[region]);
            }
        }
        // Until the run closes.
        building.wrote_memory();
        self.run = Some(Run::Copies(CopyRun::of(command, *sides)));
        Ok(())
    }

    /// A copy of `size` texels at `at` in `texture` from or to `buffer`, the way `way` says.
    fn buffer_copy(
        &mut self,
        texture: &Texture,
        at: TexturePlace,
        size: [u32; 3],
        buffer: &Buffer,
        layout: BufferLayout,
        way: Way,
    ) -> Result<(), Error> {
        let (into_image, option) = match way {
            Way::IntoImage(option) => (true, option),
            Way::IntoBuffer(option) => (false, option),
        };
        if !texture.is_of(&self.core) || !buffer.is_of(&self.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if texture.memoryless() {
            self.building().invalid_resource();
            return Ok(());
        }
        // A texture buffer's texels are its buffer's bytes: the copy is one between two buffers.
        if let Some(texels) = texture.texel_buffer() {
            return self.texel_copy(texture, texels, (at, size), buffer, layout, way);
        }
        // A multisample texture's samples are the runtime's own work's (`samples`).
        if texture.descriptor().sample_count > 1 {
            let way = (option, into_image);
            return self.sample_copy(texture, (at, size), buffer, layout, way);
        }
        // A Managed buffer's GPU side is its device copy, where it has one.
        let (vk_buffer, base) = buffer.device_range();
        let lies = Lies {
            buffer: vk_buffer,
            base,
            len: buffer.length(),
            layout,
        };
        let side = Side::of(texture).with_option(option)?;
        if let (None, Some(held)) = (side.unit, texture.in_blocks()) {
            let bytes = (buffer, lies);
            return self.blocks_copy((texture, side), held, (at, size), bytes, into_image);
        }
        let Some(copy) = buffer_copy(&side, at, size, lies, into_image)? else {
            return Ok(());
        };
        // What no copy command reaches where it lies in the buffer goes through a block of the
        // runtime's own, which the command buffer keeps.
        let aside = match copy.asides.len {
            0 => None,
            len => {
                let core = &self.core;
                let memory = core.take_memory(MemoryClass::Private, len, Site::PrivateTake)?;
                Some(Arc::new(Block::new(memory, Arc::clone(core))))
            }
        };
        self.record_buffer_copy(texture, buffer, &copy, aside.as_ref(), into_image)
    }

    /// [`buffer_copy`](Self::buffer_copy) of a texture buffer, whose texels are the bytes of
    /// `texels`' buffer from its offset there on: checked as a copy of any texture's texels is
    /// (the region in its one row, level and slice, a plane option of a color format, and the
    /// buffer's layout as Metal's validation takes it), then the region's bytes copied between the
    /// two buffers as [`copy_from_buffer_to_buffer`](Self::copy_from_buffer_to_buffer) copies
    /// them, which orders it as any copy between buffers is: a texture buffer's uses take its
    /// buffer's id in the hazard sets.
    fn texel_copy(
        &mut self,
        texture: &Texture,
        (bytes, first): (Buffer, u64),
        (at, size): (TexturePlace, [u32; 3]),
        buffer: &Buffer,
        layout: BufferLayout,
        way: Way,
    ) -> Result<(), Error> {
        let (into_texels, option) = match way {
            Way::IntoImage(option) => (true, option),
            Way::IntoBuffer(option) => (false, option),
        };
        // The bytes are no image's and no copy command's of an image: no image's rows or memory
        // meet the region, and its first byte takes a buffer copy's alignment, none.
        let side = Side {
            rows: None,
            bound: None,
            ..Side::of(texture).with_option(option)?
        };
        let lies = Lies {
            buffer: buffer.device_range().0,
            base: 0,
            len: buffer.length(),
            layout,
        };
        let Some(copy) = buffer_copy(&side, at, size, lies, into_texels)? else {
            return Ok(());
        };
        let texel = u64::from(copy.unit.bytes);
        let start = first + u64::from(copy.placed.origin[0]) * texel;
        let len = u64::from(copy.placed.size[0]) * texel;
        match into_texels {
            true => self.copy_from_buffer_to_buffer(buffer, layout.offset, &bytes, start, len)?,
            false => self.copy_from_buffer_to_buffer(&bytes, start, buffer, layout.offset, len)?,
        }
        // The command buffer keeps the texture too, as Metal's retains it.
        self.building().keep_texture(texture);
        Ok(())
    }

    /// Records `copy` between `texture` and `buffer`, checked, between two barriers: the first
    /// after every earlier command, moving the copy's level and slice to a transfer layout; the
    /// second moving them home, a write into the buffer visible to every later command. What goes
    /// aside ([`Asides`]) is copied through the block `aside`, a barrier between its two copies.
    fn record_buffer_copy(
        &mut self,
        texture: &Texture,
        buffer: &Buffer,
        copy: &BufferCopy,
        aside: Option<&Arc<Block>>,
        into_image: bool,
    ) -> Result<(), Error> {
        let (core, building) = self.parts();
        let (vk_buffer, base) = buffer.device_range();
        // A copy into the texture may write it whole.
        let reached = match into_image {
            true => texture.copied_into(&copy.placed, copy.unit.aspect),
            false => Reached::Texture(texture.object()),
        };
        let span = Some((copy.offset - base, copy.buffer_span));
        let command = building.touch(&sides((texture, reached), (buffer, span), into_image))?;
        let (layout, access) = match into_image {
            true => (
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            false => (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags2::TRANSFER_READ,
            ),
        };
        // A copy into the image that writes its whole subresource moves it from undefined
        // (`TextureObject::away_into`).
        let away = [match into_image {
            true => texture.away_into(&copy.placed, copy.unit.aspect),
            false => texture.away(&copy.placed, layout, access),
        }];
        let back = [texture.back(&copy.placed, layout)];
        if into_image {
            attach_copied(core, building, command, texture, &away)?;
        }
        let device = &core.device;
        let named = texture.copy_layout(layout);
        let through = aside.map(|block| block.memory.range(0));
        if let Some(block) = aside {
            building.keep_block(block);
            building.count(Metric::AsideCopies);
            building.count_by(Metric::AsideCopyBytes, copy.asides.bytes);
        }
        let image_regions = |from: vk::Buffer, region: vk::BufferImageCopy| match into_image {
            // SAFETY: as below.
            true => unsafe {
                device.cmd_copy_buffer_to_image(command, from, texture.image(), named, &[region])
            },
            // SAFETY: as below.
            false => unsafe {
                let regions = copy_out::regions(&copy.unit, region);
                let regions = regions.as_slice();
                device.cmd_copy_image_to_buffer(command, texture.image(), named, from, regions)
            },
        };
        let rows_aside =
            |(block, base): (vk::Buffer, u64)| {
                let mut rows = copy.aside_rows(base).peekable();
                let mut regions = Vec::new();
                while rows.peek().is_some() {
                    regions.clear();
                    regions.extend(rows.by_ref().take(ROWS_A_COMMAND).map(
                        |row| match into_image {
                            true => row,
                            false => vk::BufferCopy {
                                src_offset: row.dst_offset,
                                dst_offset: row.src_offset,
                                size: row.size,
                            },
                        },
                    ));
                    let (from, to) = match into_image {
                        true => (vk_buffer, block),
                        false => (block, vk_buffer),
                    };
                    // SAFETY: as below.
                    unsafe { device.cmd_copy_buffer(command, from, to, &regions) };
                }
            };
        // SAFETY: the command buffer records outside any render pass and keeps the image, the
        // buffer and the block until it retires; the copy's level and slice is in its home layout
        // between commands and in `named` between the barriers; each region lies in the image and,
        // by `buffer_copy`, in the buffer's device range or the block, its offset aligned as the
        // command requires, each slab's bytes in the buffer share none with its texels, and the
        // two copies of what goes aside have a barrier between them.
        unsafe {
            building.order(command, &away, Metric::BlitBarriers);
            if let (Some(through), true) = (through, into_image) {
                rows_aside(through);
                staged(core, building, command);
            }
            for (n, slab) in copy.slabs().enumerate() {
                if n > 0 {
                    between(core, building, command);
                }
                for region in slab {
                    image_regions(vk_buffer, region);
                }
            }
            if let Some(through) = through {
                for region in copy.aside_regions(through.1) {
                    image_regions(through.0, region);
                }
                if !into_image {
                    staged(core, building, command);
                    rows_aside(through);
                }
            }
            close(
                core,
                building,
                command,
                &back,
                texture.levels_alone().filter(|_| into_image),
            );
        }
        building.count_by(Metric::HomeMoves, home_moves(&away) + home_moves(&back));
        Ok(())
    }

    /// `fillBuffer:range:value:`: `value` in every byte of `range` of `buffer`, at any byte
    /// offset and length, as Metal fills: one `vkCmdFillBuffer` of the byte four times over in
    /// each whole 4-byte word of the bytes shaders reach, and one `vkCmdCopyBuffer` of the up to 3
    /// bytes before those words and the up to 3 after them from the device's run of `value` (up to
    /// 6 where no whole word lies inside), which writes the bytes Metal writes and no other. Where
    /// those words are fewer than 64 KiB and start at a nonzero multiple of 64 KiB of the
    /// `VkBuffer` the bytes lie in, one `vkCmdUpdateBuffer` of four inline bytes writes the first
    /// word, and the fill the rest. The command buffer keeps the buffer until it retires.
    ///
    /// Ascending disjoint fills of one buffer share a barrier pair unless the buffer is
    /// placed in a heap or its device copy lies under a texture in an image of its own.
    /// Adjacent ranges of whole words filled with the same value are recorded together.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's buffer; [`Refusal::FillRange`] for an
    /// empty range or one past the buffer's end; what making the device's source of the bytes
    /// outside whole words returns, where the range has such bytes and the block-maker thread made
    /// none; [`Error::Vulkan`] where the command buffer cannot record.
    pub fn fill_buffer(
        &mut self,
        buffer: &Buffer,
        range: Range<u64>,
        value: u8,
    ) -> Result<(), Error> {
        if !buffer.is_of(&self.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let (vk_buffer, base) = buffer.device_range();
        let (span_offset, span_len) = (range.start, range.end.saturating_sub(range.start));
        let (offset, end) = fill_range(base, buffer.length(), range)?;
        let source = crate::fill::zeros_for(&self.core, offset, end)?;
        // Keeping the buffer and marking its writes (for the textures over its bytes in images of
        // their own too) already ran on the first fill of the run; record this fill's coherence
        // span and recheck for textures made over its device copy since the previous call.
        if let Some(Run::Fills(run)) = &mut self.run {
            if run.id == buffer.id() && offset >= run.end && buffer.managed_overs().is_none() {
                if offset != run.end
                    || value != run.value
                    || source.is_some()
                    || run.source.is_some()
                {
                    run.record(&self.core.device);
                    run.start = offset;
                    run.value = value;
                    run.source = source;
                }
                run.end = end;
                // The run stays open, which `parts` would close.
                let building = self.building.as_deref_mut().expect("an open encoder");
                building.wrote_more(buffer, span_offset, span_len);
                return Ok(());
            }
        }
        let (_, building) = self.parts();
        let command = building.touch(&[(
            Touched::Buffer(buffer, Some((span_offset, span_len))),
            Access::Write,
        )])?;
        building.order(command, &[], Metric::BlitBarriers);
        // Until the run of fills closes.
        building.wrote_memory();
        let single = buffer.object().placement().is_some() || buffer.managed_overs().is_some();
        self.run = Some(Run::Fills(FillRun {
            command,
            buffer: vk_buffer,
            id: buffer.id(),
            start: offset,
            end,
            value,
            source,
        }));
        if single {
            self.finish_run();
        }
        Ok(())
    }

    /// `resetCommandsInBuffer:withRange:`: commands `range` of `buffer` reset, each running nothing
    /// with every slot bound to nothing, by copies from the device's template of reset commands of
    /// the buffer's layout (`crate::indirect`): one `vkCmdCopyBuffer`, a region for each run of
    /// as many commands as the template holds, between a fill's two barriers. An empty range
    /// records nothing. The command buffer keeps the buffer's records and the template until it
    /// retires.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's buffer; [`Refusal::CommandRange`] for a
    /// range past the buffer's commands; what making the template returns
    /// ([`Device::new_indirect_command_buffer`](crate::Device::new_indirect_command_buffer)'s);
    /// [`Error::Vulkan`] where the command buffer cannot record.
    pub fn reset_commands_in_buffer(
        &mut self,
        buffer: &IndirectCommandBuffer,
        range: Range<u32>,
    ) -> Result<(), Error> {
        let (core, building) = self.parts();
        buffer.check_range(core, &range)?;
        if range.is_empty() {
            return Ok(());
        }
        let indirect = (core.indirect.as_ref())
            .expect("a device that made an indirect command buffer enabled the extension");
        let template = indirect.template(core, buffer.layout())?;
        let (source, destination, regions) = reset_regions(&template, buffer, range);
        building.keep_commands(buffer);
        building.keep_block(template.block());
        // SAFETY: the command buffer keeps both blocks until it retires; each region lies in the
        // template and in the records (`reset_regions`).
        unsafe { self.write_commands(source, destination, std::iter::once(regions)) }
    }

    /// Copies `copies` of `source` over an indirect command buffer's records in `destination`:
    /// one `vkCmdCopyBuffer` each, in order, between a fill's two barriers.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    ///
    /// # Safety
    ///
    /// Both buffers live until the command buffer retires, each region lies in both, and no region
    /// overlaps another of its copy or a source of its copy.
    unsafe fn write_commands(
        &mut self,
        source: vk::Buffer,
        destination: vk::Buffer,
        copies: impl Iterator<Item = Vec<vk::BufferCopy>>,
    ) -> Result<(), Error> {
        let (core, building) = self.parts();
        let command = building.paying_command()?;
        let device = &core.device;
        // SAFETY: the command buffer records outside any render pass; the rest is the caller's.
        unsafe {
            building.order(command, &[], Metric::BlitBarriers);
            for (n, regions) in copies.enumerate() {
                if n > 0 {
                    between(core, building, command);
                }
                device.cmd_copy_buffer(command, source, destination, &regions);
            }
            close(core, building, command, &[], None);
        }
        Ok(())
    }

    /// `copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:`: commands
    /// `source_range` of `source` copied over commands `destination_index` and up of
    /// `destination`, each with the buffers it binds, its draw and, where its buffer's commands set
    /// their own, its pipeline state, and the primitive type and the strides the CPU gave it: one
    /// `vkCmdCopyBuffer` of their records between a fill's two barriers. A copy within one buffer
    /// onto commands it reads writes each command as it stood before the copy, as an Apple M3 Max
    /// does: a `vkCmdCopyBuffer` for each run of as many commands as lie between the two ranges'
    /// firsts.
    /// An empty range, or one onto itself, records nothing. The command buffer keeps both buffers'
    /// records until it retires.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's buffer; [`Refusal::CommandRange`] for a
    /// range past either buffer's commands; [`Refusal::CommandKind`] for a buffer of draws and one
    /// of dispatches; [`Refusal::CommandSlots`] for two buffers whose commands hold different
    /// numbers of buffer slots, or of which one's alone hold strides
    /// (`supportDynamicAttributeStride`); [`Refusal::CommandStates`] for a buffer whose commands
    /// inherit the encoder's pipeline state and one whose commands set their own;
    /// [`Gap::IndirectCommandBuffers`] of
    /// [`IndirectCommandsKind::StateAfterExecution`](crate::IndirectCommandsKind::StateAfterExecution)
    /// for a copy of another pipeline state, primitive type or barrier over a command that another
    /// command buffer that may run after the copy executes or copies, and for one of commands that
    /// functions may have given what they gave none of `destination`'s, a primitive type or a
    /// threadgroup size among it, while such a command buffer executes or copies some of
    /// `destination`'s; [`Limit::OverlappingCopy`] for commands of one
    /// buffer copied so few places on that it takes more than 65,536 copies; [`Error::Vulkan`]
    /// where the command buffer cannot record.
    pub fn copy_indirect_command_buffer(
        &mut self,
        source: &IndirectCommandBuffer,
        source_range: Range<u32>,
        destination: &IndirectCommandBuffer,
        destination_index: u32,
    ) -> Result<(), Error> {
        let (core, building) = self.parts();
        if !source.is_of(core) || !destination.is_of(core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let copied = source_range.clone();
        let copy = command_copy(source, source_range, destination, destination_index)?;
        if copy.iter().all(Option::is_none) {
            return Ok(());
        }
        if building.defers(destination) {
            self.record_deferred()?;
        }
        // The copy takes the words that name the commands' states, over the destination's.
        source.names_states();
        destination.names_states();
        let building = self.building();
        let by = building.uncommitted();
        let into = (destination.states(), destination.size());
        let first = CommandStates::copy(by, source.states(), copied, into, destination_index)?;
        destination.keeps(first);
        building.keep_commands(source);
        building.keep_commands(destination);
        // The commands of a chunk of the records are those of the chunk of what lies past them.
        let mut parts = copy.map(|chunks| chunks.into_iter().flat_map(BufferChunks::regions));
        let copies = std::iter::from_fn(move || {
            let regions = Vec::from_iter(parts.iter_mut().filter_map(Iterator::next));
            (!regions.is_empty()).then_some(regions)
        });
        let (from, to) = (source.records().0, destination.records().0);
        // SAFETY: the command buffer keeps both blocks until it retires; each chunk's regions lie
        // in both buffers' records and overlap neither source (`command_copy`).
        unsafe { self.write_commands(from, to, copies) }
    }

    /// No Metal counterpart: the records of commands `range` of `commands`, as every command before
    /// this one left them, copied to `offset` of `destination`, by two `vkCmdCopyBuffer`s between a
    /// fill's two barriers. The [`CommandRecords`] it answers reads them there, once the command
    /// buffer completed, whichever of the CPU, a function and a blit encoded them
    /// ([`CommandRecords::commands`] draws, [`CommandRecords::dispatches`] dispatches); they take
    /// [`IndirectCommandBuffer::records_length`] bytes, whose layout is this build's own. An empty
    /// range records nothing.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's object; [`Refusal::CommandRange`] for a
    /// range past the buffer's commands; [`Refusal::BufferCopyRange`] for records past the end of
    /// `destination`; [`Gap::IndirectCommandBuffers`] of
    /// [`IndirectCommandsKind::CommandCopies`](crate::IndirectCommandsKind::CommandCopies) for
    /// dispatches a kernel may have copied from ones with something no record holds;
    /// [`Error::Vulkan`] where the command buffer cannot record.
    pub fn copy_indirect_commands_to_buffer(
        &mut self,
        commands: &IndirectCommandBuffer,
        range: Range<u32>,
        destination: &Buffer,
        offset: u64,
    ) -> Result<CommandRecords, Error> {
        let (core, building) = self.parts();
        if !destination.is_of(core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        commands.check_range(core, &range)?;
        let layout = commands.layout();
        let (records, base) = commands.records();
        let from = Span {
            buffer: records,
            base,
            len: layout.bytes(commands.size()),
        };
        let (reached, at) = destination.device_range();
        let to = Span {
            buffer: reached,
            base: at,
            len: destination.length(),
        };
        let count = range.end - range.start;
        let size = commands.records_length(count);
        if offset.checked_add(size).is_none_or(|end| end > to.len) {
            return Err(Error::Refused(Refusal::BufferCopyRange {
                offset,
                size,
                len: to.len,
            }));
        }
        let length = u64::from(count) * u64::from(layout.stride());
        let copies = [
            (layout.command(range.start), offset, length),
            (
                layout.strips(commands.size(), range.start),
                offset + length,
                size - length,
            ),
        ];
        let copies =
            copies.map(|(first, into, size)| buffer_to_buffer(from, first, to, into, size));
        let [of_records, of_strips] = copies;
        let copies = [of_records?, of_strips?];
        let drawn = (commands.states().chosen(&range)).then(|| commands.drawn_states());
        let runs = (commands.states()).snapshot(building.uncommitted(), range.clone());
        let mut named = Vec::new();
        for dispatches in runs.iter().filter_map(|run| run.dispatches()) {
            if let Some(encoded) = dispatches.encoded.as_deref() {
                encoded.states_of(&dispatches.dispatched, &dispatches.strides, &[])?;
                if named.is_empty() && encoded.names_states() {
                    named = commands.named_states().0;
                }
            }
        }
        let read = CommandRecords::new(
            (commands.layout(), commands.draws(), commands.nil()),
            (range, runs),
            (named, drawn),
        );
        if copies.iter().any(Option::is_some) {
            building.keep_commands(commands);
        }
        for chunks in copies.into_iter().flatten() {
            let sides = reaches((records, reached), chunks);
            // SAFETY: each chunk's region lies in the records and in the buffer's device range and
            // its source and destination share no byte (`buffer_to_buffer`).
            unsafe { self.copy_into(None, destination, &sides, chunks)? };
        }
        Ok(read)
    }

    /// Copies the memory of `commands`, a buffer of render commands, from its byte `first` on, as
    /// every command before this one left it, to `destination`, which it fills.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    pub(crate) fn copy_records(
        &mut self,
        commands: &IndirectCommandBuffer,
        first: u64,
        destination: &Buffer,
    ) -> Result<(), Error> {
        let (layout, capacity) = (commands.layout(), commands.size());
        let (records, base) = commands.records();
        let from = Span {
            buffer: records,
            base,
            len: layout.bytes(capacity),
        };
        let (reached, at) = destination.device_range();
        let to = Span {
            buffer: reached,
            base: at,
            len: destination.length(),
        };
        let chunks = buffer_to_buffer(from, first, to, 0, from.len - first)?;
        self.building().keep_commands(commands);
        if let Some(chunks) = chunks {
            let sides = reaches((records, reached), chunks);
            // SAFETY: each chunk's region lies in the records' block and in the buffer's device
            // range, two buffers (`buffer_to_buffer`).
            unsafe { self.copy_into(None, destination, &sides, chunks)? };
        }
        Ok(())
    }

    /// `optimizeIndirectCommandBuffer:withRange:`: records nothing, the commands already in the
    /// form an execution reads.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's buffer; [`Refusal::CommandRange`] for a
    /// range past the buffer's commands.
    pub fn optimize_indirect_command_buffer(
        &mut self,
        buffer: &IndirectCommandBuffer,
        range: Range<u32>,
    ) -> Result<(), Error> {
        buffer.check_range(&self.core, &range)
    }

    /// The static precision note of [`generate_mipmaps`](Self::generate_mipmaps): each level is
    /// the device's linear filter of the one above, where Apple states no filter. It holds too for
    /// a `BGRA10_XR` texture's alpha, of which Metal averages the values, each clamped to 0 and 1,
    /// where the blit averages the codes.
    pub const GENERATE_MIPMAPS_NOTE: PrecisionNote = PrecisionNote::DeviceFilteredMipmaps;

    /// `generateMipmapsForTexture:`: each level of `texture` below its first made from the level
    /// above it, over each of its slices, as Apple defines the call: one `vkCmdBlitImage` a level
    /// with the linear filter, the device's ([`GENERATE_MIPMAPS_NOTE`](Self::GENERATE_MIPMAPS_NOTE)).
    /// A view's levels and slices are its own, its first level the source of the rest. A texture
    /// of one level has none to make: the call records nothing. The levels leave the texture's
    /// home layout for the chain and come back in the same call, between a copy's barriers with
    /// one between each level and the next; the command buffer keeps the texture until it retires.
    ///
    /// The levels of a view in another format than its image's (an sRGB view of a `RGBA8Unorm`
    /// texture) are drawn instead, each by the runtime's own draw of the same filter, which reads
    /// and writes through the view's format: a level of an sRGB view is the mean of the linear
    /// values above it.
    ///
    /// A texture of `Memoryless` storage of more than one level records nothing, answers `Ok`, and
    /// fails the command buffer with
    /// [`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource), as
    /// plain Metal's does; one of one level records nothing and fails nothing, as plain Metal's
    /// call fails nothing.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture; [`Refusal::MipmapFormat`] for a format
    /// Apple defines no mipmaps of; [`Gap::MipmapFilter`] where the device's blits do not
    /// filter the texture's image and no draw makes the levels (`levels`);
    /// [`Error::Translation`] where the translator makes no module of that draw for the device;
    /// [`Error::Vulkan`] where its pipeline or a view cannot be made or the command buffer cannot
    /// record.
    pub fn generate_mipmaps(&mut self, texture: &Texture) -> Result<(), Error> {
        let (core, building) = self.parts();
        if !texture.is_of(core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let d = *texture.descriptor();
        let pixel_format = d.pixel_format;
        if d.mipmap_level_count < 2 {
            return Ok(());
        }
        if texture.memoryless() {
            building.invalid_resource();
            return Ok(());
        }
        if !mipmapped(pixel_format) {
            return Err(Error::Refused(Refusal::MipmapFormat { pixel_format }));
        }
        // The blit filters the image's own format, so a view in another format's levels, a
        // target held in its word's format (`Plan`'s `attachment_word`), or a format the image
        // holds through a conversion that is not linear, would be filtered as other values: the
        // runtime's own draw makes the first two's.
        use vk::FormatFeatureFlags2 as F;
        let filters = F::BLIT_SRC | F::BLIT_DST | F::SAMPLED_IMAGE_FILTER_LINEAR;
        let held = (pixel_format, texture.emulation());
        if !makes_levels(
            core,
            held,
            [texture.format(), texture.image_format()],
            filters,
        ) {
            return self.draw_levels(texture);
        }
        // Its levels past the first are written.
        let levels = Touched::Texture(texture, Reached::Texture(texture.object()));
        let command = building.touch(&[(levels, Access::ReadWrite)])?;
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let (read, write) = (
            texture.copy_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            texture.copy_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        );
        let levels = d.mipmap_level_count;
        // The first level is read; every other is written whole, its contents discarded, behind
        // what a pass wrote of it (`Unordered::barriers`).
        let away = [
            texture
                .levels_barrier(0..1, None, Some(read))
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::BLIT)
                .dst_access_mask(A::TRANSFER_READ),
            texture
                .levels_barrier(1..levels, Some(vk::ImageLayout::UNDEFINED), Some(write))
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::BLIT)
                .dst_access_mask(A::TRANSFER_WRITE),
        ];
        // Home: every level but the last from the layout it was read in, the last from the one
        // it was written in, its writes visible to every later command.
        let back = [
            texture
                .levels_barrier(0..levels - 1, Some(read), None)
                .src_stage_mask(S::BLIT)
                .src_access_mask(A::NONE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(IMAGE_ACCESSES),
            texture
                .levels_barrier(levels - 1..levels, Some(write), None)
                .src_stage_mask(S::BLIT)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(IMAGE_ACCESSES),
        ];
        let [level, layer] = texture.base();
        let corner = |at: u32| {
            // A level's extent is a `u32` the image format query bounds far below 2^31.
            let [x, y, z] = level_size(&d, at).map(|e| e as i32);
            vk::Offset3D { x, y, z }
        };
        let layers = |at: u32| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: level + at,
            base_array_layer: layer,
            layer_count: slices(&d),
        };
        let device = &core.device;
        let mut moved = home_moves(&away) + home_moves(&back);
        // SAFETY: the command buffer records outside any render pass and keeps the image until it
        // retires; its levels are in their home layout between commands and in the chain's
        // layouts between its barriers; each blit reads one level and writes the next, two
        // different subresources, inside both; the image has the transfer usages every image
        // takes, and its format filters linearly in blits (checked above).
        unsafe {
            building.order(command, &away, Metric::BlitBarriers);
            for at in 1..levels {
                let region = vk::ImageBlit {
                    src_subresource: layers(at - 1),
                    src_offsets: [vk::Offset3D::default(), corner(at - 1)],
                    dst_subresource: layers(at),
                    dst_offsets: [vk::Offset3D::default(), corner(at)],
                };
                device.cmd_blit_image(
                    command,
                    texture.image(),
                    read,
                    texture.image(),
                    write,
                    &[region],
                    vk::Filter::LINEAR,
                );
                if at + 1 == levels {
                    break;
                }
                // The level written is read by the next blit.
                let written = [texture
                    .levels_barrier(at..at + 1, Some(write), Some(read))
                    .src_stage_mask(S::BLIT)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::BLIT)
                    .dst_access_mask(A::TRANSFER_READ)];
                device.cmd_pipeline_barrier2(
                    command,
                    &vk::DependencyInfo::default().image_memory_barriers(&written),
                );
                building.count(Metric::BlitBarriers);
                moved += home_moves(&written);
            }
            close(core, building, command, &back, texture.levels_alone());
        }
        building.count_by(Metric::HomeMoves, moved);
        Ok(())
    }

    /// `synchronizeResource:`: the host's bytes of a Managed `resource` brought up to date with
    /// the GPU's writes to it before the call, which the host reads once the command buffer
    /// completes or it sees an event signaled after the call. Counted in
    /// [`Metrics::synchronizations`](crate::Metrics::synchronizations); it makes no submission of
    /// its own.
    ///
    /// A Managed buffer with a device copy
    /// ([`Device::new_managed_buffer`](crate::Device::new_managed_buffer) on a device whose
    /// Shared memory is not device-local) is one `vkCmdCopyBuffer` of the copy into the
    /// consumer's bytes, and none where nothing used the buffer since its last synchronize
    /// ([`Metrics::synchronizations_spared`](crate::Metrics::synchronizations_spared)): the submit
    /// thread decides it as the command buffer goes, for the synchronizes it ends in; one that more
    /// commands follow copies, between a fill's two barriers. A texture over
    /// a Managed buffer with a device copy ([`Buffer::new_texture`](crate::Buffer::new_texture)),
    /// whose texels are the buffer's bytes, as Metal's texture over a buffer shares the buffer's
    /// storage, is the buffer's synchronize over the bytes its texels lie in: its image of its
    /// own, where it has one, goes back to the device copy first, then one `vkCmdCopyBuffer` of
    /// that range of the copy into the consumer's bytes; a texture over a surface's two planes
    /// ([`Buffer::new_ycbcr_texture`](crate::Buffer::new_ycbcr_texture)), one for each plane. Each marks
    /// the segment so its end barrier reaches the host, and the command buffer keeps the resource
    /// until it retires. A buffer with no device copy, and a texture over one, are what the host
    /// reads where shaders write them, and a texture over no buffer has no bytes the host reads
    /// apart from its image: the call records nothing for any of them, nor for an indirect command
    /// buffer, whose records the host never reads.
    ///
    /// Metal's validation stops the call on a resource that is not Managed (probe
    /// `blit_synchronize_rules.m` in the conformance crate, an Apple M3 Max, macOS 27.0.1); the
    /// runtime does not refuse it, and records nothing for a buffer without a device copy or for
    /// a texture over no such buffer.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's resource; [`Error::Vulkan`] where the
    /// command buffer cannot record.
    pub fn synchronize_resource(&mut self, resource: Resource<'_>) -> Result<(), Error> {
        match resource {
            Resource::Buffer(buffer) if buffer.is_of(&self.core) => self.read_back(buffer)?,
            Resource::Texture(texture) if texture.is_of(&self.core) => {
                self.read_back_texture(texture)?
            }
            Resource::IndirectCommandBuffer(commands) if commands.is_of(&self.core) => {}
            _ => return Err(Error::Refused(Refusal::OtherDevice)),
        }
        self.building().count(Metric::Synchronizations);
        Ok(())
    }

    /// `synchronizeTexture:slice:level:`: [`synchronize_resource`](Self::synchronize_resource) of
    /// one slice of one level of `texture`. A texture over a Managed buffer has one of each, so
    /// its synchronize is the whole texture's; of a texture over no buffer, whose texels the host
    /// reads out of its image, the call records nothing.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture; [`Refusal::TextureRegion`] for a
    /// slice or a level the texture lacks; [`Error::Vulkan`] where the command buffer cannot
    /// record.
    pub fn synchronize_texture(
        &mut self,
        texture: &Texture,
        slice: u32,
        level: u32,
    ) -> Result<(), Error> {
        self.holds_level(texture, slice, level)?;
        self.synchronize_resource(Resource::Texture(texture))
    }

    /// `optimizeContentsForGPUAccess:`: a hint, which changes no texel. An image lies in the
    /// device's own layout from its making, so the call records nothing.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture.
    pub fn optimize_contents_for_gpu_access(&mut self, texture: &Texture) -> Result<(), Error> {
        self.holds_level(texture, 0, 0)
    }

    /// `optimizeContentsForGPUAccess:slice:level:`:
    /// [`optimize_contents_for_gpu_access`](Self::optimize_contents_for_gpu_access) of one slice
    /// of one level.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture; [`Refusal::TextureRegion`] for a
    /// slice or a level the texture lacks.
    pub fn optimize_contents_for_gpu_access_of_level(
        &mut self,
        texture: &Texture,
        slice: u32,
        level: u32,
    ) -> Result<(), Error> {
        self.holds_level(texture, slice, level)
    }

    /// `optimizeContentsForCPUAccess:`: a hint, which changes no texel. The host reads a texture
    /// through [`Texture::get_bytes`](crate::Texture::get_bytes) and writes it through
    /// [`Texture::replace_region`](crate::Texture::replace_region) whatever its layout, so the call
    /// records nothing.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture.
    pub fn optimize_contents_for_cpu_access(&mut self, texture: &Texture) -> Result<(), Error> {
        self.holds_level(texture, 0, 0)
    }

    /// `optimizeContentsForCPUAccess:slice:level:`:
    /// [`optimize_contents_for_cpu_access`](Self::optimize_contents_for_cpu_access) of one slice
    /// of one level.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's texture; [`Refusal::TextureRegion`] for a
    /// slice or a level the texture lacks.
    pub fn optimize_contents_for_cpu_access_of_level(
        &mut self,
        texture: &Texture,
        slice: u32,
        level: u32,
    ) -> Result<(), Error> {
        self.holds_level(texture, slice, level)
    }

    /// Err unless `texture` is this device's and has `slice` and `level`.
    fn holds_level(&self, texture: &Texture, slice: u32, level: u32) -> Result<(), Error> {
        if !texture.is_of(&self.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let d = texture.descriptor();
        if slice >= slices(d) || level >= d.mipmap_level_count {
            return Err(Error::Refused(Refusal::TextureRegion { level, slice }));
        }
        Ok(())
    }

    /// A texture's synchronize: where it lies over a Managed buffer's device copy, that buffer's
    /// over the bytes its texels lie in, in place or through an image of its own that goes back to
    /// the copy first, as Metal's synchronize of a texture over a buffer is the buffer's. Of a
    /// texture over a surface's two planes, each plane's bytes.
    fn read_back_texture(&mut self, texture: &Texture) -> Result<(), Error> {
        for plane in texture.surface_planes() {
            if let Some((buffer, start, length)) = plane.over_device_copy() {
                self.read_back_range(&buffer, start, length)?;
            }
        }
        Ok(())
    }

    /// A Managed buffer's synchronize: its device copy into the consumer's bytes, where it has
    /// one. The copy waits for what the command buffer records next (`crate::agreed`), but where a
    /// texture lies over the device copy in an image of its own, which may owe it bytes first.
    fn read_back(&mut self, buffer: &Buffer) -> Result<(), Error> {
        if buffer.held().1.is_none() || buffer.managed_overs().is_some() {
            return self.read_back_range(buffer, 0, buffer.length());
        }
        self.building().synchronize(buffer)
    }

    /// The bytes `[start, start + length)` of a Managed buffer's device copy into the consumer's
    /// bytes, where it has one: a synchronize of the buffer (all of it) or of a texture over it
    /// (the bytes the texture's texels lie in).
    fn read_back_range(&mut self, buffer: &Buffer, start: u64, length: u64) -> Result<(), Error> {
        let (core, building) = self.parts();
        if buffer.held().1.is_some() {
            // The copy's segment marks what it reaches and takes the copies back owed to it, in a
            // new one past a signal.
            building.open_segment()?;
            building.keep(buffer);
            // The textures over the device copy go back to it first (`crate::over`).
            let mut sides = Sides::default();
            building.managed_reach(buffer, Access::Read, &mut sides.backs);
            building.managed_sides(sides)?;
            let command = building.paying_command()?;
            building.brings_back(buffer, start, length);
            // SAFETY: the command buffer records outside any render pass and keeps the buffer, its
            // block and its device copy until it retires.
            unsafe {
                building.order(command, &[], Metric::BlitBarriers);
                (buffer.object()).copy_back(&core.device, command, start, length);
                close(core, building, command, &[], None);
            }
        }
        Ok(())
    }

    /// `updateFence:`: encoders that wait on `fence` after this one, of any queue, see what this
    /// encoder and the ones before it wrote. It records nothing ([`Fence`]): each copy's own
    /// barrier already reaches every command submitted after it.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's fence.
    pub fn update_fence(&mut self, fence: &Fence) -> Result<(), Error> {
        fence.check(&self.core)?;
        self.building().fences().update(fence);
        Ok(())
    }

    /// `waitForFence:`: this encoder sees what the encoders up to each update of `fence`
    /// submitted before it wrote, of any queue. It records nothing ([`Fence`]): each copy's
    /// barrier before it already orders them.
    ///
    /// Err: as [`update_fence`](Self::update_fence).
    pub fn wait_for_fence(&mut self, fence: &Fence) -> Result<(), Error> {
        fence.check(&self.core)?;
        self.building().fences().wait(fence);
        Ok(())
    }

    /// `barrierAfterQueueStages:beforeStages:`, which takes no stages here: the encoder's later
    /// commands run after the queue's work encoded before the encoder, whatever its stages. It
    /// closes a run of fills or of copies. Each run and every other command that reads or writes memory
    /// begins with a global barrier after every earlier command, and each of the command buffer's
    /// Vulkan command buffers ends with one, so the work of earlier command buffers, of this
    /// queue or another (each goes to the device's one `VkQueue`), runs before it. Metal's stage
    /// masks narrow the wait; this one never waits for less.
    pub fn barrier_after_queue_stages(&mut self) {
        self.finish_run();
    }

    /// `endEncoding`. Records the last pending fill and closes its barrier pair.
    pub fn end_encoding(mut self) {
        self.end();
    }

    fn end(&mut self) {
        self.finish_run();
        if let Some(building) = self.building.take() {
            self.command_buffer.close_encoder(building);
        }
    }
}

impl Drop for BlitCommandEncoder {
    fn drop(&mut self) {
        self.end();
    }
}

/// A resource a copy command touches ([`Building::touch`]).
#[derive(Clone, Copy)]
enum Touched<'a> {
    /// A buffer, and the `(offset, len)` byte span in it that the command reaches, or `None` for
    /// the whole buffer.
    Buffer(&'a Buffer, Option<(u64, u64)>),
    /// A texture, and how the copy reaches it, as the copies over buffers read it.
    Texture(&'a Texture, Reached<'a>),
}

impl<'a> Touched<'a> {
    fn through(self) -> Through<'a> {
        match self {
            Touched::Buffer(buffer, _) => Through::Buffer(buffer.object()),
            Touched::Texture(texture, Reached::Whole(_)) => Through::Whole(texture.object()),
            Touched::Texture(texture, _) => Through::Texture(texture.object()),
        }
    }

    fn placement(self) -> Option<&'a Arc<Placement>> {
        match self {
            Touched::Buffer(buffer, _) => buffer.object().placement(),
            Touched::Texture(texture, _) => texture.object().placement(),
        }
    }

    fn reached(self) -> Reached<'a> {
        match self {
            Touched::Buffer(buffer, _) => Reached::Buffer(buffer.span()),
            Touched::Texture(_, reached) => reached,
        }
    }
}

/// What a copy between `texture`, reached as named beside it, and `buffer` (with its optional
/// `(offset, len)` byte span) touches: the one it goes into (`into_image`: the texture) written,
/// the other read.
fn sides<'a>(
    (texture, reached): (&'a Texture, Reached<'a>),
    (buffer, span): (&'a Buffer, Option<(u64, u64)>),
    into_image: bool,
) -> [(Touched<'a>, Access); 2] {
    let (into, out) = match into_image {
        true => (Access::Write, Access::Read),
        false => (Access::Read, Access::Write),
    };
    [
        (Touched::Texture(texture, reached), into),
        (Touched::Buffer(buffer, span), out),
    ]
}

impl Building {
    /// Everything a copy command does before it records, `touched` the resources it touches: keeps
    /// each, notes what it reads and writes of them, records what is owed before it, and gives the
    /// command buffer, into which the copy goes after a barrier of its own that orders every
    /// earlier command first ([`order`](Building::order)).
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    #[inline(always)]
    fn touch(&mut self, touched: &[(Touched<'_>, Access)]) -> Result<vk::CommandBuffer, Error> {
        // The copy's segment marks what it does and takes the copies back owed to it, in a new one
        // past a signal.
        self.open_segment()?;
        // A heap texture it writes that an alias's write left stale moves from undefined first,
        // and a write of a heap buffer leaves the textures over its bytes stale (`crate::alias`).
        // That may end the segment, so it goes before every mark.
        if self.aliased() {
            self.places(|| {
                (touched.iter()).map(|&(resource, access)| (resource.placement(), access))
            })?;
        }
        for &(resource, access) in touched {
            match resource {
                Touched::Buffer(buffer, Some((offset, len))) => {
                    self.keep_ranged(buffer);
                    if !access.writes() {
                        self.read_buffer_span(buffer, offset, len);
                    }
                }
                Touched::Buffer(buffer, None) => self.keep(buffer),
                Touched::Texture(texture, reached) => {
                    if matches!(reached, Reached::Whole(_)) {
                        self.cleared_managed(texture);
                    }
                    self.keep_texture(texture);
                }
            }
        }
        // The textures over a buffer's device copy go back to it first, and one the copy reads or
        // writes a part of takes what the command buffer wrote of the buffer; a copy into the
        // buffer, or into a texture in place over it, owes them their copies in, and one into such
        // a texture in an image of its own its copy back (`crate::over::ManagedOvers`).
        let through = (touched.iter()).map(|&(resource, access)| (resource.through(), access));
        let sides = self.managed_before(through);
        self.managed_sides(sides)?;
        let overs = || (touched.iter()).map(|&(resource, access)| (resource.reached(), access));
        self.overs_before(overs(), false)?;
        let command = self.paying_command()?;
        self.overs_after(overs(), false);
        for &(resource, access) in touched {
            if access.writes() {
                match resource {
                    Touched::Buffer(buffer, Some((offset, len))) => {
                        self.wrote_buffer_span(buffer, offset, len);
                    }
                    Touched::Buffer(buffer, None) => self.wrote_buffer(buffer),
                    Touched::Texture(texture, _) => self.wrote_texture(texture),
                }
            }
        }
        // The host reads a texture over a Shared buffer's bytes in the buffer.
        if (touched.iter()).any(|&(resource, access)| {
            access.writes()
                && match resource {
                    Touched::Buffer(buffer, _) => buffer.is_shared(),
                    Touched::Texture(texture, _) => texture.host_reads(),
                }
        }) {
            self.wrote_host();
        }
        Ok(command)
    }
}

/// Records and counts the barrier between two slabs of a copy ([`Slabs`]) or two chunks of a copy
/// between buffers ([`BufferChunks`]), copy stage to copy stage. No slab reads a byte an earlier
/// one wrote, so every hazard between two is a write after a read, which the execution dependency
/// orders. Each slab's writes are also made available and visible to the next one's
/// (`TRANSFER_WRITE` on both sides). By the addressing of a copy between a buffer and an image (the
/// Vulkan specification's "Copying Data Between Buffers and Images"), no two slabs of a copy write
/// the same byte, as slabs across a region's rows each write a part of every row; Vulkan's
/// synchronization validation reports two such slabs of a copy into a buffer as a write after a
/// write all the same, and the memory dependency orders that.
///
/// # Safety
///
/// `command` is recording outside any render pass.
unsafe fn between(core: &Core, building: &mut Building, command: vk::CommandBuffer) {
    let between = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
    let dependency = vk::DependencyInfo::default().memory_barriers(&between);
    // SAFETY: the caller's contract.
    unsafe { core.device.cmd_pipeline_barrier2(command, &dependency) };
    building.count(Metric::BlitBarriers);
}

/// Records and counts the barrier between the two copies of what goes aside ([`Asides`]): the
/// second reads the runtime's block the first wrote. It makes the first copies' writes available
/// and visible to later copies' writes too, which orders the rows that go into the buffer behind the
/// rest of the region, on no byte they share, as [`between`] says of two slabs.
///
/// # Safety
///
/// `command` is recording outside any render pass.
unsafe fn staged(core: &Core, building: &mut Building, command: vk::CommandBuffer) {
    let staged = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
    let dependency = vk::DependencyInfo::default().memory_barriers(&staged);
    // SAFETY: the caller's contract.
    unsafe { core.device.cmd_pipeline_barrier2(command, &dependency) };
    building.count(Metric::BlitBarriers);
}

/// The memory barrier that orders transfers before every later command and makes their writes visible
/// to it.
pub(crate) fn copied() -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(crate::record::EVERY_ACCESS)
}

/// `back`, the barriers after copies into parts of images, of which `levels` gives how many levels
/// each has, naming the level after the last each wrote of a depth or stencil too
/// ([`name_next_levels`]); and whether they are enough, else [`copied`] goes beside them. Where
/// none wrote such an image, as after a copy between buffers, they are `back` itself; else they lie
/// in `named`.
pub(crate) fn written<'a>(
    back: &'a [vk::ImageMemoryBarrier2<'static>],
    levels: impl Fn(usize) -> u32,
    named: &'a mut Option<InlineBarriers>,
) -> (&'a [vk::ImageMemoryBarrier2<'static>], bool) {
    let mut wrote = (back.iter().enumerate())
        .filter(|(_, b)| b.src_access_mask.intersects(IMAGE_WRITES))
        .map(|(at, b)| (b.image, b.subresource_range, levels(at)))
        .filter(takes_next_level)
        .peekable();
    if wrote.peek().is_none() {
        return (back, true);
    }
    let named = named.insert(InlineBarriers::new());
    named.extend(back.iter().copied());
    let enough = name_next_levels(named, wrote);
    (named.as_slice(), enough)
}

/// Ends a blit: records and counts one barrier, `back`, the moves home of an image's subresources,
/// with a global memory barrier beside them, which makes the blit's writes visible to every later
/// command, but where all it wrote is an image whose memory nothing else reaches (`alone`, that
/// image's levels, `TextureObject::levels_alone`) and `back` can name all it has to ([`written`]);
/// nothing recorded before it is left unordered. An image barrier makes the blit's writes visible
/// through that image alone; a heap texture's bytes may be another heap resource's too, and
/// Vulkan's memory aliasing asks the barrier between two aliases' uses to reach every byte they
/// share. `back` names each subresource the blit used, also one it moves nowhere, so alone it
/// orders every later command behind the blit and makes the image's writes visible, and a driver
/// can keep a cache it drops for the global one (`crate::unordered`).
///
/// # Safety
///
/// `command` is recording outside any render pass, and each subresource of `back` is in the
/// layout its move starts from.
pub(crate) unsafe fn close(
    core: &Core,
    building: &mut Building,
    command: vk::CommandBuffer,
    back: &[vk::ImageMemoryBarrier2<'static>],
    alone: Option<u32>,
) {
    let mut named = None;
    let (back, enough) = written(back, |_| alone.unwrap_or(1), &mut named);
    let alone = alone.is_some() && enough;
    let memory = [copied()];
    let dependency = vk::DependencyInfo::default()
        .memory_barriers(&memory[usize::from(alone)..])
        .image_memory_barriers(back);
    // SAFETY: the caller's contract.
    unsafe { core.device.cmd_pipeline_barrier2(command, &dependency) };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    core.counters.closed(dependency.memory_barrier_count);
    building.count(Metric::BlitBarriers);
    building.unordered().clear();
    if !alone {
        building.unordered().join();
    }
}

/// One texture of a texture copy with a texture buffer on either side: the texture, the place the
/// copy starts in it, and where it is a texture buffer its [`Texture::texel_buffer`].
type TexelSide<'a> = (&'a Texture, TexturePlace, Option<(Buffer, u64)>);

/// One texture of a copy: its descriptor, its image's format, the unit its copies move, where it
/// starts in its image (a view's first level and array layer), in place over a buffer where its
/// texels lie in the buffer's bytes, and where its memory lies that other resources may share
/// (`TextureObject::bound`).
pub(crate) struct Side<'a> {
    pub(crate) descriptor: &'a TextureDescriptor,
    pub(crate) format: vk::Format,
    pub(crate) unit: Option<CopyUnit>,
    pub(crate) base: [u32; 2],
    pub(crate) rows: Option<Rows>,
    pub(crate) bound: Option<Span>,
}

impl<'a> Side<'a> {
    pub(crate) fn of(texture: &'a Texture) -> Side<'a> {
        Side {
            descriptor: texture.descriptor(),
            format: texture.format(),
            unit: texture.unit(),
            base: texture.base(),
            rows: texture.in_place(),
            bound: texture.bound(),
        }
    }

    /// The side as a copy of `option` moves it: as it is for `None`, and for a plane option the
    /// aspect it names, where the texture's pixel format has that aspect (Metal takes the option
    /// of a format of that aspect alone too, as `Depth16Unorm` and `Stencil8`). Of a colour it is as
    /// for `None`, as plain Metal copies it ([`BlitOption`]).
    ///
    /// Err: [`Gap::TextureBytes`] for a plane option of a depth or stencil format without its
    /// aspect, and for the depth of a single-sample format held in a 24-bit depth.
    pub(crate) fn with_option(self, option: BlitOption) -> Result<Self, Error> {
        let aspect = match option {
            BlitOption::None => return Ok(self),
            BlitOption::DepthFromDepthStencil => vk::ImageAspectFlags::DEPTH,
            BlitOption::StencilFromDepthStencil => vk::ImageAspectFlags::STENCIL,
        };
        let pixel_format = self.descriptor.pixel_format;
        let refused = |cause| {
            Error::Unsupported(Gap::TextureBytes {
                pixel_format,
                cause,
            })
        };
        let aspects = formats::aspects(pixel_format).map(vk::ImageAspectFlags::from);
        if aspects == Some(vk::ImageAspectFlags::COLOR) {
            return Ok(self);
        }
        if !aspects.is_some_and(|aspects| aspects.contains(aspect)) {
            return Err(refused(TextureBytesCause::NoSuchAspect));
        }
        let samples = self.descriptor.sample_count;
        let unit = copy_unit(pixel_format, self.format, aspect, 0, samples);
        if unit.is_none() && samples == 1 {
            return Err(refused(TextureBytesCause::PackedDepth));
        }
        Ok(Side { unit, ..self })
    }
}

/// The sides of a copy between two textures held as their blocks ([`mod@blocks`]), whose unit is a
/// block; `None` where either's image is its contents.
fn blocks_sides<'a>(source: &'a Texture, destination: &'a Texture) -> Option<(Side<'a>, Side<'a>)> {
    let side = |texture: &'a Texture| {
        let (blocks, _) = texture.in_blocks()?;
        Some(Side {
            unit: Some(blocks.unit()),
            ..Side::of(texture)
        })
    };
    Some((side(source)?, side(destination)?))
}

/// A copy between two textures, checked: the region in each, the aspect it copies, whether the
/// two regions lie in one subresource of one image, which the copy takes in the general layout,
/// whether one image is 1D and the other of another type, and the slabs it copies in: `None` where
/// the two share bytes that no copy command orders (`texture_copy`), and the copy goes through
/// memory of the runtime's own. The two regions hold the same blocks; their sizes in texels
/// differ where one stops at its level's edge inside a block and the other does not, and the copy
/// then goes through a block of memory, which orders it whatever the regions share.
pub(crate) struct ImageCopy {
    pub(crate) from: Placed,
    pub(crate) to: Placed,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) shared: bool,
    pub(crate) crosses: bool,
    pub(crate) slabs: Option<Slabs>,
}

impl ImageCopy {
    /// The transfer layouts the copy reads its source and writes its destination in: within one
    /// subresource both the general layout, else `TRANSFER_SRC_OPTIMAL` and
    /// `TRANSFER_DST_OPTIMAL`.
    pub(crate) fn layouts(&self) -> (vk::ImageLayout, vk::ImageLayout) {
        match self.shared {
            false => (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            ),
            true => (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL),
        }
    }

    /// The barriers that move the copy's subresources from home to its [`layouts`](Self::layouts)
    /// after every earlier command's writes, and back home once it has run. Two subresources: the
    /// source's for the copy's reads, and the destination's for its writes, from undefined where
    /// the copy writes every texel of every aspect of the level and slice
    /// (`TextureObject::away_into`), as a copy from a buffer moves it. Regions apart in one
    /// subresource: one move to the general layout, the copy reading and writing it there.
    pub(crate) fn moves(&self, source: &Texture, destination: &Texture) -> Moves {
        let (read, write) = self.layouts();
        match self.shared {
            false => Moves {
                away: [
                    source.away(&self.from, read, vk::AccessFlags2::TRANSFER_READ),
                    destination.away_into(&self.to, self.aspect),
                ],
                back: [
                    source.back(&self.from, read),
                    destination.back(&self.to, write),
                ],
                count: 2,
            },
            true => {
                let both = vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE;
                Moves {
                    away: [destination.away(&self.to, write, both), Default::default()],
                    back: [destination.back(&self.to, write), Default::default()],
                    count: 1,
                }
            }
        }
    }

    /// Its copy commands' regions, in the order they run: one a slab.
    pub(crate) fn regions(&self) -> impl Iterator<Item = vk::ImageCopy> + '_ {
        self.slabs.into_iter().flat_map(move |slabs| {
            slabs.of(self.from).map(move |(start, from)| {
                let mut to = self.to;
                for (origin, start) in to.origin.iter_mut().zip(start) {
                    *origin += start;
                }
                vk::ImageCopy {
                    src_subresource: from.layers(self.aspect),
                    src_offset: from.offset(),
                    dst_subresource: to.layers(self.aspect),
                    dst_offset: to.offset(),
                    extent: from.extent(),
                }
            })
        })
    }
}

/// Before a copy into `texture` whose first barrier makes the moves `away`: where it writes level 0
/// of slice 0 of a depth or stencil image that passes render, an empty rendering of one texel attaches
/// that level and slice, at home, loads it and stores nothing, so no texel changes.
///
/// NVIDIA's driver (620.85.02 on an RTX 3090, 615.71.09 on an RTX 5080 Laptop GPU) keeps a coarse
/// depth of that level and slice alone, and a copy into them renews it only where they are what
/// the command buffer attached last of the image. Behind a pass over another slice or level, or
/// behind an earlier command buffer of the same submit info that cleared or drew them, a draw is
/// tested against the depths from before the copy, though the copied depths read back right. No
/// barrier, layout or image flag cures it; attached so, every shape is right, on every device.
/// Of an image of a stencil alone it tests a draw so on an RTX 2080 (620.85.02), behind an earlier
/// command buffer that drew the stencil.
/// It takes no barrier of its own but where an earlier command wrote that level and slice and none
/// ordered it since (`Unordered::may_load`): any other write there lies behind a barrier already,
/// and the copy's own barrier orders the load before the copy's write.
///
/// Err: [`Error::Vulkan`] where the attachment's view cannot be made.
fn attach_copied(
    core: &Core,
    building: &mut Building,
    command: vk::CommandBuffer,
    texture: &Texture,
    away: &[vk::ImageMemoryBarrier2<'static>],
) -> Result<(), Error> {
    let texture = TextureObject::object(texture);
    let first = |b: &vk::ImageMemoryBarrier2| {
        let range = b.subresource_range;
        b.image == texture.image() && range.base_mip_level == 0 && range.base_array_layer == 0
    };
    if !texture.renders_depth_or_stencil() || !away.iter().any(first) {
        return Ok(());
    }
    let attachment = texture.first_attachment()?;
    building.hold_attachment_view(&attachment);
    let (image, range) = (attachment.image, crate::pass::range(&attachment));
    if !building.unordered().may_load(image, &range) {
        building.order(command, &[], Metric::BlitBarriers);
    }
    let attached = vk::RenderingAttachmentInfo::default()
        .image_view(attachment.view)
        .image_layout(attachment.home)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::NONE);
    let info = vk::RenderingInfo::default()
        .render_area(
            vk::Extent2D {
                width: 1,
                height: 1,
            }
            .into(),
        )
        .layer_count(1);
    let info = match attachment.aspects.contains(vk::ImageAspectFlags::DEPTH) {
        true => info.depth_attachment(&attached),
        false => info,
    };
    let info = match attachment.aspects.contains(vk::ImageAspectFlags::STENCIL) {
        true => info.stencil_attachment(&attached),
        false => info,
    };
    // SAFETY: the command buffer records outside any rendering and keeps the texture and the view
    // until it retires; the view is of the image's level and slice, in its home layout, one a
    // depth and stencil attachment is loaded in, and every earlier write of it is ordered before.
    unsafe {
        core.device.cmd_begin_rendering(command, &info);
        core.device.cmd_end_rendering(command);
    }
    // The copy's own barrier orders the load before its write.
    match texture.levels_alone() {
        Some(levels) => building.unordered().image(image, range, levels),
        None => building.unordered().memory(),
    }
    Ok(())
}

/// The layout moves of a copy between textures ([`ImageCopy::moves`]): for each of its one or two
/// subresources, the move away from home before the copy and the move back after it.
pub(crate) struct Moves {
    away: [vk::ImageMemoryBarrier2<'static>; 2],
    back: [vk::ImageMemoryBarrier2<'static>; 2],
    count: usize,
}

impl Moves {
    /// These moves over `levels` levels and `slices` slices from each one's own: those of a copy of
    /// whole slices and levels, every one of which moves as the first does. A 3D level's range
    /// names its whole depth already (`barrier_layers`).
    fn over(mut self, levels: u32, slices: u32) -> Moves {
        for barrier in self.away.iter_mut().chain(&mut self.back) {
            let range = &mut barrier.subresource_range;
            range.level_count = levels;
            if range.layer_count != vk::REMAINING_ARRAY_LAYERS {
                range.layer_count = slices;
            }
        }
        self
    }

    /// The moves from home, the source's first where there are two.
    pub(crate) fn away(&self) -> &[vk::ImageMemoryBarrier2<'static>] {
        &self.away[..self.count]
    }

    /// The moves back home, in the same order.
    pub(crate) fn back(&self) -> &[vk::ImageMemoryBarrier2<'static>] {
        &self.back[..self.count]
    }
}

/// The slabs a copy between textures runs as, one copy command each. Regions that share no byte
/// copy as one slab. Regions that do are cut ([`cut`]) no thicker than the least shift between
/// them along an axis every shift points the same way along, so that each slab's two regions
/// share no byte, on the axis of fewest slabs; and the slab at the end the shifts point to goes
/// first, so that no slab reads a byte an earlier one wrote. Rows on one buffer that no such cut
/// orders go one at a time ([`RowSlabs`]). The copy so gives what reading its source whole before
/// writing gives, as `memmove` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slabs {
    /// The region cut across `axis` into slabs `thickness` texels thick (the last what is left),
    /// from the far end of the axis first where `reversed`.
    Across {
        axis: usize,
        thickness: u32,
        reversed: bool,
    },
    /// The region's rows one at a time, each cut across as its own shift asks.
    Rows(RowSlabs),
}

/// Rows of two regions on one buffer whose bytes meet in no order a cut along one axis keeps
/// ([`row_by_row`]): a destination row across the end of its own source row and the start of the
/// next, or rows of two pitches. Each row goes before every row whose source its destination
/// lies on: the last row first where each destination row lies on a source row after its own
/// (`reversed`), else the first. A row whose destination is its own source's bytes copies
/// nothing; one whose destination meets its own source is cut across in slabs no wider than the
/// shift between the two in whole texels, the far end of the shift first, as [`Slabs::Across`]
/// cuts; any other row is one slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowSlabs {
    reversed: bool,
    /// The first destination row's first byte less the first source row's.
    shift: i128,
    /// What each row on adds to that shift: the destination's pitch less the source's.
    step: i128,
    /// A texel's bytes.
    texel: u64,
}

impl RowSlabs {
    /// How row `k` of a region `width` texels wide is cut across: the slabs' thickness in texels
    /// and whether the far end goes first; `None` for a row whose destination is its own source's
    /// bytes. A thickness of 0 is a shift of less than a texel, which [`row_by_row`] refuses.
    fn across(self, k: u32, width: u32) -> Option<(u32, bool)> {
        let shift = self.shift + i128::from(k) * self.step;
        let row = i128::from(width) * i128::from(self.texel);
        match shift {
            0 => None,
            _ if shift.abs() >= row => Some((width, false)),
            _ => {
                let thickness = shift.unsigned_abs() / u128::from(self.texel);
                Some((u32::try_from(thickness).unwrap_or(width), shift > 0))
            }
        }
    }
}

impl Slabs {
    /// The one slab of a region of `size` texels that shares no byte with the other's.
    fn whole(size: [u32; 3]) -> Slabs {
        Slabs::Across {
            axis: 0,
            thickness: size[0],
            reversed: false,
        }
    }

    /// `placed` cut into its slabs, in the order they run: each one's first texel from the
    /// region's, and its region.
    fn of(self, placed: Placed) -> impl Iterator<Item = ([u32; 3], Placed)> {
        let (parts, last_first) = match self {
            Slabs::Across { .. } => (1, false),
            Slabs::Rows(rows) => (placed.size[1], rows.reversed),
        };
        (0..parts).flat_map(move |n| {
            let (base, part, across) = match self {
                Slabs::Across {
                    axis,
                    thickness,
                    reversed,
                } => ([0; 3], placed, Some((axis, thickness, reversed))),
                Slabs::Rows(rows) => {
                    let k = match last_first {
                        true => parts - 1 - n,
                        false => n,
                    };
                    let mut row = placed;
                    row.origin[1] += k;
                    row.size[1] = 1;
                    let across = rows.across(k, placed.size[0]);
                    let across = across.map(|(thickness, reversed)| (0, thickness, reversed));
                    ([0, k, 0], row, across)
                }
            };
            let (axis, thickness, reversed) = across.unwrap_or((0, 1, false));
            let extent = part.size[axis];
            let count = match across {
                Some(_) => extent.div_ceil(thickness),
                None => 0,
            };
            (0..count).map(move |m| {
                let start = thickness
                    * match reversed {
                        true => count - 1 - m,
                        false => m,
                    };
                let mut slab = part;
                slab.origin[axis] += start;
                slab.size[axis] = thickness.min(extent - start);
                let mut at = base;
                at[axis] += start;
                (at, slab)
            })
        })
    }
}

/// Checks a fill of `range` of a buffer at `base` in its block, `len` bytes long: its first byte
/// and the byte after its last, in the block.
///
/// Err: [`Refusal::FillRange`].
pub(crate) fn fill_range(base: u64, len: u64, range: Range<u64>) -> Result<(u64, u64), Error> {
    let Range { start, end } = range;
    if start >= end || end > len {
        return Err(Error::Refused(Refusal::FillRange { start, end, len }));
    }
    Ok((base + start, base + end))
}

/// Bytes a copy reaches: the `VkBuffer` shaders reach them in, their offset there, and their
/// length. One buffer of a copy between buffers, or a texture's memory (`TextureObject::bound`).
#[derive(Clone, Copy)]
pub(crate) struct Span {
    pub(crate) buffer: vk::Buffer,
    pub(crate) base: u64,
    pub(crate) len: u64,
}

impl Span {
    /// Whether the two share a byte.
    fn meets(self, other: Span) -> bool {
        self.buffer == other.buffer
            && self.base < other.base + other.len
            && other.base < self.base + self.len
    }
}

/// Checks a copy of `size` bytes from `source_offset` in `source` to `destination_offset` in
/// `destination`: the `vkCmdCopyBuffer` regions to record, `None` for a size of 0 and for two
/// ranges on the same bytes, every byte already its own. Ranges whose bytes meet (one buffer's, or
/// those of two placed over each other in a heap, or in one block) copy as memmove does, the
/// answer an Apple M3 Max gives: in chunks no longer than the shift between them
/// ([`BufferChunks`]).
///
/// Err: [`Refusal::BufferCopyRange`]; [`Limit::OverlappingCopy`] for more than [`OVERLAP_COPIES`]
/// chunks.
pub(crate) fn buffer_to_buffer(
    source: Span,
    source_offset: u64,
    destination: Span,
    destination_offset: u64,
    size: u64,
) -> Result<Option<BufferChunks>, Error> {
    for (span, offset) in [(source, source_offset), (destination, destination_offset)] {
        if offset.checked_add(size).is_none_or(|end| end > span.len) {
            return Err(Error::Refused(Refusal::BufferCopyRange {
                offset,
                size,
                len: span.len,
            }));
        }
    }
    if size == 0 {
        return Ok(None);
    }
    let (from, to) = (
        source.base + source_offset,
        destination.base + destination_offset,
    );
    let meets = source.buffer == destination.buffer && from < to + size && to < from + size;
    if meets && from == to {
        return Ok(None);
    }
    let chunk = match meets {
        true => from.abs_diff(to),
        false => size,
    };
    if size.div_ceil(chunk) > OVERLAP_COPIES {
        return Err(Error::Limit(Limit::OverlappingCopy {
            size,
            shift: chunk,
            max: OVERLAP_COPIES,
        }));
    }
    Ok(Some(BufferChunks {
        from,
        to,
        size,
        chunk,
    }))
}

/// The most chunks of a copy between ranges that meet. Each is a command and a barrier that the
/// call records, so a shift of a few bytes under a long range would hold the encoding thread and
/// the command buffer's memory without bound.
pub(crate) const OVERLAP_COPIES: u64 = 65_536;

/// A copy between buffers, checked: `size` bytes from `from` to `to` in the `VkBuffer`s shaders
/// reach, one `vkCmdCopyBuffer` a chunk of `chunk` bytes, the last chunk the rest. Ranges apart
/// copy as one chunk. Ranges whose bytes meet copy in chunks no longer than the shift between
/// them, so that no command's source and destination share a byte
/// (`VUID-vkCmdCopyBuffer-pRegions-00117`), and the chunk at the end the shift points to goes
/// first, so that no chunk reads a byte an earlier one wrote: every hazard between two chunks is a
/// write after a read, which the barrier between them orders ([`between`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BufferChunks {
    pub(crate) from: u64,
    pub(crate) to: u64,
    pub(crate) size: u64,
    pub(crate) chunk: u64,
}

impl BufferChunks {
    /// Its copy commands' regions, in the order they run: one a chunk.
    pub(crate) fn regions(self) -> impl Iterator<Item = vk::BufferCopy> {
        let count = self.size.div_ceil(self.chunk);
        let last_first = self.to > self.from;
        (0..count).map(move |k| {
            let at = self.chunk * if last_first { count - 1 - k } else { k };
            vk::BufferCopy {
                src_offset: self.from + at,
                dst_offset: self.to + at,
                size: self.chunk.min(self.size - at),
            }
        })
    }
}

/// A buffer's side of a copy: the `VkBuffer` shaders reach it through, its offset there, its
/// length, and where the region lies in it.
#[derive(Clone, Copy)]
pub(crate) struct Lies {
    pub(crate) buffer: vk::Buffer,
    pub(crate) base: u64,
    pub(crate) len: u64,
    pub(crate) layout: BufferLayout,
}

/// A copy between a buffer and a texture, checked: the texture's region, its copy unit, where
/// each image of it lies in the `VkBuffer` shaders reach the buffer through, the slabs it
/// copies in, and the parts of it that no copy command reaches where they lie in the buffer.
pub(crate) struct BufferCopy {
    pub(crate) placed: Placed,
    pub(crate) unit: CopyUnit,
    /// The byte span reached from `offset`.
    pub(crate) buffer_span: u64,
    /// The first image's first byte in the block.
    pub(crate) offset: u64,
    /// A row's stride in texels; 0 for a region one row high.
    pub(crate) row_length: u32,
    /// The bytes from one row to the next where the rows are read closer together than they are
    /// long, which no region's row stride states: each row is a region of its own, at its own
    /// offset.
    pub(crate) close: Option<u64>,
    pub(crate) bytes_per_image: u64,
    pub(crate) slabs: Slabs,
    pub(crate) asides: Asides,
}

/// The most rows one `vkCmdCopyBuffer` copies of what goes aside ([`Asides`]).
const ROWS_A_COMMAND: usize = 1024;

/// The part of one image of a copy's region that goes aside: the first `columns` texel blocks of
/// each of its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Aside {
    /// The image of the region.
    pub(crate) image: u32,
    pub(crate) columns: u32,
    /// Its first byte in the runtime's block.
    pub(crate) at: u64,
}

/// What of a copy between a buffer and a texture no copy command reaches where it lies in the
/// buffer. Vulkan takes an image's first byte in a buffer at a multiple of its texel block's bytes
/// (`VUID-VkCopyBufferToImageInfo2-dstImage-07975`), of 4 for a depth or stencil aspect
/// (`VUID-VkCopyBufferToImageInfo2-dstImage-07978`, and the two of the other way), and its rows a
/// whole number of texel blocks apart; Metal takes others. It is copied through a block of the
/// runtime's own, row by row between the buffer and the block, and between the block and the image
/// as any copy is.
///
/// A depth's or a stencil's rows reach a multiple of 4 within the first 3 texels, and Vulkan places
/// every row from the first one's offset, so the columns from there on are copied in place, and
/// only the columns before go aside: one of a 16-bit depth, up to 3 of a stencil. Of any other the
/// whole image goes.
#[derive(Debug, Default)]
pub(crate) struct Asides {
    /// In the order of their images.
    pub(crate) parts: Vec<Aside>,
    /// The bytes from one row to the next in the buffer, and the rows of blocks of an image.
    pub(crate) stride: u64,
    pub(crate) rows: u64,
    /// The bytes of the block.
    pub(crate) len: u64,
    /// The bytes copied into the block.
    pub(crate) bytes: u64,
}

impl Asides {
    /// The bytes from one row to the next in the block, for rows of `row` bytes of blocks of
    /// `bytes`.
    fn pitch(row: u64, bytes: u64) -> u64 {
        row.next_multiple_of(bytes.max(4))
    }

    /// Adds the first `columns` blocks, of `bytes` each, of image `image`'s rows.
    fn push(&mut self, image: u32, columns: u32, bytes: u64) {
        let row = u64::from(columns) * bytes;
        let at = self.len.next_multiple_of(16);
        self.parts.push(Aside { image, columns, at });
        self.len = at + Asides::pitch(row, bytes) * self.rows;
        self.bytes += row * self.rows;
    }
}

impl BufferCopy {
    /// Of `region`, image `image` of the copy's, what is copied in place: all but the columns that
    /// go aside, or None where all of it does.
    fn direct(&self, image: u32, mut region: vk::BufferImageCopy) -> Option<vk::BufferImageCopy> {
        let parts = &self.asides.parts;
        let Ok(at) = parts.binary_search_by_key(&image, |part| part.image) else {
            return Some(region);
        };
        let columns = parts[at].columns;
        let texels = columns * self.unit.block[0];
        let width = region.image_extent.width.checked_sub(texels);
        region.image_extent.width = width.filter(|&width| width > 0)?;
        region.image_offset.x += texels as i32;
        region.buffer_offset += u64::from(columns) * u64::from(self.unit.bytes);
        Some(region)
    }

    /// The regions of the copies between the image and the block, whose first byte is `base` of
    /// its `VkBuffer`.
    pub(crate) fn aside_regions(
        &self,
        base: u64,
    ) -> impl Iterator<Item = vk::BufferImageCopy> + '_ {
        let (placed, unit) = (self.placed, self.unit);
        let bytes = u64::from(unit.bytes);
        self.asides.parts.iter().map(move |part| {
            let pitch = Asides::pitch(u64::from(part.columns) * bytes, bytes);
            let [x, y, z] = placed.origin;
            let [width, height, _] = placed.size;
            vk::BufferImageCopy {
                buffer_offset: base + part.at,
                buffer_row_length: (pitch / bytes) as u32 * unit.block[0],
                buffer_image_height: 0,
                image_subresource: placed.layers(unit.aspect),
                image_offset: vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z: (z + part.image) as i32,
                },
                image_extent: vk::Extent3D {
                    width: width.min(part.columns * unit.block[0]),
                    height,
                    depth: 1,
                },
            }
        })
    }

    /// The rows that go aside, from the buffer into the block, whose first byte is `base` of its
    /// `VkBuffer`; an image's rows as one where they follow one another in both.
    pub(crate) fn aside_rows(&self, base: u64) -> impl Iterator<Item = vk::BufferCopy> + '_ {
        let bytes = u64::from(self.unit.bytes);
        let Asides { stride, rows, .. } = self.asides;
        self.asides.parts.iter().flat_map(move |part| {
            let row = u64::from(part.columns) * bytes;
            let pitch = Asides::pitch(row, bytes);
            let (runs, size) = match stride == row && pitch == row {
                true => (1, rows * row),
                false => (rows, row),
            };
            let from = self.offset + u64::from(part.image) * self.bytes_per_image;
            (0..runs).map(move |n| vk::BufferCopy {
                src_offset: from + n * stride,
                dst_offset: base + part.at + n * pitch,
                size,
            })
        })
    }

    /// Its copy commands' regions, slab by slab in the order the slabs run: one region an image
    /// of the slab, or a row of it where the rows are close ([`close`](Self::close)), each with its
    /// own offset (a stride of images that is no whole number of rows needs no row count). A slab's
    /// bytes start as far on as its first texel: whole texels across, rows down, as a texture in
    /// place over the buffer, of one texel an element, is cut. What goes aside is left out
    /// ([`Asides`]).
    pub(crate) fn slabs(
        &self,
    ) -> impl Iterator<Item = impl Iterator<Item = vk::BufferImageCopy> + '_> + '_ {
        let texel = u64::from(self.unit.bytes);
        let stride = (self.close).unwrap_or(u64::from(self.row_length) * texel);
        let step = [texel, stride, self.bytes_per_image];
        self.slabs.of(self.placed).map(move |(start, placed)| {
            let offset = (start.iter().zip(step)).fold(self.offset, |offset, (&start, step)| {
                offset + u64::from(start) * step
            });
            let [x, y, z] = placed.origin;
            let [width, height, depth] = placed.size;
            let block = self.unit.block[1];
            let (runs, tall) = match self.close {
                Some(_) => (height.div_ceil(block), block),
                None => (1, height),
            };
            let each = (0..depth).flat_map(move |image| (0..runs).map(move |run| (image, run)));
            each.filter_map(move |(image, run)| {
                let down = run * tall;
                let region = vk::BufferImageCopy {
                    buffer_offset: offset
                        + u64::from(image) * self.bytes_per_image
                        + u64::from(run) * stride,
                    buffer_row_length: self.row_length,
                    buffer_image_height: 0,
                    image_subresource: placed.layers(self.unit.aspect),
                    image_offset: vk::Offset3D {
                        x: x as i32,
                        y: (y + down) as i32,
                        z: (z + image) as i32,
                    },
                    image_extent: vk::Extent3D {
                        width,
                        height: tall.min(height - down),
                        depth: 1,
                    },
                };
                self.direct(start[2] + image, region)
            })
        })
    }
}

/// Checks a copy of `size` texels at `at` in `texture` and the bytes `lies` names in a buffer,
/// `into_image` for a copy into the texture. `None` where it copies nothing.
///
/// Metal's validation stops an offset or a row stride of a format of single texels that is no
/// whole number of its texels, rows or images closer than the region's, and a region past the
/// buffer's end ([`Refusal::BufferCopyLayout`]), but takes a `GBGR422` or `BGRG422` region's rows
/// closer than the region's (the conformance cases `chroma-pair-copies-*`, an Apple M3 Max): read
/// from the buffer, each is a region of its own ([`BufferCopy::close`]), and written into it, where
/// they overlap in no order either API states, they go aside. It takes too an
/// `RGB10A8_2P_XR10` layout of Metal's 2-byte texels that its 4-byte color words do not fill
/// ([`Gap::TwoPlaneUse`] of [`TwoPlaneGap::TexelPitch`]). A copy command in the
/// floor further takes an offset of whole texel blocks, a multiple of 4 for a depth or stencil
/// aspect, for each image, and a row stride of whole blocks: what lies elsewhere goes aside
/// ([`Asides`]).
///
/// Err: [`Gap::TextureBytes`]; [`Refusal::TextureRegion`];
/// [`Refusal::BufferCopyLayout`]; [`Gap::TwoPlaneUse`]; [`Refusal::AliasingCopy`].
pub(crate) fn buffer_copy(
    texture: &Side<'_>,
    at: TexturePlace,
    size: [u32; 3],
    lies: Lies,
    into_image: bool,
) -> Result<Option<BufferCopy>, Error> {
    let d = texture.descriptor;
    let pixel_format = d.pixel_format;
    let Some(unit) = texture.unit else {
        let cause = TextureBytesCause::of_unit(d);
        return Err(Error::Unsupported(Gap::TextureBytes {
            pixel_format,
            cause,
        }));
    };
    let mut size = size;
    if size[1] == 0
        && matches!(
            d.texture_type,
            TextureType::Type1D | TextureType::Type1DArray
        )
    {
        size[1] = 1;
    }
    if size[2] == 0 && d.texture_type != TextureType::Type3D {
        size[2] = 1;
    }
    let region = Region {
        origin: at.origin,
        size,
    };
    let Some(placed) = place(d, texture.base, unit.block, region, at.level, at.slice)? else {
        return Ok(None);
    };
    let Lies {
        buffer,
        base,
        len,
        layout,
    } = lies;
    let BufferLayout {
        offset,
        bytes_per_row,
        bytes_per_image,
    } = layout;
    let refused = || {
        Error::Refused(Refusal::BufferCopyLayout {
            offset,
            bytes_per_row,
            bytes_per_image,
            len,
        })
    };
    let [bw, bh] = unit.block;
    let bytes = u64::from(unit.bytes);
    let across = u64::from(placed.size[0].div_ceil(bw));
    let row = across * bytes;
    let rows = u64::from(placed.size[1].div_ceil(bh));
    let images = u64::from(placed.size[2]);
    let single = unit.block == [1, 1];
    // The bytes a texel takes in Metal's layouts of a level: the unit's, but for
    // `RGB10A8_2P_XR10`, whose 4-byte color words Metal describes at 2 bytes a texel, so that a
    // layout of Metal's 2-byte texels the words do not fill is that gap rather than Metal's
    // refusal (`TwoPlaneGap::TexelPitch`).
    let pitch = match formats::second_plane(pixel_format) {
        Some(_) => pixel_format_info(u64::from(pixel_format.as_raw())).words[0].clamp(1, bytes),
        None => bytes,
    };
    let texel_pitch = || {
        Error::Unsupported(Gap::TwoPlaneUse {
            cause: TwoPlaneGap::TexelPitch,
        })
    };
    let whole = |unit: u64| offset % unit == 0 && (rows == 1 || bytes_per_row % unit == 0);
    if single && !whole(pitch) {
        return Err(refused());
    }
    if single && !whole(bytes) {
        return Err(texel_pitch());
    }
    let close = rows > 1
        && (1..row).contains(&bytes_per_row)
        && matches!(pixel_format, PixelFormat::GBGR422 | PixelFormat::BGRG422);
    // The bytes the region's rows and images reach from `offset` where a row is `row` bytes long.
    let span_of = |row: u64| -> Result<Option<u64>, Error> {
        let image_span = match rows {
            1 => Some(row),
            _ if bytes_per_row < row && !close => return Err(refused()),
            _ => (rows - 1)
                .checked_mul(bytes_per_row)
                .and_then(|span| span.checked_add(row)),
        };
        Ok(match (images, image_span) {
            (_, None) => None,
            (1, span) => span,
            (_, Some(image_span)) if bytes_per_image < image_span => return Err(refused()),
            (_, Some(image_span)) => (images - 1)
                .checked_mul(bytes_per_image)
                .and_then(|span| span.checked_add(image_span)),
        })
    };
    let fits = |span: Option<u64>| {
        span.filter(|span| span.checked_add(offset).is_some_and(|end| end <= len))
    };
    let span = match span_of(row) {
        Ok(span) => fits(span),
        Err(error) if pitch == bytes => return Err(error),
        Err(_) => None,
    };
    let Some(span) = span else {
        return Err(
            match pitch < bytes && fits(span_of(across * pitch)?).is_some() {
                true => texel_pitch(),
                false => refused(),
            },
        );
    };
    let align = match unit.aspect {
        vk::ImageAspectFlags::COLOR => bytes,
        _ => 4,
    };
    let start = base + offset;
    // A texture in place over the buffer may share the region's bytes, which its whole copy
    // aside reads before it writes any.
    let over = (texture.rows).is_some_and(|rows| rows.buffer == buffer);
    let row_length = match rows {
        1 => Some(0),
        _ if close => (into_image && !over && bytes_per_row % bytes == 0).then_some(0),
        _ if bytes_per_row % bytes != 0 => None,
        _ => u32::try_from(bytes_per_row / bytes)
            .ok()
            .and_then(|elements| elements.checked_mul(bw)),
    };
    let mut asides = Asides {
        stride: bytes_per_row,
        rows,
        ..Asides::default()
    };
    let aligned = start % align == 0 && (images == 1 || bytes_per_image % align == 0);
    if row_length.is_none() || !aligned {
        for image in 0..images {
            let past = (start + image * bytes_per_image) % align;
            let columns = match row_length {
                Some(_) if past == 0 => continue,
                Some(_) if !over && (align - past) % bytes == 0 => {
                    across.min((align - past) / bytes)
                }
                _ => across,
            };
            asides.push(image as u32, columns as u32, bytes);
        }
    }
    let row_length = row_length.unwrap_or(0);
    // The region's bytes may be a texture's own: in place over the buffer, or placed in a heap
    // with it. No command's source and destination share a byte
    // (`VUID-vkCmdCopyBufferToImage-pRegions-00173`, `VUID-vkCmdCopyImageToBuffer-pRegions-00184`):
    // rows of a texture in place cut into slabs as two textures over one buffer do (`meeting`),
    // the region's rows `bytes_per_row` apart. Bytes of a texture placed in a heap, whose texels
    // the device lays out as it chooses, are an alias of the region's, and Metal's validation
    // stops a copy between a buffer and a texture that alias in a placement heap (probe
    // `overlapping_alias_copies.m` in the conformance crate).
    let region = Span {
        buffer,
        base: start,
        len: span,
    };
    let slabs = match (texture.rows, texture.bound) {
        (Some(rows), _) if rows.buffer == buffer && asides.len == 0 => {
            let image = first(rows, &placed, bytes);
            let pitch = bytes_per_row.max(row);
            let bytes_at = Rows {
                offset: start,
                pitch,
                ..rows
            };
            let (from, to) = match into_image {
                true => (bytes_at, image),
                false => (image, bytes_at),
            };
            cut(
                meeting(from, to, placed.size, bytes),
                [u128::from(bytes), 1, 1],
                placed.size,
            )
            .or_else(|| row_by_row(from, to, placed.size, bytes))
        }
        (_, Some(bound)) if bound.meets(region) => {
            return Err(Error::Refused(Refusal::AliasingCopy { pixel_format }));
        }
        _ => cut(None, [1; 3], placed.size),
    };
    let slabs = match slabs {
        Some(None) => return Ok(None),
        Some(Some(slabs)) => slabs,
        // Rows that meet in no order slabs keep go aside whole.
        None => {
            for image in 0..images {
                asides.push(image as u32, across as u32, bytes);
            }
            Slabs::whole(placed.size)
        }
    };
    Ok(Some(BufferCopy {
        placed,
        unit,
        buffer_span: span,
        offset: start,
        row_length,
        close: close.then_some(bytes_per_row),
        bytes_per_image,
        slabs,
        asides,
    }))
}

/// Whether the driver copies the samples of `source`'s image into `destination`'s: of one sample a
/// texel always; of more, not a stencil where the device has
/// `floor::DriverBug::MultisampleStencilCopy`, nor between images of two formats where it has
/// `floor::DriverBug::MultisampleFormatCopy`, but for texels of 1 and 2 bytes, which it copies.
///
/// Err: [`Gap::TextureCopy`].
fn samples_copied(core: &Core, source: &Texture, destination: &Texture) -> Result<(), Error> {
    let (s, d) = (source.descriptor(), destination.descriptor());
    if s.sample_count == 1 {
        return Ok(());
    }
    let stencil = || {
        (formats::aspects(s.pixel_format).map(vk::ImageAspectFlags::from))
            .is_some_and(|aspects| aspects.contains(vk::ImageAspectFlags::STENCIL))
    };
    let formats = || {
        let held: metal2vulkan::vk::Format = source.image_format().into();
        source.image_format() != destination.image_format()
            && held.block().is_none_or(|texel| texel.size > 2)
    };
    match (core.has_bug(DriverBug::MultisampleStencilCopy) && stencil())
        || (core.has_bug(DriverBug::MultisampleFormatCopy) && formats())
    {
        true => Err(Error::Unsupported(Gap::TextureCopy {
            source: s.pixel_format,
            destination: d.pixel_format,
        })),
        false => Ok(()),
    }
}

/// Checks a copy of `size` texels from `from` in `source` to `to` in `destination`, `same` where
/// they are one texture. Both regions stop at the destination's edge. `None` where it copies
/// nothing; slabs of `None` where the two regions' bytes meet in no order a copy command keeps.
///
/// Err: [`Refusal::TextureCopyMismatch`]; [`Gap::TextureCopy`] for one pixel format held in two
/// Vulkan formats; [`Refusal::TextureRegion`]; [`Refusal::AliasingCopy`].
pub(crate) fn texture_copy(
    source: &Side<'_>,
    from: TexturePlace,
    size: [u32; 3],
    destination: &Side<'_>,
    to: TexturePlace,
    same: bool,
) -> Result<Option<ImageCopy>, Error> {
    let (s, d) = (source.descriptor, destination.descriptor);
    let formats = (s.pixel_format, d.pixel_format);
    let mismatch = || {
        Error::Refused(Refusal::TextureCopyMismatch {
            source: formats.0,
            destination: formats.1,
        })
    };
    let gap = || {
        Error::Unsupported(Gap::TextureCopy {
            source: formats.0,
            destination: formats.1,
        })
    };
    if formats.0 != formats.1 || s.sample_count != d.sample_count {
        return Err(mismatch());
    }
    // What one region copies: the unit's aspect, in its blocks. A format of depth and stencil
    // both has no unit, no buffer copy taking its two aspects in one region; one sample of it
    // copies both in one region of texels, as Metal copies its pixels whole
    // (`VkImageSubresourceLayers::aspectMask` selects "the color, depth and/or stencil aspects to
    // be copied"). A multisample texture has none either, as no buffer copy takes its samples; one
    // region copies every sample of its texels, between two images of one sample count.
    let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let aspects = formats::aspects(s.pixel_format).map(vk::ImageAspectFlags::from);
    let (aspect, block) = match (source.unit, aspects) {
        (Some(unit), _) => (unit.aspect, unit.block),
        (None, Some(aspects)) if s.sample_count > 1 || aspects == both => (aspects, [1, 1]),
        (None, _) => return Err(gap()),
    };
    // One pixel format in two Vulkan formats (chosen by the textures' usages) holds its texels in
    // two layouts.
    if source.format != destination.format {
        return Err(gap());
    }
    let one_d = |d: &TextureDescriptor| {
        matches!(
            d.texture_type,
            TextureType::Type1D | TextureType::Type1DArray
        )
    };
    let three_d = |d: &TextureDescriptor| d.texture_type == TextureType::Type3D;
    let mut size = size;
    if size[1] == 0 && (one_d(s) || one_d(d)) {
        size[1] = 1;
    }
    if size[2] == 0 && !(three_d(s) && three_d(d)) {
        size[2] = 1;
    }
    // Plain Metal takes a region that ends past the destination's edge, which its validation layer
    // stops, and lands the texels inside it (probe `copies_past_an_edge.m` in the conformance
    // crate). The edge is the one the level's last block rounds up to. A size of no whole blocks is
    // left as it is: plain Metal lands those by no one rule (`crate::texture::place`).
    if to.level < d.mipmap_level_count {
        let into = level_size(d, to.level);
        for (axis, grid) in [block[0], block[1], 1].into_iter().enumerate() {
            let inside = (into[axis].next_multiple_of(grid)).saturating_sub(to.origin[axis]);
            if inside > 0 && size[axis].is_multiple_of(grid) {
                size[axis] = size[axis].min(inside);
            }
        }
    }
    let region = |place: TexturePlace| Region {
        origin: place.origin,
        size,
    };
    let placed = (
        place(s, source.base, block, region(from), from.level, from.slice)?,
        place(d, destination.base, block, region(to), to.level, to.slice)?,
    );
    let (Some(from), Some(to)) = placed else {
        return Ok(None);
    };
    // One command's one extent copies both regions, and stops at an image's edge only where
    // that region does ("Copy regions for each image must be aligned to a multiple of the texel
    // block extent in each dimension, except at the edges of the image, where region extents
    // must match the edge of the image"): whole blocks that end inside one level's last block
    // past its edge and not the other's have no one extent. They go through a block of memory
    // (`copy_through_a_block`), read whole before any is written.
    let apart = from.size != to.size;
    // One subresource of one image, the textures one or a texture and its view, copies in the
    // general layout (`VUID-vkCmdCopyImage-srcImage-09460`); two textures in place over one
    // buffer may share bytes too. No command's source and destination share a byte
    // (`-pRegions-00124`). The same texels copy nothing, every one already its own. Metal leaves
    // a copy whose regions overlap undefined (Apple's `copy(from:...to:...)` page: "unexpected
    // behavior"); an Apple M3 Max reads the source whole before it writes, which slabs give
    // (`Slabs`).
    let shared = same && from.level == to.level && from.layer == to.layer;
    let slabs = match (source.rows, destination.rows, source.unit) {
        _ if shared && apart => cut(None, [1; 3], from.size),
        _ if shared => {
            let apart = (0..3).any(|axis| {
                let (a, b, extent) = (from.origin[axis], to.origin[axis], from.size[axis]);
                a + extent <= b || b + extent <= a
            });
            let shift = std::array::from_fn(|axis| {
                i128::from(to.origin[axis]) - i128::from(from.origin[axis])
            });
            cut((!apart).then_some(shift), [1; 3], from.size)
        }
        // A texture in place is of one color texel an element (`Buffer::new_texture`), a unit.
        (Some(a), Some(b), Some(unit)) if a.buffer == b.buffer => {
            let texel = u64::from(unit.bytes);
            let (a, b) = (first(a, &from, texel), first(b, &to, texel));
            let rows = meeting(a, b, from.size, texel);
            cut(rows, [u128::from(texel), 1, 1], from.size)
                .or_else(|| row_by_row(a, b, from.size, texel))
        }
        // Memory one of them shares with the other where the device lays its texels out as it
        // chooses (a texture placed in a heap), which the two then alias. Metal's validation takes
        // a copy between aliases in a placement heap only between buffers, between linear
        // textures of one row stride (rows in place, above), or of entire texture surfaces
        // (probe `overlapping_alias_copies.m` in the conformance crate): anything else is refused
        // as Metal refuses it. A whole level into a whole level between two heap textures, which is
        // how `copyFromTexture:toTexture:` reaches the runtime: no order.
        _ if !same && (source.bound.zip(destination.bound)).is_some_and(|(a, b)| a.meets(b)) => {
            let surface = |side: &Side<'_>, placed: &Placed| {
                side.rows.is_none() && whole_level(side.descriptor, side.base[0], placed)
            };
            if !(surface(source, &from) && surface(destination, &to)) {
                return Err(Error::Refused(Refusal::AliasingCopy {
                    pixel_format: formats.0,
                }));
            }
            None
        }
        _ => cut(None, [1; 3], from.size),
    };
    let slabs = match slabs {
        Some(None) => return Ok(None),
        slabs => slabs.flatten(),
    };
    Ok(Some(ImageCopy {
        from,
        to,
        aspect,
        shared,
        crosses: one_d(s) != one_d(d),
        slabs,
    }))
}

/// The blocks of `unit` along each axis of `placed`, the last of an axis a part of one where the
/// place stops at its level's edge.
fn blocks(placed: &Placed, unit: CopyUnit) -> [u32; 3] {
    let [width, height, depth] = placed.size;
    let [across, down] = unit.block;
    [width.div_ceil(across), height.div_ceil(down), depth]
}

/// The slabs of a copy of `size` texels from `shifts`: for each destination texel, or row, on
/// bytes of a source texel, or row, how far that source lies from it in the region (the source's
/// place less the destination's), along each axis in `units`: texels, or bytes along x between
/// two textures over one buffer. Regions of no shift share no byte, and copy as one slab. Shifts
/// all of 0 make every destination texel its own source: `Some(None)`, nothing to copy. Otherwise
/// an axis that every shift moves along, all one way, is cut no thicker than the least shift
/// along it in whole texels, so that no slab's source and destination share a byte; the slab at
/// the end the shifts point to goes first, so that no slab reads a byte an earlier one wrote (an
/// earlier slab's destination bytes that are a later one's source would be a shift the other
/// way). The cut is along the axis of fewest slabs, the first of them; `None` where no axis cuts.
fn cut(
    shifts: impl IntoIterator<Item = [i128; 3]>,
    units: [u128; 3],
    size: [u32; 3],
) -> Option<Option<Slabs>> {
    // Along each axis: the least shift's size, and whether a shift points toward lower and one
    // toward higher coordinates.
    let mut along = [(u128::MAX, false, false); 3];
    let (mut any, mut own) = (false, true);
    for shift in shifts {
        any = true;
        own &= shift == [0; 3];
        for ((least, lower, higher), shift) in along.iter_mut().zip(shift) {
            *least = (*least).min(shift.unsigned_abs());
            *lower |= shift < 0;
            *higher |= shift > 0;
        }
    }
    if !any {
        return Some(Some(Slabs::whole(size)));
    }
    if own {
        return Some(None);
    }
    (0..3)
        .filter_map(|axis| {
            let (least, lower, higher) = along[axis];
            let thickness = u32::try_from(least / units[axis]).ok()?;
            (thickness > 0 && !(lower && higher)).then_some((axis, thickness, higher))
        })
        .min_by_key(|&(axis, thickness, _)| size[axis].div_ceil(thickness))
        .map(|(axis, thickness, reversed)| {
            Some(Slabs::Across {
                axis,
                thickness,
                reversed,
            })
        })
}

/// The slabs of a copy of `size` texels of `texel` bytes between two regions of rows on one
/// buffer, from the region whose first texel is at `from` to the one at `to`, where no cut along
/// one axis orders them ([`cut`]): the rows one at a time ([`RowSlabs`]), each before every row
/// whose source its destination lies on. `None` where one destination row lies on a source row
/// before its own and another on one after its own ([`meeting`]'s shifts along y both ways), which
/// no order of whole rows taken from one end keeps, or where a row's destination lies less than a
/// texel from its own source.
fn row_by_row(from: Rows, to: Rows, size: [u32; 3], texel: u64) -> Option<Option<Slabs>> {
    let (mut lower, mut higher) = (false, false);
    for [_, y, _] in meeting(from, to, size, texel) {
        lower |= y < 0;
        higher |= y > 0;
    }
    let rows = RowSlabs {
        reversed: higher,
        shift: i128::from(to.offset) - i128::from(from.offset),
        step: i128::from(to.pitch) - i128::from(from.pitch),
        texel,
    };
    let thin = (0..size[1]).any(|k| rows.across(k, size[0]).is_some_and(|(t, _)| t == 0));
    (!(lower && higher) && !thin).then_some(Some(Slabs::Rows(rows)))
}

/// Whether `placed` is the whole of its level of a texture of `d` that starts at level `base` of
/// its image (a view's first level): what Metal's copies of entire texture surfaces copy.
fn whole_level(d: &TextureDescriptor, base: u32, placed: &Placed) -> bool {
    placed.origin == [0; 3] && placed.size == level_size(d, placed.level - base)
}

/// The width, height and depth in texels of level `level` of a texture of `d`, one it has.
fn level_size(d: &TextureDescriptor, level: u32) -> [u32; 3] {
    [d.width, d.height, d.depth].map(|e| (e >> level).max(1))
}

/// The levels `copyFromTexture:toTexture:` pairs first, of a source of `s` and a destination of
/// `d`, as `MTLBlitCommandEncoder.h` says: "sourceTexture must have a mip M with identical
/// dimensions as the first mip of destinationTexture: sourceLevel = M, destinationLevel = 0", or
/// the other way round. `None` where neither has one.
pub(crate) fn paired_levels(s: &TextureDescriptor, d: &TextureDescriptor) -> Option<(u32, u32)> {
    let holds = |of: &TextureDescriptor, size| {
        (0..of.mipmap_level_count).find(|&level| level_size(of, level) == size)
    };
    match holds(s, level_size(d, 0)) {
        Some(level) => Some((level, 0)),
        None => holds(d, level_size(s, 0)).map(|level| (0, level)),
    }
}

/// Of a texture whose texels of `texel` bytes lie in `rows`, where the first texel of `placed`
/// lies.
fn first(rows: Rows, placed: &Placed, texel: u64) -> Rows {
    Rows {
        offset: rows.offset
            + u64::from(placed.origin[1]) * rows.pitch
            + u64::from(placed.origin[0]) * texel,
        ..rows
    }
}

/// The shifts ([`cut`]) of a copy of `size` texels of `texel` bytes between two regions of rows on
/// one buffer (two textures in place over it, or a region of the buffer and a texture in place
/// over it), from the region whose first texel is at `from` to the one at `to`: for each
/// destination row on bytes of a source row, the destination row's first byte less the source
/// row's along x (in bytes, the source texel on a destination texel's bytes less that texel, in
/// the region), and the source row less the destination row along y. A row is no longer than its
/// pitch, so a source row meets at most the two destination rows whose starts lie nearest before
/// and after its own. Regions whose spans of bytes do not meet meet in no row.
fn meeting(from: Rows, to: Rows, size: [u32; 3], texel: u64) -> impl Iterator<Item = [i128; 3]> {
    let row = i128::from(size[0]) * i128::from(texel);
    let rows = i128::from(size[1]);
    let (first, pitch) = (i128::from(from.offset), i128::from(from.pitch));
    let (onto, onto_pitch) = (i128::from(to.offset), i128::from(to.pitch));
    let spans =
        first < onto + (rows - 1) * onto_pitch + row && onto < first + (rows - 1) * pitch + row;
    (0..if spans { rows } else { 0 }).flat_map(move |j| {
        let start = first + j * pitch;
        let k = (start - onto).div_euclid(onto_pitch);
        [k, k + 1].into_iter().filter_map(move |k| {
            let shift = onto + k * onto_pitch - start;
            ((0..rows).contains(&k) && shift.abs() < row).then_some([shift, j - k, 0])
        })
    })
}

/// Whether Apple defines mipmaps of `pf`: a colour-renderable, filterable format, which is not a
/// depth or stencil, compressed, YCbCr or integer one ("generateMipmapsForTexture:").
pub(crate) fn mipmapped(pf: PixelFormat) -> bool {
    !formats::is_depth_stencil(pf)
        && formats::block_extent(pf).is_none()
        && !formats::ycbcr(pf)
        && formats::sampled_type(pf) == Some(SampledType::Float)
}

/// Whether the average of texels of an image that holds `pf` as `emulation` is the average of the
/// pixel format's values: the image holds each channel as one channel, of the same values or of
/// linear codes of them, as the extended-range formats' are but the `_sRGB` ones'.
pub(crate) fn averaged(pf: PixelFormat, emulation: FormatEmulation) -> bool {
    !crate::texture::srgb_codes(pf)
        && matches!(
            emulation,
            FormatEmulation::Direct
                | FormatEmulation::SwizzledView
                | FormatEmulation::AlphaInRed
                | FormatEmulation::RotatedView
                | FormatEmulation::XChannel
                | FormatEmulation::ExtendedRangeUnorm
        )
}

/// Whether a blit of an image that holds `pf` as `emulation` makes a level of the pixel format:
/// it averages the format's values ([`averaged`]), and no second plane is left unmade.
pub(crate) fn filtered(pf: PixelFormat, emulation: FormatEmulation) -> bool {
    averaged(pf, emulation) && formats::second_plane(pf).is_none()
}

/// The refusal of the levels of a texture of `d`, which neither the device's blits nor the
/// runtime's draws make.
pub(crate) fn unfiltered(d: &TextureDescriptor) -> Error {
    Error::Unsupported(Gap::MipmapFilter {
        pixel_format: d.pixel_format,
        usage: d.usage,
        texture_type: d.texture_type,
        size: [d.width, d.height, d.depth],
        levels: d.mipmap_level_count,
    })
}

/// Whether the device's blits of the features `blits` make the levels of an image of `image` that
/// holds `pf`, in `format`, as `emulation`: they move the image's own format, so it is the one
/// held, whose texels average as the pixel format's do ([`filtered`]), and the device takes the
/// blits in its optimal tiling.
pub(crate) fn makes_levels(
    core: &Core,
    (pf, emulation): (PixelFormat, FormatEmulation),
    [format, image]: [vk::Format; 2],
    blits: vk::FormatFeatureFlags2,
) -> bool {
    format == image && filtered(pf, emulation) && core.format_features(image).1.contains(blits)
}

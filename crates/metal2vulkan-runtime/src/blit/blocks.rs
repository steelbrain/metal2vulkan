//! Blit copies of textures held as their blocks ([`crate::texture::blocks`]): each moves the
//! blocks, between buffers, and never the image shaders sample.
//!
//! Copies into such textures share their barriers. The first opens a run ([`BlocksRun`]) behind a
//! blit's first barrier; one that reads and writes no block another of the run wrote, and writes
//! none another read, goes beside them with no barrier; and the run closes before the encoder's next
//! command of another kind and at its end, where the unpacks of all of them stand between three
//! barriers. So a program that fills an atlas tile by tile, or a chain of levels, in one encoder
//! pays three barriers more than its copies' own, whatever the tiles. A copy out of the blocks into a
//! buffer is a blit as any other, between two barriers.
//!
//! A region copied onto blocks of its own source is read whole before any is written, through memory
//! of the runtime's own ([`Metrics::aside_copies`](crate::Metrics::aside_copies)), as the copies of
//! textures the device decodes read theirs (`Slabs`).

use super::*;
use crate::texture::blocks::{BlockRows, Blocks, Boxed, Unpacks, MOST};
use crate::texture::Image;

/// Copies into the blocks of textures, recorded, with the unpacks they noted, which nothing
/// follows yet.
pub(super) struct BlocksRun {
    command: vk::CommandBuffer,
    unpacks: Unpacks,
    /// The blocks they read, and the image of the texture that holds them.
    read: Vec<(vk::Image, Boxed)>,
}

/// What a copy into the blocks of a texture reads.
#[derive(Clone, Copy)]
enum Reads<'a> {
    /// A buffer, and the `(offset, len)` byte span in it the copy reads.
    Buffer(&'a Buffer, (u64, u64)),
    /// The blocks of the pairs a texture copy moves, each the box it reads and the one it writes.
    Texture(&'a Texture, &'a Image),
}

impl BlocksRun {
    /// Whether a copy of `pairs`, each the blocks it reads of `source`, where it reads a texture's,
    /// and those it writes of `image`, may run at once with those of the run.
    fn takes(&self, source: Option<&Image>, image: &Image, pairs: &[(Boxed, Boxed)]) -> bool {
        let read = |boxed: &Boxed| {
            (self.read.iter()).any(|(of, read)| *of == image.handle() && read.meets(boxed))
        };
        self.unpacks.len() + pairs.len() <= MOST
            && self.read.len() + pairs.len() <= MOST
            && pairs.iter().all(|(from, to)| {
                !self.unpacks.meets(image, to)
                    && !read(to)
                    && source.is_none_or(|source| !self.unpacks.meets(source, from))
            })
    }

    /// Records the unpacks, which end the run.
    ///
    /// Err: what taking the memory their texels pass through answers, with none recorded.
    ///
    /// # Safety
    ///
    /// As [`Unpacks::encode`], `building`'s current command buffer the run's.
    pub(super) unsafe fn finish(
        mut self,
        core: &Arc<Core>,
        building: &mut Building,
    ) -> Result<(), Error> {
        // SAFETY: the caller's contract.
        unsafe { (self.unpacks).encode(core, self.command, building) }
    }
}

impl BlitCommandEncoder {
    /// The run a copy of `pairs` into `texture`, whose image `image` is, goes into: the open one
    /// where it may, else a new one, behind a barrier. It keeps the texture and what the copy
    /// reads.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    fn blocks_run(
        &mut self,
        from: Reads<'_>,
        (texture, image): (&Texture, &Image),
        pairs: &[(Boxed, Boxed)],
    ) -> Result<(&Core, &mut Building, &mut BlocksRun), Error> {
        let source = match from {
            Reads::Buffer(..) => None,
            Reads::Texture(_, image) => Some(image),
        };
        let beside = {
            let building = recording(&mut self.building);
            let plain = match from {
                Reads::Buffer(buffer, _) => buffer.managed_overs().is_none(),
                Reads::Texture(..) => true,
            };
            let taken = match &self.run {
                Some(Run::Blocks(run)) => run.takes(source, image, pairs),
                _ => false,
            };
            taken && plain && !building.aliased() && !building.copies_over()
        };
        if beside {
            let building = recording(&mut self.building);
            match from {
                Reads::Buffer(buffer, (offset, len)) => {
                    building.keep_ranged(buffer);
                    building.read_buffer_span(buffer, offset, len);
                }
                Reads::Texture(source, _) => building.keep_texture(source),
            }
            building.keep_texture(texture);
        } else {
            let (_, building) = self.parts();
            let into = Touched::Texture(texture, Reached::Texture(texture.object()));
            let read = match from {
                Reads::Buffer(buffer, span) => Touched::Buffer(buffer, Some(span)),
                Reads::Texture(source, _) => {
                    Touched::Texture(source, Reached::Texture(source.object()))
                }
            };
            let command = building.touch(&[(read, Access::Read), (into, Access::Write)])?;
            building.order(command, &[], Metric::BlitBarriers);
            self.run = Some(Run::Blocks(BlocksRun {
                command,
                unpacks: Unpacks::default(),
                read: Vec::new(),
            }));
        }
        let building = recording(&mut self.building);
        // Until the run closes.
        building.wrote_memory();
        let Some(Run::Blocks(run)) = &mut self.run else {
            unreachable!("the run opened above or open before")
        };
        if let Some(source) = source {
            run.read
                .extend(pairs.iter().map(|(from, _)| (source.handle(), *from)));
        }
        Ok((&self.core, building, run))
    }

    /// [`buffer_copy`](Self::buffer_copy) of a texture held as its `blocks`, whose `side` has no
    /// copy unit of its image's: checked as a copy of a compressed texture the device decodes is,
    /// then the blocks copied between the two buffers, at any offset and any stride, which no
    /// copy between buffers bounds.
    pub(super) fn blocks_copy(
        &mut self,
        (texture, side): (&Texture, Side<'_>),
        (blocks, image): (&Blocks, &Image),
        (at, size): (TexturePlace, [u32; 3]),
        (buffer, lies): (&Buffer, Lies),
        into_image: bool,
    ) -> Result<(), Error> {
        let BufferLayout {
            bytes_per_row,
            bytes_per_image,
            ..
        } = lies.layout;
        let side = Side {
            unit: Some(blocks.unit()),
            ..side
        };
        let Some(copy) = buffer_copy(&side, at, size, lies, into_image)? else {
            return Ok(());
        };
        let boxed = blocks.boxed(&copy.placed, 1);
        let (vk_buffer, base) = buffer.device_range();
        let span = (copy.offset - base, copy.buffer_span);
        // The stride of one row alone is not read, nor that of one image, by Metal either.
        let outside = BlockRows {
            buffer: vk_buffer,
            at: copy.offset,
            row: bytes_per_row,
            slice: bytes_per_image,
        };
        if into_image {
            let ready = blocks.ready()?;
            let pair = [(boxed, boxed)];
            let from = Reads::Buffer(buffer, span);
            let (_, _, run) = self.blocks_run(from, (texture, image), &pair)?;
            let BlocksRun {
                command, unpacks, ..
            } = run;
            // SAFETY: the run's command buffer records outside any render pass and keeps the
            // texture and the buffer until it retires; the region lies in the buffer's device
            // range and the box in the texture (`buffer_copy`); the run took it, so nothing in it
            // reads or writes the box, and a barrier stands before it.
            unsafe { blocks.copy_in(*command, (image, ready), boxed, &outside, unpacks) };
            return Ok(());
        }
        let (core, building) = self.parts();
        let reached = Reached::Texture(texture.object());
        let command = building.touch(&sides((texture, reached), (buffer, Some(span)), false))?;
        // SAFETY: as above, between a blit's two barriers.
        unsafe {
            building.order(command, &[], Metric::BlitBarriers);
            blocks.copy_out(command, &boxed, &outside);
            close(core, building, command, &[], None);
        }
        Ok(())
    }

    /// Copies the regions `copies`, each checked ([`texture_copy`]) and of `slices` slices from
    /// its own, between the blocks of `source` and `destination`, the two of one format.
    ///
    /// Err: what taking memory returns for a region onto blocks of its own source; as
    /// [`Blocks::ready`]; [`Error::Vulkan`] where the command buffer cannot record.
    pub(super) fn blocks_between(
        &mut self,
        (source, destination): (&Texture, &Texture),
        copies: &[ImageCopy],
        slices: u32,
    ) -> Result<(), Error> {
        let (Some((from, from_image)), Some((to, image))) =
            (source.in_blocks(), destination.in_blocks())
        else {
            return Err(Error::Unsupported(Gap::TextureCopy {
                source: source.descriptor().pixel_format,
                destination: destination.descriptor().pixel_format,
            }));
        };
        if copies.is_empty() {
            return Ok(());
        }
        let pairs: Vec<(Boxed, Boxed)> = (copies.iter())
            .map(|copy| (from.boxed(&copy.from, slices), to.boxed(&copy.to, slices)))
            .collect();
        let ready = to.ready()?;
        let one = from_image.handle() == image.handle();
        // The memory of each region that lies on its own source.
        let asides = (pairs.iter())
            .map(|(from, to)| {
                let len = (one && from.meets(to)).then(|| from.len());
                len.map(|len| {
                    let core = &self.core;
                    let memory = core.take_memory(MemoryClass::Private, len, Site::PrivateTake)?;
                    Ok(Arc::new(Block::new(memory, Arc::clone(core))))
                })
                .transpose()
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let read = Reads::Texture(source, from_image);
        let (core, building, run) = self.blocks_run(read, (destination, image), &pairs)?;
        let BlocksRun {
            command, unpacks, ..
        } = run;
        let command = *command;
        let into = (image, ready);
        for ((from_box, to_box), aside) in pairs.iter().zip(&asides) {
            // SAFETY: the run's command buffer records outside any render pass and keeps both
            // textures and the memory aside until it retires; both boxes lie in their textures, as
            // many blocks each (`texture_copy`); the run took them, so nothing in it writes the one
            // or reaches the other, and a barrier stands before it; the boxes share no block but
            // where one goes aside, whose two copies have a barrier between them.
            unsafe {
                let Some(aside) = aside else {
                    to.copy_across(command, into, *to_box, (from, from_box), unpacks);
                    continue;
                };
                building.keep_block(aside);
                building.count(Metric::AsideCopies);
                building.count_by(Metric::AsideCopyBytes, from_box.len());
                let (buffer, at) = aside.memory.range(0);
                let rows = from_box.packed(buffer, at);
                from.copy_out(command, from_box, &rows);
                staged(core, building, command);
                to.copy_in(command, into, *to_box, &rows, unpacks);
            }
        }
        Ok(())
    }
}

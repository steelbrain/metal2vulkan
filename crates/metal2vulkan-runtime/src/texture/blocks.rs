//! The blocks of a texture whose compressed format the device does not decode, and the image they
//! are unpacked into (`Plan`'s `unpacked`).
//!
//! Metal gives every Mac with Apple silicon the ASTC, ETC2 and EAC formats; many a Vulkan device
//! samples none of them. Such a texture is held twice:
//!
//! - **The blocks** lie in one Private buffer of the texture's own, or, of a texture in a heap, in
//!   its range of the heap behind the image ([`behind`]), every level and slice tight, a cube's faces
//!   and a 3D texture's planes each a slice.
//!   They are the texture's contents: `replaceRegion`, `getBytes`, each copy of a blit encoder and
//!   the contents a consumer saves ([`super::contents`]) are copies of these bytes, exact, and no
//!   texel is ever packed again.
//! - **The image** is an optimal one of `R8G8B8A8_UNORM`, or of `R8G8B8A8_SRGB` for an sRGB format,
//!   and for an EAC format of 11 bits a channel of `R16_UNORM`, `R16_SNORM` or their two-channel
//!   forms, made and sampled as any texture of those is. No copy of a program's reads or writes it. A
//!   kernel of the runtime's own ([`OwnKernel::AstcUnpack`], [`OwnKernel::EtcUnpack`]) writes its
//!   texels from the blocks, on the GPU, behind the copies that changed them, into memory they pass
//!   through, which a copy fills the image from: a storage image would hold them with one step less
//!   and is sampled slower on some cards.
//!
//! **The two cannot differ.** The buffer is [`Blocks`]' own and leaves this module in no form a
//! command could write it through. What writes it ([`Blocks::copy_in`], [`Blocks::copy_across`])
//! notes the unpack of the same blocks in the [`Unpacks`] it is given, in the same call; the first
//! fill ([`Unwritten`]) records the image's with it. And the texture has no copy unit
//! (`TextureInner::unit`), so a copy that does not ask for its blocks is answered the typed refusal
//! every format without one gets, never a copy of the image.
//!
//! **Unpacks go together.** Copies keep theirs until something else is recorded or one meets the
//! blocks of an earlier one, at most [`MOST`]; then they are recorded at once
//! ([`Unpacks::record`]): a barrier, the dispatches, a barrier, the copies into the images, a
//! barrier. A blit encoder's stand at its end or before its next command that is no such copy
//! (`crate::blit`), an upload's at its end (`crate::submit`).
//!
//! **What an upload's copy into the blocks waits for.** It records no barrier ahead of itself: each
//! reader and writer of the blocks submitted before it is ordered already (one only committed may
//! run behind it, the program's race with any texture's `replaceRegion`). A blit's copy out of
//! them, or across to another texture's, is behind the barrier its blit closes with, which every
//! later command waits at (`crate::blit::close`); an upload's own unpacks end with one, and are
//! recorded before a call that writes blocks they read ([`Unpacks::meets`]); and `getBytes` and a
//! contents export wait on the CPU for their copy to complete before they return, their last
//! barrier being to the host alone.
//!
//! **In a heap** another resource may lie over the same bytes, whose uses the blocks' own barriers
//! know nothing of. An upload's copy there is behind a barrier of its own, and its unpacks are
//! recorded with it, so that no later call's write of the bytes, by way of the other, comes between
//! the two (`crate::submit`'s `Work::blocks`). A command's copy is ordered as any use of a heap's
//! resource is (`crate::alias`), and never shares a run with others while two resources meet. Blocks
//! and image are one placement: what writes over either leaves both undefined.
//!
//! **The passing memory** is a block of the runtime's arena (`crate::arena`), which each command
//! buffer that reaches it keeps until it retires: as long as the texels, at most [`PIECE`]. What
//! passes it goes in pieces, each through the same memory behind the last one's copies.

use super::*;
use crate::arena;
use crate::bound::Size;
use crate::command::Building;
use crate::pipeline::PUSH_STAGES;
use crate::record::EVERY_ACCESS;
use metal2vulkan::bind::{AstcDecode, EtcDecode};
use metal2vulkan::pipeline::{OwnKernel, UnpackBlock};

/// The most unpacks kept before they are recorded: a bound on the looks each copy makes for one
/// that meets its blocks.
pub(crate) const MOST: usize = 64;

/// The most bytes of texels a piece of the unpacks passes to its images at once: 16 MiB.
const PIECE: u64 = 16 << 20;

/// The least passing memory an upload asks for: 4 MiB, which a row of blocks of any texture fits
/// in. Its calls each ask before they are recorded, and cannot know how many follow.
const SHARED: u64 = 4 << 20;

/// What the texels of a box start at in the passing memory: a whole number of texels, on a line of
/// the GPU's own.
const ALIGN: u64 = 256;

/// The formats an image of `format` lists for its views, as that of any texture of an 8-bit format
/// with an sRGB twin does: its own, and the twin's, which Metal views the texture in. None for a
/// format of 16-bit channels, which is viewed as itself alone.
pub(super) fn listed(format: vk::Format) -> Vec<vk::Format> {
    let [linear, srgb] = [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB];
    match format {
        format if format == linear => vec![linear, srgb],
        format if format == srgb => vec![srgb, linear],
        _ => Vec::new(),
    }
}

/// How a block's texels are decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Decode {
    Astc(AstcDecode),
    /// ETC2 or EAC, sRGB or not.
    Etc(EtcDecode, bool),
}

impl Decode {
    /// That of `format`'s blocks: ASTC of 8 bits a channel, linear or sRGB, and every ETC2 and EAC
    /// format. `None` for every other.
    fn of(format: PixelFormat) -> Option<Decode> {
        let srgb = formats::srgb_raw_twin(format).is_some();
        let etc = || EtcDecode::of(format).map(|decode| Decode::Etc(decode, srgb));
        match AstcDecode::of(format) {
            Some(decode) => (!decode.hdr).then_some(Decode::Astc(decode)),
            None => etc(),
        }
    }

    /// The texels of a block, across and down.
    fn footprint(self) -> [u32; 2] {
        match self {
            Decode::Astc(decode) => decode.block_extent(),
            Decode::Etc(..) => [4, 4],
        }
    }

    /// The bytes of a block.
    fn block(self) -> u32 {
        match self {
            Decode::Astc(_) => AstcDecode::BLOCK_BYTES,
            Decode::Etc(decode, _) => decode.block_bytes(),
        }
    }

    /// The bytes of a texel of the image.
    fn texel(self) -> u32 {
        match self {
            Decode::Astc(_) => 4,
            Decode::Etc(decode, _) => decode.unpacked_bytes(),
        }
    }

    /// Whether the image's channels are 8-bit codes, of a format every device renders into.
    fn bytes(self) -> bool {
        match self {
            Decode::Astc(_) => true,
            Decode::Etc(decode, _) => !decode.eleven_bit(),
        }
    }

    fn kernel(self) -> OwnKernel {
        match self {
            Decode::Astc(_) => OwnKernel::AstcUnpack,
            Decode::Etc(decode, _) => OwnKernel::EtcUnpack(decode),
        }
    }

    /// What every texel of a block of zeros reads, which a new texture's image is cleared to: of
    /// ASTC, whose block of zeros is an error block, Metal's opaque magenta.
    fn zeros(self) -> [f32; 4] {
        let Decode::Etc(decode, srgb) = self else {
            return [1.0, 0.0, 1.0, 1.0];
        };
        let texel = decode.unpacked(&[0; 16], [1, 1, 1]);
        if decode.eleven_bit() {
            let mut color = [0.0, 0.0, 0.0, 1.0];
            for (color, &code) in color.iter_mut().zip(texel.as_chunks::<2>().0) {
                *color = match decode {
                    EtcDecode::R11Snorm | EtcDecode::Rg11Snorm => {
                        f32::from(i16::from_le_bytes(code)) / 32767.0
                    }
                    _ => f32::from(u16::from_le_bytes(code)) / 65535.0,
                };
            }
            return color;
        }
        std::array::from_fn(|channel| {
            let code = f32::from(texel[channel]) / 255.0;
            // Its colours are black or nearly, on the straight part of the sRGB curve.
            match srgb && channel < 3 {
                true => code / 12.92,
                false => code,
            }
        })
    }
}

/// The usages of the image's uses, those of any other texture of its format that shaders read:
/// sampled, and copied. The colour attachment usage is added as theirs is ([`Plan::own_usage`]).
pub(super) fn usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
}

/// How a texture's blocks are unpacked into its image: their decode, and whether the image is 3D.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unpacking {
    decode: Decode,
    pub(super) volume: bool,
}

impl Unpacking {
    /// Whether the image takes the colour attachment usage ([`Plan::own_usage`]): a 2D one of a
    /// format every device renders into.
    pub(super) fn attached(self) -> bool {
        !self.volume && self.decode.bytes()
    }
}

/// How the blocks of a texture of `d` are unpacked where the device does not sample their format:
/// ASTC of 8 bits a channel, linear or sRGB, ETC2 and EAC ([`Decode::of`]), in each type Metal makes
/// a texture of these blocks in (2D, cube, an array of either, and of ASTC 3D), whatever its usage.
/// `None` for every other texture, which is then refused as one no Vulkan format holds.
pub(super) fn unpacked(d: &TextureDescriptor) -> Option<Unpacking> {
    use TextureType as T;
    let volume = match d.texture_type {
        T::Type2D | T::Type2DArray | T::Cube | T::CubeArray => false,
        T::Type3D => true,
        _ => return None,
    };
    let decode = Decode::of(d.pixel_format)?;
    let made = !volume || matches!(decode, Decode::Astc(_));
    made.then_some(Unpacking { decode, volume })
}

/// The slices of each level of a texture held as its blocks.
#[derive(Clone, Copy, Debug)]
enum Slices {
    /// The layers of its image, as many at each level.
    Layers(u32),
    /// The planes of a 3D image, of the first level's count: each level has half the last's.
    Planes(u32),
}

impl Slices {
    fn of_level(self, level: u32) -> u32 {
        match self {
            Slices::Layers(layers) => layers,
            Slices::Planes(planes) => (planes >> level).max(1),
        }
    }
}

/// A box of blocks of a texture: of one level of its image, of `slices` slices from `layer`, each a
/// layer of the image or a plane of a 3D one, the first block and how many of them, across and
/// down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Boxed {
    level: u32,
    layer: u32,
    slices: u32,
    first: [u32; 2],
    count: [u32; 2],
    /// The bytes of a block.
    bytes: u32,
}

impl Boxed {
    /// Whether the two hold a block both.
    pub(crate) fn meets(&self, other: &Boxed) -> bool {
        let meet = |a: u32, a_len: u32, b: u32, b_len: u32| {
            u64::from(a) < u64::from(b) + u64::from(b_len)
                && u64::from(b) < u64::from(a) + u64::from(a_len)
        };
        self.level == other.level
            && meet(self.layer, self.slices, other.layer, other.slices)
            && (0..2).all(|axis| {
                meet(
                    self.first[axis],
                    self.count[axis],
                    other.first[axis],
                    other.count[axis],
                )
            })
    }

    /// The bytes of its blocks.
    pub(crate) fn len(&self) -> u64 {
        [self.count[0], self.count[1], self.slices]
            .into_iter()
            .fold(u64::from(self.bytes), |len, count| len * u64::from(count))
    }

    /// Its blocks packed at `at` in `buffer`.
    pub(crate) fn packed(&self, buffer: vk::Buffer, at: u64) -> BlockRows {
        let row = u64::from(self.count[0]) * u64::from(self.bytes);
        BlockRows {
            buffer,
            at,
            row,
            slice: row * u64::from(self.count[1]),
        }
    }
}

/// Where the rows of a box's blocks lie in a buffer: the first block's first byte, and the bytes
/// from one row to the next and from one slice to the next.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockRows {
    pub(crate) buffer: vk::Buffer,
    pub(crate) at: u64,
    pub(crate) row: u64,
    pub(crate) slice: u64,
}

/// The copies of the blocks of a box of `count` blocks and `slices` slices from where `from` says
/// they lie to where `to` does: one a row, or one for each slice, or for all, that lie packed in
/// both.
fn regions(from: &BlockRows, to: &BlockRows, boxed: &Boxed) -> Vec<vk::BufferCopy> {
    let [across, down] = boxed.count.map(u64::from);
    let (row, slices) = (across * u64::from(boxed.bytes), u64::from(boxed.slices));
    let rows_packed = down == 1 || (from.row == row && to.row == row);
    let slice = row * down;
    let packed = rows_packed && (slices == 1 || (from.slice == slice && to.slice == slice));
    let (slices, rows, size) = match (packed, rows_packed) {
        (true, _) => (1, 1, slice * slices),
        (false, true) => (slices, 1, slice),
        (false, false) => (slices, down, row),
    };
    (0..slices)
        .flat_map(|slice| (0..rows).map(move |row| (slice, row)))
        .map(|(slice, row)| vk::BufferCopy {
            src_offset: from.at + slice * from.slice + row * from.row,
            dst_offset: to.at + slice * to.slice + row * to.row,
            size,
        })
        .collect()
}

/// The first byte of each level of a texture of `extent` texels and `slices` in its buffer, for
/// blocks of `footprint` and of `block` bytes, and the bytes of them all: level after level, each
/// its slices one after another, each slice its rows of blocks.
fn laid(
    extent: [u32; 2],
    (footprint, block): ([u32; 2], u32),
    levels: u32,
    slices: Slices,
) -> (Vec<u64>, u64) {
    let mut len = 0;
    let starts = (0..levels)
        .map(|level| {
            let start = len;
            let [across, down] = blocks_of(extent, footprint, level).map(u64::from);
            len += across * down * u64::from(block) * u64::from(slices.of_level(level));
            start
        })
        .collect();
    (starts, len)
}

/// The size of `level` of a texture of `extent`, in texels.
fn texels_of(extent: [u32; 2], level: u32) -> [u32; 2] {
    extent.map(|e| (e >> level).max(1))
}

/// The blocks of `footprint` of a slice of `level` of a texture of `extent`, across and down.
fn blocks_of(extent: [u32; 2], footprint: [u32; 2], level: u32) -> [u32; 2] {
    let [width, height] = texels_of(extent, level);
    let [across, down] = footprint;
    [width.div_ceil(across), height.div_ceil(down)]
}

/// How the blocks of a texture of `d` and of `layers` layers lie, unpacked as `how` says: the slices
/// of its levels, each level's first byte, and the bytes of them all.
fn lies(d: &TextureDescriptor, layers: u32, how: Unpacking) -> (Slices, Vec<u64>, u64) {
    let slices = match how.volume {
        true => Slices::Planes(d.depth),
        false => Slices::Layers(layers),
    };
    let (starts, len) = laid(
        [d.width, d.height],
        (how.decode.footprint(), how.decode.block()),
        d.mipmap_level_count,
        slices,
    );
    (slices, starts, len)
}

/// The memory a texture of `d` and of `layers` layers takes of a heap, unpacked as `how` says: its
/// image, of the requirements `own`, and the blocks behind it, on a granularity page of their own, as
/// a buffer beside an image lies. And the blocks' first byte from the texture's.
pub(super) fn behind(
    core: &Core,
    own: vk::MemoryRequirements,
    (d, layers): (&TextureDescriptor, u32),
    how: Unpacking,
) -> (vk::MemoryRequirements, u64) {
    let (_, _, len) = lies(d, layers, how);
    // Both powers of two.
    let at = own.size.next_multiple_of(core.granularity.max(ALIGN));
    let both = vk::MemoryRequirements {
        size: at + len,
        alignment: own.alignment.max(ALIGN),
        ..own
    };
    (both, at)
}

/// The blocks of a texture and what unpacks them (the module docs). Its image holds it, so what
/// keeps the image, a command buffer or an upload, keeps the blocks.
pub(crate) struct Blocks {
    core: Arc<Core>,
    decode: Decode,
    /// The texels of a slice of the first level.
    extent: [u32; 2],
    slices: Slices,
    /// Each level's first byte from the texture's.
    starts: Vec<u64>,
    len: u64,
    /// The memory they lie in, of their own or a heap's, and the first one's byte there.
    block: Arc<Block>,
    first: u64,
}

/// What a copy into the blocks needs made before it is recorded: the kernel.
#[derive(Clone, Copy)]
pub(crate) struct Ready(vk::Pipeline);

impl Blocks {
    /// The blocks of a texture of `d` and of `layers` layers, unpacked as `how` says: in memory of
    /// their own, which the texture's move home fills ([`Unwritten`]), or from a byte of a heap's
    /// block (`placed`), which holds them ([`behind`]) and whose bytes they then are.
    ///
    /// Err: what taking the memory answers.
    pub(super) fn new(
        core: &Arc<Core>,
        (d, layers): (&TextureDescriptor, u32),
        how: Unpacking,
        placed: Option<(Arc<Block>, u64)>,
    ) -> Result<Box<Blocks>, Error> {
        let (slices, starts, len) = lies(d, layers, how);
        let (block, first) = match placed {
            Some(placed) => placed,
            None => {
                let memory = core.take_memory(MemoryClass::Private, len, Site::Texture)?;
                (Arc::new(Block::new(memory, Arc::clone(core))), 0)
            }
        };
        Ok(Box::new(Blocks {
            core: Arc::clone(core),
            decode: how.decode,
            extent: [d.width, d.height],
            slices,
            starts,
            len,
            block,
            first,
        }))
    }

    /// The unit a copy of the texture's bytes moves: a block.
    pub(crate) fn unit(&self) -> CopyUnit {
        CopyUnit {
            aspect: vk::ImageAspectFlags::COLOR,
            bytes: self.decode.block(),
            block: self.decode.footprint(),
        }
    }

    /// The fill of the texture's making.
    pub(super) fn unwritten(&self) -> Unwritten {
        let (buffer, start) = self.block.memory.range(self.first);
        Unwritten {
            buffer,
            start,
            len: self.len,
            color: self.decode.zeros(),
        }
    }

    /// The blocks of `placed`, a region of the texture or of a view of it checked against its
    /// block grid ([`place`]), on each of `slices` layers from its own; of a 3D texture, in each
    /// plane of the region.
    pub(crate) fn boxed(&self, placed: &Placed, slices: u32) -> Boxed {
        let footprint = self.decode.footprint();
        let of = |axis: usize| {
            let (origin, size) = (placed.origin[axis], placed.size[axis]);
            (origin / footprint[axis], size.div_ceil(footprint[axis]))
        };
        let ((x, across), (y, down)) = (of(0), of(1));
        let (layer, slices) = match self.slices {
            Slices::Layers(_) => (placed.layer, slices),
            Slices::Planes(_) => (placed.origin[2], placed.size[2]),
        };
        Boxed {
            level: placed.level,
            layer,
            slices,
            first: [x, y],
            count: [across, down],
            bytes: self.decode.block(),
        }
    }

    /// The bytes from a row of blocks of `level` to the next, and from a slice to the next.
    fn strides(&self, level: u32) -> [u64; 2] {
        let footprint = self.decode.footprint();
        let [across, down] = blocks_of(self.extent, footprint, level).map(u64::from);
        let block = u64::from(self.decode.block());
        [across * block, across * down * block]
    }

    /// The byte of the first block of `boxed` in the memory they lie in.
    fn offset(&self, boxed: &Boxed) -> u64 {
        let [row, slice] = self.strides(boxed.level);
        self.first
            + self.starts[boxed.level as usize]
            + u64::from(boxed.layer) * slice
            + u64::from(boxed.first[1]) * row
            + u64::from(boxed.first[0]) * u64::from(self.decode.block())
    }

    /// Where the blocks of `boxed` lie. Never outside this module: it names the buffer.
    fn rows(&self, boxed: &Boxed) -> BlockRows {
        let [row, slice] = self.strides(boxed.level);
        let (buffer, at) = self.block.memory.range(self.offset(boxed));
        BlockRows {
            buffer,
            at,
            row,
            slice,
        }
    }

    /// Makes what a copy into the blocks needs: the kernel, once a device.
    ///
    /// Err: [`Error::Translation`] or [`Error::Vulkan`] where it cannot be made.
    pub(crate) fn ready(&self) -> Result<Ready, Error> {
        let core = &self.core;
        Ok(Ready(core.own.pipeline(core, self.decode.kernel())?))
    }

    /// Memory for the texels of `into`, copied into by an upload, to pass through, with those of
    /// the upload's other calls ([`Unpacks::pass_through`]).
    ///
    /// Err: what taking the memory answers.
    pub(crate) fn passing(&self, into: &[Boxed]) -> Result<Arc<Block>, Error> {
        let len: u64 = (into.iter())
            .map(|boxed| self.shape(boxed).len().next_multiple_of(ALIGN))
            .sum();
        Ok(arena::take(&self.core, len.clamp(SHARED, PIECE), PIECE)?.0)
    }

    /// The size in texels of the blocks of `boxed`, which stop at the level's edge.
    fn texels(&self, boxed: &Boxed) -> [u32; 2] {
        let level = texels_of(self.extent, boxed.level);
        let footprint = self.decode.footprint();
        std::array::from_fn(|n| {
            let first = boxed.first[n] * footprint[n];
            (boxed.count[n] * footprint[n]).min(level[n] - first)
        })
    }

    /// What the texels of `boxed` take of the passing memory.
    fn shape(&self, boxed: &Boxed) -> Shaped {
        let [width, height] = self.texels(boxed).map(u64::from);
        let [row, slice] = self.strides(boxed.level);
        let [across, down] = boxed.count.map(u64::from);
        let [_, high] = self.decode.footprint().map(u64::from);
        let texel = u64::from(self.decode.texel());
        // A level's slice is far below 4 GiB.
        let first = (down - 1) * row + across * u64::from(self.decode.block());
        Shaped {
            slices: boxed.slices,
            rows: boxed.count[1],
            slice: width * height * texel,
            row: width * high * texel,
            most: ((u64::from(u32::MAX) - first) / slice + 1).min(u64::from(boxed.slices)) as u32,
        }
    }

    /// Records the copy of the blocks `boxed` from where `from` says they lie, and notes in
    /// `unpacks` that `image`, the texture's, takes them. `ready` is this texture's.
    ///
    /// # Safety
    ///
    /// `command` is recording outside a rendering, and what holds it keeps `image` and the buffer
    /// `from` names, every byte of whose rows it holds, until it retires; `unpacks` is `command`'s
    /// and is recorded into it, and meets neither `boxed` nor what they were copied from
    /// ([`Unpacks::meets`]); `boxed` is of the texture ([`boxed`](Self::boxed)); a barrier before
    /// it orders what wrote these blocks or those bytes.
    pub(crate) unsafe fn copy_in(
        &self,
        command: vk::CommandBuffer,
        (image, ready): (&Image, Ready),
        boxed: Boxed,
        from: &BlockRows,
        unpacks: &mut Unpacks,
    ) {
        let to = self.rows(&boxed);
        // SAFETY: the caller's contract; the box's blocks lie in the texture's memory.
        unsafe { self.copy(command, from, &to, &boxed) };
        unpacks.note(self, (image, ready), boxed);
    }

    /// As [`copy_in`](Self::copy_in), from the blocks `from` of `source`, another texture's or
    /// this one's own.
    ///
    /// # Safety
    ///
    /// As [`copy_in`](Self::copy_in); what holds `command` keeps `source` too; `from` is of
    /// `source`, as many blocks as `boxed`, and shares none with it.
    pub(crate) unsafe fn copy_across(
        &self,
        command: vk::CommandBuffer,
        (image, ready): (&Image, Ready),
        boxed: Boxed,
        (source, from): (&Blocks, &Boxed),
        unpacks: &mut Unpacks,
    ) {
        // SAFETY: the caller's contract.
        unsafe { self.copy_in(command, (image, ready), boxed, &source.rows(from), unpacks) }
    }

    /// Records the copy of the blocks `boxed` to where `to` says they are to lie.
    ///
    /// # Safety
    ///
    /// `command` is recording outside a rendering, and what holds it keeps the texture and the
    /// buffer `to` names, which holds every byte of its rows, until it retires; `boxed` is of the
    /// texture; a barrier before it makes what wrote the blocks visible to it.
    pub(crate) unsafe fn copy_out(
        &self,
        command: vk::CommandBuffer,
        boxed: &Boxed,
        to: &BlockRows,
    ) {
        // SAFETY: the caller's contract; the box's blocks lie in the texture's memory.
        unsafe { self.copy(command, &self.rows(boxed), to, boxed) }
    }

    /// Records the copies of the blocks of `boxed` between two buffers.
    ///
    /// # Safety
    ///
    /// `command` is recording outside a rendering, and what holds it keeps both buffers, which hold
    /// the box's rows, until it retires.
    unsafe fn copy(
        &self,
        command: vk::CommandBuffer,
        from: &BlockRows,
        to: &BlockRows,
        boxed: &Boxed,
    ) {
        let copies = regions(from, to, boxed);
        let device = &self.core.device;
        // SAFETY: the caller's contract.
        unsafe { device.cmd_copy_buffer(command, from.buffer, to.buffer, &copies) }
    }
}

/// The first contents of a texture held as its blocks, which its image's move home records
/// ([`Zero::Blocks`]): blocks of zeros, as a new texture of a device that decodes the format holds,
/// and the image cleared to what they unpack to ([`Decode::zeros`]).
#[derive(Clone, Copy)]
pub(crate) struct Unwritten {
    buffer: vk::Buffer,
    start: u64,
    pub(super) len: u64,
    color: [f32; 4],
}

impl Unwritten {
    /// Records the fill of the blocks and the clear of every subresource of `image`.
    ///
    /// # Safety
    ///
    /// As [`Zeroing::record`].
    pub(super) unsafe fn fill(
        self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        (image, layout): (vk::Image, vk::ImageLayout),
    ) {
        let every = [whole(vk::ImageAspectFlags::COLOR)];
        let color = vk::ClearColorValue {
            float32: self.color,
        };
        // SAFETY: the caller's contract; the blocks are whole words of the texture's memory.
        unsafe {
            device.cmd_fill_buffer(command, self.buffer, self.start, self.len, 0);
            device.cmd_clear_color_image(command, image, layout, &color, &every);
        }
    }

    /// The barrier behind the fill, for the one that moves the image home.
    pub(super) fn filled(self) -> vk::BufferMemoryBarrier2<'static> {
        vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(EVERY_ACCESS)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.buffer)
            .offset(self.start)
            .size(self.len)
    }
}

impl Image {
    /// The image itself, which says whether two textures are of one.
    pub(crate) fn handle(&self) -> vk::Image {
        self.image
    }
}

/// The texels of a box in the passing memory: tight rows, slice after slice.
#[derive(Clone, Copy, Debug)]
struct Shaped {
    slices: u32,
    /// The rows of blocks of a slice.
    rows: u32,
    /// The bytes of a slice's texels, and of those of a row of blocks that no edge cuts.
    slice: u64,
    row: u64,
    /// The most slices a dispatch takes: the kernel counts the bytes of their blocks in 32 bits.
    most: u32,
}

impl Shaped {
    fn len(&self) -> u64 {
        u64::from(self.slices) * self.slice
    }
}

/// What one dispatch unpacks and one copy brings into an image: slices of a noted box, or rows of
/// blocks of one of its slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Part {
    /// The box's place among those noted.
    of: usize,
    slice: u32,
    slices: u32,
    row: u32,
    rows: u32,
    /// Its first texel's byte in the passing memory.
    at: u64,
}

/// `boxes` cut into parts, and these into pieces that each lie in `len` bytes of passing memory,
/// which hold a row of blocks of any of them: a slice's texels stay together where `len` holds
/// them.
fn cut(boxes: impl Iterator<Item = Shaped>, len: u64) -> Vec<Vec<Part>> {
    let mut pieces = vec![Vec::new()];
    let mut end = 0;
    for (of, shaped) in boxes.enumerate() {
        let (mut slice, mut row) = (0, 0);
        while slice < shaped.slices {
            let at = u64::next_multiple_of(end, ALIGN);
            let room = len.saturating_sub(at);
            let whole = shaped.slice <= len;
            // Below 2^32: `len` is, and no slice or row is empty.
            let (each, left) = match whole {
                true => (shaped.slice, (shaped.slices - slice).min(shaped.most)),
                false => (shaped.row, shaped.rows - row),
            };
            let count = (room / each).min(u64::from(left)) as u32;
            if count == 0 {
                assert!(
                    end > 0,
                    "passing memory of {len} bytes for a part of {each}"
                );
                pieces.push(Vec::new());
                end = 0;
                continue;
            }
            let (slices, rows) = match whole {
                true => (count, shaped.rows),
                false => (1, count),
            };
            let piece = pieces.last_mut().expect("the piece begun last");
            piece.push(Part {
                of,
                slice,
                slices,
                row,
                rows,
                at,
            });
            end = at + u64::from(count) * each;
            row += rows;
            if row == shaped.rows {
                (slice, row) = (slice + slices, 0);
            }
        }
    }
    pieces
}

/// One noted unpack: a box of blocks of an image, and what its dispatches and copies need.
struct Unpack {
    image: vk::Image,
    /// Whether the image is 3D: the box's slices are planes of its one layer.
    volume: bool,
    home: vk::ImageLayout,
    /// The layout a copy into the image names it in.
    filled: vk::ImageLayout,
    boxed: Boxed,
    /// The device address of the box's first block.
    blocks: u64,
    strides: [u64; 2],
    /// The box's size in texels.
    texels: [u32; 2],
    shaped: Shaped,
    decode: Decode,
    /// The kernel of the decode.
    pipeline: vk::Pipeline,
}

impl Unpack {
    /// The rows of texels before `part` in its slice, and its own.
    fn height(&self, part: &Part) -> [u32; 2] {
        let [_, high] = self.decode.footprint();
        let (before, rows) = (part.row * high, part.rows * high);
        [before, rows.min(self.texels[1] - before)]
    }

    /// The push constants of the dispatch of `part`, whose texels go to the address `texels`.
    fn push(&self, part: &Part, texels: u64) -> [u8; UnpackBlock::BYTES as usize] {
        let mut push = [0; UnpackBlock::BYTES as usize];
        let mut put = |at: u32, bytes: &[u8]| {
            push[at as usize..][..bytes.len()].copy_from_slice(bytes);
        };
        let [row, slice] = self.strides;
        let blocks = self.blocks + u64::from(part.slice) * slice + u64::from(part.row) * row;
        put(UnpackBlock::BLOCKS_AT, &blocks.to_le_bytes());
        put(UnpackBlock::TEXELS_AT, &texels.to_le_bytes());
        let (width, [_, height]) = (self.texels[0], self.height(part));
        let texel_row = width * self.decode.texel();
        let [across, high] = self.decode.footprint();
        let srgb = matches!(self.decode, Decode::Astc(decode) if decode.srgb);
        for (at, value) in [
            // A row of blocks and a slice of a level are below 4 GiB.
            (UnpackBlock::ROW_AT, row as u32),
            (UnpackBlock::SLICE_AT, slice as u32),
            (UnpackBlock::TEXEL_ROW_AT, texel_row),
            (UnpackBlock::TEXEL_SLICE_AT, texel_row * height),
            (UnpackBlock::COUNT_AT, self.boxed.count[0]),
            (UnpackBlock::COUNT_AT + 4, part.rows),
            (UnpackBlock::EXTENT_AT, width),
            (UnpackBlock::EXTENT_AT + 4, height),
            (UnpackBlock::FOOTPRINT_AT, across),
            (UnpackBlock::FOOTPRINT_AT + 4, high),
            (UnpackBlock::SRGB_AT, u32::from(srgb)),
        ] {
            put(at, &value.to_le_bytes());
        }
        push
    }

    /// The copy of the texels of `part` into the image, out of a buffer they start at `offset` of.
    fn region(&self, part: &Part, offset: u64) -> vk::BufferImageCopy {
        let [before, height] = self.height(part);
        let [across, high] = self.decode.footprint();
        let first = [
            self.boxed.first[0] * across,
            self.boxed.first[1] * high + before,
        ];
        let (slice, slices) = (self.boxed.layer + part.slice, part.slices);
        let (base_array_layer, layer_count, z, depth) = match self.volume {
            true => (0, 1, slice, slices),
            false => (slice, slices, 0, 1),
        };
        vk::BufferImageCopy {
            buffer_offset: offset,
            // Tight: a row of the region's texels, and as many rows as it has.
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: self.boxed.level,
                base_array_layer,
                layer_count,
            },
            // A texture's sides are far below 2^31.
            image_offset: vk::Offset3D {
                x: first[0] as i32,
                y: first[1] as i32,
                z: z as i32,
            },
            image_extent: vk::Extent3D {
                width: self.texels[0],
                height,
                depth,
            },
        }
    }
}

/// What the unpacks are recorded into.
enum Stream<'a> {
    /// A command buffer's current segment, whose binds and pushes its recording keeps count of.
    Encoder(&'a mut Building),
    /// An upload.
    Upload,
}

/// The unpacks noted by copies recorded into one command buffer, which follow those copies.
#[derive(Default)]
pub(crate) struct Unpacks {
    noted: Vec<Unpack>,
    /// The passing memory of an upload's, which the upload holds.
    through: Option<Arc<Block>>,
}

impl Unpacks {
    pub(crate) fn is_empty(&self) -> bool {
        self.noted.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.noted.len()
    }

    /// Whether one noted is of a block of `boxed` of `image`: a copy of those blocks, into them or
    /// out of them, goes behind it.
    pub(crate) fn meets(&self, image: &Image, boxed: &Boxed) -> bool {
        (self.noted.iter()).any(|noted| noted.image == image.image && noted.boxed.meets(boxed))
    }

    /// Notes the unpack of `boxed` of `blocks` into `image`.
    fn note(&mut self, blocks: &Blocks, (image, ready): (&Image, Ready), boxed: Boxed) {
        self.noted.push(Unpack {
            image: image.image,
            volume: matches!(blocks.slices, Slices::Planes(_)),
            home: image.home,
            filled: image.copy_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
            boxed,
            blocks: blocks.block.memory.address + blocks.offset(&boxed),
            strides: blocks.strides(boxed.level),
            texels: blocks.texels(&boxed),
            shaped: blocks.shape(&boxed),
            decode: blocks.decode,
            pipeline: ready.0,
        });
    }

    /// Gives an upload's unpacks the passing memory `through`, which holds a row of blocks of what
    /// is noted next, where they have none as long.
    pub(crate) fn pass_through(&mut self, through: Arc<Block>) {
        let kept = self.through.as_ref();
        if kept.is_none_or(|kept| kept.memory.len < through.memory.len) {
            self.through = Some(through);
        }
    }

    /// The moves of each level the unpacks write, over the layers they write of it, a 3D image's
    /// level whole: from home to the copies' layout behind every earlier use, and home for every
    /// later one.
    fn moves(&self) -> [Vec<vk::ImageMemoryBarrier2<'static>>; 2] {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let mut away: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
        for Unpack {
            image,
            volume,
            home,
            filled,
            boxed,
            ..
        } in &self.noted
        {
            let (start, end) = (boxed.layer, boxed.layer + boxed.slices);
            let same = |of: &&mut vk::ImageMemoryBarrier2<'_>| {
                of.image == *image && of.subresource_range.base_mip_level == boxed.level
            };
            if let Some(of) = away.iter_mut().find(same) {
                if *volume {
                    continue;
                }
                let range = &mut of.subresource_range;
                let last = (range.base_array_layer + range.layer_count).max(end);
                range.base_array_layer = range.base_array_layer.min(start);
                range.layer_count = last - range.base_array_layer;
                continue;
            }
            let [base_array_layer, layer_count] = barrier_layers(*volume, start, boxed.slices);
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: boxed.level,
                level_count: 1,
                base_array_layer,
                layer_count,
            };
            away.push(
                moved(*image, range, *home, *filled)
                    .src_stage_mask(S::ALL_COMMANDS)
                    .src_access_mask(A::MEMORY_WRITE)
                    .dst_stage_mask(S::COPY)
                    .dst_access_mask(A::TRANSFER_WRITE),
            );
        }
        let back = (away.iter())
            .map(|of| {
                moved(of.image, of.subresource_range, of.new_layout, of.old_layout)
                    .src_stage_mask(S::COPY)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(IMAGE_ACCESSES)
            })
            .collect();
        [away, back]
    }

    /// Records the unpacks of an upload's calls through the memory they gave it
    /// ([`pass_through`](Self::pass_through)), as [`record`](Self::record): the barriers recorded.
    ///
    /// # Safety
    ///
    /// As [`record`](Self::record).
    pub(crate) unsafe fn upload(&mut self, core: &Core, command: vk::CommandBuffer) -> u64 {
        if self.is_empty() {
            return 0;
        }
        let through = Arc::clone(self.through.as_ref().expect("memory given with each note"));
        // SAFETY: the caller's contract.
        unsafe { self.record(core, (command, &through.memory), Stream::Upload) }
    }

    /// Records the unpacks into the current segment of `building`, `command`, through memory it
    /// keeps from here.
    ///
    /// Err: what taking that memory answers, with nothing recorded.
    ///
    /// # Safety
    ///
    /// As [`record`](Self::record).
    pub(crate) unsafe fn encode(
        &mut self,
        core: &Arc<Core>,
        command: vk::CommandBuffer,
        building: &mut Building,
    ) -> Result<(), Error> {
        if self.is_empty() {
            return Ok(());
        }
        let len: u64 = (self.noted.iter())
            .map(|noted| noted.shaped.len().next_multiple_of(ALIGN))
            .sum();
        let (through, _) = arena::take(core, len.min(PIECE), PIECE)?;
        building.keep_block(&through);
        // SAFETY: the caller's contract; the command buffer keeps the memory.
        unsafe { self.record(core, (command, &through.memory), Stream::Encoder(building)) };
        Ok(())
    }

    /// Records the unpacks and keeps none: a barrier behind the copies that wrote the blocks; for
    /// each piece ([`cut`]) of what `through` holds the dispatches, a barrier, the copies into the
    /// images and a barrier; the last of these is before every later command, which it orders and
    /// makes the copies' writes visible to. The barriers recorded, which it counts, as it does the
    /// dispatches.
    ///
    /// # Safety
    ///
    /// `command` is recording outside a rendering, `into`'s, and holds the copies that noted these;
    /// what holds it keeps their images and `through` until it retires. `through` is the arena's,
    /// whose every other use has a barrier before it.
    unsafe fn record(
        &mut self,
        core: &Core,
        (command, through): (vk::CommandBuffer, &memory::Memory),
        mut into: Stream<'_>,
    ) -> u64 {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let device = &core.device;
        let [away, back] = self.moves();
        let between = |[from, to]: [S; 2], [wrote, reads]: [A; 2]| {
            [vk::MemoryBarrier2::default()
                .src_stage_mask(from)
                .src_access_mask(wrote)
                .dst_stage_mask(to)
                .dst_access_mask(reads)]
        };
        // The passing memory's last use is any command's before this one.
        let storage = A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE;
        let copied = between(
            [S::ALL_COMMANDS, S::COMPUTE_SHADER],
            [A::MEMORY_WRITE, storage],
        );
        let unpacked = between(
            [S::COMPUTE_SHADER, S::COPY],
            [A::SHADER_STORAGE_WRITE, A::TRANSFER_READ],
        );
        let passed = between(
            [S::COPY, S::COMPUTE_SHADER],
            [A::NONE, A::SHADER_STORAGE_WRITE],
        );
        // Later uses of the blocks and of the passing memory wait for the reads of these, and see
        // the writes of the copies into the blocks.
        let done = between(
            [S::COPY | S::COMPUTE_SHADER, S::ALL_COMMANDS],
            [A::TRANSFER_WRITE | A::SHADER_STORAGE_WRITE, EVERY_ACCESS],
        );
        let barrier = |memory: &[vk::MemoryBarrier2<'_>], moves: &[vk::ImageMemoryBarrier2<'_>]| {
            let dependency = vk::DependencyInfo::default()
                .memory_barriers(memory)
                .image_memory_barriers(moves);
            // SAFETY: the caller's contract; each image is at home between commands, and in the
            // copies' layout from the first piece's to the last one's.
            unsafe { device.cmd_pipeline_barrier2(command, &dependency) };
        };
        let pieces = cut(self.noted.iter().map(|noted| noted.shaped), through.len);
        let last = pieces.len() - 1;
        let mut dispatches = 0;
        // An upload's pipeline.
        let mut bound = vk::Pipeline::null();
        barrier(&copied, &[]);
        for (n, piece) in pieces.iter().enumerate() {
            for part in piece {
                let noted = &self.noted[part.of];
                match &mut into {
                    // SAFETY: the pipeline is the device's own, of its layout, and lives with it.
                    Stream::Encoder(building) => unsafe {
                        building.bind_compute(core, command, (noted.pipeline, Size::Whole, false));
                    },
                    Stream::Upload if bound == noted.pipeline => {}
                    // SAFETY: as above.
                    Stream::Upload => unsafe {
                        let point = vk::PipelineBindPoint::COMPUTE;
                        device.cmd_bind_pipeline(command, point, noted.pipeline);
                        bound = noted.pipeline;
                    },
                }
                let push = noted.push(part, through.address + part.at);
                let needed = match &mut into {
                    Stream::Encoder(building) => building.push_needed(&push),
                    Stream::Upload => true,
                };
                let count = [noted.boxed.count[0], part.rows];
                let [across, down] = count.map(|n| n.div_ceil(UnpackBlock::GROUP));
                // SAFETY: the caller's contract; the push lies in the layout's range, the part's
                // blocks in the texture's memory and its texels in the passing memory, on bytes of
                // no other part of the piece.
                unsafe {
                    if needed {
                        let stages = PUSH_STAGES;
                        device.cmd_push_constants(command, core.layout, stages, 0, &push);
                    }
                    device.cmd_dispatch(command, across, down, part.slices);
                }
                dispatches += 1;
            }
            let moves: &[_] = match n {
                0 => &away,
                _ => &[],
            };
            barrier(&unpacked, moves);
            for part in piece {
                let noted = &self.noted[part.of];
                let (buffer, offset) = through.range(part.at);
                let region = [noted.region(part, offset)];
                let (image, layout) = (noted.image, noted.filled);
                // SAFETY: the caller's contract; the texels lie in the passing memory, and the
                // region in the level, whose blocks no other part of these unpacks.
                unsafe { device.cmd_copy_buffer_to_image(command, buffer, image, layout, &region) };
            }
            match n == last {
                true => barrier(&done, &back),
                false => barrier(&passed, &[]),
            }
        }
        // One before them all, one between each piece's two halves and one behind each piece.
        let barriers = 1 + 2 * pieces.len() as u64;
        let moves = home_moves(&away) + home_moves(&back);
        match into {
            Stream::Encoder(building) => {
                building.count_by(Metric::BlitBarriers, barriers);
                building.count_by(Metric::TextureUnpacks, dispatches);
                building.count_by(Metric::HomeMoves, moves);
                // What the last barrier orders (`crate::blit::close`).
                building.unordered().clear();
                building.unordered().join();
            }
            Stream::Upload => {
                core.counters.count_by(Metric::UploadBarriers, barriers);
                core.counters.count_by(Metric::TextureUnpacks, dispatches);
                core.counters.count_by(Metric::HomeMoves, moves);
            }
        }
        self.noted.clear();
        barriers
    }
}

#[cfg(test)]
#[path = "../tests/texture_blocks.rs"]
mod tests;

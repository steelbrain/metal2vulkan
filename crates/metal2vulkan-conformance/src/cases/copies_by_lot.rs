//! Copies drawn by lot between textures and buffers of every shape.
//!
//! - `copies-drawn-by-lot`: twenty-four rows, each a fixed chance order of forty copies and clears over
//!   three buffers and six textures, in blit encoders of a few commands each and passes between them.
//!   A copy goes from a buffer into a texture, back, between textures of one format, between buffers,
//!   or fills a range; it moves any box of texels, at any offset and with any space between its rows.
//!   A clear is a pass's own, of one level of one slice or plane.
//!
//! - `copies-into-a-levels-last-blocks`: sixteen rows, each one copy from a buffer into the last
//!   blocks of a level of a block-compressed texture that ends inside them, on both sides. Vulkan's
//!   synchronization validation (1.4.363) counts such a level's bytes by its texels, so it takes a
//!   write there for one past the level, of the next level or the image made next. So here the level
//!   is the last of the row's only texture, and the rows of six textures copy whole rows of blocks
//!   of such a level.
//!
//! A row's textures are of two formats: eight-bit to 32-bit whole numbers and block-compressed ones in
//! the rows of even number, floats in the others; a texture alone is block-compressed. Each has a shape of its own (one image, an array, a
//! cube, a volume), a number of levels, a storage and usages; now and then one lies over a buffer.
//!
//! The row shows a hash of each buffer's bytes and of each level's texels of each slice or plane.
//! Beside the device, `Held` works them out. Where the two part, the row takes copies and encoders'
//! ends away one at a time while they still do, and shows the fewest a wrong answer needs at
//! `smallest`, which Metal's recording has no place of.
//!
//! A block-compressed level of one block is copied to the first block of a level alone. To any other,
//! Metal on an M3 Max writes it at the first block all the same, though the call names the place.
//!
//! # Why every answer is exact
//!
//! A copy moves bits. No float here is a NaN, which a GPU that keeps a texture compressed may answer
//! with another: the words the rows start from have the highest bit of every exponent clear, and
//! every offset is a whole number of texels.
//!
//! # Why this family is safe
//!
//! There is no shader. Every box lies inside its level and every range inside its buffer, no copy
//! writes what it reads, and every texel is written before the first copy.

use super::by_lot::{shrunk, Lot, Turn as AnyTurn};
use crate::case::{Abort, Case, Handle};
use crate::degradation::Degradation;
use crate::render::{
    AttachmentPlace, BlitPass, BlitStep, BufferRows, OverBuffer, PassColor, Plane, ReadAt,
    RenderPass, RenderWork, TargetShape, TargetSpec, TexelPlace,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Value;
use metal2vulkan::metal::{PixelFormat, TextureType};

/// The cases' names.
pub const COPIES: &str = "copies-drawn-by-lot";
pub const LAST: &str = "copies-into-a-levels-last-blocks";

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(COPIES, copies).announcing(&[Degradation::CompressedTexelDecode])),
        Box::new(Scene::new(LAST, last_blocks).announcing(&[Degradation::CompressedTexelDecode])),
    ]
}

const ROWS: u32 = 24;
/// The boxes of [`last_blocks`], in a level of 10 by 6 texels.
const LAST_BOXES: [Area; 4] = [
    Area {
        origin: [8, 4],
        size: [2, 2],
    },
    Area {
        origin: [8, 0],
        size: [2, 6],
    },
    Area {
        origin: [4, 4],
        size: [6, 2],
    },
    Area {
        origin: [0, 4],
        size: [10, 2],
    },
];
/// The copies and clears of a row.
const MOVES: u32 = 40;
/// The buffers: shared, private and managed.
const BUFFERS: usize = 3;
/// The bytes of each.
const LENGTH: u32 = 48 << 10;
const TEXTURES: usize = 6;
/// The texels a side of a texture has at most.
const SIDE: u32 = 40;
/// The distance the rows of a texture over a buffer are a multiple of.
const LINEAR: u32 = 256;

type Turn = AnyTurn<(), Move>;

/// A format, and what of it a copy and a clear go by.
#[derive(Clone, Copy)]
struct Texels {
    format: PixelFormat,
    /// The texels a side of a block has.
    side: u32,
    /// The bytes of a block.
    bytes: u32,
    /// The colour a pass clears to and the texel's bytes then, if a pass takes the format.
    clear: Option<([f64; 4], &'static [u8])>,
    /// Whether a shader may write it.
    written: bool,
}

const fn texels(
    format: PixelFormat,
    clear: [f64; 4],
    texel: &'static [u8],
    written: bool,
) -> Texels {
    Texels {
        format,
        side: 1,
        bytes: texel.len() as u32,
        clear: Some((clear, texel)),
        written,
    }
}

const fn blocks(format: PixelFormat, bytes: u32) -> Texels {
    Texels {
        format,
        side: 4,
        bytes,
        clear: None,
        written: false,
    }
}

const WHOLE: [Texels; 12] = [
    texels(PixelFormat::R8Unorm, [1.0, 0.0, 0.0, 0.0], &[0xff], true),
    texels(
        PixelFormat::RG8Unorm,
        [0.0, 1.0, 0.0, 0.0],
        &[0, 0xff],
        true,
    ),
    texels(
        PixelFormat::RGBA8Unorm,
        [1.0, 0.0, 1.0, 0.0],
        &[0xff, 0, 0xff, 0],
        true,
    ),
    texels(
        PixelFormat::BGRA8UnormSRGB,
        [1.0, 0.0, 0.0, 1.0],
        &[0, 0, 0xff, 0xff],
        false,
    ),
    texels(
        PixelFormat::RGB10A2Unorm,
        [1.0, 0.0, 1.0, 1.0],
        &[0xff, 0x03, 0xf0, 0xff],
        true,
    ),
    texels(
        PixelFormat::RG16Uint,
        [5.0, 65_535.0, 0.0, 0.0],
        &[5, 0, 0xff, 0xff],
        true,
    ),
    texels(
        PixelFormat::R32Uint,
        [77_777.0, 0.0, 0.0, 0.0],
        &[0xd1, 0x2f, 1, 0],
        true,
    ),
    texels(
        PixelFormat::RGBA32Uint,
        [1.0, 2.0, 3.0, 65_536.0],
        &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0],
        true,
    ),
    blocks(PixelFormat::BC1RGBA, 8),
    blocks(PixelFormat::BC3RGBASRGB, 16),
    blocks(PixelFormat::BC4RUnorm, 8),
    blocks(PixelFormat::BC7RGBAUnorm, 16),
];

/// Of [`WHOLE`], the block-compressed ones.
const BLOCKS: std::ops::Range<usize> = 8..12;

const FLOATS: [Texels; 5] = [
    texels(
        PixelFormat::R16Float,
        [0.5, 0.0, 0.0, 0.0],
        &[0, 0x38],
        true,
    ),
    texels(
        PixelFormat::RG16Float,
        [1.0, -1.5, 0.0, 0.0],
        &[0, 0x3c, 0, 0xbe],
        true,
    ),
    texels(
        PixelFormat::RGBA16Float,
        [1.0, -1.5, 0.5, 0.0],
        &[0, 0x3c, 0, 0xbe, 0, 0x38, 0, 0],
        true,
    ),
    texels(
        PixelFormat::R32Float,
        [1.5, 0.0, 0.0, 0.0],
        &[0, 0, 0xc0, 0x3f],
        true,
    ),
    texels(
        PixelFormat::RGBA32Float,
        [1.5, -1.0, 0.25, 0.0],
        &[
            0, 0, 0xc0, 0x3f, 0, 0, 0x80, 0xbf, 0, 0, 0x80, 0x3e, 0, 0, 0, 0,
        ],
        true,
    ),
];

/// A texture of a row.
struct Texture {
    texels: Texels,
    spec: TargetSpec,
    shape: TargetShape,
}

/// One level of one slice or plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Image {
    texture: usize,
    level: u32,
    /// The slice, or the plane of a volume.
    layer: u32,
}

/// A box of texels: its first and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Area {
    origin: [u32; 2],
    size: [u32; 2],
}

/// Texels in a buffer: which, where, and the bytes from one row of blocks to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lines {
    buffer: usize,
    offset: u32,
    pitch: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Move {
    In(Lines, Image, Area),
    Out(Image, Area, Lines),
    /// Into the box of the same size at the last place.
    Across(Image, Area, Image, [u32; 2]),
    /// A buffer and an offset, another, and the bytes.
    Bytes([u32; 2], [u32; 2], u32),
    /// A buffer, the range's first byte and length, and the byte.
    Fill(usize, [u32; 2], u8),
    Clear(Image),
}

impl Texture {
    fn drawn(lot: &mut Lot, texels: Texels) -> Self {
        let shapes = match texels.side {
            1 => 5,
            _ => 4,
        };
        let shape = lot.below(shapes);
        let mut side = || texels.side * (1 + lot.below(SIDE / texels.side));
        let mut size = [side(), side()];
        if shape == 3 {
            size[1] = size[0];
        }
        let mut shape = match shape {
            0 | 1 => TargetShape::chain(1),
            2 => TargetShape::array(1 + lot.below(4)),
            3 => TargetShape {
                texture_type: TextureType::Cube,
                ..TargetShape::chain(1)
            },
            _ => TargetShape::volume(1 + lot.below(6)),
        };
        let longest = size[0].max(size[1]).max(shape.depth);
        shape.levels = 1 + lot.below(longest.ilog2() + 1);
        let mut spec = TargetSpec::read(texels.format, size);
        spec.rendered = texels.clear.is_some() && !lot.one_in(4);
        spec.shader_write = texels.written && lot.one_in(3);
        spec.pixel_format_view = lot.one_in(4);
        match lot.below(6) {
            0 => spec.shared = true,
            1 => spec.managed = true,
            _ => {}
        }
        spec.shape = Some(shape);
        Self {
            texels,
            spec,
            shape,
        }
    }

    /// The texture as a single image over a buffer, whose rows are `pitch` bytes apart.
    fn over(mut self, lot: &mut Lot) -> (Self, u32) {
        self.shape = TargetShape::chain(1);
        self.spec.shape = None;
        self.spec.managed = false;
        let row = self.spec.size[0] * self.texels.bytes;
        let pitch = row.next_multiple_of(LINEAR) + LINEAR * lot.below(2);
        (self, pitch)
    }

    fn size(&self, level: u32) -> [u32; 2] {
        TargetShape::level_size(self.spec.size, level)
    }

    fn layers(&self, level: u32) -> u32 {
        match self.shape.texture_type {
            TextureType::Cube => 6,
            TextureType::Type3D => (self.shape.depth >> level).max(1),
            _ => self.shape.array_length,
        }
    }

    /// The blocks that hold `texels` along a side.
    fn blocks(&self, texels: u32) -> u32 {
        texels.div_ceil(self.texels.side)
    }

    fn at(&self, image: Image) -> ReadAt {
        match self.shape.texture_type {
            TextureType::Type3D => ReadAt {
                level: image.level,
                slice: 0,
                depth_plane: image.layer,
            },
            _ => ReadAt::new(image.level, image.layer),
        }
    }

    fn place(&self, image: Image, origin: [u32; 2]) -> TexelPlace {
        TexelPlace {
            at: self.at(image),
            origin,
        }
    }

    /// Whether a box of `size` texels at `origin` of a level is one a copy takes: inside it, and of
    /// whole blocks but where it ends with the level.
    fn takes(&self, level: u32, origin: [u32; 2], size: [u32; 2]) -> bool {
        (0..2).all(|along| {
            let (end, whole) = (origin[along] + size[along], self.size(level)[along]);
            end == whole || (end < whole && size[along].is_multiple_of(self.texels.side))
        })
    }
}

/// What a row is drawn over.
struct Kit {
    textures: Vec<Texture>,
    /// The bytes between the rows of a texture over a buffer.
    pitches: Vec<Option<u32>>,
    /// The bits a word of the noise keeps.
    kept: u32,
}

impl Kit {
    fn drawn(lot: &mut Lot, row: u32) -> Self {
        let (of, kept): (&[Texels], u32) = match row % 2 {
            0 => (&WHOLE, u32::MAX),
            _ => (&FLOATS, 0xbfff_bfff),
        };
        let formats = [lot.of(of), lot.of(of)];
        let (mut textures, mut pitches) = (Vec::new(), Vec::new());
        for at in 0..TEXTURES {
            let texels = formats[at % 2];
            let texture = Texture::drawn(lot, texels);
            let linear =
                texels.side == 1 && texels.format != PixelFormat::BGRA8UnormSRGB && lot.one_in(6);
            let (texture, pitch) = match linear {
                true => {
                    let (texture, pitch) = texture.over(lot);
                    (texture, Some(pitch))
                }
                false => (texture, None),
            };
            textures.push(texture);
            pitches.push(pitch);
        }
        Self {
            textures,
            pitches,
            kept,
        }
    }

    /// One block-compressed texture of two levels, the second of 10 by 6 texels.
    fn alone(texels: Texels) -> Self {
        let shape = TargetShape::chain(2);
        let mut spec = TargetSpec::read(texels.format, [20, 12]);
        spec.shape = Some(shape);
        Self {
            textures: vec![Texture {
                texels,
                spec,
                shape,
            }],
            pitches: vec![None],
            kept: u32::MAX,
        }
    }

    /// The bytes that `seed` starts with.
    fn noise(&self, seed: u32, length: u32) -> Vec<u8> {
        let mut lot = Lot::of_row(1000 + seed);
        let words = (0..length.div_ceil(4)).flat_map(|_| {
            let word = lot.below(1 << 16) | lot.below(1 << 16) << 16;
            (word & self.kept).to_le_bytes()
        });
        words.take(length as usize).collect()
    }

    fn images(&self) -> Vec<Image> {
        let mut images = Vec::new();
        for (texture, of) in self.textures.iter().enumerate() {
            for level in 0..of.shape.levels {
                images.extend((0..of.layers(level)).map(|layer| Image {
                    texture,
                    level,
                    layer,
                }));
            }
        }
        images
    }

    fn of(&self, image: Image) -> &Texture {
        &self.textures[image.texture]
    }

    /// An image's whole box, and its bytes a row and its rows of blocks.
    fn whole(&self, image: Image) -> (Area, [u32; 2]) {
        let of = self.of(image);
        let size = of.size(image.level);
        let area = Area {
            origin: [0; 2],
            size,
        };
        let [across, down] = size.map(|texels| of.blocks(texels));
        (area, [across * of.texels.bytes, down])
    }

    fn image(&self, lot: &mut Lot, texture: usize) -> Image {
        let of = &self.textures[texture];
        let level = lot.below(of.shape.levels);
        Image {
            texture,
            level,
            layer: lot.below(of.layers(level)),
        }
    }

    fn area(&self, lot: &mut Lot, image: Image) -> Area {
        let of = self.of(image);
        if lot.one_in(4) {
            return self.whole(image).0;
        }
        let side = of.texels.side;
        let along = of.size(image.level).map(|texels| {
            let blocks = of.blocks(texels);
            let first = lot.below(blocks);
            let end = first + 1 + lot.below(blocks - first);
            (side * first, (side * end).min(texels) - side * first)
        });
        Area {
            origin: along.map(|(first, _)| first),
            size: along.map(|(_, size)| size),
        }
    }

    /// Where a buffer holds a box of `image`'s format, if one has the room.
    fn lines(&self, lot: &mut Lot, image: Image, area: Area) -> Option<Lines> {
        let Texels { bytes, .. } = self.of(image).texels;
        let blocks = self.of(image).blocks(area.size[0]);
        let pitch = bytes * (blocks + [0, 0, 1, 3, 17][lot.below(5) as usize]);
        // Metal's side holds a copy to a row for each row of texels.
        let room = LENGTH.checked_sub(pitch * area.size[1])?;
        Some(Lines {
            buffer: lot.below(BUFFERS as u32) as usize,
            offset: bytes * lot.below(room / bytes + 1),
            pitch,
        })
    }

    fn moved(&self, lot: &mut Lot) -> Move {
        loop {
            let texture = lot.below(self.textures.len() as u32) as usize;
            let image = self.image(lot, texture);
            let drawn = match lot.below(12) {
                0..3 => {
                    let area = self.area(lot, image);
                    self.lines(lot, image, area)
                        .map(|lines| Move::In(lines, image, area))
                }
                3..6 => {
                    let area = self.area(lot, image);
                    self.lines(lot, image, area)
                        .map(|lines| Move::Out(image, area, lines))
                }
                6..9 => self.across(lot, image),
                9 => {
                    let length = 4 * (1 + lot.below(LENGTH / 8));
                    let from = lot.below(BUFFERS as u32);
                    let into = (from + 1 + lot.below(BUFFERS as u32 - 1)) % BUFFERS as u32;
                    let mut offset = || 4 * lot.below((LENGTH - length) / 4 + 1);
                    let (first, second) = (offset(), offset());
                    Some(Move::Bytes([from, first], [into, second], length))
                }
                10 => {
                    let length = 4 * (1 + lot.below(LENGTH / 8));
                    let first = 4 * lot.below((LENGTH - length) / 4 + 1);
                    let byte = lot.below(0x40) as u8;
                    let buffer = lot.below(BUFFERS as u32) as usize;
                    Some(Move::Fill(buffer, [first, length], byte))
                }
                _ => (self.textures[texture].spec.rendered).then_some(Move::Clear(image)),
            };
            if let Some(drawn) = drawn.filter(|&drawn| self.takes(drawn)) {
                return drawn;
            }
        }
    }

    /// Whether the row makes `drawn`: no copy of a part of the rows of a level that ends inside a
    /// block (the module docs).
    fn takes(&self, drawn: Move) -> bool {
        let whole = |image: Image, across: u32| {
            let of = self.of(image);
            let size = of.size(image.level);
            size[0] == across || size.iter().all(|side| side.is_multiple_of(of.texels.side))
        };
        match drawn {
            Move::In(_, image, area) | Move::Out(image, area, _) => whole(image, area.size[0]),
            Move::Across(image, area, into, _) => {
                whole(image, area.size[0]) && whole(into, area.size[0])
            }
            _ => true,
        }
    }

    /// A copy out of `image` into a box of another image of its format that takes one of the size.
    fn across(&self, lot: &mut Lot, image: Image) -> Option<Move> {
        // The textures of a format are every other one.
        let into = (image.texture + 2 * lot.below(3) as usize) % self.textures.len();
        let into = self.image(lot, into);
        let area = self.area(lot, image);
        let (from, of) = (self.of(image), self.of(into));
        let side = of.texels.side;
        let room = of.size(into.level);
        let origin = [0, 1].map(|along| {
            let room = (room[along] + side - 1).checked_sub(area.size[along])? / side;
            Some(side * lot.below(room + 1))
        });
        let mut origin = [origin[0]?, origin[1]?];
        // A level of one block lands at the first (the module docs).
        if side > 1 && from.size(image.level).iter().all(|&texels| texels <= side) {
            origin = [0; 2];
        }
        let taken = into != image && of.takes(into.level, origin, area.size);
        taken.then_some(Move::Across(image, area, into, origin))
    }

    fn turns(&self, lot: &mut Lot) -> Vec<Turn> {
        let turns = (0..MOVES).map(|at| Turn {
            at,
            begins: at == 0 || lot.one_in(4),
            sets: Vec::new(),
            drawn: Some(self.moved(lot)),
        });
        turns.collect()
    }
}

/// The bytes the buffers and the images hold.
#[derive(Clone, Debug, PartialEq)]
struct Held {
    buffers: Vec<Vec<u8>>,
    images: Vec<(Image, Vec<u8>)>,
}

impl Held {
    fn first(kit: &Kit) -> Self {
        let buffers = (0..BUFFERS as u32).map(|at| kit.noise(at, LENGTH));
        let images = (kit.images().into_iter().zip(BUFFERS as u32..)).map(|(image, seed)| {
            let (_, [row, rows]) = kit.whole(image);
            (image, kit.noise(seed, row * rows))
        });
        Self {
            buffers: buffers.collect(),
            images: images.collect(),
        }
    }

    fn image(&mut self, image: Image) -> &mut Vec<u8> {
        let held = self.images.iter_mut().find(|(held, _)| *held == image);
        &mut held.expect("a move names an image of the row").1
    }

    /// The range of each row of blocks of a box, in the image's bytes.
    fn rows(kit: &Kit, image: Image, origin: [u32; 2], size: [u32; 2]) -> Vec<[usize; 2]> {
        let of = kit.of(image);
        let (_, [row, _]) = kit.whole(image);
        let [x, y] = origin.map(|texel| texel / of.texels.side);
        let [across, down] = size.map(|texels| of.blocks(texels));
        let first = |line: u32| ((y + line) * row + x * of.texels.bytes) as usize;
        (0..down)
            .map(|line| [first(line), (across * of.texels.bytes) as usize])
            .collect()
    }

    fn takes(&mut self, kit: &Kit, drawn: Move) {
        let line = |lines: Lines, at: usize| lines.offset as usize + at * lines.pitch as usize;
        match drawn {
            Move::In(lines, image, Area { origin, size }) => {
                for (at, [first, length]) in
                    Self::rows(kit, image, origin, size).into_iter().enumerate()
                {
                    let from = line(lines, at);
                    let bytes = self.buffers[lines.buffer][from..from + length].to_vec();
                    self.image(image)[first..first + length].copy_from_slice(&bytes);
                }
            }
            Move::Out(image, Area { origin, size }, lines) => {
                for (at, [first, length]) in
                    Self::rows(kit, image, origin, size).into_iter().enumerate()
                {
                    let into = line(lines, at);
                    let bytes = self.image(image)[first..first + length].to_vec();
                    self.buffers[lines.buffer][into..into + length].copy_from_slice(&bytes);
                }
            }
            Move::Across(image, Area { origin, size }, into, place) => {
                let from = Self::rows(kit, image, origin, size);
                for ([first, length], [second, _]) in
                    (from.into_iter()).zip(Self::rows(kit, into, place, size))
                {
                    let bytes = self.image(image)[first..first + length].to_vec();
                    self.image(into)[second..second + length].copy_from_slice(&bytes);
                }
            }
            Move::Bytes([from, first], [into, second], length) => {
                let first = first as usize;
                let bytes = self.buffers[from as usize][first..first + length as usize].to_vec();
                self.buffers[into as usize][second as usize..][..bytes.len()]
                    .copy_from_slice(&bytes);
            }
            Move::Fill(buffer, [first, length], byte) => {
                self.buffers[buffer][first as usize..][..length as usize].fill(byte);
            }
            Move::Clear(image) => {
                let (_, texel) = kit.of(image).texels.clear.expect("a pass clears it");
                (self.image(image).chunks_mut(texel.len()))
                    .for_each(|at| at.copy_from_slice(texel));
            }
        }
    }

    fn behind(kit: &Kit, turns: &[Turn]) -> Self {
        let mut held = Self::first(kit);
        for drawn in turns.iter().filter_map(|turn| turn.drawn) {
            held.takes(kit, drawn);
        }
        held
    }

    /// What of it each line names.
    fn lines(&self) -> Vec<String> {
        // FNV-1a.
        let hashed = |bytes: &[u8]| {
            let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
            format!("{hash:016x}")
        };
        let buffers = self.buffers.iter().enumerate();
        let mut lines: Vec<_> = buffers
            .map(|(at, bytes)| format!("buffer {at} {}", hashed(bytes)))
            .collect();
        lines.extend(self.images.iter().map(|(image, bytes)| {
            let Image {
                texture,
                level,
                layer,
            } = image;
            format!("texture {texture} {level} {layer} {}", hashed(bytes))
        }));
        lines
    }
}

/// A row's objects.
struct Table<'a> {
    kit: &'a Kit,
    buffers: Vec<Handle>,
    textures: Vec<Handle>,
    /// What the row starts from: the buffers' bytes, then the images', each at a multiple of 256.
    first: Handle,
    /// What it ends with, in the same places.
    last: Handle,
    places: Vec<u32>,
    length: u32,
}

impl<'a> Table<'a> {
    fn new(b: &mut Bench<'_>, kit: &'a Kit) -> Result<Self, Abort> {
        let zeros = vec![0; LENGTH as usize];
        let buffers = vec![
            b.zeroed(LENGTH as usize)?,
            b.private(LENGTH as usize)?,
            b.managed(&zeros)?,
        ];
        let mut textures = Vec::new();
        for (texture, pitch) in kit.textures.iter().zip(&kit.pitches) {
            let mut spec = texture.spec;
            if let Some(pitch) = *pitch {
                let [width, height] = spec.size;
                let backing = b.zeroed((pitch * height) as usize)?;
                spec = spec.over_buffer(OverBuffer {
                    buffer: backing,
                    offset: 0,
                    bytes_per_row: pitch.into(),
                    row_bytes: (width * texture.texels.bytes).into(),
                    plane: None,
                    video: None,
                });
            }
            textures.push(b.target(&spec)?);
        }
        let held = Held::first(kit);
        let mut bytes = held.buffers.concat();
        let mut places = Vec::new();
        for (image, texels) in &held.images {
            places.push(bytes.len() as u32);
            // Metal's side holds a copy to a row for each row of texels.
            let ([.., height], [row, rows]) = {
                let (area, blocks) = kit.whole(*image);
                (area.size, blocks)
            };
            bytes.extend(texels);
            let room = bytes.len() + (row * (height - rows)) as usize;
            bytes.resize(room.next_multiple_of(256), 0);
        }
        Ok(Self {
            kit,
            buffers,
            textures,
            first: b.buffer(&bytes)?,
            last: b.zeroed(bytes.len())?,
            places,
            length: bytes.len() as u32,
        })
    }

    fn rows(&self, lines: Lines) -> BufferRows {
        BufferRows {
            buffer: self.buffers[lines.buffer],
            offset: lines.offset.into(),
            row_pitch: lines.pitch,
        }
    }

    /// The command of a copy; none for a clear.
    fn step(&self, drawn: Move) -> Option<BlitStep> {
        let place = |image: Image, origin| self.kit.of(image).place(image, origin);
        let plane = Plane::Whole;
        Some(match drawn {
            Move::In(lines, image, Area { origin, size }) => BlitStep::In {
                from: self.rows(lines),
                size,
                into: self.textures[image.texture],
                into_place: place(image, origin),
                plane,
            },
            Move::Out(image, Area { origin, size }, lines) => BlitStep::Out {
                from: self.textures[image.texture],
                from_place: place(image, origin),
                size,
                into: self.rows(lines),
                plane,
            },
            Move::Across(image, Area { origin, size }, into, at) => BlitStep::Across {
                from: self.textures[image.texture],
                from_place: place(image, origin),
                size,
                into: self.textures[into.texture],
                into_place: place(into, at),
            },
            Move::Bytes([from, first], [into, second], length) => BlitStep::Bytes {
                from: self.buffers[from as usize],
                from_offset: first.into(),
                into: self.buffers[into as usize],
                into_offset: second.into(),
                length: length.into(),
            },
            Move::Fill(buffer, [first, length], value) => BlitStep::Fill {
                buffer: self.buffers[buffer],
                offset: first.into(),
                length: length.into(),
                value,
            },
            Move::Clear(_) => return None,
        })
    }

    fn clear(&self, image: Image) -> RenderWork {
        let of = self.kit.of(image);
        let (color, _) = of.texels.clear.expect("a pass clears it");
        let at = of.at(image);
        let place = AttachmentPlace {
            level: at.level,
            slice: at.slice,
            depth_plane: at.depth_plane,
            ..AttachmentPlace::BASE
        };
        let color = PassColor::cleared(self.textures[image.texture], color).placed(place);
        RenderWork::Pass(RenderPass::clearing(vec![color]))
    }

    /// The copies of every buffer and image, between where they lie and `first` or `last`.
    fn all(&self, into: bool) -> RenderWork {
        let mut steps = Vec::new();
        for (&buffer, offset) in self.buffers.iter().zip((0..).step_by(LENGTH as usize)) {
            let length = LENGTH.into();
            steps.push(match into {
                true => BlitStep::Bytes {
                    from: self.first,
                    from_offset: offset,
                    into: buffer,
                    into_offset: 0,
                    length,
                },
                false => BlitStep::Bytes {
                    from: buffer,
                    from_offset: 0,
                    into: self.last,
                    into_offset: offset,
                    length,
                },
            });
        }
        for (image, &offset) in self.kit.images().into_iter().zip(&self.places) {
            let (area, [row_pitch, _]) = self.kit.whole(image);
            let texture = self.textures[image.texture];
            let place = self.kit.of(image).place(image, [0; 2]);
            let rows = |buffer| BufferRows {
                buffer,
                offset: offset.into(),
                row_pitch,
            };
            steps.push(match into {
                true => BlitStep::In {
                    from: rows(self.first),
                    size: area.size,
                    into: texture,
                    into_place: place,
                    plane: Plane::Whole,
                },
                false => BlitStep::Out {
                    from: texture,
                    from_place: place,
                    size: area.size,
                    into: rows(self.last),
                    plane: Plane::Whole,
                },
            });
        }
        RenderWork::Blit(BlitPass::new(steps))
    }

    /// The encoders of `turns`: a blit encoder for the copies up to each clear, whose pass follows.
    fn encoded(&self, turns: &[Turn]) -> Vec<RenderWork> {
        let moves: Vec<_> = turns.iter().filter_map(|turn| turn.drawn).collect();
        let mut work = Vec::new();
        for moves in moves.split_inclusive(|drawn| matches!(drawn, Move::Clear(_))) {
            let steps: Vec<_> = moves.iter().filter_map(|&drawn| self.step(drawn)).collect();
            if !steps.is_empty() {
                work.push(RenderWork::Blit(BlitPass::new(steps)));
            }
            if let Some(Move::Clear(image)) = moves.last() {
                work.push(self.clear(*image));
            }
        }
        work
    }

    /// What the buffers and textures hold behind `turns`.
    fn left(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Held, Abort> {
        b.render(&[self.all(true)])?;
        let encoders: Vec<_> = turns.chunk_by(|_, next| !next.begins).collect();
        for encoders in encoders.chunks(5) {
            let work: Vec<_> = (encoders.iter())
                .flat_map(|turns| self.encoded(turns))
                .collect();
            if !work.is_empty() {
                b.render(&work)?;
            }
        }
        b.render(&[self.all(false)])?;
        let bytes = b.read(self.last, self.length as usize)?;
        let buffers = bytes.chunks(LENGTH as usize).take(BUFFERS);
        let images = (self.kit.images().into_iter().zip(&self.places)).map(|(image, &place)| {
            let (_, [row, rows]) = self.kit.whole(image);
            let texels = &bytes[place as usize..][..(row * rows) as usize];
            (image, texels.to_vec())
        });
        Ok(Held {
            buffers: buffers.map(<[u8]>::to_vec).collect(),
            images: images.collect(),
        })
    }
}

fn copies(b: &mut Bench<'_>) {
    for row in 0..ROWS {
        b.lone_row(&format!("copies-{row}"), |b| {
            let mut lot = Lot::of_row(row);
            let kit = Kit::drawn(&mut lot, row);
            let turns = kit.turns(&mut lot);
            shown(b, &kit, turns)
        });
    }
}

fn last_blocks(b: &mut Bench<'_>) {
    for (at, &texels) in WHOLE[BLOCKS].iter().enumerate() {
        for (corner, &area) in LAST_BOXES.iter().enumerate() {
            b.lone_row(&format!("{:?}-{corner}", texels.format), |b| {
                let mut lot = Lot::of_row((100 + 4 * at + corner) as u32);
                let kit = Kit::alone(texels);
                let image = Image {
                    texture: 0,
                    level: 1,
                    layer: 0,
                };
                let lines = kit.lines(&mut lot, image, area);
                let turn = Turn {
                    at: 0,
                    begins: true,
                    sets: Vec::new(),
                    drawn: lines.map(|lines| Move::In(lines, image, area)),
                };
                shown(b, &kit, vec![turn])
            });
        }
    }
}

/// Shows what `turns` leave of what `kit` starts with, and at a side that parts from [`Held`] the
/// fewest of them a wrong answer needs.
fn shown(b: &mut Bench<'_>, kit: &Kit, turns: Vec<Turn>) -> Result<(), Abort> {
    let table = Table::new(b, kit)?;
    let left = table.left(b, &turns)?;
    b.shows_value("held", Value::Lines(left.lines()));
    if let Some(parted) = b.parted(&left, || Some(Held::behind(kit, &turns))) {
        let smallest = shrunk(
            parted,
            turns,
            |_| true,
            |fewer| Ok::<_, Abort>(table.left(b, fewer)? != Held::behind(kit, fewer)),
        )?;
        let mut lines: Vec<_> = (kit.textures.iter())
            .map(|of| format!("{:?}", of.spec))
            .collect();
        for turn in &smallest {
            lines.push(format!("{} {:?}", turn.begins, turn.drawn));
        }
        let right = Held::behind(kit, &smallest).lines();
        let left = table.left(b, &smallest)?.lines();
        let parts = left
            .iter()
            .zip(&right)
            .filter(|(left, right)| left != right);
        lines.extend(parts.map(|(left, right)| format!("{left} for {right}")));
        b.shows_value("smallest", Value::Lines(lines));
    }
    Ok(())
}

//! Views of textures drawn by lot, and what kernels, copies and passes do through them.
//!
//! - `views-drawn-by-lot`: twenty-four rows, each a fixed chance order of forty writes, reads, copies
//!   and clears over two buffers and four textures, each move through a view: the texture itself, or
//!   one of eight views of them, each of another format of the texel's size, another shape (a slice
//!   of an array or a face of a cube as one image, a cube's faces as an array, six slices as a cube),
//!   a part of the levels and slices, or another order of the channels.
//!
//! - `heap-places-drawn-by-lot`: twenty-four rows of the same whose buffers and textures lie over one
//!   another in two places of a tracked heap, each some bytes from the next. What is written to one
//!   ends what the others of its place held.
//!
//! A kernel writes a box of texels through a view or reads one into a buffer; a copy goes between a
//! view and a buffer or between two views of one format; a pass clears one image. The next move may
//! reach the same texels through another view, in the same encoder or a later one, and Metal orders
//! the two.
//!
//! The row shows a hash of each buffer's bytes and of each level's texels of each slice, face or
//! plane, read through the texture itself. Beside the device, `Held` works them out. Where the two
//! part, the row takes moves and encoders' ends away one at a time while they still do, and shows
//! the fewest a wrong answer needs at `smallest`, which Metal's recording has no place of.
//!
//! # Why every answer is exact
//!
//! A texel is whole numbers, or an eight-bit channel that a pass clears to 0 or 1. A view of another
//! format is of the texel's size, and reads and writes the texel's bits.
//!
//! # Why this family is safe
//!
//! Every box lies inside the level of a view and every row of a read inside its buffer, no copy
//! writes the image it reads, a view of another format is of a texture that names that usage, and
//! every texel is written before one is read: before the first move, or in a heap, where a resource
//! is first written whole wherever another was last in its place (`Held::allows`).

use super::by_lot::{shrunk, Lot, Turn as AnyTurn};
use crate::case::{Abort, Case, Handle};
use crate::compute_pass::{ComputeStep, Dispatching};
use crate::heap_query::HeapSpec;
use crate::render::{
    AttachmentPlace, BlitPass, BlitStep, BufferRows, HeapPlace, PassColor, Plane, ReadAt,
    RenderPass, RenderWork, TargetShape, TargetSpec, TexelPlace,
};
use crate::scene::{Bench, Scene};
use crate::texture_query::Storage;
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Value;
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{PixelFormat, TextureSwizzle, TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new("views-drawn-by-lot", |b| rows(b, "views", 100))),
        Box::new(Scene::new("heap-places-drawn-by-lot", |b| {
            rows(b, "places", 200);
        })),
    ]
}

const ROWS: u32 = 24;
const MOVES: u32 = 40;
const BUFFERS: u32 = 2;
/// The bytes of each.
const LENGTH: u32 = 16 << 10;
const TEXTURES: u32 = 4;
const VIEWS: u32 = 8;
/// The texels a side of a texture has at most.
const SIDE: u32 = 24;
const FIXTURE: &str = "shader_programs/view_lots";
/// The bytes of each of a heap's two places: more than any resource of a row takes behind the
/// farthest it begins from the place's start.
const PLACE: u64 = 2 << 20;
/// What the start of a resource in a heap is a multiple of.
const STEP: u64 = 64 << 10;

/// A format: its channels, the bits of each, and whether they are whole numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Texels {
    format: PixelFormat,
    channels: u32,
    bits: u32,
    whole: bool,
}

const fn texels(format: PixelFormat, channels: u32, bits: u32) -> Texels {
    Texels {
        format,
        channels,
        bits,
        whole: true,
    }
}

const fn unorm(format: PixelFormat, channels: u32) -> Texels {
    Texels {
        format,
        channels,
        bits: 8,
        whole: false,
    }
}

/// The formats whose texels are of one size.
const FORMATS: [&[Texels]; 5] = [
    &[
        texels(PixelFormat::R8Uint, 1, 8),
        unorm(PixelFormat::R8Unorm, 1),
    ],
    &[
        texels(PixelFormat::RG8Uint, 2, 8),
        texels(PixelFormat::R16Uint, 1, 16),
        unorm(PixelFormat::RG8Unorm, 2),
    ],
    &[
        texels(PixelFormat::R32Uint, 1, 32),
        texels(PixelFormat::RG16Uint, 2, 16),
        texels(PixelFormat::RGBA8Uint, 4, 8),
        unorm(PixelFormat::RGBA8Unorm, 4),
        unorm(PixelFormat::BGRA8Unorm, 4),
    ],
    &[
        texels(PixelFormat::RG32Uint, 2, 32),
        texels(PixelFormat::RGBA16Uint, 4, 16),
    ],
    &[texels(PixelFormat::RGBA32Uint, 4, 32)],
];

impl Texels {
    fn bytes(self) -> u32 {
        self.channels * self.bits / 8
    }

    /// The channel at place `at` of the texel's bytes.
    fn at(self, at: u32) -> usize {
        match self.format {
            PixelFormat::BGRA8Unorm => [2, 1, 0, 3][at as usize],
            _ => at as usize,
        }
    }

    fn mask(self) -> u32 {
        u32::MAX >> (32 - self.bits)
    }

    /// The bytes of the texel whose channels hold `values`.
    fn packed(self, values: [u32; 4]) -> Vec<u8> {
        let size = self.bits as usize / 8;
        (0..self.channels)
            .flat_map(|at| values[self.at(at)].to_le_bytes()[..size].to_vec())
            .collect()
    }

    /// The channels a read answers for the texel of `bytes`.
    fn read(self, bytes: &[u8]) -> [u32; 4] {
        let mut values = [0, 0, 0, 1];
        for (at, channel) in bytes.chunks(self.bits as usize / 8).enumerate() {
            let mut word = [0; 4];
            word[..channel.len()].copy_from_slice(channel);
            values[self.at(at as u32)] = u32::from_le_bytes(word);
        }
        values
    }

    /// The colour a pass clears to and the texel's bytes then, for the number `n`.
    fn cleared(self, n: u32) -> ([f64; 4], Vec<u8>) {
        let values = [0, 1, 2, 3].map(|channel| match self.whole {
            true => (n * 37 + channel * 11) & self.mask() & 0xffff,
            false => n >> channel & 1,
        });
        let held = values.map(|value| match self.whole {
            true => value,
            false => value * 0xff,
        });
        (values.map(f64::from), self.packed(held))
    }
}

/// A texture the row makes.
struct Texture {
    spec: TargetSpec,
    shape: TargetShape,
}

impl Texture {
    fn drawn(lot: &mut Lot, texels: Texels) -> Self {
        let kind = lot.below(5);
        let mut size = [1 + lot.below(SIDE), 1 + lot.below(SIDE)];
        let mut shape = match kind {
            0 => TargetShape::chain(1),
            1 => TargetShape::array(2 + lot.below(3)),
            2 => TargetShape::array(6 + lot.below(3)),
            3 => TargetShape {
                texture_type: TextureType::Cube,
                ..TargetShape::chain(1)
            },
            _ => TargetShape::volume(1 + lot.below(5)),
        };
        // A cube is square, and so is what a view may make one of.
        if matches!(kind, 2 | 3) {
            size[1] = size[0];
        }
        let longest = size[0].max(size[1]).max(shape.depth);
        shape.levels = 1 + lot.below(longest.ilog2() + 1);
        let mut spec = TargetSpec::read(texels.format, size);
        spec.shader_write = texels.whole;
        spec.pixel_format_view = !lot.one_in(4);
        match lot.below(6) {
            0 => spec.shared = true,
            1 => spec.managed = true,
            _ => {}
        }
        spec.shape = Some(shape);
        Self { spec, shape }
    }

    fn size(&self, level: u32) -> [u32; 2] {
        TargetShape::level_size(self.spec.size, level)
    }

    fn slices(&self) -> u32 {
        match self.shape.texture_type {
            TextureType::Cube => 6,
            TextureType::Type3D => 1,
            _ => self.shape.array_length,
        }
    }
}

/// A view of a texture, or the texture itself: a range of its levels and of its slices.
#[derive(Clone, Debug)]
struct View {
    texture: usize,
    /// Its place in the list of [`FORMATS`]' that the texture's texel has.
    texels: Texels,
    shape: TextureType,
    levels: [u32; 2],
    slices: [u32; 2],
    swizzle: [u32; 4],
    call: Option<ViewCall>,
}

const STRAIGHT: [u32; 4] = [0, 1, 2, 3];
const CHANNELS: [TextureSwizzle; 6] = [
    TextureSwizzle::Red,
    TextureSwizzle::Green,
    TextureSwizzle::Blue,
    TextureSwizzle::Alpha,
    TextureSwizzle::Zero,
    TextureSwizzle::One,
];

impl View {
    fn drawn(lot: &mut Lot, textures: &[Texture], of: &[(usize, Texels)]) -> Self {
        let texture = lot.below(TEXTURES) as usize;
        let parent = &textures[texture];
        let (size, own) = of[texture];
        let texels = match parent.spec.pixel_format_view {
            true => lot.of(FORMATS[size]),
            false => own,
        };
        let from = lot.below(parent.shape.levels);
        let levels = [from, 1 + lot.below(parent.shape.levels - from)];
        let slices = parent.slices();
        let kind = parent.shape.texture_type;
        let (shape, slices) = match (kind, lot.below(3)) {
            (TextureType::Type3D | TextureType::Type2D, _) => (kind, [0, 1]),
            (_, 0) => (TextureType::Type2D, [lot.below(slices), 1]),
            (_, 1) if slices >= 6 => (TextureType::Cube, [lot.below(slices - 5), 6]),
            _ => {
                let first = lot.below(slices);
                let count = 1 + lot.below(slices - first);
                (TextureType::Type2DArray, [first, count])
            }
        };
        // Apple's GPUs write no view of another order.
        let swizzle = match texels.whole && lot.one_in(4) {
            true => [0; 4].map(|_| lot.below(6)),
            false => STRAIGHT,
        };
        let call = match (swizzle == STRAIGHT, lot.below(2)) {
            (true, 0) => ViewCall::LevelsSlices,
            (_, 1) => ViewCall::Descriptor,
            _ => ViewCall::Swizzled,
        };
        Self {
            texture,
            texels,
            shape,
            levels,
            slices,
            swizzle,
            call: Some(call),
        }
    }

    fn request(&self, call: ViewCall) -> ViewRequest {
        let [red, green, blue, alpha] = self.swizzle.map(|at| CHANNELS[at as usize]);
        ViewRequest {
            call,
            format: self.texels.format,
            texture_type: self.shape,
            first_level: self.levels[0].into(),
            level_count: self.levels[1].into(),
            first_slice: self.slices[0].into(),
            slice_count: self.slices[1].into(),
            swizzle: TextureSwizzleChannels::new(red, green, blue, alpha),
        }
    }

    /// The numbers a kernel reads for the texel of `bytes`.
    fn read(&self, bytes: &[u8]) -> [u32; 4] {
        let values = self.texels.read(bytes);
        self.swizzle.map(|at| match at {
            4 => 0,
            5 => 1,
            at => values[at as usize],
        })
    }

    /// The end of the names of the kernels that take it.
    fn kernel(&self) -> usize {
        match self.shape {
            TextureType::Type2DArray => 1,
            TextureType::Cube => 2,
            TextureType::Type3D => 3,
            _ => 0,
        }
    }
}

const WRITES: [&str; 4] = [
    "vl_write_image",
    "vl_write_array",
    "vl_write_cube",
    "vl_write_volume",
];
const READS: [&str; 4] = [
    "vl_read_image",
    "vl_read_array",
    "vl_read_cube",
    "vl_read_volume",
];

/// One level of one slice, face or plane, of a view or, in [`Held`], of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Image {
    of: usize,
    level: u32,
    layer: u32,
}

/// A box of texels: its first and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Area {
    origin: [u32; 2],
    size: [u32; 2],
}

/// Rows in a buffer: the first byte, and the bytes from one row to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lines {
    buffer: usize,
    offset: u32,
    pitch: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Move {
    /// A kernel writes the texels that follow from the number.
    Write(Image, Area, u32),
    /// A kernel reads them, a word each.
    Read(Image, Area, Lines),
    In(Lines, Image, Area),
    Out(Image, Area, Lines),
    /// Into the box of the same size at the last place.
    Across(Image, Area, Image, [u32; 2]),
    /// A pass's own, to what the number says.
    Clear(Image, u32),
    /// A range of a buffer, and the byte.
    Fill(usize, [u32; 2], u8),
    /// The bytes a buffer of the row starts with, or would.
    Given(usize),
}

type Turn = AnyTurn<(), Move>;

/// What a row is drawn over: the textures, then the views, of which the first are the textures.
struct Kit {
    textures: Vec<Texture>,
    views: Vec<View>,
    /// In a heap, the place of each buffer and then of each texture, and how many times [`STEP`]
    /// from its start each begins.
    places: Option<Vec<[u32; 2]>>,
}

/// What a move reads or writes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Thing {
    Buffer(usize),
    Texture(usize),
}

impl Kit {
    fn drawn(lot: &mut Lot, heap: bool) -> Self {
        let sizes = [lot.below(5) as usize, 2];
        let (mut textures, mut of) = (Vec::new(), Vec::new());
        for at in 0..TEXTURES as usize {
            let size = sizes[at % 2];
            let texels = lot.of(FORMATS[size]);
            textures.push(Texture::drawn(lot, texels));
            of.push((size, texels));
        }
        let own = |(texture, parent): (usize, &Texture)| View {
            texture,
            texels: of[texture].1,
            shape: parent.shape.texture_type,
            levels: [0, parent.shape.levels],
            slices: [0, parent.slices()],
            swizzle: STRAIGHT,
            call: None,
        };
        let mut views: Vec<_> = textures.iter().enumerate().map(own).collect();
        views.extend((0..VIEWS).map(|_| View::drawn(lot, &textures, &of)));
        let places = heap.then(|| {
            let places = (0..BUFFERS + TEXTURES).map(|_| [lot.below(2), lot.below(8)]);
            places.collect()
        });
        if heap {
            for texture in &mut textures {
                (texture.spec.shared, texture.spec.managed) = (false, false);
            }
        }
        Self {
            textures,
            views,
            places,
        }
    }

    /// The place of `thing` in the heap.
    fn place(&self, thing: Thing) -> Option<[u32; 2]> {
        let places = self.places.as_ref()?;
        Some(match thing {
            Thing::Buffer(at) => places[at],
            Thing::Texture(at) => places[BUFFERS as usize + at],
        })
    }

    /// Whether what is written to `one` may lie over `other`.
    fn over(&self, one: Thing, other: Thing) -> bool {
        let place = |thing| self.place(thing).map(|[place, _]| place);
        one != other && place(one).is_some() && place(one) == place(other)
    }

    /// The image of the texture that `image` of a view is.
    fn held(&self, image: Image) -> Image {
        let view = &self.views[image.of];
        Image {
            of: view.texture,
            level: view.levels[0] + image.level,
            layer: view.slices[0] + image.layer,
        }
    }

    fn size(&self, image: Image) -> [u32; 2] {
        let held = self.held(image);
        self.textures[held.of].size(held.level)
    }

    /// The images of view `of` at `level` of its own.
    fn layers(&self, of: usize, level: u32) -> u32 {
        let view = &self.views[of];
        let parent = &self.textures[view.texture];
        match view.shape {
            TextureType::Type3D => (parent.shape.depth >> (view.levels[0] + level)).max(1),
            _ => view.slices[1],
        }
    }

    /// Every image of the textures.
    fn images(&self) -> Vec<Image> {
        let mut images = Vec::new();
        for (of, texture) in self.textures.iter().enumerate() {
            for level in 0..texture.shape.levels {
                let layers = self.layers(of, level);
                images.extend((0..layers).map(|layer| Image { of, level, layer }));
            }
        }
        images
    }

    fn noise(seed: u32, length: u32) -> Vec<u8> {
        let mut lot = Lot::of_row(2000 + seed);
        let words = (0..length.div_ceil(4))
            .flat_map(|_| (lot.below(1 << 16) | lot.below(1 << 16) << 16).to_le_bytes());
        words.take(length as usize).collect()
    }

    fn area(&self, lot: &mut Lot, image: Image) -> Area {
        let size = self.size(image);
        if lot.one_in(3) {
            return Area {
                origin: [0; 2],
                size,
            };
        }
        let along = size.map(|texels| {
            let first = lot.below(texels);
            (first, 1 + lot.below(texels - first))
        });
        Area {
            origin: along.map(|(first, _)| first),
            size: along.map(|(_, size)| size),
        }
    }

    /// Where a buffer has the room for the rows of a box of texels of `bytes` each.
    fn lines(lot: &mut Lot, size: [u32; 2], bytes: u32) -> Lines {
        let pitch = bytes * (size[0] + lot.below(3));
        let room = LENGTH - pitch * size[1];
        Lines {
            buffer: lot.below(BUFFERS) as usize,
            offset: bytes * lot.below(room / bytes + 1),
            pitch,
        }
    }

    /// The next move, which `held` allows and then takes.
    fn moved(&self, lot: &mut Lot, held: &mut Held, at: u32) -> Move {
        loop {
            let of = lot.below(self.views.len() as u32) as usize;
            let view = &self.views[of];
            let level = lot.below(view.levels[1]);
            let layer = lot.below(self.layers(of, level));
            let image = Image { of, level, layer };
            let area = self.area(lot, image);
            let bytes = view.texels.bytes();
            let written = view.texels.whole && self.textures[view.texture].spec.shader_write;
            let straight = view.swizzle == STRAIGHT;
            let kinds = match self.places {
                Some(_) => 14,
                None => 11,
            };
            let drawn = match lot.below(kinds) {
                0..3 if written && straight => Some(Move::Write(image, area, 1 + 77 * at)),
                3..6 if view.texels.whole => {
                    Some(Move::Read(image, area, Self::lines(lot, area.size, 4)))
                }
                6 if straight => Some(Move::In(Self::lines(lot, area.size, bytes), image, area)),
                7 if straight => Some(Move::Out(image, area, Self::lines(lot, area.size, bytes))),
                8 if straight => self.across(lot, image, area),
                9 if straight => Some(Move::Clear(image, 1 + at)),
                10 | 11 => {
                    let buffer = lot.below(BUFFERS) as usize;
                    let whole = self.places.is_some() && lot.one_in(2);
                    let length = match whole {
                        true => LENGTH,
                        false => 4 * (1 + lot.below(LENGTH / 8)),
                    };
                    let first = 4 * lot.below((LENGTH - length) / 4 + 1);
                    let byte = lot.below(0x100) as u8;
                    Some(Move::Fill(buffer, [first, length], byte))
                }
                12 | 13 => Some(Move::Given(lot.below(BUFFERS) as usize)),
                _ => None,
            };
            if let Some(drawn) = drawn.filter(|&drawn| held.allows(self, drawn)) {
                held.takes(self, drawn);
                return drawn;
            }
        }
    }

    /// A copy of `area` of `image` into another image, through a view of the same format.
    fn across(&self, lot: &mut Lot, image: Image, area: Area) -> Option<Move> {
        let of = lot.below(self.views.len() as u32) as usize;
        let (view, from) = (&self.views[of], &self.views[image.of]);
        let level = lot.below(view.levels[1]);
        let layer = lot.below(self.layers(of, level));
        let into = Image { of, level, layer };
        let room = self.size(into);
        let place = [0, 1].map(|along| {
            let room = room[along].checked_sub(area.size[along])?;
            Some(lot.below(room + 1))
        });
        let taken = view.texels == from.texels
            && view.swizzle == STRAIGHT
            && self.held(into) != self.held(image);
        let place = [place[0]?, place[1]?];
        taken.then_some(Move::Across(image, area, into, place))
    }

    fn turns(&self, lot: &mut Lot) -> Vec<Turn> {
        let mut held = Held::first(self);
        let turns = (0..MOVES).map(|at| Turn {
            at,
            begins: at == 0 || lot.one_in(4),
            sets: Vec::new(),
            drawn: Some(self.moved(lot, &mut held, at)),
        });
        turns.collect()
    }
}

/// An image and the bytes it is given.
type Written = (Image, Vec<u8>);

/// The bytes the buffers and the textures' images hold: none where another resource was last
/// written over them.
#[derive(Clone, Debug, PartialEq)]
struct Held {
    buffers: Vec<Option<Vec<u8>>>,
    images: Vec<(Image, Option<Vec<u8>>)>,
}

impl Held {
    /// What a row begins with, which a heap's does not.
    fn first(kit: &Kit) -> Self {
        let (buffers, images) = Self::noise(kit);
        let begins = |bytes| kit.places.is_none().then_some(bytes);
        Self {
            buffers: buffers.into_iter().map(begins).collect(),
            images: (images.into_iter())
                .map(|(image, bytes)| (image, begins(bytes)))
                .collect(),
        }
    }

    /// The bytes given to each buffer and image.
    fn noise(kit: &Kit) -> (Vec<Vec<u8>>, Vec<Written>) {
        let buffers = (0..BUFFERS).map(|at| Kit::noise(at, LENGTH));
        let images = (kit.images().into_iter().zip(BUFFERS..)).map(|(image, seed)| {
            let [width, height] = kit.size(image);
            let bytes = kit.views[image.of].texels.bytes();
            (image, Kit::noise(seed, width * height * bytes))
        });
        (buffers.collect(), images.collect())
    }

    /// Whether every byte and texel that `drawn` reads was written, and what it writes in part.
    fn allows(&self, kit: &Kit, drawn: Move) -> bool {
        let image = |image: Image| {
            let of = kit.held(image);
            (self.images.iter()).any(|(held, bytes)| *held == of && bytes.is_some())
        };
        let whole = |of: Image, size: [u32; 2]| size == kit.size(of);
        let written = |of: Image, size| whole(of, size) || image(of);
        let buffer = |at: usize| self.buffers[at].is_some();
        match drawn {
            Move::Write(of, area, _) => written(of, area.size),
            Move::Read(of, _, lines) | Move::Out(of, _, lines) => {
                // One written over the other as it is read.
                let apart = !kit.over(Thing::Texture(kit.held(of).of), Thing::Buffer(lines.buffer));
                image(of) && buffer(lines.buffer) && apart
            }
            Move::In(lines, of, area) => {
                let apart = !kit.over(Thing::Texture(kit.held(of).of), Thing::Buffer(lines.buffer));
                buffer(lines.buffer) && written(of, area.size) && apart
            }
            Move::Across(from, area, into, _) => {
                let [one, other] = [from, into].map(|of| Thing::Texture(kit.held(of).of));
                image(from) && written(into, area.size) && !kit.over(one, other)
            }
            Move::Clear(..) | Move::Given(_) => true,
            Move::Fill(at, [_, length], _) => length == LENGTH || buffer(at),
        }
    }

    /// The bytes of the image of the texture that `image` of a view is.
    fn image(&self, kit: &Kit, image: Image) -> &[u8] {
        let of = kit.held(image);
        let held = self.images.iter().find(|(held, _)| *held == of);
        held.and_then(|(_, bytes)| bytes.as_deref())
            .expect("a move reads an image of the row that was written")
    }

    /// The same, to be written: what lies over it holds nothing from here.
    fn image_written(&mut self, kit: &Kit, image: Image) -> &mut [u8] {
        let of = kit.held(image);
        self.ends(kit, Thing::Texture(of.of));
        let [width, height] = kit.size(image);
        let length = width * height * kit.views[image.of].texels.bytes();
        let held = self.images.iter_mut().find(|(held, _)| *held == of);
        let (_, bytes) = held.expect("a move names an image of the row");
        bytes.get_or_insert_with(|| vec![0; length as usize])
    }

    fn buffer(&self, at: usize) -> &[u8] {
        self.buffers[at]
            .as_deref()
            .expect("a move reads a buffer that was written")
    }

    fn buffer_written(&mut self, kit: &Kit, at: usize) -> &mut [u8] {
        self.ends(kit, Thing::Buffer(at));
        self.buffers[at].get_or_insert_with(|| vec![0; LENGTH as usize])
    }

    /// What lies over `written` holds nothing.
    fn ends(&mut self, kit: &Kit, written: Thing) {
        for (at, bytes) in self.buffers.iter_mut().enumerate() {
            if kit.over(written, Thing::Buffer(at)) {
                *bytes = None;
            }
        }
        for (image, bytes) in &mut self.images {
            if kit.over(written, Thing::Texture(image.of)) {
                *bytes = None;
            }
        }
    }

    /// The range of each row of a box, in the image's bytes.
    fn rows(kit: &Kit, image: Image, origin: [u32; 2], size: [u32; 2]) -> Vec<[usize; 2]> {
        let bytes = kit.views[image.of].texels.bytes();
        let [width, _] = kit.size(image);
        (0..size[1])
            .map(|line| {
                let first = (origin[1] + line) * width + origin[0];
                [first, size[0]].map(|texels| (texels * bytes) as usize)
            })
            .collect()
    }

    fn takes(&mut self, kit: &Kit, drawn: Move) {
        let line = |lines: Lines, at: usize| lines.offset as usize + at * lines.pitch as usize;
        match drawn {
            Move::Write(image, Area { origin, size }, number) => {
                let texels = kit.views[image.of].texels;
                let rows = Self::rows(kit, image, origin, size);
                for (y, [first, length]) in (0..).zip(rows) {
                    let row = (0..size[0]).flat_map(|x: u32| {
                        let values = [0, 1, 2, 3].map(|lane: u32| {
                            ((number ^ x.wrapping_mul(0x9e37_79b1))
                                .wrapping_add(y * 40503)
                                .wrapping_add(lane * 977))
                                & texels.mask()
                        });
                        texels.packed(values)
                    });
                    let row: Vec<u8> = row.collect();
                    self.image_written(kit, image)[first..first + length].copy_from_slice(&row);
                }
            }
            Move::Read(image, Area { origin, size }, lines) => {
                let view = &kit.views[image.of];
                let rows = Self::rows(kit, image, origin, size);
                for (at, [first, length]) in rows.into_iter().enumerate() {
                    let bytes = self.image(kit, image)[first..first + length].to_vec();
                    let words = bytes
                        .chunks(view.texels.bytes() as usize)
                        .flat_map(|texel| {
                            let word = (view.read(texel).into_iter())
                                .zip([1, 31, 961, 29791])
                                .fold(0_u32, |sum, (value, by)| {
                                    sum.wrapping_add(value.wrapping_mul(by))
                                });
                            word.to_le_bytes()
                        });
                    let words: Vec<u8> = words.collect();
                    self.buffer_written(kit, lines.buffer)[line(lines, at)..][..words.len()]
                        .copy_from_slice(&words);
                }
            }
            Move::In(lines, image, Area { origin, size }) => {
                let rows = Self::rows(kit, image, origin, size);
                for (at, [first, length]) in rows.into_iter().enumerate() {
                    let from = line(lines, at);
                    let bytes = self.buffer(lines.buffer)[from..from + length].to_vec();
                    self.image_written(kit, image)[first..first + length].copy_from_slice(&bytes);
                }
            }
            Move::Out(image, Area { origin, size }, lines) => {
                let rows = Self::rows(kit, image, origin, size);
                for (at, [first, length]) in rows.into_iter().enumerate() {
                    let into = line(lines, at);
                    let bytes = self.image(kit, image)[first..first + length].to_vec();
                    self.buffer_written(kit, lines.buffer)[into..into + length]
                        .copy_from_slice(&bytes);
                }
            }
            Move::Across(image, Area { origin, size }, into, place) => {
                let from = Self::rows(kit, image, origin, size);
                let rows = from.into_iter().zip(Self::rows(kit, into, place, size));
                for ([first, length], [second, _]) in rows {
                    let bytes = self.image(kit, image)[first..first + length].to_vec();
                    self.image_written(kit, into)[second..second + length].copy_from_slice(&bytes);
                }
            }
            Move::Clear(image, number) => {
                let (_, texel) = kit.views[image.of].texels.cleared(number);
                (self.image_written(kit, image).chunks_mut(texel.len()))
                    .for_each(|at| at.copy_from_slice(&texel));
            }
            Move::Fill(at, [first, length], byte) => {
                self.buffer_written(kit, at)[first as usize..][..length as usize].fill(byte);
            }
            Move::Given(at) => {
                let bytes = Kit::noise(at as u32, LENGTH);
                self.buffer_written(kit, at).copy_from_slice(&bytes);
            }
        }
    }

    /// Whether each of `turns` is allowed behind those before it.
    fn sound(kit: &Kit, turns: &[Turn]) -> bool {
        let mut held = Self::first(kit);
        turns.iter().filter_map(|turn| turn.drawn).all(|drawn| {
            let allowed = held.allows(kit, drawn);
            if allowed {
                held.takes(kit, drawn);
            }
            allowed
        })
    }

    fn behind(kit: &Kit, turns: &[Turn]) -> Self {
        let mut held = Self::first(kit);
        for drawn in turns.iter().filter_map(|turn| turn.drawn) {
            held.takes(kit, drawn);
        }
        held
    }

    /// A hash of what each line names.
    fn lines(&self) -> Vec<String> {
        // FNV-1a.
        let hashed = |bytes: &Option<Vec<u8>>| {
            let Some(bytes) = bytes else {
                return "written over".to_owned();
            };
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
            let Image { of, level, layer } = image;
            format!("texture {of} {level} {layer} {}", hashed(bytes))
        }));
        lines
    }
}

/// A row's objects.
struct Table<'a> {
    kit: &'a Kit,
    buffers: Vec<Handle>,
    /// A texture for each view, the textures' own first.
    views: Vec<Handle>,
    writes: Vec<Handle>,
    reads: Vec<Handle>,
    /// What the row starts from: the buffers' bytes, then the images', each at a multiple of 256.
    first: Handle,
    /// What it ends with, in the same places.
    last: Handle,
    places: Vec<u32>,
    length: u32,
}

impl<'a> Table<'a> {
    fn new(b: &mut Bench<'_>, kit: &'a Kit) -> Result<Self, Abort> {
        let heap = match kit.places {
            Some(_) => {
                let heap = HeapSpec::placement(2 * PLACE, Storage::Private);
                Some(b.heap(&heap.tracked(HazardTrackingMode::Tracked))?)
            }
            None => None,
        };
        let place = |thing| -> Option<(Handle, u64)> {
            let [place, steps] = kit.place(thing)?.map(u64::from);
            Some((heap?, place * PLACE + steps * STEP))
        };
        let mut buffers = Vec::new();
        for at in 0..BUFFERS as usize {
            buffers.push(match place(Thing::Buffer(at)) {
                Some((heap, offset)) => b.heap_buffer(heap, offset, LENGTH.into())?,
                None if at == 0 => b.zeroed(LENGTH as usize)?,
                None => b.private(LENGTH as usize)?,
            });
        }
        let mut views: Vec<Handle> = Vec::new();
        for (at, texture) in kit.textures.iter().enumerate() {
            let mut spec = texture.spec;
            spec.heap = place(Thing::Texture(at)).map(|(heap, offset)| HeapPlace { heap, offset });
            views.push(b.target(&spec)?);
        }
        for view in &kit.views {
            if let Some(call) = view.call {
                views.push(b.view(views[view.texture], &view.request(call))?);
            }
        }
        let (buffered, images) = Held::noise(kit);
        let mut bytes = buffered.concat();
        let mut places = Vec::new();
        for (_, texels) in &images {
            places.push(bytes.len() as u32);
            bytes.extend(texels);
            bytes.resize(bytes.len().next_multiple_of(256), 0);
        }
        let mut kernels = |names: [&str; 4]| -> Result<Vec<Handle>, Abort> {
            (names.iter()).map(|name| b.kernel(FIXTURE, name)).collect()
        };
        let (writes, reads) = (kernels(WRITES)?, kernels(READS)?);
        Ok(Self {
            kit,
            buffers,
            views,
            writes,
            reads,
            first: b.buffer(&bytes)?,
            last: b.zeroed(bytes.len())?,
            places,
            length: bytes.len() as u32,
        })
    }

    fn at(&self, image: Image) -> ReadAt {
        match self.kit.views[image.of].shape {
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

    fn rows(&self, lines: Lines) -> BufferRows {
        BufferRows {
            buffer: self.buffers[lines.buffer],
            offset: lines.offset.into(),
            row_pitch: lines.pitch,
        }
    }

    /// The command of a copy.
    fn copy(&self, drawn: Move) -> Option<BlitStep> {
        let plane = Plane::Whole;
        Some(match drawn {
            Move::In(lines, image, Area { origin, size }) => BlitStep::In {
                from: self.rows(lines),
                size,
                into: self.views[image.of],
                into_place: self.place(image, origin),
                plane,
            },
            Move::Out(image, Area { origin, size }, lines) => BlitStep::Out {
                from: self.views[image.of],
                from_place: self.place(image, origin),
                size,
                into: self.rows(lines),
                plane,
            },
            Move::Across(image, Area { origin, size }, into, at) => BlitStep::Across {
                from: self.views[image.of],
                from_place: self.place(image, origin),
                size,
                into: self.views[into.of],
                into_place: self.place(into, at),
            },
            Move::Fill(buffer, [first, length], value) => BlitStep::Fill {
                buffer: self.buffers[buffer],
                offset: first.into(),
                length: length.into(),
                value,
            },
            Move::Given(buffer) => BlitStep::Bytes {
                from: self.first,
                from_offset: (buffer as u64) * u64::from(LENGTH),
                into: self.buffers[buffer],
                into_offset: 0,
                length: LENGTH.into(),
            },
            _ => return None,
        })
    }

    /// The commands of a kernel's move.
    fn dispatched(&self, drawn: Move) -> Option<Vec<ComputeStep>> {
        let (image, area, number, kernels, lines) = match drawn {
            Move::Write(image, area, number) => (image, area, number, &self.writes, None),
            Move::Read(image, area, lines) => {
                (image, area, lines.pitch / 4, &self.reads, Some(lines))
            }
            _ => return None,
        };
        let view = &self.kit.views[image.of];
        let [x, y] = area.origin;
        let mask = view.texels.mask();
        let place = [x, y, image.layer, image.level, number, mask];
        let mut steps = vec![
            ComputeStep::Pipeline(kernels[view.kernel()]),
            ComputeStep::Texture {
                texture: self.views[image.of],
                index: 0,
            },
            ComputeStep::Bytes {
                bytes: place.into_iter().flat_map(u32::to_le_bytes).collect(),
                index: 0,
            },
        ];
        steps.extend(lines.map(|lines| ComputeStep::Buffer {
            buffer: self.buffers[lines.buffer],
            offset: lines.offset.into(),
            index: 1,
        }));
        steps.push(ComputeStep::DispatchThreads {
            grid: [area.size[0], area.size[1], 1],
            threads: [8, 4, 1],
        });
        Some(steps)
    }

    fn clear(&self, image: Image, number: u32) -> RenderWork {
        let (color, _) = self.kit.views[image.of].texels.cleared(number);
        let at = self.at(image);
        let place = AttachmentPlace {
            level: at.level,
            slice: at.slice,
            depth_plane: at.depth_plane,
            ..AttachmentPlace::BASE
        };
        let color = PassColor::cleared(self.views[image.of], color).placed(place);
        RenderWork::Pass(RenderPass::clearing(vec![color]))
    }

    /// The copies of every buffer and image `held` has the bytes of, between where they lie and
    /// `first` or `last`.
    fn all(&self, held: &Held, into: bool) -> Vec<RenderWork> {
        let mut steps = Vec::new();
        let buffers = self.buffers.iter().zip(&held.buffers);
        for ((&buffer, bytes), at) in buffers.zip((0..).step_by(LENGTH as usize)) {
            if bytes.is_none() {
                continue;
            }
            let ((from, from_offset), (into, into_offset)) = match into {
                true => ((self.first, at), (buffer, 0)),
                false => ((buffer, 0), (self.last, at)),
            };
            steps.push(BlitStep::Bytes {
                from,
                from_offset,
                into,
                into_offset,
                length: LENGTH.into(),
            });
        }
        for ((image, bytes), &offset) in held.images.iter().zip(&self.places) {
            if bytes.is_none() {
                continue;
            }
            let image = *image;
            let size = self.kit.size(image);
            let texture = self.views[image.of];
            let place = self.place(image, [0; 2]);
            let rows = |buffer| BufferRows {
                buffer,
                offset: offset.into(),
                row_pitch: size[0] * self.kit.views[image.of].texels.bytes(),
            };
            let plane = Plane::Whole;
            steps.push(match into {
                true => BlitStep::In {
                    from: rows(self.first),
                    size,
                    into: texture,
                    into_place: place,
                    plane,
                },
                false => BlitStep::Out {
                    from: texture,
                    from_place: place,
                    size,
                    into: rows(self.last),
                    plane,
                },
            });
        }
        match steps.is_empty() {
            true => Vec::new(),
            false => vec![RenderWork::Blit(BlitPass::new(steps))],
        }
    }

    /// The encoders of `turns`: one for the moves in a row that are of one kind.
    fn encoded(&self, turns: &[Turn]) -> Vec<RenderWork> {
        let mut work: Vec<RenderWork> = Vec::new();
        // Whether the last encoder takes the next move of its kind.
        let mut open = false;
        for drawn in turns.iter().filter_map(|turn| turn.drawn) {
            if let Some(copy) = self.copy(drawn) {
                match work.last_mut().filter(|_| open) {
                    Some(RenderWork::Blit(pass)) => pass.steps.push(copy),
                    _ => work.push(RenderWork::Blit(BlitPass::new(vec![copy]))),
                }
                open = true;
            } else if let Some(steps) = self.dispatched(drawn) {
                match work.last_mut().filter(|_| open) {
                    Some(RenderWork::Compute { steps: held, .. }) => held.extend(steps),
                    _ => work.push(RenderWork::Compute {
                        dispatching: Dispatching::Serial,
                        steps,
                    }),
                }
                open = true;
            } else {
                if let Move::Clear(image, number) = drawn {
                    work.push(self.clear(image, number));
                }
                open = false;
            }
        }
        work
    }

    /// What the buffers and textures hold behind `turns`.
    fn left(&self, b: &mut Bench<'_>, turns: &[Turn]) -> Result<Held, Abort> {
        let (first, last) = (Held::first(self.kit), Held::behind(self.kit, turns));
        let given = self.all(&first, true);
        if !given.is_empty() {
            b.render(&given)?;
        }
        let encoders: Vec<_> = turns.chunk_by(|_, next| !next.begins).collect();
        for encoders in encoders.chunks(5) {
            let work: Vec<_> = (encoders.iter())
                .flat_map(|turns| self.encoded(turns))
                .collect();
            if !work.is_empty() {
                b.render(&work)?;
            }
        }
        let read = self.all(&last, false);
        if !read.is_empty() {
            b.render(&read)?;
        }
        let bytes = b.read(self.last, self.length as usize)?;
        let buffers = (last.buffers.iter()).zip(bytes.chunks(LENGTH as usize));
        let images = last.images.iter().zip(&self.places);
        Ok(Held {
            buffers: (buffers.map(|(held, bytes)| held.as_ref().map(|_| bytes.to_vec()))).collect(),
            images: (images.map(|((image, held), &place)| {
                let bytes = held
                    .as_ref()
                    .map(|held| bytes[place as usize..][..held.len()].to_vec());
                (*image, bytes)
            }))
            .collect(),
        })
    }
}

/// The rows of a case, each named for `name` and drawn from its number behind `seed`: in a heap those
/// of `places`.
fn rows(b: &mut Bench<'_>, name: &str, seed: u32) {
    for row in 0..ROWS {
        b.lone_row(&format!("{name}-{row}"), |b| {
            let mut lot = Lot::of_row(seed + row);
            let kit = Kit::drawn(&mut lot, name == "places");
            let turns = kit.turns(&mut lot);
            let table = Table::new(b, &kit)?;
            let left = table.left(b, &turns)?;
            b.shows_value("held", Value::Lines(left.lines()));
            if let Some(parted) = b.parted(&left, || Some(Held::behind(&kit, &turns))) {
                let smallest = shrunk(
                    parted,
                    turns,
                    |fewer| Held::sound(&kit, fewer),
                    |fewer| Ok::<_, Abort>(table.left(b, fewer)? != Held::behind(&kit, fewer)),
                )?;
                let mut lines: Vec<_> = (kit.textures.iter())
                    .map(|of| format!("{:?}", of.spec))
                    .collect();
                lines.extend(kit.views.iter().map(|view| format!("{view:?}")));
                lines.push(format!("{:?}", kit.places));
                for turn in &smallest {
                    lines.push(format!("{} {:?}", turn.begins, turn.drawn));
                }
                let right = Held::behind(&kit, &smallest).lines();
                let left = table.left(b, &smallest)?.lines();
                let parts = left
                    .iter()
                    .zip(&right)
                    .filter(|(left, right)| left != right);
                lines.extend(parts.map(|(left, right)| format!("{left} for {right}")));
                b.shows_value("smallest", Value::Lines(lines));
            }
            Ok(())
        });
    }
}

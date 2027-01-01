//! Command buffers drawn by lot: encoders of every kind, in a chance order, over a handful of
//! textures and buffers.
//!
//! - `mixed-encoders-drawn-by-lot`: thirty-two rows, each a fixed chance order of twenty-four
//!   encoders in several command buffers. The textures have three levels and two slices and are
//!   bound whole or through a view of one level of one slice; one lies over a buffer, whose words
//!   the other commands read and write too. A pass has up to three targets, each loaded, cleared or
//!   neither and stored or not, and up to four draws that blend, mask channels or write a buffer. A
//!   compute encoder is serial, or concurrent with a barrier where two dispatches meet. A blit
//!   encoder has up to four commands: copies of parts between buffers and textures, fills, and
//!   mipmap generation. The host writes parts of the shared and the managed buffer between command
//!   buffers, and the program lets go of a texture (of its own memory, or of a heap, where the next
//!   lies at the same place) and of the shared buffer among its commands and makes others in their
//!   place. In every other row each command buffer is committed as soon as it is encoded.
//! - `mixed-encoders-with-depth-drawn-by-lot`: the same number of rows with two more textures, of
//!   depths (three levels, two slices) and of depths beside stencils (two slices). Two passes in
//!   three have one as their depth attachment, each plane loaded, cleared or neither and stored or
//!   not, and some have no other. Their draws lie at one depth each, under a chance depth and
//!   stencil state. Later draws and dispatches read the depths and the stencils, whole or through a
//!   view, and blits copy them to buffers and to the other slice.
//! - `mixed-encoders-of-targets-drawn-by-lot`: such rows again, where a draw in three reads what the
//!   pixel holds of a target of its own pass (`[[color(n)]]`), as the draws before it left it, and
//!   blends, masks or tests over it as the others do.
//! - `mixed-encoders-of-blocks-drawn-by-lot`: such rows with three compressed textures more, of BC1,
//!   BC3 and BC7, whose five levels end in two that are smaller than a block. Blits copy whole blocks
//!   out of buffers, from image to image and back into buffers; draws and dispatches read the texels,
//!   or sample them, as they sample those of the other textures, at one level and at a texel's
//!   middle.
//! - `mixed-encoders-of-children-drawn-by-lot`: such rows where the draws of half the passes are those
//!   of up to four children of a parallel render encoder. Metal draws them in the order the children
//!   were made, whichever is encoded first; the runtime's side joins them.
//! - `mixed-encoders-of-barriers-drawn-by-lot`: rows of targets where a draw in three reads something
//!   in its vertex function too, vertex functions store texels and words that later draws of the pass
//!   read, and a memory barrier of a scope or of named resources, after the vertex stage, orders the
//!   two (`stores`).
//! - `mixed-encoders-over-three-queues-by-lot`: such rows whose encoders lie on three queues, in an
//!   order that shared events alone state (`queues`).
//! - `mixed-encoders-in-places-behind-fences-by-lot`: such rows whose textures and private buffers take
//!   three places of an untracked heap by turns, in an order that fences alone state (`places`).
//! - `mixed-encoders-of-tables-drawn-by-lot`: the first case's kinds again, where every draw and
//!   every dispatch finds what it reads and writes in a table in memory, textures by their resource
//!   IDs and buffers by their addresses. In two rows of four an encoder has one table and says first
//!   that it uses each resource there; in the others each step has its own, and the encoder says so
//!   before the first step that takes one. The host writes a table as the encoder is encoded, over
//!   another's once that one is through. No pass turns back to how its draws read the bytes under a
//!   texture first, as texels or as words, and none with one table turns at all: a Radeon needs a
//!   barrier at each turn, and an encoder says once that it uses a resource (the runtime's README,
//!   Known gaps of textures).
//! - `words-read-behind-their-texels`: two draws alone, which read the same bytes of a buffer as a
//!   texture's texels and as words (`behind`).
//!
//! The row shows a hash of each image and each buffer. Beside the device, `Held` works them out.
//! Where the two part, the row takes commands, encoders and command buffers' ends away one at a
//! time while they still do, and shows the fewest a wrong answer needs at `smallest`, which Metal's
//! recording has no place of.
//!
//! # Why every answer is exact
//!
//! What Metal leaves undefined is known texel by texel and word by word, and never read or shown:
//! what was never written, and an attachment loaded or stored with `DontCare`. A shader writes
//! codes that are multiples of four and floats that are whole multiples of 64. A sum, a least or a
//! greatest of two of them is a code (clamped as the format clamps it) or a float of the format,
//! and so is the mean `generateMipmaps` takes of four; where one is not, `Held` calls the texel
//! undefined. Depths are whole 64ths, so a comparison is one of whole numbers. Where what is
//! undefined decides a test, what the draw leaves there is undefined; no draw of a pass with
//! depths writes a buffer. A compressed texel is read where every device decodes it alike
//! (`blocks`).
//!
//! # Why this family is safe
//!
//! A draw is one triangle of at most 256 pixels and a dispatch at most 256 threads; no function
//! loops, and every read and write lies inside its resource. No draw reads an image or a buffer its
//! pass writes, a texture its pass has a colour target in but as `[[color(n)]]`, or its attached
//! depths and stencils, at any level, behind a draw that may write them. No two draws of a pass
//! write one buffer, and no command reads the image or the words it writes. A vertex function stores a
//! word or a texel a point. Every event waited for is signalled, and every fence updated, by a command
//! committed before.

mod behind;
mod blocks;
mod deep;
mod held;
mod lot;
mod places;
mod queues;
mod stores;
mod table;
#[cfg(test)]
mod tests;
mod things;

use deep::{Deep, Tests};
use held::Held;
use lot::turns;
use stores::{Before, Ordered, Told};
use table::{hashed, lines, right, Table};

use super::by_lot::{shrunk, Lot, Turn as AnyTurn};
use crate::case::{Abort, Handle};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE};
use crate::degradation::Degradation;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::heap_query::HeapSpec;
use crate::render::{
    AttachmentPlace, Blend, BlitPass, BlitStep, BufferRows, ColorState, CommitsAt, OnQueue,
    OverBuffer, PassColor, PassDepth, PassStencil, Plane, Queued, ReadAt, Released, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction, StepResource,
    TargetShape, TargetSpec, TexelPlace,
};
use crate::scene::{Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::{Element, Value};
use crate::values::{HazardTrackingMode, LoadAction, StoreAction};
use crate::work::Storage;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, DataType, PixelFormat, PrimitiveType,
    TextureSwizzleChannels, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: none, core Metal
        Scene::new("mixed-encoders-drawn-by-lot", |b| commands(b, COLORS)),
        // Row: none, core Metal
        Scene::new("mixed-encoders-with-depth-drawn-by-lot", |b| {
            commands(b, DEEP)
        }),
        // Row: none, core Metal
        Scene::new("mixed-encoders-of-targets-drawn-by-lot", |b| {
            commands(b, OWN)
        })
        .announcing(FETCHES),
        // Row: none, core Metal
        Scene::new("mixed-encoders-of-blocks-drawn-by-lot", |b| {
            commands(b, BLOCKS)
        })
        .announcing(DECODES),
        // Row: none, core Metal
        Scene::new("mixed-encoders-of-children-drawn-by-lot", |b| {
            commands(b, CHILDREN)
        })
        .announcing(DECODES),
        // Row: none, core Metal
        Scene::new("mixed-encoders-of-barriers-drawn-by-lot", |b| {
            commands(b, BARRIERS)
        })
        .announcing(FETCHES),
        // Row: none, core Metal
        Scene::new("mixed-encoders-over-three-queues-by-lot", |b| {
            commands(b, QUEUES)
        })
        .costing(60)
        .announcing(FETCHES),
        // Row: none, core Metal
        Scene::new("mixed-encoders-in-places-behind-fences-by-lot", |b| {
            commands(b, PLACES)
        })
        .costing(60)
        .announcing(FETCHES),
        // Row: none, core Metal
        Scene::new("mixed-encoders-of-tables-drawn-by-lot", |b| {
            commands(b, TABLES)
        }),
        // Row: none, core Metal
        Scene::new(
            "words-read-behind-their-texels",
            behind::words_behind_texels,
        ),
    ]
}

/// The note of a draw that reads a target of its pass: a pixel that two triangles of one draw cover
/// may read either's. Each draw here is one triangle.
const FETCHES: &[Degradation] = &[Degradation::UnorderedFetchWithinDraw];
/// That one, and the note of a compressed texel, which a device may round its own way. The texels
/// here are those every device decodes alike ([`blocks`]).
const DECODES: &[Degradation] = &[
    Degradation::UnorderedFetchWithinDraw,
    Degradation::CompressedTexelDecode,
];
const FIXTURE: &str = "shader_programs/mixed_encoders_by_lot";
/// The same functions, and those of depths.
const DEEP_FIXTURE: &str = "shader_programs/mixed_encoders_with_depth_by_lot";
/// Those, and one that reads a target of its own pass.
const OWN_FIXTURE: &str = "shader_programs/mixed_encoders_of_targets_by_lot";
/// Those, and those that sample.
const BLOCK_FIXTURE: &str = "shader_programs/mixed_encoders_of_blocks_by_lot";
/// Those of targets, and vertex functions that read and store.
const BARRIER_FIXTURE: &str = "shader_programs/mixed_encoders_of_barriers_by_lot";
/// Functions of the first that find what they read and write in a table in memory.
const TABLE_FIXTURE: &str = "shader_programs/mixed_encoders_of_tables_by_lot";
const ROWS: u32 = 32;
const ENCODERS: u32 = 24;
/// The texels along each side of a texture's first level.
const SIDE: u32 = 16;
/// The levels and the slices of each texture of its own memory.
const LEVELS: u32 = 3;
const SLICES: u32 = 2;
/// The formats: 8-bit codes, 16-bit floats and words. A pass's target of one is at its index.
const FORMATS: [PixelFormat; 3] = [
    PixelFormat::RGBA8Unorm,
    PixelFormat::RGBA16Float,
    PixelFormat::R32Uint,
];
const CODES: usize = 0;
const FLOATS: usize = 1;
/// The texture over [`UNDER`]: one image of codes.
const LAID: usize = 3;
/// A texture with one image, of floats, which the program lets go of and makes anew among its
/// commands: of its own memory, or in every other pair of rows at the start of a heap, each where
/// the one before it was.
const LOOSE: usize = 4;
/// The heap's bytes, past the texture and what a device adds to it.
const HEAP: u64 = 1 << 20;
/// The buffers: a shared, a private and a managed one, and the one under [`LAID`], whose storage is
/// the row's. The private and the managed one hold floats first.
const BUFFERS: usize = 4;
const SHARED: usize = 0;
const PRIVATE: usize = 1;
const MANAGED: usize = 2;
const UNDER: usize = 3;
/// A buffer's words, and those from one row of [`LAID`] to the next.
const WORDS: u32 = SIDE * PITCH;
const PITCH: u32 = 64;
/// `MTLBarrierScopeBuffers | MTLBarrierScopeTextures`.
const EVERYTHING: u64 = 3;

/// The textures of depths and of depths beside stencils, whose stencils are a texture here. The one
/// has a level for each of a colour texture's, the other the first alone.
const DEPTH: usize = 5;
const BOTH: usize = 6;
const STENCIL: usize = 7;
/// What an image of [`DEPTH`] or [`BOTH`] is of beside [`FORMATS`], and one of [`STENCIL`].
const DEPTHS: usize = 3;
const STENCILS: usize = 4;
/// The first of the compressed textures, one of each of [`PACKS`], whose levels go down to one of one
/// texel, and what an image of it is of beside [`STENCILS`]; the others' follow.
const PACKED: usize = 8;
const PACK: usize = 5;
const PACK_LEVELS: u32 = 5;
const PACKS: [PixelFormat; 3] = [
    PixelFormat::BC1RGBA,
    PixelFormat::BC3RGBA,
    PixelFormat::BC7RGBAUnorm,
];

type Turn = AnyTurn<Command, Encoder>;

/// What the rows of a case are of beside colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kinds {
    /// Passes with a depth attachment, and a stencil one in some.
    deep: bool,
    /// Draws that read a target of their pass.
    own: bool,
    /// Compressed textures, and steps that sample.
    blocks: bool,
    /// Passes of a parallel render encoder.
    children: bool,
    /// Vertex functions that store, and barriers inside a pass.
    barriers: bool,
    /// Encoders on three queues, ordered by events alone.
    queues: bool,
    /// Resources that take places of an untracked heap by turns, ordered by fences alone, and the row
    /// that says which share one.
    places: Option<u32>,
    /// Steps that find what they read and write in tables in memory, by resource IDs and addresses,
    /// and the row that says how many an encoder has.
    tables: Option<u32>,
}

impl Kinds {
    /// Whether each encoder has one table for all its steps, whose resources it says it uses first,
    /// or each step one of its own, whose resources it says it uses then; `None` where no step has
    /// one.
    fn one_table(self) -> Option<bool> {
        self.tables.map(|row| row / 2 % 2 == 0)
    }

    /// Those of a row.
    fn of_row(self, row: u32) -> Self {
        Self {
            places: self.places.map(|_| row),
            tables: self.tables.map(|_| row),
            ..self
        }
    }
}

const COLORS: Kinds = Kinds {
    deep: false,
    own: false,
    blocks: false,
    children: false,
    barriers: false,
    queues: false,
    places: None,
    tables: None,
};
const TABLES: Kinds = Kinds {
    tables: Some(0),
    ..COLORS
};
const DEEP: Kinds = Kinds {
    deep: true,
    ..COLORS
};
const OWN: Kinds = Kinds { own: true, ..DEEP };
const BLOCKS: Kinds = Kinds {
    blocks: true,
    ..OWN
};
const CHILDREN: Kinds = Kinds {
    children: true,
    ..BLOCKS
};
const BARRIERS: Kinds = Kinds {
    barriers: true,
    ..OWN
};
const QUEUES: Kinds = Kinds {
    queues: true,
    ..BARRIERS
};
const PLACES: Kinds = Kinds {
    places: Some(0),
    ..BARRIERS
};

/// One level of one slice of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Image {
    texture: usize,
    level: u32,
    slice: u32,
}

impl Image {
    const LAID: Image = Image {
        texture: LAID,
        level: 0,
        slice: 0,
    };

    const LOOSE: Image = Image {
        texture: LOOSE,
        level: 0,
        slice: 0,
    };

    /// Which of [`FORMATS`] it is of, or [`DEPTHS`], [`STENCILS`] or [`PACK`] and what follows.
    fn format(self) -> usize {
        match self.texture {
            LAID => CODES,
            LOOSE => FLOATS,
            DEPTH | BOTH => DEPTHS,
            STENCIL => STENCILS,
            PACKED.. => PACK + self.texture - PACKED,
            texture => texture,
        }
    }

    fn side(self) -> u32 {
        SIDE >> self.level
    }
}

/// Every image of a row of `kinds`.
fn images(kinds: Kinds) -> Vec<Image> {
    let mut images = vec![Image::LAID, Image::LOOSE];
    for texture in 0..FORMATS.len() {
        for level in 0..LEVELS {
            images.extend((0..SLICES).map(|slice| Image {
                texture,
                level,
                slice,
            }));
        }
    }
    if kinds.deep {
        for (texture, levels) in [(DEPTH, LEVELS), (BOTH, 1), (STENCIL, 1)] {
            for level in 0..levels {
                images.extend((0..SLICES).map(|slice| Image {
                    texture,
                    level,
                    slice,
                }));
            }
        }
    }
    if kinds.blocks {
        for texture in 0..PACKS.len() {
            for level in 0..PACK_LEVELS {
                images.extend((0..SLICES).map(|slice| Image {
                    texture: PACKED + texture,
                    level,
                    slice,
                }));
            }
        }
    }
    images
}

/// The words a texel of `format` has, or a block of a compressed one.
fn wide(format: usize) -> u32 {
    match format {
        FLOATS => 2,
        PACK.. => blocks::WIDE[format - PACK],
        _ => 1,
    }
}

/// An image, and whether a command takes it through a view of its level and slice alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bound {
    image: Image,
    viewed: bool,
}

/// What a step reads or writes: the place alone, an image, the 256 words of a buffer from one on, a
/// row of texels after another, what the pixel holds of a target of its own pass, or an image it
/// samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    Place,
    Texels(Bound),
    Words(usize, u32),
    Own(Image),
    /// An image through a sampler.
    Sampled(Bound),
}

/// What memory a command meets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Memory {
    Image(Image),
    Buffer(usize),
}

impl Memory {
    fn of(image: Image) -> Self {
        match image.texture {
            LAID => Self::Buffer(UNDER),
            // A stencil and the depths beside it are of one texture.
            STENCIL => Self::Image(Image {
                texture: BOTH,
                ..image
            }),
            _ => Self::Image(image),
        }
    }
}

impl At {
    fn memory(self) -> Option<Memory> {
        match self {
            At::Place | At::Own(_) => None,
            At::Texels(bound) | At::Sampled(bound) => Some(Memory::of(bound.image)),
            At::Words(buffer, _) => Some(Memory::Buffer(buffer)),
        }
    }

    /// The shader's number of the place.
    fn kind(self) -> u32 {
        match self {
            At::Place => 0,
            At::Texels(Bound { image, viewed }) => match (image.format(), viewed) {
                (DEPTHS, true) => 8,
                (DEPTHS, false) => 9,
                // A shader reads a stencil's words.
                (STENCILS, true) => 3,
                (STENCILS, false) => 6,
                // A compressed texel is one of codes.
                (PACK.., true) => 1,
                (PACK.., false) => 4,
                (format, viewed) => 1 + format as u32 + if viewed { 0 } else { 3 },
            },
            At::Words(..) => 7,
            At::Own(image) => 10 + image.format() as u32,
            At::Sampled(Bound { image, viewed }) => {
                13 + u32::from(!viewed) + 2 * u32::from(image.format() == FLOATS)
            }
        }
    }
}

/// A box of texels: its first and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Area {
    origin: [u32; 2],
    size: [u32; 2],
}

/// An encoder, or what the host does between two command buffers.
#[derive(Clone, Debug, PartialEq)]
enum Encoder {
    Pass {
        level: u32,
        targets: [Option<Target>; 3],
        deep: Option<Deep>,
        /// The children of a parallel render encoder its draws are split over, or 0.
        children: usize,
    },
    Kernels {
        concurrent: bool,
    },
    Blits,
    /// The host writes `count` words of a buffer from `first` on, once the command buffers before
    /// it are through.
    Host {
        buffer: usize,
        first: u32,
        count: u32,
        salt: u32,
    },
    /// The program lets go of an object the commands before may use, and makes another like it for
    /// those behind.
    Anew(Object),
}

/// What the program makes anew.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Object {
    /// The texture [`LOOSE`], which then holds nothing defined.
    Texture,
    /// The shared buffer, which then holds ones.
    Buffer,
}

/// A pass's target: its actions and what it clears to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Target {
    into: Bound,
    load: LoadAction,
    clear: [u32; 4],
    stored: bool,
}

/// One command of an encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Draw {
        from: At,
        /// What its vertex function reads for its fragments, which add it to the salt.
        told: Option<Told>,
        salt: u32,
        blend: usize,
        /// Whether it writes the first and the third channel alone.
        masked: bool,
        area: Area,
        /// The buffer it writes too, and from which word on.
        keeps: Option<(usize, u32)>,
        /// Its depth and what it is tested by, in a pass with a depth attachment.
        tests: Option<Tests>,
    },
    Dispatch {
        from: At,
        salt: u32,
        into: At,
        area: Area,
    },
    /// The same of a draw's vertex functions, which renders nothing.
    Store {
        from: At,
        salt: u32,
        into: At,
        area: Area,
    },
    /// A render encoder's memory barrier after the vertex stage, the only one an Apple GPU takes it
    /// after.
    Barrier {
        of: Ordered,
        before: Before,
    },
    /// So many words of one buffer into another.
    Bytes {
        from: (usize, u32),
        into: (usize, u32),
        count: u32,
    },
    Fill {
        buffer: (usize, u32),
        count: u32,
        value: u8,
    },
    /// A box of an image and the words of a buffer from one on, its rows so many words apart: into
    /// the image, or out of it.
    Rows {
        buffer: (usize, u32),
        pitch: u32,
        image: Bound,
        area: Area,
        inward: bool,
    },
    Across {
        from: Bound,
        area: Area,
        into: Bound,
        origin: [u32; 2],
    },
    Mipmaps(usize),
}

/// The blends: none, and four that take each side once.
const BLENDS: [Option<BlendOperation>; 5] = [
    None,
    Some(BlendOperation::Add),
    Some(BlendOperation::Min),
    Some(BlendOperation::Max),
    Some(BlendOperation::ReverseSubtract),
];

/// The blend's operation on a target of `format`. Words blend with nothing, and a difference of
/// floats would be below zero.
fn blends(format: usize, blend: usize) -> Option<BlendOperation> {
    match (format, BLENDS[blend]) {
        (CODES, blend) => blend,
        (FLOATS, Some(BlendOperation::ReverseSubtract)) => None,
        (FLOATS, blend) => blend,
        _ => None,
    }
}

fn commands(b: &mut Bench<'_>, kinds: Kinds) {
    for row in 0..ROWS {
        a_row(b, row, kinds);
    }
}

fn a_row(b: &mut Bench<'_>, row: u32, kinds: Kinds) {
    let kinds = kinds.of_row(row);
    b.lone_row(&format!("encoders-{row}"), |b| {
        let turns = turns(row, kinds);
        let sound = |turns: &[Turn]| Held::behind(kinds, turns).ok();
        let held = sound(&turns).expect("every encoder of a row is sound");
        let left = Table::new(b, row, kinds)?.left(b, &turns, &held)?;
        b.shows_value("held", Value::Lines(lines(kinds, &left, hashed)));
        if let Some(parted) = b.parted(&left, || Some(right(&held))) {
            // Each asks new objects, whose memory holds nothing of the last.
            let smallest = shrunk(
                parted,
                turns,
                |fewer| sound(fewer).is_some(),
                |fewer| {
                    let held = sound(fewer).expect("only sound ones are asked");
                    let left = Table::new(b, row, kinds)?.left(b, fewer, &held)?;
                    Ok::<_, Abort>(left != right(&held))
                },
            )?;
            let mut shown: Vec<_> = (smallest.iter())
                .map(|turn| format!("{} {:?} {:?}", turn.begins, turn.drawn, turn.sets))
                .collect();
            let held = sound(&smallest).expect("only sound ones are kept");
            let left = Table::new(b, row, kinds)?.left(b, &smallest, &held)?;
            let parted: Vec<_> = (left.iter().zip(&right(&held)))
                .map(|(left, right)| {
                    let at = (0..left.len()).find(|&at| left[at] != right[at]);
                    at.map_or(Vec::new(), |at| {
                        let to = (at + 16).min(left.len());
                        [&at.to_le_bytes()[..4], &left[at..to], &right[at..to]].concat()
                    })
                })
                .collect();
            let told = lines(kinds, &parted, |bytes| format!("{bytes:02x?}"));
            shown.extend(told.into_iter().filter(|line| !line.ends_with("[]")));
            b.shows_value("smallest", Value::Lines(shown));
        }
        Ok(())
    });
}

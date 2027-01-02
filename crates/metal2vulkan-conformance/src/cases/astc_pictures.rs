//! Pictures of ASTC blocks as programs use them: loaded, copied, viewed, streamed and drawn.
//!
//! `astc_textures` reads each format's decode texel by texel. These cases ask whether what a shader
//! reads follows every way blocks come into a texture, on a device that samples the blocks and on one
//! whose runtime keeps an unpacked image beside them. A block's texels are read behind each write.
//!
//! - `astc-picture-sampled-and-read`: a shared `ASTC_8x8_sRGB` picture of 768 by 768 texels, loaded by
//!   `replaceRegion:` and by a blit from a buffer, drawn through a linear sampler at an eighth of its
//!   size and texel by texel, and read by a kernel.
//! - `astc-blocks-moved`: a texture of four levels and an array of three slices, whose levels end inside
//!   a block, each loaded by the host, from a buffer and from another texture, whole and a block at a
//!   time, and by a blit into a view of the sibling format; every level read back by `getBytes:` or a
//!   blit and drawn through a view of its own, and through one of the sibling format.
//! - `astc-levels-streamed-in-while-drawn`: the five levels of a picture, one a frame, drawn through a
//!   sampler whose lowest level is the last to come, or through a view of the levels there.
//! - `astc-written-and-drawn-by-turns`: in one command buffer, a write, a draw, a write over a part, a
//!   draw, a copy over another part, and a draw and a kernel that read.
//!
//! Three formats stand for the family: `ASTC_4x4_LDR`, whose blocks tile as BC's do, `ASTC_8x8_sRGB`,
//! and `ASTC_6x5_LDR`, whose sides divide no power of two.
//!
//! **Tolerances.** A drawn texel is a code of an 8-bit target, one step off where the device's decode
//! or the sibling profile's lies on the other side of a rounding; blocks read back compare exactly.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a few rectangles over 64 by 32 pixels, or a kernel of 256 threads that reads
//! inside its texture.

use super::frame_targets::pass;
use super::stage_frames::Frames;
use super::streamed_textures::{drawing, nearest, of_levels, pieces, upload};
use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    BlitPass, BlitStep, BufferRows, ColorState, Dispatch, PassColor, Plane, ReadAt,
    RenderPipelineSpec, RenderStep, RenderWork, TargetSpec, TexelPlace,
};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::bind::AstcDecode;
use metal2vulkan::metal::{PixelFormat, SamplerMinMagFilter, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    const NOTES: &[Degradation] = &[
        Degradation::PixelSamplerScaling,
        Degradation::CompressedTexelDecode,
    ];
    vec![
        // Row: ASTC pixel formats, from Apple2
        Scene::new("astc-picture-sampled-and-read", sampled)
            .announcing(NOTES)
            .or(sampled_bounds),
        // Row: ASTC pixel formats, from Apple2
        Scene::new("astc-blocks-moved", moved)
            .announcing(NOTES)
            .or(moved_bounds),
        // Row: ASTC pixel formats, from Apple2
        Scene::new("astc-levels-streamed-in-while-drawn", streamed)
            .announcing(NOTES)
            .or(streamed_bounds),
        // Row: ASTC pixel formats, from Apple2
        Scene::new("astc-written-and-drawn-by-turns", by_turns)
            .announcing(NOTES)
            .or(by_turns_bounds),
    ]
}

/// The fixture whose fragments sample a texture at pieces of a target, and its functions.
const PIECES_OF: &str = "stream_feeds";
/// The fixture whose kernel reads the first 16 by 16 texels of a texture as floats, and the kernel.
const READS: (&str, &str) = ("format_scout", "scout_read_f");
/// The texels a side that kernel reads, and the bytes it leaves.
const READ_SIDE: u32 = 16;
const READ_LENGTH: usize = 16 * (READ_SIDE * READ_SIDE) as usize;

/// The size of every target.
const SCREEN: [u32; 2] = [64, 32];
/// The bytes of a block.
pub(super) const BLOCK: u32 = AstcDecode::BLOCK_BYTES;

/// A format of the family: the row's name, the format, the format whose view shares its blocks, and
/// its footprint.
pub(super) struct Kind {
    pub(super) name: &'static str,
    pub(super) format: PixelFormat,
    pub(super) sibling: PixelFormat,
    pub(super) block: [u32; 2],
}

pub(super) const KINDS: [Kind; 3] = [
    Kind {
        name: "4x4-ldr",
        format: PixelFormat::ASTC4x4LDR,
        sibling: PixelFormat::ASTC4x4SRGB,
        block: [4, 4],
    },
    Kind {
        name: "8x8-srgb",
        format: PixelFormat::ASTC8x8SRGB,
        sibling: PixelFormat::ASTC8x8LDR,
        block: [8, 8],
    },
    Kind {
        name: "6x5-ldr",
        format: PixelFormat::ASTC6x5LDR,
        sibling: PixelFormat::ASTC6x5SRGB,
        block: [6, 5],
    },
];

impl Kind {
    /// The blocks across and down a level of `size` texels.
    pub(super) fn across_and_down(&self, size: [u32; 2]) -> [u32; 2] {
        [0, 1].map(|axis| size[axis].div_ceil(self.block[axis]))
    }

    /// The blocks of a level of `size` texels drawn by `seed`, each row `past` blocks of zeros longer
    /// than the level's, and the bytes of a row.
    pub(super) fn level(
        &self,
        pool: &[[u8; 16]],
        seed: u32,
        size: [u32; 2],
        past: u32,
    ) -> (u32, Vec<u8>) {
        let [across, down] = self.across_and_down(size);
        let bytes = (0..down)
            .flat_map(|y| (0..across + past).map(move |x| (x, y)))
            .flat_map(|(x, y)| match x < across {
                true => pool[mixed(seed * 65536 + y * across + x) as usize % pool.len()],
                false => [0; 16],
            })
            .collect();
        ((across + past) * BLOCK, bytes)
    }
}

/// A number below 2^24 made of `n`.
const fn mixed(n: u32) -> u32 {
    n.wrapping_add(1).wrapping_mul(0x9e37_79b1) >> 8
}

/// Sixty-four blocks of `format` drawn by a seeded stream, which show more than one colour each: a
/// stream's blocks are often ones the format does not define, which read magenta throughout.
pub(super) fn pool(format: PixelFormat) -> Vec<[u8; 16]> {
    let decode = AstcDecode::of(format).expect("an ASTC format");
    let [width, height] = decode.block_extent();
    let mut state = 0x9e37_79b9_7f4a_7c15 ^ u64::from(format.as_raw());
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state.to_le_bytes()
    };
    let mut held = Vec::new();
    while held.len() < 64 {
        let mut block = [0; 16];
        block[..8].copy_from_slice(&next());
        block[8..].copy_from_slice(&next());
        let texels = decode.decode(&block, [width, height, 1]);
        let texels = texels.as_chunks::<16>().0;
        if texels.iter().any(|texel| *texel != texels[0]) {
            held.push(block);
        }
    }
    held
}

/// The 8-bit format a target takes to hold the codes a texture of `format` reads as.
fn shown_as(format: PixelFormat) -> PixelFormat {
    match AstcDecode::of(format) {
        Some(AstcDecode { srgb: true, .. }) => PixelFormat::RGBA8UnormSRGB,
        _ => PixelFormat::RGBA8Unorm,
    }
}

/// The pipeline that draws pieces of a texture into a target of `format`.
fn draws_into(b: &mut Bench<'_>, format: PixelFormat) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(format))];
    b.pipeline(
        PIECES_OF,
        &RenderPipelineSpec::new("sfd_piece", "sfd_sample", &colors),
    )
}

/// What a fragment samples: `texture` through `sampler`.
fn read_through(texture: Handle, sampler: Handle) -> [RenderStep; 2] {
    [
        RenderStep::FragmentTexture { texture, index: 0 },
        RenderStep::FragmentSampler { sampler, index: 0 },
    ]
}

/// A piece at `at` of `size` pixels that shows its texture from its first texel on, a texel a pixel.
fn whole_piece(at: [u32; 2], size: [u32; 2]) -> [u32; 8] {
    let from = at.map(|side| side.wrapping_neg());
    [at[0], at[1], size[0], size[1], from[0], from[1], 1, 0]
}

/// The dispatch of [`READS`]' kernel over `texture`, which leaves [`READ_LENGTH`] bytes in `into`.
fn reads(b: &mut Bench<'_>, texture: Handle, into: Handle) -> Result<RenderWork, Abort> {
    Ok(RenderWork::Dispatch(Dispatch {
        pipeline: b.kernel(READS.0, READS.1)?,
        buffers: vec![(into, 0)],
        textures: vec![texture],
        grid: [READ_SIDE, READ_SIDE, 1],
        threads: [READ_SIDE, READ_SIDE, 1],
    }))
}

// ---- The bounds -----------------------------------------------------------------------------------

/// `bound` at each of `sites` of the row `row`, by the notes of the device's decode, of its sRGB decode
/// and of its filter.
pub(super) fn within(row: &str, sites: &[String], bound: f64) -> Vec<Allowance> {
    sites
        .iter()
        .map(|site| {
            Allowance::new(
                format!("case/{row}/{site}"),
                Loosening::Absolute(bound),
                Justification::any_notice(&[
                    Degradation::CompressedTexelDecode,
                    Degradation::SrgbTexelDecode,
                    Degradation::DeviceSampling,
                ]),
            )
        })
        .collect()
}

/// One step of an 8-bit target.
const STEP: f64 = 1.0;

/// How far a texel read as a float may lie from Metal's: half a step of the 8 bits an unpacked texel
/// keeps, and of an sRGB code at the top of the curve, where a step is widest.
pub(super) const HALF_STEP: f64 = 2.4 / 1.055 / 255.0 / 2.0;

/// The same of the mean of four texels under weights of one half, each axis's a step of 1/256 off.
pub(super) const MEAN: f64 = HALF_STEP + 2.0 / 256.0;

// ---- A picture sampled and read ---------------------------------------------------------------------

const SAMPLED: [&str; 2] = ["loaded-by-the-host", "loaded-by-a-blit"];

fn sampled_bounds() -> Vec<Allowance> {
    let site = |name: &str| [name.to_owned()];
    SAMPLED
        .iter()
        .flat_map(|row| {
            [
                within(row, &site("smaller"), MEAN),
                within(row, &site("texel-by-texel"), STEP),
                within(row, &site("read"), HALF_STEP),
            ]
        })
        .flatten()
        .collect()
}

fn sampled(b: &mut Bench<'_>) {
    const SIDE: u32 = 768;
    let kind = &KINDS[1];
    let pool = pool(kind.format);
    let (row_pitch, blocks) = kind.level(&pool, 1, [SIDE; 2], 0);
    for (row, by_a_blit) in SAMPLED.into_iter().zip([false, true]) {
        b.row(row, |b| {
            let request = TextureRequest::read_2d(kind.format.as_raw(), SIDE, SIDE);
            let loaded = [Upload::level_0(
                [SIDE; 2],
                row_pitch,
                SIDE / kind.block[1],
                &blocks,
            )];
            let picture = b.texture(&match by_a_blit {
                true => request,
                false => request.loaded(&loaded),
            })?;
            let floats = PixelFormat::RGBA32Float;
            let codes = shown_as(kind.format);
            let smaller = b.target(&TargetSpec::read(floats, SCREEN))?;
            let exact = b.target(&TargetSpec::read(codes, SCREEN))?;
            let mut filtered = SamplerSpec::new();
            filtered.min_filter = SamplerMinMagFilter::Linear;
            filtered.mag_filter = SamplerMinMagFilter::Linear;
            let linear = b.sampler(&filtered)?;
            // A pixel every eight texels, whose centre is the corner four texels share.
            let all = [0, 0, SCREEN[0], SCREEN[1], 16, 40, 8, 0];
            let into_floats = draws_into(b, floats)?;
            let into_codes = draws_into(b, codes)?;
            let few = drawing(b, into_floats, &all, read_through(picture, linear))?;
            let each = pieces(3, 16, [SIDE, 1], |_| 0);
            let each = drawing(b, into_codes, &each, read_through(picture, linear))?;
            let read = b.zeroed(READ_LENGTH)?;
            let mut work = Vec::new();
            if by_a_blit {
                work.push(upload(b, picture, [SIDE; 2], row_pitch, &blocks)?);
            }
            work.push(pass(vec![PassColor::cleared(smaller, [0.0; 4])], None, few));
            work.push(pass(vec![PassColor::cleared(exact, [0.0; 4])], None, each));
            work.push(reads(b, picture, read)?);
            b.render(&work)?;
            b.shows_texels("smaller", smaller, SCREEN, Element::F32, 4)?;
            b.shows_texels("texel-by-texel", exact, SCREEN, Element::U8, 4)?;
            let read = b.read(read, READ_LENGTH)?;
            b.shows("read", read, Element::F32, 4 * READ_SIDE);
            Ok(())
        });
    }
}

// ---- Blocks moved -----------------------------------------------------------------------------------

/// A texture's shape: its name in a row's, its size, slices and levels.
struct Shape {
    name: &'static str,
    size: [u32; 2],
    slices: u32,
    levels: u32,
}

const SHAPES: [Shape; 2] = [
    Shape {
        name: "four-levels",
        size: [29, 17],
        slices: 1,
        levels: 4,
    },
    Shape {
        name: "three-slices",
        size: [20, 18],
        slices: 3,
        levels: 2,
    },
];

impl Shape {
    fn level_size(&self, level: u32) -> [u32; 2] {
        self.size.map(|side| (side >> level).max(1))
    }

    /// Every level and slice, slices innermost.
    fn each(&self) -> Vec<ReadAt> {
        (0..self.levels)
            .flat_map(|level| (0..self.slices).map(move |slice| ReadAt::new(level, slice)))
            .collect()
    }

    /// The texture of the shape in `format`.
    fn request(&self, format: PixelFormat) -> TextureRequest<'static> {
        let [width, height] = self.size;
        let mut request =
            TextureRequest::read_2d(format.as_raw(), width, height).levels(self.levels);
        if self.slices > 1 {
            request.texture_type = TextureType::Type2DArray;
            request.slices = self.slices;
        }
        request
    }

    /// The view in `format` of level and slice `at` of `texture`, whose own format is `held`.
    fn one(
        &self,
        b: &mut Bench<'_>,
        (texture, held): (Handle, PixelFormat),
        format: PixelFormat,
        at: ReadAt,
    ) -> Result<Handle, Abort> {
        let mut shape = ParentShape::texture_2d(held, self.levels.into());
        if self.slices > 1 {
            shape = shape.array(self.slices.into());
        }
        let view = ViewRequest::whole(ViewCall::LevelsSlices, &shape, format)
            .levels(at.level.into(), 1)
            .slices(TextureType::Type2D, at.slice.into(), 1);
        b.view(texture, &view)
    }

    /// The views in `format` of each level and slice of `texture`.
    fn views(
        &self,
        b: &mut Bench<'_>,
        of: (Handle, PixelFormat),
        format: PixelFormat,
    ) -> Result<Vec<Handle>, Abort> {
        (self.each().into_iter())
            .map(|at| self.one(b, of, format, at))
            .collect()
    }

    /// Emit at `name` every level and slice side by side, drawn through its view in `format`.
    fn shows(
        &self,
        b: &mut Bench<'_>,
        name: &str,
        views: &[Handle],
        format: PixelFormat,
    ) -> Result<(), Abort> {
        let codes = shown_as(format);
        let draws = draws_into(b, codes)?;
        let sampler = nearest(b, 0)?;
        let screen = b.target(&TargetSpec::read(codes, SCREEN))?;
        let mut at = [0, 0];
        let mut steps = Vec::new();
        for (place, view) in self.each().into_iter().zip(views) {
            let size = self.level_size(place.level);
            if at[0] + size[0] > SCREEN[0] {
                at = [0, self.size[1]];
            }
            let piece = whole_piece(at, size);
            // The pipeline and the sampler are set once: set again Metal's validation calls them redundant.
            let set = !steps.is_empty();
            let again = |step: &RenderStep| {
                matches!(
                    step,
                    RenderStep::Pipeline(_) | RenderStep::FragmentSampler { .. }
                )
            };
            let drawn = drawing(b, draws, &piece, read_through(*view, sampler))?;
            steps.extend(drawn.into_iter().filter(|step| !(set && again(step))));
            at[0] += size[0];
        }
        b.render(&[pass(
            vec![PassColor::cleared(screen, [0.0; 4])],
            None,
            steps,
        )])?;
        b.shows_texels(name, screen, SCREEN, Element::U8, 4)
    }

    /// Emit at `name` the blocks of every level and slice of `texture` as a blit writes them to a
    /// buffer, one level behind the other.
    fn shows_blocks(
        &self,
        b: &mut Bench<'_>,
        name: &str,
        texture: Handle,
        kind: &Kind,
    ) -> Result<(), Abort> {
        let rows = |at: &ReadAt| kind.across_and_down(self.level_size(at.level));
        let length: u32 = self
            .each()
            .iter()
            .map(rows)
            .map(|[x, y]| x * y * BLOCK)
            .sum();
        let buffer = b.zeroed(length as usize)?;
        let mut offset = 0;
        let mut steps = Vec::new();
        for at in self.each() {
            let [across, down] = rows(&at);
            steps.push(BlitStep::Out {
                from: texture,
                from_place: TexelPlace::first(at),
                size: self.level_size(at.level),
                into: BufferRows {
                    buffer,
                    offset,
                    row_pitch: across * BLOCK,
                },
                plane: Plane::Whole,
            });
            offset += u64::from(across * down * BLOCK);
        }
        b.render(&[RenderWork::Blit(BlitPass::new(steps))])?;
        let bytes = b.read(buffer, length as usize)?;
        b.shows(name, bytes, Element::U8, BLOCK);
        Ok(())
    }
}

/// The sites of a row of [`moved`] that hold drawn texels.
const DRAWN: [&str; 4] = [
    "first-drawn",
    "second-drawn",
    "third-drawn",
    "third-drawn-as-its-sibling",
];

fn moved_row(kind: &Kind, shape: &Shape) -> String {
    format!("{}-{}", kind.name, shape.name)
}

fn moved_bounds() -> Vec<Allowance> {
    let sites = DRAWN.map(str::to_owned);
    KINDS
        .iter()
        .flat_map(|kind| SHAPES.iter().map(move |shape| moved_row(kind, shape)))
        .flat_map(|row| within(&row, &sites, STEP))
        .collect()
}

fn moved(b: &mut Bench<'_>) {
    for kind in &KINDS {
        let pool = pool(kind.format);
        for shape in &SHAPES {
            b.row(&moved_row(kind, shape), |b| {
                blocks_moved(b, kind, &pool, shape)
            });
        }
    }
}

fn blocks_moved(
    b: &mut Bench<'_>,
    kind: &Kind,
    pool: &[[u8; 16]],
    shape: &Shape,
) -> Result<(), Abort> {
    let format = kind.format;
    let block = kind.block;
    let last = ReadAt::new(0, shape.slices - 1);

    // The first is loaded by the host: each level whole, its rows two blocks longer than its own, and
    // then the second block of the first row alone.
    let levels: Vec<_> = (shape.each().into_iter().enumerate())
        .map(|(n, at)| {
            let size = shape.level_size(at.level);
            (at, size, kind.level(pool, 10 + n as u32, size, 2))
        })
        .collect();
    let (_, alone) = kind.level(pool, 30, block, 0);
    let mut uploads: Vec<Upload<'_>> = levels
        .iter()
        .map(|(at, size, (row_pitch, bytes))| Upload {
            level: at.level,
            slice: at.slice,
            rows: kind.across_and_down(*size)[1],
            ..Upload::level_0(*size, *row_pitch, 0, bytes)
        })
        .collect();
    uploads.push(Upload {
        slice: last.slice,
        origin: [block[0], 0, 0],
        ..Upload::level_0(block, BLOCK, 1, &alone)
    });
    let first = b.texture(&shape.request(format).loaded(&uploads))?;
    for at in shape.each() {
        let size = shape.level_size(at.level);
        let [across, down] = kind.across_and_down(size);
        let pitch = across * BLOCK;
        let mut bytes = b.host_slice((first, at), size, pitch)?;
        bytes.truncate((pitch * down) as usize);
        let name = format!("first-level-{}-slice-{}", at.level, at.slice);
        b.shows(&name, bytes, Element::U8, BLOCK);
    }
    let views = shape.views(b, (first, format), format)?;
    shape.shows(b, DRAWN[0], &views, format)?;

    // The second comes from a buffer, each level whole, its rows a block longer than its own, and then
    // all but the first row and column of blocks of the last slice again. Its views are older than what
    // it holds.
    let second = b.texture(&shape.request(format).private())?;
    let views = shape.views(b, (second, format), format)?;
    let mut steps = Vec::new();
    for (n, at) in shape.each().into_iter().enumerate() {
        let size = shape.level_size(at.level);
        let (row_pitch, bytes) = kind.level(pool, 40 + n as u32, size, 1);
        steps.push(BlitStep::In {
            from: BufferRows {
                buffer: b.buffer(&bytes)?,
                offset: 0,
                row_pitch,
            },
            size,
            into: second,
            into_place: TexelPlace::first(at),
            plane: Plane::Whole,
        });
    }
    let inner = [0, 1].map(|axis| shape.size[axis] - block[axis]);
    let (row_pitch, bytes) = kind.level(pool, 60, inner, 0);
    steps.push(BlitStep::In {
        from: BufferRows {
            buffer: b.buffer(&bytes)?,
            offset: 0,
            row_pitch,
        },
        size: inner,
        into: second,
        into_place: TexelPlace {
            at: last,
            origin: block,
        },
        plane: Plane::Whole,
    });
    b.render(&[RenderWork::Blit(BlitPass::new(steps))])?;
    shape.shows_blocks(b, "second", second, kind)?;
    shape.shows(b, DRAWN[1], &views, format)?;

    // The third is the first copied whole, a block of the second over one of its own, and a block from
    // a buffer through a view of the sibling format.
    let third = b.texture(&shape.request(format).private())?;
    let views = shape.views(b, (third, format), format)?;
    let siblings = shape.views(b, (third, format), kind.sibling)?;
    let mut steps: Vec<BlitStep> = shape
        .each()
        .into_iter()
        .map(|at| BlitStep::Across {
            from: first,
            from_place: TexelPlace::first(at),
            size: shape.level_size(at.level),
            into: third,
            into_place: TexelPlace::first(at),
        })
        .collect();
    steps.push(BlitStep::Across {
        from: second,
        from_place: TexelPlace {
            at: last,
            origin: [block[0], 0],
        },
        size: block,
        into: third,
        into_place: TexelPlace {
            at: ReadAt::BASE,
            origin: [0, block[1]],
        },
    });
    let (row_pitch, bytes) = kind.level(pool, 70, block, 0);
    steps.push(BlitStep::In {
        from: BufferRows {
            buffer: b.buffer(&bytes)?,
            offset: 0,
            row_pitch,
        },
        size: block,
        into: siblings[0],
        into_place: TexelPlace {
            at: ReadAt::BASE,
            origin: block,
        },
        plane: Plane::Whole,
    });
    b.render(&[RenderWork::Blit(BlitPass::new(steps))])?;
    shape.shows_blocks(b, "third", third, kind)?;
    shape.shows(b, DRAWN[2], &views, format)?;
    shape.shows(b, DRAWN[3], &siblings, kind.sibling)
}

// ---- Levels streamed in ------------------------------------------------------------------------------

const STREAMED_LEVELS: u32 = 5;

fn streamed_bounds() -> Vec<Allowance> {
    let sites: Vec<String> = (0..STREAMED_LEVELS)
        .map(|frame| format!("frame-{frame}"))
        .collect();
    KINDS
        .iter()
        .flat_map(|kind| within(kind.name, &sites, STEP))
        .collect()
}

fn streamed(b: &mut Bench<'_>) {
    const SIDE: u32 = 64;
    for (kind, viewed) in KINDS.iter().zip([false, true, true]) {
        b.row(kind.name, |b| {
            let format = kind.format;
            let codes = shown_as(format);
            let pool = pool(format);
            let draws = draws_into(b, codes)?;
            let request = TextureRequest::read_2d(format.as_raw(), SIDE, SIDE);
            let picture = b.texture(&request.levels(STREAMED_LEVELS).private())?;
            let screen = b.target(&TargetSpec::read(codes, SCREEN))?;
            let mut frames = Frames::default();
            for frame in 0..STREAMED_LEVELS {
                let level = STREAMED_LEVELS - 1 - frame;
                let one = of_levels(b, picture, format, [level, 1])?;
                let size = [SIDE >> level; 2];
                let (row_pitch, bytes) = kind.level(&pool, 80 + level, size, 0);
                let shown = match viewed {
                    true => of_levels(b, picture, format, [level, STREAMED_LEVELS - level])?,
                    false => picture,
                };
                let sampler = nearest(b, if viewed { 0 } else { level })?;
                let list = pieces(frame, 16, [SIDE, 4], |_| 0);
                let steps = drawing(b, draws, &list, read_through(shown, sampler))?;
                let work = vec![
                    upload(b, one, size, row_pitch, &bytes)?,
                    pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                    frames.copy(b, format!("frame-{frame}"), screen)?,
                ];
                frames.push(work);
            }
            frames.run_as_encoded(b)
        });
    }
}

// ---- Written and drawn by turns -----------------------------------------------------------------------

/// The draws of a row of [`by_turns`].
const TURNS: [&str; 3] = [
    "written-whole",
    "written-over-in-part",
    "copied-over-in-part",
];

fn by_turns_bounds() -> Vec<Allowance> {
    let sites = TURNS.map(str::to_owned);
    KINDS
        .iter()
        .flat_map(|kind| {
            [
                within(kind.name, &sites, STEP),
                within(kind.name, &["read".to_owned()], HALF_STEP),
            ]
        })
        .flatten()
        .collect()
}

fn by_turns(b: &mut Bench<'_>) {
    for kind in &KINDS {
        b.row(kind.name, |b| {
            let format = kind.format;
            let codes = shown_as(format);
            let pool = pool(format);
            let [width, height] = SCREEN;
            let request = TextureRequest::read_2d(format.as_raw(), width, height).private();
            let picture = b.texture(&request)?;
            let other = b.texture(&request)?;
            let draws = draws_into(b, codes)?;
            let sampler = nearest(b, 0)?;
            let (row_pitch, whole) = kind.level(&pool, 90, SCREEN, 0);
            let (_, others) = kind.level(&pool, 91, SCREEN, 0);
            // Two blocks by two, over texels the kernel reads.
            let part = kind.block.map(|side| 2 * side);
            let (part_pitch, over) = kind.level(&pool, 92, part, 0);
            let writes = [
                vec![
                    upload(b, other, SCREEN, row_pitch, &others)?,
                    upload(b, picture, SCREEN, row_pitch, &whole)?,
                ],
                vec![RenderWork::WriteTextureAt {
                    from: b.buffer(&over)?,
                    offset: 0,
                    row_pitch: part_pitch,
                    size: part,
                    texture: picture,
                    origin: kind.block,
                }],
                vec![RenderWork::CopyTexture {
                    from: other,
                    from_origin: part,
                    size: part,
                    into: picture,
                    into_origin: [part[0], 0],
                }],
            ];
            let mut work = Vec::new();
            let mut screens = Vec::new();
            for written in writes {
                let screen = b.target(&TargetSpec::read(codes, SCREEN))?;
                let all = whole_piece([0, 0], SCREEN);
                let steps = drawing(b, draws, &all, read_through(picture, sampler))?;
                work.extend(written);
                work.push(pass(
                    vec![PassColor::cleared(screen, [0.0; 4])],
                    None,
                    steps,
                ));
                screens.push(screen);
            }
            let read = b.zeroed(READ_LENGTH)?;
            work.push(reads(b, picture, read)?);
            b.render(&work)?;
            for (name, screen) in TURNS.into_iter().zip(screens) {
                b.shows_texels(name, screen, SCREEN, Element::U8, 4)?;
            }
            let read = b.read(read, READ_LENGTH)?;
            b.shows("read", read, Element::F32, 4 * READ_SIDE);
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each kind's footprint is its format's and its sibling's, one of them sRGB.
    #[test]
    fn the_kinds_name_one_footprint_each() {
        for kind in &KINDS {
            let of = |format| AstcDecode::of(format).expect("an ASTC format");
            let [held, sibling] = [of(kind.format), of(kind.sibling)];
            assert_eq!(held.block_extent(), kind.block, "{}", kind.name);
            assert_eq!(sibling.block_extent(), kind.block, "{}", kind.name);
            assert_ne!(held.srgb, sibling.srgb, "{}", kind.name);
            assert!(!held.hdr && !sibling.hdr, "{}", kind.name);
        }
    }

    /// A level of each shape ends inside a block of each kind, and the first level holds the two
    /// blocks by two the moves name.
    #[test]
    fn the_shapes_end_inside_a_block() {
        for kind in &KINDS {
            for shape in &SHAPES {
                let ragged = (0..shape.levels).any(|level| {
                    let size = shape.level_size(level);
                    (0..2).any(|axis| !size[axis].is_multiple_of(kind.block[axis]))
                });
                assert!(ragged, "{} {}", kind.name, shape.name);
                for axis in 0..2 {
                    let two = 2 * kind.block[axis];
                    assert!(shape.size[axis] >= two, "{} {}", kind.name, shape.name);
                }
            }
        }
    }
}

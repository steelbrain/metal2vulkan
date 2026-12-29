//! `generateMipmapsForTexture:` over textures that passes draw, in turn with the passes that draw
//! them and the draws that read their levels. [`super::blit_encoder_commands`] holds what the filter
//! makes of a texture the host wrote.
//!
//! - `mipmaps-of-drawn-formats`: a level 0 drawn, its levels made, read level by level by a draw, a
//!   part of level 0 drawn over, and the levels made again, in one command buffer, for eleven formats.
//! - `mipmaps-of-drawn-words`: the same of formats few devices render, which are drawn there as the
//!   words of their texels; and of an `RGB9E5Float` whose means lie between two of its words, of which
//!   Metal stores the lower.
//! - `mipmaps-of-drawn-sizes`: levels of sides that are no power of two, of one texel and of a line.
//! - `mipmaps-of-a-drawn-line`: levels of seven texels in a row.
//! - `mipmaps-of-drawn-slices`: an array's slices, a cube's faces and a 3D texture's planes, each
//!   drawn by a pass of its own.
//! - `mipmaps-of-drawn-word-slices`: the same of `RGB9E5Float`, whose texels few devices render but as
//!   words, at values it holds whole on each level.
//! - `mipmaps-of-read-words`: the levels of textures of all those formats that no pass draws and the
//!   host writes, in each texture type, and through a view of one slice.
//! - `passes-over-read-words`: textures of those formats of one level, made without `RenderTarget`
//!   usage, which one pass clears and another loads and draws a part of all the same, and a draw
//!   reads. Plain Metal renders into a texture of any usage; its validation layer calls the
//!   attachment without the usage an error, so the recorded answer is the plain runs'.
//!
//! In the formats' case every mean of four texels is a code of its format, or the linear mean of an
//! sRGB format lies clear of half-way between two; in the slices' case a half holds it. In the
//! sizes' case the linear filter's place between texels is a third, a quarter or another part of
//! one, which a device rounds as it does a sampler's: every exact answer is a code, and no such
//! rounding moves it by half of one. In the case of the words that are read, every level's mean of
//! four texels, or of eight, is a code of the format, or lies clear of half-way as above.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle over textures of 17 by 16 texels at most, whose fragment
//! function reads one element a pixel of a buffer as long as the target.

use super::pass_company::{at_once, boxes, Drawn, FIXTURE};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    AttachmentPlace, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, SamplerMipFilter, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("mipmaps-of-drawn-formats", formats)
            .announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("mipmaps-of-drawn-words", words).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::SharedExponentKept,
        ]),
        Scene::new("mipmaps-of-drawn-sizes", sizes),
        Scene::new("mipmaps-of-a-drawn-line", line),
        Scene::new("mipmaps-of-drawn-slices", |b| {
            slices(b, HALVES, (Element::F16, 4))
        }),
        Scene::new("mipmaps-of-drawn-word-slices", |b| {
            slices(b, PixelFormat::RGB9E5Float, (Element::U32, 1));
        })
        .announcing(&[Degradation::SharedExponentKept]),
        // Row: none, core Metal
        Scene::new("mipmaps-of-read-words", read_words).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::SharedExponentKept,
        ]),
        // Row: none, core Metal
        Scene::new("passes-over-read-words", passes_over_read_words).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::SharedExponentKept,
        ]),
    ]
}

/// What a texel of a level 0 is made from: 0 to 3.
fn step(x: u32, y: u32, turn: u32) -> u32 {
    (x * 3 + y * 5 + x * y + turn) & 3
}

/// 1 for one of each four texels of an 8 x 8 square, 0 for the others, but for the fours that hold no
/// 1: one of them, or a row, by turns from square to square. The mean of the codes of each four
/// texels of each level then lies a third of a code or more from half-way between two codes, whichever
/// of the squares' rows from 2 to 4 are of the next turn.
fn dots(x: u32, y: u32, turn: u32) -> u32 {
    let (four_x, four_y) = (x / 2, y / 2);
    let none = match (x / 8 + turn) % 2 {
        0 => four_y == 2 && four_x % 4 == 0,
        _ => four_y == 1,
    };
    u32::from(!none && x % 2 == 0 && y % 2 == 0)
}

/// The pass that draws `size` texels, `texel` of each, into `place` of `texture`, over what lies there
/// where `over` says so and then in the rows from 2 to 4 alone.
fn drawn(
    b: &mut Bench<'_>,
    pipeline: Handle,
    (texture, place): (Handle, AttachmentPlace),
    size: [u32; 2],
    over: bool,
    texel: impl Fn(u32, u32) -> [f32; 4],
) -> Result<RenderWork, Abort> {
    let texels: Vec<f32> = (0..size[0] * size[1])
        .flat_map(|at| texel(at % size[0], at / size[0]))
        .collect();
    let (at, color) = match over {
        true => ([0, 2, size[0], 2], PassColor::loaded(texture)),
        false => (
            [0, 0, size[0], size[1]],
            PassColor::cleared(texture, [0.0; 4]),
        ),
    };
    let held = boxes(b, size, &[Drawn::new(at, 0.0, 0)])?;
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::fragment_buffer(b.floats(&texels)?, 0),
        RenderStep::fragment_buffer(b.words(&[size[0]])?, 1),
    ];
    steps.extend(at_once(held, 1));
    let pass = RenderPass::clearing(vec![color.placed(place)]).drawing(steps);
    Ok(RenderWork::Pass(pass))
}

/// The pipeline that draws a level 0 of `format`.
fn drawing(b: &mut Bench<'_>, format: PixelFormat) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(format))];
    b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("pc_boxes", "pc_texels", &colors),
    )
}

/// How a format's texel is made from [`step`]'s four values, and read back.
#[derive(Clone, Copy)]
enum Texel {
    /// 64 codes of 255 a step.
    Codes,
    /// 256 codes of 1,023 a step.
    Tens,
    /// 16 a step.
    Whole,
    /// 256 and one a step: a mean of four is a whole number and some quarters, and an `RGB9E5Float`
    /// holds whole numbers alone from 256 to 511.
    Quarters,
    /// A quarter of a channel's codes a step, for channels of these bits. The levels past the second
    /// lie between two codes.
    Fields([u32; 3]),
    /// 0 or 1: an sRGB format's texel ([`dots`]).
    Linear,
}

impl Texel {
    /// The value of channel `lane` made from `step`.
    fn value(self, step: u32, lane: u32) -> f32 {
        let of = step as f32;
        match self {
            Self::Codes => 64.0 * of / 255.0,
            Self::Tens => 256.0 * of / 1023.0,
            Self::Whole => 16.0 * of,
            Self::Quarters => 256.0 + of,
            Self::Fields(bits) => {
                let codes = 1u32 << bits[lane as usize];
                of * (codes / 4) as f32 / (codes - 1) as f32
            }
            Self::Linear => of,
        }
    }

    /// The texel at `x` and `y` of the turn `turn`: opaque.
    fn at(self, x: u32, y: u32, turn: u32) -> [f32; 4] {
        let value = |lane: u32| {
            let step = match self {
                Self::Linear => dots(x, y, turn + lane),
                _ => step(x, y, turn + lane),
            };
            self.value(step, lane)
        };
        [value(0), value(1), value(2), 1.0]
    }
}

fn formats(b: &mut Bench<'_>) {
    use {Element as E, PixelFormat as P, Texel as T};
    for (name, format, texel, element, lanes) in [
        ("r8unorm", P::R8Unorm, T::Codes, E::U8, 1),
        ("rg8unorm", P::RG8Unorm, T::Codes, E::U8, 2),
        ("rgba8unorm", P::RGBA8Unorm, T::Codes, E::U8, 4),
        ("bgra8unorm", P::BGRA8Unorm, T::Codes, E::U8, 4),
        ("bgra8unorm-srgb", P::BGRA8UnormSRGB, T::Linear, E::U8, 4),
        ("rgb10a2unorm", P::RGB10A2Unorm, T::Tens, E::U32, 1),
        ("rg11b10float", P::RG11B10Float, T::Whole, E::U32, 1),
        ("r16float", P::R16Float, T::Whole, E::F16, 1),
        ("rgba16float", P::RGBA16Float, T::Whole, E::F16, 4),
        ("r32float", P::R32Float, T::Whole, E::F32, 1),
        ("rgba32float", P::RGBA32Float, T::Whole, E::F32, 4),
    ] {
        chain(b, name, (format, texel), (element, lanes), 4);
    }
}

fn words(b: &mut Bench<'_>) {
    use {Element as E, PixelFormat as P, Texel as T};
    let nines = P::RGB9E5Float;
    chain(b, "rgb9e5float", (nines, T::Whole), (E::U32, 1), 4);
    chain(
        b,
        "rgb9e5float-between",
        (nines, T::Quarters),
        (E::U32, 1),
        4,
    );
    for (name, format, bits) in [
        ("b5g6r5unorm", P::B5G6R5Unorm, [5, 6, 5]),
        ("a1bgr5unorm", P::A1BGR5Unorm, [5; 3]),
        ("bgr5a1unorm", P::BGR5A1Unorm, [5; 3]),
        ("abgr4unorm", P::ABGR4Unorm, [4; 3]),
    ] {
        chain(b, name, (format, T::Fields(bits)), (E::U16, 1), 2);
    }
}

/// The row `name`: a level 0 of `format`, a `texel` each, drawn, its `levels` levels made and read, a
/// part of level 0 drawn over, and the levels made and read again.
fn chain(
    b: &mut Bench<'_>,
    name: &str,
    (format, texel): (PixelFormat, Texel),
    (element, lanes): (Element, u32),
    levels: u32,
) {
    const SIZE: [u32; 2] = [16, 8];
    b.row(name, |b| {
        let spec = TargetSpec::read(format, SIZE).shaped(TargetShape::chain(levels));
        let texture = b.target(&spec)?;
        let shown = [16, levels];
        let shows = [
            b.target(&TargetSpec::read(format, shown))?,
            b.target(&TargetSpec::read(format, shown))?,
        ];
        let draws = drawing(b, format)?;
        let reads = Reads::new(b, format, shown)?;
        let mut work = Vec::new();
        for (turn, show) in (0u32..).zip(shows) {
            work.push(drawn(
                b,
                draws,
                (texture, AttachmentPlace::BASE),
                SIZE,
                turn > 0,
                |x, y| texel.at(x, y, turn),
            )?);
            work.push(RenderWork::GenerateMipmaps(texture));
            work.push(reads.pass(texture, show));
        }
        b.render(&work)?;
        for (name, show) in ["read-first", "read-again"].into_iter().zip(shows) {
            b.shows_texels(name, show, shown, element, lanes)?;
        }
        for level in 0..levels {
            shows_level(
                b,
                texture,
                SIZE,
                ReadAt::new(level, 0),
                (element, lanes),
                "",
            )?;
        }
        Ok(())
    });
}

/// The draw that samples a middle row of each level of a texture into a row of a target.
struct Reads {
    pipeline: Handle,
    sampler: Handle,
    boxes: Handle,
}

impl Reads {
    /// Into targets of `format` and `shown` texels.
    fn new(b: &mut Bench<'_>, format: PixelFormat, shown: [u32; 2]) -> Result<Self, Abort> {
        let colors = [Some(ColorState::new(format))];
        let spec = RenderPipelineSpec::new("pc_boxes", "pc_levels", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let mut sampler = SamplerSpec::new();
        sampler.mip_filter = SamplerMipFilter::Nearest;
        Ok(Self {
            pipeline,
            sampler: b.sampler(&sampler)?,
            boxes: boxes(b, shown, &[Drawn::whole(shown, 0)])?,
        })
    }

    /// The pass that reads `texture` into `show`.
    fn pass(&self, texture: Handle, show: Handle) -> RenderWork {
        let sampler = self.sampler;
        let mut steps = vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::FragmentTexture { texture, index: 0 },
            RenderStep::FragmentSampler { sampler, index: 0 },
        ];
        steps.extend(at_once(self.boxes, 1));
        let colors = vec![PassColor::cleared(show, [0.0; 4])];
        RenderWork::Pass(RenderPass::clearing(colors).drawing(steps))
    }
}

/// Emit the level, slice or plane `at` of `texture`, whose level 0 is of `size`.
fn shows_level(
    b: &mut Bench<'_>,
    texture: Handle,
    size: [u32; 2],
    at: ReadAt,
    (element, lanes): (Element, u32),
    of: &str,
) -> Result<(), Abort> {
    let size = size.map(|side| (side >> at.level).max(1));
    let bytes = b.texels_at(texture, (at, Plane::Whole), size, element, lanes)?;
    let name = format!("{of}level-{}", at.level);
    b.shows(&name, bytes, element, size[0] * lanes);
    Ok(())
}

/// The format of the slices, but for the words'.
const HALVES: PixelFormat = PixelFormat::RGBA16Float;

/// A texel of the slices of place `of`.
fn halves(x: u32, y: u32, of: u32) -> [f32; 4] {
    [64 * step(x, y, of), 16 * (x + 8 * of), 16 * y, 64].map(|value| value as f32)
}

/// The format of the sizes.
const TENS: PixelFormat = PixelFormat::RGB10A2Unorm;

fn line(b: &mut Bench<'_>) {
    size(b, "7-by-1", [7, 1], 3);
}

fn sizes(b: &mut Bench<'_>) {
    for (name, of, levels) in [
        ("5-by-7", [5, 7], 3),
        ("1-by-9", [1, 9], 4),
        ("3-by-3", [3, 3], 2),
        ("17-by-6", [17, 6], 5),
        ("12-by-10", [12, 10], 4),
    ] {
        size(b, name, of, levels);
    }
}

/// The row `name`: a level 0 of `size` texels drawn and its `levels` levels made.
fn size(b: &mut Bench<'_>, name: &str, size: [u32; 2], levels: u32) {
    b.row(name, |b| {
        let spec = TargetSpec::read(TENS, size).shaped(TargetShape::chain(levels));
        let texture = b.target(&spec)?;
        let draws = drawing(b, TENS)?;
        let pass = drawn(
            b,
            draws,
            (texture, AttachmentPlace::BASE),
            size,
            false,
            |x, y| {
                let part = 96 * ((x / 2 + y / 2) % 2);
                [48 * x, 48 * y, part, 1023].map(|code| code as f32 / 1023.0)
            },
        )?;
        b.render(&[pass, RenderWork::GenerateMipmaps(texture)])?;
        for level in 0..levels {
            let at = ReadAt::new(level, 0);
            shows_level(b, texture, size, at, (Element::U32, 1), "")?;
        }
        Ok(())
    });
}

fn slices(b: &mut Bench<'_>, format: PixelFormat, texels: (Element, u32)) {
    const SIZE: [u32; 2] = [8, 8];
    const LEVELS: u32 = 3;
    for (name, texture_type, slices, planes) in [
        ("array", TextureType::Type2DArray, 3, 1),
        ("cube", TextureType::Cube, 6, 1),
        ("volume", TextureType::Type3D, 1, 4),
    ] {
        b.row(name, |b| {
            let shape = TargetShape {
                texture_type,
                levels: LEVELS,
                array_length: match texture_type {
                    TextureType::Cube => 1,
                    _ => slices,
                },
                depth: planes,
            };
            let texture = b.target(&TargetSpec::read(format, SIZE).shaped(shape))?;
            let draws = drawing(b, format)?;
            let mut work = Vec::new();
            for at in 0..slices * planes {
                let place = match planes {
                    1 => AttachmentPlace::slice(at),
                    _ => AttachmentPlace::plane(at),
                };
                let texel = |x, y| halves(x, y, at);
                work.push(drawn(b, draws, (texture, place), SIZE, false, texel)?);
            }
            work.push(RenderWork::GenerateMipmaps(texture));
            b.render(&work)?;
            for level in 0..LEVELS {
                for at in 0..slices * (planes >> level).max(1) {
                    let place = ReadAt {
                        level,
                        slice: if planes == 1 { at } else { 0 },
                        depth_plane: if planes == 1 { 0 } else { at },
                    };
                    let of = format!("place-{at}-");
                    shows_level(b, texture, SIZE, place, texels, &of)?;
                }
            }
            Ok(())
        });
    }
}

/// The sides of level 0 of the textures that are made to be read alone.
const READ_SIZE: [u32; 2] = [8, 8];

/// How the host packs a texel of a format of [`read_words`] from a code of 1 to 14 a channel.
#[derive(Clone, Copy)]
enum Packs {
    /// 16 a code, as an `RGB9E5Float` of the exponent Metal stores: the whole mantissa of the
    /// greatest channel.
    Shared,
    /// Each channel's first bit in a 16-bit texel. The bits named are ones: an alpha of one bit.
    Fields([Option<u32>; 4], u16),
    /// Bytes of an sRGB format, each 0 or 255 ([`dots`]) and not of the codes.
    Encoded(u32),
}

impl Packs {
    /// The bytes of a texel at `x` and `y` of slice or plane `at`.
    fn texel(self, [x, y, at]: [u32; 3], planes: u32) -> Vec<u8> {
        let code = |channel: u32| read_code([x, y, at], planes, channel);
        match self {
            Self::Shared => {
                let values = [0, 1, 2].map(|channel| 16 * code(channel));
                let greatest = values.into_iter().max().unwrap_or(0);
                // The nine bits of a mantissa hold a value from 128 to 255 with one bit of fraction.
                let fraction = greatest.leading_zeros() - 23;
                let word = (0..)
                    .zip(values)
                    .fold((24 - fraction) << 27, |word, (at, value)| {
                        word | (value << fraction) << (9 * at)
                    });
                word.to_le_bytes().to_vec()
            }
            Self::Fields(firsts, ones) => (0..)
                .zip(firsts)
                .filter_map(|(channel, first)| Some((code(channel) as u16) << first?))
                .fold(ones, |word, field| word | field)
                .to_le_bytes()
                .to_vec(),
            Self::Encoded(channels) => (0..channels)
                .map(|channel| 255 * dots(x, y, at + channel) as u8)
                .collect(),
        }
    }

    /// The levels of a texture of `planes`: a second mean of eight sRGB texels may lie near
    /// half-way between two codes.
    fn levels(self, planes: u32) -> u32 {
        match self {
            Self::Encoded(_) if planes > 1 => 2,
            _ => 3,
        }
    }
}

/// A channel's code at a texel of slice or plane `at`: a code of the four by four texels it lies in,
/// and one more or less by its place in them, in its two by two and, of a volume, in the planes. Each
/// of those adds up to nothing over the texels a mean takes, so every level's mean is a code.
fn read_code([x, y, at]: [u32; 3], planes: u32, channel: u32) -> u32 {
    let slice = if planes > 1 { 0 } else { at };
    let base = 5 + ((x / 4) * 2 + (y / 4) * 3 + slice + channel) % 6;
    let odd = |bits: u32| if bits % 2 == 0 { 1 } else { -1i32 };
    let mut code = base as i32 + odd(x + y) + odd(x / 2 + y / 2 + channel);
    if planes > 1 {
        code += odd(at) + odd(at / 2);
    }
    code as u32
}

fn read_words(b: &mut Bench<'_>) {
    use {Element as E, PixelFormat as P};
    let fields = |firsts: [u32; 3], ones| {
        let [r, g, b] = firsts.map(Some);
        Packs::Fields([r, g, b, None], ones)
    };
    for (name, format, packs, texels) in [
        ("rgb9e5float", P::RGB9E5Float, Packs::Shared, (E::U32, 1)),
        (
            "b5g6r5unorm",
            P::B5G6R5Unorm,
            fields([11, 5, 0], 0),
            (E::U16, 1),
        ),
        (
            "a1bgr5unorm",
            P::A1BGR5Unorm,
            fields([11, 6, 1], 1),
            (E::U16, 1),
        ),
        (
            "bgr5a1unorm",
            P::BGR5A1Unorm,
            fields([10, 5, 0], 1 << 15),
            (E::U16, 1),
        ),
        (
            "abgr4unorm",
            P::ABGR4Unorm,
            Packs::Fields([12, 8, 4, 0].map(Some), 0),
            (E::U16, 1),
        ),
        (
            "r8unorm-srgb",
            P::R8UnormSRGB,
            Packs::Encoded(1),
            (E::U8, 1),
        ),
        (
            "rg8unorm-srgb",
            P::RG8UnormSRGB,
            Packs::Encoded(2),
            (E::U8, 2),
        ),
    ] {
        b.row(name, |b| {
            for (of, texture_type, slices, planes) in [
                ("2d", TextureType::Type2D, 1, 1),
                ("array", TextureType::Type2DArray, 2, 1),
                ("cube", TextureType::Cube, 6, 1),
                ("volume", TextureType::Type3D, 1, 4),
            ] {
                let shape = (texture_type, slices, planes);
                read_word(b, of, (format, packs), texels, shape, false)?;
            }
            let shape = (TextureType::Type2DArray, 2, 1);
            read_word(b, "view", (format, packs), texels, shape, true)
        });
    }
}

/// A texture of `format` that shaders read and no pass draws, of 8 by 8 texels the host writes, its
/// levels made, or where it is `viewed` those of its second slice through a view of that slice alone,
/// and read by copies and, of one slice, by a draw: shown at names that start with `of`.
fn read_word(
    b: &mut Bench<'_>,
    of: &str,
    (format, packs): (PixelFormat, Packs),
    (element, lanes): (Element, u32),
    (texture_type, slices, planes): (TextureType, u32, u32),
    viewed: bool,
) -> Result<(), Abort> {
    const SIZE: [u32; 2] = READ_SIZE;
    let levels = packs.levels(planes);
    let bytes = |slice: u32| -> Vec<u8> {
        (0..planes * SIZE[0] * SIZE[1])
            .flat_map(|at| {
                let plane = at / (SIZE[0] * SIZE[1]);
                packs.texel(
                    [at % SIZE[0], at / SIZE[0] % SIZE[1], slice + plane],
                    planes,
                )
            })
            .collect()
    };
    let texels: Vec<Vec<u8>> = (0..slices).map(bytes).collect();
    let row_pitch = SIZE[0] * lanes * element.size();
    let uploads: Vec<Upload<'_>> = (0..)
        .zip(&texels)
        .map(|(slice, bytes)| Upload {
            slice,
            size: [SIZE[0], SIZE[1], planes],
            image_pitch: if planes > 1 { row_pitch * SIZE[1] } else { 0 },
            ..Upload::level_0(SIZE, row_pitch, planes * SIZE[1], bytes)
        })
        .collect();
    let texture = b.texture(&TextureRequest {
        texture_type,
        size: [SIZE[0], SIZE[1], planes],
        levels,
        slices: if texture_type == TextureType::Type2DArray {
            slices
        } else {
            1
        },
        uploads: &uploads,
        ..TextureRequest::read_2d(format.as_raw(), SIZE[0], SIZE[1])
    })?;
    let through = match viewed {
        false => texture,
        true => {
            let parent = ParentShape::texture_2d(format, levels.into()).array(slices.into());
            let request = ViewRequest::whole(ViewCall::LevelsSlices, &parent, format);
            b.view(texture, &request.slices(TextureType::Type2D, 1, 1))?
        }
    };
    let mut work = vec![RenderWork::GenerateMipmaps(through)];
    let mut show = None;
    if viewed || texture_type == TextureType::Type2D {
        let shown = [16, levels];
        let into = b.target(&TargetSpec::read(format, shown))?;
        work.push(Reads::new(b, format, shown)?.pass(through, into));
        show = Some((into, shown));
    }
    b.render(&work)?;
    if let Some((show, shown)) = show {
        b.shows_texels(&format!("{of}-read"), show, shown, element, lanes)?;
    }
    for level in 0..levels {
        for at in u32::from(viewed)..slices * (planes >> level).max(1) {
            let place = ReadAt {
                level,
                slice: if planes == 1 { at } else { 0 },
                depth_plane: if planes == 1 { 0 } else { at },
            };
            let of = format!("{of}-place-{at}-");
            shows_level(b, texture, SIZE, place, (element, lanes), &of)?;
        }
    }
    Ok(())
}

/// The steps of the channels a pass clears to: each a value an `sRGB` format holds whole too.
const CLEARS: [u32; 3] = [1, 0, 1];

fn passes_over_read_words(b: &mut Bench<'_>) {
    use {Element as E, PixelFormat as P, Texel as T};
    for (name, format, texel, texels) in [
        ("rgb9e5float", P::RGB9E5Float, T::Whole, (E::U32, 1)),
        (
            "b5g6r5unorm",
            P::B5G6R5Unorm,
            T::Fields([5, 6, 5]),
            (E::U16, 1),
        ),
        (
            "a1bgr5unorm",
            P::A1BGR5Unorm,
            T::Fields([5; 3]),
            (E::U16, 1),
        ),
        (
            "bgr5a1unorm",
            P::BGR5A1Unorm,
            T::Fields([5; 3]),
            (E::U16, 1),
        ),
        ("abgr4unorm", P::ABGR4Unorm, T::Fields([4; 3]), (E::U16, 1)),
        ("r8unorm-srgb", P::R8UnormSRGB, T::Linear, (E::U8, 1)),
        ("rg8unorm-srgb", P::RG8UnormSRGB, T::Linear, (E::U8, 2)),
    ] {
        b.row(name, |b| {
            let draws = drawing(b, format)?;
            let read = TargetSpec::read(format, READ_SIZE).unrendered();
            let shape = |texture_type, array_length| TargetShape {
                texture_type,
                levels: 1,
                array_length,
                depth: 1,
            };
            for (of, spec, slices, slice) in [
                ("private", read, 1, 0),
                ("shared", read.shared(), 1, 0),
                (
                    "array",
                    read.shaped(shape(TextureType::Type2DArray, 2)),
                    2,
                    1,
                ),
                ("cube", read.shaped(shape(TextureType::Cube, 1)), 6, 4),
            ] {
                let texture = b.target(&spec)?;
                let mut work = Vec::new();
                for at in 0..slices {
                    let clear = [0, 1, 2].map(|lane| CLEARS[(at + lane) as usize % CLEARS.len()]);
                    let [red, green, blue] =
                        [0, 1, 2].map(|lane| f64::from(texel.value(clear[lane as usize], lane)));
                    let color = PassColor::cleared(texture, [red, green, blue, 1.0]);
                    work.push(RenderWork::Pass(RenderPass::clearing(vec![
                        color.placed(AttachmentPlace::slice(at))
                    ])));
                }
                let place = AttachmentPlace::slice(slice);
                let made = |x, y| texel.at(x, y, 0);
                work.push(drawn(b, draws, (texture, place), READ_SIZE, true, made)?);
                let mut show = None;
                if slices == 1 {
                    let shown = [16, 1];
                    let into = b.target(&TargetSpec::read(format, shown))?;
                    work.push(Reads::new(b, format, shown)?.pass(texture, into));
                    show = Some((into, shown));
                }
                b.render(&work)?;
                if let Some((show, shown)) = show {
                    let (element, lanes) = texels;
                    b.shows_texels(&format!("{of}-read"), show, shown, element, lanes)?;
                }
                for at in 0..slices {
                    let of = format!("{of}-place-{at}-");
                    shows_level(b, texture, READ_SIZE, ReadAt::new(0, at), texels, &of)?;
                }
            }
            Ok(())
        });
    }
}

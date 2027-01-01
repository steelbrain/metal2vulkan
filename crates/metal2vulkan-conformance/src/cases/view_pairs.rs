//! What is written through one view of a texture, read through another.
//!
//! `views-*-then-read-through-others`: a texture of 32 bits a texel under every view of its size in
//! thirteen formats (`FORMATS`). A row writes the same eight words through one format: a pass's
//! clear, a draw, a kernel, or a copy from a buffer. Every format then reads them back: a copy out
//! in the same command buffer, and a kernel's read, sample and two gathers of each texel. Four
//! cases of 13 by 13 pairs, 676 in all, each read four ways.
//!
//! `view-shapes-*-then-read-through-others`: an array of six slices and a cube, of two levels, each
//! under six views (`SHAPES`): the whole, one level, a run of slices, one slice, one slice of one
//! level, and a cube. A row fills the texture, then writes other words through one shape, in one of
//! three formats; every shape then reads what it covers, in another of the three, the same four
//! ways but one gather. Four cases of 2 by 6 by 6 pairs, 288 in all.
//!
//! The words are chosen (`suits`) so that each format holds them exactly: no component is a NaN,
//! an infinity or a denormal, none is the second code of -1, and a normalized component read is
//! stored as its code. So a value is written as the format's own reading of the word, and every
//! answer is that word's.
//!
//! # Why this family is safe
//!
//! Textures of at most 4 by 4 texels, one thread a texel and one draw a level, each inside its
//! view.

use crate::case::{Abort, Handle};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::render::{
    AttachmentPlace, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("views-cleared-then-read-through-others", |b| {
            formats(b, Way::Clear)
        }),
        Scene::new("views-drawn-then-read-through-others", |b| {
            formats(b, Way::Draw)
        })
        .announcing(&[Degradation::SnormMinimumKept])
        .costing(45),
        Scene::new("views-written-then-read-through-others", |b| {
            formats(b, Way::Kernel)
        })
        .costing(45),
        Scene::new("views-copied-into-then-read-through-others", |b| {
            formats(b, Way::Copy)
        }),
        Scene::new("view-shapes-cleared-then-read-through-others", |b| {
            shapes(b, Way::Clear)
        }),
        Scene::new("view-shapes-drawn-then-read-through-others", |b| {
            shapes(b, Way::Draw)
        }),
        Scene::new("view-shapes-written-then-read-through-others", |b| {
            shapes(b, Way::Kernel)
        }),
        Scene::new("view-shapes-copied-into-then-read-through-others", |b| {
            shapes(b, Way::Copy)
        }),
    ]
}

const FIXTURE: &str = "shader_programs/view_pairs";

/// How a view is written.
#[derive(Clone, Copy)]
enum Way {
    Clear,
    Draw,
    Kernel,
    Copy,
}

// ---- Words and what each format reads of them ---------------------------------------------------

/// The formats of 32 bits a texel, by the name a row has.
const FORMATS: [(&str, PixelFormat); 13] = [
    ("bgra8unorm", PixelFormat::BGRA8Unorm),
    ("bgra8unorm-srgb", PixelFormat::BGRA8UnormSRGB),
    ("rgba8unorm", PixelFormat::RGBA8Unorm),
    ("rgba8unorm-srgb", PixelFormat::RGBA8UnormSRGB),
    ("rgba8snorm", PixelFormat::RGBA8Snorm),
    ("rgba8uint", PixelFormat::RGBA8Uint),
    ("r32uint", PixelFormat::R32Uint),
    ("r32float", PixelFormat::R32Float),
    ("rg16uint", PixelFormat::RG16Uint),
    ("rg16unorm", PixelFormat::RG16Unorm),
    ("rg16float", PixelFormat::RG16Float),
    ("rgb10a2unorm", PixelFormat::RGB10A2Unorm),
    ("rg11b10float", PixelFormat::RG11B10Float),
];

/// What a kernel's read of `format` is scaled by and rounded, so that the codes a texel holds are
/// stored and not what a device's division makes of them: a normalized format's largest code, -1
/// for an sRGB one, whose codes the kernel works out, and 0 for one stored as it is read.
fn scale(format: PixelFormat) -> f32 {
    match format {
        PixelFormat::BGRA8UnormSRGB | PixelFormat::RGBA8UnormSRGB => -1.0,
        PixelFormat::BGRA8Unorm | PixelFormat::RGBA8Unorm => 255.0,
        PixelFormat::RGBA8Snorm => 127.0,
        PixelFormat::RG16Unorm => 65_535.0,
        PixelFormat::RGB10A2Unorm => 1023.0,
        _ => 0.0,
    }
}

fn integers(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::RGBA8Uint | PixelFormat::R32Uint | PixelFormat::RG16Uint
    )
}

/// The value of a small float's exponent and mantissa bits, `mantissa` of them, over a bias of 15:
/// a normal number.
fn small(bits: u32, mantissa: u32) -> f32 {
    let exponent = bits >> mantissa;
    let held = bits & ((1 << mantissa) - 1);
    f32::from_bits((exponent + 112) << 23 | held << (23 - mantissa))
}

fn half(bits: u32) -> f32 {
    let magnitude = small(bits & 0x7fff, 10);
    match bits >> 15 {
        0 => magnitude,
        _ => -magnitude,
    }
}

/// The linear value of the sRGB code `code`.
fn decoded(code: u32) -> f32 {
    let value = f64::from(code) / 255.0;
    let linear = match value <= 0.04045 {
        true => value / 12.92,
        false => ((value + 0.055) / 1.055).powf(2.4),
    };
    linear as f32
}

/// The components `format` reads of `word`, an integer format's as the bits of each.
fn read_as(format: PixelFormat, word: u32) -> [u32; 4] {
    let byte = |at: u32| word >> (8 * at) & 0xff;
    let low = word & 0xffff;
    let high = word >> 16;
    let unorm = |code: u32, most: u32| code as f32 / most as f32;
    let floats = match format {
        PixelFormat::RGBA8Uint => return [byte(0), byte(1), byte(2), byte(3)],
        PixelFormat::R32Uint => return [word, 0, 0, 1],
        PixelFormat::RG16Uint => return [low, high, 0, 1],
        PixelFormat::BGRA8Unorm => [2, 1, 0, 3].map(|at| unorm(byte(at), 255)),
        PixelFormat::RGBA8Unorm => [0, 1, 2, 3].map(|at| unorm(byte(at), 255)),
        PixelFormat::BGRA8UnormSRGB => {
            let [r, g, b] = [2, 1, 0].map(|at| decoded(byte(at)));
            [r, g, b, unorm(byte(3), 255)]
        }
        PixelFormat::RGBA8UnormSRGB => {
            let [r, g, b] = [0, 1, 2].map(|at| decoded(byte(at)));
            [r, g, b, unorm(byte(3), 255)]
        }
        PixelFormat::RGBA8Snorm => [0, 1, 2, 3].map(|at| f32::from(byte(at) as u8 as i8) / 127.0),
        PixelFormat::R32Float => [f32::from_bits(word), 0.0, 0.0, 1.0],
        PixelFormat::RG16Unorm => [unorm(low, 65_535), unorm(high, 65_535), 0.0, 1.0],
        PixelFormat::RG16Float => [half(low), half(high), 0.0, 1.0],
        PixelFormat::RGB10A2Unorm => [
            unorm(word & 0x3ff, 1023),
            unorm(word >> 10 & 0x3ff, 1023),
            unorm(word >> 20 & 0x3ff, 1023),
            unorm(word >> 30, 3),
        ],
        _ => [
            small(word & 0x7ff, 6),
            small(word >> 11 & 0x7ff, 6),
            small(word >> 22, 5),
            1.0,
        ],
    };
    floats.map(f32::to_bits)
}

/// Whether every format of [`FORMATS`] holds `word` exactly and reads it as numbers a device cannot
/// round apart. The linear value of an sRGB code is a device's own to within 0.0011 (the AMD Radeon
/// RX 550): no code is so dark that this is half a code, and none is so near the middle of two
/// linear codes.
fn suits(word: u32) -> bool {
    let normal = |bits: u32, mantissa: u32, most: u32| (1..most).contains(&(bits >> mantissa));
    let bytes = word.to_le_bytes();
    let steady = |code: &u8| {
        let place = decoded(u32::from(*code)) * 255.0;
        *code >= 0x60 && (place.fract() - 0.5).abs() > 0.3
    };
    normal(word & 0x7fff_ffff, 23, 255)
        && [word & 0x7fff, word >> 16 & 0x7fff]
            .iter()
            .all(|half| normal(*half, 10, 31))
        && normal(word & 0x7ff, 6, 31)
        && normal(word >> 11 & 0x7ff, 6, 31)
        && normal(word >> 22, 5, 31)
        && !bytes.contains(&0x80)
        && bytes.iter().all(steady)
}

/// `count` words that suit, a run of their own for each `seed`.
fn words(seed: u32, count: usize) -> Vec<u32> {
    let next = |held: &u32| Some(held.wrapping_mul(1_664_525).wrapping_add(1_013_904_223));
    std::iter::successors(Some(seed), next)
        .map(|held| held.rotate_left(13))
        .filter(|word| suits(*word))
        .take(count)
        .collect()
}

fn bytes(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

// ---- Views --------------------------------------------------------------------------------------

/// A level of a view of `slices` slices.
#[derive(Clone, Copy)]
struct Level {
    level: u32,
    size: [u32; 2],
    slices: u32,
    /// Its first texel among the view's.
    first: u32,
}

impl Level {
    fn texels(&self) -> u32 {
        self.size[0] * self.size[1] * self.slices
    }

    /// The bytes of the fixture's `Level`, `slice` slices past its first texel.
    fn words(&self, slice: u32, scale: f32, packed: u32) -> Vec<u8> {
        let [width, height] = self.size;
        let first = self.first + slice * width * height;
        bytes([first, self.level, width, height, scale.to_bits(), packed])
    }
}

/// A view, or a texture under its own format, as a row writes or reads it.
struct Seen {
    texture: Handle,
    format: PixelFormat,
    /// `flat`, `array` or `cube`, as the fixture's functions are named.
    kind: &'static str,
    levels: Vec<Level>,
}

impl Seen {
    fn texels(&self) -> u32 {
        self.levels.iter().map(Level::texels).sum()
    }

    /// The type the fixture's functions of the format have.
    fn element(&self) -> &'static str {
        match integers(self.format) {
            true => "uint",
            false => "float",
        }
    }

    /// The pieces that write `words`, one a texel of the view, through it by `way`; a kernel has
    /// written them already. A clear writes a slice's first word all over it.
    fn written(
        &self,
        b: &mut Bench<'_>,
        way: Way,
        words: &[u32],
    ) -> Result<Vec<RenderWork>, Abort> {
        let values = words.iter().flat_map(|word| read_as(self.format, *word));
        let values = b.buffer(&bytes(values))?;
        let plain = b.words(words)?;
        let mut work = Vec::new();
        for of in &self.levels {
            let [width, height] = of.size;
            for slice in 0..of.slices {
                let first = of.first + slice * width * height;
                let place = AttachmentPlace {
                    slice,
                    ..AttachmentPlace::level(of.level)
                };
                match way {
                    Way::Clear => {
                        let bits = read_as(self.format, words[first as usize]);
                        let color = bits.map(|bits| match integers(self.format) {
                            true => f64::from(bits),
                            false => f64::from(f32::from_bits(bits)),
                        });
                        let color = PassColor::cleared(self.texture, color).placed(place);
                        work.push(RenderWork::Pass(RenderPass::clearing(vec![color])));
                    }
                    Way::Draw => {
                        let colors = [Some(ColorState::new(self.format))];
                        let fragment = format!("vp_draw_{}", self.element());
                        let spec = RenderPipelineSpec::new("vp_vertex", &fragment, &colors);
                        let steps = vec![
                            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                            RenderStep::fragment_buffer(values, 0),
                            RenderStep::FragmentBytes {
                                bytes: of.words(slice, 0.0, 0),
                                index: 1,
                            },
                            draw(PrimitiveType::Triangle, 3),
                        ];
                        let color = PassColor::discarded(self.texture).placed(place);
                        let pass = RenderPass::clearing(vec![color]).drawing(steps);
                        work.push(RenderWork::Pass(pass));
                    }
                    Way::Copy => work.push(RenderWork::WriteTexturePlane {
                        from: plain,
                        offset: 4 * u64::from(first),
                        row_pitch: 4 * width,
                        size: of.size,
                        texture: self.texture,
                        plane: Plane::Whole,
                        at: ReadAt::new(of.level, slice),
                    }),
                    Way::Kernel => {}
                }
            }
        }
        if matches!(way, Way::Kernel) {
            let entry = format!("vp_write_{}_{}", self.kind, self.element());
            let kernel = b.kernel(FIXTURE, &entry)?;
            b.compute(&over(
                kernel,
                (self.texture, values),
                &self.levels,
                (0.0, 0),
            ))?;
        }
        Ok(work)
    }

    /// The pieces that copy every texel of the view into `into` from its texel `from` on.
    fn copied(&self, into: Handle, from: u32) -> Vec<RenderWork> {
        let mut work = Vec::new();
        for of in &self.levels {
            let [width, height] = of.size;
            for slice in 0..of.slices {
                work.push(RenderWork::ReadTexture {
                    texture: self.texture,
                    into,
                    offset: 4 * u64::from(from + of.first + slice * width * height),
                    row_pitch: 4 * width,
                    size: of.size,
                    plane: Plane::Whole,
                    at: ReadAt::new(of.level, slice),
                });
            }
        }
        work
    }
}

/// A dispatch of `kernel` over each of `levels`, a thread a texel, with `texture` and `buffer` at
/// index 0.
fn over(
    kernel: Handle,
    (texture, buffer): (Handle, Handle),
    levels: &[Level],
    (scale, packed): (f32, u32),
) -> Vec<ComputeStep> {
    let mut steps = vec![
        ComputeStep::Pipeline(kernel),
        ComputeStep::Texture { texture, index: 0 },
        ComputeStep::Buffer {
            buffer,
            offset: 0,
            index: 0,
        },
    ];
    for of in levels {
        steps.push(ComputeStep::Bytes {
            bytes: of.words(0, scale, packed),
            index: 1,
        });
        steps.push(ComputeStep::DispatchThreads {
            grid: [of.size[0], of.size[1], of.slices],
            threads: [4, 4, 1],
        });
    }
    steps
}

// ---- Every format through every other -----------------------------------------------------------

fn formats(b: &mut Bench<'_>, way: Way) {
    const SIZE: [u32; 2] = [4, 2];
    const TEXELS: usize = 8;
    const READ: usize = TEXELS * 4 * 16;
    for (at, (name, _)) in FORMATS.into_iter().enumerate() {
        b.row(name, |b| {
            // The texture is of another format than the one written through.
            let own = FORMATS[(at + 6) % FORMATS.len()].1;
            let texture = b.target(&TargetSpec::read(own, SIZE).written().viewed())?;
            let level = Level {
                level: 0,
                size: SIZE,
                slices: 1,
                first: 0,
            };
            let mut seen = Vec::new();
            for (_, format) in FORMATS {
                let view = b.view(
                    texture,
                    &ViewRequest {
                        call: ViewCall::PixelFormat,
                        format,
                        texture_type: TextureType::Type2D,
                        first_level: 0,
                        level_count: 1,
                        first_slice: 0,
                        slice_count: 1,
                        swizzle: TextureSwizzleChannels::DEFAULT,
                    },
                )?;
                seen.push(Seen {
                    texture: view,
                    format,
                    kind: "flat",
                    levels: vec![level],
                });
            }
            let written = &seen[at];
            let mut work = written.written(b, way, &words(77, TEXELS))?;
            let copies = b.zeroed(4 * TEXELS * seen.len())?;
            let mut steps = Vec::new();
            let mut outs = Vec::new();
            for (from, view) in (0u32..).zip(&seen) {
                work.extend(view.copied(copies, from * TEXELS as u32));
                let out = b.zeroed(READ)?;
                outs.push(out);
                let entry = format!("vp_read_{}", view.element());
                let kernel = b.kernel(FIXTURE, &entry)?;
                steps.extend(over(
                    kernel,
                    (view.texture, out),
                    &[level],
                    (scale(view.format), 0),
                ));
            }
            b.render(&work)?;
            b.compute(&steps)?;
            let copied = b.read(copies, 4 * TEXELS * seen.len())?;
            b.shows("copied", copied, Element::U32, TEXELS as u32);
            for ((name, format), out) in FORMATS.into_iter().zip(outs) {
                let element = match integers(format) {
                    true => Element::U32,
                    false => Element::F32,
                };
                let read = b.read(out, READ)?;
                b.shows(name, read, element, 16);
            }
            Ok(())
        });
    }
}

// ---- Every shape through every other ------------------------------------------------------------

/// A shape of a view of six slices and two levels: its name, its type, its kind in the fixture,
/// its first level and how many, and its first slice and how many.
type Shape = (&'static str, TextureType, &'static str, [u32; 2], [u32; 2]);

const SHAPES: [Shape; 6] = [
    ("whole", TextureType::Type2DArray, "array", [0, 2], [0, 6]),
    ("a-level", TextureType::Type2DArray, "array", [1, 1], [0, 6]),
    ("slices", TextureType::Type2DArray, "array", [0, 1], [2, 3]),
    ("a-slice", TextureType::Type2D, "flat", [0, 2], [3, 1]),
    (
        "a-slice-of-a-level",
        TextureType::Type2D,
        "flat",
        [1, 1],
        [4, 1],
    ),
    ("a-cube", TextureType::Cube, "cube", [0, 2], [0, 6]),
];

/// The formats the shapes take by turns, with how a texel of each is packed into a word.
const TURNS: [(PixelFormat, u32); 3] = [
    (PixelFormat::BGRA8Unorm, 1),
    (PixelFormat::BGRA8UnormSRGB, 2),
    (PixelFormat::R32Uint, 0),
];

fn shapes(b: &mut Bench<'_>, way: Way) {
    const SIDE: u32 = 4;
    for (parent, cube) in [("an-array", false), ("a-cube", true)] {
        for (row, (name, ..)) in SHAPES.into_iter().enumerate() {
            b.row(&format!("{parent}/{name}"), |b| {
                let mut shape = TargetShape::array(6).leveled(2);
                if cube {
                    shape.texture_type = TextureType::Cube;
                    shape.array_length = 1;
                }
                let spec = TargetSpec::read(PixelFormat::BGRA8Unorm, [SIDE; 2]).shaped(shape);
                let texture = b.target(&spec.written().viewed())?;
                let mut seen = Vec::new();
                // The writing view first, then every shape in a format of its turn.
                let read = SHAPES.into_iter().enumerate();
                let turns = std::iter::once((SHAPES[row], row))
                    .chain(read.map(|(at, shape)| (shape, row + at + 1)));
                for ((_, texture_type, kind, levels, slices), turn) in turns {
                    let (format, _) = TURNS[turn % 3];
                    let request = ViewRequest {
                        call: ViewCall::LevelsSlices,
                        format,
                        texture_type,
                        first_level: levels[0].into(),
                        level_count: levels[1].into(),
                        first_slice: slices[0].into(),
                        slice_count: slices[1].into(),
                        swizzle: TextureSwizzleChannels::DEFAULT,
                    };
                    let mut first = 0;
                    let held = (0..levels[1]).map(|level| {
                        let side = SIDE >> (levels[0] + level);
                        let of = Level {
                            level,
                            size: [side; 2],
                            slices: slices[1],
                            first,
                        };
                        first += of.texels();
                        of
                    });
                    let held = held.collect();
                    seen.push(Seen {
                        texture: b.view(texture, &request)?,
                        format,
                        kind,
                        levels: held,
                    });
                }
                let whole = Seen {
                    texture,
                    format: PixelFormat::BGRA8Unorm,
                    kind: "",
                    levels: seen[1].levels.clone(),
                };
                let base = words(5, whole.texels() as usize);
                let work = whole.written(b, Way::Copy, &base)?;
                b.render(&work)?;
                let written = seen.remove(0);
                let own = words(1234, written.texels() as usize);
                let work = written.written(b, way, &own)?;
                if !work.is_empty() {
                    b.render(&work)?;
                }
                for ((name, ..), view) in SHAPES.into_iter().zip(&seen) {
                    let texels = view.texels() as usize;
                    let copies = b.zeroed(4 * texels)?;
                    b.render(&view.copied(copies, 0))?;
                    let out = b.zeroed(12 * texels)?;
                    let entry = format!("vp_words_{}_{}", view.kind, view.element());
                    let kernel = b.kernel(FIXTURE, &entry)?;
                    let packed =
                        (TURNS.iter().find(|turn| turn.0 == view.format)).map_or(0, |turn| turn.1);
                    b.compute(&over(
                        kernel,
                        (view.texture, out),
                        &view.levels,
                        (0.0, packed),
                    ))?;
                    let copied = b.read(copies, 4 * texels)?;
                    b.shows(&format!("{name}/copied"), copied, Element::U32, 8);
                    let read = b.read(out, 12 * texels)?;
                    b.shows(
                        &format!("{name}/read, sampled, gathered"),
                        read,
                        Element::U32,
                        12,
                    );
                }
                Ok(())
            });
        }
    }
}

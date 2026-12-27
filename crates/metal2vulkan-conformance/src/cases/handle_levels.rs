//! The levels of textures an argument buffer holds, written and read by functions.
//!
//! - `levels-written-through-an-argument-buffer`: each level of a 2D texture, a 2D array, a 3D
//!   texture, a cube, a `half` texture and of one of four textures the run chooses, whose level
//!   counts are 1 to 4, by a level the run finds; and one level by its constant number.
//! - `levels-made-in-turn-through-an-argument-buffer`: each level from the one above it, through one
//!   `access::read_write` texture or through that and an `access::read` one, the steps in one
//!   encoder, in an encoder each, with passes that render levels between them, with copies into a
//!   level and out of one between them, and with draws that make every other level.
//! - `levels-of-views-in-an-argument-buffer`: a view that begins at another level than its parent's
//!   first, one of a single level, and one of a slice of an array, whose levels count from the view's
//!   own first one.
//!
//! Every texel is a whole number, so no answer rests on how a GPU rounds; the `half` texels are 0 and
//! 1. A level that nothing writes keeps the bytes the host put there, which are shown too.
//!
//! # Why this family is safe
//!
//! A command is at most a few thousand threads or pixels with no loop over four rounds; each thread
//! checks that its texel lies in its level and that the texture has the level, as the fixture's
//! `extent` and the grid's counts state, and each texture a function reaches is set and declared.

use super::frame_targets::pass;
use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE};
use crate::render::{
    AttachmentPlace, BlitPass, BlitStep, BufferRows, ColorState, PassColor, Plane, ReadAt,
    RenderPipelineSpec, RenderStep, RenderWork, StepResource, TargetSpec, TexelPlace,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{
    PixelFormat, PrimitiveType, RenderStages, ResourceUsage, TextureSwizzleChannels, TextureType,
    TextureUsage,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("levels-written-through-an-argument-buffer", written),
        Scene::new("levels-made-in-turn-through-an-argument-buffer", in_turn),
        Scene::new("levels-of-views-in-an-argument-buffer", views),
    ]
}

const FIXTURE: &str = "shader_programs/handle_levels";
/// The byte each texel holds before a function writes it.
const HELD: u8 = 0x5a;
const WORDS: PixelFormat = PixelFormat::R32Uint;
const COLOURS: PixelFormat = PixelFormat::RGBA8Unorm;

/// A texture of four-byte texels: its type, its first level's extent, and its levels and slices.
#[derive(Clone, Copy)]
struct Shape {
    of: TextureType,
    size: [u32; 3],
    levels: u32,
    slices: u32,
}

impl Shape {
    const fn flat(width: u32, height: u32, levels: u32) -> Self {
        Self {
            of: TextureType::Type2D,
            size: [width, height, 1],
            levels,
            slices: 1,
        }
    }

    fn extent(&self, level: u32) -> [u32; 3] {
        self.size.map(|side| (side >> level).max(1))
    }

    /// The array slices, a cube's faces among them.
    fn images(&self) -> u32 {
        match self.of {
            TextureType::Cube => 6,
            _ => self.slices,
        }
    }

    /// The texture of `format` and `usage`, each byte of it [`HELD`] but level 0's `first`.
    fn texture(
        &self,
        b: &mut Bench<'_>,
        (format, usage): (PixelFormat, TextureUsage),
        first: Option<&[u8]>,
    ) -> Result<Handle, Abort> {
        let held = vec![HELD; 4 * self.size.iter().product::<u32>() as usize];
        let mut uploads = Vec::new();
        for level in 0..self.levels {
            for slice in 0..self.images() {
                let size @ [width, height, depth] = self.extent(level);
                let bytes = first.filter(|_| level == 0).unwrap_or(&held);
                uploads.push(Upload {
                    level,
                    slice,
                    origin: [0; 3],
                    size,
                    bytes: &bytes[..(4 * width * height * depth) as usize],
                    row_pitch: 4 * width,
                    rows: height,
                    image_pitch: match self.of {
                        TextureType::Type3D => 4 * width * height,
                        _ => 0,
                    },
                });
            }
        }
        let mut request = TextureRequest::read_2d(format.as_raw(), self.size[0], self.size[1])
            .levels(self.levels)
            .used(usage)
            .loaded(&uploads);
        (request.texture_type, request.size, request.slices) = (self.of, self.size, self.slices);
        b.texture(&request)
    }

    /// Emits every level of `texture`, each slice and plane of it.
    fn shows(&self, b: &mut Bench<'_>, name: &str, texture: Handle) -> Result<(), Abort> {
        for level in 0..self.levels {
            let [width, height, depth] = self.extent(level);
            let mut bytes = Vec::new();
            for (slice, depth_plane) in
                (0..self.images()).flat_map(|slice| (0..depth).map(move |plane| (slice, plane)))
            {
                let at = ReadAt {
                    level,
                    slice,
                    depth_plane,
                };
                let texels = b.texels_at(
                    texture,
                    (at, Plane::Whole),
                    [width, height],
                    Element::U32,
                    1,
                )?;
                bytes.extend(texels);
            }
            b.shows(&format!("{name}/{level}"), bytes, Element::U32, width);
        }
        Ok(())
    }
}

/// The steps that run `kernel` with `held` at buffer 0 and `words` at 1 over `grid`.
fn dispatched(kernel: Handle, held: Handle, words: &[u32], grid: [u32; 3]) -> Vec<ComputeStep> {
    vec![
        ComputeStep::Pipeline(kernel),
        ComputeStep::Buffer {
            buffer: held,
            offset: 0,
            index: 0,
        },
        ComputeStep::Bytes {
            bytes: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
            index: 1,
        },
        ComputeStep::DispatchThreads {
            grid,
            threads: [4, 4, 1],
        },
    ]
}

fn declared(textures: &[Handle], usage: u64) -> ComputeStep {
    ComputeStep::UseResources {
        resources: textures
            .iter()
            .copied()
            .map(PassResource::Texture)
            .collect(),
        usage,
    }
}

/// The textures of the fixture's `Many`, in its members' order.
const MANY: [(&str, PixelFormat, Shape); 9] = [
    ("flat", WORDS, Shape::flat(16, 12, 5)),
    ("one", WORDS, Shape::flat(8, 8, 1)),
    ("two", WORDS, Shape::flat(8, 8, 2)),
    ("three", WORDS, Shape::flat(8, 8, 3)),
    ("four", WORDS, Shape::flat(8, 8, 4)),
    (
        "layers",
        WORDS,
        Shape {
            of: TextureType::Type2DArray,
            size: [8, 12, 1],
            levels: 4,
            slices: 3,
        },
    ),
    (
        "volume",
        WORDS,
        Shape {
            of: TextureType::Type3D,
            size: [8, 8, 6],
            levels: 4,
            slices: 1,
        },
    ),
    (
        "box",
        WORDS,
        Shape {
            of: TextureType::Cube,
            size: [8, 8, 1],
            levels: 4,
            slices: 1,
        },
    ),
    ("colours", COLOURS, Shape::flat(12, 8, 4)),
];

/// The argument buffer of [`MANY`], and its textures.
fn many(b: &mut Bench<'_>) -> Result<(Handle, Vec<Handle>), Abort> {
    let textures = (MANY.iter())
        .map(|(_, format, shape)| shape.texture(b, (*format, TextureUsage::SHADER_WRITE), None))
        .collect::<Result<Vec<_>, _>>()?;
    let slots: Vec<_> = textures
        .iter()
        .copied()
        .map(ArgumentSlot::Texture)
        .collect();
    Ok((b.arguments(&slots)?, textures))
}

fn written(b: &mut Bench<'_>) {
    // The kernel, the members it writes, and the threads past the first level's extent: a thread
    // each level, or each slice or plane of each.
    let rows: [(&str, std::ops::Range<usize>, u32); 7] = [
        ("hl_flat", 0..1, 5),
        ("hl_flat_third", 0..1, 1),
        ("hl_each", 1..5, 4 * 4),
        ("hl_layers", 5..6, 3 * 4),
        ("hl_volume", 6..7, 6 * 4),
        ("hl_box", 7..8, 6 * 4),
        ("hl_colours", 8..9, 4),
    ];
    for (entry, members, deep) in rows {
        b.row(entry, |b| {
            let (held, textures) = many(b)?;
            let shape = MANY[members.start].2;
            let [width, height, depth] = shape.size;
            let kernel = b.kernel(FIXTURE, entry)?;
            let mut steps = vec![declared(&textures, USAGE_WRITE)];
            let grid = [width, height, depth, shape.levels];
            steps.extend(dispatched(kernel, held, &grid, [width, height, deep]));
            b.compute(&steps)?;
            for at in members {
                MANY[at].2.shows(b, MANY[at].0, textures[at])?;
            }
            Ok(())
        });
    }
}

/// The texture [`in_turn`] makes the levels of.
const CHAIN: Shape = Shape::flat(16, 16, 5);

/// How one level is made of the one above it.
#[derive(Clone, Copy)]
enum Step {
    /// `hl_halved`: through one texture read and written.
    Kept,
    /// `hl_halved_seen`: read through another member that holds the same texture.
    Seen,
    /// `hl_halved_drawn`: by a fragment function, whose target is another texture.
    Drawn,
}

/// The chain's texture and the argument buffer that holds it twice.
struct Chain {
    texture: Handle,
    held: Handle,
}

impl Chain {
    fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        let usage =
            TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE | TextureUsage::RENDER_TARGET;
        let first: Vec<u8> = (0..256u32)
            .flat_map(|i| (i * i + 3).to_le_bytes())
            .collect();
        let texture = CHAIN.texture(b, (WORDS, usage), Some(&first))?;
        let held = b.arguments(&[ArgumentSlot::Texture(texture); 2])?;
        Ok(Self { texture, held })
    }

    fn steps(&self, b: &mut Bench<'_>, by: Step, level: u32) -> Result<Vec<ComputeStep>, Abort> {
        let entry = match by {
            Step::Kept => "hl_halved",
            _ => "hl_halved_seen",
        };
        let mut steps = vec![declared(&[self.texture], USAGE_READ | USAGE_WRITE)];
        let kernel = b.kernel(FIXTURE, entry)?;
        let grid = CHAIN.extent(level);
        steps.extend(dispatched(kernel, self.held, &[level], grid));
        Ok(steps)
    }

    /// `level` made of the one above it, in an encoder of its own.
    fn made(&self, b: &mut Bench<'_>, by: Step, level: u32) -> Result<RenderWork, Abort> {
        let Step::Drawn = by else {
            return Ok(RenderWork::Compute {
                dispatching: Dispatching::Serial,
                steps: self.steps(b, by, level)?,
            });
        };
        let [width, height, _] = CHAIN.extent(level);
        let target = b.target(&TargetSpec::read(WORDS, [width, height]))?;
        let colors = [Some(ColorState::new(WORDS))];
        let spec = RenderPipelineSpec::new("hl_cover", "hl_halved_drawn", &colors);
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::UseResourceInStages {
                resource: StepResource::Texture(self.texture),
                usage: ResourceUsage::READ | ResourceUsage::WRITE,
                stages: RenderStages::FRAGMENT,
            },
            RenderStep::fragment_buffer(self.held, 0),
            RenderStep::FragmentBytes {
                bytes: level.to_le_bytes().to_vec(),
                index: 1,
            },
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(target, [0.0; 4]);
        Ok(pass(vec![color], None, steps))
    }

    /// A pass that renders numbers over the whole of `level`.
    fn rendered(&self, b: &mut Bench<'_>, level: u32) -> Result<RenderWork, Abort> {
        let colors = [Some(ColorState::new(WORDS))];
        let spec = RenderPipelineSpec::new("hl_cover", "hl_numbers", &colors);
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            draw(PrimitiveType::Triangle, 3),
        ];
        let color = PassColor::cleared(self.texture, [0.0; 4]).placed(AttachmentPlace {
            level,
            ..AttachmentPlace::BASE
        });
        Ok(pass(vec![color], None, steps))
    }
}

fn in_turn(b: &mut Bench<'_>) {
    let levels = 1..CHAIN.levels;
    for (name, by) in [("kept", Step::Kept), ("seen", Step::Seen)] {
        b.row(&format!("in-one-encoder/{name}"), |b| {
            let chain = Chain::new(b)?;
            let mut steps = Vec::new();
            for level in levels.clone() {
                steps.extend(chain.steps(b, by, level)?);
            }
            b.compute(&steps)?;
            CHAIN.shows(b, "levels", chain.texture)
        });
        b.row(&format!("in-an-encoder-each/{name}"), |b| {
            let chain = Chain::new(b)?;
            let work = (levels.clone())
                .map(|level| chain.made(b, by, level))
                .collect::<Result<Vec<_>, _>>()?;
            b.render(&work)?;
            CHAIN.shows(b, "levels", chain.texture)
        });
        b.row(&format!("passes-between/{name}"), |b| {
            let chain = Chain::new(b)?;
            let work = [
                chain.made(b, by, 1)?,
                chain.rendered(b, 1)?,
                chain.made(b, by, 2)?,
                chain.made(b, by, 3)?,
                chain.rendered(b, 3)?,
                chain.made(b, by, 4)?,
                chain.rendered(b, 0)?,
            ];
            b.render(&work)?;
            CHAIN.shows(b, "levels", chain.texture)
        });
        b.row(&format!("copies-between/{name}"), |b| {
            let chain = Chain::new(b)?;
            let numbers: Vec<u32> = (0..64).map(|i| 7 * i + 1).collect();
            let (from, out) = (b.words(&numbers)?, b.zeroed(64)?);
            let rows = |buffer, row_pitch| BufferRows {
                buffer,
                offset: 0,
                row_pitch,
            };
            let work = [
                chain.made(b, by, 1)?,
                RenderWork::Blit(BlitPass::new(vec![BlitStep::In {
                    from: rows(from, 32),
                    size: [8, 8],
                    into: chain.texture,
                    into_place: TexelPlace::first(ReadAt::new(1, 0)),
                    plane: Plane::Whole,
                }])),
                chain.made(b, by, 2)?,
                RenderWork::Blit(BlitPass::new(vec![BlitStep::Out {
                    from: chain.texture,
                    from_place: TexelPlace::first(ReadAt::new(2, 0)),
                    size: [4, 4],
                    into: rows(out, 16),
                    plane: Plane::Whole,
                }])),
                chain.made(b, by, 3)?,
                chain.made(b, by, 4)?,
            ];
            b.render(&work)?;
            let copied = b.read(out, 64)?;
            b.shows("copied", copied, Element::U32, 4);
            CHAIN.shows(b, "levels", chain.texture)
        });
        b.row(&format!("draws-between/{name}"), |b| {
            let chain = Chain::new(b)?;
            let work = [
                chain.made(b, Step::Drawn, 1)?,
                chain.made(b, by, 2)?,
                chain.made(b, Step::Drawn, 3)?,
                chain.made(b, by, 4)?,
            ];
            b.render(&work)?;
            CHAIN.shows(b, "levels", chain.texture)
        });
    }
}

fn views(b: &mut Bench<'_>) {
    let array = Shape {
        of: TextureType::Type2DArray,
        slices: 3,
        ..CHAIN
    };
    // The parent, the view's first level and count, and its slice.
    let rows = [
        ("from-the-second-level", CHAIN, (1, 3), 0),
        ("of-the-third-level", CHAIN, (2, 1), 0),
        ("of-a-slice", array, (1, 4), 2),
    ];
    for (name, parent, (first_level, level_count), first_slice) in rows {
        b.row(name, |b| {
            let usage = TextureUsage::SHADER_WRITE | TextureUsage::PIXEL_FORMAT_VIEW;
            let texture = parent.texture(b, (WORDS, usage), None)?;
            let view = b.view(
                texture,
                &ViewRequest {
                    call: ViewCall::LevelsSlices,
                    format: WORDS,
                    texture_type: TextureType::Type2D,
                    first_level,
                    level_count,
                    first_slice,
                    slice_count: 1,
                    swizzle: TextureSwizzleChannels::DEFAULT,
                },
            )?;
            // The view as the first member; the kernel reaches no other.
            let (_, mut textures) = many(b)?;
            textures[0] = view;
            let slots: Vec<_> = textures
                .iter()
                .copied()
                .map(ArgumentSlot::Texture)
                .collect();
            let held = b.arguments(&slots)?;
            let kernel = b.kernel(FIXTURE, "hl_flat")?;
            let levels = level_count as u32;
            let [width, height, _] = parent.extent(first_level as u32);
            let mut steps = vec![declared(&textures, USAGE_WRITE)];
            let grid = [width, height, 1, levels];
            steps.extend(dispatched(kernel, held, &grid, [width, height, levels]));
            b.compute(&steps)?;
            parent.shows(b, "levels", texture)
        });
    }
}

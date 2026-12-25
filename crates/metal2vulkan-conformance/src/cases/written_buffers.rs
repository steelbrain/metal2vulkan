//! What a draw takes from a buffer that commands wrote just before it: vertices, indices, constants
//! and an indirect draw's arguments, written by a blit, by a kernel, by a copy out of a texture and
//! by a fill, with nothing stated between the writer and the draw.
//!
//! - `buffers-from-each-writer-then-drawn-with`: a new buffer, written, and drawn with by the next
//!   pass of the command buffer.
//! - `buffers-written-again-behind-their-draw`: a buffer drawn with, written over, and drawn with
//!   again, in one command buffer.
//! - `buffers-written-in-part-then-drawn-with`: the end of a buffer written over, and its start kept.
//! - `buffers-written-by-the-command-buffers-around-their-draw`: a command buffer writes the buffer,
//!   the next draws with it, and a third fills it with zeros, with none waited for.
//!
//! Each row states where the buffer lies, what writes it and what the draw takes it for. A draw
//! covers one rectangle where it reads the bytes from before the writer and another where it reads
//! the writer's, and none where it reads zeros. A covered texel holds the primitive's, the vertex's
//! and the instance's number.
//!
//! No edge passes through a pixel's centre, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word, or two triangles over a target of 16 by 8
//! texels. An index, a count or a vertex left at zero or at its first value lies inside its buffer.

use super::frame_steps::over_words;
use super::frame_targets::pass;
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, PassColor, Plane, Queued, ReadAt, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec, VertexAttribute, VertexBufferLayout, VertexLayout,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{IndexType, PixelFormat, PrimitiveType, VertexFormat};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("buffers-from-each-writer-then-drawn-with", from_each_writer),
        Scene::new("buffers-written-again-behind-their-draw", written_again),
        Scene::new("buffers-written-in-part-then-drawn-with", in_part),
        Scene::new(
            "buffers-written-by-the-command-buffers-around-their-draw",
            around_a_draw,
        ),
    ]
}

/// The fixture of the vertex functions, which place a vertex in pixels, and of the fragment function
/// that returns the numbers.
const DRAWS: &str = "primitive_ids";
const FORMAT: PixelFormat = PixelFormat::RGBA32Uint;
const SIZE: [u32; 2] = [16, 8];
/// The rectangle of the bytes from before a writer, and of the writer's: left, top, right, bottom.
const BEFORE: [f32; 4] = [2.0, 2.0, 6.0, 8.0];
const AFTER: [f32; 4] = [8.0, 1.0, 14.0, 6.0];

/// Where a buffer lies.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Shared,
    Private,
}

impl Place {
    const EVERY: [(&'static str, Self); 2] = [("shared", Self::Shared), ("private", Self::Private)];
}

/// What writes a buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Writer {
    /// `copyFromBuffer:toBuffer:`.
    Blit,
    /// A kernel, a thread a word.
    Kernel,
    /// `copyFromTexture:toBuffer:` from a texture of one row a blit wrote.
    Texture,
    /// `fillBuffer:range:value:` of zeros.
    Fill,
}

impl Writer {
    const EVERY: [(&'static str, Self); 4] = [
        ("a-blit", Self::Blit),
        ("a-kernel", Self::Kernel),
        ("a-texture", Self::Texture),
        ("a-fill", Self::Fill),
    ];
}

/// What a draw takes a buffer for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    /// The vertices the pipeline's vertex descriptor fetches.
    Attributes,
    /// The vertices the vertex function reads.
    Vertices,
    /// The constants the vertex function places a vertex by.
    Constants,
    Indices32,
    Indices16,
    /// `drawPrimitives:indirectBuffer:`'s arguments.
    Arguments,
    /// `drawIndexedPrimitives:indirectBuffer:`'s arguments.
    IndexedArguments,
}

impl Use {
    const EVERY: [(&'static str, Self); 7] = [
        ("attributes", Self::Attributes),
        ("vertices", Self::Vertices),
        ("constants", Self::Constants),
        ("indices-32", Self::Indices32),
        ("indices-16", Self::Indices16),
        ("arguments", Self::Arguments),
        ("indexed-arguments", Self::IndexedArguments),
    ];

    /// The buffer's words from before a writer, and the writer's.
    fn words(self) -> [Vec<u32>; 2] {
        match self {
            Self::Attributes | Self::Vertices => [BEFORE, AFTER].map(corners),
            Self::Constants => [frame(1.0), frame(2.0)],
            Self::Indices32 => [(0..6).collect(), (6..12).collect()],
            Self::Indices16 => [0u32, 6].map(|first| {
                let pair = |at: u32| (first + at) | (first + at + 1) << 16;
                vec![pair(0), pair(2), pair(4)]
            }),
            // The vertices or indices, the instances, the first vertex or index, for an indexed draw
            // the vertex added to each, and the first instance.
            Self::Arguments => [vec![6, 1, 0, 0], vec![6, 1, 6, 3]],
            Self::IndexedArguments => [vec![6, 1, 0, 0, 0], vec![6, 1, 0, 6, 2]],
        }
    }

    /// The first word a writer of the end writes: the second triangle's vertices or indices, the
    /// constants' second word, or an indirect draw's first vertex.
    const fn part(self) -> usize {
        match self {
            Self::Attributes | Self::Vertices => 6,
            Self::Constants | Self::Indices16 => 1,
            Self::Indices32 | Self::IndexedArguments => 3,
            Self::Arguments => 2,
        }
    }

    /// Whether zeros leave the draw defined: a vertex placed by constants of zero is not.
    fn takes_zeros(self) -> bool {
        self != Self::Constants
    }
}

/// The six corners of a rectangle's two triangles, in pixels, as words.
fn corners([left, top, right, bottom]: [f32; 4]) -> Vec<u32> {
    [
        [left, top],
        [right, top],
        [left, bottom],
        [right, top],
        [right, bottom],
        [left, bottom],
    ]
    .into_iter()
    .flatten()
    .map(f32::to_bits)
    .collect()
}

/// The target's size times `scale`, which `primitive_ids` places a vertex in, as words.
fn frame(scale: f32) -> Vec<u32> {
    [SIZE[0] as f32 * scale, SIZE[1] as f32 * scale, 0.0, 0.0]
        .map(f32::to_bits)
        .to_vec()
}

/// A buffer of a [`Use`], and the draw that takes it.
struct Drawn {
    buffer: Handle,
    /// The words from before a writer, and the writer's.
    words: [Vec<u32>; 2],
    steps: Vec<RenderStep>,
}

impl Drawn {
    fn new(b: &mut Bench<'_>, place: Place, use_: Use) -> Result<Self, Abort> {
        let words = use_.words();
        let length = 4 * words[0].len();
        let buffer = match place {
            Place::Shared => b.zeroed(length)?,
            Place::Private => b.private(length)?,
        };
        let colors = [Some(ColorState::new(FORMAT))];
        let attributes = [VertexAttribute::new(0, VertexFormat::Float2, 0, 0)];
        let layouts = [VertexBufferLayout::per_vertex(0, 8)];
        let fetched = use_ == Use::Attributes;
        let vertex = if fetched { "pi_attrib" } else { "pi_place" };
        let mut spec = RenderPipelineSpec::new(vertex, "pi_ids", &colors);
        if fetched {
            spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        }
        let pipeline = b.pipeline(DRAWS, &spec)?;
        let vertices = match use_ {
            Use::Attributes | Use::Vertices => buffer,
            _ => b.words(&[corners(BEFORE), corners(AFTER)].concat())?,
        };
        let placed_by = match use_ {
            Use::Constants => buffer,
            _ => b.words(&frame(1.0))?,
        };
        let indexed = |index_type| RenderStep::DrawIndexed {
            primitive: PrimitiveType::Triangle,
            count: 6,
            index_type,
            indices: buffer,
            offset: 0,
            instances: 1,
            base_vertex: 0,
            base_instance: 0,
        };
        let drawn = match use_ {
            Use::Attributes | Use::Vertices | Use::Constants => draw(PrimitiveType::Triangle, 6),
            Use::Indices32 => indexed(IndexType::UInt32),
            Use::Indices16 => indexed(IndexType::UInt16),
            Use::Arguments => RenderStep::DrawIndirect {
                primitive: PrimitiveType::Triangle,
                arguments: buffer,
                offset: 0,
            },
            Use::IndexedArguments => RenderStep::DrawIndexedIndirect {
                primitive: PrimitiveType::Triangle,
                index_type: IndexType::UInt32,
                indices: b.words(&[0, 1, 2, 3, 4, 5])?,
                index_offset: 0,
                arguments: buffer,
                offset: 0,
            },
        };
        Ok(Self {
            buffer,
            words,
            steps: vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(vertices, 0),
                RenderStep::vertex_buffer(placed_by, 1),
                drawn,
            ],
        })
    }

    /// What `writer` does to write `words` at the word `first` of the buffer.
    fn written(
        &self,
        b: &mut Bench<'_>,
        writer: Writer,
        words: &[u32],
        first: usize,
    ) -> Result<Vec<RenderWork>, Abort> {
        let into_offset = 4 * first as u64;
        let length = 4 * words.len() as u64;
        let count = words.len() as u32;
        Ok(match writer {
            Writer::Blit => vec![RenderWork::CopyBuffer {
                from: b.words(words)?,
                from_offset: 0,
                into: self.buffer,
                into_offset,
                length,
            }],
            Writer::Kernel => {
                let copies = b.kernel("compute_orders", "copy_words")?;
                let from = b.words(words)?;
                vec![over_words(
                    copies,
                    vec![(from, 0), (self.buffer, into_offset)],
                    count,
                )]
            }
            Writer::Texture => {
                let size = [count, 1];
                let row = b.target(&TargetSpec::read(PixelFormat::R32Uint, size).unrendered())?;
                vec![
                    RenderWork::WriteTexture {
                        from: b.words(words)?,
                        offset: 0,
                        row_pitch: 4 * count,
                        size,
                        texture: row,
                    },
                    RenderWork::ReadTexture {
                        texture: row,
                        into: self.buffer,
                        offset: into_offset,
                        row_pitch: 4 * count,
                        size,
                        plane: Plane::Whole,
                        at: ReadAt::BASE,
                    },
                ]
            }
            Writer::Fill => vec![RenderWork::FillBuffer {
                buffer: self.buffer,
                offset: into_offset,
                length,
                value: 0,
            }],
        })
    }

    /// The pass that clears a new target and draws into it, and the target.
    fn pass(&self, b: &mut Bench<'_>) -> Result<(RenderWork, Handle), Abort> {
        let target = b.target(&TargetSpec::plain(FORMAT, SIZE))?;
        let color = PassColor::cleared(target, [9.0; 4]);
        Ok((pass(vec![color], None, self.steps.clone()), target))
    }
}

/// A row for each place, for each of `writers` and for each use it leaves defined.
fn each(
    b: &mut Bench<'_>,
    writers: &[(&str, Writer)],
    run: fn(&mut Bench<'_>, &Drawn, Writer, Use) -> Result<(), Abort>,
) {
    for (place_name, place) in Place::EVERY {
        for &(writer_name, writer) in writers {
            for (name, use_) in Use::EVERY {
                if writer == Writer::Fill && !use_.takes_zeros() {
                    continue;
                }
                b.row(&format!("{place_name}/{writer_name}/{name}"), |b| {
                    let drawn = Drawn::new(b, place, use_)?;
                    run(b, &drawn, writer, use_)
                });
            }
        }
    }
}

fn shows(b: &mut Bench<'_>, name: &str, target: Handle) -> Result<(), Abort> {
    b.shows_texels(name, target, SIZE, Element::U32, 4)
}

fn from_each_writer(b: &mut Bench<'_>) {
    each(b, &Writer::EVERY, |b, drawn, writer, _| {
        let mut work = Vec::new();
        // A fill has bytes of a blit to write over: a new buffer holds zeros.
        if writer == Writer::Fill {
            work.extend(drawn.written(b, Writer::Blit, &drawn.words[1], 0)?);
        }
        work.extend(drawn.written(b, writer, &drawn.words[1], 0)?);
        let (draws, target) = drawn.pass(b)?;
        work.push(draws);
        b.render(&work)?;
        shows(b, "drawn", target)
    });
}

fn written_again(b: &mut Bench<'_>) {
    each(b, &Writer::EVERY, |b, drawn, writer, _| {
        let mut work = drawn.written(b, Writer::Blit, &drawn.words[0], 0)?;
        let (draws, first) = drawn.pass(b)?;
        work.push(draws);
        work.extend(drawn.written(b, writer, &drawn.words[1], 0)?);
        let (draws, second) = drawn.pass(b)?;
        work.push(draws);
        b.render(&work)?;
        shows(b, "first", first)?;
        shows(b, "second", second)
    });
}

fn in_part(b: &mut Bench<'_>) {
    each(b, &Writer::EVERY[..3], |b, drawn, writer, use_| {
        let mut work = drawn.written(b, Writer::Blit, &drawn.words[0], 0)?;
        let first = use_.part();
        work.extend(drawn.written(b, writer, &drawn.words[1][first..], first)?);
        let (draws, target) = drawn.pass(b)?;
        work.push(draws);
        b.render(&work)?;
        shows(b, "drawn", target)
    });
}

fn around_a_draw(b: &mut Bench<'_>) {
    each(b, &Writer::EVERY[..3], |b, drawn, writer, use_| {
        let first = drawn.written(b, writer, &drawn.words[1], 0)?;
        let (draws, target) = drawn.pass(b)?;
        // Constants of zero place no vertex, so another frame is written behind their draw.
        let last = match use_.takes_zeros() {
            true => drawn.written(b, Writer::Fill, &drawn.words[1], 0)?,
            false => drawn.written(b, Writer::Blit, &drawn.words[0], 0)?,
        };
        let queued = [first, vec![draws], last].map(|work| Queued { other: false, work });
        b.render_on_queues(&queued)?;
        shows(b, "drawn", target)
    });
}

//! A pass whose target lies over one part of a buffer, and whose draws read another part of it, or
//! words of another buffer, as they draw.
//!
//! - `reading-passes-over-a-buffer`: the buffer holds four rows of 512 bytes, the target lies over
//!   the first 256 of each, 64 texels, and a second texture over the last 256. The pass clears the
//!   target and draws twice, over rows of their own. What the draws read: the second texture at a
//!   slot, or through an argument buffer; the buffer itself at a slot, at the words of the second
//!   texture; words of another buffer through an argument buffer; or nothing, but they write words
//!   of another buffer through one. The buffer is shared, managed, private, or over pages of the
//!   host's.
//! - `hidden-draws-over-a-buffer`: the same buffer and target. The pass clears the target; then one
//!   draw, or two, rasterizes nothing and keeps the buffer's first three words behind the target's
//!   first row in another buffer; then two draws into the target, as above.
//!
//! The next command buffer, of the pass's queue or of another, copies out the buffer, and, in the
//! first case, a third texture over all of it. So a row says of each word of the target whether the
//! clear or a draw left it, and that the words behind the target's rows are as they were.
//!
//! No draw reads a byte the pass writes, so nothing is left to the order of the pass's draws, and
//! the declarations are those Metal asks for (`useResource:usage:stages:`). Every number is whole, so
//! no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each draw is a triangle over at most 64 by 2 pixels, and every index it reads or writes lies
//! inside its buffer by the fixture's constants.

use super::frame_targets::pass;
use crate::case::{Abort, ArgumentSlot, Handle};
use crate::host_pages::HostBufferSpec;
use crate::render::{
    ColorState, OverBuffer, PassColor, Plane, ReadAt, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, StageFunction, StepResource, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, RenderStages, ResourceUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("reading-passes-over-a-buffer", over_a_buffer),
        Scene::new("hidden-draws-over-a-buffer", behind_hidden_draws),
    ]
}

const FIXTURE: &str = "shader_programs/reading_passes";
const HIDDEN: &str = "shader_programs/hidden_draws";
/// The fixture's `SIDE` and `PITCH`: the texels of a row of the target, and the words of a row of
/// the buffer.
const SIDE: u32 = 64;
const PITCH: u32 = 128;
const ROWS: u32 = 4;
const WORDS: u32 = PITCH * ROWS;
const LENGTH: u32 = 4 * WORDS;
/// The buffer's bytes: the rows', and what is left of a whole page of any host.
const HELD: u32 = 16 * 1024;
/// What the target holds where the pass clears it and no draw covers it.
const CLEARED: f64 = 7.0;
/// The rows each draw covers, and the number it adds to what it reads.
const DRAWS: [(ScissorBox, u32); 2] = [
    (ScissorBox::new(0, 0, 64, 2), 0x0100_0000),
    (ScissorBox::new(0, 2, 64, 1), 0x0200_0000),
];

/// The memory under the textures.
#[derive(Clone, Copy)]
enum Memory {
    Shared,
    Managed,
    Private,
    Pages,
}

impl Memory {
    const EVERY: [(&'static str, Self); 4] = [
        ("shared", Self::Shared),
        ("managed", Self::Managed),
        ("private", Self::Private),
        ("the-host-s-pages", Self::Pages),
    ];

    /// A buffer of `HELD` bytes, which a command writes before anything reads it.
    fn buffer(self, b: &mut Bench<'_>) -> Result<Handle, Abort> {
        let length = HELD as usize;
        match self {
            Self::Shared => b.zeroed(length),
            Self::Managed => b.managed(&vec![0; length]),
            Self::Private => b.private(length),
            Self::Pages => b.over_pages(&HostBufferSpec::writable(HELD.into(), 0x5a)),
        }
    }
}

/// What the draws reach beside their target.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reached {
    TextureAtASlot,
    TextureThroughAnArgumentBuffer,
    BufferBehindItsRows,
    WordsThroughAnArgumentBuffer,
    WritesThroughAnArgumentBuffer,
}

impl Reached {
    const EVERY: [(&'static str, Self, &'static str); 5] = [
        ("a-texture", Self::TextureAtASlot, "rp_slot"),
        (
            "a-texture-through-an-argument-buffer",
            Self::TextureThroughAnArgumentBuffer,
            "rp_named",
        ),
        (
            "the-buffer-behind-the-rows",
            Self::BufferBehindItsRows,
            "rp_behind",
        ),
        (
            "words-through-an-argument-buffer",
            Self::WordsThroughAnArgumentBuffer,
            "rp_words",
        ),
        (
            "writes-through-an-argument-buffer",
            Self::WritesThroughAnArgumentBuffer,
            "rp_writes",
        ),
    ];

    /// The steps that bind it: `beside` and `buffer` at slots, and `words` through an argument
    /// buffer.
    fn bound(
        self,
        b: &mut Bench<'_>,
        (beside, buffer, words): (Handle, Handle, Handle),
    ) -> Result<Vec<RenderStep>, Abort> {
        let address = ArgumentSlot::Address {
            buffer: words,
            offset: 0,
        };
        let (slot, resource, usage) = match self {
            Self::TextureAtASlot => {
                return Ok(vec![RenderStep::FragmentTexture {
                    texture: beside,
                    index: 0,
                }]);
            }
            Self::BufferBehindItsRows => return Ok(vec![RenderStep::fragment_buffer(buffer, 1)]),
            Self::TextureThroughAnArgumentBuffer => (
                ArgumentSlot::Texture(beside),
                StepResource::Texture(beside),
                ResourceUsage::READ,
            ),
            Self::WordsThroughAnArgumentBuffer => {
                (address, StepResource::Buffer(words), ResourceUsage::READ)
            }
            Self::WritesThroughAnArgumentBuffer => {
                (address, StepResource::Buffer(words), ResourceUsage::WRITE)
            }
        };
        Ok(vec![
            RenderStep::fragment_buffer(b.arguments(&[slot])?, 1),
            RenderStep::UseResourceInStages {
                resource,
                usage,
                stages: RenderStages::FRAGMENT,
            },
        ])
    }
}

/// `count` numbers, no two alike.
fn numbers(count: u32) -> Vec<u32> {
    (0..count).map(|at| at * 5 + 3).collect()
}

/// A texture of `width` texels a row over the rows of `buffer`, `offset` bytes in.
fn over(b: &mut Bench<'_>, buffer: Handle, offset: u32, width: u32) -> Result<Handle, Abort> {
    let row = u64::from(4 * width);
    let over = OverBuffer::new(buffer, offset.into(), u64::from(4 * PITCH), row);
    b.target(&TargetSpec::read(PixelFormat::R32Uint, [width, ROWS]).over_buffer(over))
}

/// [`DRAWS`], each a triangle over the target.
fn draws() -> impl Iterator<Item = RenderStep> {
    DRAWS.into_iter().flat_map(|(rows, plus)| {
        let bytes = plus.to_le_bytes().to_vec();
        [
            RenderStep::Scissor(rows),
            RenderStep::FragmentBytes { bytes, index: 0 },
            draw(PrimitiveType::Triangle, 3),
        ]
    })
}

fn behind_hidden_draws(b: &mut Bench<'_>) {
    for (memory_name, memory) in Memory::EVERY {
        for (hidden_name, hidden) in [("one-hidden-draw", 1), ("two-hidden-draws", 2)] {
            for (reader, other) in [("the-same-queue", false), ("another-queue", true)] {
                b.row(&format!("{memory_name}/{hidden_name}/{reader}"), |b| {
                    let buffer = memory.buffer(b)?;
                    let target = over(b, buffer, 0, SIDE)?;
                    let first = b.words(&numbers(WORDS))?;
                    let words = b.zeroed(12)?;
                    b.render(&[copied(first, buffer)])?;

                    let colors = [Some(ColorState::new(PixelFormat::R32Uint))];
                    let keeps = StageFunction::named("hd_keeps");
                    let mut spec = RenderPipelineSpec::of(keeps, None, &colors);
                    spec.rasterization = false;
                    let mut steps = vec![
                        RenderStep::Pipeline(b.pipeline(HIDDEN, &spec)?),
                        RenderStep::VertexBuffer {
                            buffer,
                            offset: u64::from(4 * SIDE),
                            index: 0,
                        },
                        RenderStep::vertex_buffer(words, 1),
                    ];
                    steps.extend((0..hidden).map(|_| draw(PrimitiveType::Triangle, 3)));
                    let spec = RenderPipelineSpec::new("hd_cover", "hd_texel", &colors);
                    steps.push(RenderStep::Pipeline(b.pipeline(HIDDEN, &spec)?));
                    steps.extend(draws());
                    let color = PassColor::cleared(target, [CLEARED, 0.0, 0.0, 0.0]);
                    b.render(&[pass(vec![color], None, steps)])?;

                    if other {
                        b.on_the_other_queue()?;
                    }
                    let bytes = b.zeroed(LENGTH as usize)?;
                    b.render(&[copied(buffer, bytes)])?;
                    if other {
                        b.on_the_other_queue()?;
                    }
                    let held = b.read(bytes, LENGTH as usize)?;
                    b.shows("bytes", held, Element::U32, PITCH);
                    let kept = b.read(words, 12)?;
                    b.shows("kept", kept, Element::U32, 3);
                    Ok(())
                });
            }
        }
    }
}

fn over_a_buffer(b: &mut Bench<'_>) {
    for (memory_name, memory) in Memory::EVERY {
        for (reached_name, reached, function) in Reached::EVERY {
            for (reader, other) in [("the-same-queue", false), ("another-queue", true)] {
                b.row(&format!("{memory_name}/{reached_name}/{reader}"), |b| {
                    let buffer = memory.buffer(b)?;
                    let target = over(b, buffer, 0, SIDE)?;
                    let beside = over(b, buffer, 4 * SIDE, SIDE)?;
                    let whole = over(b, buffer, 0, PITCH)?;
                    let first = b.words(&numbers(WORDS))?;
                    let words = b.words(&numbers(SIDE * ROWS))?;
                    b.render(&[copied(first, buffer)])?;

                    let colors = [Some(ColorState::new(PixelFormat::R32Uint))];
                    let spec = RenderPipelineSpec::new("rp_cover", function, &colors);
                    let mut steps = vec![RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?)];
                    steps.extend(reached.bound(b, (beside, buffer, words))?);
                    steps.extend(draws());
                    let color = PassColor::cleared(target, [CLEARED, 0.0, 0.0, 0.0]);
                    b.render(&[pass(vec![color], None, steps)])?;

                    if other {
                        b.on_the_other_queue()?;
                    }
                    let (texels, bytes) = (b.zeroed(LENGTH as usize)?, b.zeroed(LENGTH as usize)?);
                    b.render(&[
                        RenderWork::ReadTexture {
                            texture: whole,
                            into: texels,
                            offset: 0,
                            row_pitch: 4 * PITCH,
                            size: [PITCH, ROWS],
                            plane: Plane::Whole,
                            at: ReadAt::BASE,
                        },
                        copied(buffer, bytes),
                    ])?;
                    if other {
                        b.on_the_other_queue()?;
                    }
                    for (name, held) in [("texels", texels), ("bytes", bytes)] {
                        let held = b.read(held, LENGTH as usize)?;
                        b.shows(name, held, Element::U32, PITCH);
                    }
                    if reached == Reached::WritesThroughAnArgumentBuffer {
                        let kept = b.read(words, (4 * SIDE * ROWS) as usize)?;
                        b.shows("words", kept, Element::U32, SIDE);
                    }
                    Ok(())
                });
            }
        }
    }
}

/// The copy of all of `from` into `into`.
fn copied(from: Handle, into: Handle) -> RenderWork {
    RenderWork::CopyBuffer {
        from,
        from_offset: 0,
        into,
        into_offset: 0,
        length: LENGTH.into(),
    }
}

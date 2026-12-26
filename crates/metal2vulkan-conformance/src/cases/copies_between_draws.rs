//! Buffers copied between two render encoders of the same target.
//!
//! - `copies-between-the-draws-of-one-target`: a draw reads a color from a buffer, a blit encoder
//!   copies other colors into the buffer, and the next render encoder loads the target and draws
//!   with them, in one command buffer. An implementation that keeps the pass open across such a
//!   copy must run the copy ahead of it, and only where no draw can tell. So the copies write
//!   bytes that no draw has read, bytes that one has, bytes that another copy wrote or reads, bytes
//!   beside one another, and halves of a color; from memory the host wrote and from memory filled
//!   in the same command buffer; into shared and private memory, and with each color in a buffer
//!   of its own; once and forty times.
//!
//! # Why this family is safe
//!
//! Draws of one column of 2 pixels each, at most 41 a command buffer, and copies of at most 128
//! bytes inside their buffers.

use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("copies-between-the-draws-of-one-target", copies)]
}

const FIXTURE: &str = "shader_programs/attachment_texels";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
/// The slots of a buffer of colors, and the bytes between two of them, which any Mac binds at.
const SLOTS: u64 = 4;
const SLOT: u64 = 256;

/// The buffers a row's copies are between.
#[derive(Clone, Copy)]
enum Of {
    /// Colors the host wrote, a different one in each slot.
    Source,
    /// The buffer the draws read, whose slots hold others at first.
    Drawn,
}

/// One encoder of a row.
#[derive(Clone, Copy)]
enum Piece {
    /// A render encoder that loads the target and draws the next column in the color of a slot.
    Draw(u64),
    /// A blit encoder's copy of `length` bytes: from a buffer's slot and byte, to a slot and byte
    /// of the buffer the draws read.
    Copied(Of, [u64; 2], [u64; 2], u64),
    /// A blit encoder's fill of a slot of the source.
    Fill(u64, u8),
}

use Of::{Drawn, Source};
use Piece::{Copied, Draw, Fill};

const ROWS: [(&str, &[Piece]); 10] = [
    (
        "slots-no-draw-read",
        &[
            Draw(0),
            Copied(Source, [0, 0], [1, 0], 16),
            Draw(1),
            Copied(Source, [1, 0], [2, 0], 16),
            Draw(2),
            Draw(0),
        ],
    ),
    (
        "the-slot-a-draw-read",
        &[
            Draw(0),
            Copied(Source, [0, 0], [0, 0], 16),
            Draw(0),
            Copied(Source, [1, 0], [0, 0], 16),
            Draw(0),
        ],
    ),
    (
        "a-slot-another-copy-wrote",
        &[
            Draw(0),
            Copied(Source, [0, 0], [1, 0], 16),
            Copied(Drawn, [1, 0], [2, 0], 16),
            Draw(2),
            Copied(Drawn, [2, 0], [3, 0], 16),
            Draw(3),
        ],
    ),
    (
        "one-slot-twice",
        &[
            Draw(0),
            Copied(Source, [0, 0], [1, 0], 16),
            Copied(Source, [1, 0], [1, 0], 16),
            Draw(1),
        ],
    ),
    (
        "the-slot-a-copy-read",
        &[
            Draw(0),
            Copied(Drawn, [1, 0], [2, 0], 16),
            Copied(Source, [2, 0], [1, 0], 16),
            Draw(1),
            Draw(2),
        ],
    ),
    (
        "halves-of-a-slot",
        &[
            Draw(0),
            Copied(Source, [0, 0], [1, 0], 8),
            Copied(Source, [1, 8], [1, 8], 8),
            Draw(1),
            Copied(Source, [2, 0], [0, 4], 4),
            Draw(0),
        ],
    ),
    (
        "beside-what-a-draw-read",
        &[
            Draw(0),
            Copied(Source, [0, 0], [0, 16], 64),
            Copied(Drawn, [0, 16], [1, 0], 16),
            Draw(0),
            Draw(1),
        ],
    ),
    (
        "from-what-a-draw-read",
        &[
            Draw(1),
            Copied(Drawn, [1, 0], [2, 0], 16),
            Draw(2),
            Copied(Source, [0, 0], [1, 0], 16),
            Draw(1),
        ],
    ),
    (
        "from-what-was-filled-before",
        &[
            Fill(0, 0x3e),
            Draw(0),
            Copied(Source, [0, 0], [1, 0], 16),
            Draw(1),
        ],
    ),
    (
        "filled-between",
        &[
            Draw(0),
            Fill(1, 0x3e),
            Copied(Source, [1, 0], [1, 0], 16),
            Draw(1),
            Copied(Source, [0, 0], [2, 0], 128),
            Draw(2),
        ],
    ),
];

/// `SLOTS` slots of a color each, the first of the seed.
fn colors(seed: u32) -> Vec<f32> {
    let mut held = vec![0.0; (SLOTS * SLOT / 4) as usize];
    for (at, slot) in (0u32..).zip(held.chunks_mut((SLOT / 4) as usize)) {
        for (lane, value) in (0u32..).zip(slot.iter_mut().take(32)) {
            // A multiple of 1/255, which the target holds exactly.
            *value = ((seed + 37 * at + 11 * lane) % 256) as f32 / 255.0;
        }
    }
    held
}

/// Where the colors the draws read are.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    /// In one shared buffer.
    Shared,
    /// In one private buffer.
    Private,
    /// Each slot in a shared buffer of its own, so a copy into one may reach no buffer that a
    /// draw before it did.
    Apart,
}

/// One command buffer of `pieces`, and the target and the slots the draws read after it.
fn run(b: &mut Bench<'_>, pieces: &[Piece], held: Held) -> Result<(), Abort> {
    let private = held == Held::Private;
    let draws = (pieces.iter()).filter(|piece| matches!(piece, Draw(_)));
    let size = [draws.count() as u32, 2];
    let target = b.target(&TargetSpec::read(FORMAT, size))?;
    let source = b.floats(&colors(5))?;
    let length = SLOTS * SLOT;
    let first = b.floats(&colors(90))?;
    let drawn = match private {
        true => b.private(length as usize)?,
        false => first,
    };
    // The buffer of each slot, and the byte the slot starts at in it.
    let mut slots: Vec<(Handle, u64)> = (0..SLOTS).map(|slot| (drawn, slot * SLOT)).collect();
    if held == Held::Apart {
        for (slot, held) in (slots.iter_mut()).zip(colors(90).chunks((SLOT / 4) as usize)) {
            *slot = (b.floats(held)?, 0);
        }
    }
    let slot_of = |slot: u64| slots[slot as usize];
    let corners = b.floats(&[-1.0, -1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0])?;
    let state = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new("at_box", "at_color", &state);
    let pipeline = b.pipeline(FIXTURE, &spec)?;
    let copy = |from: Handle, from_offset, into, into_offset, length| RenderWork::CopyBuffer {
        from,
        from_offset,
        into,
        into_offset,
        length,
    };
    if private {
        b.render(&[copy(first, 0, drawn, 0, length)])?;
    }
    let clear = PassColor::cleared(target, [0.0; 4]);
    let mut work = vec![RenderWork::Pass(RenderPass::clearing(vec![clear]))];
    let mut column = 0;
    for piece in pieces {
        work.push(match *piece {
            Draw(slot) => {
                let (buffer, offset) = slot_of(slot);
                let steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(corners, 0),
                    RenderStep::FragmentBuffer {
                        buffer,
                        offset,
                        index: 0,
                    },
                    RenderStep::Scissor(ScissorBox::new(column, 0, 1, 2)),
                    draw(PrimitiveType::TriangleStrip, 4),
                ];
                column += 1;
                let pass = RenderPass::clearing(vec![PassColor::loaded(target)]);
                RenderWork::Pass(pass.drawing(steps))
            }
            Copied(of, [from, at], [into, place], length) => {
                let (from, start) = match of {
                    Source => (source, from * SLOT),
                    Drawn => slot_of(from),
                };
                let (into, end) = slot_of(into);
                copy(from, start + at, into, end + place, length)
            }
            Fill(slot, value) => RenderWork::FillBuffer {
                buffer: source,
                offset: slot * SLOT,
                length: 16,
                value,
            },
        });
    }
    b.render(&work)?;
    b.shows_texels("drawn", target, size, Element::U8, 4)?;
    if private {
        b.render(&[copy(drawn, 0, first, 0, length)])?;
    }
    let mut ends = Vec::new();
    for (buffer, offset) in slots {
        let buffer = if private { first } else { buffer };
        let bytes = b.read(buffer, (offset + SLOT) as usize)?;
        ends.extend_from_slice(&bytes[offset as usize..][..128]);
    }
    b.shows("the buffer", ends, Element::F32, 32);
    Ok(())
}

fn copies(b: &mut Bench<'_>) {
    for (storage, held) in [
        ("shared", Held::Shared),
        ("private", Held::Private),
        ("each-in-its-own", Held::Apart),
    ] {
        for (name, pieces) in ROWS {
            b.row(&format!("{storage}/{name}"), |b| run(b, pieces, held));
        }
        b.row(&format!("{storage}/forty-times"), |b| {
            let mut pieces = vec![Draw(0)];
            for at in 0..40 {
                // A lane more of the source each time, into the slot after the one drawn last.
                pieces.push(Copied(
                    Source,
                    [at % 4, 4 * (at % 8)],
                    [(at + 1) % 4, 0],
                    16,
                ));
                pieces.push(Draw((at + 1) % 4));
            }
            run(b, &pieces, held)
        });
    }
}

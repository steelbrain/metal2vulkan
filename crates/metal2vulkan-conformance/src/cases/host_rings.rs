//! One buffer the host fills part by part for the next command buffer while the ones before, which read
//! its other parts, are still to run: what a program that keeps a ring for its frames' vertices,
//! constants, indices, texels and arguments does. The host writes a part again only once every command
//! buffer that uses it has completed.
//!
//! - `frames-drawn-from-one-ring`: corners, colours, indices and an indirect draw's arguments, of a
//!   shared and of a managed buffer, twice round.
//! - `texture-over-a-ring`: the rows of a texture over the buffer, drawn a band a frame.
//! - `uploads-through-one-ring`: texels copied from the ring into parts of a texture that each frame
//!   draws.
//! - `results-beside-what-the-host-writes`: a kernel adds to the words the host wrote and to a total
//!   that every command buffer before added to, both in the ring.
//!
//! Every colour is a code of its format and every edge lies between pixels, so no answer rests on how a
//! GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word or a rectangle, over textures of 32 by 16
//! texels. The host writes no byte a command buffer in flight uses, and no index names a vertex past
//! the rectangle's six.

use super::frame_steps::{corners_of, over_words, plain, CORNERS};
use super::frame_targets::{drawing, pass};
use super::surface_composites::{read, shows, FORMAT, LENGTH, ROW, SIZE};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, OverBuffer, PassColor, Queued, RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{IndexType, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("frames-drawn-from-one-ring", drawn),
        Scene::new("texture-over-a-ring", over),
        Scene::new("uploads-through-one-ring", uploads),
        Scene::new("results-beside-what-the-host-writes", results),
    ]
}

/// Command buffers in flight at once, and how often the ring is gone round.
const FRAMES: u32 = 6;
const LAPS: u32 = 2;

/// The place of each thing a frame's part of the ring holds, a multiple of every offset Metal asks for.
const PLACE: u32 = 256;

type Made = fn(&mut Bench<'_>, u32) -> Result<Handle, Abort>;

const RINGS: [(&str, Made); 2] = [
    ("shared", |b, length| b.zeroed(length as usize)),
    ("managed", |b, length| b.managed(&vec![0; length as usize])),
];

/// A frame of the program: its number, and its part of the ring.
fn laps(
    b: &mut Bench<'_>,
    mut frame: impl FnMut(&mut Bench<'_>, u32, u32) -> Result<Vec<RenderWork>, Abort>,
) -> Result<(), Abort> {
    for lap in 0..LAPS {
        let mut queued = Vec::new();
        for part in 0..FRAMES {
            let work = frame(b, lap * FRAMES + part, part)?;
            queued.push(Queued { other: false, work });
        }
        b.render_as_encoded(&queued)?;
    }
    Ok(())
}

/// The load of `texture`, or its clear by frame 0.
fn onto(texture: Handle, frame: u32) -> PassColor {
    match frame {
        0 => PassColor::cleared(texture, [0.0; 4]),
        _ => PassColor::loaded(texture),
    }
}

/// Texels of frame `frame`, opaque: one a word.
fn texels(frame: u32, count: u32) -> impl Iterator<Item = u32> {
    (0..count).map(move |n| 0xff00_0000 | (n.wrapping_mul(0x0003_0507 * (frame + 3)) & 0x00ff_ffff))
}

fn bytes_of(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn drawn(b: &mut Bench<'_>) {
    const DRAWS: u32 = 3;
    /// Corners and a colour for each draw, then the indices and the arguments.
    const PART: u32 = (2 * DRAWS + 2) * PLACE;
    const INDICES: u32 = 2 * DRAWS * PLACE;
    const ARGUMENTS: u32 = INDICES + PLACE;
    for (name, make) in RINGS {
        b.row(name, |b| {
            let ring = make(b, FRAMES * PART)?;
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let solid = plain(b, "tob_solid", ColorState::new(FORMAT))?;
            let mut left = Vec::new();
            laps(b, |b, frame, part| {
                let base = part * PART;
                let mut bytes = vec![0; PART as usize];
                let mut put = |at: u32, values: Vec<u8>| {
                    bytes[at as usize..at as usize + values.len()].copy_from_slice(&values);
                };
                let mut steps = vec![RenderStep::Pipeline(solid)];
                for at in 0..DRAWS {
                    let n = frame * DRAWS + at;
                    let corners = corners_of([n * 5 % 24, n * 3 % 12], [8, 4]);
                    put(at * PLACE, bytes_of(corners.map(f32::to_bits)));
                    let code = |k: u32| ((n * k + 1) % 6 * 51) as f32 / 255.0;
                    let color = [code(1), code(5), code(2), 1.0];
                    put((DRAWS + at) * PLACE, bytes_of(color.map(f32::to_bits)));
                    steps.extend([
                        RenderStep::VertexBuffer {
                            buffer: ring,
                            offset: (base + at * PLACE).into(),
                            index: 0,
                        },
                        RenderStep::FragmentBuffer {
                            buffer: ring,
                            offset: (base + (DRAWS + at) * PLACE).into(),
                            index: 0,
                        },
                        match at {
                            0 => RenderStep::DrawIndirect {
                                primitive: PrimitiveType::Triangle,
                                arguments: ring,
                                offset: (base + ARGUMENTS).into(),
                            },
                            1 => RenderStep::DrawIndexed {
                                primitive: PrimitiveType::Triangle,
                                count: 6,
                                index_type: IndexType::UInt16,
                                indices: ring,
                                offset: (base + INDICES).into(),
                                instances: 1,
                                base_vertex: 0,
                                base_instance: 0,
                            },
                            _ => RenderStep::DrawIndexedIndirect {
                                primitive: PrimitiveType::Triangle,
                                index_type: IndexType::UInt16,
                                indices: ring,
                                index_offset: (base + INDICES + PLACE / 2).into(),
                                arguments: ring,
                                offset: (base + ARGUMENTS + 32).into(),
                            },
                        },
                    ]);
                }
                // Six of the rectangle's vertices, or its first or last three alone.
                let shown = [6, 3, 6, 3, 3][frame as usize % 5];
                let order = |by: u32| (0..6).map(move |k| ((k + by) % 6) as u16);
                let indices = |by| order(by).flat_map(u16::to_le_bytes).collect();
                put(INDICES, indices(3 * (frame % 2)));
                put(INDICES + PLACE / 2, indices(3 * (frame / 2 % 2)));
                put(ARGUMENTS, bytes_of([shown, 1, 0, 0]));
                put(ARGUMENTS + 32, bytes_of([9 - shown, 1, 0, 0, 0]));
                let into = b.zeroed(LENGTH)?;
                left.push(into);
                Ok(vec![
                    RenderWork::ModifyBuffer {
                        buffer: ring,
                        offset: base.into(),
                        bytes,
                    },
                    pass(vec![onto(screen, frame)], None, steps),
                    read(screen, into),
                ])
            })?;
            for (frame, into) in left.into_iter().enumerate() {
                shows(b, &format!("frame-{frame}"), into)?;
            }
            Ok(())
        });
    }
}

fn over(b: &mut Bench<'_>) {
    const BAND: u32 = 3;
    const HEIGHT: u32 = FRAMES * BAND;
    for (name, make) in RINGS {
        b.row(name, |b| {
            let ring = make(b, HEIGHT * PLACE)?;
            let backing = OverBuffer::new(ring, 0, PLACE.into(), ROW.into());
            let size = [SIZE[0], HEIGHT];
            let texture = b.target(&TargetSpec::read(FORMAT, size).over_buffer(backing))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
            let corners = b.floats(&CORNERS)?;
            let mut left = Vec::new();
            laps(b, |b, frame, part| {
                let mut work = Vec::new();
                let row = part * BAND;
                for (line, texels) in texels(frame, SIZE[0] * BAND)
                    .collect::<Vec<_>>()
                    .chunks(SIZE[0] as usize)
                    .enumerate()
                {
                    work.push(RenderWork::ModifyBuffer {
                        buffer: ring,
                        offset: u64::from((row + line as u32) * PLACE),
                        bytes: bytes_of(texels.iter().copied()),
                    });
                }
                // The band's rows that lie on the screen.
                let seen = BAND.min(SIZE[1] - row);
                let band = ScissorBox::new(
                    (frame % 4).into(),
                    row.into(),
                    (SIZE[0] - 5).into(),
                    seen.into(),
                );
                let steps = drawing((reads, corners), texture, band);
                work.push(pass(vec![onto(screen, frame)], None, steps));
                let into = b.zeroed(LENGTH)?;
                work.push(read(screen, into));
                left.push(into);
                Ok(work)
            })?;
            for (frame, into) in left.into_iter().enumerate() {
                shows(b, &format!("frame-{frame}"), into)?;
            }
            Ok(())
        });
    }
}

fn uploads(b: &mut Bench<'_>) {
    const SIDES: [u32; 2] = [16, 8];
    /// Two pictures a frame, their rows 64 bytes long.
    const EACH: u32 = 4 * SIDES[0] * SIDES[1];
    for (name, make) in RINGS {
        b.row(name, |b| {
            let ring = make(b, 2 * EACH * FRAMES)?;
            let texture = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
            let corners = b.floats(&CORNERS)?;
            let clear = pass(
                vec![PassColor::cleared(texture, [0.0, 0.0, 1.0, 1.0])],
                None,
                Vec::new(),
            );
            b.render(&[clear])?;
            let mut left = Vec::new();
            laps(b, |b, frame, part| {
                let base = 2 * EACH * part;
                let mut work = vec![RenderWork::ModifyBuffer {
                    buffer: ring,
                    offset: base.into(),
                    bytes: bytes_of(texels(frame, 2 * EACH / 4)),
                }];
                for at in 0..2 {
                    let n = 2 * frame + at;
                    work.push(RenderWork::WriteTextureAt {
                        from: ring,
                        offset: (base + at * EACH).into(),
                        row_pitch: 4 * SIDES[0],
                        size: SIDES,
                        texture,
                        origin: [n * 7 % 17, n * 5 % 9],
                    });
                }
                let whole = ScissorBox::new(0, 0, SIZE[0].into(), SIZE[1].into());
                let steps = drawing((reads, corners), texture, whole);
                work.push(pass(vec![onto(screen, frame)], None, steps));
                let into = b.zeroed(LENGTH)?;
                work.push(read(screen, into));
                left.push(into);
                Ok(work)
            })?;
            for (frame, into) in left.into_iter().enumerate() {
                shows(b, &format!("frame-{frame}"), into)?;
            }
            Ok(())
        });
    }
}

fn results(b: &mut Bench<'_>) {
    const WORDS: u32 = 64;
    const EACH: u32 = 4 * WORDS;
    /// Each part: the words, and what is added to each and to each word of the total.
    const PART: u32 = EACH + PLACE;
    const TOTAL: u32 = FRAMES * PART;
    // The host names no range of a managed buffer whose other parts the GPU writes meanwhile.
    b.row("shared", |b| {
        let ring = b.zeroed((TOTAL + EACH) as usize)?;
        let raises = b.kernel("compute_orders", "raise_words")?;
        let mut left = Vec::new();
        laps(b, |b, frame, part| {
            let base = part * PART;
            let by = 0x0001_0101 * (frame + 1);
            let words = (0..WORDS).map(|n| n.wrapping_mul(0x0101_0011 + frame));
            let mut bytes = bytes_of(words);
            bytes.extend(by.to_le_bytes());
            let by = (ring, u64::from(base + EACH));
            let [words, total] = [b.zeroed(EACH as usize)?, b.zeroed(EACH as usize)?];
            left.push((words, total));
            let kept = |from: u32, into| RenderWork::CopyBuffer {
                from: ring,
                from_offset: from.into(),
                into,
                into_offset: 0,
                length: EACH.into(),
            };
            Ok(vec![
                RenderWork::ModifyBuffer {
                    buffer: ring,
                    offset: base.into(),
                    bytes,
                },
                over_words(raises, vec![(ring, base.into()), by], WORDS),
                over_words(raises, vec![(ring, TOTAL.into()), by], WORDS),
                kept(base, words),
                kept(TOTAL, total),
            ])
        })?;
        for (frame, (words, total)) in left.into_iter().enumerate() {
            for (name, buffer) in [("words", words), ("total", total)] {
                let bytes = b.read(buffer, EACH as usize)?;
                b.shows(&format!("frame-{frame}/{name}"), bytes, Element::U32, 8);
            }
        }
        Ok(())
    });
}

//! A texture over a buffer used by turns as the texture and as the buffer, with nothing stated
//! between the two.
//!
//! - `buffer-and-the-texture-over-it-by-turns`: a kernel, a fill and a blit write the buffer, a
//!   draw, a kernel, a copy and a clear write the texture, and each is read through the other: by a
//!   draw, a kernel, a blend and a blit; in one command buffer, and in a command buffer for each
//!   step. The buffer is copied out whole, the bytes between the rows included.
//! - `texels-drawn-then-bound-as-vertices`: a rectangle's corners and its colour written as two
//!   texels by a draw, a kernel, a blit and a copy, and drawn from the buffer they lie in.
//!
//! Each over a buffer of Shared, Private and Managed storage. Every channel is 0, 1 or 2, and every
//! edge lies between pixels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word or a texel, or two triangles over the
//! target. A texture's rows lie inside its buffer, and so does every word a kernel writes.

use super::color_hand_overs::{
    apart, Held, Left, Picture, Use, Writer, AFTER, BEFORE, FORMS, SIZE,
};
use super::frame_steps::{filled, over_words, CORNERS};
use super::frame_targets::pass;
use super::surface_composites::FIXTURE;
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, OverBuffer, PassColor, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("buffer-and-the-texture-over-it-by-turns", by_turns),
        Scene::new("texels-drawn-then-bound-as-vertices", vertices),
    ]
}

/// The bytes from a row to the next, more than a row of any format here takes.
const PITCH: u32 = 512;

/// The storage modes a buffer has.
const STORAGES: [(&str, Storage); 3] = [
    ("shared", Storage::Shared),
    ("private", Storage::Private),
    ("managed", Storage::Managed),
];

#[derive(Clone, Copy)]
enum Storage {
    Shared,
    Private,
    Managed,
}

impl Storage {
    /// A buffer of `length` bytes, 0xa5 each but where the host reaches none.
    fn buffer(self, b: &mut Bench<'_>, length: u32) -> Result<Handle, Abort> {
        let bytes = vec![0xa5; length as usize];
        match self {
            Self::Shared => b.buffer(&bytes),
            Self::Private => b.private(bytes.len()),
            Self::Managed => b.managed(&bytes),
        }
    }
}

const LENGTH: u32 = PITCH * SIZE[1];

/// The bytes of the whole buffer whose texture holds `picture`, `between` in those behind each row.
fn laid(held: &Held, picture: &Picture, between: u8) -> Vec<u8> {
    let mut bytes = vec![between; LENGTH as usize];
    let rows = held.encoded(picture);
    for (into, row) in (bytes.chunks_mut(PITCH as usize)).zip(rows.chunks(held.row() as usize)) {
        into[..row.len()].copy_from_slice(row);
    }
    bytes
}

/// What a step leaves for the host.
enum Seen {
    Of(Left),
    Whole(Handle),
}

fn by_turns(b: &mut Bench<'_>) {
    for (storage_name, storage) in STORAGES {
        for form in &FORMS[..3] {
            for (name, each_apart) in [("in-one-command-buffer", false), ("in-one-each", true)] {
                b.row(&format!("{storage_name}/{}/{name}", form.name), |b| {
                    let backing = storage.buffer(b, LENGTH)?;
                    let row = SIZE[0] * form.texel;
                    let over = OverBuffer::new(backing, 0, PITCH.into(), row.into());
                    let spec = TargetSpec::read(form.format, SIZE).written();
                    let held = Held {
                        form: *form,
                        size: SIZE,
                        texture: b.target(&spec.over_buffer(over))?,
                        place: AttachmentPlace::BASE,
                    };
                    let copies = b.kernel("compute_orders", "copy_words")?;
                    let words =
                        |from, into| over_words(copies, vec![(from, 0), (into, 0)], LENGTH / 4);
                    let blit = |from, into| RenderWork::CopyBuffer {
                        from,
                        from_offset: 0,
                        into,
                        into_offset: 0,
                        length: LENGTH.into(),
                    };
                    let mut pieces: Vec<Vec<RenderWork>> = Vec::new();
                    let mut seen = Vec::new();

                    // The buffer written by a kernel, the texture read by a draw.
                    let from = b.buffer(&laid(&held, &BEFORE, 0x11))?;
                    pieces.push(vec![words(from, backing)]);
                    let (reads, left) = held.used(b, Use::Read)?;
                    pieces.push(vec![reads]);
                    seen.push(Seen::Of(left));
                    // The texture blended over, the buffer read by a kernel.
                    pieces.push(vec![held.blended(b)?]);
                    let into = b.zeroed(LENGTH as usize)?;
                    pieces.push(vec![words(backing, into)]);
                    seen.push(Seen::Whole(into));
                    // Three rows of the buffer filled, the texture read by a kernel.
                    pieces.push(vec![RenderWork::FillBuffer {
                        buffer: backing,
                        offset: u64::from(2 * PITCH),
                        length: u64::from(3 * PITCH),
                        value: 0,
                    }]);
                    let (reads, left) = held.used(b, Use::Kernel)?;
                    pieces.push(vec![reads]);
                    seen.push(Seen::Of(left));
                    // The texture written by a copy, a kernel and a clear, the buffer read by a blit
                    // or a kernel.
                    for (writer, picture, by_blit) in [
                        (Writer::Copy, &AFTER, true),
                        (Writer::Kernel, &BEFORE, true),
                        (Writer::Clear, &AFTER, false),
                    ] {
                        pieces.push(held.written(b, writer, picture)?);
                        let into = b.zeroed(LENGTH as usize)?;
                        pieces.push(vec![match by_blit {
                            true => blit(backing, into),
                            false => words(backing, into),
                        }]);
                        seen.push(Seen::Whole(into));
                    }
                    // The buffer written by a blit, the texture blended over and copied out.
                    let from = b.buffer(&laid(&held, &AFTER, 0x22))?;
                    pieces.push(vec![blit(from, backing)]);
                    pieces.push(vec![held.blended(b)?]);
                    let (copies_out, left) = held.used(b, Use::CopyOut)?;
                    pieces.push(vec![copies_out]);
                    seen.push(Seen::Of(left));
                    match each_apart {
                        true => apart(b, pieces)?,
                        false => b.render(&pieces.concat())?,
                    }
                    for (step, seen) in seen.into_iter().enumerate() {
                        let name = format!("step-{step}");
                        match seen {
                            Seen::Of(left) => held.shows(b, &name, left)?,
                            Seen::Whole(into) => {
                                let bytes = b.read(into, LENGTH as usize)?;
                                b.shows(&name, bytes, Element::U8, PITCH);
                            }
                        }
                    }
                    Ok(())
                });
            }
        }
    }
}

fn vertices(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA32Float;
    /// Two texels of a row of 17: the corners in the first, the colour 256 bytes on.
    const ROW: [u32; 2] = [17, 1];
    const COLOR: u32 = 16;
    const SCREEN: PixelFormat = PixelFormat::RGBA8Unorm;
    let turns = [
        ([-0.875, -0.75, 0.0, 0.5], [1.0, 0.0, 0.0, 1.0]),
        ([-0.25, -0.5, 0.75, 0.25], [0.0, 1.0, 0.0, 1.0]),
        ([0.125, 0.25, 0.625, 1.0], [0.0, 0.0, 1.0, 1.0]),
        ([-0.625, 0.0, 0.5, 0.75], [1.0, 1.0, 0.0, 1.0]),
    ];
    for (storage_name, storage) in STORAGES {
        for (name, each_apart) in [("in-one-command-buffer", false), ("in-one-each", true)] {
            b.row(&format!("{storage_name}/{name}"), |b| {
                let backing = storage.buffer(b, PITCH)?;
                let over = OverBuffer::new(backing, 0, PITCH.into(), (16 * ROW[0]).into());
                let spec = TargetSpec::read(FORMAT, ROW).written().over_buffer(over);
                let texture = b.target(&spec)?;
                let colors = [Some(ColorState::new(FORMAT))];
                let writes = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                let writes = b.pipeline(FIXTURE, &writes)?;
                let colors = [Some(ColorState::new(SCREEN))];
                let draws = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
                let draws = b.pipeline(FIXTURE, &draws)?;
                let whole = b.floats(&CORNERS)?;
                let screen = b.target(&TargetSpec::read(SCREEN, SIZE))?;
                let mut pieces = Vec::new();
                for (turn, (corners, color)) in turns.into_iter().enumerate() {
                    let mut texels = vec![0.0f32; 4 * ROW[0] as usize];
                    texels[..4].copy_from_slice(&corners);
                    texels[4 * COLOR as usize..].copy_from_slice(&color);
                    let laid = b.floats(&texels)?;
                    let upload = |texture| RenderWork::WriteTexture {
                        from: laid,
                        offset: 0,
                        row_pitch: 16 * ROW[0],
                        size: ROW,
                        texture,
                    };
                    pieces.push(match turn {
                        0 => {
                            let mut steps = vec![
                                RenderStep::Pipeline(writes),
                                RenderStep::vertex_buffer(whole, 0),
                            ];
                            steps.extend(filled(b, corners, ScissorBox::new(0, 0, 1, 1))?);
                            let at = ScissorBox::new(COLOR.into(), 0, 1, 1);
                            steps.extend(filled(b, color, at)?);
                            let held = PassColor::cleared(texture, [0.0; 4]);
                            vec![pass(vec![held], None, steps)]
                        }
                        1 => vec![RenderWork::Dispatch(Dispatch {
                            pipeline: b.kernel("examples/texel_rows", "rows_write")?,
                            buffers: vec![(laid, 0), (b.words(&[ROW[0]])?, 0)],
                            textures: vec![texture],
                            grid: [ROW[0], 1, 1],
                            threads: [4, 1, 1],
                        })],
                        2 => vec![upload(texture)],
                        _ => {
                            let from = b.target(&TargetSpec::read(FORMAT, ROW))?;
                            vec![
                                upload(from),
                                RenderWork::CopyTexture {
                                    from,
                                    from_origin: [0, 0],
                                    size: ROW,
                                    into: texture,
                                    into_origin: [0, 0],
                                },
                            ]
                        }
                    });
                    let steps = vec![
                        RenderStep::Pipeline(draws),
                        RenderStep::vertex_buffer(backing, 0),
                        RenderStep::FragmentBuffer {
                            buffer: backing,
                            offset: u64::from(16 * COLOR),
                            index: 0,
                        },
                        draw(PrimitiveType::Triangle, 6),
                    ];
                    let color = match turn {
                        0 => PassColor::cleared(screen, [0.0; 4]),
                        _ => PassColor::loaded(screen),
                    };
                    pieces.push(vec![pass(vec![color], None, steps)]);
                }
                match each_apart {
                    true => apart(b, pieces)?,
                    false => b.render(&pieces.concat())?,
                }
                b.shows_texels("screen", screen, SIZE, Element::U8, 4)
            });
        }
    }
}

//! A texture over a buffer used by turns as the texture and as the buffer, with nothing stated
//! between the two.
//!
//! - `buffer-and-the-texture-over-it-by-turns`: a kernel, a fill and a blit write the buffer, a
//!   draw, a kernel, a copy and a clear write the texture, and each is read through the other: by a
//!   draw, a kernel, a blend and a blit; in one command buffer, and in a command buffer for each
//!   step. The buffer is copied out whole, the bytes between the rows included.
//! - `texels-drawn-then-bound-as-vertices`: a rectangle's corners and its colour written as two
//!   texels by a draw, a kernel, a blit and a copy, and drawn from the buffer they lie in.
//! - `two-textures-over-one-buffer`: two textures over the same rows of a buffer, and over its two
//!   halves, written and read by turns, and the buffer read and written between them.
//! - `texture-over-a-buffer-let-go-after-its-writes`: a texture written, then let go of before the
//!   buffer under it is read, in the same command buffer and in the next, and another made over the
//!   same bytes.
//!
//! - `rows-of-one-buffer-copied-at-another-pitch`: two textures over the same bytes, whose rows are
//!   256 and 512 bytes apart, copied into each other a texel aside, and a region of the buffer at
//!   the second pitch copied into the first and out of it: each row lands on others the copy reads,
//!   and holds what those held before it.
//! - `target-read-through-another-over-its-rows`: two textures over the same rows of a buffer, one
//!   rendered while its draw reads, through the other, texels that no draw of the pass writes.
//!
//! The others each over a buffer of Shared, Private and Managed storage. Every channel is 0, 1 or 2, and every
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
use super::one_pass_limits::read_left;
use super::surface_composites::FIXTURE;
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, OverBuffer, PassColor, Plane, ReadAt, Released,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{Over, TextureRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("buffer-and-the-texture-over-it-by-turns", by_turns),
        Scene::new("texels-drawn-then-bound-as-vertices", vertices),
        Scene::new("two-textures-over-one-buffer", two_textures),
        Scene::new("texture-over-a-buffer-let-go-after-its-writes", let_go_of),
        Scene::new("rows-of-one-buffer-copied-at-another-pitch", pitches),
        Scene::new("target-read-through-another-over-its-rows", through_another),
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

/// A texture of the first form over `backing`'s bytes from `offset` on.
fn placed(b: &mut Bench<'_>, backing: Handle, offset: u32) -> Result<Held, Abort> {
    let form = FORMS[0];
    let row = SIZE[0] * form.texel;
    let over = OverBuffer::new(backing, offset.into(), PITCH.into(), row.into());
    let spec = TargetSpec::read(form.format, SIZE).written();
    Ok(Held {
        form,
        size: SIZE,
        texture: b.target(&spec.over_buffer(over))?,
        place: AttachmentPlace::BASE,
    })
}

fn copied(from: Handle, into: Handle, length: u32) -> RenderWork {
    RenderWork::CopyBuffer {
        from,
        from_offset: 0,
        into,
        into_offset: 0,
        length: length.into(),
    }
}

/// Emit at `name` the texels of each row of `length` bytes of `buffer`, and the word behind them.
fn shows_rows(b: &mut Bench<'_>, name: &str, buffer: Handle, length: u32) -> Result<(), Abort> {
    let row = SIZE[0] * FORMS[0].texel + 4;
    let bytes = b.read(buffer, length as usize)?;
    let rows = bytes.chunks(PITCH as usize);
    let texels = rows.flat_map(|bytes| bytes.iter().take(row as usize));
    b.shows(name, texels.copied().collect(), Element::U32, row);
    Ok(())
}

fn two_textures(b: &mut Bench<'_>) {
    const BOTH: u32 = 2 * LENGTH;
    for (storage_name, storage) in STORAGES {
        for (place_name, second) in [("the-same-rows", 0), ("a-half-each", LENGTH)] {
            for (name, each_apart) in [("in-one-command-buffer", false), ("in-one-each", true)] {
                b.row(&format!("{storage_name}/{place_name}/{name}"), |b| {
                    let backing = storage.buffer(b, BOTH)?;
                    let blank = b.zeroed(BOTH as usize)?;
                    let copies = b.kernel("compute_orders", "copy_words")?;
                    let textures = [placed(b, backing, 0)?, placed(b, backing, second)?];
                    let [one, other] = &textures;
                    let mut pieces = vec![vec![copied(blank, backing, BOTH)]];
                    let mut seen = Vec::new();
                    let mut read = |b: &mut Bench<'_>, pieces: &mut Vec<_>, of: usize, use_| {
                        let held = textures[of];
                        let (reads, left) = held.used(b, use_)?;
                        pieces.push(vec![reads]);
                        seen.push((of, left));
                        Ok::<(), Abort>(())
                    };
                    pieces.push(one.written(b, Writer::Draw, &BEFORE)?);
                    read(b, &mut pieces, 1, Use::Kernel)?;
                    pieces.push(other.written(b, Writer::Kernel, &AFTER)?);
                    read(b, &mut pieces, 0, Use::Read)?;
                    // The buffer whole, by a blit, behind both.
                    let whole = b.zeroed(BOTH as usize)?;
                    pieces.push(vec![copied(backing, whole, BOTH)]);
                    // Its middle filled, the last rows of the one and the first of the other.
                    pieces.push(vec![RenderWork::FillBuffer {
                        buffer: backing,
                        offset: u64::from(LENGTH - 3 * PITCH),
                        length: u64::from(6 * PITCH),
                        value: 0,
                    }]);
                    read(b, &mut pieces, 0, Use::Kernel)?;
                    pieces.push(vec![other.blended(b)?]);
                    read(b, &mut pieces, 0, Use::CopyOut)?;
                    pieces.push(one.written(b, Writer::Copy, &BEFORE)?);
                    pieces.push(other.written(b, Writer::Clear, &AFTER)?);
                    let words = b.zeroed(BOTH as usize)?;
                    pieces.push(vec![over_words(
                        copies,
                        vec![(backing, 0), (words, 0)],
                        BOTH / 4,
                    )]);
                    match each_apart {
                        true => apart(b, pieces)?,
                        false => b.render(&pieces.concat())?,
                    }
                    for (step, (of, left)) in seen.into_iter().enumerate() {
                        textures[of].shows(b, &format!("read-{step}"), left)?;
                    }
                    for (name, into) in [("copied whole", whole), ("read whole", words)] {
                        shows_rows(b, name, into, BOTH)?;
                    }
                    Ok(())
                });
            }
        }
    }
}

/// How the pieces of a row go: in one command buffer, in one each that are committed together, or in
/// one each that is waited for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Going {
    Together,
    Apart,
    Waited,
}

fn let_go_of(b: &mut Bench<'_>) {
    for (storage_name, storage) in STORAGES {
        for (writer_name, writer) in [("drawn", Writer::Draw), ("written", Writer::Kernel)] {
            for (name, going) in [
                ("in-one-command-buffer", Going::Together),
                ("in-one-each", Going::Apart),
                ("let-go-once-it-ran", Going::Waited),
            ] {
                // One command buffer each says no more of a kernel's writes or of private memory.
                if going != Going::Together && (writer_name != "drawn" || storage_name == "private")
                {
                    continue;
                }
                b.row(&format!("{storage_name}/{writer_name}/{name}"), |b| {
                    let backing = storage.buffer(b, LENGTH)?;
                    let blank = b.zeroed(LENGTH as usize)?;
                    let copies = b.kernel("compute_orders", "copy_words")?;
                    let first = placed(b, backing, 0)?;
                    // Made after it, so that no handle but the first's names another object.
                    let again = placed(b, backing, 0)?;
                    let last = placed(b, backing, 0)?;
                    let into = [b.zeroed(LENGTH as usize)?, b.zeroed(LENGTH as usize)?];
                    let elsewhere = b.zeroed(LENGTH as usize)?;
                    let mut pieces = vec![vec![copied(blank, backing, LENGTH)]];
                    let mut held = first.written(b, writer, &AFTER)?;
                    held.push(RenderWork::Release(Released::Texture(first.texture)));
                    pieces.push(held);
                    // Work between the two that reaches neither.
                    pieces.push(vec![copied(blank, elsewhere, LENGTH)]);
                    pieces.push(vec![copied(backing, into[0], LENGTH)]);
                    let mut held = again.written(b, writer, &BEFORE)?;
                    held.push(RenderWork::Release(Released::Texture(again.texture)));
                    pieces.push(held);
                    pieces.push(vec![copied(blank, elsewhere, LENGTH)]);
                    pieces.push(vec![over_words(
                        copies,
                        vec![(backing, 0), (into[1], 0)],
                        LENGTH / 4,
                    )]);
                    let (reads, left) = last.used(b, Use::Kernel)?;
                    pieces.push(vec![reads]);
                    match going {
                        Going::Apart => apart(b, pieces)?,
                        Going::Together => b.render(&pieces.concat())?,
                        Going::Waited => {
                            // A texture goes once the work that wrote it has ended.
                            let mut ended = None;
                            for mut piece in pieces {
                                let goes =
                                    piece.pop_if(|work| matches!(work, RenderWork::Release(_)));
                                piece.splice(..0, ended);
                                b.render(&piece)?;
                                ended = goes;
                            }
                        }
                    }
                    for (name, into) in ["copied", "read"].into_iter().zip(into) {
                        shows_rows(b, name, into, LENGTH)?;
                    }
                    last.shows(b, "through another", left)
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

fn pitches(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::R32Uint;
    /// The bytes between the rows of either texture, and its size; the first one's rows are full.
    const NARROW: (u32, [u32; 2]) = (256, [64, 12]);
    const WIDE: (u32, [u32; 2]) = (512, [80, 6]);
    const REGION: [u32; 2] = [64, 6];
    const BYTES: u32 = 4096;
    #[derive(Clone, Copy)]
    enum Way {
        TextureIntoTexture,
        TextureOutOfTexture,
        BufferIntoTexture,
        TextureIntoBuffer,
    }
    for (name, way) in [
        ("into-the-wide-texture", Way::TextureIntoTexture),
        ("into-the-narrow-texture", Way::TextureOutOfTexture),
        ("from-the-buffer", Way::BufferIntoTexture),
        ("into-the-buffer", Way::TextureIntoBuffer),
    ] {
        b.row(name, |b| {
            let words: Vec<u32> = (0..BYTES / 4).map(|at| at * 0x0001_0203 + 1).collect();
            let bytes = b.words(&words)?;
            let mut over = |(pitch, [width, height]): (u32, [u32; 2])| {
                let mut request = TextureRequest::read_2d(FORMAT.as_raw(), width, height)
                    .used(TextureUsage::SHADER_READ);
                request.over = Some(Over::Buffer {
                    buffer: bytes,
                    offset: 0,
                    bytes_per_row: u64::from(pitch),
                });
                b.texture(&request)
            };
            let (narrow, wide) = (over(NARROW)?, over(WIDE)?);
            // The wide rows' region starts a texel aside.
            let work = match way {
                Way::TextureIntoTexture => RenderWork::CopyTexture {
                    from: narrow,
                    from_origin: [0, 0],
                    size: REGION,
                    into: wide,
                    into_origin: [1, 0],
                },
                Way::TextureOutOfTexture => RenderWork::CopyTexture {
                    from: wide,
                    from_origin: [1, 0],
                    size: REGION,
                    into: narrow,
                    into_origin: [0, 0],
                },
                Way::BufferIntoTexture => RenderWork::WriteTexture {
                    from: bytes,
                    offset: 4,
                    row_pitch: WIDE.0,
                    size: REGION,
                    texture: narrow,
                },
                Way::TextureIntoBuffer => RenderWork::ReadTexture {
                    texture: narrow,
                    into: bytes,
                    offset: 4,
                    row_pitch: WIDE.0,
                    size: REGION,
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                },
            };
            b.render(&[work])?;
            let held = b.read(bytes, BYTES as usize)?;
            b.shows("words", held, Element::U32, 64);
            Ok(())
        });
    }
}

fn through_another(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    // The rows a device lays its own linear image in, so that both textures lie on the buffer.
    const ROWS: [u32; 2] = [64, 8];
    const APART: u32 = 256;
    b.row("eight-texels-to-the-left", |b| {
        let words: Vec<u32> = (0..APART / 4 * ROWS[1])
            .map(|at| 0xff00_0000 | (at * 0x0003_0201))
            .collect();
        let bytes = b.words(&words)?;
        let mut over = || {
            let mut request = TextureRequest::read_2d(FORMAT.as_raw(), ROWS[0], ROWS[1])
                .used(TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET);
            request.over = Some(Over::Buffer {
                buffer: bytes,
                offset: 0,
                bytes_per_row: u64::from(APART),
            });
            b.texture(&request)
        };
        let (target, other) = (over()?, over()?);
        let mut steps = read_left(b, other, &[FORMAT], None)?;
        steps.insert(0, RenderStep::Scissor(ScissorBox::new(32, 0, 8, 8)));
        let pass = RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        let held = b.read(bytes, (APART * ROWS[1]) as usize)?;
        b.shows("rows", held, Element::U8, APART);
        Ok(())
    });
}

//! What a command buffer sees of what the host did before its commit, where it goes ahead of one
//! that was committed before that: two take their places by `enqueue`, and the one behind is
//! committed first, as threads that each commit what they encoded do it.
//!
//! - `host-writes-ahead-of-one-enqueued-first`: the host writes a buffer, of Shared and of Managed
//!   storage, or a texture of each, behind the commit of the one that runs last and ahead of the
//!   commit of the one that runs first. The first copies the bytes out and writes some of them over;
//!   the last copies them out again.
//!
//! Metal runs a queue's command buffers in the order of their places, and none before the one ahead
//! of it is committed, so the host's bytes are whole before either runs, a `didModifyRange:` of them
//! is followed by the commit of the first command buffer that reaches the buffer, and what that one
//! writes comes after them. Each row is six small blits.

use crate::case::Abort;
use crate::render::{Plane, Queued, ReadAt, RenderWork, TargetSpec};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new(
        // Row: none, core Metal
        "host-writes-ahead-of-one-enqueued-first",
        host_writes,
    )]
}

/// The bytes of a buffer, and of a texture's texels: 16 rows of 16 of four bytes.
const LENGTH: u32 = 1024;
const SIZE: [u32; 2] = [16, 16];
const ROW: u32 = 64;

/// The bytes the host writes first, those it writes between the two commits, and those the command
/// buffer that runs first fills a buffer's second half with.
const BEFORE: u8 = 0x21;
const BETWEEN: u8 = 0x43;
const FILLED: u8 = 0x65;

fn host_writes(b: &mut Bench<'_>) {
    for (name, managed) in [("shared", false), ("managed", true)] {
        b.row(&format!("buffer/{name}"), |b| {
            let bytes = [BEFORE; LENGTH as usize];
            let buffer = match managed {
                true => b.managed(&bytes)?,
                false => b.buffer(&bytes)?,
            };
            let out = |into| RenderWork::CopyBuffer {
                from: buffer,
                from_offset: 0,
                into,
                into_offset: 0,
                length: LENGTH.into(),
            };
            let half = LENGTH / 2;
            seen(
                b,
                RenderWork::ModifyBuffer {
                    buffer,
                    offset: 0,
                    bytes: vec![BETWEEN; LENGTH as usize],
                },
                RenderWork::FillBuffer {
                    buffer,
                    offset: half.into(),
                    length: half.into(),
                    value: FILLED,
                },
                out,
            )
        });
        b.row(&format!("texture/{name}"), |b| {
            let spec = TargetSpec::read(PixelFormat::RGBA8Unorm, SIZE);
            let texture = b.target(&match managed {
                true => spec.managed(),
                false => spec.shared(),
            })?;
            let written = |byte| RenderWork::ReplaceRegion {
                texture,
                origin: [0, 0],
                size: SIZE,
                row_pitch: ROW,
                bytes: vec![byte; LENGTH as usize],
            };
            b.render(&[written(BEFORE)])?;
            let filled = b.buffer(&[FILLED; LENGTH as usize])?;
            let out = |into| RenderWork::ReadTexture {
                texture,
                into,
                offset: 0,
                row_pitch: ROW,
                size: SIZE,
                plane: Plane::Whole,
                at: ReadAt::BASE,
            };
            seen(
                b,
                written(BETWEEN),
                RenderWork::WriteTextureAt {
                    from: filled,
                    offset: 0,
                    row_pitch: ROW,
                    size: [SIZE[0], SIZE[1] / 2],
                    texture,
                    origin: [0, SIZE[1] / 2],
                },
                out,
            )
        });
    }
}

/// The bytes `out` copies out ahead of both, then those the one that runs first copies out behind
/// `host`, the host's write behind the other's commit, and those the other copies out behind
/// `written`, which the first ends in.
fn seen(
    b: &mut Bench<'_>,
    host: RenderWork,
    written: RenderWork,
    out: impl Fn(crate::case::Handle) -> RenderWork,
) -> Result<(), Abort> {
    let mut into = Vec::new();
    for _ in 0..3 {
        into.push(b.zeroed(LENGTH as usize)?);
    }
    b.render(&[out(into[0])])?;
    let queued = |work| Queued { other: false, work };
    b.render_from_the_last(&[
        queued(vec![host, out(into[1]), written]),
        queued(vec![out(into[2])]),
    ])?;
    for (name, into) in ["before", "runs-first", "runs-last"].into_iter().zip(into) {
        let bytes = b.read(into, LENGTH as usize)?;
        b.shows(name, bytes, Element::U8, ROW);
    }
    Ok(())
}

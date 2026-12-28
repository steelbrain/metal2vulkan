//! What a texture over a large buffer holds of the buffer, and the buffer of the texture.
//!
//! - `texels-of-a-large-buffer-and-the-texture-over-it`: a kernel writes the texels of a picture
//!   through a buffer, and another reads them through the `RGBA8Unorm` texture over it; then the
//!   one writes them through the texture and the other reads them through the buffer. The picture
//!   is a slow gradient, one colour or noise, 4032 by 3024 texels in a buffer of 48,771,072 bytes
//!   and 256 by 64 in a small one, each over a Shared, a Private and a Managed buffer. Every
//!   writing is of other texels than the one before it, over the same buffer.
//!
//! Each row states two words for each reading: how many texels were not the ones written, and the
//! sum of a word of each texel and its place, which no order of the threads changes. Nothing the
//! size of the picture is recorded.
//!
//! # What this holds
//!
//! A driver may keep a large buffer's memory compressed on the device, and read it so through one
//! of the two and not through the other. The runtime takes these buffers in blocks for buffers
//! alone (`Device::take_buffer_block`), which on such a driver lie in memory it never compresses.
//! The fault was reported by a user of a GeForce RTX 4070 Ti, and no test machine shows it in the
//! memory the runtime makes: there the case holds the answer, and the runtime's own test holds the
//! fault, on a GeForce RTX 2080 with its memory made for capture and replay.
//!
//! # Why this family is safe
//!
//! Each command is a dispatch of a thread a texel. The texture's rows lie inside its buffer, a
//! thread writes its own texel alone, and the readers add to two words.

use crate::case::{Abort, Handle};
use crate::render::{Dispatch, OverBuffer, RenderWork, TargetSpec};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

const FIXTURE: &str = "forms/large_overs";

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    // Row: none, core Metal
    vec![Scene::new(
        "texels-of-a-large-buffer-and-the-texture-over-it",
        turns,
    )]
}

/// The kernels that write the picture and those that read it: through the buffer, and through the
/// texture.
const WRITES: [&str; 2] = ["rows_written", "texels_written"];
const READS: [&str; 2] = ["rows_counted", "texels_counted"];
const SIDES: [&str; 2] = ["the-buffer", "the-texture"];

fn turns(b: &mut Bench<'_>) {
    for size in [[4032, 3024], [256, 64]] {
        for storage in ["shared", "private", "managed"] {
            b.row(&format!("{}-by-{}/{storage}", size[0], size[1]), |b| {
                let length = (4 * size[0] * size[1]) as usize;
                let backing = match storage {
                    "shared" => b.zeroed(length)?,
                    "private" => b.private(length)?,
                    _ => b.managed(&vec![0; length])?,
                };
                over(b, backing, size)
            });
        }
    }
}

/// The picture written through each side of `backing` and read through the other, one after the
/// other.
fn over(b: &mut Bench<'_>, backing: Handle, size: [u32; 2]) -> Result<(), Abort> {
    let row = u64::from(4 * size[0]);
    let spec = TargetSpec::read(PixelFormat::RGBA8Unorm, size).written();
    let texture = b.target(&spec.over_buffer(OverBuffer::new(backing, 0, row, row)))?;
    let mut seed = 0;
    for (kind, picture) in (0..).zip(["a-gradient", "one-colour", "noise"]) {
        for (into, out) in [(0, 1), (1, 0)] {
            seed += 1;
            let how = b.words(&[size[0], kind, seed, 0])?;
            let tally = b.zeroed(8)?;
            let mut work = Vec::new();
            for (entry, side, mut buffers) in [
                (WRITES[into], into, vec![(how, 0)]),
                (READS[out], out, vec![(how, 0), (tally, 0)]),
            ] {
                // Metal's validation stops a dispatch whose encoder holds what the kernel does not
                // use, so each binds its own side alone.
                let through_buffer = side == 0;
                buffers.extend(through_buffer.then_some((backing, 0)));
                work.push(RenderWork::Dispatch(Dispatch {
                    pipeline: b.kernel(FIXTURE, entry)?,
                    buffers,
                    textures: Vec::from_iter((!through_buffer).then_some(texture)),
                    grid: [size[0], size[1], 1],
                    threads: [16, 16, 1],
                }));
            }
            b.render(&work)?;
            let words = b.read(tally, 8)?;
            let name = format!("{picture}/written-through-{}", SIDES[into]);
            b.shows(&name, words, Element::U32, 8);
        }
    }
    Ok(())
}

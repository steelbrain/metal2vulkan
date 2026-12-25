//! Pictures of a video's size, 1600 by 896, in two planes of a surface each: written into a pool by a
//! decoder and shown, and drawn by a recorder. `screen_sized` says why the size matters, and how a
//! picture is folded into words.
//!
//! - `large-pictures-from-a-pool`: six pictures into two outputs, each plane drawn onto a screen and
//!   folded by a kernel before its output takes the next picture, of 8 bits a code and of 16.
//! - `large-planes-drawn-and-copied`: boxes drawn into both planes, a part of them copied into another
//!   surface, drawn over there, and copied back.
//!
//! Each code is one of an 8-bit channel, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! It is `screen_sized`'s. Every value a command buffer waits for is signalled by another of the same
//! call, none of which waits for a later one of its own queue.

use super::frame_targets::pass;
use super::screen_memory::boxes_over;
use super::screen_sized::{codes, cut, laid, Boxes, Large, FIXTURE};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, OverBuffer, PassColor, Queued, RenderPipelineSpec, RenderWork, TargetSpec,
    VideoPlane,
};
use crate::scene::{Bench, Scene};
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("large-pictures-from-a-pool", pool),
        Scene::new("large-planes-drawn-and-copied", drawn),
    ]
}

const PICTURE: [u32; 2] = [1600, 896];

/// The sides of plane `at`.
const fn sides(at: usize) -> [u32; 2] {
    [PICTURE[0] >> at, PICTURE[1] >> at]
}

/// What a surface holds: its OSType, the bytes of a code, and its planes' formats.
struct Kind {
    ostype: [u8; 4],
    code: u32,
    formats: [PixelFormat; 2],
}

const EIGHT: Kind = Kind {
    ostype: *b"420v",
    code: 1,
    formats: [PixelFormat::R8Unorm, PixelFormat::RG8Unorm],
};
const SIXTEEN: Kind = Kind {
    ostype: *b"x420",
    code: 2,
    formats: [PixelFormat::R16Unorm, PixelFormat::RG16Unorm],
};

impl Kind {
    /// The textures over the planes of a new surface.
    fn surface(&self, b: &mut Bench<'_>) -> Result<[Handle; 2], Abort> {
        let pitch = (PICTURE[0] * self.code).next_multiple_of(256);
        let chroma = pitch * PICTURE[1];
        let bytes = b.zeroed((chroma + pitch * sides(1)[1]) as usize)?;
        let mut made = [Handle(0); 2];
        for (at, made) in made.iter_mut().enumerate() {
            let plane = VideoPlane {
                ostype: self.ostype,
                size: PICTURE,
                code: self.code,
                planes: [(0, pitch.into()), (chroma.into(), pitch.into())],
                plane: at as u32,
            };
            let over = OverBuffer::of_a_video_surface(bytes, plane);
            *made = b.target(&TargetSpec::read(self.formats[at], sides(at)).over_buffer(over))?;
        }
        Ok(made)
    }

    /// The copy of the codes of picture `number` into plane `at` of an output: bands and columns that
    /// move from picture to picture.
    fn decoded(
        &self,
        b: &mut Bench<'_>,
        number: u32,
        at: usize,
        texture: Handle,
    ) -> Result<RenderWork, Abort> {
        let size = sides(at);
        let lanes = 1 + at as u32;
        let mut bytes = Vec::with_capacity((size[0] * lanes * self.code * size[1]) as usize);
        for y in 0..size[1] {
            for n in 0..size[0] * lanes {
                let code = ((n / 5 + number * 13) ^ (y / 3 + n * number / 64)) as u8;
                // A code of 16 bits is as far of its range as the one of 8.
                for _ in 0..self.code {
                    bytes.push(code);
                }
            }
        }
        Ok(RenderWork::WriteTexture {
            from: b.buffer(&bytes)?,
            offset: 0,
            row_pitch: size[0] * lanes * self.code,
            size,
            texture,
        })
    }
}

fn pool(b: &mut Bench<'_>) {
    const PICTURES: u32 = 6;
    for (name, kind, other, ahead) in [
        ("8-bit/one-queue", EIGHT, false, false),
        ("8-bit/two-queues", EIGHT, true, false),
        ("8-bit/decoder-first", EIGHT, true, true),
        ("16-bit/two-queues", SIXTEEN, true, false),
    ] {
        b.row(name, |b| {
            let mut large = Large::new(b)?;
            let outputs = [kind.surface(b)?, kind.surface(b)?];
            let mut reads = Vec::new();
            for format in kind.formats {
                let colors = [Some(ColorState::new(format))];
                let spec = RenderPipelineSpec::new("scd_whole", "scd_read", &colors);
                reads.push(b.pipeline(FIXTURE, &spec)?);
            }
            let mut queued = Vec::new();
            for number in 0..PICTURES {
                let output = outputs[number as usize % outputs.len()];
                // Picture n is there at 2n + 1 and shown at 2n + 2.
                let ready = u64::from(2 * number + 1);
                let mut work = Vec::new();
                if other && number > 0 {
                    work.push(RenderWork::WaitForEvent(ready - 1));
                }
                for (at, texture) in output.into_iter().enumerate() {
                    work.push(kind.decoded(b, number, at, texture)?);
                }
                if other {
                    work.push(RenderWork::SignalEvent(ready));
                }
                queued.push(Queued { other, work });
                if other {
                    large.work.push(RenderWork::WaitForEvent(ready));
                }
                for (at, texture) in output.into_iter().enumerate() {
                    let screen = b.target(&TargetSpec::read(kind.formats[at], sides(at)))?;
                    let shown = laid(reads[at], texture, [0, 0], sides(at));
                    let onto = PassColor::cleared(screen, codes(77, 77, 77));
                    large.work.push(pass(vec![onto], None, shown.into()));
                    let name = format!("picture-{number}/plane-{at}");
                    large.look_at(b, format!("{name}/drawn"), screen, sides(at))?;
                    large.look_at(b, format!("{name}/itself"), texture, sides(at))?;
                }
                if other {
                    large.work.push(RenderWork::SignalEvent(ready + 1));
                }
                large = large.commit(&mut queued);
            }
            if ahead {
                queued.sort_by_key(|queued| !queued.other);
            }
            large.shows(b, &queued)
        });
    }
}

fn drawn(b: &mut Bench<'_>) {
    b.row("three-rounds", |b| {
        let mut large = Large::new(b)?;
        let surfaces = [EIGHT.surface(b)?, EIGHT.surface(b)?];
        let mut onto = Vec::new();
        for format in EIGHT.formats {
            onto.push(boxes_over(b, format, None, 1)?);
        }
        let mut queued = Vec::new();
        for round in 0..3u32 {
            let [first, second] = [0, 1].map(|n| surfaces[(round as usize + n) % 2]);
            for at in 0..2 {
                let (size, seed) = (sides(at), 200 + 10 * round + at as u32);
                let name = |what: &str| format!("round-{round}/plane-{at}/{what}");
                // A part of the size and at the place, in texels of the first plane.
                let place = |texels: [u32; 2]| texels.map(|texels| texels >> at);
                let color = match round {
                    0 => PassColor::cleared(first[at], codes(16, 128, 128)),
                    _ => PassColor::loaded(first[at]),
                };
                let steps = Boxes::of(seed, 60).steps_over(b, onto[at], size)?;
                large.work.push(pass(vec![color], None, steps.into()));
                large.look_at(b, name("drawn"), first[at], size)?;
                if round == 0 {
                    let clear = PassColor::cleared(second[at], codes(235, 20, 30));
                    large.work.push(pass(vec![clear], None, Vec::new()));
                }
                large.work.push(RenderWork::CopyTexture {
                    from: first[at],
                    from_origin: place([246, 130 + 64 * round]),
                    size: place([1000, 500]),
                    into: second[at],
                    into_origin: place([400 + 32 * round, 66]),
                });
                let mut steps = vec![cut(place([500, 200]), place([600, 300]))];
                steps.extend(Boxes::of(seed + 5, 40).steps_over(b, onto[at], size)?);
                let color = PassColor::loaded(second[at]);
                large.work.push(pass(vec![color], None, steps));
                large.look_at(b, name("copied-and-drawn-over"), second[at], size)?;
                large.work.push(RenderWork::CopyTexture {
                    from: second[at],
                    from_origin: place([450, 100]),
                    size: place([702, 350]),
                    into: first[at],
                    into_origin: place([20, 32 * round]),
                });
                large.look_at(b, name("copied-back"), first[at], size)?;
            }
            large = large.commit(&mut queued);
        }
        large.shows(b, &queued)
    });
}

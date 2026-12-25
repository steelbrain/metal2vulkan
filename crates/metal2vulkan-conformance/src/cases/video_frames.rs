//! What a video player and a screen recorder do with pictures of two planes: shown under captions,
//! turned, cropped, traded for pictures of another size, and copied into another pool.
//!
//! - `planes-under-captions`: a pool of three pictures, each written by blits and drawn a plane at a
//!   time, under a caption that every third frame uploads again.
//! - `ten-bit-planes-from-a-pool`: planes of 16 bits a channel whose codes are ten, by turns.
//! - `pictures-turned-by-quarters`: one picture drawn at each of the four quarter turns.
//! - `pictures-of-another-size-behind-the-last`: a stream whose pictures change size twice, each drawn
//!   without its padding between bars, while the frames before still draw the last pool.
//! - `planes-copied-into-another-pool`: each picture copied out of a pool of two into one of three,
//!   a mark laid over the copy, and the copy into rows of 256 bytes in a buffer.
//!
//! Each frame is a command buffer, all committed with no wait between.
//!
//! Every value is a code of its format, every edge lies between pixels and every sample at a texel's
//! centre, so no answer rests on how a GPU rounds. No picture is converted to another colour space.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle, over textures of 32 by 32 texels at most.

use super::compositor_frames::{over, Placed, KEPT, PLACED};
use super::frame_steps::{filled, plain, CORNERS};
use super::frame_targets::{drawing, pass};
use super::surface_composites::{picture, FORMAT, SIZE};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, PassColor, Plane, Queued, ReadAt, RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("planes-under-captions", captions),
        Scene::new("ten-bit-planes-from-a-pool", ten_bits),
        Scene::new("pictures-turned-by-quarters", turned).announcing(PLACED),
        Scene::new("pictures-of-another-size-behind-the-last", resized).announcing(PLACED),
        Scene::new("planes-copied-into-another-pool", copied),
    ]
}

/// A plane: its format, its sides and a texel's bytes.
type PlaneOf = (PixelFormat, [u32; 2], u32);

/// The planes of a picture of `size` texels.
const fn planes(size: [u32; 2]) -> [PlaneOf; 2] {
    [
        (PixelFormat::R8Unorm, size, 1),
        (PixelFormat::RG8Unorm, [size[0] / 2, size[1] / 2], 2),
    ]
}

/// The textures of a picture's `planes`.
fn textures(b: &mut Bench<'_>, planes: [PlaneOf; 2]) -> Result<[Handle; 2], Abort> {
    let [first, second] = planes.map(|(format, size, _)| TargetSpec::read(format, size));
    Ok([b.target(&first)?, b.target(&second)?])
}

/// The copy of `texels` into the whole of a plane.
fn written(
    b: &mut Bench<'_>,
    (_, size, texel): PlaneOf,
    texture: Handle,
    texels: &[u8],
) -> Result<RenderWork, Abort> {
    Ok(RenderWork::WriteTexture {
        from: b.buffer(texels)?,
        offset: 0,
        row_pitch: size[0] * texel,
        size,
        texture,
    })
}

/// The bytes of plane `at` of picture `number`.
fn contents((_, size, texel): PlaneOf, at: usize, number: u32) -> Vec<u8> {
    let step = 3 + 2 * number + 4 * at as u32;
    (0..size[0] * size[1] * texel)
        .map(|n| (n * step + n / 29 + 11 * number) as u8)
        .collect()
}

/// The whole of a target of `size` pixels.
fn whole([width, height]: [u32; 2]) -> ScissorBox {
    ScissorBox::new(0, 0, width.into(), height.into())
}

/// Command buffers to commit one behind another, and what to read when all have completed.
#[derive(Default)]
struct Frames {
    queued: Vec<Queued>,
    left: Vec<(String, Handle, PlaneOf)>,
}

impl Frames {
    fn push(&mut self, work: Vec<RenderWork>) {
        self.queued.push(Queued { other: false, work });
    }

    fn run(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        b.render_on_queues(&self.queued)?;
        for (name, texture, (_, size, texel)) in self.left {
            b.shows_texels(&name, texture, size, Element::U8, texel)?;
        }
        Ok(())
    }
}

fn captions(b: &mut Bench<'_>) {
    const PLANES: [PlaneOf; 2] = planes(SIZE);
    b.row("eight-frames", |b| {
        let mut pool = Vec::new();
        for _ in 0..3 {
            pool.push(textures(b, PLANES)?);
        }
        let caption = textures(b, PLANES)?;
        let corners = b.floats(&CORNERS)?;
        let mut reads = Vec::new();
        for (format, ..) in PLANES {
            reads.push(plain(b, "tob_read", ColorState::new(format))?);
        }
        let mut frames = Frames::default();
        for frame in 0..8u32 {
            let mut work = Vec::new();
            let mut passes = Vec::new();
            for (at, plane) in PLANES.into_iter().enumerate() {
                let texture = pool[frame as usize % pool.len()][at];
                work.push(written(b, plane, texture, &contents(plane, at, frame))?);
                if frame % 3 == 0 {
                    let texels = contents(plane, at, 40 + frame);
                    work.push(written(b, plane, caption[at], &texels)?);
                }
                let screen = b.target(&TargetSpec::read(plane.0, plane.1))?;
                let mut steps = drawing((reads[at], corners), texture, whole(plane.1));
                // The caption's box, in the texels of either plane.
                let scale = 1 + at as u64;
                let from = u64::from(frame);
                steps.extend(drawing(
                    (reads[at], corners),
                    caption[at],
                    ScissorBox::new((4 + 2 * from) / scale, 10 / scale, 12 / scale, 4 / scale),
                ));
                let onto = PassColor::cleared(screen, [0.0; 4]);
                passes.push(pass(vec![onto], None, steps));
                let name = format!("frame-{frame}/plane-{at}");
                frames.left.push((name, screen, plane));
            }
            work.extend(passes);
            frames.push(work);
        }
        frames.run(b)
    });
}

fn ten_bits(b: &mut Bench<'_>) {
    const PLANES: [PlaneOf; 2] = [
        (PixelFormat::R16Unorm, SIZE, 2),
        (PixelFormat::RG16Unorm, [SIZE[0] / 2, SIZE[1] / 2], 4),
    ];
    b.row("six-frames", |b| {
        let pool = [textures(b, PLANES)?, textures(b, PLANES)?];
        let corners = b.floats(&CORNERS)?;
        let mut reads = Vec::new();
        for (format, ..) in PLANES {
            reads.push(plain(b, "tob_read", ColorState::new(format))?);
        }
        let mut frames = Frames::default();
        for frame in 0..6u32 {
            let mut work = Vec::new();
            for (at, plane) in PLANES.into_iter().enumerate() {
                let (format, size, texel) = plane;
                // Each code lies in the top ten bits of its word.
                let texels: Vec<u8> = (0..size[0] * size[1] * texel / 2)
                    .map(|n| (((n * (2 * frame + 5) + 97 * frame) % 1024) << 6) as u16)
                    .flat_map(u16::to_le_bytes)
                    .collect();
                let texture = pool[frame as usize % 2][at];
                work.push(written(b, plane, texture, &texels)?);
                let screen = b.target(&TargetSpec::read(format, size))?;
                work.push(pass(
                    vec![PassColor::cleared(screen, [0.0; 4])],
                    None,
                    drawing((reads[at], corners), texture, whole(size)),
                ));
                let name = format!("frame-{frame}/plane-{at}");
                frames.left.push((name, screen, plane));
            }
            frames.push(work);
        }
        frames.run(b)
    });
}

fn turned(b: &mut Bench<'_>) {
    const SCREEN: [u32; 2] = [32, 32];
    b.row("four-turns", |b| {
        let texture = picture(b, 2)?;
        let placed = Placed::new(b, ColorState::new(FORMAT))?;
        let mut frames = Frames::default();
        for quarters in 0..4 {
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            // The whole picture, and a part of it that lies partly past the screen.
            let mut steps = placed.turned(
                (texture, SIZE),
                ([0, 0], SIZE),
                ([0, 0], quarters),
                (KEPT, SCREEN),
            );
            steps.extend(placed.turned(
                (texture, SIZE),
                ([5, 3], [13, 6]),
                ([21, 20], quarters),
                (KEPT, SCREEN),
            ));
            let onto = PassColor::cleared(screen, [0.0; 4]);
            frames.push(vec![pass(vec![onto], None, steps)]);
            let name = format!("quarters-{quarters}");
            frames.left.push((name, screen, (FORMAT, SCREEN, 4)));
        }
        frames.run(b)
    });
}

fn resized(b: &mut Bench<'_>) {
    /// Each part of the stream: its textures' size, the picture's, and where that lies on the screen.
    const PARTS: [([u32; 2], [u32; 2], [i32; 2]); 3] = [
        ([24, 16], [21, 12], [5, 2]),
        ([32, 16], [30, 16], [1, 0]),
        ([16, 16], [9, 14], [11, 1]),
    ];
    b.row("seven-frames", |b| {
        let screens = [
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
        ];
        let placed = Placed::new(b, over())?;
        let bar = plain(b, "tob_solid", ColorState::new(FORMAT))?;
        let corners = b.floats(&CORNERS)?;
        let mut pools = Vec::new();
        for (size, ..) in PARTS {
            let spec = TargetSpec::read(FORMAT, size);
            pools.push([b.target(&spec)?, b.target(&spec)?]);
        }
        let mut frames = Frames::default();
        for (frame, part) in [0, 0, 1, 1, 1, 2, 2].into_iter().enumerate() {
            let (size, shown, at) = PARTS[part];
            let texture = pools[part][frame % 2];
            // The padding holds a colour that no frame shows.
            let texels: Vec<u8> = (0..size[0] * size[1])
                .flat_map(|n| match n % size[0] < shown[0] && n / size[0] < shown[1] {
                    true => [(n * 3) as u8, (n + 31 * frame as u32) as u8, n as u8, 255],
                    false => [255, 0, 255, 255],
                })
                .collect();
            let screen = screens[frame % 2];
            let mut steps = vec![
                RenderStep::Pipeline(bar),
                RenderStep::vertex_buffer(corners, 0),
            ];
            steps.extend(filled(b, [0.0, 0.0, 0.0, 1.0], whole(SIZE))?);
            steps.extend(placed.steps((texture, size), ([0, 0], shown), at, (KEPT, SIZE)));
            // Each screen is loaded from its second frame on.
            let onto = match frame {
                0 | 1 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let kept = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            frames.push(vec![
                written(b, (FORMAT, size, 4), texture, &texels)?,
                pass(vec![onto], None, steps),
                RenderWork::CopyTexture {
                    from: screen,
                    from_origin: [0, 0],
                    size: SIZE,
                    into: kept,
                    into_origin: [0, 0],
                },
            ]);
            let name = format!("frame-{frame}");
            frames.left.push((name, kept, (FORMAT, SIZE, 4)));
        }
        frames.run(b)
    });
}

fn copied(b: &mut Bench<'_>) {
    const PLANES: [PlaneOf; 2] = planes(SIZE);
    /// The bytes from one row of the buffer to the next, and of both planes there.
    const PITCH: u32 = 256;
    const LENGTH: usize = (PITCH * (SIZE[1] + SIZE[1] / 2)) as usize;
    b.row("six-frames", |b| {
        let shown = [textures(b, PLANES)?, textures(b, PLANES)?];
        let recorded = [
            textures(b, PLANES)?,
            textures(b, PLANES)?,
            textures(b, PLANES)?,
        ];
        let corners = b.floats(&CORNERS)?;
        let mut solids = Vec::new();
        for (format, ..) in PLANES {
            solids.push(plain(b, "tob_solid", ColorState::new(format))?);
        }
        let mut queued = Vec::new();
        let mut left = Vec::new();
        for frame in 0..6u32 {
            let into = b.zeroed(LENGTH)?;
            let mut work = Vec::new();
            for (at, plane) in PLANES.into_iter().enumerate() {
                let (_, size, _) = plane;
                let (from, onto) = (
                    shown[frame as usize % 2][at],
                    recorded[frame as usize % 3][at],
                );
                work.push(written(b, plane, from, &contents(plane, at, frame))?);
                work.push(RenderWork::CopyTexture {
                    from,
                    from_origin: [0, 0],
                    size,
                    into: onto,
                    into_origin: [0, 0],
                });
                let scale = 1 + at as u64;
                let mut steps = vec![
                    RenderStep::Pipeline(solids[at]),
                    RenderStep::vertex_buffer(corners, 0),
                ];
                steps.extend(filled(
                    b,
                    [1.0, 0.0, 0.0, 1.0],
                    ScissorBox::new(
                        u64::from(4 * frame) / scale,
                        2 / scale,
                        8 / scale,
                        6 / scale,
                    ),
                )?);
                work.push(pass(vec![PassColor::loaded(onto)], None, steps));
                work.push(RenderWork::ReadTexture {
                    texture: onto,
                    into,
                    offset: at as u64 * u64::from(PITCH * SIZE[1]),
                    row_pitch: PITCH,
                    size,
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                });
            }
            queued.push(Queued { other: false, work });
            left.push(into);
        }
        b.render_on_queues(&queued)?;
        for (frame, into) in left.into_iter().enumerate() {
            let bytes = b.read(into, LENGTH)?;
            b.shows(&format!("frame-{frame}"), bytes, Element::U8, PITCH);
        }
        Ok(())
    });
}

//! Cubes and volumes that a frame draws into and the next reads: a cube whose faces are drawn again
//! two at a time, as a mirror's surroundings are, and volumes that passes, a kernel and copies write
//! plane by plane.
//!
//! - `cube-faces-drawn-then-looked-at`: two faces of two levels drawn again a frame, and all six read
//!   by face and texel and sampled along the direction of each texel's centre.
//! - `cube-faces-copied-from-one-to-another`: a face copied over the first one of another cube, another
//!   face of that one drawn on, and all of it looked at.
//! - `volume-planes-drawn-then-moved`: planes of one volume drawn into, all of it moved into another
//!   by a kernel, and planes of that one drawn into for the next frame.
//! - `volume-planes-kept-under-a-draw`: a pass that loads a plane between two others that clear
//!   theirs, each plane copied out.
//!
//! Every frame is a command buffer, all committed with no wait between. Every colour is a code of its
//! format, every edge lies between pixels and every direction meets a texel's centre, so no answer
//! rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a texel or a few rectangles, over textures of 16
//! texels a side.

use super::frame_targets::pass;
use super::gpu_frames::rectangles;
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, PassColor, Plane, Queued, ReadAt, RenderPipelineSpec,
    RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("cube-faces-drawn-then-looked-at", faces),
        Scene::new("cube-faces-copied-from-one-to-another", copied),
        Scene::new("volume-planes-drawn-then-moved", moved),
        Scene::new("volume-planes-kept-under-a-draw", kept),
    ]
}

const FIXTURE: &str = "volume_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SIDE: u32 = 16;
const FACES: u32 = 6;
const PLANES: u32 = 8;
const FRAMES: u32 = 4;
/// Boxes a face or a plane.
const BOXES: u32 = 3;

fn drawn_by(b: &mut Bench<'_>, vertex: &str, fragment: &str) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    b.pipeline(FIXTURE, &RenderPipelineSpec::new(vertex, fragment, &colors))
}

/// The boxes of drawing `seed` on a target of `side` pixels each way.
fn boxes(seed: u32, side: u32) -> Vec<u32> {
    (0..BOXES)
        .flat_map(|n| {
            let k = seed * BOXES + n;
            let size = [1 + k * 5 % (side / 2), 1 + k * 3 % (side / 2)];
            let at = [k * 7 % (side - size[0]), k * 11 % (side - size[1])];
            let color = 0xff00_0000 | ((k + 1).wrapping_mul(0x0029_4b1d) & 0x00ff_ffff);
            [at[0], at[1], size[0], size[1], color, 0]
        })
        .collect()
}

/// The colour drawing `seed` clears to.
fn clear(seed: u32) -> [f64; 4] {
    [seed * 9 % 256, seed * 31 % 256, 200, 255].map(|code| f64::from(code) / 255.0)
}

struct Frames {
    boxes: Handle,
    queued: Vec<Queued>,
    left: Vec<(String, Handle, [u32; 2])>,
}

impl Frames {
    fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        Ok(Self {
            boxes: drawn_by(b, "vfd_box", "vfd_color")?,
            queued: Vec::new(),
            left: Vec::new(),
        })
    }

    /// The pass that draws the boxes of drawing `seed` on `onto`, `side` pixels each way.
    fn drawn(
        &self,
        b: &mut Bench<'_>,
        onto: PassColor,
        seed: u32,
        side: u32,
    ) -> Result<RenderWork, Abort> {
        let steps = vec![
            RenderStep::Pipeline(self.boxes),
            RenderStep::vertex_buffer(b.words(&boxes(seed, side))?, 0),
            RenderStep::vertex_buffer(b.words(&[side, side])?, 1),
            rectangles(BOXES),
        ];
        Ok(pass(vec![onto], None, steps))
    }

    /// The copy of `size` texels of `texture` at `at`, shown as `name`.
    fn copy(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        (texture, at): (Handle, ReadAt),
        size: [u32; 2],
    ) -> Result<RenderWork, Abort> {
        let into = b.zeroed(4 * (size[0] * size[1]) as usize)?;
        self.left.push((name, into, size));
        Ok(RenderWork::ReadTexture {
            texture,
            into,
            offset: 0,
            row_pitch: 4 * size[0],
            size,
            plane: Plane::Whole,
            at,
        })
    }

    /// `texture` laid out by `pipeline` on a new screen of `size`, and the screen copied out.
    fn shown(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        (pipeline, texture): (Handle, Handle),
        level: u32,
        size: [u32; 2],
    ) -> Result<[RenderWork; 2], Abort> {
        let screen = b.target(&TargetSpec::read(FORMAT, size))?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::FragmentTexture { texture, index: 0 },
            RenderStep::fragment_buffer(b.words(&[level])?, 0),
            draw(PrimitiveType::Triangle, 6),
        ];
        Ok([
            pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
            self.copy(b, name, (screen, ReadAt::BASE), size)?,
        ])
    }

    fn push(&mut self, work: Vec<RenderWork>) {
        self.queued.push(Queued { other: false, work });
    }

    fn run(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        b.render_on_queues(&self.queued)?;
        for (name, buffer, size) in self.left {
            let bytes = b.read(buffer, 4 * (size[0] * size[1]) as usize)?;
            b.shows(&name, bytes, Element::U8, 4 * size[0]);
        }
        Ok(())
    }
}

/// A cube of `levels` levels that passes draw into.
fn cube(b: &mut Bench<'_>, levels: u32) -> Result<Handle, Abort> {
    let shape = TargetShape {
        texture_type: TextureType::Cube,
        levels,
        array_length: 1,
        depth: 1,
    };
    b.target(&TargetSpec::read(FORMAT, [SIDE, SIDE]).shaped(shape))
}

fn faces(b: &mut Bench<'_>) {
    const LEVELS: u32 = 2;
    b.row("four-frames", |b| {
        let mut frames = Frames::new(b)?;
        let reads = drawn_by(b, "vfd_whole", "vfd_faces")?;
        let looks = drawn_by(b, "vfd_whole", "vfd_around")?;
        let cube = cube(b, LEVELS)?;
        for frame in 0..FRAMES {
            let mut work = Vec::new();
            for face in 0..FACES {
                // Every face first, and then two others a frame.
                if frame > 0 && face % 3 != frame % 3 {
                    continue;
                }
                for level in 0..LEVELS {
                    let seed = (frame * FACES + face) * LEVELS + level;
                    let place = AttachmentPlace {
                        level,
                        ..AttachmentPlace::slice(face)
                    };
                    let onto = match frame % 2 {
                        0 => PassColor::cleared(cube, clear(seed)),
                        _ => PassColor::loaded(cube),
                    };
                    work.push(frames.drawn(b, onto.placed(place), seed, SIDE >> level)?);
                }
            }
            for level in 0..LEVELS {
                let size = [3, 2].map(|faces| faces * (SIDE >> level));
                for (name, pipeline) in [("read", reads), ("sampled", looks)] {
                    let name = format!("frame-{frame}/level-{level}/{name}");
                    work.extend(frames.shown(b, name, (pipeline, cube), level, size)?);
                }
            }
            frames.push(work);
        }
        frames.run(b)
    });
}

fn copied(b: &mut Bench<'_>) {
    b.row("four-frames", |b| {
        let mut frames = Frames::new(b)?;
        let looks = drawn_by(b, "vfd_whole", "vfd_around")?;
        let cubes = [cube(b, 1)?, cube(b, 1)?];
        let mut first = Vec::new();
        for (n, cube) in (0..).zip(cubes) {
            for face in 0..FACES {
                let seed = 100 + n * FACES + face;
                let onto = PassColor::cleared(cube, clear(seed));
                let onto = onto.placed(AttachmentPlace::slice(face));
                first.push(frames.drawn(b, onto, seed, SIDE)?);
            }
        }
        frames.push(first);
        for frame in 0..FRAMES {
            let [from, into] = [0, 1].map(|n| cubes[(frame as usize + n) % 2]);
            let [source, face] = [frame * 5 % FACES, (frame * 3 + 1) % FACES];
            // By way of a buffer, into the first face.
            let texels = b.zeroed(4 * (SIDE * SIDE) as usize)?;
            let mut work = vec![
                RenderWork::ReadTexture {
                    texture: from,
                    into: texels,
                    offset: 0,
                    row_pitch: 4 * SIDE,
                    size: [SIDE, SIDE],
                    plane: Plane::Whole,
                    at: ReadAt::new(0, source),
                },
                RenderWork::WriteTexture {
                    from: texels,
                    offset: 0,
                    row_pitch: 4 * SIDE,
                    size: [SIDE, SIDE],
                    texture: into,
                },
            ];
            let onto = PassColor::loaded(into).placed(AttachmentPlace::slice(face));
            work.push(frames.drawn(b, onto, 200 + frame, SIDE)?);
            let name = format!("frame-{frame}");
            work.extend(frames.shown(b, name, (looks, into), 0, [3 * SIDE, 2 * SIDE])?);
            frames.push(work);
        }
        frames.run(b)
    });
}

/// A volume that passes draw into and a kernel writes.
fn volume(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let spec = TargetSpec::read(FORMAT, [SIDE, SIDE]).written();
    b.target(&spec.shaped(TargetShape::volume(PLANES)))
}

fn moved(b: &mut Bench<'_>) {
    b.row("four-frames", |b| {
        let mut frames = Frames::new(b)?;
        let planes = drawn_by(b, "vfd_whole", "vfd_planes")?;
        let moves = b.kernel(FIXTURE, "vfd_move")?;
        let volumes = [volume(b)?, volume(b)?];
        let mut first = Vec::new();
        for plane in 0..PLANES {
            let onto = PassColor::cleared(volumes[0], clear(300 + plane));
            let onto = onto.placed(AttachmentPlace::plane(plane));
            first.push(frames.drawn(b, onto, 300 + plane, SIDE)?);
        }
        frames.push(first);
        for frame in 0..FRAMES {
            let [from, into] = [0, 1].map(|n| volumes[(frame as usize + n) % 2]);
            let mut work = Vec::new();
            for n in 0..2 {
                let plane = (frame * 3 + n * 5) % PLANES;
                let onto = PassColor::loaded(from).placed(AttachmentPlace::plane(plane));
                work.push(frames.drawn(b, onto, 310 + 2 * frame + n, SIDE)?);
            }
            let by = b.words(&[3 + frame, 5, 1 + 2 * frame, 0])?;
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: moves,
                buffers: vec![(by, 0)],
                textures: vec![from, into],
                grid: [SIDE, SIDE, PLANES],
                threads: [4, 4, 4],
            }));
            let onto = PassColor::loaded(into).placed(AttachmentPlace::plane(frame));
            work.push(frames.drawn(b, onto, 320 + frame, SIDE)?);
            let name = format!("frame-{frame}");
            let size = [4 * SIDE, PLANES / 4 * SIDE];
            work.extend(frames.shown(b, name, (planes, into), 0, size)?);
            frames.push(work);
        }
        frames.run(b)
    });
}

fn kept(b: &mut Bench<'_>) {
    b.row("four-frames", |b| {
        let mut frames = Frames::new(b)?;
        let volume = volume(b)?;
        let mut first = Vec::new();
        for plane in 0..PLANES {
            let onto = PassColor::cleared(volume, clear(400 + plane));
            first.push(pass(
                vec![onto.placed(AttachmentPlace::plane(plane))],
                None,
                Vec::new(),
            ));
        }
        frames.push(first);
        for frame in 0..FRAMES {
            let mut work = Vec::new();
            for (n, load) in [(0, false), (1, true), (2, false)] {
                let plane = (2 * frame + n) % PLANES;
                let seed = 410 + 3 * frame + n;
                let onto = match load {
                    true => PassColor::loaded(volume),
                    false => PassColor::cleared(volume, clear(seed)),
                };
                let onto = onto.placed(AttachmentPlace::plane(plane));
                work.push(frames.drawn(b, onto, seed, SIDE)?);
            }
            for plane in 0..PLANES {
                let name = format!("frame-{frame}/plane-{plane}");
                let from = (volume, ReadAt::depth_plane(plane));
                work.push(frames.copy(b, name, from, [SIDE, SIDE])?);
            }
            frames.push(work);
        }
        frames.run(b)
    });
}

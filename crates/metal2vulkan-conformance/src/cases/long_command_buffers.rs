//! Command buffers long enough that a driver may take their first commands before the commit, or in
//! parts, and buffers drawn unchanged for so many command buffers that it may keep them elsewhere.
//! What a command reads is what stands when it runs, however early it was encoded.
//!
//! - `host-writes-behind-a-long-encoding`: a shared and a managed buffer and texture that the first of
//!   two thousand draws read, and a copy before them, written by the host once all are encoded.
//! - `long-encodings-behind-running-work`: three command buffers of two thousand draws whose first one
//!   reads a texture that the command buffer before draws, and the one behind clears.
//! - `hundreds-of-passes-in-one-command-buffer`: two targets by turns, each pass reading what the last
//!   left in the other, with copies, uploads and a kernel between them.
//! - `objects-let-go-behind-a-long-encoding`: the buffer and the textures of a pass's first and last
//!   draws, given up before the commit.
//! - `mesh-changed-after-many-frames`: a buffer that ten command buffers draw as it is, changed by the
//!   host, by a copy and by a fill, with frames after each.
//!
//! Every colour is a code of its format, and every edge lies between pixels, so no answer rests on how
//! a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word or a rectangle, over textures of 64 by 32
//! texels. The host writes no byte a command buffer in flight uses.

use super::frame_steps::{over_words, plain, CORNERS};
use super::frame_targets::{drawing, pass};
use super::many_draws::{color, corners, padded, solid, DRAWS, FORMAT, SIDES};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, PassColor, Plane, Queued, ReadAt, Released, RenderStep, RenderWork, ScissorBox,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PrimitiveType;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("host-writes-behind-a-long-encoding", written),
        Scene::new("long-encodings-behind-running-work", behind),
        Scene::new("hundreds-of-passes-in-one-command-buffer", passes),
        Scene::new("objects-let-go-behind-a-long-encoding", let_go),
        Scene::new("mesh-changed-after-many-frames", mesh),
    ]
}

/// The bytes from one binding's place to the next, a multiple Metal asks of every Mac.
const SLOT: u32 = 256;
/// The bytes of a row of [`SIDES`], and of all of it.
pub(super) const ROW: u32 = 4 * SIDES[0];
const LENGTH: usize = (ROW * SIDES[1]) as usize;
pub(super) const WHOLE: ScissorBox = ScissorBox::new(0, 0, SIDES[0] as u64, SIDES[1] as u64);

/// Two places a rectangle, its corners and its colour: rectangle `n` where draw `n` of the pass lies,
/// in the colour of draw `n + by`.
pub(super) fn rectangles(of: std::ops::Range<u32>, by: u32) -> Vec<u8> {
    of.flat_map(|n| {
        [
            padded(corners(n), SLOT as usize),
            padded(color(n + by), SLOT as usize),
        ]
        .concat()
    })
    .collect()
}

/// The steps that draw the rectangles `of` of `buffer`.
pub(super) fn drawn_from(
    buffer: Handle,
    of: std::ops::Range<u32>,
) -> impl Iterator<Item = RenderStep> {
    of.flat_map(move |n| {
        let offset = u64::from(2 * SLOT * n);
        [
            RenderStep::VertexBuffer {
                buffer,
                offset,
                index: 0,
            },
            RenderStep::FragmentBuffer {
                buffer,
                offset: offset + u64::from(SLOT),
                index: 0,
            },
            draw(PrimitiveType::Triangle, 6),
        ]
    })
}

/// The texels of a picture of [`SIDES`], opaque.
pub(super) fn texels(seed: u32) -> Vec<u8> {
    (0..DRAWS)
        .flat_map(|n| {
            (0xff00_0000 | (n.wrapping_mul(0x0005_0709 + 2 * seed) & 0x00ff_ffff)).to_le_bytes()
        })
        .collect()
}

/// What draws rectangles and what draws a texture whole.
pub(super) struct Draws {
    pub(super) solid: Handle,
    reads: Handle,
    corners: Handle,
}

impl Draws {
    pub(super) fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        Ok(Self {
            solid: solid(b)?,
            reads: plain(b, "tob_read", ColorState::new(FORMAT))?,
            corners: b.floats(&CORNERS)?,
        })
    }

    /// `texture` inside `box_`, then the rectangles `of` of `buffer`.
    pub(super) fn over(
        &self,
        texture: Handle,
        box_: ScissorBox,
        buffer: Handle,
        of: std::ops::Range<u32>,
    ) -> Vec<RenderStep> {
        let mut steps = drawing((self.reads, self.corners), texture, box_);
        steps.extend([RenderStep::Pipeline(self.solid), RenderStep::Scissor(WHOLE)]);
        steps.extend(drawn_from(buffer, of));
        steps
    }
}

/// The copy of all of `texture` into `into`.
fn read(texture: Handle, into: Handle) -> RenderWork {
    RenderWork::ReadTexture {
        texture,
        into,
        offset: 0,
        row_pitch: ROW,
        size: SIDES,
        plane: Plane::Whole,
        at: ReadAt::BASE,
    }
}

/// What the frames leave, each copied out by its own command buffer.
#[derive(Default)]
pub(super) struct Left(Vec<(String, Handle)>);

impl Left {
    pub(super) fn copy(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        texture: Handle,
    ) -> Result<RenderWork, Abort> {
        let into = b.zeroed(LENGTH)?;
        self.0.push((name, into));
        Ok(read(texture, into))
    }

    pub(super) fn show(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        for (name, buffer) in self.0 {
            let bytes = b.read(buffer, LENGTH)?;
            b.shows(&name, bytes, Element::U8, ROW);
        }
        Ok(())
    }
}

/// A buffer of [`rectangles`], shared or managed.
fn held(b: &mut Bench<'_>, managed: bool, bytes: &[u8]) -> Result<Handle, Abort> {
    match managed {
        true => b.managed(bytes),
        false => b.buffer(bytes),
    }
}

fn written(b: &mut Bench<'_>) {
    /// The rectangles the host writes again.
    const AGAIN: [std::ops::Range<u32>; 3] = [0..300, 900..1000, 2040..2048];
    const KEPT: u32 = 2 * SLOT * 32;
    for (name, managed) in [("shared", false), ("managed", true)] {
        b.row(name, |b| {
            let draws = Draws::new(b)?;
            let buffer = held(b, managed, &rectangles(0..DRAWS, 0))?;
            let spec = TargetSpec::read(FORMAT, SIDES);
            let texture = b.target(&match managed {
                true => spec.managed(),
                false => spec.shared(),
            })?;
            let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
            let early = b.zeroed(KEPT as usize)?;
            let mut left = Left::default();
            // The texture shows where no rectangle lies.
            let mut steps = draws.over(texture, WHOLE, buffer, 0..700);
            steps.extend(drawn_from(buffer, 800..DRAWS));
            let mut work = vec![
                RenderWork::CopyBuffer {
                    from: buffer,
                    from_offset: 0,
                    into: early,
                    into_offset: 0,
                    length: KEPT.into(),
                },
                pass(vec![PassColor::cleared(target, [0.0; 4])], None, steps),
                left.copy(b, "texels".to_owned(), target)?,
            ];
            for of in AGAIN {
                work.push(RenderWork::ModifyBuffer {
                    buffer,
                    offset: u64::from(2 * SLOT * of.start),
                    bytes: rectangles(of, 3000),
                });
            }
            work.push(RenderWork::ReplaceRegion {
                texture,
                origin: [0, 0],
                size: SIDES,
                row_pitch: ROW,
                bytes: texels(1),
            });
            b.render(&work)?;
            let copied = b.read(early, KEPT as usize)?;
            b.shows("copied-first", copied, Element::U32, 2 * SLOT / 4);
            left.show(b)
        });
    }
}

fn behind(b: &mut Bench<'_>) {
    b.row("three-rounds", |b| {
        let draws = Draws::new(b)?;
        let buffer = b.buffer(&rectangles(0..DRAWS, 0))?;
        let source = b.target(&TargetSpec::read(FORMAT, SIDES))?;
        let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
        let mut left = Left::default();
        let mut queued = Vec::new();
        for round in 0..3u32 {
            let code = |n: u32| f64::from(n) / 255.0;
            let clear = [code(50 * round + 9), code(200), code(17 * round), 1.0];
            let upload = RenderWork::WriteTextureAt {
                from: b.buffer(&texels(round))?,
                offset: 0,
                row_pitch: ROW,
                size: [SIDES[0] / 2, SIDES[1]],
                texture: source,
                origin: [9 * round, 0],
            };
            let first = 600 * round;
            let mut steps = vec![RenderStep::Pipeline(draws.solid)];
            steps.extend(drawn_from(buffer, first..first + 100));
            let short = vec![
                pass(vec![PassColor::cleared(source, clear)], None, Vec::new()),
                upload,
                pass(vec![PassColor::loaded(source)], None, steps),
            ];
            queued.push(Queued {
                other: false,
                work: short,
            });
            // The rectangles from the third row on, two times over but for the round's own part.
            let mut steps = draws.over(source, WHOLE, buffer, 128..DRAWS / 2);
            steps.extend(drawn_from(buffer, DRAWS / 2 + 300 * round..DRAWS));
            steps.extend(drawing(
                (draws.reads, draws.corners),
                source,
                ScissorBox::new(5, 20, 40, 7),
            ));
            let onto = PassColor::cleared(target, [0.0; 4]);
            let mut work = vec![pass(vec![onto], None, steps)];
            work.push(left.copy(b, format!("round-{round}"), target)?);
            queued.push(Queued { other: false, work });
        }
        let clear = PassColor::cleared(source, [0.0, 1.0, 0.0, 1.0]);
        queued.push(Queued {
            other: false,
            work: vec![pass(vec![clear], None, Vec::new())],
        });
        b.render_as_encoded(&queued)?;
        left.show(b)
    });
}

fn passes(b: &mut Bench<'_>) {
    const PASSES: u32 = 400;
    b.row("four-hundred", |b| {
        let draws = Draws::new(b)?;
        let raises = b.kernel("compute_orders", "raise_words")?;
        let buffer = b.buffer(&rectangles(0..DRAWS, 0))?;
        let words = b.words(&[0xff00_0000; 64])?;
        let by = b.words(&[0x0000_0301])?;
        let targets = [
            b.target(&TargetSpec::read(FORMAT, SIDES))?,
            b.target(&TargetSpec::read(FORMAT, SIDES))?,
        ];
        let mut left = Left::default();
        let mut work: Vec<_> = [[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]]
            .into_iter()
            .zip(targets)
            .map(|(clear, target)| pass(vec![PassColor::cleared(target, clear)], None, Vec::new()))
            .collect();
        for n in 0..PASSES {
            let [into, from] = [targets[n as usize % 2], targets[1 - n as usize % 2]];
            // A part of what the other holds, and one rectangle.
            let part = ScissorBox::new(
                (n * 7 % 40).into(),
                (n * 5 % 20).into(),
                (8 + n % 16).into(),
                (4 + n % 8).into(),
            );
            let of = n * 37 % DRAWS;
            let steps = draws.over(from, part, buffer, of..of + 1);
            work.push(pass(vec![PassColor::loaded(into)], None, steps));
            if n % 10 == 3 {
                work.push(RenderWork::CopyTexture {
                    from: into,
                    from_origin: [n % 30, n % 16],
                    size: [20, 9],
                    into: from,
                    into_origin: [n * 3 % 44, n * 11 % 23],
                });
            }
            if n % 16 == 9 {
                work.push(over_words(raises, vec![(words, 0), (by, 0)], 64));
                work.push(RenderWork::WriteTextureAt {
                    from: words,
                    offset: 0,
                    row_pitch: 64,
                    size: [16, 4],
                    texture: from,
                    origin: [n % 48, n % 28],
                });
            }
            if n % 100 == 99 {
                work.push(left.copy(b, format!("behind-{n}"), into)?);
            }
        }
        work.push(left.copy(b, "other".to_owned(), targets[0])?);
        b.render(&work)?;
        left.show(b)
    });
}

fn let_go(b: &mut Bench<'_>) {
    b.row("two-thousand-draws", |b| {
        let draws = Draws::new(b)?;
        let mut textures = Vec::new();
        for seed in 0..2 {
            let texture = b.target(&TargetSpec::read(FORMAT, SIDES).shared())?;
            textures.push((texture, texels(4 + seed)));
        }
        let [first, last] = [textures[0].0, textures[1].0];
        let buffer = b.buffer(&rectangles(0..DRAWS, 0))?;
        let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
        let mut left = Left::default();
        let mut work: Vec<_> = textures
            .into_iter()
            .map(|(texture, bytes)| RenderWork::ReplaceRegion {
                texture,
                origin: [0, 0],
                size: SIDES,
                row_pitch: ROW,
                bytes,
            })
            .collect();
        let mut steps = draws.over(first, WHOLE, buffer, 200..DRAWS);
        steps.extend(drawing(
            (draws.reads, draws.corners),
            last,
            ScissorBox::new(11, 13, 30, 12),
        ));
        work.extend([
            pass(vec![PassColor::cleared(target, [0.0; 4])], None, steps),
            left.copy(b, "texels".to_owned(), target)?,
            RenderWork::Release(Released::Buffer(buffer)),
            RenderWork::Release(Released::Texture(first)),
            RenderWork::Release(Released::Texture(last)),
        ]);
        b.render(&work)?;
        left.show(b)
    });
}

fn mesh(b: &mut Bench<'_>) {
    const RECTANGLES: u32 = 512;
    for (name, managed) in [("shared", false), ("managed", true)] {
        b.row(name, |b| {
            let draws = Draws::new(b)?;
            let buffer = held(b, managed, &rectangles(0..RECTANGLES, 0))?;
            let other = b.buffer(&rectangles(0..RECTANGLES, 5000))?;
            let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
            let mut left = Left::default();
            // Frames that draw the buffer as it is behind `first`; the last ones are shown.
            let mut frames = |b: &mut Bench<'_>, name: &str, count: u32, first: Vec<RenderWork>| {
                let mut first = Some(first);
                let mut queued = Vec::new();
                for frame in 0..count {
                    let mut work = first.take().unwrap_or_default();
                    let mut steps = vec![RenderStep::Pipeline(draws.solid)];
                    steps.extend(drawn_from(buffer, 0..RECTANGLES));
                    let onto = PassColor::cleared(target, [0.0; 4]);
                    work.push(pass(vec![onto], None, steps));
                    if frame == 0 || frame + 1 == count {
                        work.push(left.copy(b, format!("{name}/frame-{frame}"), target)?);
                    }
                    queued.push(Queued { other: false, work });
                }
                b.render_as_encoded(&queued)
            };
            frames(b, "as-made", 10, Vec::new())?;
            let modify = |of: std::ops::Range<u32>, by| RenderWork::ModifyBuffer {
                buffer,
                offset: u64::from(2 * SLOT * of.start),
                bytes: rectangles(of, by),
            };
            frames(b, "written-by-the-host", 10, vec![modify(70..90, 3000)])?;
            let copy = RenderWork::CopyBuffer {
                from: other,
                from_offset: u64::from(2 * SLOT * 200),
                into: buffer,
                into_offset: u64::from(2 * SLOT * 100),
                length: u64::from(2 * SLOT * 60),
            };
            frames(b, "copied-into", 10, vec![copy])?;
            let fill = RenderWork::FillBuffer {
                buffer,
                offset: u64::from(2 * SLOT * 300 + SLOT),
                length: SLOT.into(),
                value: 0,
            };
            frames(b, "filled-in-part", 10, vec![fill])?;
            frames(b, "written-once-more", 3, vec![modify(0..3, 4000)])?;
            left.show(b)
        });
    }
}

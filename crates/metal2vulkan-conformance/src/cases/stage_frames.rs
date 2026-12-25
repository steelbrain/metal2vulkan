//! What the stages of one draw leave in memory for the next one, over several frames in flight:
//! vertices a vertex function keeps, counts a fragment function adds to, and a second picture it
//! writes.
//!
//! - `vertices-captured-then-drawn`: a vertex function that returns nothing keeps the vertices of a
//!   dozen boxes, which the next pass draws, in one buffer and in two by turns.
//! - `vertices-captured-and-drawn-in-one-pass`: the same inside one pass, behind a barrier.
//! - `fragments-counted-then-drawn-as-bars`: a word a tile, added to by the frame's draws, copied out,
//!   and read by the vertex function of the next pass; the words start again or go on.
//! - `fragments-counted-behind-a-depth`: the same behind boxes that lie nearer, where the function
//!   asks for early tests and where it does not, and then runs for the hidden pixels too.
//! - `picture-mirrored-by-a-fragment-function`: the second picture drawn by the next pass, and written
//!   on by the next frame.
//!
//! Every box covers whole pixels and every colour is a code of its format. No two fragments write one
//! texel, and the counts are sums, so no answer rests on an order Metal does not state.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a few rectangles over 64 by 32 pixels, and every store is in its buffer's
//! or its texture's bounds.

use super::frame_steps::{depth_state, plain, CORNERS};
use super::frame_targets::{drawing, pass};
use super::gpu_frames::rectangles;
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, PassColor, PassDepth, Plane, Queued, ReadAt, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, StageFunction, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    BarrierScope, CompareFunction, PixelFormat, PrimitiveType, RenderStages,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("vertices-captured-then-drawn", captured),
        Scene::new("vertices-captured-and-drawn-in-one-pass", in_one_pass),
        Scene::new("fragments-counted-then-drawn-as-bars", counted),
        Scene::new("fragments-counted-behind-a-depth", behind_a_depth),
        Scene::new("picture-mirrored-by-a-fragment-function", mirrored),
    ]
}

const FIXTURE: &str = "stage_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;
const SCREEN: [u32; 2] = [64, 32];
const LENGTH: usize = 4 * (SCREEN[0] * SCREEN[1]) as usize;
const BOXES: u32 = 12;
const FRAMES: u32 = 5;
/// The bytes of a captured vertex.
const POINT: u32 = 32;
/// The sides of a tile, and the tiles in a row and in all.
const TILE: u32 = 8;
const ACROSS: u32 = SCREEN[0] / TILE;
const TILES: u32 = ACROSS * SCREEN[1] / TILE;

/// Box `n` of set `seed`, inside the screen once moved by at most 8 pixels each way: its place and
/// sides, its colour and its depth, a multiple of one in 64 that no other box of a set has.
fn boxes(seed: u32, count: u32) -> Vec<u32> {
    (0..count)
        .flat_map(|n| {
            let k = seed * 31 + n;
            let size = [5 + k * 7 % 17, 3 + k * 5 % 11];
            let at = [k * 13 % (57 - size[0]), k * 11 % (25 - size[1])];
            let color = 0xff00_0000 | (k.wrapping_mul(0x0035_1b0d) & 0x00ff_ff00);
            let depth = (1 + n * 5 % 63) as f32 / 64.0;
            [at[0], at[1], size[0], size[1], color, depth.to_bits()]
        })
        .collect()
}

/// The move of a frame's boxes and the size of the screen.
fn look(b: &mut Bench<'_>, frame: u32) -> Result<Handle, Abort> {
    b.words(&[frame * 3 % 8, frame * 5 % 8, SCREEN[0], SCREEN[1]])
}

fn drawn_by(
    b: &mut Bench<'_>,
    vertex: &str,
    fragment: &str,
    depth: Option<PixelFormat>,
) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new(vertex, fragment, &colors).depth_stencil(depth, None);
    b.pipeline(FIXTURE, &spec)
}

/// The pipeline that keeps vertices, over the screen's format.
fn captures(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    let mut spec = RenderPipelineSpec::of(StageFunction::named("stf_capture"), None, &colors);
    spec.rasterization = false;
    b.pipeline(FIXTURE, &spec)
}

/// The command buffers so far and what each copies out.
#[derive(Default)]
pub(super) struct Frames {
    queued: Vec<Queued>,
    left: Vec<(String, Handle, usize, Element, u32)>,
}

impl Frames {
    /// The copy of the whole of `texture`, of four bytes a texel.
    pub(super) fn copy(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        texture: Handle,
    ) -> Result<RenderWork, Abort> {
        let into = b.zeroed(LENGTH)?;
        self.left
            .push((name, into, LENGTH, Element::U8, 4 * SCREEN[0]));
        Ok(RenderWork::ReadTexture {
            texture,
            into,
            offset: 0,
            row_pitch: 4 * SCREEN[0],
            size: SCREEN,
            plane: Plane::Whole,
            at: ReadAt::BASE,
        })
    }

    /// The copy of the counts.
    fn counts(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        counts: Handle,
    ) -> Result<RenderWork, Abort> {
        self.words(b, name, counts, TILES)
    }

    /// The copy of `count` words of `buffer`.
    pub(super) fn words(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        buffer: Handle,
        count: u32,
    ) -> Result<RenderWork, Abort> {
        let length = 4 * count as usize;
        let into = b.zeroed(length)?;
        let across = count.min(ACROSS);
        self.left.push((name, into, length, Element::U32, across));
        Ok(RenderWork::CopyBuffer {
            from: buffer,
            from_offset: 0,
            into,
            into_offset: 0,
            length: length as u64,
        })
    }

    pub(super) fn push(&mut self, work: Vec<RenderWork>) {
        self.push_on(false, work);
    }

    /// [`Frames::push`], on the device's other queue where `other`.
    pub(super) fn push_on(&mut self, other: bool, work: Vec<RenderWork>) {
        self.queued.push(Queued { other, work });
    }

    fn run(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        b.render_on_queues(&self.queued)?;
        self.show(b)
    }

    /// [`Frames::run`], each frame committed as soon as it is encoded.
    pub(super) fn run_as_encoded(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        b.render_as_encoded(&self.queued)?;
        self.show(b)
    }

    fn show(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        for (name, buffer, length, element, across) in self.left {
            let bytes = b.read(buffer, length)?;
            b.shows(&name, bytes, element, across);
        }
        Ok(())
    }
}

/// The steps that keep the vertices of the boxes of `list` in `points`.
fn capturing(pipeline: Handle, list: Handle, look: Handle, points: Handle) -> Vec<RenderStep> {
    vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(list, 0),
        RenderStep::vertex_buffer(look, 1),
        RenderStep::vertex_buffer(points, 2),
        rectangles(BOXES),
    ]
}

/// The steps that draw the vertices `points` holds.
fn showing(pipeline: Handle, points: Handle) -> [RenderStep; 3] {
    [
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(points, 0),
        RenderStep::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 6 * BOXES,
            instances: 1,
        },
    ]
}

fn captured(b: &mut Bench<'_>) {
    for (name, buffers) in [("one-buffer", 1), ("two-buffers", 2)] {
        b.row(name, |b| {
            let captures = captures(b)?;
            let shows = drawn_by(b, "stf_point", "stf_color", None)?;
            let list = b.words(&boxes(1, BOXES))?;
            let mut points = Vec::new();
            for _ in 0..buffers {
                points.push(b.zeroed((6 * BOXES * POINT) as usize)?);
            }
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let points = points[frame as usize % points.len()];
                let steps = capturing(captures, list, look(b, frame)?, points);
                let work = vec![
                    pass(vec![PassColor::loaded(screen)], None, steps),
                    pass(
                        vec![PassColor::cleared(screen, [0.0; 4])],
                        None,
                        showing(shows, points).into(),
                    ),
                    frames.copy(b, format!("frame-{frame}"), screen)?,
                ];
                frames.push(work);
            }
            frames.run(b)
        });
    }
}

fn in_one_pass(b: &mut Bench<'_>) {
    b.row("five-frames", |b| {
        let captures = captures(b)?;
        let shows = drawn_by(b, "stf_point", "stf_color", None)?;
        let list = b.words(&boxes(2, BOXES))?;
        let points = b.zeroed((6 * BOXES * POINT) as usize)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            // Twice a pass: the second list takes the first one's place behind its draw.
            let mut steps = Vec::new();
            for turn in 0..2 {
                if turn > 0 {
                    steps.push(VERTICES_BEHIND_VERTICES);
                }
                let look = look(b, 2 * frame + turn)?;
                steps.extend(capturing(captures, list, look, points));
                steps.push(VERTICES_BEHIND_VERTICES);
                steps.extend(showing(shows, points));
            }
            let work = vec![
                pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run(b)
    });
}
const VERTICES_BEHIND_VERTICES: RenderStep = RenderStep::BarrierScope {
    scope: BarrierScope::BUFFERS,
    after: RenderStages::VERTEX,
    before: RenderStages::VERTEX,
};

/// What counts fragments, and the words it counts in.
struct Counts {
    counts: Handle,
    tiles: Handle,
}

impl Counts {
    fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        Ok(Self {
            counts: b.zeroed(4 * TILES as usize)?,
            tiles: b.words(&[TILE, ACROSS])?,
        })
    }

    /// The words, zero again.
    fn again(&self) -> RenderWork {
        RenderWork::FillBuffer {
            buffer: self.counts,
            offset: 0,
            length: u64::from(4 * TILES),
            value: 0,
        }
    }

    /// The steps that draw the boxes of `list` and count their fragments.
    fn drawing(&self, pipeline: Handle, list: Handle, look: Handle) -> [RenderStep; 6] {
        [
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(list, 0),
            RenderStep::vertex_buffer(look, 1),
            RenderStep::fragment_buffer(self.counts, 0),
            RenderStep::fragment_buffer(self.tiles, 1),
            rectangles(BOXES),
        ]
    }
}

fn counted(b: &mut Bench<'_>) {
    for (name, again) in [("from-nothing", true), ("on-top-of-the-last", false)] {
        b.row(name, |b| {
            let counts = drawn_by(b, "stf_box", "stf_count", None)?;
            let bars = drawn_by(b, "stf_bar", "stf_color", None)?;
            let words = Counts::new(b)?;
            // A bar is two pixels wide, and a pixel high for each eight fragments.
            let bar = b.words(&[2, 8, SCREEN[0], SCREEN[1]])?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let list = b.words(&boxes(3 + frame, BOXES))?;
                let mut work = Vec::new();
                if again {
                    work.push(words.again());
                }
                let steps = words.drawing(counts, list, look(b, frame)?);
                let clear = PassColor::cleared(screen, [0.0; 4]);
                work.push(pass(vec![clear], None, steps.into()));
                work.push(frames.counts(b, format!("frame-{frame}/counts"), words.counts)?);
                let steps = vec![
                    RenderStep::Pipeline(bars),
                    RenderStep::vertex_buffer(words.counts, 0),
                    RenderStep::vertex_buffer(bar, 1),
                    rectangles(TILES),
                ];
                work.push(pass(vec![PassColor::loaded(screen)], None, steps));
                work.push(frames.copy(b, format!("frame-{frame}/screen"), screen)?);
                frames.push(work);
            }
            frames.run(b)
        });
    }
}

fn behind_a_depth(b: &mut Bench<'_>) {
    for (name, fragment) in [
        ("every-fragment", "stf_count"),
        ("early-tests", "stf_count_seen"),
    ] {
        b.row(name, |b| {
            let counts = drawn_by(b, "stf_box", fragment, Some(DEPTH))?;
            let nearer = depth_state(b, CompareFunction::Less, true)?;
            let words = Counts::new(b)?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let depth = b.target(&TargetSpec::plain(DEPTH, SCREEN))?;
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let list = b.words(&boxes(10 + frame, BOXES))?;
                let mut steps = vec![RenderStep::DepthStencilState(nearer)];
                // Moved a little and drawn again behind what the first draw left nearer.
                steps.extend(words.drawing(counts, list, look(b, frame)?));
                steps.extend(words.drawing(counts, list, look(b, frame + 1)?));
                let clear = PassColor::cleared(screen, [0.0; 4]);
                let work = vec![
                    words.again(),
                    pass(vec![clear], Some(PassDepth::cleared(depth, 1.0)), steps),
                    frames.counts(b, format!("frame-{frame}/counts"), words.counts)?,
                    frames.copy(b, format!("frame-{frame}/screen"), screen)?,
                ];
                frames.push(work);
            }
            frames.run(b)
        });
    }
}

fn mirrored(b: &mut Bench<'_>) {
    b.row("five-frames", |b| {
        let mirrors = drawn_by(b, "stf_box", "stf_mirror", None)?;
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let corners = b.floats(&CORNERS)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mirror = b.target(&TargetSpec::read(FORMAT, SCREEN).written())?;
        let shown = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let clear = PassColor::cleared(mirror, [0.0, 0.0, 1.0, 1.0]);
        b.render(&[pass(vec![clear], None, Vec::new())])?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            // Three boxes that share no pixel.
            let words: Vec<u32> = (0..3)
                .flat_map(|n| {
                    let k = 3 * frame + n;
                    let color = 0xff00_0000 | (k + 1).wrapping_mul(0x0023_310b);
                    let at = [1 + 20 * n + k % 5, k * 7 % 12];
                    [at[0], at[1], 5 + k * 3 % 9, 6 + k % 8, color, 0]
                })
                .collect();
            let list = b.words(&words)?;
            let still = b.words(&[0, 0, SCREEN[0], SCREEN[1]])?;
            let steps = vec![
                RenderStep::Pipeline(mirrors),
                RenderStep::vertex_buffer(list, 0),
                RenderStep::vertex_buffer(still, 1),
                RenderStep::FragmentTexture {
                    texture: mirror,
                    index: 0,
                },
                rectangles(3),
            ];
            let onto = match frame {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let whole = ScissorBox::new(0, 0, SCREEN[0].into(), SCREEN[1].into());
            let work = vec![
                pass(vec![onto], None, steps),
                pass(
                    vec![PassColor::cleared(shown, [0.0; 4])],
                    None,
                    drawing((reads, corners), mirror, whole),
                ),
                frames.copy(b, format!("frame-{frame}/mirror"), shown)?,
                frames.copy(b, format!("frame-{frame}/screen"), screen)?,
            ];
            frames.push(work);
        }
        frames.run(b)
    });
}

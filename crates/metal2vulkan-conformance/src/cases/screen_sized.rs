//! Pictures of a screen's size. A GPU keeps a large target's colours, depths and samples packed and
//! clears one by a note beside it, and unpacks it for a command that cannot read it so, where a target of
//! a few texels is plain memory in every driver we know of. The other families' targets are of a few
//! texels, for their recordings' sake; these are 1600 by 900, and a kernel folds each picture into a
//! word a tile.
//!
//! - `large-screen-redrawn-where-it-changed`: hundreds of boxes, then rounds that load the screen and draw
//!   inside a scissor.
//! - `large-layers-drawn-and-laid-over`: two layers cleared to colours of their own and drawn into, and
//!   parts of them drawn over a screen, for frames that change one of the two.
//! - `large-target-written-by-each-in-turn`: one target that a pass, a copy, an upload and a kernel
//!   write a part of by turns, each looked at.
//! - `large-depth-tested-after-each-writer`: a depth drawn, tested for equality from the last box to the
//!   first, written in part by a copy and by a draw, and tested again.
//! - `large-samples-kept-then-resolved`: four samples a pixel, kept from pass to pass and resolved.
//!
//! Each box's place, size, distance and colour come of its number by integers in the vertex function, its
//! edges lie between pixels, and every colour is a code of an 8-bit channel, so no answer rests on how a
//! GPU rounds. A tile's word is the sum of its texels' codes, each times an odd word of its place's own,
//! so a texel that differs shows, whichever thread adds it when.
//!
//! # Why this family is safe
//!
//! A pass draws at most 400 rectangles of at most 400 by 300 pixels, a few milliseconds on any GPU
//! the suite runs on. The kernels run once a texel and loop nowhere.

use super::frame_steps::depth_state;
use super::frame_targets::{loaded, pass};
use super::gpu_frames::rectangles;
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, PassDepth, Queued, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("large-screen-redrawn-where-it-changed", redrawn),
        Scene::new("large-layers-drawn-and-laid-over", layers),
        Scene::new("large-target-written-by-each-in-turn", in_turn),
        Scene::new("large-depth-tested-after-each-writer", depths),
        Scene::new("large-samples-kept-then-resolved", samples),
    ]
}

pub(super) const FIXTURE: &str = "screen_feeds";
pub(super) const FORMAT: PixelFormat = PixelFormat::BGRA8Unorm;
pub(super) const SCREEN: [u32; 2] = [1600, 900];
/// The sides of a tile, and how many there are across and down.
const TILE: u32 = 100;
const TILES: [u32; 2] = [SCREEN[0] / TILE, SCREEN[1] / TILE];
const SUMS: usize = 4 * (TILES[0] * TILES[1]) as usize;

/// A colour whose channels are the codes `r`, `g` and `b`.
pub(super) fn codes(r: u32, g: u32, b: u32) -> [f64; 4] {
    [r, g, b, 255].map(|code| f64::from(code) / 255.0)
}

/// What draws boxes, draws a texture and folds one into its tiles' words, and the work so far.
pub(super) struct Large {
    pub(super) boxes: Handle,
    pub(super) reads: Handle,
    sums: Handle,
    tiles: Handle,
    pub(super) work: Vec<RenderWork>,
    left: Vec<(String, Handle)>,
}

impl Large {
    pub(super) fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        Ok(Self {
            boxes: drawn_by(b, ("scd_box", "scd_color"), None, 1)?,
            reads: drawn_by(b, ("scd_whole", "scd_read"), None, 1)?,
            sums: b.kernel(FIXTURE, "scd_sums")?,
            tiles: b.words(&[TILE, TILES[0]])?,
            work: Vec::new(),
            left: Vec::new(),
        })
    }

    /// Folds `texture` as the work so far leaves it, to be shown as `name`.
    pub(super) fn look(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        texture: Handle,
    ) -> Result<(), Abort> {
        self.look_at(b, name, texture, SCREEN)
    }

    /// [`Large::look`] at a texture of `size` texels.
    pub(super) fn look_at(
        &mut self,
        b: &mut Bench<'_>,
        name: String,
        texture: Handle,
        size: [u32; 2],
    ) -> Result<(), Abort> {
        let into = b.zeroed(SUMS)?;
        self.work.push(RenderWork::Dispatch(Dispatch {
            pipeline: self.sums,
            buffers: vec![(into, 0), (self.tiles, 0)],
            textures: vec![texture],
            grid: [size[0], size[1], 1],
            threads: [size[0].min(16), size[1].min(16), 1],
        }));
        self.left.push((name, into));
        Ok(())
    }

    /// Ends the command buffer the work so far is of.
    pub(super) fn commit(self, queued: &mut Vec<Queued>) -> Self {
        queued.push(Queued {
            other: false,
            work: self.work,
        });
        Self {
            work: Vec::new(),
            ..self
        }
    }

    /// Commits every command buffer, one behind another, and shows each look.
    pub(super) fn shows(self, b: &mut Bench<'_>, queued: &[Queued]) -> Result<(), Abort> {
        b.render_on_queues(queued)?;
        for (name, into) in self.left {
            let bytes = b.read(into, SUMS)?;
            b.shows(&name, bytes, Element::U32, TILES[0]);
        }
        Ok(())
    }
}

/// The pipeline of two of the fixture's functions, over `depth` and of `samples`.
fn drawn_by(
    b: &mut Bench<'_>,
    (vertex, fragment): (&str, &str),
    depth: Option<PixelFormat>,
    samples: u32,
) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new(vertex, fragment, &colors)
        .depth_stencil(depth, None)
        .multisampled(samples);
    b.pipeline(FIXTURE, &spec)
}

/// Which boxes a draw takes: their seed, how many, and whether the last is first.
#[derive(Clone, Copy)]
pub(super) struct Boxes {
    seed: u32,
    count: u32,
    turned: bool,
}

impl Boxes {
    pub(super) const fn of(seed: u32, count: u32) -> Self {
        Self {
            seed,
            count,
            turned: false,
        }
    }

    pub(super) const fn turned(mut self) -> Self {
        self.turned = true;
        self
    }

    /// The steps that draw them through `pipeline`.
    pub(super) fn steps(
        self,
        b: &mut Bench<'_>,
        pipeline: Handle,
    ) -> Result<[RenderStep; 3], Abort> {
        self.steps_over(b, pipeline, SCREEN)
    }

    /// The steps that draw them over a target of `size` pixels.
    pub(super) fn steps_over(
        self,
        b: &mut Bench<'_>,
        pipeline: Handle,
        [width, height]: [u32; 2],
    ) -> Result<[RenderStep; 3], Abort> {
        let turned = u32::from(self.turned);
        let look = b.words(&[self.seed, 0, self.count, turned, width, height, 400, 300])?;
        Ok([
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(look, 0),
            rectangles(self.count),
        ])
    }
}

/// The scissor of the `size` pixels at `at`.
pub(super) fn cut([x, y]: [u32; 2], [width, height]: [u32; 2]) -> RenderStep {
    let box_ = ScissorBox::new(x.into(), y.into(), width.into(), height.into());
    RenderStep::Scissor(box_)
}

/// The steps that draw what `texture` holds of the `size` pixels at `at`.
pub(super) fn laid(
    pipeline: Handle,
    texture: Handle,
    at: [u32; 2],
    size: [u32; 2],
) -> [RenderStep; 4] {
    [
        RenderStep::Pipeline(pipeline),
        RenderStep::FragmentTexture { texture, index: 0 },
        cut(at, size),
        draw(PrimitiveType::Triangle, 6),
    ]
}

fn redrawn(b: &mut Bench<'_>) {
    b.row("six-rounds", |b| {
        let mut large = Large::new(b)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut queued = Vec::new();
        for round in 0..6u32 {
            let mut steps = Vec::new();
            let onto = if round == 0 {
                PassColor::cleared(screen, codes(17, 34, 51))
            } else {
                // A part whose edges lie on no power of two.
                steps.push(cut([131 * round, 57 * round], [611, 333]));
                PassColor::loaded(screen)
            };
            // The second round clears nothing and draws little.
            let count = if round == 1 { 3 } else { 300 };
            steps.extend(Boxes::of(1 + round, count).steps(b, large.boxes)?);
            large.work.push(pass(vec![onto], None, steps));
            large.look(b, format!("round-{round}"), screen)?;
            large = large.commit(&mut queued);
        }
        large.shows(b, &queued)
    });
}

fn layers(b: &mut Bench<'_>) {
    b.row("five-frames", |b| {
        let mut large = Large::new(b)?;
        let layers = [
            b.target(&TargetSpec::read(FORMAT, SCREEN))?,
            b.target(&TargetSpec::read(FORMAT, SCREEN))?,
        ];
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut queued = Vec::new();
        for frame in 0..5u32 {
            for (at, layer) in (0u32..).zip(layers) {
                // The first frame draws both, and each frame after it one of the two.
                if frame > 0 && frame % 2 != at {
                    continue;
                }
                // The third frame only clears.
                let steps = match frame {
                    2 => Vec::new(),
                    _ => Boxes::of(10 + 2 * frame + at, 40)
                        .steps(b, large.boxes)?
                        .into(),
                };
                let clear = codes(90 + 7 * frame, 200 - 50 * at, 33 + frame);
                let onto = PassColor::cleared(layer, clear);
                large.work.push(pass(vec![onto], None, steps));
            }
            let mut steps = Vec::new();
            steps.extend(laid(large.reads, layers[0], [0, 0], SCREEN));
            for part in 0..3 {
                let at = [101 + 450 * part, 77 + 111 * part + 20 * frame];
                steps.extend(laid(large.reads, layers[1], at, [333, 401]));
            }
            let onto = PassColor::cleared(screen, [0.0; 4]);
            large.work.push(pass(vec![onto], None, steps));
            large.look(b, format!("frame-{frame}"), screen)?;
            large = large.commit(&mut queued);
        }
        large.shows(b, &queued)
    });
}

fn in_turn(b: &mut Bench<'_>) {
    b.row("three-rounds", |b| {
        written_by_turns(b, PixelFormat::RGBA8Unorm, |b| {
            b.target(&TargetSpec::read(PixelFormat::RGBA8Unorm, SCREEN).written())
        })
    });
}

/// Three rounds in which a pass, a copy, an upload, a pass again and a kernel each write a part of the
/// one target of `format` that `make` makes, and a look at it behind each.
pub(super) fn written_by_turns(
    b: &mut Bench<'_>,
    format: PixelFormat,
    make: impl FnOnce(&mut Bench<'_>) -> Result<Handle, Abort>,
) -> Result<(), Abort> {
    const UPLOADED: [u32; 2] = [500, 123];
    let mut large = Large::new(b)?;
    let colors = [Some(ColorState::new(format))];
    let spec = RenderPipelineSpec::new("scd_box", "scd_color", &colors);
    let boxes = b.pipeline(FIXTURE, &spec)?;
    let stamps = b.kernel(FIXTURE, "scd_stamp")?;
    let target = make(b)?;
    let other = b.target(&TargetSpec::read(format, SCREEN))?;
    let mut queued = Vec::new();
    for round in 0..3u32 {
        let drawn = |b: &mut Bench<'_>, onto, seed, count| {
            let steps = Boxes::of(seed, count).steps(b, boxes)?;
            Ok(pass(vec![onto], None, steps.into()))
        };
        let clear = PassColor::cleared(other, codes(1 + round, 2, 3));
        let work = drawn(b, clear, 40 + round, 60)?;
        large.work.push(work);
        let onto = match round {
            0 => PassColor::cleared(target, codes(250, 128, 5)),
            _ => PassColor::loaded(target),
        };
        let work = drawn(b, onto, 30 + round, 25)?;
        large.work.push(work);
        large.look(b, format!("round-{round}/drawn"), target)?;
        large.work.push(RenderWork::CopyTexture {
            from: other,
            from_origin: [37 + round, 11],
            size: [700, 500],
            into: target,
            into_origin: [411, 203 + 60 * round],
        });
        large.look(b, format!("round-{round}/copied"), target)?;
        let texels: Vec<u32> = (0..UPLOADED[0] * UPLOADED[1])
            .map(|n| 0xff00_0000 | n.wrapping_mul(2_654_435 + round))
            .collect();
        large.work.push(RenderWork::WriteTextureAt {
            from: b.words(&texels)?,
            offset: 0,
            row_pitch: 4 * UPLOADED[0],
            size: UPLOADED,
            texture: target,
            origin: [1003, 90 * round + 5],
        });
        large.look(b, format!("round-{round}/uploaded"), target)?;
        let work = drawn(b, PassColor::loaded(target), 50 + round, 4)?;
        large.work.push(work);
        large.work.push(RenderWork::Dispatch(Dispatch {
            pipeline: stamps,
            buffers: vec![(b.words(&[round])?, 0)],
            textures: vec![target],
            grid: [900, 700, 1],
            threads: [16, 16, 1],
        }));
        large.look(b, format!("round-{round}/stamped"), target)?;
        large = large.commit(&mut queued);
    }
    large.shows(b, &queued)
}

fn depths(b: &mut Bench<'_>) {
    for (name, format) in [
        ("depth32float", PixelFormat::Depth32Float),
        ("depth16unorm", PixelFormat::Depth16Unorm),
        ("depth32float-stencil8", PixelFormat::Depth32FloatStencil8),
    ] {
        b.row(name, |b| {
            let mut large = Large::new(b)?;
            let depth = b.target(&TargetSpec::read(format, SCREEN))?;
            let other = b.target(&TargetSpec::read(format, SCREEN))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let boxes = drawn_by(b, ("scd_box", "scd_color"), Some(format), 1)?;
            let nearer = depth_state(b, CompareFunction::Less, true)?;
            let alike = depth_state(b, CompareFunction::Equal, false)?;
            let farther = depth_state(b, CompareFunction::Greater, false)?;
            let first = Boxes::of(60, 300);
            let tested = |b: &mut Bench<'_>, state, seen: Boxes, onto: PassDepth, clear| {
                let mut steps = vec![RenderStep::DepthStencilState(state)];
                steps.extend(seen.steps(b, boxes)?);
                let color = PassColor::cleared(screen, clear);
                Ok(pass(vec![color], Some(onto), steps))
            };
            let kept = |texture| PassDepth::cleared(texture, 1.0).stored(StoreAction::Store);
            let mut queued = Vec::new();
            let work = tested(b, nearer, first, kept(depth), codes(9, 8, 7))?;
            large.work.push(work);
            large.look(b, "nearest".to_owned(), screen)?;
            // The same boxes from the last to the first: each pixel's nearest again, by its depth alone.
            let work = tested(b, alike, first.turned(), loaded(depth), codes(6, 5, 4))?;
            large.work.push(work);
            large.look(b, "alike".to_owned(), screen)?;
            large = large.commit(&mut queued);
            let work = tested(b, nearer, Boxes::of(61, 200), kept(other), codes(3, 2, 1))?;
            large.work.push(work);
            // A copy between depth textures takes the whole of one.
            large.work.push(RenderWork::CopyTexture {
                from: other,
                from_origin: [0, 0],
                size: SCREEN,
                into: depth,
                into_origin: [0, 0],
            });
            let work = tested(
                b,
                farther,
                Boxes::of(62, 100),
                loaded(depth),
                codes(20, 30, 40),
            )?;
            large.work.push(work);
            large.look(b, "copied-over".to_owned(), screen)?;
            let mut steps = vec![
                RenderStep::DepthStencilState(nearer),
                cut([203, 101], [777, 555]),
            ];
            steps.extend(Boxes::of(63, 50).steps(b, boxes)?);
            let color = PassColor::loaded(screen);
            large.work.push(pass(
                vec![color],
                Some(loaded(depth).stored(StoreAction::Store)),
                steps,
            ));
            let work = tested(
                b,
                farther,
                Boxes::of(64, 100),
                loaded(depth),
                codes(50, 60, 70),
            )?;
            large.work.push(work);
            large.look(b, "drawn-over".to_owned(), screen)?;
            large = large.commit(&mut queued);
            large.shows(b, &queued)
        });
    }
}

fn samples(b: &mut Bench<'_>) {
    b.row("four-passes", |b| {
        let mut large = Large::new(b)?;
        let boxes = drawn_by(b, ("scd_box", "scd_color"), None, 4)?;
        let held = b.target(&TargetSpec::plain(FORMAT, SCREEN).multisampled(4))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut queued = Vec::new();
        for turn in 0..4u32 {
            let onto = match turn {
                0 => PassColor::cleared(held, codes(77, 88, 99)),
                _ => PassColor::loaded(held),
            };
            let onto = onto
                .resolving(screen)
                .stored(StoreAction::StoreAndMultisampleResolve);
            let mut steps = Vec::new();
            if turn > 0 {
                steps.push(cut([97 * turn, 201 * (turn - 1)], [901, 277]));
            }
            steps.extend(Boxes::of(70 + turn, 80).steps(b, boxes)?);
            large.work.push(pass(vec![onto], None, steps));
            large.look(b, format!("pass-{turn}"), screen)?;
            large = large.commit(&mut queued);
        }
        large.shows(b, &queued)
    });
}

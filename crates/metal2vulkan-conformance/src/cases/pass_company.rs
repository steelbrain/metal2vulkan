//! What a pass answers where several of its features meet in one draw: a read of a colour it draws
//! into beside other targets, samples, discards, returned depths and overlapping rectangles; eight
//! targets of three types whose state differs; counts of samples beside the same functions, used by a
//! kernel and by indirect draws; and a stencil of two faces and of the shader's own values, over one
//! sample and over four.
//!
//! - `fetch-beside-other-targets`: three targets, one of which the draws read, stored or memoryless,
//!   then a draw that reads two and writes the third.
//! - `fetch-beside-depth-and-discard`: draws that read the colour under them behind a depth they test
//!   and write, by functions that discard, return a depth or ask for early tests.
//! - `fetch-of-samples`: the same reads sample by sample, over four samples that differ, and over
//!   memoryless samples that resolve.
//! - `fetch-overlapping-in-one-draw`: rectangles of one draw over each other, each a read of what the
//!   last left; the pixels two of them share stand apart from the others.
//! - `eight-targets-apart`: eight targets of three types under masks and blends of their own, with one
//!   that no draw writes, one that no attachment holds, states that change between draws, and a second
//!   pass that loads some and clears the others.
//! - `counts-beside-tests-then-used`: samples counted of functions that discard, mask and return
//!   depths, summed by a kernel, copied, taken by indirect draws, and counted again at one offset.
//! - `stencil-of-two-faces-in-one-draw`: rectangles of both facings over each other in one draw, each
//!   face with its own operations, over samples that differ, resolved and read back bit by bit.
//! - `stencil-outputs-of-samples`: a fragment function's stencil beside a depth test, over one sample
//!   and over four, in draws of their own.
//! - `stencil-outputs-overlapping-in-one-draw`: the same where the rectangles of one draw overlap.
//!
//! A read of a colour makes `3 c + w` of its code `c`, `w` a word of the rectangle, so each order of
//! the draws leaves codes of its own. Every colour is a code or a small number, every depth is exact,
//! and every edge lies between pixels, so nothing rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word, or at most eight rectangles over textures of
//! 32 by 16 texels at most; no shader loops, and each buffer is as long as what is read of it.

use super::frame_steps::depth_state;
use super::frame_targets::loaded;
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::{
    LoadAction, MultisampleDepthResolveFilter, MultisampleStencilResolveFilter, StoreAction,
    VisibilityResultMode,
};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, CompareFunction, PixelFormat, PrimitiveType,
    StencilOperation,
};

/// A case whose draws read the colour under them, where a device that orders such reads between draws
/// alone says so.
const fn fetching(name: &'static str, build: fn(&mut Bench<'_>)) -> Scene {
    Scene::new(name, build).announcing(&[Degradation::UnorderedFetchWithinDraw])
}

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        fetching("fetch-beside-other-targets", beside_targets),
        fetching("fetch-beside-depth-and-discard", beside_depth),
        fetching("fetch-of-samples", of_samples),
        fetching("fetch-overlapping-in-one-draw", overlapping),
        // Every value of the target of halves is one a half holds.
        Scene::new("eight-targets-apart", eight_targets)
            .announcing(&[Degradation::HalfOutputPrecision]),
        Scene::new("counts-beside-tests-then-used", counted),
        Scene::new("stencil-of-two-faces-in-one-draw", two_faces),
        Scene::new("stencil-outputs-of-samples", stencil_outputs),
        Scene::new(
            "stencil-outputs-overlapping-in-one-draw",
            overlapping_outputs,
        ),
    ]
}

/// The fixture of every function of the family.
pub(super) const FIXTURE: &str = "pass_company";
/// The sides of every target.
const SIZE: [u32; 2] = [32, 16];
/// The format of a colour a draw reads.
const CODES: PixelFormat = PixelFormat::RGBA8Unorm;
/// The codes a target starts at.
const CLEARED: [f64; 4] = [51.0 / 255.0, 0.0, 102.0 / 255.0, 1.0];
/// Where the rectangles of a draw lie, each over some of the others.
const PLACES: [[u32; 4]; 6] = [
    [2, 1, 17, 9],
    [9, 5, 8, 10],
    [5, 3, 24, 11],
    [14, 0, 5, 16],
    [0, 7, 32, 3],
    [20, 2, 11, 13],
];

/// A rectangle of a draw.
#[derive(Clone, Copy)]
pub(super) struct Drawn {
    /// Its corner, its width and its height, in pixels.
    pub at: [u32; 4],
    pub depth: f32,
    pub word: u32,
    /// Whether it faces the other way.
    pub turned: bool,
}

impl Drawn {
    pub(super) const fn new(at: [u32; 4], depth: f32, word: u32) -> Self {
        Self {
            at,
            depth,
            word,
            turned: false,
        }
    }

    /// The whole of a target of `size`.
    pub(super) const fn whole(size: [u32; 2], word: u32) -> Self {
        Self::new([0, 0, size[0], size[1]], 0.0, word)
    }
}

/// The words of a rectangle of [`boxed`]: its corners, its depth, its word and two zeros.
pub(super) const BOX_WORDS: usize = 8;

/// The buffer `pc_boxes` reads `drawn` from, over a target of `size`.
pub(super) fn boxes(b: &mut Bench<'_>, size: [u32; 2], drawn: &[Drawn]) -> Result<Handle, Abort> {
    b.words(&boxed(size, drawn))
}

/// The words of [`boxes`].
pub(super) fn boxed(size: [u32; 2], drawn: &[Drawn]) -> Vec<u32> {
    let mut words = Vec::with_capacity(BOX_WORDS * drawn.len());
    for one in drawn {
        let [x, y, width, height] = one.at.map(|edge| edge as f32);
        let across = |edge: f32| 2.0 * edge / size[0] as f32 - 1.0;
        let up = |edge: f32| 1.0 - 2.0 * edge / size[1] as f32;
        let sides = (across(x), across(x + width));
        let (left, right) = match one.turned {
            true => (sides.1, sides.0),
            false => sides,
        };
        let corners = [left, up(y + height), right, up(y), one.depth];
        words.extend(corners.map(f32::to_bits));
        words.extend([one.word, 0, 0]);
    }
    words
}

/// A draw of its own for each rectangle, `held` their buffer, from the first on.
fn one_by_one(held: Handle, first: u64, count: u64) -> Vec<RenderStep> {
    (first..first + count)
        .flat_map(|at| {
            [
                RenderStep::VertexBuffer {
                    buffer: held,
                    offset: 32 * at,
                    index: 0,
                },
                draw(PrimitiveType::Triangle, 6),
            ]
        })
        .collect()
}

/// One draw of `count` rectangles.
pub(super) fn at_once(held: Handle, count: u32) -> [RenderStep; 2] {
    [
        RenderStep::vertex_buffer(held, 0),
        RenderStep::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 6,
            instances: count,
        },
    ]
}

/// The rectangles of [`PLACES`], drawn at `depths` by turns with words from `word` on.
fn stacked(depths: &[f32], word: u32) -> Vec<Drawn> {
    (0u32..)
        .zip(PLACES)
        .map(|(at, place)| Drawn::new(place, depths[at as usize % depths.len()], word + 17 * at))
        .collect()
}

/// The pipeline of `pc_boxes` and `fragment` over `colors`.
fn pipeline(
    b: &mut Bench<'_>,
    fragment: &str,
    colors: &[Option<ColorState>],
    samples: u32,
    depth: Option<PixelFormat>,
    stencil: Option<PixelFormat>,
) -> Result<Handle, Abort> {
    let spec = RenderPipelineSpec::new("pc_boxes", fragment, colors)
        .multisampled(samples)
        .depth_stencil(depth, stencil);
    b.pipeline(FIXTURE, &spec)
}

/// Emit each sample of `texture`, a target of `samples` samples of codes: `samples` columns a texel.
pub(super) fn shows_samples(
    b: &mut Bench<'_>,
    name: &str,
    texture: Handle,
    samples: u32,
) -> Result<(), Abort> {
    let bytes = samples_of(b, texture, samples)?;
    b.shows(name, bytes, Element::U8, SIZE[0] * samples * 4);
    Ok(())
}

/// The codes [`shows_samples`] emits.
fn samples_of(b: &mut Bench<'_>, texture: Handle, samples: u32) -> Result<Vec<u8>, Abort> {
    if samples == 1 {
        return b.texels(texture, SIZE, Element::U8, 4);
    }
    let size = [SIZE[0] * samples, SIZE[1]];
    let wide = b.target(&TargetSpec::read(CODES, size))?;
    let reads = pipeline(
        b,
        "pc_samples",
        &[Some(ColorState::new(CODES))],
        1,
        None,
        None,
    )?;
    let whole = boxes(b, size, &[Drawn::whole(size, 0)])?;
    let mut steps = vec![
        RenderStep::Pipeline(reads),
        RenderStep::FragmentTexture { texture, index: 0 },
    ];
    steps.extend(at_once(whole, 1));
    let pass = RenderPass::clearing(vec![PassColor::cleared(wide, [0.0; 4])]).drawing(steps);
    b.render(&[RenderWork::Pass(pass)])?;
    b.texels(wide, size, Element::U8, 4)
}

/// Emit `texels`, a target's `lanes` `element`s a pixel after one draw of the rectangles of
/// [`PLACES`], as two pictures: at `name` the pixels no two of them share, zeros at the others; and at
/// `name` with `-shared` after it those others, one under the other. What a pixel of the second holds
/// rests on the order of the draw's own fragments, and nothing of the first does.
fn shows_shared_apart(
    b: &mut Bench<'_>,
    name: &str,
    texels: Vec<u8>,
    element: Element,
    lanes: u32,
) {
    let (mut alone, mut shared) = (texels, Vec::new());
    for (at, pixel) in (0u32..).zip(alone.chunks_mut((lanes * element.size()) as usize)) {
        let (x, y) = (at % SIZE[0], at / SIZE[0]);
        let over = PLACES.iter().filter(|[left, top, width, height]| {
            (*left..left + width).contains(&x) && (*top..top + height).contains(&y)
        });
        if over.count() > 1 {
            shared.extend_from_slice(pixel);
            pixel.fill(0);
        }
    }
    b.shows(name, alone, element, SIZE[0] * lanes);
    b.shows(&format!("{name}-shared"), shared, element, lanes);
}

fn beside_targets(b: &mut Bench<'_>) {
    const THIRD: PixelFormat = PixelFormat::RGBA32Float;
    for (name, memoryless, passes) in [
        ("stored", false, 1),
        ("memoryless", true, 1),
        ("two-passes", false, 2),
    ] {
        b.row(name, |b| {
            let first = b.target(&TargetSpec::read(CODES, SIZE))?;
            let second = b.target(&match memoryless {
                true => TargetSpec::plain(CODES, SIZE).memoryless(),
                false => TargetSpec::read(CODES, SIZE),
            })?;
            let third = b.target(&TargetSpec::read(THIRD, SIZE))?;
            let colors = [CODES, CODES, THIRD].map(|format| Some(ColorState::new(format)));
            let mut states = Vec::new();
            for fragment in ["pc_three", "pc_three_fetch_second", "pc_third_of_two"] {
                states.push(pipeline(b, fragment, &colors, 1, None, None)?);
            }
            let mut drawn = stacked(&[0.0], 11);
            drawn.push(Drawn::new([7, 4, 16, 10], 0.0, 0));
            let held = boxes(b, SIZE, &drawn)?;
            let mut work = Vec::new();
            for turn in 0..passes {
                let mut steps = vec![RenderStep::Pipeline(states[0])];
                steps.extend(one_by_one(held, turn, 2));
                steps.push(RenderStep::Pipeline(states[1]));
                steps.extend(one_by_one(held, 2, 3));
                steps.push(RenderStep::Pipeline(states[0]));
                steps.extend(one_by_one(held, 5, 1));
                steps.push(RenderStep::Pipeline(states[1]));
                steps.extend(one_by_one(held, turn, 2));
                steps.push(RenderStep::Pipeline(states[2]));
                steps.extend(one_by_one(held, 6, 1));
                let colors = [first, second, third].map(|texture| match turn {
                    0 => PassColor::cleared(texture, CLEARED),
                    _ => PassColor::loaded(texture),
                });
                let mut colors = colors.to_vec();
                if memoryless {
                    colors[1] = colors[1].stored(StoreAction::DontCare);
                }
                work.push(RenderWork::Pass(
                    RenderPass::clearing(colors).drawing(steps),
                ));
            }
            b.render(&work)?;
            b.shows_texels("first", first, SIZE, Element::U8, 4)?;
            if !memoryless {
                b.shows_texels("second", second, SIZE, Element::U8, 4)?;
            }
            b.shows_texels("third", third, SIZE, Element::F32, 4)
        });
    }
}

fn beside_depth(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    for (name, fragment) in [
        ("plain", "pc_fetch"),
        ("discard", "pc_fetch_discard"),
        ("depth", "pc_fetch_depth"),
        ("early", "pc_fetch_early"),
    ] {
        b.row(name, |b| {
            let target = b.target(&TargetSpec::read(CODES, SIZE))?;
            let depth = b.target(&TargetSpec::read(DEPTH, SIZE))?;
            let colors = [Some(ColorState::new(CODES))];
            let solid = pipeline(b, "pc_solid", &colors, 1, Some(DEPTH), None)?;
            let reads = pipeline(b, fragment, &colors, 1, Some(DEPTH), None)?;
            let state = depth_state(b, CompareFunction::Less, true)?;
            let held = boxes(b, SIZE, &stacked(&[0.625, 0.375, 0.5, 0.875], 29))?;
            let mut steps = vec![
                RenderStep::DepthStencilState(state),
                RenderStep::Pipeline(solid),
            ];
            steps.extend(one_by_one(held, 0, 1));
            steps.push(RenderStep::Pipeline(reads));
            steps.extend(one_by_one(held, 1, 5));
            let pass = RenderPass::clearing(vec![PassColor::cleared(target, CLEARED)])
                .with_depth(PassDepth::cleared(depth, 0.75))
                .drawing(steps);
            b.render(&[RenderWork::Pass(pass)])?;
            b.shows_texels("color", target, SIZE, Element::U8, 4)?;
            b.shows_texels("depth", depth, SIZE, Element::F32, 1)
        });
    }
}

/// The words of three rectangles of `pc_masked`, a mask of samples above the codes of each.
const MASKS: [u32; 4] = [0b0101, 0b0011, 0b1000, 0b1110];

fn masked() -> Vec<Drawn> {
    let mut drawn = stacked(&[0.0], 40);
    drawn.truncate(MASKS.len());
    for (one, mask) in drawn.iter_mut().zip(MASKS) {
        one.word |= mask << 8;
    }
    drawn
}

fn of_samples(b: &mut Bench<'_>) {
    let samples = 4;
    for (name, fragment) in [
        ("plain", "pc_fetch"),
        ("discard", "pc_fetch_discard"),
        ("masked", "pc_fetch_masked"),
    ] {
        b.row(name, |b| {
            let target = b.target(&TargetSpec::read(CODES, SIZE).multisampled(samples))?;
            let colors = [Some(ColorState::new(CODES))];
            let lays = pipeline(b, "pc_masked", &colors, samples, None, None)?;
            let reads = pipeline(b, fragment, &colors, samples, None, None)?;
            let laid = boxes(b, SIZE, &masked())?;
            let mut over = masked();
            over.reverse();
            let over = boxes(b, SIZE, &over)?;
            let mut steps = vec![RenderStep::Pipeline(lays)];
            steps.extend(one_by_one(laid, 0, 4));
            steps.push(RenderStep::Pipeline(reads));
            steps.extend(one_by_one(over, 0, 4));
            let pass =
                RenderPass::clearing(vec![PassColor::cleared(target, CLEARED)]).drawing(steps);
            b.render(&[RenderWork::Pass(pass)])?;
            shows_samples(b, "samples", target, samples)
        });
    }
    b.row("memoryless-then-resolved", |b| {
        let spec = TargetSpec::plain(CODES, SIZE).multisampled(samples);
        let target = b.target(&spec.memoryless())?;
        let into = b.target(&TargetSpec::read(CODES, SIZE))?;
        let colors = [Some(ColorState::new(CODES))];
        let solid = pipeline(b, "pc_solid", &colors, samples, None, None)?;
        let reads = pipeline(b, "pc_fetch", &colors, samples, None, None)?;
        let held = boxes(b, SIZE, &stacked(&[0.0], 60))?;
        let mut steps = vec![RenderStep::Pipeline(solid)];
        steps.extend(one_by_one(held, 0, 2));
        steps.push(RenderStep::Pipeline(reads));
        steps.extend(one_by_one(held, 2, 4));
        let color = PassColor::cleared(target, CLEARED)
            .resolving(into)
            .stored(StoreAction::MultisampleResolve);
        let pass = RenderPass::clearing(vec![color]).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        b.shows_texels("resolved", into, SIZE, Element::U8, 4)
    });
}

fn overlapping(b: &mut Bench<'_>) {
    for (name, samples, fragment) in [
        ("one-sample", 1, "pc_fetch"),
        ("one-sample-discard", 1, "pc_fetch_discard"),
        ("four-samples", 4, "pc_fetch"),
    ] {
        b.row(name, |b| {
            let target = b.target(&TargetSpec::read(CODES, SIZE).multisampled(samples))?;
            let colors = [Some(ColorState::new(CODES))];
            let reads = pipeline(b, fragment, &colors, samples, None, None)?;
            let held = boxes(b, SIZE, &stacked(&[0.0], 7))?;
            let mut steps = vec![RenderStep::Pipeline(reads)];
            steps.extend(at_once(held, PLACES.len() as u32));
            let pass =
                RenderPass::clearing(vec![PassColor::cleared(target, CLEARED)]).drawing(steps);
            b.render(&[RenderWork::Pass(pass)])?;
            let texels = samples_of(b, target, samples)?;
            shows_shared_apart(b, "samples", texels, Element::U8, 4 * samples);
            Ok(())
        });
    }
    b.row("three-targets", |b| {
        const FORMATS: [PixelFormat; 3] = [CODES, CODES, PixelFormat::RGBA32Float];
        let mut targets = Vec::new();
        for format in FORMATS {
            targets.push(b.target(&TargetSpec::read(format, SIZE))?);
        }
        let colors = FORMATS.map(|format| Some(ColorState::new(format)));
        let reads = pipeline(b, "pc_three_fetch_second", &colors, 1, None, None)?;
        let held = boxes(b, SIZE, &stacked(&[0.0], 7))?;
        let mut steps = vec![RenderStep::Pipeline(reads)];
        steps.extend(at_once(held, PLACES.len() as u32));
        let cleared = (targets.iter()).map(|&target| PassColor::cleared(target, CLEARED));
        let pass = RenderPass::clearing(cleared.collect()).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        for ((name, target), element) in (["first", "second", "third"].into_iter().zip(targets))
            .zip([Element::U8, Element::U8, Element::F32])
        {
            let texels = b.texels(target, SIZE, element, 4)?;
            shows_shared_apart(b, name, texels, element, 4);
        }
        Ok(())
    });
}

/// The eight targets of `pc_eight`: each format, and the elements a texel is read back as.
const EIGHT: [(PixelFormat, Element, u32); 8] = [
    (CODES, Element::U8, 4),
    (PixelFormat::RGBA16Float, Element::F16, 4),
    (PixelFormat::RGBA8Uint, Element::U8, 4),
    (PixelFormat::RGBA16Sint, Element::I16, 4),
    (PixelFormat::RGBA16Unorm, Element::U16, 4),
    (PixelFormat::RGBA16Float, Element::F16, 4),
    (PixelFormat::RG32Uint, Element::U32, 2),
    (PixelFormat::RGBA32Float, Element::F32, 4),
];

/// What the pipelines of the eight targets say of target `at`: `turn` moves the masks on.
fn state_of(at: usize, turn: usize) -> ColorState {
    let masks = [
        ColorWriteMask::ALL,
        ColorWriteMask::RED | ColorWriteMask::ALPHA,
        ColorWriteMask::GREEN | ColorWriteMask::BLUE,
        ColorWriteMask::RED | ColorWriteMask::GREEN | ColorWriteMask::BLUE,
        ColorWriteMask::ALL,
    ];
    let sum = Blend::added(BlendFactor::One, BlendFactor::One);
    let taken = Blend {
        rgb: BlendOperation::ReverseSubtract,
        alpha: BlendOperation::Subtract,
        ..sum
    };
    let half = Blend::added(BlendFactor::SourceAlpha, BlendFactor::OneMinusSourceAlpha);
    let most = Blend {
        rgb: BlendOperation::Max,
        alpha: BlendOperation::Min,
        ..sum
    };
    let state = ColorState::new(EIGHT[at].0).masked(masks[(at + turn) % masks.len()]);
    match at {
        0 => state.blended(sum),
        1 => state.blended(most),
        5 => state.blended(half),
        7 => state.blended(taken),
        _ => state,
    }
}

/// A row of the eight targets: its name, the targets no draw writes, the one no attachment holds, the
/// pipelines, and the passes.
type EightTargets = (&'static str, &'static [usize], Option<usize>, usize, usize);

fn eight_targets(b: &mut Bench<'_>) {
    const ROWS: [EightTargets; 5] = [
        ("every-target", &[], None, 1, 1),
        ("two-never-written", &[1, 3], None, 1, 1),
        ("one-unattached", &[], Some(4), 1, 1),
        ("states-change-between-draws", &[6], None, 3, 1),
        ("loaded-and-cleared-by-turns", &[], None, 2, 2),
    ];
    for (name, never, without, states, passes) in ROWS {
        b.row(name, |b| {
            let mut targets = Vec::new();
            for (format, _, _) in EIGHT {
                targets.push(b.target(&TargetSpec::read(format, SIZE))?);
            }
            let mut pipelines = Vec::new();
            for turn in 0..states {
                let colors: Vec<_> = (0..EIGHT.len())
                    .map(|at| match never.contains(&at) {
                        true => state_of(at, turn).masked(ColorWriteMask::NONE),
                        false => state_of(at, turn),
                    })
                    .enumerate()
                    .map(|(at, state)| (without != Some(at)).then_some(state))
                    .collect();
                pipelines.push(pipeline(b, "pc_eight", &colors, 1, None, None)?);
            }
            let held = boxes(b, SIZE, &stacked(&[0.0], 5))?;
            let mut work = Vec::new();
            for turn in 0..passes {
                let mut steps = Vec::new();
                for at in 0..4 {
                    steps.push(RenderStep::Pipeline(pipelines[(at + turn) % states]));
                    steps.extend(one_by_one(held, (at + turn) as u64, 1));
                }
                let colors = (0..EIGHT.len()).map(|at| {
                    if without == Some(at) {
                        PassColor::none()
                    } else if turn > 0 && at % 2 == 0 {
                        PassColor::loaded(targets[at])
                    } else {
                        // A normalized target from codes, a float or an integer one from whole
                        // numbers.
                        let clear = match EIGHT[at].0 {
                            CODES | PixelFormat::RGBA16Unorm => [0.0, 1.0, 0.0, 1.0],
                            _ => [1.0, 2.0, 3.0, 4.0],
                        };
                        PassColor::cleared(targets[at], clear)
                    }
                });
                work.push(RenderWork::Pass(
                    RenderPass::clearing(colors.collect()).drawing(steps),
                ));
            }
            b.render(&work)?;
            for (at, (_, element, lanes)) in EIGHT.into_iter().enumerate() {
                if without != Some(at) {
                    b.shows_texels(&format!("target-{at}"), targets[at], SIZE, element, lanes)?;
                }
            }
            Ok(())
        });
    }
}

fn counted(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    /// The counts of a pass, and the bytes of them.
    const COUNTS: u64 = 4;
    const LENGTH: usize = 8 * COUNTS as usize;
    let mode = |offset| RenderStep::VisibilityResultMode {
        mode: VisibilityResultMode::Counting,
        offset,
    };
    for samples in [1, 4] {
        for (name, fragment) in [
            ("plain", "pc_solid"),
            ("discard", "pc_discard"),
            ("masked", "pc_masked"),
            ("depth", "pc_depth"),
        ] {
            b.row(&format!("{samples}/{name}"), |b| {
                let target = b.target(&TargetSpec::read(CODES, SIZE).multisampled(samples))?;
                let depth = b.target(&TargetSpec::plain(DEPTH, SIZE).multisampled(samples))?;
                let screen = b.target(&TargetSpec::read(CODES, SIZE))?;
                let colors = [Some(ColorState::new(CODES))];
                let counts = pipeline(b, fragment, &colors, samples, Some(DEPTH), None)?;
                let solid = pipeline(b, "pc_solid", &colors, 1, None, None)?;
                let state = depth_state(b, CompareFunction::Less, true)?;
                let mut drawn = stacked(&[0.625, 0.375, 0.5, 0.875], 40);
                for (one, mask) in drawn.iter_mut().zip(MASKS.into_iter().cycle()) {
                    one.word |= mask << 8;
                }
                let held = boxes(b, SIZE, &drawn)?;
                let into = b.zeroed(LENGTH)?;
                let kept = b.zeroed(LENGTH)?;
                let sum = b.zeroed(4)?;
                let arguments = b.zeroed(16 * COUNTS as usize)?;
                let mut asks = vec![
                    RenderStep::Pipeline(counts),
                    RenderStep::DepthStencilState(state),
                ];
                for at in 0..COUNTS {
                    asks.push(mode(8 * at));
                    asks.extend(one_by_one(held, at, 1));
                }
                let mut again = vec![
                    RenderStep::Pipeline(counts),
                    RenderStep::DepthStencilState(state),
                    mode(0),
                ];
                again.extend(one_by_one(held, 4, 2));
                again.push(mode(16));
                let mut takes = vec![RenderStep::Pipeline(solid)];
                for at in 0..COUNTS {
                    takes.extend([
                        RenderStep::VertexBuffer {
                            buffer: held,
                            offset: 32 * at,
                            index: 0,
                        },
                        RenderStep::DrawIndirect {
                            primitive: PrimitiveType::Triangle,
                            arguments,
                            offset: 16 * at,
                        },
                    ]);
                }
                let sums = b.kernel(FIXTURE, "pc_counts")?;
                b.render(&[
                    RenderWork::Pass(
                        RenderPass::clearing(vec![PassColor::cleared(target, CLEARED)])
                            .with_depth(PassDepth::cleared(depth, 0.75))
                            .counting_into(into)
                            .drawing(asks),
                    ),
                    RenderWork::Dispatch(Dispatch {
                        pipeline: sums,
                        buffers: vec![(into, 0), (sum, 0), (arguments, 0)],
                        textures: Vec::new(),
                        grid: [COUNTS as u32, 1, 1],
                        threads: [1, 1, 1],
                    }),
                    RenderWork::CopyBuffer {
                        from: into,
                        from_offset: 0,
                        into: kept,
                        into_offset: 0,
                        length: LENGTH as u64,
                    },
                    RenderWork::Pass(
                        RenderPass::clearing(vec![PassColor::loaded(target)])
                            .with_depth(loaded(depth))
                            .counting_into(into)
                            .drawing(again),
                    ),
                    RenderWork::Pass(
                        RenderPass::clearing(vec![PassColor::cleared(screen, CLEARED)])
                            .drawing(takes),
                    ),
                ])?;
                for (name, buffer) in [("counts", kept), ("counted-again", into)] {
                    let bytes = b.read(buffer, LENGTH)?;
                    b.shows(name, bytes, Element::U64, COUNTS as u32);
                }
                let bytes = b.read(sum, 4)?;
                b.shows("sum", bytes, Element::U32, 1);
                b.shows_texels("screen", screen, SIZE, Element::U8, 4)?;
                shows_samples(b, "samples", target, samples)
            });
        }
    }
}

/// Emit the stencil of `held`, a texture of `samples` samples, sample by sample: eight draws under a
/// read mask of a bit each, whose codes add up to it.
pub(super) fn shows_stencil(
    b: &mut Bench<'_>,
    held: Handle,
    format: PixelFormat,
    samples: u32,
) -> Result<(), Abort> {
    let target = b.target(&TargetSpec::read(CODES, SIZE).multisampled(samples))?;
    let sum = Blend::added(BlendFactor::One, BlendFactor::One);
    let state = ColorState::new(CODES)
        .blended(sum)
        .masked(ColorWriteMask::RED);
    let depth = (format != PixelFormat::Stencil8).then_some(format);
    let adds = pipeline(b, "pc_solid", &[Some(state)], samples, depth, Some(format))?;
    let bits: Vec<Drawn> = (0..8).map(|bit| Drawn::whole(SIZE, 1 << bit)).collect();
    let bits = boxes(b, SIZE, &bits)?;
    let mut steps = vec![
        RenderStep::Pipeline(adds),
        RenderStep::StencilReference(0xff),
    ];
    for bit in 0..8 {
        let mut state = DepthStencilDescriptor::default();
        for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
            face.stencil_compare_function = CompareFunction::Equal;
            face.read_mask = 1 << bit;
        }
        steps.push(RenderStep::DepthStencilState(b.depth_state(&state)?));
        steps.extend(one_by_one(bits, bit, 1));
    }
    let mut stencil = PassStencil::cleared(held, 0);
    stencil.load = LoadAction::Load;
    let mut pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
        .with_stencil(stencil)
        .drawing(steps);
    if depth.is_some() {
        pass = pass.with_depth(loaded(held));
    }
    b.render(&[RenderWork::Pass(pass)])?;
    shows_samples(b, "stencil", target, samples)
}

/// The formats and the sample counts of a stencil's rows.
const STENCILS: [(&str, PixelFormat, u32); 4] = [
    ("stencil8/1", PixelFormat::Stencil8, 1),
    ("stencil8/4", PixelFormat::Stencil8, 4),
    (
        "depth32float-stencil8/1",
        PixelFormat::Depth32FloatStencil8,
        1,
    ),
    (
        "depth32float-stencil8/4",
        PixelFormat::Depth32FloatStencil8,
        4,
    ),
];

/// The depth beside a stencil, where the format holds one.
fn beside(format: PixelFormat) -> Option<PixelFormat> {
    (format != PixelFormat::Stencil8).then_some(format)
}

/// The pass over `target` and `held` that clears both and draws `steps`, sample 0 of the stencil, and
/// of the depth beside it, resolved into `resolved` where there is one.
fn stencil_pass(
    target: Handle,
    (held, format): (Handle, PixelFormat),
    resolved: Option<Handle>,
    steps: Vec<RenderStep>,
) -> RenderWork {
    let mut stencil = PassStencil::cleared(held, 0x3c);
    if let Some(resolved) = resolved {
        stencil = stencil.resolving(resolved, MultisampleStencilResolveFilter::Sample0);
    }
    let mut pass = RenderPass::clearing(vec![PassColor::cleared(target, CLEARED)])
        .with_stencil(stencil)
        .drawing(steps);
    if beside(format).is_some() {
        let depth = PassDepth::cleared(held, 0.5);
        pass = pass.with_depth(match resolved {
            Some(resolved) => depth.resolving(resolved, MultisampleDepthResolveFilter::Sample0),
            None => depth,
        });
    }
    RenderWork::Pass(pass)
}

/// Emit the planes of `texture`, which a pass resolved into.
fn shows_resolved(b: &mut Bench<'_>, texture: Handle, format: PixelFormat) -> Result<(), Abort> {
    let plane = match beside(format) {
        None => Plane::Whole,
        Some(_) => {
            let at = (ReadAt::BASE, Plane::Depth);
            let bytes = b.texels_at(texture, at, SIZE, Element::F32, 1)?;
            b.shows("resolved-depth", bytes, Element::F32, SIZE[0]);
            Plane::Stencil
        }
    };
    let bytes = b.texels_at(texture, (ReadAt::BASE, plane), SIZE, Element::U8, 1)?;
    b.shows("resolved", bytes, Element::U8, SIZE[0]);
    Ok(())
}

fn two_faces(b: &mut Bench<'_>) {
    for (name, format, samples) in STENCILS {
        b.row(name, |b| {
            let target = b.target(&TargetSpec::read(CODES, SIZE).multisampled(samples))?;
            let held = b.target(&TargetSpec::read(format, SIZE).multisampled(samples))?;
            let resolved = match samples {
                1 => None,
                _ => Some(b.target(&TargetSpec::read(format, SIZE))?),
            };
            let colors = [Some(ColorState::new(CODES))];
            let draws = pipeline(
                b,
                "pc_masked",
                &colors,
                samples,
                beside(format),
                Some(format),
            )?;
            let mut state = DepthStencilDescriptor::default();
            if beside(format).is_some() {
                state.depth_compare_function = CompareFunction::Less;
            }
            let front = &mut state.front_face_stencil;
            front.stencil_compare_function = CompareFunction::Always;
            front.depth_failure_operation = StencilOperation::IncrementWrap;
            front.depth_stencil_pass_operation = StencilOperation::Replace;
            front.write_mask = 0xfe;
            let back = &mut state.back_face_stencil;
            back.stencil_compare_function = CompareFunction::Less;
            back.stencil_failure_operation = StencilOperation::DecrementWrap;
            back.depth_failure_operation = StencilOperation::Invert;
            back.depth_stencil_pass_operation = StencilOperation::IncrementClamp;
            back.read_mask = 0x7f;
            let state = b.depth_state(&state)?;
            let mut drawn = stacked(&[0.25, 0.75, 0.25], 40);
            drawn.extend(stacked(&[0.75, 0.25], 100).into_iter().take(2));
            for ((at, one), mask) in (drawn.iter_mut().enumerate()).zip(MASKS.iter().cycle()) {
                one.turned = at % 2 == 1;
                one.word |= (mask | 1) << 8;
            }
            let count = drawn.len() as u32;
            let drawn = boxes(b, SIZE, &drawn)?;
            let mut steps = vec![
                RenderStep::Pipeline(draws),
                RenderStep::DepthStencilState(state),
                RenderStep::StencilReferences {
                    front: 0x5a,
                    back: 0x21,
                },
            ];
            steps.extend(at_once(drawn, count));
            b.render(&[stencil_pass(target, (held, format), resolved, steps)])?;
            if let Some(resolved) = resolved {
                shows_resolved(b, resolved, format)?;
            }
            shows_stencil(b, held, format, samples)?;
            shows_samples(b, "color", target, samples)
        });
    }
}

/// The rows of [`stencil_outputs`], whose rectangles each take a draw, and of
/// [`overlapping_outputs`], whose rectangles take one.
fn outputs(b: &mut Bench<'_>, one_draw: bool) {
    for (name, format, samples) in STENCILS {
        b.row(name, |b| {
            let target = b.target(&TargetSpec::read(CODES, SIZE).multisampled(samples))?;
            let held = b.target(&TargetSpec::read(format, SIZE).multisampled(samples))?;
            let resolved = match samples {
                1 => None,
                _ => Some(b.target(&TargetSpec::read(format, SIZE))?),
            };
            let colors = [Some(ColorState::new(CODES))];
            let draws = pipeline(
                b,
                "pc_stencil",
                &colors,
                samples,
                beside(format),
                Some(format),
            )?;
            let mut state = DepthStencilDescriptor::default();
            if beside(format).is_some() {
                state.depth_compare_function = CompareFunction::Less;
            }
            let front = &mut state.front_face_stencil;
            front.stencil_compare_function = CompareFunction::Always;
            front.depth_stencil_pass_operation = StencilOperation::Replace;
            let back = &mut state.back_face_stencil;
            back.stencil_compare_function = CompareFunction::Greater;
            back.stencil_failure_operation = StencilOperation::IncrementWrap;
            back.depth_stencil_pass_operation = StencilOperation::Replace;
            back.write_mask = 0x3f;
            let state = b.depth_state(&state)?;
            let mut drawn = stacked(&[0.25, 0.25, 0.75], 33);
            for (at, one) in drawn.iter_mut().enumerate() {
                one.turned = at % 2 == 1;
            }
            let count = drawn.len();
            let drawn = boxes(b, SIZE, &drawn)?;
            let mut steps = vec![
                RenderStep::Pipeline(draws),
                RenderStep::DepthStencilState(state),
            ];
            match one_draw {
                true => steps.extend(at_once(drawn, count as u32)),
                false => steps.extend(one_by_one(drawn, 0, count as u64)),
            }
            b.render(&[stencil_pass(target, (held, format), resolved, steps)])?;
            if let Some(resolved) = resolved {
                shows_resolved(b, resolved, format)?;
            }
            shows_stencil(b, held, format, samples)?;
            shows_samples(b, "color", target, samples)
        });
    }
}

fn stencil_outputs(b: &mut Bench<'_>) {
    outputs(b, false);
}

fn overlapping_outputs(b: &mut Bench<'_>) {
    outputs(b, true);
}

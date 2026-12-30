//! A fragment function's `[[stencil]]` output beside its colours, where one draw's fragments meet
//! at a pixel: which of them the stencil holds in the end, under write masks, depth tests, blends
//! and samples, and how often the function ran for it.
//!
//! - `stencils-beside-colours`: a row for each thing that may part the stencil from the colour the
//!   same fragment wrote.
//! - `stencil-writers-counted`: how often such a function runs, in a buffer it counts itself in,
//!   and the samples its draws pass, beside the fragments it drops and those behind the depth.
//! - `stencils-over-covered-samples`: functions that run once a sample and write each its own.
//! - `stencils-by-face`: rectangles that face the one way and the other by turns, under states whose
//!   faces do other things to the stencil.
//!
//! The rectangles of a draw lie over each other, and Metal takes their fragments in the draw's
//! order. A fragment's stencil is its rectangle's word and its column, so each order of them leaves
//! stencils of its own. Every colour is a code, every depth is exact, and every edge lies between
//! pixels, so nothing rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each pass draws at most eight rectangles over textures of 32 by 16 texels; no shader loops, and
//! each buffer is as long as what is read of it.

use super::frame_targets::loaded;
use super::pass_company::{at_once, boxed, boxes, shows_samples, shows_stencil, Drawn, BOX_WORDS};
use crate::case::{Abort, Handle};
use crate::degradation::Degradation;
use crate::render::{
    Blend, ColorState, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use crate::values::{LoadAction, StoreAction, VisibilityResultMode};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, ColorWriteMask, CompareFunction, PixelFormat, PrimitiveTopologyClass,
    StencilOperation,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: Stencil feedback, from Apple5
        Scene::new("stencils-beside-colours", beside_colours)
            .announcing(&[Degradation::StencilOutputOverlap]),
        // Row: Stencil feedback, from Apple5
        Scene::new("stencil-writers-counted", counted),
        // Row: Stencil feedback, from Apple5
        Scene::new("stencils-over-covered-samples", over_samples).announcing(&[
            Degradation::ClippedCoverageSplit,
            Degradation::LoopedSampleOutputs,
            Degradation::StencilOutputOverlap,
        ]),
        // Row: Stencil feedback, from Apple5
        Scene::new("stencils-by-face", by_face).announcing(&[Degradation::StencilOutputOverlap]),
    ]
}

const FIXTURE: &str = "shader_programs/stencils_beside_colours";
const OVER_SAMPLES: &str = "shader_programs/stencils_over_samples";
/// The sides of every target.
const SIZE: [u32; 2] = [32, 16];
const CODES: PixelFormat = PixelFormat::RGBA8Unorm;
const STENCIL: PixelFormat = PixelFormat::Stencil8;
const BOTH: PixelFormat = PixelFormat::Depth32FloatStencil8;
/// The codes a colour starts at, and the stencil.
const CLEARED: [f64; 4] = [51.0 / 255.0, 0.0, 102.0 / 255.0, 1.0];
const HELD: u32 = 0x3c;

/// Three rectangles over each other, each at its depth: one behind the clear's 0.75.
const NEAR_FIRST: [Drawn; 4] = [
    Drawn::new([2, 1, 17, 9], 0.25, 0x21),
    Drawn::new([9, 5, 14, 10], 0.5, 0x52),
    Drawn::new([5, 3, 24, 11], 0.625, 0x93),
    Drawn::new([0, 7, 32, 3], 0.875, 0xc4),
];
const FAR_FIRST: [Drawn; 4] = [NEAR_FIRST[3], NEAR_FIRST[2], NEAR_FIRST[1], NEAR_FIRST[0]];

/// The tests that replace the bits `mask` of the stencil by a fragment's output, whose depth
/// `depth` compares and the pass's depth takes; none is written in a pass that holds no depth.
fn replacing(mask: u32, depth: Option<CompareFunction>) -> DepthStencilDescriptor {
    let mut state = DepthStencilDescriptor::default();
    if let Some(compare) = depth {
        state.depth_compare_function = compare;
        state.depth_write_enabled = true;
    }
    for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
        face.depth_stencil_pass_operation = StencilOperation::Replace;
        face.write_mask = mask;
    }
    state
}

/// The tests that pass where the bits `mask` of the stencil are the reference's, and invert it.
fn matching(mask: u32) -> DepthStencilDescriptor {
    let mut state = DepthStencilDescriptor::default();
    for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
        face.stencil_compare_function = CompareFunction::Equal;
        face.depth_stencil_pass_operation = StencilOperation::Invert;
        face.read_mask = mask;
    }
    state
}

/// The objects of a row: a colour, unless its function writes none, and a stencil, with the depth
/// beside it where `format` holds one.
struct Held {
    color: Option<Handle>,
    stencil: Handle,
    format: PixelFormat,
    samples: u32,
}

impl Held {
    fn new(
        b: &mut Bench<'_>,
        color: bool,
        format: PixelFormat,
        samples: u32,
    ) -> Result<Self, Abort> {
        let color = match color {
            true => Some(b.target(&TargetSpec::read(CODES, SIZE).multisampled(samples))?),
            false => None,
        };
        let stencil = b.target(&TargetSpec::read(format, SIZE).multisampled(samples))?;
        Ok(Self {
            color,
            stencil,
            format,
            samples,
        })
    }

    fn depth(&self) -> Option<PixelFormat> {
        (self.format == BOTH).then_some(BOTH)
    }

    /// The pipeline of `sb_box` and `fragment`, its colour in `state`.
    fn pipeline(
        &self,
        b: &mut Bench<'_>,
        fragment: &str,
        state: ColorState,
    ) -> Result<Handle, Abort> {
        let colors = [Some(state)];
        let colors = &colors[..usize::from(self.color.is_some())];
        let spec = RenderPipelineSpec::new("sb_box", fragment, colors)
            .multisampled(self.samples)
            .depth_stencil(self.depth(), Some(self.format));
        b.pipeline(FIXTURE, &spec)
    }

    /// The pass that clears what the row holds and draws `steps`.
    fn pass(&self, steps: Vec<RenderStep>) -> RenderPass {
        let color = self.color.map(|color| PassColor::cleared(color, CLEARED));
        let pass = RenderPass::clearing(color.into_iter().collect())
            .with_stencil(PassStencil::cleared(self.stencil, HELD))
            .drawing(steps);
        match self.depth() {
            Some(_) => pass.with_depth(PassDepth::cleared(self.stencil, 0.75)),
            None => pass,
        }
    }

    /// The same pass on what an earlier one stored.
    fn pass_after(&self, steps: Vec<RenderStep>) -> RenderPass {
        let mut stencil = PassStencil::cleared(self.stencil, 0);
        stencil.load = LoadAction::Load;
        let pass = RenderPass::clearing(self.color.map(PassColor::loaded).into_iter().collect())
            .with_stencil(stencil)
            .drawing(steps);
        match self.depth() {
            Some(_) => pass.with_depth(loaded(self.stencil)),
            None => pass,
        }
    }

    /// Emit the colour and both planes, of one sample.
    fn shows(&self, b: &mut Bench<'_>) -> Result<(), Abort> {
        if let Some(color) = self.color {
            b.shows_texels("color", color, SIZE, Element::U8, 4)?;
        }
        let plane = match self.depth() {
            None => Plane::Whole,
            Some(_) => {
                let at = (ReadAt::BASE, Plane::Depth);
                let bytes = b.texels_at(self.stencil, at, SIZE, Element::F32, 1)?;
                b.shows("depth", bytes, Element::F32, SIZE[0]);
                Plane::Stencil
            }
        };
        let bytes = b.texels_at(self.stencil, (ReadAt::BASE, plane), SIZE, Element::U8, 1)?;
        b.shows("stencil", bytes, Element::U8, SIZE[0]);
        Ok(())
    }
}

/// The steps of a pass so far, and the state its last draw left set: a draw sets what it changes,
/// as Metal's validation layer names a state set to what it is.
#[derive(Default)]
struct Steps {
    all: Vec<RenderStep>,
    set: Option<(Handle, DepthStencilDescriptor)>,
}

impl Steps {
    /// Draw `drawn` as one draw through `pipeline` under `state`.
    fn draw(
        &mut self,
        b: &mut Bench<'_>,
        pipeline: Handle,
        state: DepthStencilDescriptor,
        drawn: &[Drawn],
    ) -> Result<(), Abort> {
        let set = self.set.replace((pipeline, state));
        if set.is_none_or(|(held, _)| held != pipeline) {
            self.all.push(RenderStep::Pipeline(pipeline));
        }
        if set.is_none_or(|(_, held)| held != state) {
            let state = b.depth_state(&state)?;
            self.all.push(RenderStep::DepthStencilState(state));
        }
        let held = boxes(b, SIZE, drawn)?;
        self.all.extend(at_once(held, drawn.len() as u32));
        Ok(())
    }
}

/// The steps that draw `drawn` as one draw through `pipeline` under `state`.
fn draws(
    b: &mut Bench<'_>,
    pipeline: Handle,
    state: DepthStencilDescriptor,
    drawn: &[Drawn],
) -> Result<Vec<RenderStep>, Abort> {
    let mut steps = Steps::default();
    steps.draw(b, pipeline, state, drawn)?;
    Ok(steps.all)
}

fn beside_colours(b: &mut Bench<'_>) {
    let plain = ColorState::new(CODES);
    let always = Some(CompareFunction::Always);
    let less = Some(CompareFunction::Less);
    order(b);
    b.row("masks-by-turns", |b| {
        let held = Held::new(b, true, STENCIL, 1)?;
        let beside = held.pipeline(b, "sb_beside", plain)?;
        let solid = held.pipeline(b, "sb_plain", plain)?;
        let mut steps = Steps::default();
        steps.draw(b, beside, replacing(0x5a, None), &NEAR_FIRST[..2])?;
        steps.draw(b, beside, replacing(0x5a, None), &NEAR_FIRST[2..])?;
        steps.draw(b, beside, replacing(0xa5, None), &FAR_FIRST)?;
        // A draw that tests what those before it left.
        steps.all.push(RenderStep::StencilReference(0x10));
        let whole = [Drawn::whole(SIZE, 0x77)];
        steps.draw(b, solid, matching(0x10), &whole)?;
        steps.draw(b, beside, replacing(0x0f, None), &NEAR_FIRST[..1])?;
        let pass = held.pass(steps.all);
        b.render(&[RenderWork::Pass(pass)])?;
        held.shows(b)
    });
    b.row("no-bit-replaced", |b| {
        let held = Held::new(b, true, STENCIL, 1)?;
        let beside = held.pipeline(b, "sb_beside", plain)?;
        let steps = draws(b, beside, DepthStencilDescriptor::default(), &NEAR_FIRST)?;
        let pass = held.pass(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        held.shows(b)
    });
    b.row("blended", |b| {
        let held = Held::new(b, true, STENCIL, 1)?;
        let sum = Blend::added(BlendFactor::One, BlendFactor::One);
        let state = plain
            .blended(sum)
            .masked(ColorWriteMask::RED | ColorWriteMask::BLUE);
        let beside = held.pipeline(b, "sb_beside", state)?;
        let mut steps = Steps::default();
        steps.draw(b, beside, replacing(0xff, None), &NEAR_FIRST)?;
        steps.draw(b, beside, replacing(0xff, None), &FAR_FIRST[..3])?;
        let pass = held.pass(steps.all);
        b.render(&[RenderWork::Pass(pass)])?;
        held.shows(b)
    });
    b.row("two-colours-apart", two_apart);
    b.row("two-passes", |b| {
        let held = Held::new(b, true, BOTH, 1)?;
        let beside = held.pipeline(b, "sb_beside", plain)?;
        let first = draws(b, beside, replacing(0xf0, less), &FAR_FIRST)?;
        let second = draws(b, beside, replacing(0x3c, always), &NEAR_FIRST[1..])?;
        let work = [held.pass(first), held.pass_after(second)].map(RenderWork::Pass);
        b.render(&work)?;
        held.shows(b)
    });
    b.row("stencil-not-stored", |b| {
        let held = Held {
            color: Some(b.target(&TargetSpec::read(CODES, SIZE))?),
            stencil: b.target(&TargetSpec::plain(STENCIL, SIZE).memoryless())?,
            format: STENCIL,
            samples: 1,
        };
        let beside = held.pipeline(b, "sb_beside", plain)?;
        let solid = held.pipeline(b, "sb_plain", plain)?;
        let mut steps = draws(b, beside, replacing(0xff, None), &NEAR_FIRST)?;
        steps.push(RenderStep::StencilReference(0x08));
        let whole = [Drawn::whole(SIZE, 0x77)];
        steps.extend(draws(b, solid, matching(0x08), &whole)?);
        let mut pass = held.pass(steps);
        pass.stencil = (pass.stencil).map(|stencil| stencil.stored(StoreAction::DontCare));
        b.render(&[RenderWork::Pass(pass)])?;
        let color = held.color.unwrap_or(held.stencil);
        b.shows_texels("color", color, SIZE, Element::U8, 4)
    });
    b.row("depth-written", |b| {
        let held = Held::new(b, true, BOTH, 1)?;
        let deep = held.pipeline(b, "sb_deep", plain)?;
        let steps = draws(b, deep, replacing(0xff, less), &FAR_FIRST)?;
        let pass = held.pass(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        held.shows(b)
    });
    b.row("samples-covered-by-alpha", |b| {
        let held = Held::new(b, true, STENCIL, 4)?;
        let colors = [Some(plain)];
        let spec = RenderPipelineSpec::new("sb_box", "sb_covers", &colors)
            .multisampled(4)
            .covering_by_alpha()
            .depth_stencil(None, Some(STENCIL));
        let covers = b.pipeline(FIXTURE, &spec)?;
        let steps = draws(b, covers, replacing(0xff, None), &NEAR_FIRST)?;
        let pass = held.pass(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        shows_stencil(b, held.stencil, STENCIL, 4)?;
        shows_samples(b, "color", held.color.unwrap_or(held.stencil), 4)
    });
    b.row("two-slices", slices);
}

/// The rectangles of one draw from the nearest on and from the farthest on, with a depth test and
/// without, by a function that writes a stencil alone and by one that writes a colour beside it.
fn order(b: &mut Bench<'_>) {
    for (test, compare) in [
        ("always", CompareFunction::Always),
        ("less", CompareFunction::Less),
    ] {
        for (from, drawn) in [("near-first", NEAR_FIRST), ("far-first", FAR_FIRST)] {
            for (name, fragment, color) in
                [("alone", "sb_alone", false), ("beside", "sb_beside", true)]
            {
                b.row(&format!("{test}/{from}/{name}"), |b| {
                    let held = Held::new(b, color, BOTH, 1)?;
                    let writes = held.pipeline(b, fragment, ColorState::new(CODES))?;
                    let steps = draws(b, writes, replacing(0xff, Some(compare)), &drawn)?;
                    let pass = held.pass(steps);
                    b.render(&[RenderWork::Pass(pass)])?;
                    held.shows(b)
                });
            }
        }
    }
}

/// How often a function that writes a buffer ran, and the samples counted of its draws, beside the
/// fragments it drops and those behind the depth.
fn counted(b: &mut Bench<'_>) {
    const RAN: usize = 16;
    for (name, compare) in [
        ("always", CompareFunction::Always),
        ("less", CompareFunction::Less),
    ] {
        b.row(name, |b| {
            let held = Held::new(b, true, BOTH, 1)?;
            let counts = held.pipeline(b, "sb_counts", ColorState::new(CODES))?;
            let (ran, passed) = (b.zeroed(RAN)?, b.zeroed(16)?);
            let mode = |offset| RenderStep::VisibilityResultMode {
                mode: VisibilityResultMode::Counting,
                offset,
            };
            let mut steps = Steps {
                all: vec![RenderStep::fragment_buffer(ran, 0), mode(0)],
                set: None,
            };
            steps.draw(b, counts, replacing(0xff, Some(compare)), &FAR_FIRST)?;
            steps.all.push(mode(8));
            steps.draw(b, counts, replacing(0x0f, Some(compare)), &NEAR_FIRST)?;
            let pass = held.pass(steps.all).counting_into(passed);
            b.render(&[RenderWork::Pass(pass)])?;
            let bytes = b.read(ran, RAN)?;
            b.shows("ran", bytes, Element::U32, 4);
            let bytes = b.read(passed, 16)?;
            b.shows("passed", bytes, Element::U64, 2);
            held.shows(b)
        });
    }
}

/// A colour at 0 and one of integers at 2, nothing between them.
fn two_apart(b: &mut Bench<'_>) -> Result<(), Abort> {
    const WORDS: PixelFormat = PixelFormat::RGBA32Uint;
    let held = Held::new(b, true, STENCIL, 1)?;
    let third = b.target(&TargetSpec::read(WORDS, SIZE))?;
    let colors = [
        Some(ColorState::new(CODES)),
        None,
        Some(ColorState::new(WORDS)),
    ];
    let spec =
        RenderPipelineSpec::new("sb_box", "sb_apart", &colors).depth_stencil(None, Some(STENCIL));
    let apart = b.pipeline(FIXTURE, &spec)?;
    let steps = draws(b, apart, replacing(0xff, None), &NEAR_FIRST)?;
    let mut pass = held.pass(steps);
    pass.colors.push(PassColor::none());
    pass.colors
        .push(PassColor::cleared(third, [1.0, 2.0, 3.0, 4.0]));
    b.render(&[RenderWork::Pass(pass)])?;
    b.shows_texels("third", third, SIZE, Element::U32, 4)?;
    held.shows(b)
}

/// A pass of two slices, whose rectangles fall on both by turns.
fn slices(b: &mut Bench<'_>) -> Result<(), Abort> {
    const SLICES: u32 = 2;
    let shape = TargetShape::array(SLICES);
    let held = Held {
        color: Some(b.target(&TargetSpec::read(CODES, SIZE).shaped(shape))?),
        stencil: b.target(&TargetSpec::read(STENCIL, SIZE).shaped(shape))?,
        format: STENCIL,
        samples: 1,
    };
    let colors = [Some(ColorState::new(CODES))];
    let spec = RenderPipelineSpec::new("sb_sliced", "sb_beside", &colors)
        .topology_class(PrimitiveTopologyClass::Triangle)
        .depth_stencil(None, Some(STENCIL));
    let beside = b.pipeline(FIXTURE, &spec)?;
    let drawn = [NEAR_FIRST, FAR_FIRST].concat();
    let state = b.depth_state(&replacing(0xff, None))?;
    let mut words = boxed(SIZE, &drawn);
    for (at, one) in (0u32..).zip(words.chunks_mut(BOX_WORDS)) {
        one[6] = at % SLICES;
    }
    let boxes = b.words(&words)?;
    let mut steps = vec![
        RenderStep::Pipeline(beside),
        RenderStep::DepthStencilState(state),
    ];
    steps.extend(at_once(boxes, drawn.len() as u32));
    let pass = held.pass(steps).layered(SLICES);
    b.render(&[RenderWork::Pass(pass)])?;
    for slice in 0..SLICES {
        let at = (ReadAt::new(0, slice), Plane::Whole);
        let color = b.texels_at(held.color.unwrap_or(held.stencil), at, SIZE, Element::U8, 4)?;
        b.shows(&format!("color-{slice}"), color, Element::U8, SIZE[0] * 4);
        let stencil = b.texels_at(held.stencil, at, SIZE, Element::U8, 1)?;
        b.shows(&format!("stencil-{slice}"), stencil, Element::U8, SIZE[0]);
    }
    Ok(())
}

/// Functions that run once for each covered sample and write a stencil that differs between them:
/// one that knows its sample alone, one that reads the pixel's coverage too, and one of those that
/// drops samples beside a colour. The runtime runs the last two once a pixel, whose samples it
/// gives the outputs of one of the runs (`PrecisionNote::LoopedSampleOutputs`).
fn over_samples(b: &mut Bench<'_>) {
    const SAMPLES: u32 = 4;
    for (name, fragment, color) in [
        ("its-sample", "ss_sample", false),
        ("coverage-read", "ss_covered", false),
        ("samples-dropped", "ss_dropped", true),
    ] {
        b.row(name, |b| {
            let held = Held::new(b, color, STENCIL, SAMPLES)?;
            let colors = [Some(ColorState::new(CODES))];
            let spec = RenderPipelineSpec::new("ss_box", fragment, &colors[..usize::from(color)])
                .multisampled(SAMPLES)
                .depth_stencil(None, Some(STENCIL));
            let writes = b.pipeline(OVER_SAMPLES, &spec)?;
            let steps = draws(b, writes, replacing(0xff, None), &NEAR_FIRST[..2])?;
            let pass = held.pass(steps);
            b.render(&[RenderWork::Pass(pass)])?;
            shows_stencil(b, held.stencil, STENCIL, SAMPLES)?;
            match held.color {
                Some(color) => shows_samples(b, "color", color, SAMPLES),
                None => Ok(()),
            }
        });
    }
}

/// The rectangles of [`NEAR_FIRST`], every other one turned the other way.
const TURNED: [Drawn; 4] = {
    let [mut first, second, mut third, fourth] = NEAR_FIRST;
    (first.turned, third.turned) = (true, true);
    [first, second, third, fourth]
};

/// The tests whose front and back face each do an operation to the bits of a mask as a fragment
/// passes.
fn faces(ops: [StencilOperation; 2], masks: [u32; 2]) -> DepthStencilDescriptor {
    let mut state = DepthStencilDescriptor::default();
    let faces = [&mut state.front_face_stencil, &mut state.back_face_stencil];
    for ((face, op), mask) in faces.into_iter().zip(ops).zip(masks) {
        face.depth_stencil_pass_operation = op;
        face.write_mask = mask;
    }
    state
}

/// Faces that replace the stencil by a fragment's output, other bits of it, or do something else to
/// it, over each other in one draw; and, a rectangle a draw, changes that depend on what the
/// rectangle before left.
fn by_face(b: &mut Bench<'_>) {
    use StencilOperation::{Invert, Keep, Replace, Zero};
    let functions = [("alone", "sb_alone", false), ("beside", "sb_beside", true)];
    for (state, ops, masks, functions) in [
        // The other face at its default.
        ("front-alone", [Replace, Keep], [0xff, 0xff], &functions[..]),
        ("back-alone", [Keep, Replace], [0xff, 0x35], &functions[..]),
        ("back-zeroes", [Replace, Zero], [0x3c, 0xff], &functions[..]),
        ("other-bits", [Replace; 2], [0x0f, 0xf0], &functions[..1]),
        ("shared-bits", [Replace; 2], [0x3c, 0x0f], &functions[..1]),
    ] {
        for &(name, fragment, color) in functions {
            b.row(&format!("{state}/{name}"), |b| {
                let held = Held::new(b, color, STENCIL, 1)?;
                let writes = held.pipeline(b, fragment, ColorState::new(CODES))?;
                let steps = draws(b, writes, faces(ops, masks), &TURNED)?;
                let pass = held.pass(steps);
                b.render(&[RenderWork::Pass(pass)])?;
                held.shows(b)
            });
        }
    }
    let inverts = faces([Invert, Replace], [0xff, 0x55]);
    let mut behind = faces([Replace; 2], [0xff; 2]);
    behind.depth_compare_function = CompareFunction::Less;
    behind.depth_write_enabled = true;
    behind.front_face_stencil.depth_failure_operation = Replace;
    behind.back_face_stencil.depth_failure_operation = Invert;
    let mut fails = faces([Keep, Replace], [0xff, 0xf0]);
    fails.front_face_stencil.stencil_compare_function = CompareFunction::Never;
    fails.front_face_stencil.stencil_failure_operation = Replace;
    for (name, format, state) in [
        ("front-inverts", STENCIL, inverts),
        ("behind-the-depth", BOTH, behind),
        ("front-fails", STENCIL, fails),
    ] {
        b.row(name, |b| {
            let held = Held::new(b, false, format, 1)?;
            let alone = held.pipeline(b, "sb_alone", ColorState::new(CODES))?;
            let mut steps = Steps::default();
            for one in TURNED {
                steps.draw(b, alone, state, &[one])?;
            }
            let pass = held.pass(steps.all);
            b.render(&[RenderWork::Pass(pass)])?;
            held.shows(b)
        });
    }
}

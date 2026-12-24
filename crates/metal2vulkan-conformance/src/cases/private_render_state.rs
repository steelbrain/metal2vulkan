//! `private-render-state-*`: the private fixed-function state OpenGL on Metal sets, Apple SPI of
//! `MTLRenderPipelineDescriptor` and `MTLRenderCommandEncoder`: the line width, the sample mask, the
//! alpha test, the logic operation and the OpenGL mode.
//!
//! - `private-render-state-line-width`: lines along the axes, at widths of whole pixels up to 6,
//!   which every device with `wideLines` draws. A horizontal line from `x = 2 + 1/16` to
//!   `x = 14 + 1/16` through the centres of its rows holds the centres of columns 2 to 13 inside
//!   Metal's parallelogram, and leaves the same pixels under Bresenham's rule; a vertical one alike.
//!   The width each encoder starts at, that it holds across draws and pipeline states, and that a
//!   width Metal takes for its least (0, a negative one, a NaN) still draws a line through centres.
//!   A triangle's edge under the fill mode Lines, the two other edges cut off by the scissor.
//! - `private-render-state-sample-mask`: the samples of a 4-sample target a mask keeps, beside a
//!   mask the fragment function writes, over a depth target with no fragment function, and at one
//!   sample.
//! - `private-render-state-alpha-test`: each compare function over eight alphas, against the
//!   reference an encoder sets and the one it starts at, with a later draw of a new reference, in a
//!   second encoder, and what a failing fragment leaves in the depth attachment.
//! - `private-render-state-logic-operation`: the sixteen operations on an integer and a normalized
//!   target, under a write mask, with blending on, and on a float target, which ignores them.
//! - `private-render-state-opengl-mode`: what the two pipeline states Metal makes in the mode alone
//!   draw, and the refusal of the vertex one out of it.
//!
//! The rules are the probes' (`line_widths.m`, `logic_operation.m`, `opengl_mode.m`). Nothing here
//! can fault a GPU: small targets, no loop, every fetch inside its buffer.

use crate::case::{Abort, Case};
use crate::render::{
    Blend, ColorState, PassColor, PassDepth, PrivateState, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, ColorWriteMask, CompareFunction, CullMode, PixelFormat, PrimitiveType,
    TriangleFillMode, Winding,
};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new("private-render-state-line-width", line_width)),
        Box::new(Scene::new("private-render-state-sample-mask", sample_mask)),
        Box::new(Scene::new("private-render-state-alpha-test", alpha_test)),
        Box::new(Scene::new(
            "private-render-state-logic-operation",
            logic_operation,
        )),
        Box::new(Scene::new("private-render-state-opengl-mode", opengl_mode)),
    ]
}

// ---- The line width ------------------------------------------------------------------------------

/// The fixture that draws primitives between pixel positions and writes their numbers.
const LINES: &str = "primitive_ids";
/// The lines' target.
const LINE_SIZE: [u32; 2] = [24, 16];
/// A line's ends across, in pixels.
const ENDS: [f32; 2] = [2.0625, 14.0625];

/// What a pass of lines runs.
struct Lines {
    pipeline: crate::case::Handle,
    /// Another state of the same functions.
    other: crate::case::Handle,
    target: crate::case::Handle,
    points: crate::case::Handle,
    frame: crate::case::Handle,
}

fn lines(b: &mut Bench<'_>, points: &[f32]) -> Result<Lines, Abort> {
    let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
    let spec = RenderPipelineSpec::new("pi_place", "pi_ids", &colors);
    let [width, height] = LINE_SIZE;
    Ok(Lines {
        pipeline: b.pipeline(LINES, &spec)?,
        other: b.pipeline(LINES, &spec.for_indirect_commands())?,
        target: b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, LINE_SIZE))?,
        points: b.floats(points)?,
        frame: b.floats(&[width as f32, height as f32, 0.0, 0.0])?,
    })
}

impl Lines {
    /// A pass over the target of `steps`, after the state and the buffers each draw reads.
    fn pass(&self, color: PassColor, steps: Vec<RenderStep>) -> RenderWork {
        let mut all = vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::vertex_buffer(self.points, 0),
            RenderStep::vertex_buffer(self.frame, 1),
        ];
        all.extend(steps);
        RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(all))
    }

    /// Emit which pixels hold a fragment, by one more than its primitive's number.
    fn shows(&self, b: &mut Bench<'_>, name: &str) -> Result<(), Abort> {
        let texels = b.texels(self.target, LINE_SIZE, Element::U32, 4)?;
        let drawn = (texels.chunks(16))
            .map(|texel| texel[12] * (texel[0] + 1))
            .collect();
        b.shows(name, drawn, Element::U8, LINE_SIZE[0]);
        Ok(())
    }
}

/// `setLineWidth:` of `width`.
fn width(width: f32) -> RenderStep {
    RenderStep::LineWidth {
        bits: width.to_bits(),
    }
}

/// The line `at` of a list.
fn line(at: u32) -> RenderStep {
    RenderStep::Draw {
        primitive: PrimitiveType::Line,
        first: 2 * at,
        count: 2,
        instances: 1,
    }
}

/// The ends of a horizontal line at each of `rows`.
fn across(rows: &[f32]) -> Vec<f32> {
    (rows.iter())
        .flat_map(|y| [ENDS[0], *y, ENDS[1], *y])
        .collect()
}

fn line_width(b: &mut Bench<'_>) {
    for (name, wide, middle) in [
        ("one", 1.0, 8.5),
        ("two", 2.0, 8.0),
        ("three", 3.0, 8.5),
        ("six", 6.0, 8.0),
    ] {
        b.row(name, |b| {
            let held = lines(b, &across(&[middle]))?;
            let color = PassColor::cleared(held.target, [0.0; 4]);
            b.render(&[held.pass(color, vec![width(wide), line(0)])])?;
            held.shows(b, "drawn")
        });
    }
    b.row("vertical", |b| {
        let held = lines(b, &[8.5, ENDS[0], 8.5, ENDS[1]])?;
        let color = PassColor::cleared(held.target, [0.0; 4]);
        b.render(&[held.pass(color, vec![width(3.0), line(0)])])?;
        held.shows(b, "drawn")
    });
    // The width holds past a draw and a new pipeline state, and the next encoder starts at 1.
    b.row("held", |b| {
        let held = lines(b, &across(&[2.5, 7.5, 13.5]))?;
        let first = PassColor::cleared(held.target, [0.0; 4]);
        b.render(&[
            held.pass(
                first,
                vec![
                    width(3.0),
                    line(0),
                    RenderStep::Pipeline(held.other),
                    line(1),
                ],
            ),
            held.pass(PassColor::loaded(held.target), vec![line(2)]),
        ])?;
        held.shows(b, "drawn")
    });
    b.row("narrow", |b| {
        let held = lines(b, &across(&[2.5, 5.5, 8.5, 11.5]))?;
        let color = PassColor::cleared(held.target, [0.0; 4]);
        let steps = ([0.0, -1.0, f32::NAN, 0.5].into_iter().zip(0..))
            .flat_map(|(narrow, at)| [width(narrow), line(at)])
            .collect();
        b.render(&[held.pass(color, steps)])?;
        held.shows(b, "drawn")
    });
    // The top edge of a triangle, the others past the scissor.
    for (name, wide, cull) in [
        ("edge", None, CullMode::None),
        ("wide-edge", Some(3.0), CullMode::None),
        ("wide-edge-cull-back", Some(3.0), CullMode::Back),
        ("wide-edge-cull-front", Some(3.0), CullMode::Front),
    ] {
        b.row(name, |b| {
            let held = lines(b, &[2.0625, 4.5, 20.0625, 4.5, 2.0625, 14.5])?;
            let color = PassColor::cleared(held.target, [0.0; 4]);
            let mut steps: Vec<RenderStep> = wide.map(width).into_iter().collect();
            steps.extend([
                RenderStep::FillMode(TriangleFillMode::Lines),
                RenderStep::FrontFacing(Winding::Clockwise),
                RenderStep::Cull(cull),
                RenderStep::Scissor(ScissorBox::new(5, 1, 5, 6)),
                draw(PrimitiveType::Triangle, 3),
            ]);
            b.render(&[held.pass(color, steps)])?;
            held.shows(b, "drawn")
        });
    }
}

// ---- The sample mask -----------------------------------------------------------------------------

fn sample_mask(b: &mut Bench<'_>) {
    /// The sides of the target its kernels read.
    const SIZE: [u32; 2] = [16, 16];
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    let masked = |mask| PrivateState {
        sample_mask: Some(mask),
        ..PrivateState::NONE
    };
    // The one mask every pixel of a fullscreen draw holds, as its four corners' words.
    let corners = |words: Vec<u8>| -> Vec<u8> {
        [0usize, 15, 240, 255]
            .iter()
            .flat_map(|at| words[at * 4..at * 4 + 4].to_vec())
            .collect()
    };
    for (name, samples, mask) in [
        ("two-of-four", 4, 0b0101),
        ("none-of-four", 4, 0),
        ("past-four", 4, 0xffff_ffff_0000_00f0),
        ("high-bits", 4, 0xffff_ffff_0000_0009),
        ("one-sample-kept", 1, 0b01),
        ("one-sample-dropped", 1, 0b10),
    ] {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(FORMAT))];
            let spec = RenderPipelineSpec::new("psc_vertex", "psc_white", &colors)
                .multisampled(samples)
                .with_private(masked(mask));
            let pipeline = b.pipeline("psc_sample_coverage", &spec)?;
            let target = b.target(&TargetSpec::read(FORMAT, SIZE).multisampled(samples))?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                    .drawing(vec![RenderStep::Pipeline(pipeline), RenderStep::triangle()]),
            )])?;
            let kernel = if samples == 1 {
                "psc_read"
            } else {
                "psc_read_samples"
            };
            let words = b.read_by(("psc_sample_coverage", kernel), target, SIZE, 1024)?;
            b.shows("samples", corners(words), Element::U32, 4);
            Ok(())
        });
    }
    b.row("beside-the-functions-mask", |b| {
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("rt6_resolve_full", "rt6_resolve_masked", &colors)
            .multisampled(4)
            .with_private(masked(0b0110));
        let pipeline = b.pipeline("rt6_resolves", &spec)?;
        let target = b.target(&TargetSpec::read(FORMAT, SIZE).multisampled(4))?;
        let z = b.floats(&[0.5])?;
        let written = b.words(&[0b0011])?;
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(z, 0),
                RenderStep::fragment_buffer(written, 0),
                RenderStep::triangle(),
            ]),
        )])?;
        let read = ("psc_sample_coverage", "psc_read_samples");
        let words = b.read_by(read, target, SIZE, 1024)?;
        b.shows("samples", corners(words), Element::U32, 4);
        Ok(())
    });
    // A pipeline with no fragment function ignores its mask.
    for (name, fragment) in [
        ("depth-alone", None),
        ("depth-under-a-function", Some("psc_white")),
    ] {
        b.row(name, |b| {
            let format = PixelFormat::Depth32Float;
            let colors = [Some(ColorState::new(FORMAT))];
            let stage = fragment.map(StageFunction::named);
            let held: &[Option<ColorState>] = if fragment.is_some() { &colors } else { &[] };
            let spec = RenderPipelineSpec::of(StageFunction::named("psc_vertex"), stage, held)
                .multisampled(4)
                .depth_stencil(Some(format), None)
                .with_private(masked(0b0101));
            let pipeline = b.pipeline("psc_sample_coverage", &spec)?;
            let mut state = DepthStencilDescriptor::default();
            state.depth_write_enabled = true;
            let state = b.depth_state(&state)?;
            let depth = b.target(&TargetSpec::read(format, SIZE).multisampled(4))?;
            let color = b.target(&TargetSpec::plain(FORMAT, SIZE).multisampled(4))?;
            let color = match fragment {
                Some(_) => vec![PassColor::cleared(color, [0.0; 4])],
                None => Vec::new(),
            };
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(color)
                    .with_depth(PassDepth::cleared(depth, 1.0))
                    .drawing(vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::DepthStencilState(state),
                        RenderStep::triangle(),
                    ]),
            )])?;
            let read = ("psc_sample_coverage", "psc_read_depth_samples");
            let words = b.read_by(read, depth, SIZE, 1024)?;
            b.shows("samples", corners(words), Element::U32, 4);
            Ok(())
        });
    }
}

// ---- The alpha test ------------------------------------------------------------------------------

/// The alphas of a row of draws: around the reference's code of 128, clear of its ties.
const ALPHAS: [f32; 8] = [
    0.0,
    0.25,
    127.4 / 255.0,
    127.6 / 255.0,
    128.4 / 255.0,
    0.75,
    1.0,
    f32::NAN,
];

/// `setAlphaTestReferenceValue:` of `value`.
fn reference(value: f32) -> RenderStep {
    RenderStep::AlphaTestReference {
        bits: value.to_bits(),
    }
}

/// One pixel of a target.
fn pixel(x: u32, y: u32) -> RenderStep {
    RenderStep::Scissor(ScissorBox::new(u64::from(x), u64::from(y), 1, 1))
}

fn alpha_test(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [8, 8];
    const FIXTURE: &str = "wm_samples";
    let format = PixelFormat::R8Unorm;
    let tested = |function| PrivateState {
        alpha_test: Some(u64::from(function)),
        ..PrivateState::NONE
    };
    // The eight alphas' colors, 256 bytes apart: red 1 where the test passes.
    let mut colors = vec![0.0f32; 8 * 64];
    for (at, alpha) in ALPHAS.iter().enumerate() {
        colors[at * 64] = 1.0;
        colors[at * 64 + 3] = *alpha;
    }
    let color_of = |buffer, at: usize| RenderStep::FragmentBuffer {
        buffer,
        offset: at as u64 * 256,
        index: 0,
    };
    // Row `y` of the target draws compare function `y`, column `x` alpha `x`.
    let attached = [Some(ColorState::new(format))];
    for (name, set) in [
        ("half", Some(128.0 / 255.0)),
        ("at-its-start", None),
        ("nan", Some(f32::NAN)),
        ("past-one", Some(7.0)),
    ] {
        b.row(name, |b| {
            let buffer = b.floats(&colors)?;
            let target = b.target(&TargetSpec::plain(format, SIZE))?;
            let mut steps: Vec<RenderStep> = set.map(reference).into_iter().collect();
            for function in 0..8u32 {
                let spec = RenderPipelineSpec::new("wm_vertex", "wm_fill", &attached)
                    .with_private(tested(function));
                steps.push(RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?));
                for at in 0..ALPHAS.len() {
                    steps.extend([
                        color_of(buffer, at),
                        pixel(at as u32, function),
                        RenderStep::triangle(),
                    ]);
                }
            }
            let color = PassColor::cleared(target, [0.0; 4]);
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![color]).drawing(steps),
            )])?;
            b.shows_texels("passed", target, SIZE, Element::U8, 1)
        });
    }
    // One state, `GreaterEqual`: a second reference between two draws, and the next encoder's.
    b.row("held", |b| {
        let buffer = b.floats(&colors)?;
        let target = b.target(&TargetSpec::plain(format, SIZE))?;
        let function = CompareFunction::GreaterEqual.as_raw();
        let spec = RenderPipelineSpec::new("wm_vertex", "wm_fill", &attached)
            .with_private(tested(function));
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        // The alpha 0.75.
        let shared = [RenderStep::Pipeline(pipeline), color_of(buffer, 5)];
        let mut first = shared.to_vec();
        first.extend([
            reference(0.5),
            pixel(0, 0),
            RenderStep::triangle(),
            reference(0.9),
            pixel(1, 0),
            RenderStep::triangle(),
            reference(0.2),
            pixel(2, 0),
            RenderStep::triangle(),
        ]);
        let mut second = shared.to_vec();
        second.extend([pixel(3, 0), RenderStep::triangle()]);
        b.render(&[
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(first),
            ),
            RenderWork::Pass(RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(second)),
        ])?;
        b.shows_texels("passed", target, [4, 1], Element::U8, 1)
    });
    // A fragment that fails writes no depth either, and the alpha tested is the function's own
    // where the write mask keeps it from the target.
    b.row("depth", |b| {
        let depth_format = PixelFormat::Depth32Float;
        let buffer = b.floats(&colors)?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
        let depth = b.target(&TargetSpec::plain(depth_format, SIZE))?;
        let masked = [Some(
            ColorState::new(PixelFormat::RGBA8Unorm).masked(ColorWriteMask::RED),
        )];
        let spec = RenderPipelineSpec::new("wm_vertex", "wm_fill", &masked)
            .depth_stencil(Some(depth_format), None)
            .with_private(tested(CompareFunction::GreaterEqual.as_raw()));
        let mut state = DepthStencilDescriptor::default();
        state.depth_write_enabled = true;
        let mut steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::DepthStencilState(b.depth_state(&state)?),
            reference(0.5),
        ];
        for at in [1usize, 5] {
            steps.extend([
                color_of(buffer, at),
                pixel(at as u32, 0),
                RenderStep::triangle(),
            ]);
        }
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                .with_depth(PassDepth::cleared(depth, 1.0))
                .drawing(steps),
        )])?;
        b.shows_texels("color", target, [8, 1], Element::U8, 4)?;
        b.shows_texels("depth", depth, [8, 1], Element::F32, 1)
    });
}

// ---- The logic operation -------------------------------------------------------------------------

/// The operation exclusive or.
const XOR: u64 = 10;

fn logic_operation(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [16, 1];
    /// The codes drawn and the codes held: each pair of bits.
    const SOURCE: [u8; 4] = [0x5a, 0x33, 0xf0, 0x81];
    const HELD: [u8; 4] = [0xc5, 0x3a, 0x0f, 0xff];
    let applied = |operation| PrivateState {
        logic_operation: Some(operation),
        ..PrivateState::NONE
    };
    // Column `n` draws operation `n`.
    for (name, format, fixture, stages) in [
        (
            "integer",
            PixelFormat::RGBA8Uint,
            "logic_integer_targets",
            ["lit_vertex", "lit_fill_u"],
        ),
        (
            "normalized",
            PixelFormat::RGBA8Unorm,
            "wm_samples",
            ["wm_vertex", "wm_fill"],
        ),
    ] {
        b.row(name, |b| {
            let integer = format == PixelFormat::RGBA8Uint;
            let source = match integer {
                true => b.words(&SOURCE.map(u32::from))?,
                false => b.floats(&SOURCE.map(|code| f32::from(code) / 255.0))?,
            };
            let clear = HELD.map(|code| match integer {
                true => f64::from(code),
                false => f64::from(code) / 255.0,
            });
            let target = b.target(&TargetSpec::plain(format, SIZE))?;
            let attached = [Some(ColorState::new(format))];
            let mut steps = vec![RenderStep::fragment_buffer(source, 0)];
            for operation in 0..16u32 {
                let spec = RenderPipelineSpec::new(stages[0], stages[1], &attached)
                    .with_private(applied(u64::from(operation)));
                steps.extend([
                    RenderStep::Pipeline(b.pipeline(fixture, &spec)?),
                    pixel(operation, 0),
                    RenderStep::triangle(),
                ]);
            }
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, clear)]).drawing(steps),
            )])?;
            b.shows_texels("codes", target, SIZE, Element::U8, 4)
        });
    }
    // The exclusive or alone: under a write mask, over a blend, which it replaces, and on a float
    // target, which stores the fragment's color.
    let added = Blend::added(BlendFactor::One, BlendFactor::One);
    for (name, state, element) in [
        (
            "masked",
            ColorState::new(PixelFormat::RGBA8Unorm)
                .masked(ColorWriteMask::RED | ColorWriteMask::ALPHA),
            Element::U8,
        ),
        (
            "blended",
            ColorState::new(PixelFormat::RGBA8Unorm).blended(added),
            Element::U8,
        ),
        (
            "float",
            ColorState::new(PixelFormat::RGBA16Float),
            Element::F16,
        ),
    ] {
        b.row(name, |b| {
            // Halves hold these exactly.
            let value = |code: u8| match element {
                Element::F16 => f64::from(code) / 256.0,
                _ => f64::from(code) / 255.0,
            };
            let source = b.floats(&SOURCE.map(|code| value(code) as f32))?;
            let target = b.target(&TargetSpec::plain(state.format, [1, 1]))?;
            let attached = [Some(state)];
            let spec = RenderPipelineSpec::new("wm_vertex", "wm_fill", &attached)
                .with_private(applied(XOR));
            let pipeline = b.pipeline("wm_samples", &spec)?;
            let color = PassColor::cleared(target, HELD.map(value));
            b.render(
                &[RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(
                    vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::fragment_buffer(source, 0),
                        RenderStep::triangle(),
                    ],
                ))],
            )?;
            b.shows_texels("stored", target, [1, 1], element, 4)
        });
    }
}

// ---- The OpenGL mode -----------------------------------------------------------------------------

fn opengl_mode(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [4, 4];
    let mode = PrivateState {
        open_gl_mode: true,
        ..PrivateState::NONE
    };
    // A fragment function that writes a depth, in a pipeline without a depth attachment. Out of the
    // mode the M3 Max's driver refuses the state and the runtime makes it, an accepted difference
    // (docs/API.md), which this row leaves unasked.
    b.row("depth-without-an-attachment", |b| {
        let format = PixelFormat::R32Float;
        let colors = [Some(ColorState::new(format))];
        let spec = RenderPipelineSpec::new("dpr_cover", "dpr_output", &colors);
        let pipeline = b.pipeline("depth_past_range", &spec.with_private(mode))?;
        let z = b.floats(&[0.25])?;
        let depth = b.floats(&[0.75])?;
        let target = b.target(&TargetSpec::plain(format, SIZE))?;
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(z, 0),
                RenderStep::fragment_buffer(depth, 0),
                RenderStep::triangle(),
            ]),
        )])?;
        b.shows_texels("color", target, SIZE, Element::F32, 1)
    });
    // A vertex function that returns nothing, rasterizing: it runs, and nothing is drawn.
    b.row("void-vertex", |b| {
        const FIXTURE: &str = "mesh_commands";
        let format = PixelFormat::R8Unorm;
        let colors = [Some(ColorState::new(format))];
        let vertex = StageFunction::named("vtx");
        let spec = RenderPipelineSpec::of(vertex, None, &colors);
        b.whether_made("plain", FIXTURE, &spec)?;
        let Some(pipeline) = b.whether_made("in-the-mode", FIXTURE, &spec.with_private(mode))?
        else {
            return Ok(());
        };
        let words = b.zeroed(16)?;
        let target = b.target(&TargetSpec::plain(format, SIZE))?;
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [1.0; 4])]).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(words, 2),
                RenderStep::triangle(),
            ]),
        )])?;
        let written = b.read(words, 16)?;
        b.shows("written", written, Element::U32, 4);
        b.shows_texels("color", target, SIZE, Element::U8, 1)
    });
}

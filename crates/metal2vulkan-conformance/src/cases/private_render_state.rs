//! `private-render-state-*`: the private fixed-function state OpenGL on Metal sets, Apple SPI of
//! `MTLRenderPipelineDescriptor` and `MTLRenderCommandEncoder`: the line width, the restart index,
//! the sample mask, the alpha test, the logic operation, the OpenGL mode, the provoking vertex and
//! the fill mode of points.
//!
//! - `private-render-state-line-width`: lines along the axes, at widths of whole pixels up to 6,
//!   which every device with `wideLines` draws. A horizontal line from `x = 2 + 1/16` to
//!   `x = 14 + 1/16` through the centres of its rows holds the centres of columns 2 to 13 inside
//!   Metal's parallelogram, and leaves the same pixels under Bresenham's rule; a vertical one alike.
//!   The width each encoder starts at, that it holds across draws and pipeline states, and that a
//!   width Metal takes for its least (0, a negative one, a NaN) still draws a line through centres.
//!   A triangle's edge under the fill mode Lines, the two other edges cut off by the scissor.
//! - `private-render-state-primitive-restart`: where indexed strips restart: at the all-ones index of
//!   an encoder that sets nothing, at the index `setPrimitiveRestartEnabled:index:` sets, the
//!   all-ones one then a vertex, at the all-ones one where the index set is past 16 bits, and there
//!   again after `setPrimitiveRestartEnabled:` of either `BOOL` and in the next encoder; in direct
//!   and indirect draws, under both index types, past a new pipeline state, in lists, which never
//!   restart, and in the commands of an indirect command buffer, which take no encoder's index. A
//!   vertex is placed by the low four bits of its index, and no edge meets a pixel's centre.
//! - `private-render-state-opengl-pass-restart`: the same in a render pass whose descriptor has
//!   `setOpenGLModeEnabled:` with `YES`, where indexed lists of triangles, of lines and of points
//!   restart as a strip does: at the all-ones index of an encoder that sets nothing, at the index set
//!   with a `YES`, and nowhere after a `NO`, of any index or of none; under both index types, direct and
//!   indirect. Every line is along a row and forward, its ends off the pixels' centres.
//! - `private-render-state-opengl-pass-draws`: the other draws of such a pass: a line strip; lists and
//!   strips of two instances, which each restart alike; the commands of an indirect command buffer,
//!   which take neither the pass's mode nor the encoder's index, so that their strips restart at the
//!   all-ones index and their lists nowhere; what an encoder sets between its draws and before
//!   another pipeline state, and what the next encoder of such a pass starts with.
//! - `private-render-state-sample-mask`: the samples of a 4-sample target a mask keeps, beside a
//!   mask the fragment function writes, over a depth target with no fragment function, and at one
//!   sample.
//! - `private-render-state-sample-coverage`: which samples of each pixel of a 2x2 quad
//!   `setSampleCoverage:` keeps, at one, two and four samples: shares of the quad's samples, values at
//!   and past the ends of `[0, 1]` and a NaN, the same with `setSampleCoverageInvert:`, beside a sample
//!   mask, beside the mask the fragment function writes, and over a depth target with no fragment
//!   function, which ignores it.
//! - `private-render-state-depth-compare-clamp`: which of a fragment function's depth comparisons
//!   `setFragmentDepthCompareClampMask:` holds the reference of to `[0, 1]`: a bit of the mask is a
//!   sampler's slot, and bit 31 every constexpr sampler; a NaN becomes 0.
//! - `private-render-state-without-effect`: that a draw is what it was after each setter that changes
//!   nothing Metal draws, in OpenGL mode and out of it: `setDepthStencilWriteDisabled:` over a depth
//!   and a stencil target, `setClipDistanceEnableMask:` of 0 under a clip distance,
//!   `setPointCoordLowerLeft:` and `setPointSizeOutputVS:` over points, and `setTwoSideEnabled:` over a
//!   triangle of each winding.
//! - `private-render-state-alpha-test`: each compare function over eight alphas, against the
//!   reference an encoder sets and the one it starts at, with a later draw of a new reference, in a
//!   second encoder, and what a failing fragment leaves in the depth attachment.
//! - `private-render-state-logic-operation`: the sixteen operations on an integer and a normalized
//!   target, under a write mask, with blending on, and on a float target, which ignores them.
//! - `private-render-state-opengl-mode`: what the two pipeline states Metal makes in the mode alone
//!   draw, and the refusal of the vertex one out of it.
//! - `private-render-state-provoking-vertex`: the vertex each primitive's flat inputs are read from
//!   under each mode, in lists, strips, strips with a restart, indexed, instanced and indirect
//!   draws of triangles and lines, in a mesh function's primitives, in a triangle's edges under
//!   the fill mode Lines, and in the commands of an indirect command buffer; the order in which
//!   `[[barycentric_coord]]` weighs a strip's vertices; a mode changed between the draws of an
//!   encoder, set before its pipeline state, and the mode the next encoder starts at. Each texel
//!   read lies inside its primitive, clear of its edges.
//! - `private-render-state-fill-points`: the pixels a triangle draws under the fill mode of raw
//!   value 2, one at each vertex, of a list, a strip, instances and an indexed draw, with the flat
//!   inputs under each provoking vertex mode; of a vertex function that writes a point size of 5;
//!   under each winding and cull mode, with the face each fragment reads; of a mesh function's
//!   triangles; that lines and points draw as they are; and that the mode holds across draws and
//!   ends with its encoder. Every triangle's vertices lie at pixels' centres.
//!
//! The rules are the probes' (`line_widths.m`, `primitive_restart.m`, `logic_operation.m`,
//! `opengl_mode.m`). Nothing here can fault a GPU: small targets, no loop, every fetch inside its
//! buffer.

use crate::case::{Abort, Case, Handle, MeshFunctions, SamplerSpec, STAGE_VERTEX};
use crate::cases::draw_facts::shows_vertices;
use crate::degradation::Degradation;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    Blend, ColorState, PassColor, PassDepth, PassStencil, Plane, PrivateState, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction, TargetSpec,
    ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::{Element, Value};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, ColorWriteMask, CompareFunction, CullMode, IndexType, IndirectCommandType,
    PixelFormat, PrimitiveTopologyClass, PrimitiveType, StencilOperation, TriangleFillMode,
    Winding,
};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new("private-render-state-line-width", line_width)),
        Box::new(Scene::new(
            "private-render-state-primitive-restart",
            primitive_restart,
        )),
        Box::new(Scene::new(
            "private-render-state-opengl-pass-restart",
            opengl_pass_restart,
        )),
        Box::new(Scene::new(
            "private-render-state-opengl-pass-draws",
            opengl_pass_draws,
        )),
        Box::new(Scene::new("private-render-state-sample-mask", sample_mask)),
        Box::new(Scene::new(
            "private-render-state-sample-coverage",
            sample_coverage,
        )),
        Box::new(
            Scene::new(
                "private-render-state-depth-compare-clamp",
                depth_compare_clamp,
            )
            .announcing(&[
                Degradation::PixelSamplerScaling,
                Degradation::RestrictedDepthRange,
            ]),
        ),
        Box::new(
            Scene::new("private-render-state-without-effect", without_effect)
                .announcing(&[Degradation::DevicePointSize]),
        ),
        Box::new(Scene::new("private-render-state-alpha-test", alpha_test)),
        Box::new(Scene::new(
            "private-render-state-logic-operation",
            logic_operation,
        )),
        Box::new(Scene::new("private-render-state-opengl-mode", opengl_mode)),
        Box::new(
            Scene::new("private-render-state-provoking-vertex", provoking_vertex).announcing(&[
                Degradation::DeviceInterpolation,
                Degradation::DevicePointSize,
            ]),
        ),
        Box::new(
            Scene::new("private-render-state-fill-points", fill_points)
                .announcing(&[Degradation::DevicePointSize]),
        ),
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

// ---- The restart index ---------------------------------------------------------------------------

/// The fixture whose vertex function places a vertex by the low four bits of its index.
const RESTARTS: &str = "primitive_restart";
/// The sides of what a strip is drawn over.
const BAND: [u32; 2] = [32, 8];
/// A strip over four blocks of the band.
const BLOCKS: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// A strip over the third block and half of the first, the all-ones index of 16 bits between.
const ONES: &[u32] = &[4, 5, 6, 7, 0xffff, 0, 1, 2];
/// [`ONES`] with the all-ones index of 32 bits.
const WIDE_ONES: &[u32] = &[4, 5, 6, 7, 0xffff_ffff, 0, 1, 2];

/// Indices a draw reads.
#[derive(Clone, Copy)]
struct Drawn {
    primitive: PrimitiveType,
    index_type: IndexType,
    count: u32,
    indices: Handle,
    base_vertex: i32,
    instances: u32,
}

impl Drawn {
    fn of(
        b: &mut Bench<'_>,
        primitive: PrimitiveType,
        index_type: IndexType,
        indices: &[u32],
    ) -> Result<Drawn, Abort> {
        let bytes: Vec<u8> = (indices.iter())
            .flat_map(|index| match index_type {
                IndexType::UInt16 => index.to_le_bytes()[..2].to_vec(),
                IndexType::UInt32 => index.to_le_bytes().to_vec(),
            })
            .collect();
        Ok(Drawn {
            primitive,
            index_type,
            count: indices.len() as u32,
            indices: b.buffer(&bytes)?,
            base_vertex: 0,
            instances: 1,
        })
    }

    fn direct(self) -> RenderStep {
        RenderStep::DrawIndexed {
            primitive: self.primitive,
            count: self.count,
            index_type: self.index_type,
            indices: self.indices,
            offset: 0,
            instances: self.instances,
            base_vertex: self.base_vertex,
            base_instance: 0,
        }
    }

    fn indirect(self, b: &mut Bench<'_>) -> Result<RenderStep, Abort> {
        Ok(RenderStep::DrawIndexedIndirect {
            primitive: self.primitive,
            index_type: self.index_type,
            indices: self.indices,
            index_offset: 0,
            arguments: b.words(&self.arguments())?,
            offset: 0,
        })
    }

    /// `MTLDrawIndexedPrimitivesIndirectArguments` of the draw.
    fn arguments(self) -> [u32; 5] {
        [self.count, self.instances, 0, self.base_vertex as u32, 0]
    }

    /// The draw as the one command of an indirect command buffer that inherits the pipeline state.
    fn executed(self, b: &mut Bench<'_>) -> Result<[RenderStep; 2], Abort> {
        let mut descriptor = IcbDescriptor::new();
        descriptor.command_types = IndirectCommandType::DRAW_INDEXED;
        descriptor.inherit_pipeline_state = true;
        descriptor.inherit_buffers = true;
        let command = EncodedCommand::Render(vec![RenderCommandStep::DrawIndexed {
            primitive: self.primitive,
            count: self.count,
            index_type: self.index_type,
            indices: self.indices,
            offset: 0,
            instances: self.instances,
            base_vertex: self.base_vertex,
            base_instance: 0,
        }]);
        Ok([
            RenderStep::UseBuffer {
                buffer: self.indices,
                write: false,
                stages: STAGE_VERTEX,
            },
            RenderStep::ExecuteCommands {
                commands: b.commands(&descriptor, &[command])?,
                first: 0,
                count: 1,
            },
        ])
    }
}

/// Render `passes` one after another into one target of bands, each a list of steps under the state,
/// and emit one more than the place each pixel's triangle takes its flat values from, 0 where no
/// triangle covers it.
fn restarted(b: &mut Bench<'_>, passes: Vec<Vec<RenderStep>>) -> Result<(), Abort> {
    let passes = passes.into_iter().map(|steps| (steps, false)).collect();
    restarted_in(b, passes)
}

/// [`restarted`], each pass in OpenGL mode where its flag says so.
fn restarted_in(b: &mut Bench<'_>, passes: Vec<(Vec<RenderStep>, bool)>) -> Result<(), Abort> {
    let size = [BAND[0], 2 * BAND[1]];
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, size))?;
    let work: Vec<RenderWork> = (passes.into_iter().enumerate())
        .map(|(at, (steps, opengl_mode))| {
            let color = match at {
                0 => PassColor::cleared(target, [0.0; 4]),
                _ => PassColor::loaded(target),
            };
            let pass = RenderPass::clearing(vec![color]).drawing(steps);
            RenderWork::Pass(match opengl_mode {
                true => pass.in_opengl_mode(),
                false => pass,
            })
        })
        .collect();
    b.render(&work)?;
    let texels = b.texels(target, size, Element::U32, 4)?;
    let places = texels.chunks(16).map(|texel| texel[0]).collect();
    b.shows("places", places, Element::U8, size[0]);
    Ok(())
}

/// The state of the fixture's functions, and another one of them.
fn restart_states(b: &mut Bench<'_>) -> Result<[RenderStep; 2], Abort> {
    let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
    let functions = ("primitive_restart_place", "primitive_restart_shade");
    let spec = RenderPipelineSpec::new(functions.0, functions.1, &colors);
    Ok([
        RenderStep::Pipeline(b.pipeline(RESTARTS, &spec.for_indirect_commands())?),
        RenderStep::Pipeline(b.pipeline(RESTARTS, &spec)?),
    ])
}

/// The viewport of band `at`.
fn band(at: u32) -> RenderStep {
    let [width, height] = BAND.map(f64::from);
    let origin = [0.0, f64::from(at) * height];
    RenderStep::Viewports(vec![ViewportRect::new(origin, [width, height])])
}

fn primitive_restart(b: &mut Bench<'_>) {
    use IndexType::{UInt16, UInt32};
    use PrimitiveType::{Triangle, TriangleStrip};
    use RenderStep::{PrimitiveRestart, PrimitiveRestartIndex};
    /// A row's name, what its encoder sets, and what it draws.
    type Row = (
        &'static str,
        &'static [RenderStep],
        (PrimitiveType, IndexType, &'static [u32]),
    );
    const AT_3: RenderStep = PrimitiveRestartIndex(3);
    // No strip here holds a place 9 but `BLOCKS`.
    const AT_9: RenderStep = PrimitiveRestartIndex(9);
    let rows: [Row; 18] = [
        ("unset-ones-16", &[], (TriangleStrip, UInt16, ONES)),
        ("unset-ones-32", &[], (TriangleStrip, UInt32, WIDE_ONES)),
        (
            "unset-narrow-ones-in-32",
            &[],
            (TriangleStrip, UInt32, ONES),
        ),
        ("index-16", &[AT_3], (TriangleStrip, UInt16, BLOCKS)),
        ("index-32", &[AT_3], (TriangleStrip, UInt32, BLOCKS)),
        ("ones-a-vertex-16", &[AT_9], (TriangleStrip, UInt16, ONES)),
        (
            "ones-a-vertex-32",
            &[AT_9],
            (TriangleStrip, UInt32, WIDE_ONES),
        ),
        (
            "ones-set-16",
            &[PrimitiveRestartIndex(0xffff)],
            (TriangleStrip, UInt16, ONES),
        ),
        (
            "narrow-ones-set-32",
            &[PrimitiveRestartIndex(0xffff)],
            (TriangleStrip, UInt32, ONES),
        ),
        (
            "past-16-bits",
            &[PrimitiveRestartIndex(0x1_0003)],
            (TriangleStrip, UInt16, BLOCKS),
        ),
        (
            "past-16-bits-ones",
            &[PrimitiveRestartIndex(0x1_0003)],
            (TriangleStrip, UInt16, ONES),
        ),
        ("last-set", &[AT_9, AT_3], (TriangleStrip, UInt16, BLOCKS)),
        (
            "off-after-an-index",
            &[AT_3, PrimitiveRestart(false)],
            (TriangleStrip, UInt16, BLOCKS),
        ),
        (
            "off-after-an-index-ones",
            &[AT_9, PrimitiveRestart(false)],
            (TriangleStrip, UInt16, ONES),
        ),
        (
            "on-after-an-index",
            &[AT_3, PrimitiveRestart(true)],
            (TriangleStrip, UInt16, BLOCKS),
        ),
        (
            "on-after-an-index-ones",
            &[AT_9, PrimitiveRestart(true)],
            (TriangleStrip, UInt16, ONES),
        ),
        ("list-16", &[AT_3], (Triangle, UInt16, BLOCKS)),
        ("list-32", &[AT_3], (Triangle, UInt32, BLOCKS)),
    ];
    for (name, set, (primitive, index_type, indices)) in rows {
        b.row(name, |b| {
            let drawn = Drawn::of(b, primitive, index_type, indices)?;
            let mut steps = vec![restart_states(b)?[0].clone()];
            steps.extend_from_slice(set);
            steps.extend([band(0), drawn.direct(), band(1), drawn.indirect(b)?]);
            restarted(b, vec![steps])
        });
    }
    // An index holds past a draw, a new pipeline state and a list, for either index type; the next
    // encoder restarts at all ones.
    b.row("held", |b| {
        let [state, other] = restart_states(b)?;
        let narrow = Drawn::of(b, TriangleStrip, UInt16, BLOCKS)?;
        let list = Drawn::of(b, Triangle, UInt16, &[0, 1, 2])?;
        let wide = Drawn::of(b, TriangleStrip, UInt32, BLOCKS)?;
        restarted(
            b,
            vec![vec![
                AT_3,
                state,
                band(0),
                narrow.direct(),
                other,
                list.direct(),
                band(1),
                wide.direct(),
            ]],
        )
    });
    b.row("next-encoder", |b| {
        let [state, _] = restart_states(b)?;
        let drawn = Drawn::of(b, TriangleStrip, UInt16, BLOCKS)?;
        restarted(
            b,
            vec![
                vec![state.clone(), AT_3, band(0), drawn.direct()],
                vec![state, band(1), drawn.direct()],
            ],
        )
    });
    // A command's strip restarts at all ones, the encoder's after it at the encoder's index.
    for (name, set, index_type, indices) in [
        ("commands-unset-ones", None, UInt16, ONES),
        ("commands-16", Some(AT_3), UInt16, BLOCKS),
        ("commands-32", Some(AT_3), UInt32, BLOCKS),
        ("commands-ones-16", Some(AT_9), UInt16, ONES),
        ("commands-ones-32", Some(AT_9), UInt32, WIDE_ONES),
    ] {
        b.row(name, |b| {
            let [state, _] = restart_states(b)?;
            let drawn = Drawn::of(b, TriangleStrip, index_type, indices)?;
            let mut steps = vec![state];
            steps.extend(set);
            steps.push(band(0));
            steps.extend(drawn.executed(b)?);
            steps.extend([band(1), drawn.direct()]);
            restarted(b, vec![steps])
        });
    }
}

/// In [`OPENGL`], the index a draw restarts at.
const CUT: u32 = 0x8000_0000;
/// The draws of a pass in OpenGL mode: the name, the primitive, the place at [`CUT`] beside the
/// all-ones indices' 15, and the indices. Lines and points are drawn with a base vertex of -1: every
/// index of theirs is odd, the all-ones ones too, so every place is on the band's first row.
const OPENGL: [(&str, PrimitiveType, u32, &[u32]); 4] = [
    (
        "triangles",
        PrimitiveType::Triangle,
        3,
        &[0, 1, 2, CUT, 4, 5, 6],
    ),
    ("lines", PrimitiveType::Line, 7, &[1, 3, 5, CUT, 9, 11]),
    ("points", PrimitiveType::Point, 3, &[1, CUT, 5]),
    (
        "strip",
        PrimitiveType::TriangleStrip,
        9,
        &[4, 5, 6, 7, CUT, 0, 1, 2],
    ),
];

fn opengl_pass_restart(b: &mut Bench<'_>) {
    use RenderStep::{PrimitiveRestart, PrimitiveRestartIndex, PrimitiveRestartOff};
    /// What an encoder sets, with the draw's own index for [`CUT`].
    #[derive(Clone, Copy)]
    enum Sets {
        Nothing,
        On(u32),
        Off(u32),
        /// (YES, index), then the call without an index, of this `BOOL`.
        Again(bool),
        /// (YES, index) of an index of 32 bits, whatever the draw's type.
        Wide(u32),
    }
    // A row's name, what its encoder sets, and whether the index drawn is the all-ones one.
    let sets = [
        ("unset-ones", Sets::Nothing, true),
        ("unset", Sets::Nothing, false),
        ("on", Sets::On(CUT), false),
        ("on-ones", Sets::On(CUT), true),
        ("off", Sets::Off(CUT), false),
        ("off-at-0-ones", Sets::Off(0), true),
        ("on-then-ones-again", Sets::Again(true), false),
        ("on-then-ones-again-ones", Sets::Again(true), true),
        ("on-then-no", Sets::Again(false), false),
        ("on-then-no-ones", Sets::Again(false), true),
        // Past 16 bits, where the draw's indices are of 16.
        ("on-at-32-ones-ones", Sets::Wide(u32::MAX), true),
        ("on-past-16-bits-ones", Sets::Wide(0x1_0003), true),
    ];
    let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
    for (draw, primitive, place, indices) in OPENGL {
        for (index_type, bits, all_ones) in [
            (IndexType::UInt16, 16, 0xffff),
            (IndexType::UInt32, 32, u32::MAX),
        ] {
            for (set, sets, ones) in sets {
                b.row(&format!("{draw}-{bits}-{set}"), |b| {
                    let functions = ("primitive_restart_place", "primitive_restart_shade");
                    let mut spec = RenderPipelineSpec::new(functions.0, functions.1, &colors);
                    // Of a function that writes no point size, Metal draws points under this class.
                    if primitive == PrimitiveType::Point {
                        spec.input_primitive_topology = PrimitiveTopologyClass::Point;
                    }
                    let state = b.pipeline(RESTARTS, &spec)?;
                    let cut = if ones { all_ones } else { place };
                    let indices: Vec<u32> = (indices.iter())
                        .map(|&index| if index == CUT { cut } else { index })
                        .collect();
                    let on_a_row = matches!(primitive, PrimitiveType::Line | PrimitiveType::Point);
                    let mut drawn = Drawn::of(b, primitive, index_type, &indices)?;
                    if on_a_row {
                        drawn.base_vertex = -1;
                    }
                    let own = |index| u64::from(if index == CUT { place } else { index });
                    let mut steps = vec![RenderStep::Pipeline(state)];
                    match sets {
                        Sets::Nothing => {}
                        Sets::On(index) => steps.push(PrimitiveRestartIndex(own(index))),
                        Sets::Off(index) => steps.push(PrimitiveRestartOff(own(index))),
                        Sets::Again(enabled) => {
                            steps.push(PrimitiveRestartIndex(own(CUT)));
                            steps.push(PrimitiveRestart(enabled));
                        }
                        Sets::Wide(index) => steps.push(PrimitiveRestartIndex(index.into())),
                    }
                    let over = |at| match on_a_row {
                        true => row_band(at),
                        false => band(at),
                    };
                    let indirect = drawn.indirect(b)?;
                    steps.extend([over(0), drawn.direct(), over(1), indirect]);
                    restarted_in(b, vec![(steps, true)])
                });
            }
        }
    }
    // The mode is the pass's: a list after it, in a pass without it, takes the index as a vertex.
    b.row("next-pass-without-the-mode", |b| {
        let [state, _] = restart_states(b)?;
        let list = [0, 1, 2, 3, 4, 5, 6];
        let drawn = Drawn::of(b, PrimitiveType::Triangle, IndexType::UInt16, &list)?;
        let steps = |at| {
            let set = PrimitiveRestartIndex(3);
            vec![state.clone(), set, band(at), drawn.direct()]
        };
        restarted_in(b, vec![(steps(0), true), (steps(1), false)])
    });
    // The strip at the all-ones index of 32 bits, its indices of 16, in a pass of either kind.
    b.row("strip-16-at-32-ones-in-each-pass", |b| {
        let [state, _] = restart_states(b)?;
        let drawn = Drawn::of(b, PrimitiveType::TriangleStrip, IndexType::UInt16, ONES)?;
        let steps = |at| {
            let set = PrimitiveRestartIndex(u32::MAX.into());
            vec![state.clone(), set, band(at), drawn.direct()]
        };
        restarted_in(b, vec![(steps(0), true), (steps(1), false)])
    });
}

/// The fixture whose instances lie one below another.
const INSTANCED: &str = "opengl_restart";
/// The sides of what one draw of it covers: an instance a half.
const HALVES: [u32; 2] = [32, 16];

/// The viewport of draw `at` of the fixture, a sixteenth of a pixel off the centres of each half's
/// first row where the draw's places all lie on it ([`row_band`]).
fn halves(at: u32, on_a_row: bool) -> RenderStep {
    let [width, height] = HALVES.map(f64::from);
    let off = if on_a_row { 7.0 / 16.0 } else { 0.0 };
    let origin = [off, f64::from(at) * height + off];
    RenderStep::Viewports(vec![ViewportRect::new(origin, [width, height])])
}

/// Render `passes` in OpenGL mode one after another into one target of two draws' halves, and emit
/// one more than the place and than the instance each pixel's primitive takes its flat values from.
fn drawn_in_halves(b: &mut Bench<'_>, passes: Vec<Vec<RenderStep>>) -> Result<(), Abort> {
    let size = [HALVES[0], 2 * HALVES[1]];
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, size))?;
    let work: Vec<RenderWork> = (passes.into_iter().enumerate())
        .map(|(at, steps)| {
            let color = match at {
                0 => PassColor::cleared(target, [0.0; 4]),
                _ => PassColor::loaded(target),
            };
            RenderWork::Pass(
                RenderPass::clearing(vec![color])
                    .drawing(steps)
                    .in_opengl_mode(),
            )
        })
        .collect();
    b.render(&work)?;
    let texels = b.texels(target, size, Element::U32, 4)?;
    for (name, lane) in [("places", 0), ("instances", 4)] {
        let words = texels.chunks(16).map(|texel| texel[lane]).collect();
        b.shows(name, words, Element::U8, size[0]);
    }
    Ok(())
}

/// The fixture's state for `primitive`, one that indirect commands take where `commands`.
fn halves_state(
    b: &mut Bench<'_>,
    primitive: PrimitiveType,
    commands: bool,
) -> Result<RenderStep, Abort> {
    let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
    let mut spec = RenderPipelineSpec::new("or_place", "or_shade", &colors);
    if primitive == PrimitiveType::Point {
        spec.input_primitive_topology = PrimitiveTopologyClass::Point;
    }
    if commands {
        spec = spec.for_indirect_commands();
    }
    Ok(RenderStep::Pipeline(b.pipeline(INSTANCED, &spec)?))
}

/// The draw of [`OPENGL`]'s `indices`, `cut` for [`CUT`], and whether its places all lie on a row.
fn opengl_draw(
    b: &mut Bench<'_>,
    primitive: PrimitiveType,
    index_type: IndexType,
    (indices, cut): (&[u32], u32),
) -> Result<(Drawn, bool), Abort> {
    let indices: Vec<u32> = (indices.iter())
        .map(|&index| if index == CUT { cut } else { index })
        .collect();
    let on_a_row = !matches!(
        primitive,
        PrimitiveType::Triangle | PrimitiveType::TriangleStrip
    );
    let mut drawn = Drawn::of(b, primitive, index_type, &indices)?;
    if on_a_row {
        drawn.base_vertex = -1;
    }
    Ok((drawn, on_a_row))
}

fn opengl_pass_draws(b: &mut Bench<'_>) {
    use RenderStep::{PrimitiveRestart, PrimitiveRestartIndex, PrimitiveRestartOff};
    const LINE_STRIP: (&str, PrimitiveType, u32, &[u32]) = (
        "line-strip",
        PrimitiveType::LineStrip,
        7,
        &[1, 3, 5, CUT, 9, 11],
    );
    const TYPES: [(IndexType, u32, u32); 2] = [
        (IndexType::UInt16, 16, 0xffff),
        (IndexType::UInt32, 32, u32::MAX),
    ];
    // What an encoder sets before a draw whose index is the all-ones one, or its own place.
    let sets = |place: u32| {
        let place = u64::from(place);
        [
            ("unset-ones", None, true),
            ("unset", None, false),
            ("on", Some(PrimitiveRestartIndex(place)), false),
            ("off", Some(PrimitiveRestartOff(place)), false),
        ]
    };
    // A line strip, direct and indirect; then the lists and the strips of two instances.
    let (_, primitive, place, indices) = LINE_STRIP;
    for (index_type, bits, all_ones) in TYPES {
        for (set, step, ones) in sets(place) {
            b.row(&format!("line-strip-{bits}-{set}"), |b| {
                let state = halves_state(b, primitive, false)?;
                let cut = if ones { all_ones } else { place };
                let (drawn, row) = opengl_draw(b, primitive, index_type, (indices, cut))?;
                let mut steps = vec![state];
                steps.extend(step);
                let indirect = drawn.indirect(b)?;
                steps.extend([halves(0, row), drawn.direct(), halves(1, row), indirect]);
                drawn_in_halves(b, vec![steps])
            });
        }
    }
    for (draw, primitive, place, indices) in OPENGL.into_iter().chain([LINE_STRIP]) {
        for (set, step, ones) in sets(place) {
            b.row(&format!("{draw}-two-instances-{set}"), |b| {
                let state = halves_state(b, primitive, false)?;
                let cut = if ones { 0xffff } else { place };
                let (mut drawn, row) =
                    opengl_draw(b, primitive, IndexType::UInt16, (indices, cut))?;
                drawn.instances = 2;
                let mut steps = vec![state];
                steps.extend(step);
                let indirect = drawn.indirect(b)?;
                steps.extend([halves(0, row), drawn.direct(), halves(1, row), indirect]);
                drawn_in_halves(b, vec![steps])
            });
        }
    }
    // A command takes neither the mode nor what the encoder set: the direct draw after it does.
    for (draw, primitive, place, indices) in OPENGL.into_iter().chain([LINE_STRIP]) {
        for (set, step, ones) in [
            ("unset-ones", None, true),
            ("on", Some(PrimitiveRestartIndex(place.into())), false),
            ("off-ones", Some(PrimitiveRestartOff(place.into())), true),
        ] {
            b.row(&format!("commands-{draw}-{set}"), |b| {
                let state = halves_state(b, primitive, true)?;
                let cut = if ones { 0xffff } else { place };
                let (drawn, row) = opengl_draw(b, primitive, IndexType::UInt16, (indices, cut))?;
                let mut steps = vec![state];
                steps.extend(step);
                steps.push(halves(0, row));
                steps.extend(drawn.executed(b)?);
                steps.extend([halves(1, row), drawn.direct()]);
                drawn_in_halves(b, vec![steps])
            });
        }
    }
    // A list of triangles whose place 3 is its cut, drawn twice.
    let (_, list, place, indices) = OPENGL[0];
    let on = PrimitiveRestartIndex(place.into());
    let off = PrimitiveRestartOff(place.into());
    let between = [
        ("held", on.clone(), None),
        ("on-then-off", on.clone(), Some(off.clone())),
        ("off-then-on", off.clone(), Some(on.clone())),
        ("off-then-ones", off, Some(PrimitiveRestart(true))),
        ("on-then-ones", on.clone(), Some(PrimitiveRestart(true))),
    ];
    for (name, first, second) in between {
        b.row(name, |b| {
            let states = [halves_state(b, list, false)?, halves_state(b, list, true)?];
            let (drawn, _) = opengl_draw(b, list, IndexType::UInt16, (indices, place))?;
            let (ones, _) = opengl_draw(b, list, IndexType::UInt16, (indices, 0xffff))?;
            let last = match second {
                Some(PrimitiveRestart(_)) => ones,
                _ => drawn,
            };
            let [state, other] = states;
            let mut steps = vec![state, first, halves(0, false), drawn.direct(), other];
            steps.extend(second);
            steps.extend([halves(1, false), last.direct()]);
            drawn_in_halves(b, vec![steps])
        });
    }
    // Each encoder starts at the all-ones index, whatever the one before it set.
    for (name, set) in [
        ("next-encoder-after-on", true),
        ("next-encoder-after-off", false),
    ] {
        b.row(name, |b| {
            let state = halves_state(b, list, false)?;
            let (drawn, _) = opengl_draw(b, list, IndexType::UInt16, (indices, place))?;
            let (ones, _) = opengl_draw(b, list, IndexType::UInt16, (indices, 0xffff))?;
            let set = match set {
                true => PrimitiveRestartIndex(place.into()),
                false => PrimitiveRestartOff(place.into()),
            };
            let next = if set == on { drawn } else { ones };
            drawn_in_halves(
                b,
                vec![
                    vec![state.clone(), set, halves(0, false), drawn.direct()],
                    vec![state, halves(1, false), next.direct()],
                ],
            )
        });
    }
}

/// The viewport of band `at` for lines and points: the fixture's first row of places, which theirs
/// all are, a sixteenth of a pixel off the centres of the band's first row of pixels. An Intel GPU
/// does not draw the pixels on the far edge of a viewport like this one, where the last row's are.
fn row_band(at: u32) -> RenderStep {
    let [width, height] = BAND.map(f64::from);
    let origin = [7.0 / 16.0, f64::from(at) * height + 7.0 / 16.0];
    let size = [width, height - 7.0 / 8.0];
    RenderStep::Viewports(vec![ViewportRect::new(origin, size)])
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

// ---- The sample coverage -------------------------------------------------------------------------

/// The fixture of a fullscreen triangle and of the kernels that read which samples it wrote.
const SAMPLES: &str = "psc_sample_coverage";
/// The sides of the target those kernels read.
const SAMPLED: [u32; 2] = [16, 16];

/// A private state of `setSampleCoverage:` of `coverage`.
const fn covering(coverage: f32) -> PrivateState {
    PrivateState {
        sample_coverage: Some(coverage.to_bits()),
        ..PrivateState::NONE
    }
}

/// Emit the mask of samples `kernel` finds written in each pixel of a quad of `texture`, and that
/// every other quad's are the same.
fn shows_quad(
    b: &mut Bench<'_>,
    (kernel, texture): (&str, Handle),
    written: &str,
) -> Result<(), Abort> {
    let words = b.read_by((SAMPLES, kernel), texture, SAMPLED, 1024)?;
    let word = |x: usize, y: usize| words.get((16 * y + x) * 4..(16 * y + x) * 4 + 4);
    let quad = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(x, y)| word(x, y));
    let alike = (0..256).all(|at| {
        let (x, y) = (at % 16, at / 16);
        word(x, y) == quad[2 * (y % 2) + x % 2]
    });
    let shown = quad.iter().flat_map(|word| word.unwrap_or_default());
    b.shows(written, shown.copied().collect(), Element::U32, 2);
    b.shows_value("every-quad-alike", Value::Bool(alike));
    Ok(())
}

fn sample_coverage(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    let inverted = |state| PrivateState {
        sample_coverage_invert: true,
        ..state
    };
    let masked = |state| PrivateState {
        sample_mask: Some(0b0110),
        ..state
    };
    let rows = [
        ("four-0", 4, covering(0.0)),
        ("four-a-sixteenth", 4, covering(1.0 / 16.0)),
        ("four-an-eighth", 4, covering(0.125)),
        ("four-a-quarter", 4, covering(0.25)),
        ("four-a-half", 4, covering(0.5)),
        ("four-eleven-sixteenths", 4, covering(11.0 / 16.0)),
        ("four-three-quarters", 4, covering(0.75)),
        ("four-1", 4, covering(1.0)),
        ("four-below-0", 4, covering(-1.0)),
        ("four-past-1", 4, covering(2.0)),
        ("four-nan", 4, covering(f32::NAN)),
        ("four-a-half-inverted", 4, inverted(covering(0.5))),
        ("four-a-quarter-inverted", 4, inverted(covering(0.25))),
        ("four-unset-inverted", 4, inverted(PrivateState::NONE)),
        ("four-a-half-masked", 4, masked(covering(0.5))),
        ("two-a-quarter", 2, covering(0.25)),
        ("two-a-half", 2, covering(0.5)),
        ("two-five-eighths", 2, covering(0.625)),
        ("one-a-half", 1, covering(0.5)),
        ("one-past-a-half", 1, covering(0.625)),
        ("one-a-quarter-inverted", 1, inverted(covering(0.25))),
    ];
    for (name, samples, private) in rows {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(FORMAT))];
            let spec = RenderPipelineSpec::new("psc_vertex", "psc_white", &colors)
                .multisampled(samples)
                .with_private(private);
            let pipeline = b.pipeline(SAMPLES, &spec)?;
            let target = b.target(&TargetSpec::read(FORMAT, SAMPLED).multisampled(samples))?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                    .drawing(vec![RenderStep::Pipeline(pipeline), RenderStep::triangle()]),
            )])?;
            let kernel = match samples {
                1 => "psc_read",
                _ => "psc_read_samples",
            };
            shows_quad(b, (kernel, target), "samples")
        });
    }
    b.row("beside-the-functions-mask", |b| {
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("rt6_resolve_full", "rt6_resolve_masked", &colors)
            .multisampled(4)
            .with_private(covering(0.75));
        let pipeline = b.pipeline("rt6_resolves", &spec)?;
        let target = b.target(&TargetSpec::read(FORMAT, SAMPLED).multisampled(4))?;
        let z = b.floats(&[0.5])?;
        let written = b.words(&[0b0111])?;
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(z, 0),
                RenderStep::fragment_buffer(written, 0),
                RenderStep::triangle(),
            ]),
        )])?;
        shows_quad(b, ("psc_read_samples", target), "samples")
    });
    for (name, fragment) in [
        ("depth-alone", None),
        ("depth-under-a-function", Some("psc_white")),
    ] {
        b.row(name, |b| {
            let format = PixelFormat::Depth32Float;
            let colors = [Some(ColorState::new(FORMAT))];
            let held: &[Option<ColorState>] = match fragment {
                Some(_) => &colors,
                None => &[],
            };
            let stage = fragment.map(StageFunction::named);
            let spec = RenderPipelineSpec::of(StageFunction::named("psc_vertex"), stage, held)
                .multisampled(4)
                .depth_stencil(Some(format), None)
                .with_private(covering(0.5));
            let pipeline = b.pipeline(SAMPLES, &spec)?;
            let mut state = DepthStencilDescriptor::default();
            state.depth_write_enabled = true;
            let state = b.depth_state(&state)?;
            let depth = b.target(&TargetSpec::read(format, SAMPLED).multisampled(4))?;
            let color = match fragment {
                Some(_) => {
                    let target = TargetSpec::plain(FORMAT, SAMPLED).multisampled(4);
                    vec![PassColor::cleared(b.target(&target)?, [0.0; 4])]
                }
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
            shows_quad(b, ("psc_read_depth_samples", depth), "samples")
        });
    }
}

// ---- The depth comparisons' clamp ----------------------------------------------------------------

fn depth_compare_clamp(b: &mut Bench<'_>) {
    const FIXTURE: &str = "pdc_compare_clamp";
    /// The slot of `pdc_slot`'s sampler, and the bit of every constexpr one.
    const SLOT: u32 = 1 << 2;
    const CONSTEXPR: u32 = 1 << 31;
    const SIZE: [u32; 2] = [4, 4];
    use CompareFunction::{GreaterEqual, LessEqual};
    // A sampler of the case's compares through the slot; `None` is the function's own, `Less`.
    let above = (Some(LessEqual), 1.0, 2.0);
    let below = (Some(GreaterEqual), 0.0, -1.0);
    let not_a_number = (Some(LessEqual), 0.5, f32::NAN);
    let rows = [
        ("slot-above-1-unmasked", 0, above),
        ("slot-above-1", SLOT, above),
        ("slot-above-1-by-other-bits", !SLOT, above),
        ("slot-below-0-unmasked", 0, below),
        ("slot-below-0", SLOT, below),
        ("slot-below-0-by-every-bit", u32::MAX, below),
        ("slot-nan", SLOT, not_a_number),
        ("constexpr-below-0-unmasked", 0, (None, 0.0, -1.0)),
        ("constexpr-below-0", CONSTEXPR, (None, 0.0, -1.0)),
        (
            "constexpr-below-0-by-other-bits",
            !CONSTEXPR,
            (None, 0.0, -1.0),
        ),
        ("constexpr-nan", CONSTEXPR, (None, 0.5, f32::NAN)),
    ];
    for (name, mask, (function, held, reference)) in rows {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
            let (fragment, slot) = match function {
                Some(_) => ("pdc_slot", 1),
                None => ("pdc_constexpr", 0),
            };
            let spec = RenderPipelineSpec::new("pdc_vertex", fragment, &colors).with_private(
                PrivateState {
                    fragment_depth_compare_clamp_mask: Some(mask),
                    ..PrivateState::NONE
                },
            );
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let depth = b.target(&TargetSpec::read(PixelFormat::Depth32Float, SIZE))?;
            let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let references = b.floats(&[reference, reference, 0.0, 0.0])?;
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::FragmentTexture {
                    texture: depth,
                    index: slot,
                },
                RenderStep::fragment_buffer(references, 0),
            ];
            if let Some(function) = function {
                let mut spec = SamplerSpec::new();
                spec.compare_function = function;
                let sampler = b.sampler(&spec)?;
                steps.push(RenderStep::FragmentSampler { sampler, index: 2 });
            }
            steps.push(RenderStep::triangle());
            let cleared =
                RenderPass::clearing(Vec::new()).with_depth(PassDepth::cleared(depth, held));
            let compared = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
            b.render(&[
                RenderWork::Pass(cleared),
                RenderWork::Pass(compared.drawing(steps)),
            ])?;
            b.shows_texels("passed", target, SIZE, Element::U8, 4)
        });
    }
}

// ---- The setters that change nothing -------------------------------------------------------------

fn without_effect(b: &mut Bench<'_>) {
    let ids = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
    for (mode, open_gl_mode) in [("plain", false), ("in-the-mode", true)] {
        let set = PrivateState {
            open_gl_mode,
            ..PrivateState::NONE
        };
        // The depth 0.5 and one more than the clear's 4 stand after the draw.
        b.row(&format!("depth-stencil-write-disabled-{mode}"), |b| {
            const SIZE: [u32; 2] = [4, 4];
            const FORMAT: PixelFormat = PixelFormat::Depth32FloatStencil8;
            let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
            let spec = RenderPipelineSpec::new("psc_vertex", "psc_white", &colors)
                .depth_stencil(Some(FORMAT), Some(FORMAT))
                .with_private(PrivateState {
                    depth_stencil_write_disabled: true,
                    ..set
                });
            let pipeline = b.pipeline(SAMPLES, &spec)?;
            let mut state = DepthStencilDescriptor::default();
            state.depth_write_enabled = true;
            for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                face.depth_stencil_pass_operation = StencilOperation::IncrementClamp;
            }
            let state = b.depth_state(&state)?;
            let color = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let held = b.target(&TargetSpec::plain(FORMAT, SIZE))?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(color, [0.0; 4])])
                    .with_depth(PassDepth::cleared(held, 1.0))
                    .with_stencil(PassStencil::cleared(held, 4))
                    .drawing(vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::DepthStencilState(state),
                        RenderStep::triangle(),
                    ]),
            )])?;
            for (name, plane, element) in [
                ("depth", Plane::Depth, Element::F32),
                ("stencil", Plane::Stencil, Element::U8),
            ] {
                let texels = b.texels_at(held, (ReadAt::BASE, plane), SIZE, element, 1)?;
                b.shows(name, texels, element, SIZE[0]);
            }
            Ok(())
        });
        // A triangle over the whole field, cut at its column 11 by the first distance.
        b.row(&format!("clip-distance-enable-mask-0-{mode}"), |b| {
            let spec = RenderPipelineSpec::new("di_clipped", "di_vertex", &ids).with_private(
                PrivateState {
                    clip_distance_enable_mask: Some(0),
                    ..set
                },
            );
            let vertices = [
                [0.0, 0.0, -11.0, 1.0],
                [64.0, 0.0, 53.0, 1.0],
                [0.0, 32.0, -11.0, 1.0],
            ];
            let steps = [draw(PrimitiveType::Triangle, 3)];
            shows_vertices(b, "vertex", &spec, &vertices, &steps)
        });
        for (name, vertex, private) in [
            (
                "point-coord-lower-left",
                "di_point",
                PrivateState {
                    point_coord_lower_left: true,
                    ..set
                },
            ),
            (
                "point-size-output-vs",
                "di_point",
                PrivateState {
                    point_size_output_vs: true,
                    ..set
                },
            ),
            (
                "point-size-output-vs-of-no-size",
                "di_pixel",
                PrivateState {
                    point_size_output_vs: true,
                    ..set
                },
            ),
        ] {
            b.row(&format!("{name}-{mode}"), |b| {
                let spec = RenderPipelineSpec::new(vertex, "di_point_coordinate", &ids)
                    .topology_class(PrimitiveTopologyClass::Point)
                    .with_private(private);
                let vertices = [[6.5, 6.5, 5.0, 0.0], [20.5, 8.5, 3.0, 0.0]];
                let steps = [draw(PrimitiveType::Point, 2)];
                shows_vertices(b, "half-pixels", &spec, &vertices, &steps)
            });
        }
        // The same triangle in either order: 1 where it is front-facing, the code 51 where not.
        b.row(&format!("two-side-enabled-{mode}"), |b| {
            const SIZE: [u32; 2] = [16, 8];
            let format = PixelFormat::R8Unorm;
            let colors = [Some(ColorState::new(format))];
            let of = b.library("a2_front_facing")?;
            let fragment = StageFunction::of(of, "a2_front_facing");
            let spec =
                RenderPipelineSpec::of(StageFunction::named("pi_place"), Some(fragment), &colors)
                    .with_private(PrivateState {
                        two_side: true,
                        ..set
                    });
            let pipeline = b.pipeline(LINES, &spec)?;
            let target = b.target(&TargetSpec::plain(format, SIZE))?;
            let points = b.floats(&[
                0.25, 0.25, 7.25, 0.25, 0.25, 7.25, //
                8.25, 0.25, 8.25, 7.25, 15.25, 0.25,
            ])?;
            let frame = b.floats(&[SIZE[0] as f32, SIZE[1] as f32, 0.0, 0.0])?;
            let faces = b.floats(&[1.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 1.0])?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(points, 0),
                    RenderStep::vertex_buffer(frame, 1),
                    RenderStep::fragment_buffer(faces, 0),
                    draw(PrimitiveType::Triangle, 6),
                ]),
            )])?;
            b.shows_texels("front", target, SIZE, Element::U8, 1)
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
    // (docs/ACCEPTED-DIFFERENCES.md), which this row leaves unasked.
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

// ---- The provoking vertex ------------------------------------------------------------------------

/// The sides of the provoking vertex's target.
const SIDES: [u32; 2] = [32, 32];
/// The rows an instance lies below the one before it.
const INSTANCE_ROWS: u32 = 16;
/// Vertices by their place in pixels: a zigzag whose triangles tile a band, the ends of lines along
/// a row of pixel centres, a triangle whose first edge lies along another, and three points.
const PLACES: [[f32; 2]; 16] = [
    [2.0, 12.0],
    [6.0, 4.0],
    [10.0, 12.0],
    [14.0, 4.0],
    [18.0, 12.0],
    [22.0, 4.0],
    [2.0625, 14.5],
    [10.0625, 14.5],
    [14.0625, 14.5],
    [28.0625, 14.5],
    [2.0625, 1.5],
    [14.0625, 1.5],
    [2.0625, 12.5],
    [25.5, 2.5],
    [27.5, 6.5],
    [29.5, 2.5],
];
/// The pixel in the middle of triangle `i` of the zigzag's strip, for each `i`.
const MIDDLES: [[u32; 2]; 4] = [[6, 9], [10, 6], [14, 9], [18, 6]];

/// What a draw of the places reads.
struct Placed {
    pipeline: Handle,
    points: Handle,
    frame: Handle,
}

impl Placed {
    fn of(b: &mut Bench<'_>, vertex: &str, commands: bool) -> Result<Self, Abort> {
        let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
        let spec = RenderPipelineSpec::new(vertex, "pi_ids", &colors);
        let spec = if commands {
            spec.for_indirect_commands()
        } else {
            spec
        };
        let [width, height] = SIDES.map(|side| side as f32);
        Ok(Self {
            pipeline: b.pipeline(LINES, &spec)?,
            points: b.floats(PLACES.as_flattened())?,
            frame: b.floats(&[width, height, INSTANCE_ROWS as f32, 0.0])?,
        })
    }

    /// The state and the buffers.
    fn bound(&self) -> [RenderStep; 3] {
        [
            RenderStep::Pipeline(self.pipeline),
            RenderStep::vertex_buffer(self.points, 0),
            RenderStep::vertex_buffer(self.frame, 1),
        ]
    }

    /// The target after a pass of `steps`, behind the state and the buffers.
    fn drawn(&self, b: &mut Bench<'_>, steps: Vec<RenderStep>) -> Result<Handle, Abort> {
        let mut all = self.bound().to_vec();
        all.extend(steps);
        cleared_and_drawn(b, all)
    }
}

/// A new target after one pass of `steps`.
fn cleared_and_drawn(b: &mut Bench<'_>, steps: Vec<RenderStep>) -> Result<Handle, Abort> {
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIDES))?;
    let color = PassColor::cleared(target, [0.0; 4]);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![color]).drawing(steps),
    )])?;
    Ok(target)
}

/// `setProvokingVertexMode:` of a primitive's first vertex, or its last.
const FIRST: RenderStep = RenderStep::ProvokingVertexMode(0);
const LAST: RenderStep = RenderStep::ProvokingVertexMode(1);

/// Emit the texels of `target` at `pixels`, four words each: a primitive's number, the ID and the
/// instance of the vertex its flat inputs are read from, and 1 where a fragment was drawn.
fn shows_ids(
    b: &mut Bench<'_>,
    name: &str,
    target: Handle,
    pixels: &[[u32; 2]],
) -> Result<(), Abort> {
    let texels = b.texels(target, SIDES, Element::U32, 4)?;
    let read = pixels.iter().flat_map(|&[x, y]| {
        let at = ((y * SIDES[0] + x) * 16) as usize;
        texels[at..at + 16].iter().copied()
    });
    b.shows(name, read.collect(), Element::U32, 4);
    Ok(())
}

/// `count` vertices from `first`, of `instances` instances.
fn from(primitive: PrimitiveType, first: u32, count: u32, instances: u32) -> RenderStep {
    RenderStep::Draw {
        primitive,
        first,
        count,
        instances,
    }
}

fn provoking_vertex(b: &mut Bench<'_>) {
    use PrimitiveType::{Line, LineStrip, Point, Triangle, TriangleStrip};
    let lines = [[6, 14], [12, 14], [20, 14]];
    let edge = [[8, 1]];
    let points = [[25, 2], [27, 6], [29, 2]];
    let below = |pixels: &[[u32; 2]]| -> Vec<[u32; 2]> {
        (0..2)
            .flat_map(|row| (pixels.iter()).map(move |&[x, y]| [x, y + row * INSTANCE_ROWS]))
            .collect()
    };
    type Pixels = Vec<[u32; 2]>;
    let plain: [(&str, &str, Vec<RenderStep>, Pixels); 9] = [
        (
            "triangles",
            "pi_place",
            vec![from(Triangle, 0, 6, 1)],
            vec![MIDDLES[0], MIDDLES[3]],
        ),
        (
            "triangle-strip",
            "pi_place",
            vec![from(TriangleStrip, 0, 6, 1)],
            MIDDLES.to_vec(),
        ),
        (
            "triangle-strip-from-1",
            "pi_place",
            vec![from(TriangleStrip, 1, 5, 1)],
            MIDDLES[1..].to_vec(),
        ),
        (
            "instances",
            "pi_place",
            vec![from(TriangleStrip, 0, 6, 2)],
            below(&MIDDLES),
        ),
        (
            "lines",
            "pi_place",
            vec![from(Line, 6, 4, 1)],
            vec![lines[0], lines[2]],
        ),
        (
            "line-strip",
            "pi_place",
            vec![from(LineStrip, 6, 4, 1)],
            lines.to_vec(),
        ),
        (
            "edges",
            "pi_place",
            vec![
                RenderStep::FillMode(TriangleFillMode::Lines),
                from(Triangle, 10, 3, 1),
            ],
            edge.to_vec(),
        ),
        (
            "points",
            "pi_points",
            vec![from(Point, 13, 3, 1)],
            points.to_vec(),
        ),
        // The mode the encoder starts at, then set again after a draw under the other.
        (
            "set-again",
            "pi_place",
            vec![
                from(Triangle, 0, 3, 1),
                LAST,
                from(Triangle, 1, 3, 1),
                FIRST,
                from(Triangle, 2, 3, 1),
                LAST,
                LAST,
                from(Triangle, 3, 3, 1),
            ],
            MIDDLES.to_vec(),
        ),
    ];
    for (name, vertex, draws, pixels) in plain {
        b.row(name, |b| {
            let placed = Placed::of(b, vertex, false)?;
            for (mode, set) in [("first", FIRST), ("last", LAST)] {
                let mut steps = vec![set];
                steps.extend(draws.iter().cloned());
                let target = placed.drawn(b, steps)?;
                shows_ids(b, mode, target, &pixels)?;
            }
            Ok(())
        });
    }
    b.row("indexed", |b| {
        let placed = Placed::of(b, "pi_place", false)?;
        // A strip restarted once, and a list of shuffled indices.
        let narrow: Vec<u8> = ([0u16, 1, 2, 3, 0xffff, 3, 4, 5].iter())
            .flat_map(|index| index.to_le_bytes())
            .collect();
        let narrow = b.buffer(&narrow)?;
        let wide = b.words(&[2, 0, 1, 2, 4, 3])?;
        // A plain draw's four arguments, then an indexed one's five.
        let arguments = b.words(&[6, 1, 0, 0, 6, 1, 0, 1, 0])?;
        let strip = RenderStep::DrawIndexed {
            primitive: TriangleStrip,
            count: 8,
            index_type: IndexType::UInt16,
            indices: narrow,
            offset: 0,
            instances: 1,
            base_vertex: 0,
            base_instance: 0,
        };
        let list = RenderStep::DrawIndexed {
            primitive: Triangle,
            count: 6,
            index_type: IndexType::UInt32,
            indices: wide,
            offset: 0,
            instances: 1,
            base_vertex: 1,
            base_instance: 0,
        };
        let indirect = RenderStep::DrawIndirect {
            primitive: TriangleStrip,
            arguments,
            offset: 0,
        };
        let indexed_indirect = RenderStep::DrawIndexedIndirect {
            primitive: Triangle,
            index_type: IndexType::UInt32,
            indices: wide,
            index_offset: 0,
            arguments,
            offset: 16,
        };
        let restarted = [MIDDLES[0], MIDDLES[1], MIDDLES[3]];
        let listed = [MIDDLES[1], MIDDLES[3]];
        for (name, draw, pixels) in [
            ("strip-restarted", strip, &restarted[..]),
            ("list-at-base-1", list, &listed),
            ("strip-indirect", indirect, &MIDDLES),
            ("list-indirect-at-base-1", indexed_indirect, &listed),
        ] {
            for (mode, set) in [("first", FIRST), ("last", LAST)] {
                let target = placed.drawn(b, vec![set, draw.clone()])?;
                shows_ids(b, &format!("{name}-{mode}"), target, pixels)?;
            }
        }
        Ok(())
    });
    // The mode set before the state, and what the next encoder of the command buffer starts at.
    b.row("encoders", |b| {
        let placed = Placed::of(b, "pi_place", false)?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIDES))?;
        let mut before = vec![LAST];
        before.extend(placed.bound());
        before.push(from(Triangle, 0, 3, 1));
        let mut next = placed.bound().to_vec();
        next.push(from(Triangle, 1, 3, 1));
        b.render(&[
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(before),
            ),
            RenderWork::Pass(RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(next)),
        ])?;
        shows_ids(b, "last-then-a-new-encoder", target, &MIDDLES[..2])
    });
    for (name, vertex, fragment) in [
        ("weights", "pv_vertex_smooth", "pv_weights"),
        ("weights-beside-a-flat-input", "pv_vertex", "pv_both"),
    ] {
        b.row(name, |b| weights(b, vertex, fragment));
    }
    for (name, mesh, row) in [
        ("triangles-of-a-mesh", "provoking_triangles", 5),
        ("lines-of-a-mesh", "provoking_lines", 3),
    ] {
        b.row(name, |b| {
            let functions = MeshFunctions {
                object: None,
                mesh,
                fragment: "provoking_fragment",
                attachments: 1,
                depth: false,
                constants: None,
            };
            let pipeline = b.mesh_pipeline("mesh_provoking", &functions)?;
            for (mode, set) in [("first", FIRST), ("last", LAST)] {
                let steps = vec![
                    RenderStep::Pipeline(pipeline),
                    set,
                    RenderStep::Viewport(ViewportRect::new([0.0; 2], [32.0, 8.0])),
                    RenderStep::DrawMeshThreadgroups {
                        groups: [1; 3],
                        mesh: [12, 1, 1],
                    },
                ];
                let target = cleared_and_drawn(b, steps)?;
                let pixels = [0, 1, 2, 3].map(|column| [8 * column + 3, row]);
                shows_ids(b, mode, target, &pixels)?;
            }
            Ok(())
        });
    }
    // The commands inherit the state and the buffers; a draw beside them reads by the mode.
    b.row("commands", |b| {
        let placed = Placed::of(b, "pi_place", true)?;
        let mut descriptor = IcbDescriptor::new();
        descriptor.command_types = IndirectCommandType::DRAW;
        descriptor.inherit_pipeline_state = true;
        descriptor.inherit_buffers = true;
        let commands: Vec<EncodedCommand> = [(Triangle, 0, 3), (TriangleStrip, 1, 4)]
            .map(|(primitive, first, count)| {
                EncodedCommand::Render(vec![RenderCommandStep::Draw {
                    primitive,
                    first,
                    count,
                    instances: 1,
                    base_instance: 0,
                }])
            })
            .to_vec();
        let icb = b.commands(&descriptor, &commands)?;
        for (mode, set) in [("first", FIRST), ("last", LAST)] {
            let mut steps = vec![set];
            steps.extend(
                [placed.points, placed.frame].map(|buffer| RenderStep::UseBuffer {
                    buffer,
                    write: false,
                    stages: STAGE_VERTEX,
                }),
            );
            steps.extend([
                RenderStep::ExecuteCommands {
                    commands: icb,
                    first: 0,
                    count: 2,
                },
                from(Triangle, 3, 3, 1),
            ]);
            let target = placed.drawn(b, steps)?;
            shows_ids(b, mode, target, &MIDDLES)?;
        }
        Ok(())
    });
}

/// Emit, for each triangle of the zigzag's strip and each of its vertices in the strip's order,
/// which of `[[barycentric_coord]]`'s three weighs most at a pixel near that vertex.
fn weights(b: &mut Bench<'_>, vertex: &str, fragment: &str) -> Result<(), Abort> {
    const FORMATS: [PixelFormat; 3] = [
        PixelFormat::RGBA32Float,
        PixelFormat::RGBA32Float,
        PixelFormat::RGBA32Uint,
    ];
    /// Each triangle's pixels, one near each of its vertices in the strip's order.
    const NEAR: [[[u32; 2]; 3]; 4] = [
        [[3, 11], [5, 5], [8, 11]],
        [[7, 4], [9, 10], [12, 4]],
        [[11, 11], [13, 5], [16, 11]],
        [[15, 4], [17, 10], [20, 4]],
    ];
    let colors = FORMATS.map(|format| Some(ColorState::new(format)));
    let pipeline = b.pipeline(
        "rt6_provoking",
        &RenderPipelineSpec::new(vertex, fragment, &colors),
    )?;
    let clip: Vec<f32> = (PLACES[..6].iter())
        .flat_map(|[x, y]| [x / 16.0 - 1.0, 1.0 - y / 16.0, 0.0, 1.0])
        .collect();
    let positions = b.floats(&clip)?;
    for (mode, set) in [("first", FIRST), ("last", LAST)] {
        let mut targets = Vec::new();
        for format in FORMATS {
            targets.push(b.target(&TargetSpec::plain(format, SIDES))?);
        }
        let attached = (targets.iter())
            .map(|target| PassColor::cleared(*target, [0.0; 4]))
            .collect();
        b.render(&[RenderWork::Pass(RenderPass::clearing(attached).drawing(
            vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(positions, 0),
                set,
                draw(PrimitiveType::TriangleStrip, 6),
            ],
        ))])?;
        let texels = b.texels(targets[0], SIDES, Element::F32, 4)?;
        let heaviest: Vec<u8> = (NEAR.as_flattened().iter())
            .map(|&[x, y]| {
                let at = ((y * SIDES[0] + x) * 16) as usize;
                let words = texels[at..at + 12].as_chunks::<4>().0;
                let weights: Vec<f32> = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
                (0u8..3)
                    .max_by(|&a, &b| weights[usize::from(a)].total_cmp(&weights[usize::from(b)]))
                    .unwrap_or_default()
            })
            .collect();
        b.shows(&format!("heaviest-{mode}"), heaviest, Element::U8, 3);
        shows_ids(b, &format!("ids-{mode}"), targets[2], &MIDDLES)?;
    }
    Ok(())
}

// ---- The fill mode of points ---------------------------------------------------------------------

/// Vertices at pixel centres: a strip of two triangles and a triangle wound the other way; then the
/// ends of a line through the centres of its row.
const DOTS: [[f32; 2]; 9] = [
    [3.5, 3.5],
    [13.5, 3.5],
    [3.5, 13.5],
    [13.5, 13.5],
    [18.5, 3.5],
    [18.5, 13.5],
    [28.5, 3.5],
    [4.0625, 8.5],
    [12.0625, 8.5],
];

/// The fill mode of raw value 2.
const POINTS: RenderStep = RenderStep::FillMode(TriangleFillMode::Points);

/// [`Placed::of`] with [`DOTS`]' vertices.
fn dots(b: &mut Bench<'_>, vertex: &str) -> Result<Placed, Abort> {
    let placed = Placed::of(b, vertex, false)?;
    let points = b.floats(DOTS.as_flattened())?;
    Ok(Placed { points, ..placed })
}

/// Emit which pixels of `target` hold a fragment, by one more than the ID of the vertex its flat
/// inputs are read from.
fn shows_drawn(b: &mut Bench<'_>, name: &str, target: Handle) -> Result<(), Abort> {
    let texels = b.texels(target, SIDES, Element::U32, 4)?;
    let drawn = (texels.chunks(16))
        .map(|texel| texel[12] * (texel[4] + 1))
        .collect();
    b.shows(name, drawn, Element::U8, SIDES[0]);
    Ok(())
}

fn fill_points(b: &mut Bench<'_>) {
    use PrimitiveType::{Line, Point, Triangle, TriangleStrip};
    for (name, vertex, draws) in [
        ("triangles", "pi_place", vec![from(Triangle, 0, 6, 1)]),
        ("strip", "pi_place", vec![from(TriangleStrip, 0, 4, 1)]),
        ("instances", "pi_place", vec![from(Triangle, 0, 6, 2)]),
        ("line", "pi_place", vec![from(Line, 7, 2, 1)]),
        ("points", "pi_points", vec![from(Point, 0, 7, 1)]),
    ] {
        b.row(name, |b| {
            let placed = dots(b, vertex)?;
            for (mode, set) in [("first", FIRST), ("last", LAST)] {
                let mut steps = vec![POINTS, set];
                steps.extend(draws.iter().cloned());
                let target = placed.drawn(b, steps)?;
                shows_drawn(b, mode, target)?;
            }
            Ok(())
        });
    }
    b.row("indexed", |b| {
        let placed = dots(b, "pi_place")?;
        let indices = b.words(&[2, 0, 3, 6, 5, 4])?;
        let list = RenderStep::DrawIndexed {
            primitive: Triangle,
            count: 6,
            index_type: IndexType::UInt32,
            indices,
            offset: 0,
            instances: 1,
            base_vertex: 0,
            base_instance: 0,
        };
        let target = placed.drawn(b, vec![POINTS, list])?;
        shows_drawn(b, "drawn", target)
    });
    // Fill ends the mode, and so does the encoder: read at the vertices and inside the filled
    // triangle, whose own edges run through centres.
    let read = [[3, 3], [13, 3], [3, 13], [5, 5], [20, 5], [21, 6]];
    b.row("then-filled", |b| {
        let placed = dots(b, "pi_place")?;
        let steps = vec![
            POINTS,
            from(Triangle, 0, 3, 1),
            RenderStep::FillMode(TriangleFillMode::Fill),
            from(Triangle, 4, 3, 1),
        ];
        let target = placed.drawn(b, steps)?;
        shows_ids(b, "drawn", target, &read)
    });
    b.row("a-new-encoder", |b| {
        let placed = dots(b, "pi_place")?;
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIDES))?;
        let mut first = placed.bound().to_vec();
        first.extend([POINTS, from(Triangle, 0, 3, 1)]);
        let mut next = placed.bound().to_vec();
        next.push(from(Triangle, 4, 3, 1));
        b.render(&[
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(first),
            ),
            RenderWork::Pass(RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(next)),
        ])?;
        shows_ids(b, "drawn", target, &read)
    });
    // A vertex function that writes a point size, whose points are that wide and whose triangles'
    // are not.
    for (name, primitive, wide) in [
        ("sized-triangle", Triangle, 5.0),
        ("sized-points", Point, 5.0),
        ("unsized-triangle", Triangle, 0.0),
    ] {
        b.row(name, |b| {
            let format = PixelFormat::R8Unorm;
            let colors = [Some(ColorState::new(format))];
            let spec = RenderPipelineSpec::new("psp_point", "psp_white", &colors);
            let pipeline = b.pipeline("primitive_sizes_and_positions", &spec)?;
            let clip: Vec<f32> = (DOTS[..3].iter())
                .flat_map(|[x, y]| [x / 16.0 - 1.0, 1.0 - y / 16.0, 0.5, 1.0])
                .collect();
            let clip = b.floats(&clip)?;
            let size = b.floats(&[wide])?;
            let target = b.target(&TargetSpec::plain(format, SIDES))?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(clip, 0),
                    RenderStep::vertex_buffer(size, 1),
                    POINTS,
                    from(primitive, 0, 3, 1),
                ]),
            )])?;
            b.shows_texels("drawn", target, SIDES, Element::U8, 1)
        });
    }
    // Tile `x` of the target draws under its own winding and cull mode: a front face the code 255,
    // a back face 51.
    b.row("faces", |b| {
        const TILE: u32 = 16;
        let format = PixelFormat::R8Unorm;
        let size = [6 * TILE, TILE];
        let of = b.library("a2_front_facing")?;
        let colors = [Some(ColorState::new(format))];
        let fragment = StageFunction::of(of, "a2_front_facing");
        let spec =
            RenderPipelineSpec::of(StageFunction::named("pi_place"), Some(fragment), &colors);
        let pipeline = b.pipeline(LINES, &spec)?;
        let points = b.floats(DOTS.as_flattened())?;
        let frame = b.floats(&[TILE as f32, TILE as f32, 0.0, 0.0])?;
        let faces = b.floats(&[1.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 1.0])?;
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(points, 0),
            RenderStep::vertex_buffer(frame, 1),
            RenderStep::fragment_buffer(faces, 0),
            POINTS,
        ];
        let mut at = 0.0;
        for winding in [Winding::Clockwise, Winding::CounterClockwise] {
            for cull in [CullMode::None, CullMode::Front, CullMode::Back] {
                let tile = f64::from(TILE);
                steps.extend([
                    RenderStep::Viewport(ViewportRect::new([at, 0.0], [tile, tile])),
                    RenderStep::FrontFacing(winding),
                    RenderStep::Cull(cull),
                    from(Triangle, 0, 3, 1),
                ]);
                at += tile;
            }
        }
        let target = b.target(&TargetSpec::plain(format, size))?;
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
        )])?;
        b.shows_texels("front", target, size, Element::U8, 1)
    });
    b.row("triangles-of-a-mesh-function", |b| {
        let functions = MeshFunctions {
            object: None,
            mesh: "provoking_triangles",
            fragment: "provoking_fragment",
            attachments: 1,
            depth: false,
            constants: None,
        };
        let pipeline = b.mesh_pipeline("mesh_provoking", &functions)?;
        // Each corner, a pixel's edge across in the function's own viewport, at a centre.
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::Viewport(ViewportRect::new([0.5, 0.0], [32.0, 8.0])),
            POINTS,
            RenderStep::DrawMeshThreadgroups {
                groups: [1; 3],
                mesh: [12, 1, 1],
            },
        ];
        let target = cleared_and_drawn(b, steps)?;
        let texels = b.texels(target, SIDES, Element::U32, 4)?;
        let drawn = (texels.chunks(16))
            .map(|texel| texel[12] * (texel[0] + 1))
            .collect();
        b.shows("drawn", drawn, Element::U8, SIDES[0]);
        Ok(())
    });
}

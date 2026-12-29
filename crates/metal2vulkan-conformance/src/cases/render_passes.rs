//! `render-pass-*`: what a render pass keeps, resolves and draws at the edges of its descriptor.
//!
//! - `render-pass-memoryless`: the samples of memoryless colour, depth and stencil attachments, which
//!   live no longer than their pass, resolved by it; a memoryless depth buffer a pass tests; and a
//!   pass that draws nothing.
//! - `render-pass-memoryless-errors`: a command buffer that reads, copies or resolves into a
//!   memoryless texture ends with `MTLCommandBufferErrorInvalidResource`, and the next completes.
//! - `render-pass-without-attachments`: the fragments of a pass of `renderTargetWidth` and
//!   `renderTargetHeight` alone, at each `defaultRasterSampleCount`.
//! - `render-pass-unrasterized-state`: a state with rasterization disabled drawn in a pass of other
//!   formats and samples.
//! - `render-pass-viewport-depths`: a viewport's depth range past `[0, 1]`: the fragment's
//!   `position.z` is not clamped, the depth stored is.
//! - `render-pass-viewport-choice`: the viewport and the scissor `[[viewport_array_index]]` names.
//! - `unlike-viewports-by-index`: the depth range and the direction of the viewport
//!   `[[viewport_array_index]]` names, of four that each have their own: past `[0, 1]`, turned over,
//!   mirrored and wider than any target.
//! - `render-pass-target-reads`: what a fragment function reads of the attachment it draws into, for
//!   an `A8Unorm` one and one over a buffer's bytes.
//! - `render-pass-target-words`: the codes a draw stores in the packed 16-bit formats, one-channel
//!   sRGB and the shared exponent.
//! - `render-pass-target-blends`: a `BGR10_XR_sRGB` target under blends that take the source's color
//!   or the destination's as a factor.
//! - `render-pass-packed-ten-bits`: render pipeline states of `R10Unorm_PACKED` and
//!   `RG10Unorm_PACKED` targets. States alone: a pass into one over a buffer hangs Metal's GPU, so
//!   no case may encode one.
//!
//! The rules are the probes' (`memoryless_*.m`, `no_attachment_passes.m`, `unrasterized_draw_in_any_pass.m`,
//! `viewport_depth_past_unit.m`). Every resolve here averages equal values or quarters a half-float
//! holds, and every color is a code or a value its format holds, so no answer rests on a device's
//! rounding. Nothing here can fault a GPU: small targets, no loop, every fetch inside its buffer.

use crate::case::{Abort, Case, Handle};
use crate::render::{
    Blend, ColorState, Dispatch, OverBuffer, PassColor, PassDepth, PassStencil, Plane, ReadAt,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction, TargetSpec,
    ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::{MultisampleDepthResolveFilter, MultisampleStencilResolveFilter, StoreAction};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, CompareFunction, CullMode, DepthClipMode, PixelFormat, PrimitiveType,
    StencilOperation,
};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    use crate::degradation::Degradation;
    vec![
        Box::new(Scene::new("render-pass-memoryless", memoryless)),
        Box::new(Scene::new(
            "render-pass-memoryless-errors",
            memoryless_errors,
        )),
        Box::new(
            Scene::new("render-pass-without-attachments", attachmentless).announcing(&[
                Degradation::ClippedCoverageSplit,
                Degradation::DeviceFragmentRuns,
            ]),
        ),
        Box::new(Scene::new("render-pass-unrasterized-state", unrasterized)),
        Box::new(Scene::new("render-pass-viewport-depths", viewport_depths)),
        Box::new(Scene::new("render-pass-viewport-choice", viewport_choice)),
        // Row: Multiple viewports, from Apple5
        Box::new(Scene::new("unlike-viewports-by-index", unlike_viewports)),
        Box::new(
            Scene::new("render-pass-target-reads", target_reads).announcing(&[
                Degradation::UnorderedFetchWithinDraw,
                Degradation::UndefinedFetchInHelpers,
            ]),
        ),
        Box::new(
            Scene::new("render-pass-target-words", target_words)
                .announcing(&[Degradation::SharedExponentKept]),
        ),
        Box::new(
            Scene::new("render-pass-target-blends", target_blends).announcing(&[
                Degradation::ExtendedRangeBlend,
                Degradation::ExtendedRangeFetch,
                Degradation::UnorderedFetchWithinDraw,
            ]),
        ),
        Box::new(Scene::new("render-pass-packed-ten-bits", packed_ten_bits)),
    ]
}

/// The multisampled attachments' samples.
const SAMPLES: u32 = 4;

/// The fixture of a fullscreen triangle at a stated depth and a fill of a stated sample mask.
const RESOLVES: &str = "rt6_resolves";

/// A pass of one fullscreen draw or more: each draw's depth, sample mask and stencil reference.
struct Masked {
    pipeline: Handle,
    state: Handle,
    depths: Handle,
    masks: Handle,
}

/// The binding offset between two draws' values, in bytes.
const STRIDE: usize = 256;

/// `values`, one each [`STRIDE`] bytes.
fn strided(values: &[u32]) -> Vec<u32> {
    let mut words = vec![0; values.len() * STRIDE / 4];
    for (at, value) in values.iter().enumerate() {
        words[at * STRIDE / 4] = *value;
    }
    words
}

/// What a masked draw attaches beside its color.
#[derive(Clone, Copy)]
struct Attached {
    depth: Option<PixelFormat>,
    stencil: Option<PixelFormat>,
    /// The depth and stencil state of the draws.
    compare: CompareFunction,
}

const COLOR_ALONE: Attached = Attached {
    depth: None,
    stencil: None,
    compare: CompareFunction::Always,
};

impl Masked {
    /// White drawn at each of `draws`' depths under its sample mask, into a color of `format`.
    fn new(
        b: &mut Bench<'_>,
        format: PixelFormat,
        samples: u32,
        attached: Attached,
        draws: &[(f32, u32)],
    ) -> Result<Self, Abort> {
        let colors = [Some(ColorState::new(format))];
        let spec = RenderPipelineSpec::new("rt6_resolve_full", "rt6_resolve_masked", &colors)
            .multisampled(samples)
            .depth_stencil(attached.depth, attached.stencil);
        let mut state = DepthStencilDescriptor::default();
        state.depth_compare_function = attached.compare;
        state.depth_write_enabled = attached.depth.is_some();
        if attached.stencil.is_some() {
            state.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Replace;
            state.back_face_stencil.depth_stencil_pass_operation = StencilOperation::Replace;
        }
        let depths: Vec<u32> = draws.iter().map(|(z, _)| z.to_bits()).collect();
        let masks: Vec<u32> = draws.iter().map(|(_, mask)| *mask).collect();
        Ok(Self {
            pipeline: b.pipeline(RESOLVES, &spec)?,
            state: b.depth_state(&state)?,
            depths: b.words(&strided(&depths))?,
            masks: b.words(&strided(&masks))?,
        })
    }

    /// The steps of the draws `which`, each under its stencil reference.
    fn draws(&self, which: &[(usize, u32)]) -> Vec<RenderStep> {
        let mut steps = vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::DepthStencilState(self.state),
        ];
        for (at, reference) in which {
            let offset = (at * STRIDE) as u64;
            steps.extend([
                RenderStep::VertexBuffer {
                    buffer: self.depths,
                    offset,
                    index: 0,
                },
                RenderStep::FragmentBuffer {
                    buffer: self.masks,
                    offset,
                    index: 0,
                },
                RenderStep::StencilReference(*reference),
                RenderStep::triangle(),
            ]);
        }
        steps
    }
}

// ---- Memoryless attachments ----------------------------------------------------------------------

/// The memoryless attachments' side.
const SMALL: [u32; 2] = [4, 4];

/// A half-float holds a quarter of each of its samples' sum.
const HALVES: PixelFormat = PixelFormat::RGBA16Float;

fn memoryless(b: &mut Bench<'_>) {
    let samples = |format| {
        TargetSpec::plain(format, SMALL)
            .multisampled(SAMPLES)
            .memoryless()
    };
    let resolves = |b: &mut Bench<'_>, format| b.target(&TargetSpec::plain(format, SMALL));
    let resolved = |texture, resolve, clear: f64| {
        PassColor::cleared(texture, [clear; 4])
            .resolving(resolve)
            .stored(StoreAction::MultisampleResolve)
    };
    b.row("color", |b| {
        let held = Masked::new(b, HALVES, SAMPLES, COLOR_ALONE, &[(0.5, 0b0111)])?;
        let color = b.target(&samples(HALVES))?;
        let resolve = resolves(b, HALVES)?;
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![resolved(color, resolve, 0.0)])
                .drawing(held.draws(&[(0, 0)])),
        )])?;
        b.shows_texels("resolved", resolve, SMALL, Element::F16, 4)
    });
    // A clear and a resolve with no draw between them, then the same texture in a second pass.
    b.row("cleared-twice", |b| {
        let color = b.target(&samples(HALVES))?;
        let first = resolves(b, HALVES)?;
        let second = resolves(b, HALVES)?;
        b.render(&[
            RenderWork::Pass(RenderPass::clearing(vec![resolved(color, first, 0.25)])),
            RenderWork::Pass(RenderPass::clearing(vec![resolved(color, second, 0.75)])),
        ])?;
        b.shows_texels("first", first, SMALL, Element::F16, 4)?;
        b.shows_texels("second", second, SMALL, Element::F16, 4)
    });
    b.row("two-colors", |b| {
        let colors = [Some(ColorState::new(HALVES)), Some(ColorState::new(HALVES))];
        // The fill returns color 0 alone, so color 1 keeps its clear.
        let spec = RenderPipelineSpec::new("rt6_resolve_full", "rt6_resolve_masked", &colors)
            .multisampled(SAMPLES);
        let pipeline = b.pipeline(RESOLVES, &spec)?;
        let z = b.floats(&[0.5])?;
        let mask = b.words(&[0b0001])?;
        let textures = [b.target(&samples(HALVES))?, b.target(&samples(HALVES))?];
        let into = [resolves(b, HALVES)?, resolves(b, HALVES)?];
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![
                resolved(textures[0], into[0], 0.0),
                resolved(textures[1], into[1], 0.5),
            ])
            .drawing(vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(z, 0),
                RenderStep::fragment_buffer(mask, 0),
                RenderStep::triangle(),
            ]),
        )])?;
        b.shows_texels("color-0", into[0], SMALL, Element::F16, 4)?;
        b.shows_texels("color-1", into[1], SMALL, Element::F16, 4)
    });
    // Sample 0 of each pixel keeps the clear's depth, or takes the first draw's.
    let depth = PixelFormat::Depth32Float;
    for (name, first) in [("depth-cleared", 0b0110), ("depth-drawn", 0b0011)] {
        b.row(name, |b| {
            let attached = Attached {
                depth: Some(depth),
                ..COLOR_ALONE
            };
            let draws = [(0.25, first), (0.5, 0b1000)];
            let held = Masked::new(b, HALVES, SAMPLES, attached, &draws)?;
            let color = b.target(&samples(HALVES))?;
            let resolve = resolves(b, HALVES)?;
            let depths = b.target(&samples(depth))?;
            let depth_resolve = resolves(b, depth)?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![resolved(color, resolve, 0.0)])
                    .with_depth(
                        PassDepth::cleared(depths, 0.75)
                            .resolving(depth_resolve, MultisampleDepthResolveFilter::Sample0)
                            .stored(StoreAction::MultisampleResolve),
                    )
                    .drawing(held.draws(&[(0, 0), (1, 0)])),
            )])?;
            b.shows_texels("color", resolve, SMALL, Element::F16, 4)?;
            b.shows_texels("depth", depth_resolve, SMALL, Element::F32, 1)
        });
    }
    // Both planes of a combined format: sample 0 holds the clear's stencil 7, or 21 where the
    // first draw covers it.
    let combined = PixelFormat::Depth32FloatStencil8;
    for (name, first) in [("stencil-cleared", 0b0110), ("stencil-drawn", 0b0011)] {
        b.row(name, |b| {
            let attached = Attached {
                depth: Some(combined),
                stencil: Some(combined),
                ..COLOR_ALONE
            };
            let draws = [(0.25, first), (0.5, 0b1000)];
            let held = Masked::new(b, HALVES, SAMPLES, attached, &draws)?;
            let color = b.target(&samples(HALVES))?;
            let resolve = resolves(b, HALVES)?;
            let planes = b.target(&samples(combined))?;
            let into = resolves(b, combined)?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![resolved(color, resolve, 0.0)])
                    .with_depth(
                        PassDepth::cleared(planes, 0.75)
                            .resolving(into, MultisampleDepthResolveFilter::Sample0)
                            .stored(StoreAction::MultisampleResolve),
                    )
                    .with_stencil(
                        PassStencil::cleared(planes, 7)
                            .resolving(into, MultisampleStencilResolveFilter::Sample0)
                            .stored(StoreAction::MultisampleResolve),
                    )
                    .drawing(held.draws(&[(0, 21), (1, 9)])),
            )])?;
            let (whole, base) = (Element::F32, ReadAt::BASE);
            let depths = b.texels_at(into, (base, Plane::Depth), SMALL, whole, 1)?;
            b.shows("depth", depths, whole, SMALL[0]);
            let stencils = b.texels_at(into, (base, Plane::Stencil), SMALL, Element::U8, 1)?;
            b.shows("stencil", stencils, Element::U8, SMALL[0]);
            Ok(())
        });
    }
    // A memoryless depth buffer of one sample, which two draws are tested against.
    b.row("depth-tested", |b| {
        let format = PixelFormat::RGBA16Float;
        let attached = Attached {
            depth: Some(depth),
            compare: CompareFunction::Less,
            ..COLOR_ALONE
        };
        let held = Masked::new(b, format, 1, attached, &[(0.5, 1), (0.6, 1), (0.25, 1)])?;
        let color = resolves(b, format)?;
        let depths = b.target(&TargetSpec::plain(depth, SMALL).memoryless())?;
        let [first, second, third] = [0, 1, 2].map(|at| held.draws(&[(at, 0)]));
        // The first draw covers columns 0 and 1, the second fails there and draws columns 2 and 3
        // under a mask of green's own state, which the color's sum tells.
        let mut steps = vec![RenderStep::Scissor(ScissorBox::new(0, 0, 2, 4))];
        steps.extend(first);
        steps.push(RenderStep::Scissor(ScissorBox::new(0, 0, 4, 4)));
        steps.extend(second);
        steps.push(RenderStep::Scissor(ScissorBox::new(0, 0, 4, 1)));
        steps.extend(third);
        let counts = b.zeroed(8)?;
        let mut counted = vec![RenderStep::VisibilityResultMode {
            mode: crate::values::VisibilityResultMode::Counting,
            offset: 0,
        }];
        counted.extend(steps);
        b.render(&[RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(color, [0.0; 4])])
                .with_depth(PassDepth::cleared(depths, 1.0).stored(StoreAction::DontCare))
                .counting_into(counts)
                .drawing(counted),
        )])?;
        b.shows_texels("color", color, SMALL, Element::F16, 4)?;
        let counted = b.read(counts, 8)?;
        b.shows("passed", counted, Element::U64, 1);
        Ok(())
    });
}

/// Emit how the command buffer of `work` ended: its status, and whether its error is
/// `MTLCommandBufferErrorInvalidResource`, which Metal answers as its code and the runtime by name.
fn ended(b: &mut Bench<'_>, name: &str, work: &[RenderWork]) -> Result<(), Abort> {
    let (status, error) = b.ending(work)?;
    b.shows_value(name, status);
    let invalid = ["code 9", "InvalidResource"].map(Value::unit_variant);
    let named = error.is_some_and(|error| invalid.contains(&error));
    b.shows_value(&format!("{name}-invalid-resource"), Value::Bool(named));
    Ok(())
}

fn memoryless_errors(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [8, 8];
    let format = PixelFormat::RGBA8Unorm;
    let copy = |texture, into| RenderWork::ReadTexture {
        texture,
        into,
        offset: 0,
        row_pitch: 32,
        size: SIZE,
        plane: Plane::Whole,
        at: ReadAt::BASE,
    };
    for name in ["copied-from", "read-by-a-kernel", "resolved-into"] {
        b.row(name, |b| {
            let memoryless = b.target(&TargetSpec::read(format, SIZE).memoryless())?;
            let private = b.target(&TargetSpec::read(format, SIZE))?;
            let samples = b.target(&TargetSpec::plain(format, SIZE).multisampled(SAMPLES))?;
            let into = b.zeroed(1024)?;
            let spare = b.zeroed(16)?;
            let kernel = b.kernel("wm_samples", "wm_read")?;
            let of = |texture| match name {
                "copied-from" => copy(texture, into),
                "read-by-a-kernel" => RenderWork::Dispatch(Dispatch {
                    pipeline: kernel,
                    buffers: vec![(spare, 0), (into, 0)],
                    textures: vec![texture],
                    grid: [SIZE[0], SIZE[1], 1],
                    threads: [1, 1, 1],
                }),
                _ => RenderWork::Pass(RenderPass::clearing(vec![PassColor::cleared(
                    samples, [1.0; 4],
                )
                .resolving(texture)])),
            };
            ended(b, "of-memoryless", &[of(memoryless)])?;
            // The queue goes on: the same of a private texture.
            let clear = RenderPass::clearing(vec![PassColor::cleared(private, [1.0; 4])]);
            ended(
                b,
                "of-private",
                &[RenderWork::Pass(clear), of(private), copy(private, into)],
            )
        });
    }
}

// ---- Passes and states without attachments -------------------------------------------------------

fn attachmentless(b: &mut Bench<'_>) {
    const FIXTURE: &str = "rt6_attachmentless";
    for (function, entry) in [
        ("samples", "rt6_mark_sample"),
        ("coverage", "rt6_mark_coverage"),
    ] {
        for samples in [1, 4] {
            b.row(&format!("{function}-of-{samples}"), |b| {
                let spec = RenderPipelineSpec::new("rt6_cover", entry, &[]).multisampled(samples);
                let pipeline = b.pipeline(FIXTURE, &spec)?;
                let words = b.zeroed(32)?;
                b.render(&[RenderWork::Pass(
                    RenderPass::sized([2, 2]).sampled(samples).drawing(vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::fragment_buffer(words, 0),
                        RenderStep::triangle(),
                    ]),
                )])?;
                // Each pixel's samples. How many invocations marked them, the next word, is the
                // device's own.
                let words = b.read(words, 16)?;
                b.shows("marked", words, Element::U32, 2);
                Ok(())
            });
        }
    }
}

fn unrasterized(b: &mut Bench<'_>) {
    /// A `vertex void` function that marks its vertex ID in buffer 2.
    const VOID: &str = "mesh_commands";
    let depth = PixelFormat::Depth32Float;
    for (name, format, samples) in [
        ("one-sample", PixelFormat::RGBA8Unorm, 1),
        ("four-samples", PixelFormat::RGBA16Float, SAMPLES),
    ] {
        b.row(name, |b| {
            // The state names no format and one sample.
            let mut spec = RenderPipelineSpec::of(StageFunction::named("vtx"), None, &[]);
            spec.rasterization = false;
            let unrasterized = b.pipeline(VOID, &spec)?;
            let attached = Attached {
                depth: Some(depth),
                compare: CompareFunction::Less,
                ..COLOR_ALONE
            };
            let held = Masked::new(b, format, samples, attached, &[(0.5, 0b1111)])?;
            let marks = b.zeroed(16)?;
            let color = b.target(&TargetSpec::plain(format, SMALL).multisampled(samples))?;
            let resolve = b.target(&TargetSpec::plain(format, SMALL))?;
            let depths = b.target(&TargetSpec::plain(depth, SMALL).multisampled(samples))?;
            let mut steps = vec![
                RenderStep::Pipeline(unrasterized),
                RenderStep::vertex_buffer(marks, 2),
                RenderStep::triangle(),
            ];
            steps.extend(held.draws(&[(0, 0)]));
            steps.extend([
                RenderStep::Pipeline(unrasterized),
                RenderStep::Draw {
                    primitive: PrimitiveType::Triangle,
                    first: 1,
                    count: 3,
                    instances: 1,
                },
            ]);
            let (attachment, shown) = match samples {
                1 => (PassColor::cleared(color, [0.0; 4]), color),
                _ => (
                    PassColor::cleared(color, [0.0; 4]).resolving(resolve),
                    resolve,
                ),
            };
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![attachment])
                    .with_depth(PassDepth::cleared(depths, 1.0))
                    .drawing(steps),
            )])?;
            let marked = b.read(marks, 16)?;
            b.shows("marked", marked, Element::U32, 4);
            let element = if samples == 1 {
                Element::U8
            } else {
                Element::F16
            };
            b.shows_texels("color", shown, SMALL, element, 4)
        });
    }
}

// ---- Viewports -----------------------------------------------------------------------------------

fn viewport_depths(b: &mut Bench<'_>) {
    const FIXTURE: &str = "depth_past_range";
    let (color, depth) = (PixelFormat::R32Float, PixelFormat::Depth32Float);
    // Column `x` draws clip-space depth `x / 4`, 0 to 1; each range's ends and quarters are exact.
    const COLUMNS: u32 = 5;
    for (name, range) in [
        ("below-zero", [-1.0, 1.0]),
        ("above-one", [0.0, 2.0]),
        ("reversed", [1.0, -1.0]),
        ("wholly-past", [2.0, 3.0]),
    ] {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(color))];
            let spec = RenderPipelineSpec::new("dpr_cover", "dpr_position", &colors)
                .depth_stencil(Some(depth), None);
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let mut state = DepthStencilDescriptor::default();
            state.depth_write_enabled = true;
            let state = b.depth_state(&state)?;
            let quarters: Vec<u32> = (0..COLUMNS).map(|x| (x as f32 / 4.0).to_bits()).collect();
            let zs = b.words(&strided(&quarters))?;
            let size = [COLUMNS, 1];
            let colors = b.target(&TargetSpec::plain(color, size))?;
            let depths = b.target(&TargetSpec::plain(depth, size))?;
            let mut viewport = ViewportRect::new([0.0; 2], [f64::from(COLUMNS), 1.0]);
            viewport.depth = range;
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::DepthStencilState(state),
                RenderStep::Viewport(viewport),
            ];
            for x in 0..COLUMNS {
                steps.extend([
                    RenderStep::VertexBuffer {
                        buffer: zs,
                        offset: u64::from(x) * STRIDE as u64,
                        index: 0,
                    },
                    RenderStep::Scissor(ScissorBox::new(u64::from(x), 0, 1, 1)),
                    RenderStep::triangle(),
                ]);
            }
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(colors, [9.0; 4])])
                    .with_depth(PassDepth::cleared(depths, 0.375))
                    .drawing(steps),
            )])?;
            b.shows_texels("position-z", colors, size, Element::F32, 1)?;
            b.shows_texels("stored", depths, size, Element::F32, 1)
        });
    }
}

fn viewport_choice(b: &mut Bench<'_>) {
    const FIXTURE: &str = "rt6_viewports";
    const SIZE: [u32; 2] = [16, 16];
    let (color, depth) = (PixelFormat::RGBA8Unorm, PixelFormat::Depth32Float);
    // Instance `n` draws through viewport `n`, a quarter of the target each, whose depth range and
    // scissor are its own; the fragment function writes the index it reads in red.
    let mut viewports = Vec::new();
    for (at, origin) in [[0.0, 0.0], [8.0, 0.0], [0.0, 8.0], [8.0, 8.0]]
        .into_iter()
        .enumerate()
    {
        let mut viewport = ViewportRect::new(origin, [8.0, 8.0]);
        viewport.depth = [at as f64 / 8.0, at as f64 / 8.0 + 0.5];
        viewports.push(viewport);
    }
    let scissors = vec![
        ScissorBox::new(0, 0, 16, 16),
        ScissorBox::new(10, 2, 3, 4),
        ScissorBox::new(0, 0, 4, 12),
        ScissorBox::new(9, 9, 6, 6),
    ];
    for (name, scissors) in [
        ("viewports", vec![ScissorBox::new(0, 0, 16, 16); 4]),
        ("viewports-and-scissors", scissors),
    ] {
        let viewports = viewports.clone();
        b.row(name, |b| {
            let colors = [Some(ColorState::new(color))];
            let spec = RenderPipelineSpec::new("rt6_select", "rt6_viewport_read", &colors)
                .depth_stencil(Some(depth), None);
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let mut state = DepthStencilDescriptor::default();
            state.depth_write_enabled = true;
            let state = b.depth_state(&state)?;
            let z = b.floats(&[0.5, 0.0])?;
            let target = b.target(&TargetSpec::plain(color, SIZE))?;
            let depths = b.target(&TargetSpec::plain(depth, SIZE))?;
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                    .with_depth(PassDepth::cleared(depths, 1.0))
                    .drawing(vec![
                        RenderStep::Pipeline(pipeline),
                        RenderStep::DepthStencilState(state),
                        RenderStep::vertex_buffer(z, 0),
                        RenderStep::Viewports(viewports),
                        RenderStep::Scissors(scissors),
                        RenderStep::Draw {
                            primitive: PrimitiveType::Triangle,
                            first: 0,
                            count: 3,
                            instances: 4,
                        },
                    ]),
            )])?;
            b.shows_texels("color", target, SIZE, Element::U8, 4)?;
            b.shows_texels("depth", depths, SIZE, Element::F32, 1)
        });
    }
}

/// Instance `n` of a fullscreen triangle through viewport `n` of four, a quarter of the target each,
/// and one more instance past them, which Metal draws through the first. The fragment function
/// writes the index it reads in red.
///
/// Every depth is a multiple of an eighth, which a float holds. The triangle covers its viewport
/// whichever way it is mirrored: which side of it faces front is what tells, and the draws take
/// either side alone.
fn unlike_viewports(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [16, 16];
    const UNIT: [f64; 2] = [0.0, 1.0];
    /// Each viewport's depth range: within `[0, 1]`, past it, turned over past it, past both ends.
    const RANGES: [[f64; 2]; 4] = [UNIT, [-1.0, 1.0], [1.0, -1.0], [-0.5, 1.5]];
    const ORIGINS: [[f64; 2]; 4] = [[0.0, 0.0], [8.0, 0.0], [0.0, 8.0], [8.0, 8.0]];
    let plain = ORIGINS.map(|origin| ViewportRect::new(origin, [8.0, 8.0]));
    // As they are, mirrored across, mirrored down, and mirrored about a width past any target's.
    let mapped = [
        plain[0],
        ViewportRect::new([16.0, 0.0], [-8.0, 8.0]),
        ViewportRect::new([0.0, 16.0], [8.0, -8.0]),
        ViewportRect::new([20_000.0, 8.0], [-40_000.0, 8.0]),
    ];
    let through = |mut viewports: [ViewportRect; 4], ranges: [[f64; 2]; 4]| {
        for (viewport, range) in viewports.iter_mut().zip(ranges) {
            viewport.depth = range;
        }
        viewports.to_vec()
    };
    let (clip, clamp) = (DepthClipMode::Clip, DepthClipMode::Clamp);
    let none = CullMode::None;
    let ranged = through(plain, RANGES);
    let mirrored = through(mapped, [UNIT; 4]);
    let both = through(mapped, RANGES);
    for (name, viewports, z, clips, cull) in [
        ("depth-ranges", &ranged, 0.75, clip, none),
        ("depth-ranges-below-near", &ranged, -0.25, clip, none),
        ("depth-ranges-past-far", &ranged, 1.25, clip, none),
        (
            "depth-ranges-clamped-below-near",
            &ranged,
            -0.25,
            clamp,
            none,
        ),
        ("depth-ranges-clamped-past-far", &ranged, 1.25, clamp, none),
        (
            "directions-of-back-faces",
            &mirrored,
            0.75,
            clip,
            CullMode::Front,
        ),
        (
            "directions-of-front-faces",
            &mirrored,
            0.75,
            clip,
            CullMode::Back,
        ),
        ("both-of-back-faces", &both, 0.75, clip, CullMode::Front),
        ("both-of-front-faces", &both, 0.75, clip, CullMode::Back),
    ] {
        b.row(name, |b| {
            let (color, depth) = (PixelFormat::RGBA8Unorm, PixelFormat::Depth32Float);
            let colors = [Some(ColorState::new(color))];
            let spec = RenderPipelineSpec::new("rt6_select", "rt6_viewport_read", &colors)
                .depth_stencil(Some(depth), None);
            let pipeline = b.pipeline("rt6_viewports", &spec)?;
            let mut state = DepthStencilDescriptor::default();
            state.depth_write_enabled = true;
            let state = b.depth_state(&state)?;
            let z = b.floats(&[z, 0.0])?;
            let target = b.target(&TargetSpec::plain(color, SIZE))?;
            let depths = b.target(&TargetSpec::plain(depth, SIZE))?;
            let quarter = |[x, y]: [f64; 2]| ScissorBox::new(x as u64, y as u64, 8, 8);
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::DepthStencilState(state),
                RenderStep::vertex_buffer(z, 0),
                RenderStep::Viewports(viewports.clone()),
                RenderStep::Scissors(ORIGINS.map(quarter).to_vec()),
                RenderStep::Cull(cull),
            ];
            if clips == clamp {
                steps.push(RenderStep::DepthClip(clips));
            }
            steps.push(RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 5,
            });
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                    .with_depth(PassDepth::cleared(depths, 0.375))
                    .drawing(steps),
            )])?;
            b.shows_texels("color", target, SIZE, Element::U8, 4)?;
            b.shows_texels("depth", depths, SIZE, Element::F32, 1)
        });
    }
}

// ---- Reads of the attachment ---------------------------------------------------------------------

fn target_reads(b: &mut Bench<'_>) {
    const FIXTURE: &str = "a8r_targets";
    const SIZE: [u32; 2] = [8, 8];
    /// The rows of the target over a buffer, which every device's linear images take.
    const PITCH: usize = 256;
    let bytes = (SIZE[0] * SIZE[1] * 4) as usize;
    for (name, format) in [
        ("alpha", PixelFormat::A8Unorm),
        ("over-a-buffer", PixelFormat::RGBA8Unorm),
    ] {
        b.row(name, |b| {
            let colors = [Some(ColorState::new(format))];
            let fill = b.pipeline(
                FIXTURE,
                &RenderPipelineSpec::new("a8r_vertex", "a8r_fill", &colors),
            )?;
            let fetch = b.pipeline(
                FIXTURE,
                &RenderPipelineSpec::new("a8r_vertex", "a8r_fetch", &colors),
            )?;
            // A fill of (1, 0, 0, 1) over the left half of a clear to (0, 1, 0, 0), each read by the
            // second draw, which leaves (0, 0, 1, 1).
            let source = b.floats(&[1.0, 0.0, 0.0, 1.0])?;
            let last = b.floats(&[0.0, 0.0, 1.0, 1.0])?;
            let out = b.zeroed(bytes * 4)?;
            let memory = b.zeroed(PITCH * SIZE[1] as usize)?;
            let spec = TargetSpec::read(format, SIZE);
            let target = match name {
                "over-a-buffer" => b.target(&spec.over_buffer(OverBuffer::new(
                    memory,
                    0,
                    PITCH as u64,
                    u64::from(SIZE[0] * 4),
                )))?,
                _ => b.target(&spec)?,
            };
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0, 1.0, 0.0, 0.0])])
                    .drawing(vec![
                        RenderStep::Pipeline(fill),
                        RenderStep::fragment_buffer(source, 0),
                        RenderStep::Scissor(ScissorBox::new(0, 0, 4, 8)),
                        RenderStep::triangle(),
                        RenderStep::Pipeline(fetch),
                        RenderStep::fragment_buffer(last, 0),
                        RenderStep::fragment_buffer(out, 1),
                        RenderStep::Scissor(ScissorBox::new(0, 0, 8, 6)),
                        RenderStep::triangle(),
                    ]),
            )])?;
            let held = b.read(out, bytes * 4)?;
            b.shows("fetched", held, Element::F32, SIZE[0] * 4);
            let read = b.read_by((FIXTURE, "a8r_read"), target, SIZE, bytes * 4)?;
            b.shows("read", read, Element::F32, SIZE[0] * 4);
            if name == "over-a-buffer" {
                let stored = b.read(memory, PITCH * SIZE[1] as usize)?;
                b.shows("memory", stored, Element::U8, PITCH as u32);
            }
            Ok(())
        });
    }
}

// ---- Targets of packed words ---------------------------------------------------------------------

fn target_words(b: &mut Bench<'_>) {
    const FIXTURE: &str = "wm_samples";
    const SIZE: [u32; 2] = [4, 1];
    // Fractions of each channel's largest code: every code a format of 4, 5, 6 or 1 bits takes of
    // them is exact or far from a tie.
    let fields = |red: f32, green: f32, blue: f32| {
        [
            [red, 0.0, 0.0, 0.0],
            [0.0, green, 0.0, 1.0],
            [0.0, 0.0, blue, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    };
    for (name, format, element, colors) in [
        (
            "b5g6r5",
            PixelFormat::B5G6R5Unorm,
            Element::U16,
            fields(21.0 / 31.0, 42.0 / 63.0, 10.0 / 31.0),
        ),
        (
            "a1bgr5",
            PixelFormat::A1BGR5Unorm,
            Element::U16,
            fields(21.0 / 31.0, 19.0 / 31.0, 10.0 / 31.0),
        ),
        (
            "bgr5a1",
            PixelFormat::BGR5A1Unorm,
            Element::U16,
            fields(21.0 / 31.0, 19.0 / 31.0, 10.0 / 31.0),
        ),
        (
            "abgr4",
            PixelFormat::ABGR4Unorm,
            Element::U16,
            fields(5.0 / 15.0, 9.0 / 15.0, 12.0 / 15.0),
        ),
        (
            "rgb9e5",
            PixelFormat::RGB9E5Float,
            Element::U32,
            fields(0.75, 2.5, 100.0),
        ),
        (
            "r8-srgb",
            PixelFormat::R8UnormSRGB,
            Element::U8,
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.5, 0.0, 0.0, 1.0],
                [0.1, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
            ],
        ),
    ] {
        b.row(name, |b| {
            let attached = [Some(ColorState::new(format))];
            let spec = RenderPipelineSpec::new("wm_vertex", "wm_fill", &attached);
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let mut values = vec![0.0f32; 4 * STRIDE / 4];
            for (at, color) in colors.iter().enumerate() {
                values[at * STRIDE / 4..][..4].copy_from_slice(color);
            }
            let source = b.floats(&values)?;
            let target = b.target(&TargetSpec::plain(format, SIZE))?;
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            for at in 0..SIZE[0] {
                steps.extend([
                    RenderStep::FragmentBuffer {
                        buffer: source,
                        offset: u64::from(at) * STRIDE as u64,
                        index: 0,
                    },
                    RenderStep::Scissor(ScissorBox::new(u64::from(at), 0, 1, 1)),
                    RenderStep::triangle(),
                ]);
            }
            b.render(&[RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
            )])?;
            b.shows_texels("words", target, SIZE, element, 1)
        });
    }
}

// ---- Blends of an extended-range sRGB target -----------------------------------------------------

fn target_blends(b: &mut Bench<'_>) {
    use BlendFactor as F;
    const SIZE: [u32; 2] = [4, 1];
    // Every factor and every value it scales is 0 or 1, so each texel is the code of a value the
    // blend picked, whatever a device rounds.
    const SOURCES: [[f32; 4]; 4] = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 0.0],
    ];
    let format = PixelFormat::BGR10XRSRGB;
    for (name, source, destination) in [
        ("screen", F::One, F::OneMinusSourceColor),
        ("modulate", F::Zero, F::SourceColor),
        ("multiply", F::DestinationColor, F::Zero),
        (
            "exclusion",
            F::OneMinusDestinationColor,
            F::OneMinusSourceColor,
        ),
    ] {
        b.row(name, |b| {
            let blend = Blend::added(source, destination);
            let colors = [Some(ColorState::new(format).blended(blend))];
            let spec = RenderPipelineSpec::new("wm_vertex", "wm_fill", &colors);
            let pipeline = b.pipeline("wm_samples", &spec)?;
            let sources = b.floats(SOURCES.as_flattened())?;
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            for x in 0..SIZE[0] {
                steps.extend([
                    RenderStep::FragmentBuffer {
                        buffer: sources,
                        offset: u64::from(x) * 16,
                        index: 0,
                    },
                    RenderStep::Scissor(ScissorBox::new(u64::from(x), 0, 1, 1)),
                    RenderStep::triangle(),
                ]);
            }
            for (over, held) in [
                ("over-magenta", [1.0, 0.0, 1.0, 1.0]),
                ("over-cyan-without-alpha", [0.0, 1.0, 1.0, 0.0]),
            ] {
                let target = b.target(&TargetSpec::plain(format, SIZE))?;
                let clear = PassColor::cleared(target, held);
                b.render(&[RenderWork::Pass(
                    RenderPass::clearing(vec![clear]).drawing(steps.clone()),
                )])?;
                b.shows_texels(over, target, SIZE, Element::U32, 1)?;
            }
            Ok(())
        });
    }
}

// ---- The packed ten-bit formats ------------------------------------------------------------------

fn packed_ten_bits(b: &mut Bench<'_>) {
    for (name, format) in [
        ("r10-packed", PixelFormat::R10UnormPACKED),
        ("rg10-packed", PixelFormat::RG10UnormPACKED),
    ] {
        b.row(name, |b| {
            for (state, color) in [
                ("plain", ColorState::new(format)),
                (
                    "blended",
                    ColorState::new(format)
                        .blended(Blend::added(BlendFactor::One, BlendFactor::One)),
                ),
            ] {
                let colors = [Some(color)];
                let spec = RenderPipelineSpec::new("wm_vertex", "wm_fill", &colors);
                b.whether_made(state, "wm_samples", &spec)?;
            }
            Ok(())
        });
    }
}

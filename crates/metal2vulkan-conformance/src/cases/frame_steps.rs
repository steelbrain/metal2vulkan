//! What a frame does in steps: each reads or tests what the step before it left, within one command
//! buffer or across a few of a queue, and no step waits on the host.
//!
//! - `multisampled-picture-resolved-then-composited`: a pass of four samples resolves into a texture,
//!   the next draws that texture, and both again: over a private texture, a surface's, and with
//!   memoryless samples.
//! - `stencil-clip-nested-then-lifted`: a clip marked in the stencil, a second inside it, a draw under
//!   both, the second taken back, a draw under the first, and the first taken back: in one pass, and
//!   with the stencil stored and loaded between passes.
//! - `depth-laid-then-drawn-equal`: a pass that writes depth alone, a second that draws where its depth
//!   equals what lies there, and a third that adds colour in front of it.
//! - `shadow-map-drawn-and-compared-by-turns`: a depth texture a pass draws, the next compares, and the
//!   one behind that draws again, three times in one command buffer.
//! - `uniforms-in-a-ring`: a corner and a colour a draw, read from one buffer whose offset alone moves
//!   between the draws of three command buffers.
//! - `vertices-made-by-a-kernel`: a kernel's vertices, indices and indirect arguments, drawn by the next
//!   pass and then made again in the same buffers for the pass behind it.
//! - `levels-reduced-one-from-another`: each level of a texture made from the last by a kernel through
//!   views of one level each, drawn, and made again.
//! - `trails-fed-back-between-frames`: two targets by turns, each frame drawn over the last one's
//!   picture.
//!
//! Every colour is a code of its format, every depth and every sum is exact, and every edge lies
//! between pixels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word or a texel, or a rectangle, over textures of
//! 32 by 16 texels at most. An index, a count or a vertex left at its first value lies inside its
//! buffer. A pass of several samples is of its attachments' size.

use super::surface_composites::{
    picture, read, shows, surface, FIXTURE, FORMAT, LENGTH, SIZE, WHOLE,
};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, PassDepth, PassStencil, Plane, Queued, ReadAt,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction, TargetShape,
    TargetSpec, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::{LoadAction, StoreAction};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, ColorWriteMask, CompareFunction, IndexType, PixelFormat, PrimitiveType,
    StencilOperation, TextureSwizzleChannels, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("multisampled-picture-resolved-then-composited", resolved),
        Scene::new("stencil-clip-nested-then-lifted", nested_clip),
        Scene::new("depth-laid-then-drawn-equal", drawn_equal),
        Scene::new("shadow-map-drawn-and-compared-by-turns", shadow_map).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::RestrictedDepthRange,
        ]),
        Scene::new("uniforms-in-a-ring", ring),
        Scene::new("vertices-made-by-a-kernel", made_vertices),
        Scene::new("levels-reduced-one-from-another", reduced),
        Scene::new("trails-fed-back-between-frames", trails),
    ]
}

/// The corners of the whole target.
pub(super) const CORNERS: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

/// The source added to the destination.
pub(super) fn adding(state: ColorState) -> ColorState {
    state.blended(Blend::added(BlendFactor::One, BlendFactor::One))
}

/// A pipeline of `tob_rect` and `fragment` over one attachment.
pub(super) fn plain(b: &mut Bench<'_>, fragment: &str, state: ColorState) -> Result<Handle, Abort> {
    b.pipeline(
        FIXTURE,
        &RenderPipelineSpec::new("tob_rect", fragment, &[Some(state)]),
    )
}

/// The steps that fill `box_` with `color`.
pub(super) fn filled(
    b: &mut Bench<'_>,
    color: [f32; 4],
    box_: ScissorBox,
) -> Result<[RenderStep; 3], Abort> {
    Ok([
        RenderStep::fragment_buffer(b.floats(&color)?, 0),
        RenderStep::Scissor(box_),
        draw(PrimitiveType::Triangle, 6),
    ])
}

fn resolved(b: &mut Bench<'_>) {
    for (name, over_a_surface, memoryless) in [
        ("private", false, false),
        ("surface", true, false),
        ("memoryless-samples", false, true),
    ] {
        b.row(name, |b| {
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let into = match over_a_surface {
                true => surface(b, 1)?,
                false => b.target(&TargetSpec::read(FORMAT, SIZE))?,
            };
            let spec = TargetSpec::plain(FORMAT, SIZE).multisampled(4);
            let samples = b.target(&match memoryless {
                true => spec.memoryless(),
                false => spec,
            })?;
            let colors = [Some(ColorState::new(FORMAT))];
            let solid = b.pipeline(
                FIXTURE,
                &RenderPipelineSpec::new("tob_rect", "tob_solid", &colors).multisampled(4),
            )?;
            let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
            let corners = b.floats(&CORNERS)?;
            let mut work = Vec::new();
            for (turn, clear, color, inside, shown) in [
                (
                    0,
                    [0.0, 0.0, 1.0, 1.0],
                    [1.0, 0.0, 0.0, 1.0],
                    ScissorBox::new(3, 2, 15, 9),
                    ScissorBox::new(0, 0, 20, 10),
                ),
                (
                    1,
                    [0.0, 1.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0, 1.0],
                    ScissorBox::new(17, 5, 9, 11),
                    ScissorBox::new(13, 4, 19, 12),
                ),
            ] {
                let color_at = PassColor::cleared(samples, clear)
                    .resolving(into)
                    .stored(StoreAction::MultisampleResolve);
                let mut steps = vec![
                    RenderStep::Pipeline(solid),
                    RenderStep::vertex_buffer(corners, 0),
                ];
                steps.extend(filled(b, color, inside)?);
                work.push(RenderWork::Pass(
                    RenderPass::clearing(vec![color_at]).drawing(steps),
                ));
                let screen_at = match turn {
                    0 => PassColor::cleared(screen, [0.0; 4]),
                    _ => PassColor::loaded(screen),
                };
                work.push(RenderWork::Pass(
                    RenderPass::clearing(vec![screen_at]).drawing(vec![
                        RenderStep::Pipeline(reads),
                        RenderStep::vertex_buffer(corners, 0),
                        RenderStep::FragmentTexture {
                            texture: into,
                            index: 0,
                        },
                        RenderStep::Scissor(shown),
                        draw(PrimitiveType::Triangle, 6),
                    ]),
                ));
            }
            b.render(&work)?;
            b.shows_texels("screen", screen, SIZE, Element::U8, 4)?;
            b.shows_texels("resolved", into, SIZE, Element::U8, 4)
        });
    }
}

fn nested_clip(b: &mut Bench<'_>) {
    const OUTER: ScissorBox = ScissorBox::new(3, 1, 20, 13);
    const INNER: ScissorBox = ScissorBox::new(10, 4, 19, 8);
    for (format_name, format, with_depth) in [
        ("stencil8", PixelFormat::Stencil8, false),
        (
            "depth32float-stencil8",
            PixelFormat::Depth32FloatStencil8,
            true,
        ),
    ] {
        for (name, apart) in [("one-pass", false), ("kept-between-passes", true)] {
            b.row(&format!("{format_name}/{name}"), |b| {
                let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                let held = b.target(&TargetSpec::plain(format, SIZE))?;
                let corners = b.floats(&CORNERS)?;
                let depth = with_depth.then_some(format);
                let mut pipelines = Vec::new();
                for mask in [ColorWriteMask::NONE, ColorWriteMask::ALL] {
                    let colors = [Some(adding(ColorState::new(FORMAT)).masked(mask))];
                    let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
                        .depth_stencil(depth, Some(format));
                    pipelines.push(b.pipeline(FIXTURE, &spec)?);
                }
                let mut states = Vec::new();
                for operation in [
                    StencilOperation::IncrementClamp,
                    StencilOperation::DecrementClamp,
                    StencilOperation::Keep,
                ] {
                    let mut state = DepthStencilDescriptor::default();
                    for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                        face.stencil_compare_function = CompareFunction::Equal;
                        face.depth_stencil_pass_operation = operation;
                    }
                    states.push(b.depth_state(&state)?);
                }
                let (raise, lower, keep) = (states[0], states[1], states[2]);
                let (red, green, blue) = (
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                );
                // The mark of a clip or a draw: its state, the level it is under, its colour, its box.
                let steps = [
                    (raise, 0, None, OUTER),
                    (raise, 1, None, INNER),
                    (keep, 2, Some(red), WHOLE),
                    (lower, 2, None, INNER),
                    (keep, 1, Some(green), WHOLE),
                    (lower, 1, None, OUTER),
                    (keep, 0, Some(blue), ScissorBox::new(0, 6, 32, 4)),
                ];
                let mut passes = vec![Vec::new()];
                for (state, reference, color, box_) in steps {
                    if apart
                        && passes
                            .last()
                            .is_some_and(|steps: &Vec<_>| !steps.is_empty())
                    {
                        passes.push(Vec::new());
                    }
                    let mut encoded = vec![
                        RenderStep::Pipeline(pipelines[usize::from(color.is_some())]),
                        RenderStep::vertex_buffer(corners, 0),
                        RenderStep::DepthStencilState(state),
                        RenderStep::StencilReference(reference),
                    ];
                    encoded.extend(filled(b, color.unwrap_or([0.0; 4]), box_)?);
                    if let Some(steps) = passes.last_mut() {
                        steps.extend(encoded);
                    }
                }
                let mut work = Vec::new();
                for (at, steps) in passes.into_iter().enumerate() {
                    let mut stencil = PassStencil::cleared(held, 0);
                    let mut depth = PassDepth::cleared(held, 1.0);
                    let mut color = PassColor::cleared(screen, [0.0, 0.0, 0.0, 1.0]);
                    if at > 0 {
                        stencil.load = LoadAction::Load;
                        depth.load = LoadAction::Load;
                        color = PassColor::loaded(screen);
                    }
                    let mut pass = RenderPass::clearing(vec![color]).with_stencil(stencil);
                    if with_depth {
                        pass = pass.with_depth(depth);
                    }
                    work.push(RenderWork::Pass(pass.drawing(steps)));
                }
                b.render(&work)?;
                b.shows_texels("screen", screen, SIZE, Element::U8, 4)
            });
        }
    }
}

/// The viewport whose near plane, where every rectangle lies, is at `depth`.
pub(super) fn at_depth(depth: f64) -> RenderStep {
    let mut viewport = ViewportRect::new([0.0, 0.0], SIZE.map(f64::from));
    viewport.depth = [depth, 1.0];
    RenderStep::Viewport(viewport)
}

/// The depth state of `compare`, writing or not.
pub(super) fn depth_state(
    b: &mut Bench<'_>,
    compare: CompareFunction,
    writes: bool,
) -> Result<Handle, Abort> {
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = compare;
    state.depth_write_enabled = writes;
    b.depth_state(&state)
}

fn drawn_equal(b: &mut Bench<'_>) {
    // Overlapping, and neither from the front to the back nor the other way.
    const LAID: [(f64, ScissorBox, [f32; 4]); 3] = [
        (0.5, ScissorBox::new(2, 1, 17, 9), [1.0, 0.0, 0.0, 1.0]),
        (0.25, ScissorBox::new(9, 5, 8, 10), [0.0, 1.0, 0.0, 1.0]),
        (0.75, ScissorBox::new(5, 3, 24, 11), [0.0, 0.0, 1.0, 1.0]),
    ];
    for (name, format) in [
        ("depth32float", PixelFormat::Depth32Float),
        ("depth16unorm", PixelFormat::Depth16Unorm),
    ] {
        b.row(name, |b| {
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let depth = b.target(&TargetSpec::plain(format, SIZE))?;
            let corners = b.floats(&CORNERS)?;
            let spec = RenderPipelineSpec::of(StageFunction::named("tob_rect"), None, &[])
                .depth_stencil(Some(format), None);
            let alone = b.pipeline(FIXTURE, &spec)?;
            let mut coloring = Vec::new();
            for state in [ColorState::new(FORMAT), adding(ColorState::new(FORMAT))] {
                let colors = [Some(state)];
                let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
                    .depth_stencil(Some(format), None);
                coloring.push(b.pipeline(FIXTURE, &spec)?);
            }
            let less = depth_state(b, CompareFunction::Less, true)?;
            let equal = depth_state(b, CompareFunction::Equal, false)?;
            let before = depth_state(b, CompareFunction::Less, false)?;
            let start = |pipeline, state| {
                vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(corners, 0),
                    RenderStep::DepthStencilState(state),
                ]
            };
            let mut lay = start(alone, less);
            let mut fill = start(coloring[0], equal);
            for (z, box_, color) in LAID {
                lay.extend([
                    at_depth(z),
                    RenderStep::Scissor(box_),
                    draw(PrimitiveType::Triangle, 6),
                ]);
                fill.push(at_depth(z));
                fill.extend(filled(b, color, box_)?);
            }
            let mut add = start(coloring[1], before);
            add.push(at_depth(0.375));
            add.extend(filled(
                b,
                [0.0, 0.0, 1.0, 0.0],
                ScissorBox::new(0, 6, 32, 3),
            )?);
            let mut loaded = PassDepth::cleared(depth, 1.0);
            loaded.load = LoadAction::Load;
            b.render(&[
                RenderWork::Pass(
                    RenderPass::clearing(Vec::new())
                        .with_depth(PassDepth::cleared(depth, 1.0))
                        .drawing(lay),
                ),
                RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::cleared(screen, [0.0; 4])])
                        .with_depth(loaded)
                        .drawing(fill),
                ),
                RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::loaded(screen)])
                        .with_depth(loaded.stored(StoreAction::DontCare))
                        .drawing(add),
                ),
            ])?;
            b.shows_texels("screen", screen, SIZE, Element::U8, 4)
        });
    }
}

fn shadow_map(b: &mut Bench<'_>) {
    const COMPARES: &str = "pdc_compare_clamp";
    b.row("three-turns", |b| {
        let format = PixelFormat::Depth32Float;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let map = b.target(&TargetSpec::read(format, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let spec = RenderPipelineSpec::of(StageFunction::named("tob_rect"), None, &[])
            .depth_stencil(Some(format), None);
        let casts = b.pipeline(FIXTURE, &spec)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("pdc_vertex", "pdc_slot", &colors);
        let compares = b.pipeline(COMPARES, &spec)?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let mut spec = SamplerSpec::new();
        spec.compare_function = CompareFunction::LessEqual;
        let sampler = b.sampler(&spec)?;
        // Either side of each depth: the first channel compares below it and the second above.
        let references = b.floats(&[0.375, 0.625, 0.0, 0.0])?;
        let mut work = Vec::new();
        for (turn, casters) in [[0.75, 0.5], [0.25, 0.5], [0.75, 1.0]]
            .into_iter()
            .enumerate()
        {
            let mut steps = vec![
                RenderStep::Pipeline(casts),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::DepthStencilState(nearer),
            ];
            for depth in casters {
                steps.extend([at_depth(depth), draw(PrimitiveType::Triangle, 6)]);
            }
            work.push(RenderWork::Pass(
                RenderPass::clearing(Vec::new())
                    .with_depth(PassDepth::cleared(map, 1.0))
                    .drawing(steps),
            ));
            let color = match turn {
                0 => PassColor::cleared(screen, [0.0, 0.0, 1.0, 1.0]),
                _ => PassColor::loaded(screen),
            };
            work.push(RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(
                vec![
                    RenderStep::Pipeline(compares),
                    RenderStep::FragmentTexture {
                        texture: map,
                        index: 1,
                    },
                    RenderStep::FragmentSampler { sampler, index: 2 },
                    RenderStep::fragment_buffer(references, 0),
                    RenderStep::Scissor(ScissorBox::new(11 * turn as u64, 0, 10, 16)),
                    RenderStep::triangle(),
                ],
            )));
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)
    });
}

/// The corners, in Metal's coordinates, of the rectangle of `size` pixels at `at`, from the top.
pub(super) fn corners_of(at: [u32; 2], size: [u32; 2]) -> [f32; 4] {
    let across = |x: u32| x as f32 / (SIZE[0] / 2) as f32 - 1.0;
    let up = |y: u32| 1.0 - y as f32 / (SIZE[1] / 2) as f32;
    let [x, y] = at;
    let [width, height] = size;
    [across(x), up(y + height), across(x + width), up(y)]
}

fn ring(b: &mut Bench<'_>) {
    /// The bytes from one binding's place to the next, a multiple Metal asks of every Mac.
    const SLOT: usize = 256;
    const FRAMES: usize = 3;
    const DRAWS: usize = 4;
    b.row("three-command-buffers", |b| {
        let mut bytes = vec![0u8; SLOT * 2 * FRAMES * DRAWS];
        for (at, slots) in bytes.chunks_mut(2 * SLOT).enumerate() {
            let n = at as u32;
            let corners = corners_of([(n * 7) % 24, (n * 5) % 11], [8, 5]);
            let color = [n * 20, 255 - n * 9, n * 3, 255].map(|code| code as f32 / 255.0);
            let (first, second) = slots.split_at_mut(SLOT);
            for (into, floats) in [(first, corners), (second, color)] {
                for (into, value) in into.chunks_mut(4).zip(floats) {
                    into.copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        let buffer = b.buffer(&bytes)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let solid = plain(b, "tob_solid", ColorState::new(FORMAT))?;
        let mut queued = Vec::new();
        let mut frames = Vec::new();
        for frame in 0..FRAMES {
            let mut steps = vec![
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(buffer, 0),
                RenderStep::fragment_buffer(buffer, 0),
            ];
            for at in 0..DRAWS {
                let offset = ((frame * DRAWS + at) * 2 * SLOT) as u64;
                steps.extend([
                    RenderStep::VertexBufferOffset { offset, index: 0 },
                    RenderStep::FragmentBufferOffset {
                        offset: offset + SLOT as u64,
                        index: 0,
                    },
                    draw(PrimitiveType::Triangle, 6),
                ]);
            }
            let color = match frame {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let into = b.zeroed(LENGTH)?;
            queued.push(Queued {
                other: false,
                work: vec![
                    RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps)),
                    read(screen, into),
                ],
            });
            frames.push(into);
        }
        b.render_on_queues(&queued)?;
        for (at, frame) in frames.into_iter().enumerate() {
            shows(b, &format!("frame-{at}"), frame)?;
        }
        Ok::<(), Abort>(())
    });
}

/// The dispatch of `kernel` over `words` threads.
pub(super) fn over_words(kernel: Handle, buffers: Vec<(Handle, u64)>, words: u32) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline: kernel,
        buffers,
        textures: Vec::new(),
        grid: [words, 1, 1],
        threads: [4, 1, 1],
    })
}

fn made_vertices(b: &mut Bench<'_>) {
    const ORDERS: &str = "compute_orders";
    /// The words of twelve vertices of two floats, of a rectangle's indices and of an indexed
    /// indirect draw's arguments.
    const VERTICES: u32 = 24;
    const INDICES: u32 = 6;
    const ARGUMENTS: u32 = 5;
    b.row("two-rounds", |b| {
        let copies = b.kernel(ORDERS, "copy_words")?;
        let raises = b.kernel(ORDERS, "raise_words")?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_triangle", "tob_solid", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let vertices = b.zeroed(4 * VERTICES as usize)?;
        let indices = b.zeroed(4 * INDICES as usize)?;
        let arguments = b.zeroed(4 * ARGUMENTS as usize)?;
        let by = b.words(&[0])?;
        let counts = b.words(&[INDICES, 1, 0, 0, 0])?;
        let mut work = Vec::new();
        for (round, at, size, color) in [
            (0, [2, 1], [13, 7], [1.0, 0.0, 0.0, 1.0]),
            (1, [9, 5], [21, 10], [0.0, 1.0, 0.0, 1.0]),
        ] {
            let [left, bottom, right, top] = corners_of(at, size);
            let corners = [
                [left, bottom],
                [right, bottom],
                [left, top],
                [right, bottom],
                [right, top],
                [left, top],
            ];
            // The kernel raises each index by its place: to 0, 1 and on to 5 in the first round,
            // and to 0, 2 and on to 10 in the second, whose vertices lie there.
            let laid: Vec<f32> = match round {
                0 => corners.repeat(2).into_flattened(),
                _ => (corners.iter().flat_map(|corner| corner.repeat(2))).collect(),
            };
            let laid = b.floats(&laid)?;
            work.extend([
                over_words(copies, vec![(laid, 0), (vertices, 0)], VERTICES),
                over_words(raises, vec![(indices, 0), (by, 0)], INDICES),
                over_words(copies, vec![(counts, 0), (arguments, 0)], ARGUMENTS),
            ]);
            let color_at = match round {
                0 => PassColor::cleared(screen, [0.0, 0.0, 1.0, 1.0]),
                _ => PassColor::loaded(screen),
            };
            let color = b.floats(&color)?;
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![color_at]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::vertex_buffer(vertices, 0),
                    RenderStep::fragment_buffer(color, 0),
                    RenderStep::DrawIndexedIndirect {
                        primitive: PrimitiveType::Triangle,
                        index_type: IndexType::UInt32,
                        indices,
                        index_offset: 0,
                        arguments,
                        offset: 0,
                    },
                ]),
            ));
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)?;
        let bytes = b.read(indices, 4 * INDICES as usize)?;
        b.shows("indices", bytes, Element::U32, INDICES);
        Ok(())
    });
}

fn reduced(b: &mut Bench<'_>) {
    const REDUCES: &str = "air_2_1_front_end";
    const KEPT: PixelFormat = PixelFormat::RGBA16Float;
    const SIDE: [u32; 2] = [16, 16];
    const LEVELS: u32 = 5;
    /// 0 to 7 as halves; the mean of a level's 256 texels is one too, exactly.
    const HALVES: [u16; 8] = [0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700];
    b.row("two-rounds", |b| {
        let shape = TargetShape::chain(LEVELS);
        let texture = b.target(&TargetSpec::read(KEPT, SIDE).written().shaped(shape))?;
        let mut views = Vec::new();
        for level in 0..LEVELS {
            views.push(b.view(
                texture,
                &ViewRequest {
                    call: ViewCall::LevelsSlices,
                    format: KEPT,
                    texture_type: TextureType::Type2D,
                    first_level: u64::from(level),
                    level_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    swizzle: TextureSwizzleChannels::DEFAULT,
                },
            )?);
        }
        // The mean of each quad's four texels: the kernel's `flip`, constant 0, asks for it.
        let means = b.kernel_with(REDUCES, "a21_mip", &[ConstantValue::bool_at(0, true)])?;
        let reads = plain(b, "tob_read", ColorState::new(KEPT))?;
        let corners = b.floats(&CORNERS)?;
        let mut work = Vec::new();
        let mut drawn = Vec::new();
        let mut sizes = Vec::new();
        for round in 0..2 {
            let texels: Vec<u8> = (0..SIDE[0] * SIDE[1] * 4)
                .flat_map(|at| {
                    HALVES[((at * (3 + round) + at / 9 + round) % 8) as usize].to_le_bytes()
                })
                .collect();
            work.push(RenderWork::WriteTextureAt {
                from: b.buffer(&texels)?,
                offset: 0,
                row_pitch: 8 * SIDE[0],
                size: SIDE,
                texture,
                origin: [0, 0],
            });
            for (level, pair) in (1..).zip(views.windows(2)) {
                let told = b.zeroed(12)?;
                let grid = TargetShape::level_size(SIDE, level);
                work.push(RenderWork::Dispatch(Dispatch {
                    pipeline: means,
                    buffers: vec![(told, 0)],
                    textures: pair.to_vec(),
                    grid: [grid[0], grid[1], 1],
                    threads: [1, 1, 1],
                }));
                sizes.push(told);
            }
            // The two levels a later round makes again, drawn from their own first texel.
            for (level, side) in [(1, 8), (3, 2)] {
                let target = b.target(&TargetSpec::read(KEPT, [side; 2]))?;
                work.push(RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(vec![
                        RenderStep::Pipeline(reads),
                        RenderStep::vertex_buffer(corners, 0),
                        RenderStep::FragmentTexture {
                            texture: views[level],
                            index: 0,
                        },
                        draw(PrimitiveType::Triangle, 6),
                    ]),
                ));
                drawn.push((format!("round-{round}/level-{level}"), target, [side; 2]));
            }
        }
        b.render(&work)?;
        for (name, target, size) in drawn {
            b.shows_texels(&name, target, size, Element::U16, 4)?;
        }
        for level in 1..LEVELS {
            let size = TargetShape::level_size(SIDE, level);
            let at = (ReadAt::new(level, 0), Plane::Whole);
            let texels = b.texels_at(texture, at, size, Element::U16, 4)?;
            b.shows(&format!("level-{level}"), texels, Element::U16, 4 * size[0]);
        }
        let mut told = Vec::new();
        for buffer in sizes {
            told.extend(b.read(buffer, 12)?);
        }
        b.shows("sizes", told, Element::U32, 3);
        Ok(())
    });
}

fn trails(b: &mut Bench<'_>) {
    const FRAMES: u32 = 5;
    b.row("five-frames", |b| {
        let first = picture(b, 4)?;
        let second = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let targets = [first, second];
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let adds = plain(b, "tob_solid", adding(ColorState::new(FORMAT)))?;
        let corners = b.floats(&CORNERS)?;
        let mut queued = Vec::new();
        let mut frames = Vec::new();
        for frame in 1..=FRAMES {
            let [from, onto] = [frame + 1, frame].map(|at| targets[at as usize % 2]);
            let mut steps = vec![
                RenderStep::Pipeline(reads),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::FragmentTexture {
                    texture: from,
                    index: 0,
                },
                draw(PrimitiveType::Triangle, 6),
                RenderStep::Pipeline(adds),
            ];
            let color = [frame, 2 * frame, 3 * frame, 0].map(|code| code as f32 / 255.0);
            let at = u64::from(frame);
            steps.extend(filled(b, color, ScissorBox::new(4 * at, 2 * at, 9, 5))?);
            let into = b.zeroed(LENGTH)?;
            queued.push(Queued {
                other: false,
                work: vec![
                    RenderWork::Pass(
                        RenderPass::clearing(vec![PassColor::cleared(onto, [0.0; 4])])
                            .drawing(steps),
                    ),
                    read(onto, into),
                ],
            });
            frames.push(into);
        }
        b.render_on_queues(&queued)?;
        for (at, frame) in (1..).zip(frames) {
            shows(b, &format!("frame-{at}"), frame)?;
        }
        Ok::<(), Abort>(())
    });
}

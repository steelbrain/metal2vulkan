//! What a frame keeps in its targets: depth, stencil, samples and pictures that several passes
//! write, copy, count and read by turns, within one command buffer, and no step waits on the host.
//!
//! - `three-targets-drawn-then-composited`: a pass that fills a float, a signed and an unsigned
//!   target behind one depth, a second that changes a part of each, and a third that draws the
//!   first.
//! - `occlusion-count-decides-a-draw`: the pixels three boxes pass the depth test at, counted,
//!   copied into three indirect draws' instances, and those draws.
//! - `shadow-volumes-counted-in-the-stencil`: the faces of two volumes counted up and down in the
//!   stencil where the depth passes, and where it fails, and the light drawn where the count is
//!   zero.
//! - `targets-in-turn-at-one-place-of-a-heap`: targets of three formats at one offset of a heap,
//!   each cleared, drawn and composited before the next takes its place.
//! - `cascades-drawn-into-slices-then-compared`: a depth texture's slices drawn a pass each and
//!   compared through a view each, and two of them drawn and compared again.
//! - `sums-past-one-scaled-then-clamped`: draws added past 1 in float targets, scaled by the blend
//!   colour into another, and drawn into one of eight bits a channel.
//! - `picture-read-back-changed-and-uploaded-again`: a target copied into a buffer, the buffer
//!   raised by a kernel, copied into a texture and drawn, twice.
//! - `samples-kept-between-passes-then-resolved`: samples and their depth stored, loaded by two
//!   passes behind, and resolved by each.
//! - `depth-copied-aside-then-read-under-a-draw`: a depth copied, and read from the copy by draws
//!   that test and write the one it came from.
//!
//! Every colour is a code of its format, every depth and every sum is exact, and every edge lies
//! between pixels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word, or a rectangle, over textures of 32 by 16
//! texels at most. An instance count is a count of pixels, 512 at most. A target in the heap is
//! cleared before it is drawn into, and the heap is tracked, so no pass reads what another texture
//! left there. A pass of several samples is of its attachments' size.

use super::frame_steps::{
    adding, at_depth, corners_of, depth_state, filled, over_words, plain, CORNERS,
};
use super::surface_composites::{picture, read, shows, FIXTURE, FORMAT, LENGTH, ROW, SIZE, WHOLE};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::heap_query::HeapSpec;
use crate::render::{
    AttachmentPlace, Blend, BlendColorChannels, ColorState, PassColor, PassDepth, PassStencil,
    Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    StageFunction, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_query::Storage;
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::{HazardTrackingMode, LoadAction, StoreAction, VisibilityResultMode};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, CompareFunction, PixelFormat, PrimitiveType,
    StencilOperation, TextureSwizzleChannels, TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("three-targets-drawn-then-composited", three_targets),
        Scene::new("occlusion-count-decides-a-draw", counted),
        Scene::new("shadow-volumes-counted-in-the-stencil", volumes),
        Scene::new("targets-in-turn-at-one-place-of-a-heap", in_one_place),
        Scene::new("cascades-drawn-into-slices-then-compared", cascades).announcing(&[
            Degradation::PixelSamplerScaling,
            Degradation::RestrictedDepthRange,
        ]),
        Scene::new("sums-past-one-scaled-then-clamped", past_one),
        Scene::new(
            "picture-read-back-changed-and-uploaded-again",
            uploaded_again,
        ),
        Scene::new("samples-kept-between-passes-then-resolved", samples_kept),
        Scene::new("depth-copied-aside-then-read-under-a-draw", depth_copied),
    ]
}

/// The depth attachment that loads what `texture` holds.
pub(super) fn loaded(texture: Handle) -> PassDepth {
    let mut depth = PassDepth::cleared(texture, 1.0);
    depth.load = LoadAction::Load;
    depth
}

/// The pass over `colors`, and over `depth`, that draws `steps`.
pub(super) fn pass(
    colors: Vec<PassColor>,
    depth: Option<PassDepth>,
    steps: Vec<RenderStep>,
) -> RenderWork {
    let pass = RenderPass::clearing(colors);
    RenderWork::Pass(
        match depth {
            Some(depth) => pass.with_depth(depth),
            None => pass,
        }
        .drawing(steps),
    )
}

/// The steps that draw `texture` inside `box_` through `pipeline`, `corners` the whole target's.
pub(super) fn drawing(
    (pipeline, corners): (Handle, Handle),
    texture: Handle,
    box_: ScissorBox,
) -> Vec<RenderStep> {
    vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(corners, 0),
        RenderStep::FragmentTexture { texture, index: 0 },
        RenderStep::Scissor(box_),
        draw(PrimitiveType::Triangle, 6),
    ]
}

/// The pipeline of `tob_rect` that writes depth alone, into `format`.
pub(super) fn depth_alone(b: &mut Bench<'_>, format: PixelFormat) -> Result<Handle, Abort> {
    let spec = RenderPipelineSpec::of(StageFunction::named("tob_rect"), None, &[])
        .depth_stencil(Some(format), None);
    b.pipeline(FIXTURE, &spec)
}

fn three_targets(b: &mut Bench<'_>) {
    const DRAWS: &str = "signed_color";
    const FORMATS: [PixelFormat; 3] = [
        PixelFormat::RGBA16Float,
        PixelFormat::RGBA32Sint,
        PixelFormat::RG32Uint,
    ];
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    b.row("two-passes-and-a-composite", |b| {
        let mut targets = Vec::new();
        for format in FORMATS {
            targets.push(b.target(&TargetSpec::read(format, SIZE))?);
        }
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let screen = b.target(&TargetSpec::read(PixelFormat::RGBA32Float, SIZE))?;
        // All three written, and the second masked but for two of its channels.
        let mut pipelines = Vec::new();
        for mask in [
            ColorWriteMask::ALL,
            ColorWriteMask::RED | ColorWriteMask::ALPHA,
        ] {
            let mut colors = FORMATS.map(ColorState::new);
            colors[1] = colors[1].masked(mask);
            let colors = colors.map(Some);
            let spec = RenderPipelineSpec::new("signed_color_v", "signed_targets_f", &colors)
                .depth_stencil(Some(DEPTH), None);
            pipelines.push(b.pipeline(DRAWS, &spec)?);
        }
        let less = depth_state(b, CompareFunction::Less, true)?;
        let mut encoded = Vec::new();
        for draws in [
            [
                (0, 0.5, [10, 20, 30, 40], ScissorBox::new(2, 1, 17, 9)),
                (
                    0,
                    0.75,
                    [1000, 2000, 3000, 4000],
                    ScissorBox::new(9, 5, 20, 10),
                ),
            ],
            [
                (1, 0.625, [-7, -8, -9, -10], ScissorBox::new(5, 7, 22, 6)),
                (0, 0.25, [70, 80, 90, 100], ScissorBox::new(14, 3, 5, 5)),
            ],
        ] {
            let mut steps = vec![RenderStep::DepthStencilState(less)];
            for (pipeline, z, bias, box_) in draws {
                let bias = b.words(&bias.map(|word: i32| word as u32))?;
                steps.extend([
                    RenderStep::Pipeline(pipelines[pipeline]),
                    RenderStep::fragment_buffer(bias, 0),
                    at_depth(z),
                    RenderStep::Scissor(box_),
                    RenderStep::triangle(),
                ]);
            }
            encoded.push(steps);
        }
        let colors = [Some(adding(ColorState::new(PixelFormat::RGBA32Float)))];
        let adds = b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("tob_rect", "tob_read", &colors),
        )?;
        let corners = b.floats(&CORNERS)?;
        let mut composite = drawing((adds, corners), targets[0], WHOLE);
        composite.extend([
            RenderStep::Scissor(ScissorBox::new(8, 4, 12, 7)),
            draw(PrimitiveType::Triangle, 6),
        ]);
        let mut encoded = encoded.into_iter();
        let mut work = Vec::new();
        let cleared = targets.iter().map(|&at| PassColor::cleared(at, [1.0; 4]));
        let first = encoded.next().unwrap_or_default();
        work.push(pass(
            cleared.collect(),
            Some(PassDepth::cleared(depth, 1.0)),
            first,
        ));
        let kept = targets.iter().map(|&at| PassColor::loaded(at)).collect();
        let second = encoded.next().unwrap_or_default();
        work.push(pass(kept, Some(loaded(depth)), second));
        let onto = PassColor::cleared(screen, [0.0; 4]);
        work.push(pass(vec![onto], None, composite));
        b.render(&work)?;
        b.shows_texels("float", targets[0], SIZE, Element::U16, 4)?;
        b.shows_texels("signed", targets[1], SIZE, Element::I32, 4)?;
        b.shows_texels("unsigned", targets[2], SIZE, Element::U32, 2)?;
        b.shows_texels("screen", screen, SIZE, Element::F32, 4)
    });
}

fn counted(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    /// A box behind the wall alone, one that looks out beside it, and one in front.
    const BOXES: [(f64, ScissorBox, [f32; 4]); 3] = [
        (0.5, ScissorBox::new(6, 4, 8, 7), [1.0, 0.0, 0.0, 1.0]),
        (0.5, ScissorBox::new(12, 3, 11, 6), [0.0, 1.0, 0.0, 1.0]),
        (0.125, ScissorBox::new(3, 9, 6, 5), [0.0, 0.0, 1.0, 1.0]),
    ];
    const ARGUMENTS: u32 = 4;
    b.row("three-boxes", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let alone = depth_alone(b, DEPTH)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
            .depth_stencil(Some(DEPTH), None);
        let solid = b.pipeline(FIXTURE, &spec)?;
        let less = depth_state(b, CompareFunction::Less, true)?;
        let tests = depth_state(b, CompareFunction::Less, false)?;
        let counts = b.zeroed(8 * BOXES.len())?;
        // Six vertices of no instance until the count is copied there.
        let arguments = b.words(&[6, 0, 0, 0].repeat(BOXES.len()))?;
        let wall = vec![
            RenderStep::Pipeline(alone),
            RenderStep::vertex_buffer(corners, 0),
            RenderStep::DepthStencilState(less),
            at_depth(0.25),
            RenderStep::Scissor(ScissorBox::new(4, 2, 13, 10)),
            draw(PrimitiveType::Triangle, 6),
        ];
        let mut asks = vec![
            RenderStep::Pipeline(alone),
            RenderStep::vertex_buffer(corners, 0),
            RenderStep::DepthStencilState(tests),
        ];
        let mut draws = vec![
            RenderStep::Pipeline(solid),
            RenderStep::vertex_buffer(corners, 0),
            RenderStep::DepthStencilState(tests),
        ];
        let mut copies = Vec::new();
        for (at, (z, box_, color)) in (0..).zip(BOXES) {
            asks.extend([
                RenderStep::VisibilityResultMode {
                    mode: VisibilityResultMode::Counting,
                    offset: 8 * at,
                },
                at_depth(z),
                RenderStep::Scissor(box_),
                draw(PrimitiveType::Triangle, 6),
            ]);
            copies.push(RenderWork::CopyBuffer {
                from: counts,
                from_offset: 8 * at,
                into: arguments,
                into_offset: 4 * u64::from(ARGUMENTS) * at + 4,
                length: 4,
            });
            draws.extend([
                RenderStep::fragment_buffer(b.floats(&color)?, 0),
                at_depth(0.0),
                RenderStep::Scissor(box_),
                RenderStep::DrawIndirect {
                    primitive: PrimitiveType::Triangle,
                    arguments,
                    offset: 4 * u64::from(ARGUMENTS) * at,
                },
            ]);
        }
        let asks = RenderPass::clearing(Vec::new())
            .with_depth(loaded(depth))
            .counting_into(counts)
            .drawing(asks);
        let mut work = vec![
            pass(Vec::new(), Some(PassDepth::cleared(depth, 1.0)), wall),
            RenderWork::Pass(asks),
        ];
        work.extend(copies);
        let onto = PassColor::cleared(screen, [0.0; 4]);
        work.push(pass(vec![onto], Some(loaded(depth)), draws));
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)?;
        let words = ARGUMENTS as usize * BOXES.len();
        let bytes = b.read(arguments, 4 * words)?;
        b.shows("arguments", bytes, Element::U32, ARGUMENTS);
        Ok(())
    });
}

/// How the faces of a volume are counted.
#[derive(Clone, Copy)]
enum Counts {
    /// Where the depth passes: the front faces up and the back faces down.
    Passing,
    /// Where it fails: the back faces up and the front faces down.
    Failing,
}

fn volumes(b: &mut Bench<'_>) {
    const HELD: PixelFormat = PixelFormat::Depth32FloatStencil8;
    /// The floor and a block on it.
    const SCENE: [(f64, ScissorBox); 2] = [(0.5, WHOLE), (0.25, ScissorBox::new(18, 2, 9, 8))];
    /// The place and the sides of each volume, and the depth of its front and of its back.
    const VOLUMES: [([u32; 2], [u32; 2], f64, f64); 2] = [
        // Through the floor, and behind the block's front: a shadow on the floor alone.
        ([3, 4], [20, 7], 0.375, 0.75),
        // In front of the floor whole: no shadow.
        ([8, 1], [6, 14], 0.3125, 0.4375),
    ];
    for (name, counts) in [("passing", Counts::Passing), ("failing", Counts::Failing)] {
        b.row(name, |b| {
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let held = b.target(&TargetSpec::plain(HELD, SIZE))?;
            let whole = b.floats(&CORNERS)?;
            let mut pipelines = Vec::new();
            for mask in [ColorWriteMask::NONE, ColorWriteMask::ALL] {
                let colors = [Some(adding(ColorState::new(FORMAT)).masked(mask))];
                let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
                    .depth_stencil(Some(HELD), Some(HELD));
                pipelines.push(b.pipeline(FIXTURE, &spec)?);
            }
            let mut state = DepthStencilDescriptor::default();
            state.depth_compare_function = CompareFunction::Less;
            let (up, down) = (
                StencilOperation::IncrementWrap,
                StencilOperation::DecrementWrap,
            );
            match counts {
                Counts::Passing => {
                    state.front_face_stencil.depth_stencil_pass_operation = up;
                    state.back_face_stencil.depth_stencil_pass_operation = down;
                }
                Counts::Failing => {
                    state.back_face_stencil.depth_failure_operation = up;
                    state.front_face_stencil.depth_failure_operation = down;
                }
            }
            let counting = b.depth_state(&state)?;
            let mut state = DepthStencilDescriptor::default();
            for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                face.stencil_compare_function = CompareFunction::Equal;
            }
            let lit = b.depth_state(&state)?;
            let nearer = depth_state(b, CompareFunction::Less, true)?;
            let black = b.floats(&[0.0; 4])?;
            let mut lay = vec![
                RenderStep::Pipeline(pipelines[0]),
                RenderStep::vertex_buffer(whole, 0),
                RenderStep::fragment_buffer(black, 0),
                RenderStep::DepthStencilState(nearer),
            ];
            for (z, box_) in SCENE {
                lay.extend([
                    at_depth(z),
                    RenderStep::Scissor(box_),
                    draw(PrimitiveType::Triangle, 6),
                ]);
            }
            let mut count = vec![
                RenderStep::Pipeline(pipelines[0]),
                RenderStep::fragment_buffer(black, 0),
                RenderStep::DepthStencilState(counting),
            ];
            for (at, size, front, back) in VOLUMES {
                let [left, bottom, right, top] = corners_of(at, size);
                // Counter-clockwise, a back face to Metal, and clockwise; the one that counts down
                // first in both rows of one order, so a count passes through 255.
                let away = (b.floats(&[left, bottom, right, top])?, back);
                let toward = (b.floats(&[right, bottom, left, top])?, front);
                let order = match counts {
                    Counts::Passing => [away, toward],
                    Counts::Failing => [toward, away],
                };
                for (corners, z) in order {
                    count.extend([
                        RenderStep::vertex_buffer(corners, 0),
                        at_depth(z),
                        draw(PrimitiveType::Triangle, 6),
                    ]);
                }
            }
            let mut light = vec![
                RenderStep::Pipeline(pipelines[1]),
                RenderStep::vertex_buffer(whole, 0),
                RenderStep::DepthStencilState(lit),
            ];
            light.extend(filled(b, [1.0, 1.0, 0.0, 0.0], WHOLE)?);
            // The lit part under a second colour, where the count is one.
            light.push(RenderStep::StencilReference(1));
            light.extend(filled(b, [0.0, 0.0, 1.0, 0.0], WHOLE)?);
            let mut kept = PassStencil::cleared(held, 0);
            kept.load = LoadAction::Load;
            let start =
                RenderPass::clearing(vec![PassColor::cleared(screen, [0.0, 0.0, 0.0, 1.0])])
                    .with_depth(PassDepth::cleared(held, 1.0))
                    .with_stencil(PassStencil::cleared(held, 0))
                    .drawing(lay);
            let mut work = vec![RenderWork::Pass(start)];
            for steps in [count, light] {
                work.push(RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::loaded(screen)])
                        .with_depth(loaded(held))
                        .with_stencil(kept)
                        .drawing(steps),
                ));
            }
            b.render(&work)?;
            b.shows_texels("screen", screen, SIZE, Element::U8, 4)
        });
    }
}

fn in_one_place(b: &mut Bench<'_>) {
    const HEAP: u64 = 1 << 20;
    b.row("three-formats-twice", |b| {
        let heap = b.heap(
            &HeapSpec::placement(HEAP, Storage::Private).tracked(HazardTrackingMode::Tracked),
        )?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let mut held = Vec::new();
        for format in [FORMAT, PixelFormat::RGBA16Float, PixelFormat::RGBA32Float] {
            held.push((
                b.target(&TargetSpec::read(format, SIZE).placed(heap, 0))?,
                plain(b, "tob_solid", ColorState::new(format))?,
            ));
        }
        let mut work = Vec::new();
        for turn in 0..6u32 {
            let (target, solid) = held[turn as usize % held.len()];
            let code = |n: u32| f64::from((n * 51) % 256) / 255.0;
            let clear = [code(turn), code(5 - turn), 0.0, 1.0];
            let color = [0.0, code(turn) as f32, 1.0, 1.0];
            let at = u64::from(turn);
            let mut steps = vec![
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(corners, 0),
            ];
            steps.extend(filled(b, color, ScissorBox::new(2 + 4 * at, 3, 5, 9 - at))?);
            work.push(pass(vec![PassColor::cleared(target, clear)], None, steps));
            let onto = match turn {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let shown = ScissorBox::new(5 * at, 1 + at, 7, 10);
            work.push(pass(
                vec![onto],
                None,
                drawing((reads, corners), target, shown),
            ));
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)
    });
}

fn cascades(b: &mut Bench<'_>) {
    const COMPARES: &str = "pdc_compare_clamp";
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    const SLICES: u32 = 3;
    b.row("three-slices-and-two-again", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let map = b.target(&TargetSpec::read(DEPTH, SIZE).shaped(TargetShape::array(SLICES)))?;
        let mut views = Vec::new();
        for slice in 0..SLICES {
            views.push(b.view(
                map,
                &ViewRequest {
                    call: ViewCall::LevelsSlices,
                    format: DEPTH,
                    texture_type: TextureType::Type2D,
                    first_level: 0,
                    level_count: 1,
                    first_slice: u64::from(slice),
                    slice_count: 1,
                    swizzle: TextureSwizzleChannels::DEFAULT,
                },
            )?);
        }
        let corners = b.floats(&CORNERS)?;
        let casts = depth_alone(b, DEPTH)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("pdc_vertex", "pdc_slot", &colors);
        let compares = b.pipeline(COMPARES, &spec)?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let mut spec = SamplerSpec::new();
        spec.compare_function = CompareFunction::LessEqual;
        let sampler = b.sampler(&spec)?;
        // The first channel compares 0.375, the second 0.625.
        let references = b.floats(&[0.375, 0.625, 0.0, 0.0])?;
        let mut work = Vec::new();
        let mut strip = 0;
        for (first, drawn) in [
            (true, vec![(0, 0.25), (1, 0.5), (2, 0.75)]),
            (false, vec![(1, 0.75), (0, 0.5)]),
        ] {
            for &(slice, depth) in &drawn {
                let place = AttachmentPlace::slice(slice);
                work.push(pass(
                    Vec::new(),
                    Some(PassDepth::cleared(map, 1.0).placed(place)),
                    vec![
                        RenderStep::Pipeline(casts),
                        RenderStep::vertex_buffer(corners, 0),
                        RenderStep::DepthStencilState(nearer),
                        at_depth(depth),
                        draw(PrimitiveType::Triangle, 6),
                    ],
                ));
            }
            let mut steps = vec![
                RenderStep::Pipeline(compares),
                RenderStep::FragmentSampler { sampler, index: 2 },
                RenderStep::fragment_buffer(references, 0),
            ];
            for &view in &views {
                steps.extend([
                    RenderStep::FragmentTexture {
                        texture: view,
                        index: 1,
                    },
                    RenderStep::Scissor(ScissorBox::new(5 * strip, 1, 4, 14)),
                    RenderStep::triangle(),
                ]);
                strip += 1;
            }
            let onto = match first {
                true => PassColor::cleared(screen, [0.0, 0.0, 1.0, 1.0]),
                false => PassColor::loaded(screen),
            };
            work.push(pass(vec![onto], None, steps));
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)
    });
}

fn past_one(b: &mut Bench<'_>) {
    const WIDE: PixelFormat = PixelFormat::RGBA16Float;
    for (name, format, element, lanes) in [
        ("rgba16float", WIDE, Element::U16, 4),
        ("rg11b10float", PixelFormat::RG11B10Float, Element::U32, 1),
    ] {
        b.row(name, |b| {
            let sums = b.target(&TargetSpec::read(format, SIZE))?;
            let scaled = b.target(&TargetSpec::read(WIDE, SIZE))?;
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let corners = b.floats(&CORNERS)?;
            let adds = plain(b, "tob_solid", adding(ColorState::new(format)))?;
            // The source times the blend colour, and its alpha as it is.
            let by_the_color = Blend::separate(
                (
                    BlendFactor::BlendColor,
                    BlendFactor::Zero,
                    BlendOperation::Add,
                ),
                (BlendFactor::One, BlendFactor::Zero, BlendOperation::Add),
            );
            let scales = plain(b, "tob_read", ColorState::new(WIDE).blended(by_the_color))?;
            let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
            let mut sum = vec![
                RenderStep::Pipeline(adds),
                RenderStep::vertex_buffer(corners, 0),
            ];
            // Each channel is 0 or at least 1 once scaled, so what is drawn is a code.
            for (color, box_) in [
                ([4.0, 0.0, 0.0, 0.0], ScissorBox::new(1, 1, 20, 9)),
                ([0.0, 2.0, 4.0, 0.0], ScissorBox::new(6, 3, 20, 9)),
                ([8.0, 2.0, 0.0, 0.0], ScissorBox::new(11, 5, 20, 9)),
            ] {
                sum.extend(filled(b, color, box_)?);
            }
            let mut scale = drawing((scales, corners), sums, WHOLE);
            let by = BlendColorChannels::new([0.25, 0.5, 0.25, 1.0]);
            scale.insert(0, RenderStep::BlendColor(by));
            b.render(&[
                pass(
                    vec![PassColor::cleared(sums, [0.0, 0.0, 0.0, 1.0])],
                    None,
                    sum,
                ),
                pass(vec![PassColor::cleared(scaled, [0.0; 4])], None, scale),
                pass(
                    vec![PassColor::cleared(screen, [0.0; 4])],
                    None,
                    drawing((reads, corners), scaled, WHOLE),
                ),
            ])?;
            b.shows_texels("sums", sums, SIZE, element, lanes)?;
            b.shows_texels("scaled", scaled, SIZE, Element::U16, 4)?;
            b.shows_texels("clamped", screen, SIZE, Element::U8, 4)
        });
    }
}

fn uploaded_again(b: &mut Bench<'_>) {
    b.row("two-rounds", |b| {
        let screen = picture(b, 4)?;
        let texture = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let raises = b.kernel("compute_orders", "raise_words")?;
        let words = b.zeroed(LENGTH)?;
        let mut work = Vec::new();
        for (by, box_) in [
            (0x0001_0203, ScissorBox::new(3, 2, 17, 9)),
            (0x0400_0005, ScissorBox::new(11, 6, 18, 8)),
        ] {
            let by = b.words(&[by])?;
            work.extend([
                read(screen, words),
                over_words(raises, vec![(words, 0), (by, 0)], SIZE[0] * SIZE[1]),
                RenderWork::WriteTexture {
                    from: words,
                    offset: 0,
                    row_pitch: ROW,
                    size: SIZE,
                    texture,
                },
                pass(
                    vec![PassColor::loaded(screen)],
                    None,
                    drawing((reads, corners), texture, box_),
                ),
            ]);
        }
        let last = b.zeroed(LENGTH)?;
        work.push(read(screen, last));
        b.render(&work)?;
        shows(b, "screen", last)?;
        shows(b, "words", words)
    });
}

fn samples_kept(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    const SAMPLES: u32 = 4;
    b.row("three-passes", |b| {
        let samples = b.target(&TargetSpec::plain(FORMAT, SIZE).multisampled(SAMPLES))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE).multisampled(SAMPLES))?;
        let pictures = [
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
        ];
        let corners = b.floats(&CORNERS)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
            .depth_stencil(Some(DEPTH), None)
            .multisampled(SAMPLES);
        let solid = b.pipeline(FIXTURE, &spec)?;
        let less = depth_state(b, CompareFunction::Less, true)?;
        let kept = PassColor::loaded(samples);
        let mut work = Vec::new();
        for (color_at, depth_at, z, color, box_) in [
            (
                PassColor::cleared(samples, [0.0, 0.0, 1.0, 1.0]),
                PassDepth::cleared(depth, 1.0),
                0.5,
                [1.0, 0.0, 0.0, 1.0],
                ScissorBox::new(2, 1, 17, 9),
            ),
            (
                kept.resolving(pictures[0])
                    .stored(StoreAction::StoreAndMultisampleResolve),
                loaded(depth),
                0.75,
                [0.0, 1.0, 0.0, 1.0],
                ScissorBox::new(9, 4, 20, 8),
            ),
            (
                kept.resolving(pictures[1])
                    .stored(StoreAction::MultisampleResolve),
                loaded(depth).stored(StoreAction::DontCare),
                0.625,
                [1.0, 1.0, 1.0, 1.0],
                ScissorBox::new(14, 6, 8, 9),
            ),
        ] {
            let mut steps = vec![
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::DepthStencilState(less),
                at_depth(z),
            ];
            steps.extend(filled(b, color, box_)?);
            work.push(pass(vec![color_at], Some(depth_at), steps));
        }
        b.render(&work)?;
        b.shows_texels("second-pass", pictures[0], SIZE, Element::U8, 4)?;
        b.shows_texels("third-pass", pictures[1], SIZE, Element::U8, 4)
    });
}

fn depth_copied(b: &mut Bench<'_>) {
    const READS: &str = "attached_depth_reads";
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    const WIDE: PixelFormat = PixelFormat::RGBA32Float;
    b.row("two-rounds", |b| {
        let screen = b.target(&TargetSpec::read(WIDE, SIZE))?;
        let depth = b.target(&TargetSpec::read(DEPTH, SIZE))?;
        let copy = b.target(&TargetSpec::read(DEPTH, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let alone = depth_alone(b, DEPTH)?;
        let colors = [Some(ColorState::new(WIDE))];
        let spec = RenderPipelineSpec::new("adr_vertex", "adr_depth", &colors)
            .depth_stencil(Some(DEPTH), None);
        let reads = b.pipeline(READS, &spec)?;
        let less = depth_state(b, CompareFunction::Less, true)?;
        let mut lay = vec![
            RenderStep::Pipeline(alone),
            RenderStep::vertex_buffer(corners, 0),
            RenderStep::DepthStencilState(less),
        ];
        for (z, box_) in [
            (0.75, ScissorBox::new(0, 0, 25, 13)),
            (0.25, ScissorBox::new(7, 3, 9, 8)),
        ] {
            lay.extend([
                at_depth(z),
                RenderStep::Scissor(box_),
                draw(PrimitiveType::Triangle, 6),
            ]);
        }
        let mut work = vec![pass(Vec::new(), Some(PassDepth::cleared(depth, 1.0)), lay)];
        for (round, z, box_) in [
            (0, 0.5f32, ScissorBox::new(3, 1, 18, 13)),
            (1, 0.375, ScissorBox::new(12, 5, 19, 10)),
        ] {
            work.push(RenderWork::CopyTexture {
                from: depth,
                from_origin: [0, 0],
                size: SIZE,
                into: copy,
                into_origin: [0, 0],
            });
            let onto = match round {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            work.push(pass(
                vec![onto],
                Some(loaded(depth)),
                vec![
                    RenderStep::Pipeline(reads),
                    RenderStep::vertex_buffer(b.floats(&[z])?, 0),
                    RenderStep::DepthStencilState(less),
                    RenderStep::FragmentTexture {
                        texture: copy,
                        index: 0,
                    },
                    RenderStep::Scissor(box_),
                    RenderStep::triangle(),
                ],
            ));
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::F32, 4)?;
        let whole = (ReadAt::BASE, Plane::Whole);
        let texels = b.texels_at(depth, whole, SIZE, Element::F32, 1)?;
        b.shows("depth", texels, Element::F32, SIZE[0]);
        Ok(())
    });
}

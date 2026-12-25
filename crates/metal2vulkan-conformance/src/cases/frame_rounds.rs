//! What a frame makes again: a count, vertices, levels, a picture or a depth written anew behind the
//! draws that read what it held, in one command buffer, and no step waits on the host.
//!
//! - `sprites-counted-by-a-kernel-then-drawn`: an indirect draw's instances set to zero by a fill,
//!   raised by a kernel's threads and drawn, three times, each instance reading its rectangle and a
//!   texel in the vertex function.
//! - `vertices-copied-over-behind-their-draw`: a rectangle and a colour copied over the ones the last
//!   pass drew from, or filled with zeros, five times.
//! - `passes-that-only-clear-or-load`: passes without a draw that clear a picture or a depth, or load
//!   and store it, between passes that draw with it.
//! - `levels-drawn-one-from-another`: each level of a texture drawn from the last through a view, two
//!   rounds, the levels copied out after each.
//! - `one-picture-by-four-writers-in-turn`: a pass, a kernel, a blit and a fragment function's writes
//!   in one texture, blended onto and copied out between.
//! - `forty-passes-over-two-targets-by-turns`: each pass loads one target and draws a part of the
//!   other onto it.
//! - `depth-wiped-by-a-draw-inside-a-pass`: a rectangle that writes the far depth inside a scissor,
//!   and what is drawn there after it, in its pass and in the next.
//! - `channels-drawn-apart-behind-their-own-depth`: one picture's channels drawn by three passes
//!   through write masks, the depth cleared before each.
//! - `sample-depths-read-by-a-kernel-between-passes`: a depth of four samples drawn, read by a kernel,
//!   loaded, drawn and read again.
//!
//! Every colour is a code of its format or a half, every depth and every sum is exact, and every edge
//! lies between pixels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a texel, a sample or a count, or at most eight
//! rectangles, over textures of 32 by 16 texels at most. An instance count is at most eight, and one
//! left at its first value is zero.

use super::frame_steps::{adding, at_depth, corners_of, depth_state, filled, plain, CORNERS};
use super::frame_targets::{drawing, loaded, pass};
use super::surface_composites::{
    picture, read, shows, upload, window, FIXTURE, FORMAT, LENGTH, SIZE, WHOLE,
};
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, PassColor, PassDepth, Plane, ReadAt, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, StageFunction, TargetShape, TargetSpec, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{
    ColorWriteMask, CompareFunction, PixelFormat, PrimitiveType, TextureSwizzleChannels,
    TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("sprites-counted-by-a-kernel-then-drawn", sprites),
        Scene::new("vertices-copied-over-behind-their-draw", copied_over),
        Scene::new("passes-that-only-clear-or-load", only_clears),
        Scene::new("levels-drawn-one-from-another", levels),
        Scene::new("one-picture-by-four-writers-in-turn", four_writers),
        Scene::new("forty-passes-over-two-targets-by-turns", forty_passes),
        Scene::new("depth-wiped-by-a-draw-inside-a-pass", wiped),
        Scene::new(
            "channels-drawn-apart-behind-their-own-depth",
            channels_apart,
        ),
        Scene::new(
            "sample-depths-read-by-a-kernel-between-passes",
            sample_depths,
        ),
    ]
}

const DEPTH: PixelFormat = PixelFormat::Depth32Float;

fn sprites(b: &mut Bench<'_>) {
    const DRAWS: &str = "var_reads";
    const SPRITES: u32 = 8;
    b.row("three-rounds", |b| {
        let texels = picture(b, 4)?;
        let targets = [
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
        ];
        let colors = [Some(ColorState::new(FORMAT)); 2];
        let spec = RenderPipelineSpec::new("var_probe_read", "var_seen", &colors);
        let pipeline = b.pipeline(DRAWS, &spec)?;
        // A sprite's corners, the texel it reads, its level, and a word of padding.
        let mut probes = Vec::new();
        for at in 0..SPRITES {
            let corners = corners_of([4 * at, at % 3], [3, 4]);
            probes.extend(corners.map(f32::to_bits));
            probes.extend([(9 * at + 5) % SIZE[0], (5 * at + 3) % SIZE[1], 0, 0]);
        }
        let probes = b.words(&probes)?;
        let arguments = b.words(&[6, 0, 0, 0])?;
        let counts = b.kernel("compute_orders", "count_threads")?;
        let mut work = Vec::new();
        for (round, sprites, color) in [
            (0u32, 3, [1.0, 0.0, 0.0, 1.0]),
            (1, SPRITES, [0.0, 1.0, 0.0, 1.0]),
            (2, 5, [0.0, 0.0, 1.0, 1.0]),
        ] {
            work.push(RenderWork::FillBuffer {
                buffer: arguments,
                offset: 4,
                length: 4,
                value: 0,
            });
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: counts,
                buffers: vec![(arguments, 4)],
                textures: Vec::new(),
                grid: [sprites, 1, 1],
                threads: [1, 1, 1],
            }));
            let onto = targets.map(|target| match round {
                0 => PassColor::cleared(target, [0.0; 4]),
                _ => PassColor::loaded(target),
            });
            // Each round's sprites five rows below the last one's.
            let origin = [0.0, f64::from(5 * round)];
            work.push(pass(
                onto.to_vec(),
                None,
                vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::Viewport(ViewportRect::new(origin, SIZE.map(f64::from))),
                    RenderStep::vertex_buffer(probes, 0),
                    RenderStep::VertexTexture {
                        texture: texels,
                        index: 0,
                    },
                    RenderStep::fragment_buffer(b.floats(&color)?, 0),
                    RenderStep::DrawIndirect {
                        primitive: PrimitiveType::Triangle,
                        arguments,
                        offset: 0,
                    },
                ],
            ));
        }
        b.render(&work)?;
        b.shows_texels("colors", targets[0], SIZE, Element::U8, 4)?;
        b.shows_texels("texels", targets[1], SIZE, Element::U8, 4)?;
        let bytes = b.read(arguments, 16)?;
        b.shows("arguments", bytes, Element::U32, 4);
        Ok(())
    });
}

fn copied_over(b: &mut Bench<'_>) {
    /// Where the colour lies behind the corners.
    const COLOR: u64 = 256;
    b.row("five-rounds", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let held = b.zeroed(COLOR as usize + 16)?;
        let solid = plain(b, "tob_solid", ColorState::new(FORMAT))?;
        let mut work = Vec::new();
        for (round, rectangle) in [
            Some(([1, 1], [12, 9], [1.0, 0.0, 0.0, 1.0])),
            Some(([7, 4], [15, 10], [0.0, 1.0, 0.0, 1.0])),
            None,
            Some(([18, 0], [13, 7], [0.0, 0.0, 1.0, 1.0])),
            Some(([4, 6], [24, 3], [1.0, 1.0, 1.0, 1.0])),
        ]
        .into_iter()
        .enumerate()
        {
            match rectangle {
                Some((at, size, color)) => {
                    for (floats, into_offset) in [(corners_of(at, size), 0), (color, COLOR)] {
                        work.push(RenderWork::CopyBuffer {
                            from: b.floats(&floats)?,
                            from_offset: 0,
                            into: held,
                            into_offset,
                            length: 16,
                        });
                    }
                }
                // A rectangle of no area.
                None => work.push(RenderWork::FillBuffer {
                    buffer: held,
                    offset: 0,
                    length: COLOR + 16,
                    value: 0,
                }),
            }
            let onto = match round {
                0 => PassColor::cleared(screen, [0.0, 0.0, 0.0, 1.0]),
                _ => PassColor::loaded(screen),
            };
            work.push(pass(
                vec![onto],
                None,
                vec![
                    RenderStep::Pipeline(solid),
                    RenderStep::vertex_buffer(held, 0),
                    RenderStep::FragmentBuffer {
                        buffer: held,
                        offset: COLOR,
                        index: 0,
                    },
                    draw(PrimitiveType::Triangle, 6),
                ],
            ));
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)
    });
}

fn only_clears(b: &mut Bench<'_>) {
    b.row("a-picture", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let source = picture(b, 4)?;
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let corners = b.floats(&CORNERS)?;
        let last = b.zeroed(LENGTH)?;
        let empty = |color| pass(vec![color], None, Vec::new());
        let shown = |onto, x| {
            let box_ = ScissorBox::new(x, 1 + x / 4, 9, 11);
            pass(vec![onto], None, drawing((reads, corners), source, box_))
        };
        b.render(&[
            // The picture itself, kept by a pass that loads it.
            empty(PassColor::loaded(source)),
            shown(PassColor::cleared(screen, [0.0; 4]), 0),
            empty(PassColor::cleared(source, [1.0, 0.0, 0.0, 1.0])),
            shown(PassColor::loaded(screen), 8),
            empty(PassColor::cleared(source, [0.0, 0.0, 1.0, 1.0])),
            empty(PassColor::cleared(source, [0.0, 1.0, 0.0, 1.0])),
            empty(PassColor::loaded(source)),
            shown(PassColor::loaded(screen), 16),
            empty(PassColor::cleared(source, [1.0, 1.0, 0.0, 1.0])),
            read(source, last),
        ])?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)?;
        shows(b, "source", last)
    });
    b.row("a-depth", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
            .depth_stencil(Some(DEPTH), None);
        let solid = b.pipeline(FIXTURE, &spec)?;
        let less = depth_state(b, CompareFunction::Less, true)?;
        let mut work = Vec::new();
        for (round, clear, color) in [
            (0u64, Some(0.25), [1.0, 0.0, 0.0, 1.0]),
            (1, Some(0.75), [0.0, 1.0, 0.0, 1.0]),
            (2, None, [0.0, 0.0, 1.0, 1.0]),
            (3, Some(1.0), [1.0, 1.0, 1.0, 1.0]),
        ] {
            let kept = match clear {
                Some(clear) => PassDepth::cleared(depth, clear),
                None => loaded(depth),
            };
            work.push(pass(Vec::new(), Some(kept), Vec::new()));
            let onto = match round {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let mut steps = vec![
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::DepthStencilState(less),
                at_depth(0.5),
            ];
            let box_ = ScissorBox::new(1 + 5 * round, 1 + 2 * round, 14, 8);
            steps.extend(filled(b, color, box_)?);
            work.push(pass(vec![onto], Some(loaded(depth)), steps));
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)
    });
}

fn levels(b: &mut Bench<'_>) {
    const LEVELS: u32 = 5;
    b.row("two-rounds", |b| {
        let shape = TargetShape::chain(LEVELS);
        let texture = b.target(&TargetSpec::read(FORMAT, SIZE).shaped(shape))?;
        let mut views = Vec::new();
        for level in 0..LEVELS {
            views.push(b.view(
                texture,
                &ViewRequest {
                    call: ViewCall::LevelsSlices,
                    format: FORMAT,
                    texture_type: TextureType::Type2D,
                    first_level: u64::from(level),
                    level_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    swizzle: TextureSwizzleChannels::DEFAULT,
                },
            )?);
        }
        let corners = b.floats(&CORNERS)?;
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let solid = plain(b, "tob_solid", ColorState::new(FORMAT))?;
        let mut work = Vec::new();
        let mut copies = Vec::new();
        for round in 0..2u32 {
            let contents = b.buffer(&window(4 + round))?;
            work.push(upload(contents, [0, 0], SIZE, texture));
            for level in 1..LEVELS {
                let size = TargetShape::level_size(SIZE, level);
                let onto = PassColor::cleared(texture, [0.0; 4]);
                let onto = onto.placed(AttachmentPlace::level(level));
                let whole = ScissorBox::new(0, 0, size[0].into(), size[1].into());
                let last = views[level as usize - 1];
                let mut steps = drawing((reads, corners), last, whole);
                // One texel of the level's own, which every later level shows.
                let code = |n: u32| (n * 40) as f32 / 255.0;
                let color = [code(level), code(round), 1.0, 1.0];
                steps.push(RenderStep::Pipeline(solid));
                steps.extend(filled(b, color, ScissorBox::new(0, 0, 1, 1))?);
                work.push(pass(vec![onto], None, steps));
                let length = (4 * size[0] * size[1]) as usize;
                let into = b.zeroed(length)?;
                work.push(RenderWork::ReadTexture {
                    texture,
                    into,
                    offset: 0,
                    row_pitch: 4 * size[0],
                    size,
                    plane: Plane::Whole,
                    at: ReadAt::new(level, 0),
                });
                copies.push((round, level, into, length, 4 * size[0]));
            }
        }
        b.render(&work)?;
        for (round, level, into, length, row) in copies {
            let bytes = b.read(into, length)?;
            b.shows(
                &format!("round-{round}/level-{level}"),
                bytes,
                Element::U8,
                row,
            );
        }
        Ok::<(), Abort>(())
    });
}

fn four_writers(b: &mut Bench<'_>) {
    const KEPT: PixelFormat = PixelFormat::RGBA16Float;
    const TEXEL: u32 = 8;
    b.row("each-blended-onto", |b| {
        let target = b.target(&TargetSpec::read(KEPT, SIZE).written())?;
        let spare = b.target(&TargetSpec::plain(FORMAT, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let adds = plain(b, "tob_solid", adding(ColorState::new(KEPT)))?;
        let nothing = ColorState::new(FORMAT).masked(ColorWriteMask::NONE);
        let writes = plain(b, "tob_write", nothing)?;
        let kernel = b.kernel("hsw_storage_writes", "hsw_write")?;
        // The kernel's texels in quarters, and the blit's as the halves of 1, 1.5 and on to 4.5.
        let count = SIZE[0] * SIZE[1] * 4;
        let quarters: Vec<f32> = (0..count).map(|n| (n * 7 % 23) as f32 / 4.0).collect();
        let quarters = b.floats(&quarters)?;
        const HALVES: [u16; 8] = [
            0x3c00, 0x3e00, 0x4000, 0x4100, 0x4200, 0x4300, 0x4400, 0x4480,
        ];
        let halves: Vec<u8> = (0..count)
            .flat_map(|n| HALVES[((n * 5 + n / 11) % 8) as usize].to_le_bytes())
            .collect();
        let halves = b.buffer(&halves)?;
        let width = b.words(&[SIZE[0]])?;
        let mut work = Vec::new();
        let mut copies = Vec::new();
        for writer in ["a-pass", "a-kernel", "a-blit", "a-fragment"] {
            let mut onto = PassColor::loaded(target);
            match writer {
                "a-kernel" => work.push(RenderWork::Dispatch(Dispatch {
                    pipeline: kernel,
                    buffers: vec![(quarters, 0), (width, 0)],
                    textures: vec![target],
                    grid: [19, 11, 1],
                    threads: [4, 2, 1],
                })),
                "a-blit" => work.push(RenderWork::WriteTextureAt {
                    from: halves,
                    offset: 0,
                    row_pitch: TEXEL * SIZE[0],
                    size: [15, 9],
                    texture: target,
                    origin: [9, 5],
                }),
                "a-fragment" => work.push(pass(
                    vec![PassColor::cleared(spare, [0.0; 4])],
                    None,
                    drawing((writes, corners), target, ScissorBox::new(3, 2, 10, 13)),
                )),
                _ => onto = PassColor::cleared(target, [0.5, 1.0, 1.5, 2.0]),
            }
            let mut steps = vec![
                RenderStep::Pipeline(adds),
                RenderStep::vertex_buffer(corners, 0),
            ];
            let color = [1.0, 2.0, 4.0, 8.0];
            steps.extend(filled(b, color, ScissorBox::new(6, 4, 14, 7))?);
            work.push(pass(vec![onto], None, steps));
            let into = b.zeroed(2 * LENGTH)?;
            work.push(RenderWork::ReadTexture {
                texture: target,
                into,
                offset: 0,
                row_pitch: TEXEL * SIZE[0],
                size: SIZE,
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            copies.push((writer, into));
        }
        b.render(&work)?;
        for (writer, into) in copies {
            let bytes = b.read(into, 2 * LENGTH)?;
            b.shows(writer, bytes, Element::U16, 4 * SIZE[0]);
        }
        Ok::<(), Abort>(())
    });
}

fn forty_passes(b: &mut Bench<'_>) {
    const PASSES: u64 = 40;
    b.row("one-command-buffer", |b| {
        let targets = [picture(b, 4)?, picture(b, 5)?];
        let corners = b.floats(&CORNERS)?;
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let adds = plain(b, "tob_solid", adding(ColorState::new(FORMAT)))?;
        let code = b.floats(&[1.0 / 255.0, 0.0, 0.0, 0.0])?;
        let mut work = Vec::new();
        for at in 0..PASSES {
            let [from, onto] = [at + 1, at].map(|at| targets[at as usize % 2]);
            let box_ = ScissorBox::new((7 * at) % 25, (5 * at) % 11, 8, 6);
            let mut steps = drawing((reads, corners), from, box_);
            steps.extend([
                RenderStep::Pipeline(adds),
                RenderStep::fragment_buffer(code, 0),
                draw(PrimitiveType::Triangle, 6),
            ]);
            work.push(pass(vec![PassColor::loaded(onto)], None, steps));
        }
        b.render(&work)?;
        b.shows_texels("even", targets[0], SIZE, Element::U8, 4)?;
        b.shows_texels("odd", targets[1], SIZE, Element::U8, 4)
    });
}

/// The pipelines of `tob_rect` over [`FORMAT`] and [`DEPTH`] that write the channels of each of
/// `masks`.
fn masked(b: &mut Bench<'_>, masks: &[ColorWriteMask]) -> Result<Vec<Handle>, Abort> {
    let mut pipelines = Vec::new();
    for &mask in masks {
        let colors = [Some(ColorState::new(FORMAT).masked(mask))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
            .depth_stencil(Some(DEPTH), None);
        pipelines.push(b.pipeline(FIXTURE, &spec)?);
    }
    Ok(pipelines)
}

fn wiped(b: &mut Bench<'_>) {
    b.row("two-passes", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let pipelines = masked(b, &[ColorWriteMask::ALL, ColorWriteMask::NONE])?;
        let less = depth_state(b, CompareFunction::Less, true)?;
        let always = depth_state(b, CompareFunction::Always, true)?;
        let mut encoded = Vec::new();
        for draws in [
            vec![
                (0, less, 0.25, [1.0, 0.0, 0.0, 1.0], WHOLE),
                // The far depth, and no colour.
                (1, always, 1.0, [0.0; 4], ScissorBox::new(5, 3, 16, 9)),
                (
                    0,
                    less,
                    0.75,
                    [0.0, 1.0, 0.0, 1.0],
                    ScissorBox::new(2, 5, 13, 10),
                ),
            ],
            vec![(
                0,
                less,
                0.5,
                [0.0, 0.0, 1.0, 1.0],
                ScissorBox::new(11, 1, 20, 9),
            )],
        ] {
            let mut steps = vec![RenderStep::vertex_buffer(corners, 0)];
            for (pipeline, state, z, color, box_) in draws {
                steps.extend([
                    RenderStep::Pipeline(pipelines[pipeline]),
                    RenderStep::DepthStencilState(state),
                    at_depth(z),
                ]);
                steps.extend(filled(b, color, box_)?);
            }
            encoded.push(steps);
        }
        let mut work = Vec::new();
        for (at, steps) in encoded.into_iter().enumerate() {
            work.push(match at {
                0 => pass(
                    vec![PassColor::cleared(screen, [0.0; 4])],
                    Some(PassDepth::cleared(depth, 1.0)),
                    steps,
                ),
                _ => pass(vec![PassColor::loaded(screen)], Some(loaded(depth)), steps),
            });
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)
    });
}

fn channels_apart(b: &mut Bench<'_>) {
    b.row("three-passes", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let corners = b.floats(&CORNERS)?;
        let pipelines = masked(
            b,
            &[
                ColorWriteMask::RED,
                ColorWriteMask::GREEN | ColorWriteMask::BLUE,
                ColorWriteMask::ALPHA,
            ],
        )?;
        let less = depth_state(b, CompareFunction::Less, true)?;
        let mut work = Vec::new();
        for (at, pipeline) in (0u64..).zip(pipelines) {
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::DepthStencilState(less),
            ];
            // The nearer first, each two columns on from the last pass's.
            for (z, color, x, y) in [
                (0.25, [1.0, 1.0, 0.0, 0.2], 3, 2),
                (0.5, [0.2, 0.0, 1.0, 1.0], 9, 5),
            ] {
                steps.push(at_depth(z));
                steps.extend(filled(b, color, ScissorBox::new(x + 2 * at, y, 14, 9))?);
            }
            let onto = match at {
                0 => PassColor::cleared(screen, [0.4; 4]),
                _ => PassColor::loaded(screen),
            };
            work.push(pass(
                vec![onto],
                Some(PassDepth::cleared(depth, 1.0)),
                steps,
            ));
        }
        b.render(&work)?;
        b.shows_texels("screen", screen, SIZE, Element::U8, 4)
    });
}

fn sample_depths(b: &mut Bench<'_>) {
    const SAMPLES: u32 = 4;
    b.row("two-rounds", |b| {
        let depth = b.target(&TargetSpec::read(DEPTH, SIZE).multisampled(SAMPLES))?;
        let corners = b.floats(&CORNERS)?;
        let spec = RenderPipelineSpec::of(StageFunction::named("tob_rect"), None, &[])
            .depth_stencil(Some(DEPTH), None)
            .multisampled(SAMPLES);
        let alone = b.pipeline(FIXTURE, &spec)?;
        let less = depth_state(b, CompareFunction::Less, true)?;
        let kernel = b.kernel("sample_fill", "sample_read_depth")?;
        // The row's texels, a texel's samples, and a sample's words.
        let shape = b.words(&[SIZE[0], SAMPLES, 1])?;
        let length = (4 * SAMPLES * SIZE[0] * SIZE[1]) as usize;
        let mut work = Vec::new();
        let mut copies = Vec::new();
        for (kept, z, box_) in [
            (
                PassDepth::cleared(depth, 1.0),
                0.5,
                ScissorBox::new(2, 1, 17, 9),
            ),
            (loaded(depth), 0.25, ScissorBox::new(13, 4, 16, 11)),
        ] {
            work.push(pass(
                Vec::new(),
                Some(kept),
                vec![
                    RenderStep::Pipeline(alone),
                    RenderStep::vertex_buffer(corners, 0),
                    RenderStep::DepthStencilState(less),
                    at_depth(z),
                    RenderStep::Scissor(box_),
                    draw(PrimitiveType::Triangle, 6),
                ],
            ));
            let into = b.zeroed(length)?;
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: kernel,
                buffers: vec![(into, 0), (shape, 0)],
                textures: vec![depth],
                grid: [SIZE[0], SIZE[1], SAMPLES],
                threads: [1, 1, 1],
            }));
            copies.push(into);
        }
        b.render(&work)?;
        for (at, into) in copies.into_iter().enumerate() {
            let bytes = b.read(into, length)?;
            b.shows(
                &format!("round-{at}"),
                bytes,
                Element::F32,
                SAMPLES * SIZE[0],
            );
        }
        Ok::<(), Abort>(())
    });
}

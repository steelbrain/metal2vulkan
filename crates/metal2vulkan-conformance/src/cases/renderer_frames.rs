//! What a renderer that keeps one picture open does between its draws, each step of which ends the pass
//! and the next loads what the last one left.
//!
//! - `vertices-replaced-by-a-copy-between-draws`: one vertex buffer and one of a colour, written by a
//!   blit before each of eight draws into one colour and depth, over one sample a pixel and over four.
//! - `screen-copied-aside-between-draws`: a part of the picture copied into a texture the next draw
//!   reads, four times, with a depth kept across.
//! - `pixel-read-becomes-the-next-colour`: a texel copied into the buffer the next draw takes its colour
//!   from, seven times.
//! - `levels-uploaded-one-by-one-while-drawn`: a texture's levels from the smallest up, one a frame,
//!   drawn through a sampler whose lowest level is the last one uploaded.
//! - `two-pictures-behind-one-depth`: draws by turns into two colours that share a depth, each reading
//!   the other colour.
//!
//! Every colour is a code of its format, every depth is exact, every edge lies between pixels and every
//! sample at a texel's centre, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle, over textures of 32 by 16 texels at most. No level is read
//! before it is written.

use super::compositor_frames::{Placed, KEPT, PLACED};
use super::frame_steps::{at_depth, corners_of, depth_state, filled, plain, CORNERS};
use super::frame_targets::{drawing, loaded, pass};
use super::surface_composites::{picture, read, shows, FIXTURE, FORMAT, LENGTH, ROW, SIZE, WHOLE};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::render::{
    ColorState, PassColor, PassDepth, Plane, Queued, ReadAt, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, PrimitiveType, SamplerMipFilter, TextureSwizzleChannels,
    TextureType,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("vertices-replaced-by-a-copy-between-draws", replaced),
        Scene::new("screen-copied-aside-between-draws", aside).announcing(PLACED),
        Scene::new("pixel-read-becomes-the-next-colour", next_colour),
        Scene::new("levels-uploaded-one-by-one-while-drawn", levels).announcing(PLACED),
        Scene::new("two-pictures-behind-one-depth", two_pictures),
    ]
}

const DEPTH: PixelFormat = PixelFormat::Depth32Float;

/// The attachment of `depth`, cleared to 1 by a picture's first pass and loaded by the rest.
fn depth_of(depth: Handle, first: bool) -> PassDepth {
    match first {
        true => PassDepth::cleared(depth, 1.0).stored(StoreAction::Store),
        false => loaded(depth),
    }
}

/// The attachment of `color`, cleared by a picture's first pass and loaded by the rest.
fn color_of(color: Handle, first: bool) -> PassColor {
    match first {
        true => PassColor::cleared(color, [0.0, 0.0, 1.0, 1.0]),
        false => PassColor::loaded(color),
    }
}

fn replaced(b: &mut Bench<'_>) {
    /// Each draw's place, size and depth: some lie behind what an earlier one left.
    const DRAWS: [([u32; 2], [u32; 2], f64); 8] = [
        ([1, 1], [14, 9], 0.5),
        ([8, 4], [15, 8], 0.25),
        ([4, 0], [9, 16], 0.75),
        ([12, 7], [18, 7], 0.375),
        ([0, 10], [32, 3], 0.4375),
        ([20, 2], [10, 12], 0.125),
        ([2, 3], [27, 2], 0.3125),
        ([6, 6], [5, 5], 0.0625),
    ];
    for (name, samples) in [("one-sample", 1), ("four-samples", 4)] {
        b.row(name, |b| {
            let sampled = |spec: TargetSpec| match samples {
                1 => spec,
                _ => spec.multisampled(samples),
            };
            let color = b.target(&sampled(TargetSpec::plain(FORMAT, SIZE)))?;
            let depth = b.target(&sampled(TargetSpec::plain(DEPTH, SIZE)))?;
            let colors = [Some(ColorState::new(FORMAT))];
            let mut spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
                .depth_stencil(Some(DEPTH), None);
            if samples > 1 {
                spec = spec.multisampled(samples);
            }
            let solid = b.pipeline(FIXTURE, &spec)?;
            let nearer = depth_state(b, CompareFunction::Less, true)?;
            let (vertices, tint) = (b.zeroed(16)?, b.zeroed(16)?);
            let mut work = Vec::new();
            for (at, (place, size, z)) in DRAWS.into_iter().enumerate() {
                let code = |n: usize| ((n * 85) % 256) as f32 / 255.0;
                let shade = [code(at + 1), code(at / 2), code(at / 4 + 1), 1.0];
                for (values, into) in [(corners_of(place, size), vertices), (shade, tint)] {
                    work.push(RenderWork::CopyBuffer {
                        from: b.floats(&values)?,
                        from_offset: 0,
                        into,
                        into_offset: 0,
                        length: 16,
                    });
                }
                work.push(pass(
                    vec![color_of(color, at == 0)],
                    Some(depth_of(depth, at == 0)),
                    vec![
                        RenderStep::Pipeline(solid),
                        RenderStep::DepthStencilState(nearer),
                        at_depth(z),
                        RenderStep::vertex_buffer(vertices, 0),
                        RenderStep::fragment_buffer(tint, 0),
                        draw(PrimitiveType::Triangle, 6),
                    ],
                ));
            }
            let screen = match samples {
                1 => color,
                _ => {
                    let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                    let resolving = PassColor::loaded(color)
                        .resolving(screen)
                        .stored(StoreAction::MultisampleResolve);
                    work.push(pass(vec![resolving], None, Vec::new()));
                    screen
                }
            };
            let into = b.zeroed(LENGTH)?;
            work.push(read(screen, into));
            b.render(&work)?;
            shows(b, "screen", into)
        });
    }
}

fn aside(b: &mut Bench<'_>) {
    const PART: [u32; 2] = [16, 8];
    b.row("four-copies", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let copied = b.target(&TargetSpec::read(FORMAT, PART))?;
        let first = picture(b, 3)?;
        let nearer = depth_state(b, CompareFunction::LessEqual, true)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_read", &colors)
            .depth_stencil(Some(DEPTH), None);
        let reads = b.pipeline(FIXTURE, &spec)?;
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
            .depth_stencil(Some(DEPTH), None);
        let solid = b.pipeline(FIXTURE, &spec)?;
        let spec = RenderPipelineSpec::new("apr_vertex", "apr_fragment", &colors)
            .depth_stencil(Some(DEPTH), None);
        let placed = Placed::of(b, &spec)?;
        let corners = b.floats(&CORNERS)?;
        let mut steps = vec![RenderStep::DepthStencilState(nearer), at_depth(0.875)];
        steps.extend(drawing((reads, corners), first, WHOLE));
        let mut work = vec![pass(
            vec![color_of(screen, true)],
            Some(depth_of(depth, true)),
            steps,
        )];
        // Each round copies a part, draws it elsewhere without one of its channels, and lays a box
        // that is nearer, which hides what a later round draws there.
        for (round, (from, at, box_, z)) in [
            ([3u32, 2u32], [14, 6], ScissorBox::new(2, 9, 9, 4), 0.75),
            ([9, 5], [1, 1], ScissorBox::new(18, 3, 7, 7), 0.5),
            ([12, 1], [-3, 5], ScissorBox::new(5, 0, 21, 2), 0.625),
            ([0, 8], [20, 10], ScissorBox::new(27, 0, 5, 16), 0.25),
        ]
        .into_iter()
        .enumerate()
        {
            work.push(RenderWork::CopyTexture {
                from: screen,
                from_origin: from,
                size: PART,
                into: copied,
                into_origin: [0, 0],
            });
            let mut tint = [1.0; 4];
            tint[round % 3] = 0.0;
            let mut steps = vec![RenderStep::DepthStencilState(nearer), at_depth(0.6875)];
            steps.extend(placed.steps((copied, PART), ([0, 0], PART), at, (tint, SIZE)));
            steps.extend([
                at_depth(z),
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(corners, 0),
            ]);
            let shade = [round as f32 / 5.0, 1.0, 1.0 - round as f32 / 5.0, 1.0];
            steps.extend(filled(b, shade, box_)?);
            work.push(pass(
                vec![color_of(screen, false)],
                Some(depth_of(depth, false)),
                steps,
            ));
        }
        let into = b.zeroed(LENGTH)?;
        work.push(read(screen, into));
        b.render(&work)?;
        shows(b, "screen", into)
    });
}

fn next_colour(b: &mut Bench<'_>) {
    const HELD: PixelFormat = PixelFormat::RGBA32Float;
    /// Each round's texel read, and the box then drawn in its colour.
    const ROUNDS: [([u32; 2], [u32; 2], [u32; 2]); 7] = [
        ([31, 15], [0, 0], [9, 7]),
        ([4, 3], [3, 2], [20, 5]),
        ([9, 9], [6, 6], [6, 9]),
        ([7, 7], [15, 0], [17, 8]),
        ([20, 13], [18, 10], [8, 6]),
        ([19, 12], [0, 12], [12, 4]),
        ([16, 2], [24, 1], [5, 14]),
    ];
    for (name, whole) in [
        ("one-command-buffer", true),
        ("a-command-buffer-each", false),
    ] {
        b.row(name, |b| {
            let screen = b.target(&TargetSpec::read(HELD, SIZE))?;
            let texels: Vec<f32> = (0..SIZE[0] * SIZE[1])
                .flat_map(|at| [at as f32, (at * 7 % 31) as f32, 0.5, 1.0])
                .collect();
            let row_pitch = 16 * SIZE[0];
            let texels = b.floats(&texels)?;
            let solid = plain(b, "tob_solid", ColorState::new(HELD))?;
            let taken = b.zeroed(16)?;
            let mut rounds: Vec<Vec<RenderWork>> = Vec::new();
            for (round, (from, at, size)) in ROUNDS.into_iter().enumerate() {
                let mut work = Vec::new();
                if round == 0 {
                    work.push(RenderWork::WriteTexture {
                        from: texels,
                        offset: 0,
                        row_pitch,
                        size: SIZE,
                        texture: screen,
                    });
                }
                let texel = one_texel(b, screen, from, &mut work, HELD)?;
                work.push(RenderWork::ReadTexture {
                    texture: texel,
                    into: taken,
                    offset: 0,
                    row_pitch: 16,
                    size: [1, 1],
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                });
                work.push(pass(
                    vec![PassColor::loaded(screen)],
                    None,
                    vec![
                        RenderStep::Pipeline(solid),
                        RenderStep::vertex_buffer(b.floats(&corners_of(at, size))?, 0),
                        RenderStep::fragment_buffer(taken, 0),
                        draw(PrimitiveType::Triangle, 6),
                    ],
                ));
                rounds.push(work);
            }
            let into = b.zeroed((row_pitch * SIZE[1]) as usize)?;
            rounds.push(vec![RenderWork::ReadTexture {
                texture: screen,
                into,
                offset: 0,
                row_pitch,
                size: SIZE,
                plane: Plane::Whole,
                at: ReadAt::BASE,
            }]);
            if whole {
                rounds = vec![rounds.into_iter().flatten().collect()];
            }
            let queued: Vec<Queued> = rounds
                .into_iter()
                .map(|work| Queued { other: false, work })
                .collect();
            b.render_on_queues(&queued)?;
            let bytes = b.read(into, (row_pitch * SIZE[1]) as usize)?;
            b.shows("screen", bytes, Element::F32, 4 * SIZE[0]);
            Ok(())
        });
    }
}

/// A texture of one texel, and in `work` the copy of `texture`'s texel at `from` into it.
fn one_texel(
    b: &mut Bench<'_>,
    texture: Handle,
    from: [u32; 2],
    work: &mut Vec<RenderWork>,
    format: PixelFormat,
) -> Result<Handle, Abort> {
    let into = b.target(&TargetSpec::read(format, [1, 1]))?;
    work.push(RenderWork::CopyTexture {
        from: texture,
        from_origin: from,
        size: [1, 1],
        into,
        into_origin: [0, 0],
    });
    Ok(into)
}

fn levels(b: &mut Bench<'_>) {
    const LEVELS: u32 = 5;
    b.row("smallest-first", |b| {
        let shape = TargetShape::chain(LEVELS);
        let texture = b.target(&TargetSpec::read(FORMAT, SIZE).shaped(shape))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let mut queued = Vec::new();
        let mut left = Vec::new();
        for level in (0..LEVELS).rev() {
            let view = b.view(
                texture,
                &ViewRequest {
                    call: ViewCall::LevelsSlices,
                    format: FORMAT,
                    texture_type: TextureType::Type2D,
                    first_level: level.into(),
                    level_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    swizzle: TextureSwizzleChannels::DEFAULT,
                },
            )?;
            let size = TargetShape::level_size(SIZE, level);
            let texels: Vec<u8> = (0..size[0] * size[1])
                .flat_map(|at| [at as u8, (at >> 2) as u8, (level * 50) as u8, 255])
                .collect();
            let mut sampler = SamplerSpec::new();
            sampler.mip_filter = SamplerMipFilter::Nearest;
            sampler.lod_min_clamp = level as f32;
            let sampler = b.sampler(&sampler)?;
            // A texel of level 0 a pixel, so the sampler's lowest level decides.
            let placed = Placed::new(b, ColorState::new(FORMAT))?.sampling(sampler);
            let steps = placed.steps((texture, SIZE), ([0, 0], SIZE), [0, 0], (KEPT, SIZE));
            let into = b.zeroed(LENGTH)?;
            let work = vec![
                RenderWork::WriteTexture {
                    from: b.buffer(&texels)?,
                    offset: 0,
                    row_pitch: 4 * size[0],
                    size,
                    texture: view,
                },
                pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                read(screen, into),
            ];
            queued.push(Queued { other: false, work });
            left.push((level, into));
        }
        b.render_on_queues(&queued)?;
        for (level, into) in left {
            shows(b, &format!("from-level-{level}"), into)?;
        }
        Ok(())
    });
}

fn two_pictures(b: &mut Bench<'_>) {
    b.row("eight-turns", |b| {
        let spec = TargetSpec::read(FORMAT, SIZE);
        let colors = [b.target(&spec)?, b.target(&spec)?];
        let depth = b.target(&TargetSpec::read(DEPTH, SIZE))?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let states = [Some(ColorState::new(FORMAT))];
        let mut pipelines = Vec::new();
        for fragment in ["tob_solid", "tob_read"] {
            let spec = RenderPipelineSpec::new("tob_rect", fragment, &states)
                .depth_stencil(Some(DEPTH), None);
            pipelines.push(b.pipeline(FIXTURE, &spec)?);
        }
        let corners = b.floats(&CORNERS)?;
        let mut work = Vec::new();
        for turn in 0..8u32 {
            let at = u64::from(turn);
            let (onto, from) = (colors[(turn % 2) as usize], colors[1 - (turn % 2) as usize]);
            let mut steps = vec![
                RenderStep::DepthStencilState(nearer),
                // Each turn is nearer than the last but the fourth, which the third hides.
                at_depth(match turn {
                    3 => 0.875,
                    _ => 0.75 - f64::from(turn) / 16.0,
                }),
            ];
            // What the other picture held at its last turn, and behind it a box of the turn's own.
            if turn > 0 {
                steps.extend(drawing(
                    (pipelines[1], corners),
                    from,
                    ScissorBox::new(at + 5, at / 2 + 3, 14, 9),
                ));
            }
            steps.extend([
                RenderStep::Pipeline(pipelines[0]),
                RenderStep::vertex_buffer(corners, 0),
            ]);
            let code = |n: u32| ((n * 51) % 256) as f32 / 255.0;
            let shade = [code(turn + 1), code(3 * turn), code(7 - turn), 1.0];
            steps.extend(filled(b, shade, ScissorBox::new(at, at / 2, 13, 9))?);
            work.push(pass(
                vec![color_of(onto, turn < 2)],
                Some(depth_of(depth, turn == 0)),
                steps,
            ));
        }
        let left = b.zeroed(LENGTH)?;
        work.push(RenderWork::ReadTexture {
            texture: depth,
            into: left,
            offset: 0,
            row_pitch: ROW,
            size: SIZE,
            plane: Plane::Whole,
            at: ReadAt::BASE,
        });
        b.render(&work)?;
        for (name, color) in ["first", "second"].into_iter().zip(colors) {
            b.shows_texels(name, color, SIZE, Element::U8, 4)?;
        }
        let bytes = b.read(left, LENGTH)?;
        b.shows("depth", bytes, Element::F32, SIZE[0]);
        Ok(())
    });
}

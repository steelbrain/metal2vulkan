//! What a renderer that draws a game's frame, or an OpenGL one that is told to, does over more than one
//! pass: indices streamed, a texture replaced by a larger one, a picture resolved and shown larger, a
//! scene drawn again upside down, and a picture read back before it is done.
//!
//! - `indices-streamed-through-one-buffer`: 16-bit indices written by the host behind the last ones, for
//!   three draws a command buffer, each with a base vertex of its own.
//! - `texture-replaced-by-a-larger-one`: a texture given up for one of twice its sides, whose lower
//!   levels are copied from it, and every level drawn.
//! - `samples-resolved-and-shown-larger`: four samples a pixel resolved and drawn twice as large, a
//!   layer drawn over, for three frames that keep the samples.
//! - `scene-mirrored-into-a-texture`: boxes behind a depth drawn upside down into a texture, the front
//!   face the other way round and the back one culled, then upright, and the texture under them.
//! - `picture-read-by-the-host-between-draws`: a picture copied out and read, then drawn on.
//!
//! Every colour is a code of its format, every depth is exact, every edge lies between pixels and no
//! sample on the line between two texels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle, over textures of 32 by 16 texels at most. No index names a
//! vertex past the rectangle's six.

use super::compositor_frames::{Placed, KEPT, PLACED};
use super::frame_steps::{at_depth, corners_of, depth_state, filled, plain, CORNERS};
use super::frame_targets::{drawing, loaded, pass};
use super::surface_composites::{picture, read, shows, FIXTURE, FORMAT, LENGTH, SIZE};
use crate::case::{Abort, Handle, SamplerSpec};
use crate::render::{
    ColorState, PassColor, PassDepth, Queued, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::values::StoreAction;
use metal2vulkan::metal::{
    CompareFunction, CullMode, IndexType, PixelFormat, PrimitiveType, SamplerMipFilter,
    TextureSwizzleChannels, TextureType, Winding,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("indices-streamed-through-one-buffer", indices),
        Scene::new("texture-replaced-by-a-larger-one", grown).announcing(PLACED),
        Scene::new("samples-resolved-and-shown-larger", resolved).announcing(PLACED),
        Scene::new("scene-mirrored-into-a-texture", mirrored),
        Scene::new("picture-read-by-the-host-between-draws", read_between),
    ]
}

const DEPTH: PixelFormat = PixelFormat::Depth32Float;

fn indices(b: &mut Bench<'_>) {
    const FRAMES: u32 = 8;
    const DRAWS: u32 = 3;
    /// The bytes of a draw's six indices.
    const EACH: u32 = 12;
    b.row("eight-command-buffers", |b| {
        let ring = b.managed(&[0xff; (FRAMES * DRAWS * EACH) as usize])?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let solid = plain(b, "tob_solid", ColorState::new(FORMAT))?;
        let mut queued = Vec::new();
        let mut left = Vec::new();
        for frame in 0..FRAMES {
            let offset = u64::from(frame * DRAWS * EACH);
            let mut bytes = Vec::new();
            let mut steps = vec![RenderStep::Pipeline(solid)];
            for at in 0..DRAWS {
                let n = frame * DRAWS + at;
                // The first index of the six, which the base vertex takes back.
                let first = 100 * n + 7;
                // A triangle of the six, or the whole rectangle, whose halves come either way round.
                let order: [u32; 6] = match n % 3 {
                    0 => [0, 1, 2, 3, 4, 5],
                    1 => [3, 4, 5, 2, 0, 1],
                    _ => [5, 3, 4, 0, 1, 2],
                };
                bytes.extend(
                    order
                        .into_iter()
                        .flat_map(|index| ((first + index) as u16).to_le_bytes()),
                );
                let corners = corners_of([n % 24, (n * 5) % 12], [8, 4]);
                let code = |k: u32| ((n * k) % 6 * 51) as f32 / 255.0;
                steps.extend([
                    RenderStep::vertex_buffer(b.floats(&corners)?, 0),
                    RenderStep::fragment_buffer(b.floats(&[code(1), code(5), code(2), 1.0])?, 0),
                    RenderStep::DrawIndexed {
                        primitive: PrimitiveType::Triangle,
                        count: 6,
                        index_type: IndexType::UInt16,
                        indices: ring,
                        offset: offset + u64::from(at * EACH),
                        instances: 1,
                        base_vertex: -(first as i32),
                        base_instance: 0,
                    },
                ]);
            }
            let onto = match frame {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let into = b.zeroed(LENGTH)?;
            let work = vec![
                RenderWork::ModifyBuffer {
                    buffer: ring,
                    offset,
                    bytes,
                },
                pass(vec![onto], None, steps),
                read(screen, into),
            ];
            queued.push(Queued { other: false, work });
            left.push(into);
        }
        b.render_on_queues(&queued)?;
        for (frame, into) in left.into_iter().enumerate() {
            shows(b, &format!("frame-{frame}"), into)?;
        }
        Ok(())
    });
}

/// A view of `level` alone of `texture`.
fn level_of(b: &mut Bench<'_>, texture: Handle, level: u32) -> Result<Handle, Abort> {
    b.view(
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
    )
}

fn grown(b: &mut Bench<'_>) {
    const ROUNDS: u32 = 4;
    b.row("four-sizes", |b| {
        let mut queued = Vec::new();
        let mut left = Vec::new();
        let mut last: Option<Handle> = None;
        for round in 0..ROUNDS {
            let levels = round + 1;
            let size = SIZE.map(|side| side >> (ROUNDS - 1 - round));
            let texture =
                b.target(&TargetSpec::read(FORMAT, size).shaped(TargetShape::chain(levels)))?;
            let texels: Vec<u8> = (0..size[0] * size[1])
                .flat_map(|at| [at as u8, (at >> 1) as u8 ^ 0x55, (round * 60) as u8, 255])
                .collect();
            let mut work = vec![RenderWork::WriteTexture {
                from: b.buffer(&texels)?,
                offset: 0,
                row_pitch: 4 * size[0],
                size,
                texture,
            }];
            if let Some(last) = last {
                for level in 1..levels {
                    work.push(RenderWork::CopyTexture {
                        from: level_of(b, last, level - 1)?,
                        from_origin: [0, 0],
                        size: TargetShape::level_size(size, level),
                        into: level_of(b, texture, level)?,
                        into_origin: [0, 0],
                    });
                }
            }
            // Each level side by side, a texel a pixel, through a sampler that takes no other.
            let mut steps = Vec::new();
            let mut across = 0;
            for level in (0..levels).rev() {
                let mut sampler = SamplerSpec::new();
                sampler.mip_filter = SamplerMipFilter::Nearest;
                sampler.lod_min_clamp = level as f32;
                sampler.lod_max_clamp = level as f32;
                let sampler = b.sampler(&sampler)?;
                let placed = Placed::new(b, ColorState::new(FORMAT))?.sampling(sampler);
                let shown = TargetShape::level_size(size, level);
                steps.extend(placed.steps(
                    (texture, shown),
                    ([0, 0], shown),
                    [across, 0],
                    (KEPT, SIZE),
                ));
                across += shown[0] as i32;
            }
            let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            work.push(pass(
                vec![PassColor::cleared(screen, [0.0; 4])],
                None,
                steps,
            ));
            let into = b.zeroed(LENGTH)?;
            work.push(read(screen, into));
            queued.push(Queued { other: false, work });
            left.push(into);
            last = Some(texture);
        }
        b.render_on_queues(&queued)?;
        for (round, into) in left.into_iter().enumerate() {
            shows(b, &format!("round-{round}"), into)?;
        }
        Ok(())
    });
}

fn resolved(b: &mut Bench<'_>) {
    const DRAWN: [u32; 2] = [16, 8];
    b.row("three-frames", |b| {
        let samples = b.target(&TargetSpec::plain(FORMAT, DRAWN).multisampled(4))?;
        let small = b.target(&TargetSpec::read(FORMAT, DRAWN))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors).multisampled(4);
        let solid = b.pipeline(FIXTURE, &spec)?;
        let placed = Placed::new(b, ColorState::new(FORMAT))?;
        let layer = picture(b, 3)?;
        let reads = (
            plain(b, "tob_read", ColorState::new(FORMAT))?,
            b.floats(&CORNERS)?,
        );
        let mut queued = Vec::new();
        let mut left = Vec::new();
        for frame in 0..3u32 {
            let mut steps = vec![
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(reads.1, 0),
            ];
            for n in 0..3 {
                let k = 3 * frame + n;
                let code = |by: u32| ((k * by) % 4 * 85) as f32 / 255.0;
                let box_ = ScissorBox::new(u64::from(k), u64::from(k % 5), 6, 3);
                steps.extend(filled(b, [code(1), code(3), code(2), 1.0], box_)?);
            }
            let onto = match frame {
                0 => PassColor::cleared(samples, [0.0, 0.0, 1.0, 1.0]),
                _ => PassColor::loaded(samples),
            };
            let onto = onto
                .resolving(small)
                .stored(StoreAction::StoreAndMultisampleResolve);
            let mut shown =
                placed.enlarged((small, DRAWN), ([0, 0], DRAWN), ([0, 0], 2), (KEPT, SIZE));
            shown.extend(drawing(
                reads,
                layer,
                ScissorBox::new(u64::from(9 * frame), 10, 11, 5),
            ));
            let into = b.zeroed(LENGTH)?;
            let work = vec![
                pass(vec![onto], None, steps),
                pass(vec![PassColor::cleared(screen, [0.0; 4])], None, shown),
                read(screen, into),
            ];
            queued.push(Queued { other: false, work });
            left.push(into);
        }
        b.render_on_queues(&queued)?;
        for (frame, into) in left.into_iter().enumerate() {
            shows(b, &format!("frame-{frame}"), into)?;
        }
        Ok(())
    });
}

fn mirrored(b: &mut Bench<'_>) {
    /// A box's place, size, depth and colour, and whether it faces away.
    type Laid = ([u32; 2], [u32; 2], f64, [f32; 4], bool);
    const BOXES: [Laid; 5] = [
        ([2, 1], [12, 5], 0.5, [1.0, 0.0, 0.0, 1.0], false),
        ([9, 3], [14, 4], 0.75, [0.0, 1.0, 0.0, 1.0], false),
        ([4, 2], [22, 5], 0.25, [0.0, 0.0, 0.0, 1.0], true),
        ([18, 0], [7, 6], 0.25, [1.0, 1.0, 0.0, 1.0], false),
        ([1, 5], [27, 2], 0.875, [0.0, 1.0, 1.0, 1.0], false),
    ];
    b.row("three-frames", |b| {
        let mirror = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let mut pipelines = Vec::new();
        for fragment in ["tob_solid", "tob_read"] {
            let spec = RenderPipelineSpec::new("tob_rect", fragment, &colors)
                .depth_stencil(Some(DEPTH), None);
            pipelines.push(b.pipeline(FIXTURE, &spec)?);
        }
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let whole = b.floats(&CORNERS)?;
        let mut queued = Vec::new();
        let mut left = Vec::new();
        for frame in 0..3u32 {
            let mut work = Vec::new();
            // A rectangle winds counterclockwise, and clockwise where it is upside down.
            for (target, over, front) in [
                (mirror, -1.0, Winding::Clockwise),
                (screen, 1.0, Winding::CounterClockwise),
            ] {
                let mut steps = vec![
                    RenderStep::Pipeline(pipelines[0]),
                    RenderStep::DepthStencilState(nearer),
                    RenderStep::FrontFacing(front),
                    RenderStep::Cull(CullMode::Back),
                ];
                for ([x, y], size, z, color, away) in BOXES {
                    let [west, south, east, north] = corners_of([x + frame, y], size);
                    let (west, east) = if away { (east, west) } else { (west, east) };
                    let corners = [west, over * south, east, over * north];
                    steps.extend([
                        at_depth(z),
                        RenderStep::vertex_buffer(b.floats(&corners)?, 0),
                        RenderStep::fragment_buffer(b.floats(&color)?, 0),
                        draw(PrimitiveType::Triangle, 6),
                    ]);
                }
                if target == screen {
                    steps.push(at_depth(0.0));
                    let [width, half] = [u64::from(SIZE[0]), u64::from(SIZE[1] / 2)];
                    steps.extend(drawing(
                        (pipelines[1], whole),
                        mirror,
                        ScissorBox::new(0, half, width, half),
                    ));
                }
                work.push(pass(
                    vec![PassColor::cleared(target, [0.0, 0.0, 1.0, 1.0])],
                    Some(PassDepth::cleared(depth, 1.0)),
                    steps,
                ));
            }
            let into = b.zeroed(LENGTH)?;
            work.push(read(screen, into));
            queued.push(Queued { other: false, work });
            left.push(into);
        }
        b.render_on_queues(&queued)?;
        for (frame, into) in left.into_iter().enumerate() {
            shows(b, &format!("frame-{frame}"), into)?;
        }
        Ok(())
    });
}

fn read_between(b: &mut Bench<'_>) {
    b.row("five-reads", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors)
            .depth_stencil(Some(DEPTH), None);
        let solid = b.pipeline(FIXTURE, &spec)?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let corners = b.floats(&CORNERS)?;
        // One buffer takes every copy.
        let into = b.zeroed(LENGTH)?;
        for turn in 0..5u32 {
            let mut steps = vec![
                RenderStep::Pipeline(solid),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::DepthStencilState(nearer),
            ];
            for n in 0..2 {
                let k = 2 * turn + n;
                let code = |by: u32| ((k * by) % 6 * 51) as f32 / 255.0;
                steps.push(at_depth(f64::from(1 + k * 7 % 10) / 16.0));
                let box_ = ScissorBox::new(u64::from(k * 2), u64::from(k * 3 % 8), 13, 7);
                steps.extend(filled(b, [code(1), code(5), code(2), 1.0], box_)?);
            }
            let (color, onto) = match turn {
                0 => (
                    PassColor::cleared(screen, [0.0; 4]),
                    PassDepth::cleared(depth, 1.0).stored(StoreAction::Store),
                ),
                _ => (PassColor::loaded(screen), loaded(depth)),
            };
            b.render(&[pass(vec![color], Some(onto), steps), read(screen, into)])?;
            shows(b, &format!("read-{turn}"), into)?;
        }
        Ok(())
    });
}

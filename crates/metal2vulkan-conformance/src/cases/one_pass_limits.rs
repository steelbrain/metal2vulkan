//! Render passes and draws that one Vulkan pass or pipeline does not hold as Metal states them.
//!
//! Vulkan's rendering draws a viewport's depth range within `[0, 1]`, forbids an interpolation at a
//! sample by its number under custom sample locations, and orders no read of an attachment's texel
//! against its draws but in the layouts and shapes it names. Metal states none of these limits.
//! Each case asks one of them and reads what is left.
//!
//! - `depth-at-custom-positions`: tested where the pass places its samples, in one pass and loaded
//!   by a second.
//! - `depth-resolved-at-custom-positions`: the depths of such a pass resolved by each filter, where a
//!   box covers the first sample alone of a column of pixels, at the pass's positions and not at the
//!   device's own.
//! - `depth-ranges-past-the-viewport`: under the clamp mode, and two ranges or two directions of
//!   viewports that a vertex function chooses from.
//! - `depth-range-wholly-past-one`: a viewport whose whole depth range lies past 1, under the clamp
//!   mode, its fragments storing the position they read.
//! - `color-fetched-from-a-level-slice-or-plane`: `[[color(0)]]` of an attachment past its
//!   texture's first level, slice or plane.
//! - `color-fetched-from-a-cubes-face`: the same of a cube's first and last face, and of a face of its
//!   second level.
//! - `interpolated-at-samples-of-custom-positions`: at the first two samples, a quarter and three
//!   quarters across the pixel, and past its last sixteenth and between two sixteenths; and at the
//!   first two behind a mesh function.
//! - `eight-colors-one-of-two-planes`: a pass of Metal's eight colours, the first of them of the
//!   two-plane extended-range format, whose alpha lies in a plane of its own.
//! - `attachments-read-beside-their-draws`: a draw that reads, through a texture, texels of its own
//!   attachment that no draw of the pass writes.
//! - `target-read-through-a-texture-buffer`: the same, of a target over a buffer that a texture
//!   buffer holds too.
//! - `target-over-shared-bytes-read-beside-its-draws`: the same, of a target over a buffer beside a
//!   depth, and of one of a two-plane format over a surface.
//! - `extended-range-srgb-target-cleared`: a `BGRA10_XR_sRGB` target, cleared, drawn over and
//!   resolved into.
//! - `states-amplified-or-stepped-for-commands`: a mesh state of two views, and patch states for
//!   indirect commands whose factors step by instance.
//!
//! What Metal's validation stops is in no case: a depth and a stencil of two textures, a clear of a
//! depth outside `[0, 1]`, a 1D attachment, a deferred store action that does not resolve where the
//! attachment has a resolve texture, a read of a depth its own draw writes and its pass stores, and
//! a fragment function's write into its own colour attachment.
//! Metal makes no state for indirect commands whose factors are scaled.
//!
//! Every colour and depth is exact in its format, and no edge passes through a pixel's centre or a
//! sample.
//!
//! # Why this family is safe
//!
//! Each row draws a few boxes over 16 by 8 texels. No draw reads a texel its pass writes.

use super::frame_steps::depth_state;
use crate::case::{Abort, Handle, PlaneTexture};
use crate::degradation::Degradation;
use crate::render::{
    AttachmentPlace, ColorState, MeshPipelineSpec, PassColor, PassDepth, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, StageFunction, TargetShape, TargetSpec,
    TessellationState, VertexLayout, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{Over, TextureRequest};
use crate::transcript::{Element, Value};
use crate::values::{LoadAction, MultisampleDepthResolveFilter, SamplePosition, StoreAction};
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{
    CompareFunction, DepthClipMode, PixelFormat, PrimitiveTopologyClass, PrimitiveType,
    TessellationFactorStepFunction, TextureType, TextureUsage,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("depth-at-custom-positions", depth_at_positions),
        Scene::new("depth-resolved-at-custom-positions", depth_resolved),
        Scene::new("depth-ranges-past-the-viewport", ranges),
        // Row: none, core Metal
        Scene::new("depth-range-wholly-past-one", range_past_one),
        Scene::new("color-fetched-from-a-level-slice-or-plane", fetched)
            .announcing(&[Degradation::UnorderedFetchWithinDraw]),
        Scene::new("color-fetched-from-a-cubes-face", fetched_face)
            .announcing(&[Degradation::UnorderedFetchWithinDraw]),
        Scene::new("interpolated-at-samples-of-custom-positions", at_samples)
            .announcing(&[Degradation::DeviceInterpolation]),
        Scene::new("eight-colors-one-of-two-planes", eight_colors),
        Scene::new("attachments-read-beside-their-draws", read_beside),
        Scene::new("target-read-through-a-texture-buffer", read_as_rows),
        Scene::new(
            "target-over-shared-bytes-read-beside-its-draws",
            read_shared,
        )
        .announcing(&[Degradation::PlaneSampleConversion]),
        Scene::new("extended-range-srgb-target-cleared", xr_cleared),
        Scene::new("states-amplified-or-stepped-for-commands", states),
    ]
}

pub(super) const FIXTURE: &str = "shader_programs/attachment_texels";
const COLOR: PixelFormat = PixelFormat::RGBA16Float;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;
const SIZE: [u32; 2] = [16, 8];

const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];
pub(super) const LEFT: [f32; 4] = [-1.0, -1.0, 0.0, 1.0];
pub(super) const RIGHT: [f32; 4] = [0.0, -1.0, 1.0, 1.0];

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const NOTHING: [f64; 4] = [0.0; 4];
const BLUE: [f64; 4] = [0.0, 0.0, 1.0, 1.0];

const STRIP: PrimitiveType = PrimitiveType::TriangleStrip;

/// The box the vertex functions draw: its edges in clip space, its depth at the left and the right.
fn place(b: &mut Bench<'_>, edges: [f32; 4], depths: [f32; 2]) -> Result<Handle, Abort> {
    let [x0, y0, x1, y1] = edges;
    b.floats(&[x0, y0, x1, y1, depths[0], depths[1], 0.0, 0.0])
}

/// A draw of one box at `depth` in `color`.
pub(super) fn boxed(
    b: &mut Bench<'_>,
    edges: [f32; 4],
    depth: f32,
    color: [f32; 4],
) -> Result<[RenderStep; 3], Abort> {
    Ok([
        RenderStep::vertex_buffer(place(b, edges, [depth; 2])?, 0),
        RenderStep::fragment_buffer(b.floats(&color)?, 0),
        draw(STRIP, 4),
    ])
}

fn whole(pass: RenderPass) -> RenderWork {
    RenderWork::Pass(pass)
}

/// The state that draws a box in its colour, with a depth of the format `depths`.
fn plain(b: &mut Bench<'_>, depths: Option<PixelFormat>, samples: u32) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(COLOR))];
    let spec = RenderPipelineSpec::new("at_box", "at_color", &colors)
        .multisampled(samples)
        .depth_stencil(depths, None);
    b.pipeline(FIXTURE, &spec)
}

/// Four samples side by side, an eighth of a pixel from its edges and a quarter from each other.
fn apart() -> Vec<SamplePosition> {
    ([0.125, 0.375, 0.625, 0.875].into_iter())
        .map(|x| SamplePosition { x, y: 0.5 })
        .collect()
}

fn depth_at_positions(b: &mut Bench<'_>) {
    // A depth that rises by a sixteenth a pixel, then a box nearer than it past the middle of
    // pixel 5, between two samples there.
    const NEAR: f32 = 5.5 / 16.0;
    let with_positions = StoreAction::CustomSampleDepthStore;
    for (name, loaded, store, positions) in [
        ("in-one-pass", false, StoreAction::DontCare, apart()),
        ("loaded-by-a-second", true, StoreAction::Store, apart()),
        ("stored-with-its-positions", true, with_positions, apart()),
        // The device's own positions lie at the same four places across a pixel.
        ("stored-with-the-devices", true, with_positions, Vec::new()),
    ] {
        b.row(name, |b| {
            let samples = b.target(&TargetSpec::plain(COLOR, SIZE).multisampled(4))?;
            let depths = b.target(&TargetSpec::plain(DEPTH, SIZE).multisampled(4))?;
            let into = b.target(&TargetSpec::read(COLOR, SIZE))?;
            let state = RenderStep::Pipeline(plain(b, Some(DEPTH), 4)?);
            let writes = depth_state(b, CompareFunction::Always, true)?;
            let tests = depth_state(b, CompareFunction::Less, false)?;
            let mut laid = vec![
                state.clone(),
                RenderStep::DepthStencilState(writes),
                RenderStep::vertex_buffer(place(b, WHOLE, [0.0, 1.0])?, 0),
                RenderStep::fragment_buffer(b.floats(&[0.0; 4])?, 0),
                draw(STRIP, 4),
            ];
            let mut tested = vec![RenderStep::DepthStencilState(tests)];
            tested.extend(boxed(b, WHOLE, NEAR, RED)?);
            let color = PassColor::cleared(samples, NOTHING);
            let depth = PassDepth::cleared(depths, 1.0).stored(store);
            let work = match loaded {
                false => {
                    laid.extend(tested);
                    vec![whole(
                        RenderPass::clearing(vec![color.resolving(into)])
                            .with_depth(depth)
                            .at(positions.clone())
                            .drawing(laid),
                    )]
                }
                true => {
                    tested.insert(0, state);
                    let mut again = PassDepth::cleared(depths, 1.0).stored(StoreAction::DontCare);
                    again.load = LoadAction::Load;
                    let color = PassColor::loaded(samples).resolving(into);
                    vec![
                        whole(
                            RenderPass::clearing(vec![PassColor::cleared(samples, NOTHING)])
                                .with_depth(depth)
                                .at(positions.clone())
                                .drawing(laid),
                        ),
                        whole(
                            RenderPass::clearing(vec![color])
                                .with_depth(again)
                                .at(positions.clone())
                                .drawing(tested),
                        ),
                    ]
                }
            };
            b.render(&work)?;
            b.shows_texels("covered", into, SIZE, Element::F16, 4)
        });
    }
}

fn depth_resolved(b: &mut Bench<'_>) {
    // A box whose right edge lies a quarter across pixel 5: past its first sample at the pass's
    // positions, and left of the first of the device's own.
    const EDGE: f32 = 5.25 / 8.0 - 1.0;
    for (name, filter) in [
        ("sample-0", MultisampleDepthResolveFilter::Sample0),
        ("least", MultisampleDepthResolveFilter::Min),
        ("greatest", MultisampleDepthResolveFilter::Max),
    ] {
        b.row(name, |b| {
            let samples = b.target(&TargetSpec::plain(COLOR, SIZE).multisampled(4))?;
            let depths = b.target(&TargetSpec::plain(DEPTH, SIZE).multisampled(4))?;
            let into = b.target(&TargetSpec::read(COLOR, SIZE))?;
            let deep = b.target(&TargetSpec::read(DEPTH, SIZE))?;
            let writes = depth_state(b, CompareFunction::Always, true)?;
            let mut steps = vec![
                RenderStep::Pipeline(plain(b, Some(DEPTH), 4)?),
                RenderStep::DepthStencilState(writes),
            ];
            steps.extend(boxed(b, [-1.0, -1.0, EDGE, 1.0], 0.25, RED)?);
            let color = PassColor::cleared(samples, NOTHING).resolving(into);
            b.render(&[whole(
                RenderPass::clearing(vec![color])
                    .with_depth(PassDepth::cleared(depths, 1.0).resolving(deep, filter))
                    .at(apart())
                    .drawing(steps),
            )])?;
            b.shows_texels("covered", into, SIZE, Element::F16, 4)?;
            b.shows_texels("depth", deep, SIZE, Element::F32, 1)
        });
    }
}

fn ranges(b: &mut Bench<'_>) {
    let [width, height] = SIZE.map(f64::from);
    let within = |origin: f64, size: f64, depth: [f64; 2]| ViewportRect {
        origin: [origin, 0.0],
        size: [size, height],
        depth,
    };
    // Four boxes side by side, one below the near plane, two between the planes and one past the
    // far plane, whose depths the clamp leaves at the range's ends.
    b.row("clamped-past-one", |b| {
        let depth = b.target(&TargetSpec::read(DEPTH, SIZE))?;
        let into = b.target(&TargetSpec::read(COLOR, SIZE))?;
        let mut steps = vec![
            RenderStep::Pipeline(plain(b, Some(DEPTH), 1)?),
            RenderStep::DepthStencilState(depth_state(b, CompareFunction::Always, true)?),
            RenderStep::Viewport(within(0.0, width, [0.25, 1.25])),
            RenderStep::DepthClip(DepthClipMode::Clamp),
        ];
        for (at, depth) in (0u8..).zip([-0.5, 0.25, 0.875, 1.5]) {
            let x = -1.0 + 0.5 * f32::from(at);
            steps.extend(boxed(b, [x, -1.0, x + 0.5, 1.0], depth, RED)?);
        }
        b.render(&[whole(
            RenderPass::clearing(vec![PassColor::cleared(into, NOTHING)])
                .with_depth(PassDepth::cleared(depth, 0.5))
                .drawing(steps),
        )])?;
        b.shows_texels("drawn", into, SIZE, Element::F16, 4)?;
        b.shows_texels("depth", depth, SIZE, Element::F32, 1)
    });
    let half = width / 2.0;
    for (name, viewports) in [
        (
            "two-ranges",
            [
                within(0.0, half, [0.0, 1.5]),
                within(half, half, [0.5, 1.0]),
            ],
        ),
        (
            "two-directions",
            [
                within(0.0, half, [0.0, 1.0]),
                within(width, -half, [0.0, 1.0]),
            ],
        ),
    ] {
        b.row(name, |b| {
            let depth = b.target(&TargetSpec::read(DEPTH, SIZE))?;
            let into = b.target(&TargetSpec::read(COLOR, SIZE))?;
            let colors = [Some(ColorState::new(COLOR))];
            let spec = RenderPipelineSpec::new("at_viewport", "at_color", &colors)
                .topology_class(PrimitiveTopologyClass::Triangle)
                .depth_stencil(Some(DEPTH), None);
            let state = b.pipeline(FIXTURE, &spec)?;
            // Three quarters of each viewport, from its left edge.
            let steps = vec![
                RenderStep::Pipeline(state),
                RenderStep::DepthStencilState(depth_state(b, CompareFunction::Always, true)?),
                RenderStep::Viewports(viewports.to_vec()),
                RenderStep::vertex_buffer(place(b, [-1.0, -1.0, 0.5, 1.0], [0.5; 2])?, 0),
                RenderStep::fragment_buffer(b.floats(&RED)?, 0),
                RenderStep::Draw {
                    primitive: STRIP,
                    first: 0,
                    count: 4,
                    instances: 2,
                },
            ];
            b.render(&[whole(
                RenderPass::clearing(vec![PassColor::cleared(into, NOTHING)])
                    .with_depth(PassDepth::cleared(depth, 0.125))
                    .drawing(steps),
            )])?;
            b.shows_texels("drawn", into, SIZE, Element::F16, 4)?;
            b.shows_texels("depth", depth, SIZE, Element::F32, 1)
        });
    }
}

/// A box at one depth through a viewport of the range `[1.25, 1.75]`, whose depths the clamp leaves
/// at one value; `rfb_position` stores the position each fragment reads.
fn range_past_one(b: &mut Bench<'_>) {
    const WIDE: PixelFormat = PixelFormat::RGBA32Float;
    b.row("clamped", |b| {
        let depth = b.target(&TargetSpec::read(DEPTH, SIZE))?;
        let into = b.target(&TargetSpec::read(WIDE, SIZE))?;
        let colors = [Some(ColorState::new(WIDE))];
        let spec = RenderPipelineSpec::new("rfb_span", "rfb_position", &colors)
            .depth_stencil(Some(DEPTH), None);
        let mut viewport = ViewportRect::new([0.0; 2], SIZE.map(f64::from));
        viewport.depth = [1.25, 1.75];
        let steps = vec![
            RenderStep::Pipeline(b.pipeline("rfb_viewports", &spec)?),
            RenderStep::DepthStencilState(depth_state(b, CompareFunction::Always, true)?),
            RenderStep::Viewport(viewport),
            RenderStep::DepthClip(DepthClipMode::Clamp),
            RenderStep::vertex_buffer(b.floats(&[-0.5, 0.5, 0.25, 0.25])?, 0),
            draw(STRIP, 4),
        ];
        b.render(&[whole(
            RenderPass::clearing(vec![PassColor::cleared(into, NOTHING)])
                .with_depth(PassDepth::cleared(depth, 0.5))
                .drawing(steps),
        )])?;
        b.shows_texels("position", into, SIZE, Element::F32, 4)?;
        b.shows_texels("depth", depth, SIZE, Element::F32, 1)
    });
}

/// One row of a fetch: the texture's shape, the part its first pass and its last passes render, and
/// the part each is shown by with that part's size.
struct FetchedRow {
    name: &'static str,
    shape: TargetShape,
    parts: [(AttachmentPlace, ReadAt, [u32; 2]); 2],
}

fn fetched(b: &mut Bench<'_>) {
    type Placed = fn(u32) -> AttachmentPlace;
    let places: [(_, _, Placed); 3] = [
        ("level", TargetShape::chain(2), AttachmentPlace::level),
        ("slice", TargetShape::array(2), AttachmentPlace::slice),
        ("plane", TargetShape::volume(2), AttachmentPlace::plane),
    ];
    for (name, shape, placed) in places {
        let part = |at| {
            let (read, size) = match name {
                "level" => (ReadAt::new(at, 0), TargetShape::level_size(SIZE, at)),
                "slice" => (ReadAt::new(0, at), SIZE),
                _ => (ReadAt::depth_plane(at), SIZE),
            };
            (placed(at), read, size)
        };
        let parts = [part(0), part(1)];
        fetched_row(b, &FetchedRow { name, shape, parts });
    }
}

fn fetched_face(b: &mut Bench<'_>) {
    let cube = TargetShape {
        texture_type: TextureType::Cube,
        levels: 2,
        array_length: 1,
        depth: 1,
    };
    // The face the draw's pass renders beside another of its level.
    for (name, level, [other, face]) in [
        ("first-face", 0, [1, 0]),
        ("last-face", 0, [4, 5]),
        ("third-face-of-level-1", 1, [0, 2]),
    ] {
        let part = |slice| {
            let place = AttachmentPlace {
                level,
                ..AttachmentPlace::slice(slice)
            };
            let size = TargetShape::level_size([SIZE[0]; 2], level);
            (place, ReadAt::new(level, slice), size)
        };
        let parts = [part(other), part(face)];
        let shape = cube;
        fetched_row(b, &FetchedRow { name, shape, parts });
    }
}

/// Clears the row's two parts, then loads the second and draws the left half of it, each pixel from
/// the colour under it, and shows both.
fn fetched_row(b: &mut Bench<'_>, row: &FetchedRow) {
    let &FetchedRow { name, shape, parts } = row;
    b.row(name, |b| {
        let size = match shape.texture_type {
            TextureType::Cube => [SIZE[0]; 2],
            _ => SIZE,
        };
        let texture = b.target(&TargetSpec::read(COLOR, size).shaped(shape))?;
        let colors = [Some(ColorState::new(COLOR))];
        let spec = RenderPipelineSpec::new("at_box", "at_fetched", &colors);
        let mut steps = vec![RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?)];
        steps.extend(boxed(b, LEFT, 0.5, RED)?);
        let [first, second] = parts;
        let laid = |(place, ..): (AttachmentPlace, ReadAt, [u32; 2]), color| {
            whole(RenderPass::clearing(vec![PassColor::cleared(
                texture, color,
            )
            .placed(place)]))
        };
        let color = PassColor::loaded(texture).placed(second.0);
        b.render(&[
            laid(first, BLUE),
            laid(second, [0.25, 0.5, 0.75, 0.0]),
            whole(RenderPass::clearing(vec![color]).drawing(steps)),
        ])?;
        for (at, (_, read, size)) in parts.into_iter().enumerate() {
            let texels = b.texels_at(texture, (read, Plane::Whole), size, Element::F16, 4)?;
            b.shows(&format!("{name}-{at}"), texels, Element::F16, 4 * size[0]);
        }
        Ok(())
    });
}

fn at_samples(b: &mut Bench<'_>) {
    // The first two samples lie a quarter and three quarters across their pixel, or the other way,
    // and the first of the two behind a mesh function.
    for (name, first, second, meshed) in [
        ("near-first", 0.25, 0.75, false),
        ("far-first", 0.75, 0.25, false),
        ("a-mesh", 0.25, 0.75, true),
    ] {
        b.row(name, |b| {
            let samples = b.target(&TargetSpec::plain(COLOR, SIZE).multisampled(4))?;
            let into = b.target(&TargetSpec::read(COLOR, SIZE))?;
            let place = place(b, WHOLE, [0.5; 2])?;
            let steps = if meshed {
                let of = StageFunction::named;
                let colors = [ColorState::new(COLOR)];
                let spec = MeshPipelineSpec::new(of("at_mesh"), of("at_samples"), &colors)
                    .over(4, None, None);
                // The colour the mesh function reads, which the fragment function takes no part of.
                let read = b.target(&TargetSpec::read(COLOR, SIZE))?;
                let cleared = PassColor::cleared(read, NOTHING);
                b.render(&[whole(RenderPass::clearing(vec![cleared]))])?;
                vec![
                    RenderStep::Pipeline(b.mesh_pipeline_of(FIXTURE, &spec)?),
                    RenderStep::MeshTexture {
                        texture: read,
                        index: 0,
                    },
                    RenderStep::MeshBuffer {
                        buffer: place,
                        offset: 0,
                        index: 0,
                    },
                    RenderStep::DrawMeshThreadgroups {
                        groups: [1; 3],
                        mesh: [4, 1, 1],
                    },
                ]
            } else {
                let colors = [Some(ColorState::new(COLOR))];
                let spec = RenderPipelineSpec::new("at_box", "at_samples", &colors).multisampled(4);
                vec![
                    RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
                    RenderStep::vertex_buffer(place, 0),
                    draw(STRIP, 4),
                ]
            };
            let positions = [first, second, 0.25, 0.75].map(|x| SamplePosition { x, y: 0.5 });
            let color = PassColor::cleared(samples, NOTHING).resolving(into);
            b.render(&[whole(
                RenderPass::clearing(vec![color])
                    .at(positions.to_vec())
                    .drawing(steps),
            )])?;
            b.shows_texels("sixty-fourths", into, SIZE, Element::F16, 4)
        });
    }
}

fn read_beside(b: &mut Bench<'_>) {
    // The function reads texel (0, 0), and the mesh covers the right half.
    for (name, launched) in [("an-object-function", true), ("a-mesh-function", false)] {
        b.row(name, |b| {
            let into = b.target(&TargetSpec::read(COLOR, SIZE))?;
            let colors = [ColorState::new(COLOR)];
            let of = StageFunction::named;
            let (state, texture, mesh) = match launched {
                true => (
                    MeshPipelineSpec::new(of("at_launched"), of("at_meshed"), &colors)
                        .launched_by(of("at_object")),
                    RenderStep::ObjectTexture {
                        texture: into,
                        index: 0,
                    },
                    RenderStep::DrawObjectThreadgroups {
                        groups: [1; 3],
                        object: [1; 3],
                        mesh: [4, 1, 1],
                    },
                ),
                false => (
                    MeshPipelineSpec::new(of("at_mesh"), of("at_meshed"), &colors),
                    RenderStep::MeshTexture {
                        texture: into,
                        index: 0,
                    },
                    RenderStep::DrawMeshThreadgroups {
                        groups: [1; 3],
                        mesh: [4, 1, 1],
                    },
                ),
            };
            let steps = vec![
                RenderStep::Pipeline(b.mesh_pipeline_of(FIXTURE, &state)?),
                texture,
                RenderStep::MeshBuffer {
                    buffer: place(b, RIGHT, [0.5; 2])?,
                    offset: 0,
                    index: 0,
                },
                mesh,
            ];
            let color = PassColor::cleared(into, [0.25, 0.5, 0.75, 1.0]);
            b.render(&[
                whole(RenderPass::clearing(vec![color])),
                whole(RenderPass::clearing(vec![PassColor::loaded(into)]).drawing(steps)),
            ])?;
            b.shows_texels("drawn", into, SIZE, Element::F16, 4)
        });
    }
    // The draw covers the right half, beside a depth, and its function reads the left one, which no
    // draw of the pass covers.
    b.row("a-fragment-function", |b| {
        let target = b.target(&TargetSpec::read(COLOR, SIZE))?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let colors = [Some(ColorState::new(COLOR))];
        let spec =
            RenderPipelineSpec::new("at_box", "at_texel", &colors).depth_stencil(Some(DEPTH), None);
        let mut steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::FragmentTexture {
                texture: target,
                index: 0,
            },
        ];
        steps.extend(boxed(b, RIGHT, 0.5, RED)?);
        let depth = PassDepth::cleared(depth, 1.0).stored(StoreAction::DontCare);
        let color = PassColor::cleared(target, [0.25, 0.5, 0.75, 0.0]);
        b.render(&[
            whole(RenderPass::clearing(vec![color])),
            whole(
                RenderPass::clearing(vec![PassColor::loaded(target)])
                    .with_depth(depth)
                    .drawing(steps),
            ),
        ])?;
        b.shows_texels("drawn", target, SIZE, Element::F16, 4)
    });
    // The pass renders the second plane and the fragment reads the first.
    b.row("another-plane", |b| {
        let texture = b.target(&TargetSpec::read(COLOR, SIZE).shaped(TargetShape::volume(2)))?;
        let colors = [Some(ColorState::new(COLOR))];
        let spec = RenderPipelineSpec::new("at_box", "at_plane", &colors);
        let mut steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::FragmentTexture { texture, index: 0 },
        ];
        steps.extend(boxed(b, LEFT, 0.5, RED)?);
        let of = |at, color| PassColor::cleared(texture, color).placed(AttachmentPlace::plane(at));
        let color = PassColor::loaded(texture).placed(AttachmentPlace::plane(1));
        b.render(&[
            whole(RenderPass::clearing(vec![of(0, [0.25, 0.5, 0.75, 0.0])])),
            whole(RenderPass::clearing(vec![of(1, BLUE)])),
            whole(RenderPass::clearing(vec![color]).drawing(steps)),
        ])?;
        for at in 0..2 {
            let place = (ReadAt::depth_plane(at), Plane::Whole);
            let texels = b.texels_at(texture, place, SIZE, Element::F16, 4)?;
            b.shows(&format!("plane-{at}"), texels, Element::F16, 4 * SIZE[0]);
        }
        Ok(())
    });
}

/// The draw covers the left half of a target over a buffer, and its function reads the right half,
/// which no draw of the pass covers, through a texture buffer over the same bytes.
fn read_as_rows(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    /// Texels a row holds in the buffer, more than the target's sixteen.
    const ROW: u32 = 64;
    b.row("a-draw", |b| {
        let texels: Vec<u32> = (0..ROW * SIZE[1])
            .map(|at| at.wrapping_mul(0x0101_0701))
            .collect();
        let bytes = b.words(&texels)?;
        let mut request = TextureRequest::read_2d(FORMAT.as_raw(), SIZE[0], SIZE[1])
            .used(TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET);
        request.over = Some(Over::Buffer {
            buffer: bytes,
            offset: 0,
            bytes_per_row: u64::from(4 * ROW),
        });
        let target = b.texture(&request)?;
        let count = ROW * SIZE[1];
        let rows = b.texture(&TextureRequest::texel_buffer(
            FORMAT.as_raw(),
            count,
            bytes,
            0,
            u64::from(4 * count),
        ))?;
        let reads = b.library("shader_programs/device_ends")?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::of(
            StageFunction::named("at_box"),
            Some(StageFunction::of(reads, "de_row")),
            &colors,
        );
        let steps = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::FragmentTexture {
                texture: rows,
                index: 0,
            },
            RenderStep::vertex_buffer(place(b, LEFT, [0.5; 2])?, 0),
            RenderStep::fragment_buffer(b.words(&[ROW])?, 0),
            draw(STRIP, 4),
        ];
        let color = PassColor::loaded(target);
        b.render(&[whole(RenderPass::clearing(vec![color]).drawing(steps))])?;
        let held = b.read(bytes, 4 * count as usize)?;
        b.shows("rows", held, Element::U8, 4 * ROW);
        Ok(())
    });
}

/// The draw covers the right half of its target, and its function reads the left one, which no draw
/// of the pass covers.
fn read_shared(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    b.row("over-a-buffer-beside-a-depth", |b| {
        const PITCH: u32 = 256;
        let texels: Vec<u32> = (0..PITCH / 4 * SIZE[1])
            .map(|at| 0xff00_0000 | (at * 0x0003_0201))
            .collect();
        let bytes = b.words(&texels)?;
        let mut request = TextureRequest::read_2d(FORMAT.as_raw(), SIZE[0], SIZE[1])
            .used(TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET);
        request.over = Some(Over::Buffer {
            buffer: bytes,
            offset: 0,
            bytes_per_row: u64::from(PITCH),
        });
        let target = b.texture(&request)?;
        let depth = b.target(&TargetSpec::plain(DEPTH, SIZE))?;
        let depth = PassDepth::cleared(depth, 1.0).stored(StoreAction::DontCare);
        let steps = read_left(b, target, &[FORMAT], Some(DEPTH))?;
        b.render(&[whole(
            RenderPass::clearing(vec![PassColor::loaded(target)])
                .with_depth(depth)
                .drawing(steps),
        )])?;
        let held = b.read(bytes, (PITCH * SIZE[1]) as usize)?;
        b.shows("rows", held, Element::U8, PITCH);
        Ok(())
    });
    // White at the left and black at the right, both exact codes.
    b.row("of-two-planes", |b| {
        const FORMAT: PixelFormat = PixelFormat::RGB84202P;
        const PITCH: u32 = 64;
        let luma = PITCH * SIZE[1];
        let codes: Vec<u8> = (0..luma + luma / 2)
            .map(|at| match (at < luma, at % PITCH) {
                (true, 0..8) => 255,
                (true, _) => 0,
                (false, _) => 128,
            })
            .collect();
        let bytes = b.buffer(&codes)?;
        let target = b.plane_target(
            bytes,
            &PlaneTexture {
                ostype: Some(*b"420f"),
                format: FORMAT.as_raw(),
                size: SIZE,
                plane: 0,
                planes: [(0, u64::from(PITCH)), (u64::from(luma), u64::from(PITCH))],
                conversion: Some((YCbCrRange::Full, YCbCrMatrix::Bt601)),
            },
        )?;
        let steps = read_left(b, target, &[FORMAT], None)?;
        b.render(&[whole(
            RenderPass::clearing(vec![PassColor::loaded(target)]).drawing(steps),
        )])?;
        b.shows_surface("codes", target, PITCH)
    });
}

/// The steps of a draw of `target`'s right half in the colours of its left one, in a pass of
/// attachments of `formats`.
pub(super) fn read_left(
    b: &mut Bench<'_>,
    target: Handle,
    formats: &[PixelFormat],
    depth: Option<PixelFormat>,
) -> Result<Vec<RenderStep>, Abort> {
    let colors: Vec<_> = (formats.iter())
        .map(|&format| Some(ColorState::new(format)))
        .collect();
    let spec = RenderPipelineSpec::new("at_box", "at_texel", &colors).depth_stencil(depth, None);
    let mut steps = vec![
        RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
        RenderStep::FragmentTexture {
            texture: target,
            index: 0,
        },
    ];
    steps.extend(boxed(b, RIGHT, 0.5, [0.0; 4])?);
    Ok(steps)
}

fn xr_cleared(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::BGRA10XRSRGB;
    b.row("resolved", |b| {
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let samples = b.target(&TargetSpec::plain(FORMAT, SIZE).multisampled(4))?;
        let color = PassColor::cleared(samples, [0.0, 1.0, 0.0, 1.0]).resolving(target);
        b.render(&[whole(RenderPass::clearing(vec![color]))])?;
        b.shows_texels("codes", target, SIZE, Element::U16, 4)
    });
    b.row("cleared", |b| {
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let color = PassColor::cleared(target, [0.0, 1.0, 0.0, 1.0]);
        b.render(&[whole(RenderPass::clearing(vec![color]))])?;
        b.shows_texels("codes", target, SIZE, Element::U16, 4)
    });
    b.row("drawn-over", |b| {
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("at_box", "at_color", &colors);
        let mut steps = vec![RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?)];
        steps.extend(boxed(b, LEFT, 0.5, RED)?);
        let color = PassColor::cleared(target, [0.0, 1.0, 0.0, 1.0]);
        b.render(&[whole(RenderPass::clearing(vec![color]).drawing(steps))])?;
        b.shows_texels("codes", target, SIZE, Element::U16, 4)
    });
}

fn eight_colors(b: &mut Bench<'_>) {
    b.row("cleared", |b| {
        let mut colors = Vec::new();
        for at in 0..8u8 {
            let format = match at {
                0 => PixelFormat::RGB10A82PXR10,
                _ => COLOR,
            };
            let target = b.target(&TargetSpec::read(format, SIZE))?;
            let level = f64::from(at) / 8.0;
            colors.push(PassColor::cleared(target, [level, 1.0 - level, 0.5, 1.0]));
        }
        let targets: Vec<Handle> = colors.iter().filter_map(|color| color.texture).collect();
        b.render(&[whole(RenderPass::clearing(colors))])?;
        for (at, target) in targets.into_iter().enumerate().skip(1) {
            b.shows_texels(&format!("color-{at}"), target, SIZE, Element::F16, 4)?;
        }
        Ok(())
    });
}

fn states(b: &mut Bench<'_>) {
    b.row("a-mesh-of-two-views", |b| {
        let view = StageFunction::of(
            b.library("examples/mesh_member_reads")?,
            "mesh_member_reads_view",
        );
        let mesh = StageFunction::named("mesh_amplified");
        let colors = [ColorState::new(PixelFormat::RGBA32Uint)];
        let spec = MeshPipelineSpec::new(mesh, view, &colors).amplified(2);
        b.mesh_pipeline_of("mesh_amplified", &spec)?;
        b.shows_value("made", Value::Bool(true));
        Ok(())
    });
    let stepped = |step| TessellationState::new().stepping(step);
    for (name, state) in [
        (
            "patches-stepped-by-instance",
            stepped(TessellationFactorStepFunction::PerInstance),
        ),
        (
            "patches-stepped-by-patch-and-instance",
            stepped(TessellationFactorStepFunction::PerPatchAndPerInstance),
        ),
    ] {
        b.row(name, |b| {
            let vertex = StageFunction::named("draw_bases_after_tessellation");
            let layout = VertexLayout::new(&[], &[]);
            let spec = RenderPipelineSpec::tessellating(vertex, layout, state);
            b.pipeline("tess_draw_bases", &spec.for_indirect_commands())?;
            b.shows_value("made", Value::Bool(true));
            Ok(())
        });
    }
}

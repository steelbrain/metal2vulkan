//! Frames as a small game and a picture editor build them, each of several kinds of draw in one pass or
//! of several kernels before one.
//!
//! - `scene-drawn-in-two-viewports`: ground in strips parted by the restart index, leaves cut out by a
//!   discard, a sky at the far plane, and mist that reads the depth of the pass before, each half of the
//!   screen a view of its own.
//! - `scene-seen-through-a-gate`: a gate marked in the stencil, the depth behind it put back to the far
//!   plane, a second scene drawn there, and the gate's own depth laid over it.
//! - `pieces-sorted-by-kernels-then-painted`: a sort in fifteen dispatches, each over what the last one
//!   left, and the pieces drawn in its order with no depth.
//! - `codes-counted-then-spread-out`: a picture's codes counted by atomics, the counts summed into a
//!   curve, and the picture drawn through it.
//! - `frame-drawn-in-nine-parts`: a window's frame whose corners keep their size and whose sides and
//!   middle are drawn larger as it grows.
//!
//! Every number is an integer or a code of an 8-bit channel, and every depth a multiple of one in 64. The
//! ground's slanted edges pass every pixel's centre by a 32nd of a pixel or more, so no answer rests on
//! how a GPU rounds.
//!
//! # Why this family is safe
//!
//! No kernel runs over more than 512 threads, none loops over more than 256 words, twice, and each
//! word it writes is one of its arguments' own. A pass draws fewer than a hundred triangles.

use super::compositor_frames::run;
use super::frame_steps::depth_state;
use super::frame_targets::pass;
use super::gpu_frames::{bytes_of, colored, rectangles, shown};
use super::surface_composites::{read, window, FORMAT, LENGTH, ROW, SIZE};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, PassDepth, PassStencil, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, TargetSpec, ViewportRect,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    ColorWriteMask, CompareFunction, IndexType, PixelFormat, PrimitiveType, StencilOperation,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("scene-drawn-in-two-viewports", viewports),
        Scene::new("scene-seen-through-a-gate", gate),
        Scene::new("pieces-sorted-by-kernels-then-painted", sorted),
        Scene::new("codes-counted-then-spread-out", counted),
        Scene::new("frame-drawn-in-nine-parts", nine_parts),
    ]
}

const FIXTURE: &str = "scene_feeds";

/// A state of two of the fixture's functions over `FORMAT`, `mask`'s channels, and over `depth` and
/// `stencil`.
fn drawn_by(
    b: &mut Bench<'_>,
    (vertex, fragment): (&str, &str),
    mask: ColorWriteMask,
    depth: Option<PixelFormat>,
    stencil: Option<PixelFormat>,
) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT).masked(mask))];
    let spec = RenderPipelineSpec::new(vertex, fragment, &colors).depth_stencil(depth, stencil);
    b.pipeline(FIXTURE, &spec)
}

/// The width and the height of a view, how far to the right it draws, and a word of nothing.
fn screen_of(b: &mut Bench<'_>, [width, height]: [u32; 2], right: i32) -> Result<Handle, Abort> {
    b.floats(&[width as f32, height as f32, right as f32, 0.0])
}

/// The words of a piece: its place, its size, its colour's number and its distance in 64ths.
fn piece([x, y]: [i32; 2], [width, height]: [i32; 2], color: u32, far: i32) -> [i32; 6] {
    [x, y, width, height, colored(color), far]
}

/// Two hills, one behind the other: a strip each in one buffer of points and one of indices, with the
/// restart index between them.
struct Ground {
    points: Handle,
    indices: Handle,
    count: u32,
}

impl Ground {
    /// From 16 pixels left of the screen on, a point of the crest every four. Two neighbours differ by an
    /// odd number of pixels or by none, so that the slope between them meets no pixel's centre.
    const CRESTS: [([i32; 17], i32, u32); 2] = [
        ([6, 5, 4, 7, 6, 3, 4, 5, 8, 7, 4, 3, 6, 7, 4, 5, 6], 48, 9),
        (
            [11, 12, 9, 10, 13, 12, 9, 8, 11, 12, 13, 10, 9, 12, 11, 8, 9],
            24,
            28,
        ),
    ];

    fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        let mut points = Vec::new();
        let mut indices: Vec<u8> = Vec::new();
        let mut count = 0;
        for (strip, (crest, far, color)) in Self::CRESTS.into_iter().enumerate() {
            if strip > 0 {
                indices.extend(u16::MAX.to_le_bytes());
                count += 1;
            }
            for (at, top) in crest.into_iter().enumerate() {
                for y in [top as f32 + 0.25, 16.0] {
                    indices.extend((points.len() as u16 / 16).to_le_bytes());
                    count += 1;
                    let x = 4.0 * at as f32 - 16.0;
                    let point = [x, y, far as f32 / 64.0].map(f32::to_le_bytes);
                    points.extend(point.as_flattened());
                    points.extend(colored(color + at as u32 % 3).to_le_bytes());
                }
            }
        }
        Ok(Self {
            points: b.buffer(&points)?,
            indices: b.buffer(&indices)?,
            count,
        })
    }

    /// The steps that draw it through `pipeline`.
    fn steps(&self, pipeline: Handle, screen: Handle) -> [RenderStep; 4] {
        [
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(self.points, 0),
            RenderStep::vertex_buffer(screen, 1),
            RenderStep::DrawIndexedPlain {
                primitive: PrimitiveType::TriangleStrip,
                count: self.count,
                index_type: IndexType::UInt16,
                indices: self.indices,
                offset: 0,
            },
        ]
    }
}

/// The steps that draw `pieces` through `pipeline`.
fn pieces(
    b: &mut Bench<'_>,
    pipeline: Handle,
    screen: Handle,
    pieces: &[[i32; 6]],
) -> Result<[RenderStep; 4], Abort> {
    Ok([
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(b.buffer(&bytes_of(pieces.as_flattened()))?, 0),
        RenderStep::vertex_buffer(screen, 1),
        rectangles(pieces.len() as u32),
    ])
}

/// The steps that cover the screen at `z` in the colour of number `color` through `pipeline`.
fn covered(
    b: &mut Bench<'_>,
    pipeline: Handle,
    z: f32,
    color: u32,
) -> Result<[RenderStep; 4], Abort> {
    Ok([
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(b.floats(&[z])?, 0),
        RenderStep::vertex_buffer(b.buffer(&bytes_of(&[colored(color)]))?, 1),
        draw(PrimitiveType::Triangle, 6),
    ])
}

fn viewports(b: &mut Bench<'_>) {
    const DEPTH: PixelFormat = PixelFormat::Depth32Float;
    /// A view: half the screen.
    const VIEW: [u32; 2] = [SIZE[0] / 2, SIZE[1]];
    b.row("four-frames", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let depth = b.target(&TargetSpec::read(DEPTH, SIZE))?;
        let every = ColorWriteMask::ALL;
        let ground = Ground::new(b)?;
        let solid = drawn_by(b, ("sfd_ground", "sfd_color"), every, Some(DEPTH), None)?;
        let leaf = drawn_by(b, ("sfd_piece", "sfd_leaf"), every, Some(DEPTH), None)?;
        let sky = drawn_by(b, ("sfd_whole", "sfd_color"), every, Some(DEPTH), None)?;
        let mist = drawn_by(b, ("sfd_piece", "sfd_mist"), every, None, None)?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        let farthest = depth_state(b, CompareFunction::LessEqual, false)?;
        let mut frames = Vec::new();
        for frame in 0..4i32 {
            let mut scene = Vec::new();
            let mut over = Vec::new();
            // The second view looks from three pixels further to the right.
            for (view, right) in [(0, 2 * frame), (1, 2 * frame - 3)] {
                let origin = [f64::from(view * VIEW[0]), 0.0];
                let viewport = RenderStep::Viewport(ViewportRect::new(origin, VIEW.map(f64::from)));
                let seen = screen_of(b, VIEW, right)?;
                scene.extend([viewport.clone(), RenderStep::DepthStencilState(nearer)]);
                scene.extend(ground.steps(solid, seen));
                let leaves = [
                    piece([1, 2], [6, 7], 12, 40),
                    piece([5, 4], [7, 9], 8, 16),
                    piece([-6, 6], [5, 8], 4, 32),
                ];
                scene.extend(pieces(b, leaf, seen, &leaves)?);
                scene.push(RenderStep::DepthStencilState(farthest));
                scene.extend(covered(b, sky, 1.0, 48 + 5 * view)?);
                over.push(viewport);
                let banks = [
                    piece([-4, 9], [14, 4], 51, 28),
                    piece([3, 1], [9, 5], 60, 44),
                ];
                over.extend(pieces(b, mist, seen, &banks)?);
            }
            over.insert(
                0,
                RenderStep::FragmentTexture {
                    texture: depth,
                    index: 0,
                },
            );
            let left = b.zeroed(LENGTH)?;
            let cleared = PassColor::cleared(screen, [1.0, 0.0, 1.0, 1.0]);
            let kept = PassDepth::cleared(depth, 1.0).stored(StoreAction::Store);
            let work = vec![
                pass(vec![cleared], Some(kept), scene),
                pass(vec![PassColor::loaded(screen)], None, over),
                read(screen, left),
            ];
            frames.push((work, left));
        }
        run(b, frames)
    });
}

fn gate(b: &mut Bench<'_>) {
    const HELD: PixelFormat = PixelFormat::Depth32FloatStencil8;
    /// The gate's distance.
    const FAR: i32 = 32;
    b.row("three-frames", |b| {
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let held = b.target(&TargetSpec::plain(HELD, SIZE))?;
        let (every, none) = (ColorWriteMask::ALL, ColorWriteMask::NONE);
        let mut states = |functions, mask| drawn_by(b, functions, mask, Some(HELD), Some(HELD));
        let solid = states(("sfd_ground", "sfd_color"), every)?;
        let cover = states(("sfd_whole", "sfd_color"), every)?;
        let block = states(("sfd_piece", "sfd_color"), every)?;
        let marked = states(("sfd_piece", "sfd_color"), none)?;
        let ground = Ground::new(b)?;
        let nearer = depth_state(b, CompareFunction::Less, true)?;
        // What a draw asks of the stencil and of the depth, whether it writes the depth, and what it
        // leaves in the stencil where it passes both.
        let mut asks = |stencil, depth, writes, leaves| {
            let mut state = DepthStencilDescriptor::default();
            state.depth_compare_function = depth;
            state.depth_write_enabled = writes;
            for face in [&mut state.front_face_stencil, &mut state.back_face_stencil] {
                face.stencil_compare_function = stencil;
                face.depth_stencil_pass_operation = leaves;
            }
            b.depth_state(&state)
        };
        use CompareFunction::{Always, Equal, Less};
        use StencilOperation::{Keep, Replace, Zero};
        let marks = asks(Always, Less, false, Replace)?;
        let opens = asks(Equal, Always, true, Keep)?;
        let inside = asks(Equal, Less, true, Keep)?;
        let shuts = asks(Equal, Always, true, Zero)?;
        let mut frames = Vec::new();
        for frame in 0..3i32 {
            let outer = screen_of(b, SIZE, frame)?;
            let inner = screen_of(b, SIZE, 7 - 3 * frame)?;
            // Its lower part stands behind the nearer hill.
            let opening = [piece([6 + 5 * frame, 1], [11, 13], 0, FAR)];
            let mut steps = vec![
                RenderStep::StencilReference(1),
                RenderStep::DepthStencilState(nearer),
            ];
            steps.extend(ground.steps(solid, outer));
            steps.push(RenderStep::DepthStencilState(marks));
            steps.extend(pieces(b, marked, outer, &opening)?);
            steps.push(RenderStep::DepthStencilState(opens));
            steps.extend(covered(b, cover, 1.0, 35)?);
            steps.push(RenderStep::DepthStencilState(inside));
            steps.extend(ground.steps(solid, inner));
            steps.extend(pieces(b, block, inner, &[piece([4, 3], [9, 6], 63, 52)])?);
            steps.push(RenderStep::DepthStencilState(shuts));
            steps.extend(pieces(b, marked, outer, &opening)?);
            // One block behind the gate, seen beside it alone, and one before it.
            steps.push(RenderStep::DepthStencilState(nearer));
            let blocks = [
                piece([3, 2], [24, 3], 3, FAR + 4),
                piece([12, 5], [9, 3], 15, FAR - 4),
            ];
            steps.extend(pieces(b, block, outer, &blocks)?);
            let left = b.zeroed(LENGTH)?;
            let whole = RenderPass::clearing(vec![PassColor::cleared(screen, [0.0; 4])])
                .with_depth(PassDepth::cleared(held, 1.0))
                .with_stencil(PassStencil::cleared(held, 0))
                .drawing(steps);
            frames.push((vec![RenderWork::Pass(whole), read(screen, left)], left));
        }
        run(b, frames)
    });
}

/// The dispatch of `kernel` over `grid` threads.
fn over(
    kernel: Handle,
    grid: [u32; 2],
    buffers: Vec<(Handle, u64)>,
    textures: Vec<Handle>,
) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline: kernel,
        buffers,
        textures,
        grid: [grid[0], grid[1], 1],
        threads: [grid[0].min(8), grid[1].min(4), 1],
    })
}

fn sorted(b: &mut Bench<'_>) {
    const PIECES: u32 = 32;
    const BYTES: u64 = PIECES as u64 * 24;
    b.row("three-frames", |b| {
        let sorts = b.kernel(FIXTURE, "sfd_sort")?;
        let every = ColorWriteMask::ALL;
        let paints = drawn_by(b, ("sfd_piece", "sfd_color"), every, None, None)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let seen = screen_of(b, SIZE, 0)?;
        let held = b.zeroed(BYTES as usize)?;
        let mut run_steps = Vec::new();
        let mut run_length = 2;
        while run_length <= PIECES {
            let mut apart = run_length / 2;
            while apart > 0 {
                run_steps.push(b.words(&[run_length, apart])?);
                apart /= 2;
            }
            run_length *= 2;
        }
        let mut frames = Vec::new();
        let mut orders = Vec::new();
        for frame in 0..3u32 {
            let laid: Vec<i32> = (0..PIECES)
                .flat_map(|n| {
                    let at = [n * 7 % 27, n * 11 % 12].map(|side| side as i32);
                    // No two alike.
                    let far = (n * (13 + 2 * frame) + 5 * frame) % 64;
                    piece(at, [6, 5], 1 + n * 2, far as i32)
                })
                .collect();
            let order = b.zeroed(BYTES as usize)?;
            let copied = |from, into| RenderWork::CopyBuffer {
                from,
                from_offset: 0,
                into,
                into_offset: 0,
                length: BYTES,
            };
            let mut work = vec![copied(b.buffer(&bytes_of(&laid))?, held)];
            for step in &run_steps {
                let buffers = vec![(held, 0), (*step, 0)];
                work.push(over(sorts, [PIECES / 2, 1], buffers, Vec::new()));
            }
            work.push(copied(held, order));
            let steps = vec![
                RenderStep::Pipeline(paints),
                RenderStep::vertex_buffer(held, 0),
                RenderStep::vertex_buffer(seen, 1),
                rectangles(PIECES),
            ];
            let (drawn, left) = shown(b, screen, steps)?;
            work.extend(drawn);
            frames.push((work, left));
            orders.push(order);
        }
        run(b, frames)?;
        for (frame, order) in orders.into_iter().enumerate() {
            let bytes = b.read(order, BYTES as usize)?;
            b.shows(&format!("order-{frame}"), bytes, Element::I32, 6);
        }
        Ok(())
    });
}

fn counted(b: &mut Bench<'_>) {
    const COLORS: PixelFormat = PixelFormat::RGBA8Unorm;
    const CODES: u32 = 256;
    b.row("three-pictures", |b| {
        let counts = b.kernel(FIXTURE, "sfd_count")?;
        let sums = b.kernel(FIXTURE, "sfd_curve")?;
        let applies = b.kernel(FIXTURE, "sfd_apply")?;
        let every = ColorWriteMask::ALL;
        let shows = drawn_by(b, ("sfd_whole", "sfd_read"), every, None, None)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let picture = b.target(&TargetSpec::read(COLORS, SIZE))?;
        let spread = b.target(&TargetSpec::read(COLORS, SIZE).written())?;
        let counted = b.zeroed(4 * CODES as usize)?;
        let curve = b.zeroed(4 * CODES as usize)?;
        let mut frames = Vec::new();
        for frame in 0..3u32 {
            // A picture of narrow range: its codes lie in a fifth of all.
            let texels: Vec<u8> = window(40 + frame)
                .into_iter()
                .map(|code| code / 5 + 60 + 20 * frame as u8)
                .collect();
            let mut work = vec![
                RenderWork::WriteTexture {
                    from: b.buffer(&texels)?,
                    offset: 0,
                    row_pitch: ROW,
                    size: SIZE,
                    texture: picture,
                },
                RenderWork::FillBuffer {
                    buffer: counted,
                    offset: 0,
                    length: u64::from(4 * CODES),
                    value: 0,
                },
                over(counts, SIZE, vec![(counted, 0)], vec![picture]),
                over(sums, [1, 1], vec![(counted, 0), (curve, 0)], Vec::new()),
                over(applies, SIZE, vec![(curve, 0)], vec![picture, spread]),
            ];
            let mut steps = vec![RenderStep::FragmentTexture {
                texture: spread,
                index: 0,
            }];
            steps.extend(covered(b, shows, 0.0, 0)?);
            let (drawn, left) = shown(b, screen, steps)?;
            work.extend(drawn);
            frames.push((work, left));
        }
        run(b, frames)?;
        for (name, words) in [("counts", counted), ("curve", curve)] {
            let bytes = b.read(words, 4 * CODES as usize)?;
            b.shows(name, bytes, Element::U32, 16);
        }
        Ok(())
    });
}

fn nine_parts(b: &mut Bench<'_>) {
    /// The sides of the frame's picture, of its corners, and of what lies between them.
    const PICTURE: u32 = 8;
    const CORNER: i32 = 3;
    const BETWEEN: i32 = 2;
    b.row("five-sizes", |b| {
        let every = ColorWriteMask::ALL;
        let draws = drawn_by(b, ("sfd_part", "sfd_part_texel"), every, None, None)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let seen = screen_of(b, SIZE, 0)?;
        let picture = b.target(&TargetSpec::read(FORMAT, [PICTURE; 2]))?;
        let texels: Vec<i32> = (0..PICTURE * PICTURE)
            .map(|n| colored(1 + n * 27 % 63))
            .collect();
        let texels = b.buffer(&bytes_of(&texels))?;
        let mut frames = Vec::new();
        for frame in 0..5i32 {
            let mut work = Vec::new();
            if frame == 0 {
                work.push(RenderWork::WriteTexture {
                    from: texels,
                    offset: 0,
                    row_pitch: 4 * PICTURE,
                    size: [PICTURE; 2],
                    texture: picture,
                });
            }
            // How much larger what lies between the corners is, across and down.
            let larger = [1 + 3 * frame, 1 + frame];
            // The first pixel, the pixels, the first texel and the pixels a texel takes, of each third.
            let thirds = |axis: usize| {
                let middle = BETWEEN * larger[axis];
                [
                    (0, CORNER, 0, 1),
                    (CORNER, middle, CORNER, larger[axis]),
                    (CORNER + middle, CORNER, CORNER + BETWEEN, 1),
                ]
            };
            let mut parts = Vec::new();
            for (y, height, down, tall) in thirds(1) {
                for (x, width, across, wide) in thirds(0) {
                    parts.extend([1 + x, 1 + y, width, height, across, down, wide, tall]);
                }
            }
            let steps = vec![
                RenderStep::Pipeline(draws),
                RenderStep::vertex_buffer(b.buffer(&bytes_of(&parts))?, 0),
                RenderStep::vertex_buffer(seen, 1),
                RenderStep::FragmentTexture {
                    texture: picture,
                    index: 0,
                },
                rectangles(9),
            ];
            let (drawn, left) = shown(b, screen, steps)?;
            work.extend(drawn);
            frames.push((work, left));
        }
        run(b, frames)
    });
}

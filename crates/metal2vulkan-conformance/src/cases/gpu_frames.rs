//! What a program whose kernels feed its draws hands from one to the other, frame after frame: a kernel
//! writes what the next draw's vertex function, its indirect arguments or its fragments read, and the
//! next frame's kernel writes it again while the last frame is still drawn.
//!
//! - `motes-moved-by-a-kernel-and-drawn`: positions moved from one buffer into the next of three, an
//!   instance drawn for each.
//! - `boxes-kept-by-a-kernel-for-a-draw`: a list of the boxes a moving window meets and the count of them,
//!   which an indirect draw takes.
//! - `levels-made-smaller-and-larger-by-kernels`: a picture's levels made one from another, then each
//!   put over the next larger one, the way a glow is made.
//! - `colours-looked-up-in-a-cube-a-kernel-fills`: a 3D texture filled again each frame, in which a draw
//!   looks up the colours of a picture.
//!
//! Every number is an integer or a code of an 8-bit channel, and every edge lies between pixels, so no
//! answer rests on how a GPU rounds. A kernel's threads list the kept boxes in an order of their own,
//! and no two boxes overlap, so the picture is the same in each.
//!
//! # Why this family is safe
//!
//! No kernel runs over more than 512 threads or loops, no draw has more than 72 instances of a
//! rectangle, and each place a kernel writes is one of its arguments' own.

use super::compositor_frames::run;
use super::frame_targets::pass;
use super::surface_composites::{read, window, FORMAT, LENGTH, ROW, SIZE};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, RenderPipelineSpec, RenderStep, RenderWork, TargetShape,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("motes-moved-by-a-kernel-and-drawn", motes),
        Scene::new("boxes-kept-by-a-kernel-for-a-draw", boxes),
        Scene::new("levels-made-smaller-and-larger-by-kernels", levels),
        Scene::new("colours-looked-up-in-a-cube-a-kernel-fills", looked_up),
    ]
}

/// The functions these cases and `drawn_shapes` run.
pub(super) const FEEDS: &str = "frame_feeds";

/// The pipeline of two of [`FEEDS`]' functions that draws as `state` says.
pub(super) fn drawn_by(
    b: &mut Bench<'_>,
    (vertex, fragment): (&str, &str),
    state: ColorState,
) -> Result<Handle, Abort> {
    let colors = [Some(state)];
    b.pipeline(FEEDS, &RenderPipelineSpec::new(vertex, fragment, &colors))
}

/// The bytes of `words`.
pub(super) fn bytes_of(words: &[i32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The word of an opaque colour whose channels are 0, 85, 170 or 255 by the digits of `n` to the base 4.
pub(super) fn colored(n: u32) -> i32 {
    let digit = |by: u32| (n / by % 4) * 85;
    (0xff00_0000 | (digit(16) << 16) | (digit(4) << 8) | digit(1)) as i32
}

/// The draw of `instances` rectangles.
pub(super) const fn rectangles(instances: u32) -> RenderStep {
    RenderStep::Draw {
        primitive: PrimitiveType::Triangle,
        first: 0,
        count: 6,
        instances,
    }
}

/// The dispatch of `pipeline` over a grid of `size` threads.
fn over(
    pipeline: Handle,
    size: [u32; 3],
    buffers: Vec<(Handle, u64)>,
    textures: Vec<Handle>,
) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers,
        textures,
        grid: size,
        // No wider than the grid on any axis, as a kernel of one coordinate asks.
        threads: [2, size[1].min(2), 1],
    })
}

/// A cleared pass over `screen` that draws `steps`, and the copy of it into a new buffer.
pub(super) fn shown(
    b: &mut Bench<'_>,
    screen: Handle,
    steps: Vec<RenderStep>,
) -> Result<([RenderWork; 2], Handle), Abort> {
    let into = b.zeroed(LENGTH)?;
    let color = PassColor::cleared(screen, [0.0, 0.0, 0.0, 1.0]);
    let work = [pass(vec![color], None, steps), read(screen, into)];
    Ok((work, into))
}

fn motes(b: &mut Bench<'_>) {
    const MOTES: u32 = 24;
    /// The words of a mote.
    const EACH: u32 = 6;
    const FRAMES: usize = 7;
    b.row("three-buffers", |b| {
        let moves = b.kernel(FEEDS, "ffd_move")?;
        let shows = drawn_by(b, ("ffd_mote", "ffd_color"), ColorState::new(FORMAT))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let size = b.words(&SIZE)?;
        let mut first = Vec::new();
        for n in 0..MOTES {
            let step = |k: u32| (n * k % 7) as i32 - 3;
            first.extend([
                (n * 11 % 31) as i32,
                (n * 5 % 15) as i32,
                step(3),
                step(5),
                colored(1 + n * 23 % 63),
                0,
            ]);
        }
        let length = (4 * MOTES * EACH) as usize;
        let mut ring = vec![b.buffer(&bytes_of(&first))?];
        for _ in 0..2 {
            ring.push(b.zeroed(length)?);
        }
        let mut frames = Vec::new();
        for frame in 0..FRAMES {
            let (from, into) = (ring[frame % 3], ring[(frame + 1) % 3]);
            let mut work = vec![over(
                moves,
                [MOTES, 1, 1],
                vec![(from, 0), (into, 0), (size, 0)],
                Vec::new(),
            )];
            let steps = vec![
                RenderStep::Pipeline(shows),
                RenderStep::vertex_buffer(into, 0),
                RenderStep::vertex_buffer(size, 1),
                rectangles(MOTES),
            ];
            let (drawn, left) = shown(b, screen, steps)?;
            work.extend(drawn);
            frames.push((work, left));
        }
        run(b, frames)?;
        let bytes = b.read(ring[FRAMES % 3], length)?;
        b.shows("motes", bytes, Element::I32, EACH);
        Ok(())
    });
}

fn boxes(b: &mut Bench<'_>) {
    /// The boxes lie in cells of eight pixels, this many across and down.
    const CELLS: [u32; 2] = [12, 6];
    const COUNT: u32 = CELLS[0] * CELLS[1];
    b.row("a-moving-window", |b| {
        let keeps = b.kernel(FEEDS, "ffd_keep")?;
        let shows = drawn_by(b, ("ffd_box", "ffd_color"), ColorState::new(FORMAT))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let mut laid = Vec::new();
        for n in 0..COUNT {
            let [column, row] = [n % CELLS[0], n / CELLS[0]];
            let [left, top] = [n % 3, n % 2];
            laid.extend([
                (8 * column + left) as i32,
                (8 * row + top) as i32,
                (3 + n % 4) as i32,
                (2 + n % 5) as i32,
                colored(1 + n * 13 % 63),
                0,
            ]);
        }
        let laid = b.buffer(&bytes_of(&laid))?;
        // One list and one count serve every frame.
        let kept = b.zeroed(4 * COUNT as usize)?;
        let arguments = b.zeroed(16)?;
        let none = b.words(&[6, 0, 0, 0])?;
        let mut frames = Vec::new();
        let mut counts = Vec::new();
        for [left, top] in [
            [0, 0],
            [13, 5],
            [31, 11],
            [64, 32],
            [90, 40],
            [200, 0],
            [47, 3],
        ] {
            let view = b.buffer(&bytes_of(&[
                left,
                top,
                left + SIZE[0] as i32,
                top + SIZE[1] as i32,
            ]))?;
            let count = b.zeroed(16)?;
            let copied = |from, into| RenderWork::CopyBuffer {
                from,
                from_offset: 0,
                into,
                into_offset: 0,
                length: 16,
            };
            let mut work = vec![
                copied(none, arguments),
                over(
                    keeps,
                    [COUNT, 1, 1],
                    vec![(laid, 0), (kept, 0), (arguments, 0), (view, 0)],
                    Vec::new(),
                ),
                copied(arguments, count),
            ];
            let steps = vec![
                RenderStep::Pipeline(shows),
                RenderStep::vertex_buffer(laid, 0),
                RenderStep::vertex_buffer(kept, 1),
                RenderStep::vertex_buffer(view, 2),
                RenderStep::DrawIndirect {
                    primitive: PrimitiveType::Triangle,
                    arguments,
                    offset: 0,
                },
            ];
            let (drawn, left) = shown(b, screen, steps)?;
            work.extend(drawn);
            frames.push((work, left));
            counts.push(count);
        }
        run(b, frames)?;
        for (frame, count) in counts.into_iter().enumerate() {
            let bytes = b.read(count, 16)?;
            b.shows(&format!("arguments-{frame}"), bytes, Element::U32, 4);
        }
        Ok(())
    });
}

fn levels(b: &mut Bench<'_>) {
    const INTEGERS: PixelFormat = PixelFormat::RGBA8Uint;
    const LEVELS: u32 = 4;
    const FRAMES: u32 = 4;
    b.row("four-frames", |b| {
        let smaller = b.kernel(FEEDS, "ffd_smaller")?;
        let larger = b.kernel(FEEDS, "ffd_larger")?;
        let shows = drawn_by(b, ("ffd_whole", "ffd_codes"), ColorState::new(FORMAT))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        // A chain of levels made smaller, one made larger again, and a view of each level of both.
        let spec = TargetSpec::read(INTEGERS, SIZE)
            .written()
            .shaped(TargetShape::chain(LEVELS));
        let chains = [b.target(&spec)?, b.target(&spec)?];
        let mut views = [Vec::new(), Vec::new()];
        for (chain, views) in chains.into_iter().zip(&mut views) {
            for level in 0..LEVELS {
                let request = ViewRequest {
                    call: ViewCall::LevelsSlices,
                    format: INTEGERS,
                    texture_type: TextureType::Type2D,
                    first_level: level.into(),
                    level_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                    swizzle: TextureSwizzleChannels::DEFAULT,
                };
                views.push(b.view(chain, &request)?);
            }
        }
        let [down, up] = views;
        let side = |level: usize| {
            let [width, height] = TargetShape::level_size(SIZE, level as u32);
            [width, height, 1]
        };
        let last = LEVELS as usize - 1;
        let mut frames = Vec::new();
        for frame in 0..FRAMES {
            let mut work = vec![RenderWork::WriteTexture {
                from: b.buffer(&window(30 + frame))?,
                offset: 0,
                row_pitch: ROW,
                size: SIZE,
                texture: chains[0],
            }];
            for level in 1..=last {
                let textures = vec![down[level - 1], down[level]];
                work.push(over(smaller, side(level), Vec::new(), textures));
            }
            for level in (0..last).rev() {
                let coarse = if level + 1 == last { &down } else { &up };
                let textures = vec![coarse[level + 1], down[level], up[level]];
                work.push(over(larger, side(level), Vec::new(), textures));
            }
            let steps = vec![
                RenderStep::Pipeline(shows),
                RenderStep::FragmentTexture {
                    texture: up[0],
                    index: 0,
                },
                draw(PrimitiveType::Triangle, 6),
            ];
            let (drawn, left) = shown(b, screen, steps)?;
            work.extend(drawn);
            frames.push((work, left));
        }
        run(b, frames)
    });
}

fn looked_up(b: &mut Bench<'_>) {
    const COLORS: PixelFormat = PixelFormat::RGBA8Unorm;
    /// The entries along a side of the cube, whose steps are 85 of an 8-bit channel.
    const SIDE: u32 = 4;
    b.row("filled-six-times", |b| {
        let fills = b.kernel(FEEDS, "ffd_fill_cube")?;
        let looks = drawn_by(b, ("ffd_whole", "ffd_look_up"), ColorState::new(FORMAT))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let volume = TargetSpec::read(COLORS, [SIDE; 2])
            .written()
            .shaped(TargetShape::volume(SIDE));
        let cube = b.target(&volume)?;
        let picture = b.target(&TargetSpec::read(COLORS, SIZE))?;
        let texels: Vec<i32> = (0..SIZE[0] * SIZE[1]).map(|n| colored(n * 29)).collect();
        let upload = RenderWork::WriteTexture {
            from: b.buffer(&bytes_of(&texels))?,
            offset: 0,
            row_pitch: ROW,
            size: SIZE,
            texture: picture,
        };
        b.render(&[upload])?;
        let mut frames = Vec::new();
        for turn in 0..6u32 {
            let turned = b.words(&[turn])?;
            let mut work = vec![over(fills, [SIDE; 3], vec![(turned, 0)], vec![cube])];
            let steps = vec![
                RenderStep::Pipeline(looks),
                RenderStep::FragmentTexture {
                    texture: picture,
                    index: 0,
                },
                RenderStep::FragmentTexture {
                    texture: cube,
                    index: 1,
                },
                draw(PrimitiveType::Triangle, 6),
            ];
            let (drawn, left) = shown(b, screen, steps)?;
            work.extend(drawn);
            frames.push((work, left));
        }
        run(b, frames)
    });
}

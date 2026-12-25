//! Frames that link lists in memory in one stage and walk them in the next, as a renderer that sorts
//! what is seen through, lights by tiles or keeps its scene behind addresses does.
//!
//! - `pixel-lists-linked-then-folded`: a fragment function adds a node to its pixel's list for each of
//!   two dozen boxes, in whatever order they come, and the next pass folds each list from its farthest
//!   node to its nearest; over one set of buffers, and over two by turns.
//! - `lamps-listed-a-tile-then-added-up`: a kernel lists the lamps that meet each tile, and the pass
//!   adds up those of each pixel's tile.
//! - `shapes-followed-through-addresses-a-kernel-writes`: a kernel gives each object the address of a
//!   shape in one of four buffers, one of which a copy replaces, and a vertex function follows it.
//!
//! Each frame is a command buffer, committed as soon as it is encoded. A pixel's nodes have a depth
//! each and a sum takes any order, so no answer rests on the order in which threads or fragments run.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of at most a thread a tile or a few rectangles over 64 by 32
//! pixels. A frame's boxes cover fewer pixels than there are nodes, and a node past the last is not
//! made. Each walk of a list ends after 32 nodes, twice as many as any pixel has, or at its count.

use super::frame_targets::pass;
use super::gpu_frames::rectangles;
use super::stage_frames::Frames;
use crate::case::{Abort, ArgumentSlot, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, RenderPipelineSpec, RenderStep, RenderWork, StepResource,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use metal2vulkan::metal::{PixelFormat, RenderStages, ResourceUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("pixel-lists-linked-then-folded", folded),
        Scene::new("lamps-listed-a-tile-then-added-up", lit),
        Scene::new(
            "shapes-followed-through-addresses-a-kernel-writes",
            followed,
        ),
    ]
}

const FIXTURE: &str = "link_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SCREEN: [u32; 2] = [64, 32];
const PIXELS: u32 = SCREEN[0] * SCREEN[1];
const FRAMES: u32 = 5;

/// `count` boxes of set `seed`: a place, sides, a colour of codes below 128 and a depth no other box
/// of the set has.
fn boxes(seed: u32, count: u32) -> Vec<u32> {
    (0..count)
        .flat_map(|n| {
            let k = seed * 53 + n;
            let size = [6 + k * 5 % 17, 4 + k * 7 % 13];
            let at = [
                k * 29 % (SCREEN[0] - size[0]),
                k * 23 % (SCREEN[1] - size[1]),
            ];
            let color = k.wrapping_mul(0x0035_1b0d) & 0x007f_7f7f;
            [at[0], at[1], size[0], size[1], color, 1 + n * 19 % 64]
        })
        .collect()
}

/// What each function reads of the target: its size, `count` and a tile's sides.
fn look(b: &mut Bench<'_>, count: u32) -> Result<Handle, Abort> {
    b.words(&[SCREEN[0], SCREEN[1], count, TILE])
}
const TILE: u32 = 8;

/// The pipeline of two of the fixture's functions.
fn drawn_by(b: &mut Bench<'_>, vertex: &str, fragment: &str) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    b.pipeline(FIXTURE, &RenderPipelineSpec::new(vertex, fragment, &colors))
}

/// A pass that clears `screen` and draws `steps`.
fn onto(screen: Handle, steps: Vec<RenderStep>) -> RenderWork {
    pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps)
}

fn folded(b: &mut Bench<'_>) {
    const BOXES: u32 = 24;
    const NODES: u32 = 6000;
    const NODE: u32 = 12;
    for (name, sets) in [("one-set", 1), ("two-sets", 2)] {
        b.row(name, |b| {
            let links = drawn_by(b, "lfd_box", "lfd_link")?;
            let folds = drawn_by(b, "lfd_whole", "lfd_fold")?;
            let look = look(b, NODES)?;
            let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
            let mut held = Vec::new();
            for _ in 0..sets {
                held.push([
                    b.zeroed(4 * PIXELS as usize)?,
                    b.zeroed(4)?,
                    b.zeroed((NODE * NODES) as usize)?,
                ]);
            }
            let mut frames = Frames::default();
            for frame in 0..FRAMES {
                let [heads, made, nodes] = held[frame as usize % held.len()];
                let empty = |buffer, words| RenderWork::FillBuffer {
                    buffer,
                    offset: 0,
                    length: u64::from(4 * words),
                    value: 0,
                };
                let binds = [
                    RenderStep::fragment_buffer(look, 0),
                    RenderStep::fragment_buffer(heads, 1),
                    RenderStep::fragment_buffer(made, 2),
                    RenderStep::fragment_buffer(nodes, 3),
                ];
                let mut linking = vec![
                    RenderStep::Pipeline(links),
                    RenderStep::vertex_buffer(b.words(&boxes(frame, BOXES))?, 0),
                    RenderStep::vertex_buffer(look, 1),
                ];
                linking.extend(binds.clone());
                linking.push(rectangles(BOXES));
                let mut folding = vec![RenderStep::Pipeline(folds)];
                folding.extend(binds);
                folding.push(rectangles(1));
                let work = vec![
                    empty(heads, PIXELS),
                    empty(made, 1),
                    onto(screen, linking),
                    onto(screen, folding),
                    frames.copy(b, format!("frame-{frame}/screen"), screen)?,
                    frames.words(b, format!("frame-{frame}/made"), made, 1)?,
                ];
                frames.push(work);
            }
            frames.run_as_encoded(b)
        });
    }
}

fn lit(b: &mut Bench<'_>) {
    const LAMPS: u32 = 40;
    b.row("five-frames", |b| {
        let lists = b.kernel(FIXTURE, "lfd_list")?;
        let lights = drawn_by(b, "lfd_whole", "lfd_lit")?;
        let look = look(b, LAMPS)?;
        let tiles = SCREEN.map(|side| side / TILE);
        let listed = b.zeroed((4 * (LAMPS + 1) * tiles[0] * tiles[1]) as usize)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let lamps = b.words(&boxes(20 + frame, LAMPS))?;
            let steps = vec![
                RenderStep::Pipeline(lights),
                RenderStep::fragment_buffer(look, 0),
                RenderStep::fragment_buffer(listed, 1),
                RenderStep::fragment_buffer(lamps, 2),
                rectangles(1),
            ];
            let work = vec![
                RenderWork::Dispatch(Dispatch {
                    pipeline: lists,
                    buffers: vec![(lamps, 0), (look, 0), (listed, 0)],
                    textures: Vec::new(),
                    grid: [tiles[0], tiles[1], 1],
                    threads: [4, 2, 1],
                }),
                onto(screen, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

/// The words of list `list`'s eight shapes as made the `turn`th time: sides and a colour.
fn shapes(list: u32, turn: u32) -> Vec<u32> {
    (0..8)
        .flat_map(|n| {
            let k = 31 * turn + 8 * list + n;
            let color = 0xff00_0000 | (k.wrapping_mul(0x0061_3b0d) & 0x00ff_ffff);
            [3 + k * 5 % 19, 2 + k * 7 % 13, color, 0]
        })
        .collect()
}

fn followed(b: &mut Bench<'_>) {
    const OBJECTS: u32 = 48;
    const LISTS: u32 = 4;
    b.row("five-frames", |b| {
        let gives = b.kernel(FIXTURE, "lfd_give")?;
        let draws = drawn_by(b, "lfd_object", "lfd_color")?;
        let look = look(b, OBJECTS)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let objects = b.zeroed(16 * OBJECTS as usize)?;
        let mut lists = Vec::new();
        for list in 0..LISTS {
            lists.push(b.words(&shapes(list, 0))?);
        }
        let slots: Vec<_> = (lists.iter())
            .map(|&buffer| ArgumentSlot::Address { buffer, offset: 0 })
            .collect();
        let table = b.arguments(&slots)?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let list = frame * 3 % LISTS;
            let turn = b.words(&[frame])?;
            let steps = vec![
                RenderStep::Pipeline(draws),
                RenderStep::vertex_buffer(objects, 0),
                RenderStep::vertex_buffer(look, 1),
                RenderStep::UseResourcesInStages {
                    resources: (lists.iter().copied()).map(StepResource::Buffer).collect(),
                    usage: ResourceUsage::READ,
                    stages: RenderStages::VERTEX,
                },
                rectangles(OBJECTS),
            ];
            let work = vec![
                RenderWork::CopyBuffer {
                    from: b.words(&shapes(list, frame + 1))?,
                    from_offset: 0,
                    into: lists[list as usize],
                    into_offset: 0,
                    length: 128,
                },
                RenderWork::Dispatch(Dispatch {
                    pipeline: gives,
                    buffers: vec![(table, 0), (objects, 0), (turn, 0)],
                    textures: Vec::new(),
                    grid: [OBJECTS, 1, 1],
                    threads: [8, 1, 1],
                }),
                onto(screen, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

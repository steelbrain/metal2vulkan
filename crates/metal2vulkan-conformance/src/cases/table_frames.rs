//! Frames whose draws find everything through a table in memory: sixteen pictures by their resource
//! IDs, a list of pieces by its address and the target's size, as a renderer without slots does. The
//! only bindings are the table's, and `useResource:` or `useHeap:` says what a pass reaches.
//!
//! - `table-of-its-own-for-each-frame`: a table a frame, the pictures in another order in each, one of
//!   them uploaded again before each frame.
//! - `table-dealt-again-by-a-kernel`: one table whose IDs a kernel writes in another order for each
//!   frame, behind the draws of the last.
//! - `table-changed-a-slot-at-a-time`: one table that blits change three IDs of before each frame.
//! - `pictures-drawn-and-read-through-a-table`: three of the pictures drawn into, each from another one
//!   and through the table, before the frame reads all.
//! - `pictures-of-a-heap-through-a-table`: the pictures at places of a tracked heap, two uploaded again
//!   before each frame, and one call for the heap alone.
//!
//! Each frame is a command buffer, all committed with no wait between. A piece covers whole pixels and
//! shows a picture's texels as they are, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of sixteen threads, or rectangles over a target of 64 by 32
//! pixels at most. Each piece reads inside its picture, and each ID names a texture that lives.

use super::frame_targets::pass;
use super::gpu_frames::rectangles;
use crate::case::{Abort, ArgumentSlot, Handle};
use crate::heap_query::HeapSpec;
use crate::render::{
    ColorState, Dispatch, PassColor, Plane, Queued, ReadAt, RenderPipelineSpec, RenderStep,
    RenderWork, StepResource, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture_query::Storage;
use crate::transcript::Element;
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{PixelFormat, RenderStages, ResourceUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("table-of-its-own-for-each-frame", own),
        Scene::new("table-dealt-again-by-a-kernel", dealt),
        Scene::new("table-changed-a-slot-at-a-time", changed),
        Scene::new("pictures-drawn-and-read-through-a-table", drawn_into),
        Scene::new("pictures-of-a-heap-through-a-table", of_a_heap),
    ]
}

const FIXTURE: &str = "table_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SCREEN: [u32; 2] = [64, 32];
const PICTURE: [u32; 2] = [16, 16];
const PICTURES: u32 = 16;
/// Pieces a frame, and the bytes of one.
const PIECES: u32 = 14;
const PIECE: u32 = 32;
const FRAMES: u32 = 6;
/// The bytes of an ID in a table.
const ID: u64 = 8;

/// The texels of picture `picture` as made the `turn`th time.
fn texels(picture: u32, turn: u32) -> Vec<u8> {
    let step = 0x0005_0b07 + 2 * (picture + PICTURES * turn);
    (0..PICTURE[0] * PICTURE[1])
        .flat_map(|n| (0xff00_0000 | (n.wrapping_mul(step) & 0x00ff_ffff)).to_le_bytes())
        .collect()
}

/// `count` pieces of the frame `frame` of a target of `size`.
fn pieces(frame: u32, count: u32, [width, height]: [u32; 2]) -> Vec<u32> {
    (0..count)
        .flat_map(|n| {
            let k = frame * count + n;
            let size = [4 + k * 5 % 13, 3 + k * 7 % 14];
            let at = [
                k * 23 % (width - size[0] + 1),
                k * 11 % (height - size[1] + 1),
            ];
            let texel = [k * 3 % (17 - size[0]), k * 5 % (17 - size[1])];
            // The picture's texel under the target's first pixel, which may lie left of it.
            let from = [0, 1].map(|axis| texel[axis].wrapping_sub(at[axis]));
            let picture = (k * 7 + n) % PICTURES;
            [at[0], at[1], size[0], size[1], from[0], from[1], picture, 0]
        })
        .collect()
}

/// The pictures, what draws through a table, and the frames so far.
struct Frames {
    pipeline: Handle,
    pictures: Vec<Handle>,
    /// What each pass says it reaches of the pictures: the heap they lie in, or each of them.
    heap: Option<Handle>,
    queued: Vec<Queued>,
    left: Vec<(String, Handle)>,
}

impl Frames {
    fn new(b: &mut Bench<'_>, heap: Option<Handle>) -> Result<Self, Abort> {
        /// A multiple of every size Metal aligns a texture to.
        const PLACE: u64 = 1 << 18;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tfd_piece", "tfd_picture", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let mut pictures = Vec::new();
        let mut uploads = Vec::new();
        for picture in 0..PICTURES {
            let spec = TargetSpec::read(FORMAT, PICTURE);
            let texture = b.target(&match heap {
                Some(heap) => spec.placed(heap, u64::from(picture) * PLACE),
                None => spec,
            })?;
            uploads.push(upload(b, texture, picture, 0)?);
            pictures.push(texture);
        }
        b.render(&uploads)?;
        Ok(Self {
            pipeline,
            pictures,
            heap,
            queued: Vec::new(),
            left: Vec::new(),
        })
    }

    /// The table of the pictures `order` names, the pieces at `offset` of `list` and a target's size.
    fn table(
        &self,
        b: &mut Bench<'_>,
        order: impl Fn(u32) -> u32,
        (list, offset): (Handle, u64),
        [width, height]: [u32; 2],
    ) -> Result<Handle, Abort> {
        let mut slots: Vec<_> = (0..PICTURES)
            .map(|slot| {
                let picture = order(slot) % PICTURES;
                ArgumentSlot::Texture(self.pictures[picture as usize])
            })
            .collect();
        slots.push(ArgumentSlot::Address {
            buffer: list,
            offset,
        });
        slots.push(ArgumentSlot::Plain(
            u64::from(width) | u64::from(height) << 32,
        ));
        b.arguments(&slots)
    }

    /// The pass that draws `count` pieces of `list` through `table`, and that says it reaches every
    /// picture but the one it draws into.
    fn pass(&self, onto: PassColor, table: Handle, list: Handle, count: u32) -> RenderWork {
        let mut steps = vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::vertex_buffer(table, 0),
            RenderStep::fragment_buffer(table, 0),
            RenderStep::UseResourceInStages {
                resource: StepResource::Buffer(list),
                usage: ResourceUsage::READ,
                stages: RenderStages::VERTEX,
            },
        ];
        steps.push(match self.heap {
            Some(heap) => RenderStep::UseHeapInStages {
                heap,
                stages: RenderStages::FRAGMENT,
            },
            None => RenderStep::UseResourcesInStages {
                resources: (self.pictures.iter())
                    .filter(|&&picture| Some(picture) != onto.texture)
                    .map(|&picture| StepResource::Texture(picture))
                    .collect(),
                usage: ResourceUsage::READ,
                stages: RenderStages::FRAGMENT,
            },
        });
        steps.push(rectangles(count));
        pass(vec![onto], None, steps)
    }

    /// The command buffer of `work`, and the frame drawn behind it through `table` onto a screen of its
    /// own.
    fn frame(
        &mut self,
        b: &mut Bench<'_>,
        mut work: Vec<RenderWork>,
        table: Handle,
        list: Handle,
    ) -> Result<(), Abort> {
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        work.push(self.pass(PassColor::cleared(screen, [0.0; 4]), table, list, PIECES));
        let into = b.zeroed(4 * (SCREEN[0] * SCREEN[1]) as usize)?;
        work.push(RenderWork::ReadTexture {
            texture: screen,
            into,
            offset: 0,
            row_pitch: 4 * SCREEN[0],
            size: SCREEN,
            plane: Plane::Whole,
            at: ReadAt::BASE,
        });
        self.left.push((format!("frame-{}", self.left.len()), into));
        self.queued.push(Queued { other: false, work });
        Ok(())
    }

    fn run(self, b: &mut Bench<'_>) -> Result<(), Abort> {
        b.render_on_queues(&self.queued)?;
        for (name, buffer) in self.left {
            let bytes = b.read(buffer, 4 * (SCREEN[0] * SCREEN[1]) as usize)?;
            b.shows(&name, bytes, Element::U8, 4 * SCREEN[0]);
        }
        Ok(())
    }
}

/// The copy of picture `picture`'s texels of `turn` into the whole of `texture`.
fn upload(
    b: &mut Bench<'_>,
    texture: Handle,
    picture: u32,
    turn: u32,
) -> Result<RenderWork, Abort> {
    Ok(RenderWork::WriteTexture {
        from: b.buffer(&texels(picture, turn))?,
        offset: 0,
        row_pitch: 4 * PICTURE[0],
        size: PICTURE,
        texture,
    })
}

/// The pieces of every frame, one list behind another, and the bytes of one.
fn lists(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let words: Vec<u32> = (0..FRAMES)
        .flat_map(|frame| pieces(frame, PIECES, SCREEN))
        .collect();
    b.words(&words)
}
const LIST: u64 = (PIECES * PIECE) as u64;

fn own(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let mut frames = Frames::new(b, None)?;
        let list = lists(b)?;
        for frame in 0..FRAMES {
            let picture = frame * 5 % PICTURES;
            let texture = frames.pictures[picture as usize];
            let work = vec![upload(b, texture, picture, frame + 1)?];
            let place = (list, u64::from(frame) * LIST);
            let table = frames.table(b, |slot| slot * 3 + frame, place, SCREEN)?;
            frames.frame(b, work, table, list)?;
        }
        frames.run(b)
    });
}

/// The copy of frame `frame`'s pieces over the list the one table names.
fn listed(all: Handle, frame: u32, list: Handle) -> RenderWork {
    RenderWork::CopyBuffer {
        from: all,
        from_offset: u64::from(frame) * LIST,
        into: list,
        into_offset: 0,
        length: LIST,
    }
}

fn dealt(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let mut frames = Frames::new(b, None)?;
        let all = lists(b)?;
        let list = b.zeroed(LIST as usize)?;
        let deals = b.kernel(FIXTURE, "tfd_deal")?;
        let deck = frames.table(b, |slot| slot, (list, 0), SCREEN)?;
        let table = frames.table(b, |_| 0, (list, 0), SCREEN)?;
        for frame in 0..FRAMES {
            // Another order of all sixteen: an odd step.
            let by = b.words(&[frame * 3 + 1, 2 * frame + 3])?;
            let work = vec![
                RenderWork::Dispatch(Dispatch {
                    pipeline: deals,
                    buffers: vec![(deck, 0), (table, 0), (by, 0)],
                    textures: Vec::new(),
                    grid: [PICTURES, 1, 1],
                    threads: [4, 1, 1],
                }),
                listed(all, frame, list),
            ];
            frames.frame(b, work, table, list)?;
        }
        frames.run(b)
    });
}

fn changed(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let mut frames = Frames::new(b, None)?;
        let all = lists(b)?;
        let list = b.zeroed(LIST as usize)?;
        let deck = frames.table(b, |slot| slot, (list, 0), SCREEN)?;
        let table = frames.table(b, |slot| slot + 5, (list, 0), SCREEN)?;
        for frame in 0..FRAMES {
            let mut work = vec![listed(all, frame, list)];
            for n in 3 * frame..3 * frame + 3 {
                work.push(RenderWork::CopyBuffer {
                    from: deck,
                    from_offset: ID * u64::from(n * 7 % PICTURES),
                    into: table,
                    into_offset: ID * u64::from(n * 5 % PICTURES),
                    length: ID,
                });
            }
            frames.frame(b, work, table, list)?;
        }
        frames.run(b)
    });
}

fn drawn_into(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let mut frames = Frames::new(b, None)?;
        let all = lists(b)?;
        for frame in 0..FRAMES {
            let mut work = Vec::new();
            for n in 3 * frame..3 * frame + 3 {
                let into = n * 5 % PICTURES;
                // Two pieces of other pictures: the table's order leaves out the one drawn into.
                let small = b.words(&pieces(n, 2, PICTURE))?;
                let order = |slot| (into + 1 + slot % (PICTURES - 1)) % PICTURES;
                let table = frames.table(b, order, (small, 0), PICTURE)?;
                let onto = PassColor::loaded(frames.pictures[into as usize]);
                work.push(frames.pass(onto, table, small, 2));
            }
            let place = (all, u64::from(frame) * LIST);
            let table = frames.table(b, |slot| slot, place, SCREEN)?;
            frames.frame(b, work, table, all)?;
        }
        frames.run(b)
    });
}

fn of_a_heap(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let spec = HeapSpec::placement(1 << 22, Storage::Private);
        let heap = b.heap(&spec.tracked(HazardTrackingMode::Tracked))?;
        let mut frames = Frames::new(b, Some(heap))?;
        let list = lists(b)?;
        for frame in 0..FRAMES {
            let mut work = Vec::new();
            for picture in [frame * 3 % PICTURES, (frame * 7 + 1) % PICTURES] {
                let texture = frames.pictures[picture as usize];
                work.push(upload(b, texture, picture, frame + 1)?);
            }
            let place = (list, u64::from(frame) * LIST);
            let table = frames.table(b, |slot| slot * 5 + frame, place, SCREEN)?;
            frames.frame(b, work, table, list)?;
        }
        frames.run(b)
    });
}

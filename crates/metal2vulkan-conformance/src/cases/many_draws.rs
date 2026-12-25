//! Thousands of draws in one pass, or dispatches in one command buffer, each behind a binding of its
//! own: bytes, a buffer's offset, a texture, one slot of many.
//!
//! - `bytes-set-for-each-of-two-thousand-draws`: a rectangle's corners and its colour by
//!   `setVertexBytes:` and `setFragmentBytes:`, 16, 256 and 4096 bytes long each.
//! - `offsets-moved-for-each-of-two-thousand-draws`: both from one buffer, by
//!   `setVertexBufferOffset:`, forwards and backwards, and by `setVertexBuffer:`.
//! - `textures-changed-for-each-of-two-thousand-draws`: sixty-four textures at one slot by turns, and
//!   thirty-two slots of which each draw changes one.
//! - `slots-changed-one-at-a-time`: fourteen vertex buffers at the even slots to 26, one of which each
//!   draw changes, by its bytes, by a buffer or by an offset.
//! - `bytes-set-by-command-buffers-in-flight`: 4096 bytes a stage and a draw, in eight command buffers
//!   committed with no wait between.
//! - `buffers-changed-for-each-of-a-thousand-dispatches`: a kernel's twenty-four buffers.
//!
//! Draw `n` covers the `n`th pixel of the target and, but in the last column, the one after it, which
//! the draw behind it covers again. A draw that reads another's binding, or that runs out of its turn,
//! leaves a pixel of another colour.
//!
//! Every colour is a code of its format or a small whole number, and every edge lies between pixels, so
//! no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each draw is a rectangle of two pixels at most, and each dispatch one thread. Every binding is as
//! long as what its function reads.

use super::surface_composites::FIXTURE;
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, Queued, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("bytes-set-for-each-of-two-thousand-draws", bytes),
        Scene::new("offsets-moved-for-each-of-two-thousand-draws", offsets),
        Scene::new("textures-changed-for-each-of-two-thousand-draws", textures),
        Scene::new("slots-changed-one-at-a-time", slots),
        Scene::new("bytes-set-by-command-buffers-in-flight", in_flight),
        Scene::new("buffers-changed-for-each-of-a-thousand-dispatches", kernels),
    ]
}

pub(super) const SIDES: [u32; 2] = [64, 32];
pub(super) const DRAWS: u32 = SIDES[0] * SIDES[1];
pub(super) const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// The corners of what draw `n` covers, in Metal's coordinates.
pub(super) fn corners(n: u32) -> [f32; 4] {
    let (x, y) = (n % SIDES[0], n / SIDES[0] % SIDES[1]);
    let across = |x: u32| x.min(SIDES[0]) as f32 / 32.0 - 1.0;
    let up = |y: u32| 1.0 - y as f32 / 16.0;
    [across(x), up(y + 1), across(x + 2), up(y)]
}

/// The colour of draw `n`, which no other of the pass has.
pub(super) fn color(n: u32) -> [f32; 4] {
    [n & 0xff, (n >> 8) * 16, (n * 37 + 11) & 0xff, 255].map(|code| code as f32 / 255.0)
}

/// `values`, and zeros to `length` bytes.
pub(super) fn padded(values: [f32; 4], length: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    bytes.resize(length, 0);
    bytes
}

pub(super) fn solid(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let colors = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors);
    b.pipeline(FIXTURE, &spec)
}

/// The steps of draw `n`, its bindings by `length` bytes a stage.
fn by_bytes(n: u32, length: usize) -> [RenderStep; 3] {
    [
        RenderStep::VertexBytes {
            bytes: padded(corners(n), length),
            index: 0,
        },
        RenderStep::FragmentBytes {
            bytes: padded(color(n), length),
            index: 0,
        },
        draw(PrimitiveType::Triangle, 6),
    ]
}

/// One pass of `steps` over a cleared target, and what it leaves.
fn drawn(b: &mut Bench<'_>, steps: Vec<RenderStep>) -> Result<(), Abort> {
    let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
    let clear = PassColor::cleared(target, [0.0; 4]);
    b.render(&[RenderWork::Pass(
        RenderPass::clearing(vec![clear]).drawing(steps),
    )])?;
    b.shows_texels("texels", target, SIDES, Element::U8, 4)
}

fn bytes(b: &mut Bench<'_>) {
    for (name, length) in [("16-bytes", 16), ("256-bytes", 256), ("4096-bytes", 4096)] {
        b.row(name, |b| {
            let mut steps = vec![RenderStep::Pipeline(solid(b)?)];
            steps.extend((0..DRAWS).flat_map(|n| by_bytes(n, length)));
            drawn(b, steps)
        });
    }
}

fn offsets(b: &mut Bench<'_>) {
    /// The bytes from one binding's place to the next, a multiple Metal asks of every Mac.
    const SLOT: usize = 256;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum How {
        Forwards,
        Backwards,
        Bound,
    }
    for (name, how) in [
        ("offsets-forwards", How::Forwards),
        ("offsets-backwards", How::Backwards),
        ("buffer-bound-again", How::Bound),
    ] {
        b.row(name, |b| {
            // The bindings of draw `n` lie at its place, from the end where the offsets fall.
            let place = |n: u32| match how {
                How::Backwards => DRAWS - 1 - n,
                _ => n,
            };
            let mut held = Vec::with_capacity(2 * SLOT * DRAWS as usize);
            for at in 0..DRAWS {
                held.extend(padded(corners(place(at)), SLOT));
                held.extend(padded(color(place(at)), SLOT));
            }
            let buffer = b.buffer(&held)?;
            let mut steps = vec![
                RenderStep::Pipeline(solid(b)?),
                RenderStep::vertex_buffer(buffer, 0),
                RenderStep::fragment_buffer(buffer, 0),
            ];
            for n in 0..DRAWS {
                let offset = u64::from(place(n)) * 2 * SLOT as u64;
                let index = 0;
                steps.extend(match how {
                    How::Bound => [
                        RenderStep::VertexBuffer {
                            buffer,
                            offset,
                            index,
                        },
                        RenderStep::FragmentBuffer {
                            buffer,
                            offset: offset + SLOT as u64,
                            index,
                        },
                    ],
                    _ => [
                        RenderStep::VertexBufferOffset { offset, index },
                        RenderStep::FragmentBufferOffset {
                            offset: offset + SLOT as u64,
                            index,
                        },
                    ],
                });
                steps.push(draw(PrimitiveType::Triangle, 6));
            }
            drawn(b, steps)
        });
    }
}

/// The steps that draw the rectangle of draw `n`.
fn rectangle(n: u32) -> [RenderStep; 2] {
    [
        RenderStep::VertexBytes {
            bytes: padded(corners(n), 16),
            index: 0,
        },
        draw(PrimitiveType::Triangle, 6),
    ]
}

/// A private texture of `size`, whose texels are `texel` of their place.
fn painted(
    b: &mut Bench<'_>,
    format: PixelFormat,
    size: [u32; 2],
    texels: Vec<u8>,
) -> Result<(Handle, RenderWork), Abort> {
    let texture = b.target(&TargetSpec::read(format, size))?;
    let row_pitch = texels.len() as u32 / size[1];
    let from = b.buffer(&texels)?;
    let upload = RenderWork::WriteTexture {
        from,
        offset: 0,
        row_pitch,
        size,
        texture,
    };
    Ok((texture, upload))
}

fn textures(b: &mut Bench<'_>) {
    b.row("sixty-four-at-one-slot", |b| {
        const TEXTURES: u32 = 64;
        let mut work = Vec::new();
        let mut held = Vec::new();
        for texture in 0..TEXTURES {
            let texels = (0..DRAWS)
                .flat_map(|at| [at as u8, (texture * 4) as u8, (at >> 5) as u8, 255])
                .collect();
            let (made, upload) = painted(b, FORMAT, SIDES, texels)?;
            held.push(made);
            work.push(upload);
        }
        let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
        let mut steps = vec![RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?)];
        for n in 0..DRAWS {
            steps.push(RenderStep::FragmentTexture {
                texture: held[(n * 11 + n / 64) as usize % held.len()],
                index: 0,
            });
            steps.extend(rectangle(n));
        }
        let clear = PassColor::cleared(target, [0.0; 4]);
        work.push(RenderWork::Pass(
            RenderPass::clearing(vec![clear]).drawing(steps),
        ));
        b.render(&work)?;
        b.shows_texels("texels", target, SIDES, Element::U8, 4)
    });
    b.row("one-of-thirty-two-slots", |b| {
        const SLOTS: u32 = 32;
        const KEPT: PixelFormat = PixelFormat::RGBA32Float;
        // The function adds the texel of slot x and that of slot 16 + y, of the pixel's x and y
        // by sixteens. Each texture is one texel of small whole numbers.
        let mut work = Vec::new();
        let mut held = Vec::new();
        for texture in 0..2 * SLOTS {
            let texel = [texture, texture * texture, 2 * texture + 1, 1].map(|n| n as f32);
            let texel = texel.iter().flat_map(|value| value.to_le_bytes()).collect();
            let (made, upload) = painted(b, KEPT, [1, 1], texel)?;
            held.push(made);
            work.push(upload);
        }
        let target = b.target(&TargetSpec::read(KEPT, SIDES))?;
        let colors = [Some(ColorState::new(KEPT))];
        let rect = StageFunction::of(b.library(FIXTURE)?, "tob_rect");
        let samples = StageFunction::named("smp_shared_sampler");
        let spec = RenderPipelineSpec::of(rect, Some(samples), &colors);
        let mut steps = vec![
            RenderStep::Pipeline(b.pipeline("smp_shared_sampler", &spec)?),
            RenderStep::FragmentTextures {
                textures: held[..SLOTS as usize].to_vec(),
                first: 0,
            },
        ];
        for n in 0..DRAWS {
            // The slot the draw's first pixel reads, by turns of its column and of its row.
            let index = match n % 2 {
                0 => n % 16,
                _ => 16 + n / SIDES[0] % 16,
            };
            steps.push(RenderStep::FragmentTexture {
                texture: held[(n * 7 + n / 64) as usize % held.len()],
                index,
            });
            steps.extend(rectangle(n));
        }
        let clear = PassColor::cleared(target, [0.0; 4]);
        work.push(RenderWork::Pass(
            RenderPass::clearing(vec![clear]).drawing(steps),
        ));
        b.render(&work)?;
        b.shows_texels("texels", target, SIDES, Element::F32, 4)
    });
}

fn slots(b: &mut Bench<'_>) {
    const WIDE: &str = "icb_indexed_extras";
    /// The slots that move the rectangle, 2 to 26, and where a buffer's words lie apart.
    const MOVES: u32 = 13;
    const APART: usize = 256;
    /// The words a slot takes: whole pixels both ways, and none.
    const STEPS: [f32; 4] = [0.0, 0.0625, -0.0625, 0.125];
    for (name, buffers) in [("bytes", false), ("bytes-buffers-and-offsets", true)] {
        b.row(name, |b| {
            let wide = StageFunction::of(b.library(WIDE)?, "icb_extras_wide_vertex");
            let colors = [Some(ColorState::new(FORMAT))];
            let spec =
                RenderPipelineSpec::of(wide, Some(StageFunction::named("tob_solid")), &colors);
            let mut words = Vec::new();
            for step in STEPS {
                words.extend(padded([step; 4], APART));
            }
            let words = b.buffer(&words)?;
            let mut steps = vec![RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?)];
            let bound = |at: u32, step: usize| RenderStep::VertexBuffer {
                buffer: words,
                offset: (step * APART) as u64,
                index: 2 * at,
            };
            steps.extend((1..=MOVES).map(|at| bound(at, 0)));
            let mut held = [0.0f32; MOVES as usize + 1];
            // Whether a slot holds the buffer, whose offset alone may then move.
            let mut in_buffer = [true; MOVES as usize + 1];
            for n in 0..DRAWS {
                let at = 1 + (n * 5) % MOVES;
                let step = ((n * 3 + n / 13) % 4) as usize;
                held[at as usize] = STEPS[step];
                let place = &mut in_buffer[at as usize];
                let changed = match (n / 7) % 3 {
                    0 if buffers => {
                        *place = true;
                        bound(at, step)
                    }
                    1 if buffers && *place => RenderStep::VertexBufferOffset {
                        offset: (step * APART) as u64,
                        index: 2 * at,
                    },
                    _ => {
                        *place = false;
                        RenderStep::VertexBytes {
                            bytes: STEPS[step].to_le_bytes().to_vec(),
                            index: 2 * at,
                        }
                    }
                };
                // The draw's own corners, less what the thirteen slots move them by.
                let moved: f32 = held.iter().sum();
                let [left, bottom, right, top] = corners(n).map(|corner| corner - moved);
                let vertices = [
                    [left, bottom],
                    [right, bottom],
                    [left, top],
                    [right, bottom],
                    [right, top],
                    [left, top],
                ];
                let vertices = vertices.as_flattened().iter();
                steps.extend([
                    changed,
                    RenderStep::VertexBytes {
                        bytes: vertices.flat_map(|value| value.to_le_bytes()).collect(),
                        index: 0,
                    },
                    RenderStep::FragmentBytes {
                        bytes: padded(color(n), 16),
                        index: 0,
                    },
                    draw(PrimitiveType::Triangle, 6),
                ]);
            }
            drawn(b, steps)
        });
    }
}

fn in_flight(b: &mut Bench<'_>) {
    const BUFFERS: u32 = 8;
    const EACH: u32 = DRAWS / BUFFERS;
    for (name, other_queue) in [("one-queue", false), ("two-queues", true)] {
        b.row(name, |b| {
            let solid = solid(b)?;
            let mut queued = Vec::new();
            let mut targets = Vec::new();
            for at in 0..BUFFERS {
                let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
                let mut steps = vec![RenderStep::Pipeline(solid)];
                let draws = at * EACH..(at + 1) * EACH;
                steps.extend(draws.flat_map(|n| by_bytes(n, 4096)));
                let clear = PassColor::cleared(target, [0.0; 4]);
                queued.push(Queued {
                    other: other_queue && at % 2 == 1,
                    work: vec![RenderWork::Pass(
                        RenderPass::clearing(vec![clear]).drawing(steps),
                    )],
                });
                targets.push(target);
            }
            b.render_on_queues(&queued)?;
            for (at, target) in targets.into_iter().enumerate() {
                b.shows_texels(&format!("target-{at}"), target, SIDES, Element::U8, 4)?;
            }
            Ok::<(), Abort>(())
        });
    }
}

fn kernels(b: &mut Bench<'_>) {
    const DISPATCHES: u32 = 1024;
    /// The buffers the kernel reads, before the one it writes.
    const READ: u32 = 23;
    const APART: u64 = 256;
    b.row("one-command-buffer", |b| {
        let pipeline = b.kernel("harness/workloads", "wide_bindings")?;
        // Four buffers of words, of which each of the kernel's slots takes one at an offset.
        let mut held = Vec::new();
        for buffer in 0..4u32 {
            let words: Vec<u32> = (0..64 * 64)
                .map(|at| (at * (2 * buffer + 3) + buffer) & 0xff)
                .collect();
            held.push(b.words(&words)?);
        }
        let into = b.zeroed((u64::from(DISPATCHES) * APART) as usize)?;
        let work: Vec<RenderWork> = (0..DISPATCHES)
            .map(|n| {
                let mut buffers: Vec<(Handle, u64)> = (0..READ)
                    .map(|slot| {
                        // One slot in eight changes from a dispatch to the next.
                        let turn = (n + slot) / 8;
                        let buffer = held[((turn + slot) % 4) as usize];
                        (buffer, u64::from((turn * 5 + slot * 3) % 64) * APART)
                    })
                    .collect();
                buffers.push((into, u64::from(n) * APART));
                RenderWork::Dispatch(Dispatch {
                    pipeline,
                    buffers,
                    textures: Vec::new(),
                    grid: [4, 1, 1],
                    threads: [4, 1, 1],
                })
            })
            .collect();
        b.render(&work)?;
        let bytes = b.read(into, (u64::from(DISPATCHES) * APART) as usize)?;
        // The four words each dispatch wrote.
        let words = bytes
            .chunks(APART as usize)
            .flat_map(|chunk| chunk[..16].to_vec())
            .collect();
        b.shows("words", words, Element::U32, 32);
        Ok(())
    });
}

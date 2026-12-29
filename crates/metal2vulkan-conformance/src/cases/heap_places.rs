//! What one place of an untracked heap holds for each of the resources that lie there by turns, with
//! nothing but the program's own fence or barriers between them.
//!
//! - `one-place-of-a-heap-by-two-uses-in-turn`: a colour target, a depth target, a texture a kernel
//!   writes, one a blit writes, a buffer a kernel writes and one a blit writes, each after each other
//!   and back, in one command buffer. Every encoder waits for the fence and updates it.
//! - `one-place-of-a-heap-by-two-uses-in-turn-of-command-buffers`: a command buffer a use.
//! - `one-place-of-a-heap-by-two-uses-in-turn-of-queues`: by turns of two queues, in a shared event's
//!   order with the fence inside each command buffer. What a fence alone orders between two queues
//!   rests on when their command buffers are submitted, and [`super::fence_orders`] has it.
//! - `one-place-of-a-heap-drawn-in-turn`: the three colour textures by turns, each read by a fragment
//!   function, whose pass waits for the fence.
//! - `one-place-of-a-heap-behind-barriers`: two buffers and a texture by turns within one compute
//!   encoder, a memory barrier of a scope or of the resources between each two dispatches.
//! - `one-place-of-a-heap-behind-a-target-over-a-buffer`: a target over a buffer of the heap, its
//!   rows further apart than its texels ask, drawn or written by a blit, and behind it each of the
//!   six at the same place, in one command buffer; the next one reads the last.
//! - `a-texture-read-on-as-another-is-made-over-its-place`: a kernel reads a texture into a buffer,
//!   and once more behind the making of a second texture over the same place, with nothing set
//!   between the two dispatches, or the buffer's offset, a constant's bytes or another buffer. The
//!   first's texels hold: nothing uses the second.
//!
//! A resource's texels or bytes are all written before one is read, as Metal asks where another
//! resource was last in its place.
//!
//! Every colour is a code of its format, every depth is exact, and every edge lies between pixels, so
//! no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a word or a texel, or a rectangle, over textures of
//! 32 by 16 texels in a heap of 1 MiB. Every wait is for a fence updated, or a value signalled, by a
//! command encoded before it.

use super::frame_steps::{at_depth, depth_state, filled, over_words, plain, CORNERS};
use super::frame_targets::{depth_alone, drawing, pass};
use super::surface_composites::{read, shows, window, FORMAT, LENGTH, ROW, SIZE, WHOLE};
use crate::case::{Abort, Handle};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource, SCOPE_BUFFERS, SCOPE_TEXTURES};
use crate::heap_query::HeapSpec;
use crate::render::{
    ColorState, Dispatch, Fenced, OverBuffer, PassColor, PassDepth, Queued, RenderStep, RenderWork,
    ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_query::Storage;
use crate::transcript::Element;
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, RenderStages};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("one-place-of-a-heap-by-two-uses-in-turn", |b| {
            by_turns(b, Between::Encoders);
        }),
        Scene::new(
            "one-place-of-a-heap-by-two-uses-in-turn-of-command-buffers",
            |b| {
                by_turns(b, Between::CommandBuffers);
            },
        ),
        Scene::new("one-place-of-a-heap-by-two-uses-in-turn-of-queues", |b| {
            by_turns(b, Between::Queues);
        }),
        Scene::new("one-place-of-a-heap-drawn-in-turn", drawn),
        Scene::new("one-place-of-a-heap-behind-barriers", barriers),
        Scene::new(
            "one-place-of-a-heap-behind-a-target-over-a-buffer",
            behind_a_buffer,
        ),
        Scene::new(
            "a-texture-read-on-as-another-is-made-over-its-place",
            read_on,
        ),
    ]
}

const HEAP: u64 = 1 << 20;
/// Where in the heap every resource lies, a multiple of every size Metal aligns one to.
const PLACE: u64 = 1 << 18;
/// From one row to the next of a target over a buffer.
const APART: u64 = 512;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;
const WORDS: u32 = SIZE[0] * SIZE[1];

/// A private placement heap whose resources Metal does not track.
fn untracked(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    b.heap(&HeapSpec::placement(HEAP, Storage::Private).tracked(HazardTrackingMode::Untracked))
}

/// What a place holds, and what writes it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    /// A colour target, cleared and drawn.
    Color,
    /// A depth target, cleared and drawn.
    Depth,
    /// A texture a kernel writes.
    Stored,
    /// A texture a blit writes.
    Uploaded,
    /// A buffer a kernel writes.
    Words,
    /// A buffer a blit writes.
    Copied,
}

impl Use {
    const EVERY: [(&'static str, Self); 6] = [
        ("a-colour-target", Self::Color),
        ("a-depth-target", Self::Depth),
        ("a-stored-texture", Self::Stored),
        ("an-uploaded-texture", Self::Uploaded),
        ("a-kernel-s-buffer", Self::Words),
        ("a-blit-s-buffer", Self::Copied),
    ];
}

/// A resource at the heap's place.
struct Held {
    of: Use,
    resource: Handle,
}

impl Held {
    fn new(b: &mut Bench<'_>, heap: Handle, of: Use) -> Result<Self, Abort> {
        let format = match of {
            Use::Depth => DEPTH,
            _ => FORMAT,
        };
        let spec = TargetSpec::read(format, SIZE).placed(heap, PLACE);
        let resource = match of {
            Use::Words | Use::Copied => b.heap_buffer(heap, PLACE, LENGTH as u64)?,
            Use::Stored => b.target(&spec.written())?,
            _ => b.target(&spec)?,
        };
        Ok(Self { of, resource })
    }

    /// The work that writes contents number `seed` over the whole of the resource, and what it holds
    /// then copied into the buffer that is returned.
    fn work(
        &self,
        b: &mut Bench<'_>,
        fence: &mut InOrder,
        seed: u32,
    ) -> Result<(Vec<RenderWork>, Handle), Abort> {
        let into = b.zeroed(LENGTH)?;
        let written = self.written(b, fence, seed)?;
        Ok((vec![written, fence.around(self.copied(into))], into))
    }

    /// A blit of what it holds into the buffer `into`.
    fn copied(&self, into: Handle) -> RenderWork {
        match self.of {
            Use::Words | Use::Copied => RenderWork::CopyBuffer {
                from: self.resource,
                from_offset: 0,
                into,
                into_offset: 0,
                length: LENGTH as u64,
            },
            _ => read(self.resource, into),
        }
    }

    fn written(
        &self,
        b: &mut Bench<'_>,
        fence: &mut InOrder,
        seed: u32,
    ) -> Result<RenderWork, Abort> {
        let texels = window(seed);
        let at = u64::from(seed % 8);
        let box_ = ScissorBox::new(3 + at, 2, 9 + at, 5 + at);
        let command = match self.of {
            Use::Color => {
                let mut steps = vec![
                    RenderStep::Pipeline(plain(b, "tob_solid", ColorState::new(FORMAT))?),
                    RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
                ];
                let code = |n: u32| (n * 51 % 256) as f32 / 255.0;
                steps.extend(filled(b, [code(seed), 1.0, 0.0, 1.0], box_)?);
                let clear = [0.0, code(seed + 1).into(), 1.0, 1.0];
                let color = PassColor::cleared(self.resource, clear);
                return Ok(pass(vec![color], None, fence.within(steps)));
            }
            Use::Depth => {
                let steps = vec![
                    RenderStep::Pipeline(depth_alone(b, DEPTH)?),
                    RenderStep::DepthStencilState(depth_state(b, CompareFunction::Less, true)?),
                    RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
                    at_depth(f64::from(seed) / 64.0),
                    RenderStep::Scissor(box_),
                    draw(PrimitiveType::Triangle, 6),
                ];
                let depth = PassDepth::cleared(self.resource, 1.0 - f64::from(seed) / 128.0);
                return Ok(pass(Vec::new(), Some(depth), fence.within(steps)));
            }
            Use::Stored => {
                let floats: Vec<f32> = (texels.chunks(4))
                    .flat_map(|t| [t[2], t[1], t[0], t[3]])
                    .map(|code| f32::from(code) / 255.0)
                    .collect();
                RenderWork::Dispatch(Dispatch {
                    pipeline: b.kernel("hsw_storage_writes", "hsw_write")?,
                    buffers: vec![(b.floats(&floats)?, 0), (b.words(&[SIZE[0]])?, 0)],
                    textures: vec![self.resource],
                    grid: [SIZE[0], SIZE[1], 1],
                    threads: [4, 2, 1],
                })
            }
            Use::Uploaded => RenderWork::WriteTexture {
                from: b.buffer(&texels)?,
                offset: 0,
                row_pitch: ROW,
                size: SIZE,
                texture: self.resource,
            },
            Use::Words => {
                let copies = b.kernel("compute_orders", "copy_words")?;
                let from = b.buffer(&texels)?;
                over_words(copies, vec![(from, 0), (self.resource, 0)], WORDS)
            }
            Use::Copied => RenderWork::CopyBuffer {
                from: b.buffer(&texels)?,
                from_offset: 0,
                into: self.resource,
                into_offset: 0,
                length: LENGTH as u64,
            },
        };
        Ok(fence.around(command))
    }

    fn shows(&self, b: &mut Bench<'_>, name: &str, from: Handle) -> Result<(), Abort> {
        if self.of != Use::Depth {
            return shows(b, name, from);
        }
        let bytes = b.read(from, LENGTH)?;
        b.shows(name, bytes, Element::F32, SIZE[0]);
        Ok(())
    }
}

/// The fence each encoder waits for, but the first, and updates.
pub(super) struct InOrder {
    fence: Handle,
    updated: bool,
}

impl InOrder {
    pub(super) fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        Ok(Self {
            fence: b.fence()?,
            updated: false,
        })
    }

    pub(super) fn around(&mut self, command: RenderWork) -> RenderWork {
        RenderWork::Fenced(Fenced {
            fence: self.fence,
            waits: std::mem::replace(&mut self.updated, true),
            updates: true,
            command: Box::new(command),
        })
    }

    /// The steps of a pass that waits before its vertices and updates behind its fragments.
    pub(super) fn within(&mut self, steps: Vec<RenderStep>) -> Vec<RenderStep> {
        let fence = self.fence;
        let mut all = Vec::with_capacity(steps.len() + 2);
        if std::mem::replace(&mut self.updated, true) {
            all.push(RenderStep::WaitForFence {
                fence,
                before: RenderStages::VERTEX,
            });
        }
        all.extend(steps);
        all.push(RenderStep::UpdateFence {
            fence,
            after: RenderStages::FRAGMENT,
        });
        all
    }
}

/// What lies between two uses of the place, beside the fence.
#[derive(Clone, Copy)]
enum Between {
    Encoders,
    CommandBuffers,
    Queues,
}

/// Each of `uses`' work in a command buffer of its own, or all in one.
fn run(b: &mut Bench<'_>, uses: Vec<Vec<RenderWork>>, between: Between) -> Result<(), Abort> {
    let mut queued = Vec::new();
    for (at, mut work) in (0u64..).zip(uses) {
        let mut other = false;
        match between {
            Between::Encoders => {
                if let Some(Queued { work: all, .. }) = queued.last_mut() {
                    all.extend(work);
                    continue;
                }
            }
            Between::CommandBuffers => {}
            Between::Queues => {
                if at > 0 {
                    work.insert(0, RenderWork::WaitForEvent(at));
                }
                work.push(RenderWork::SignalEvent(at + 1));
                other = at % 2 == 1;
            }
        }
        queued.push(Queued { other, work });
    }
    b.render_on_queues(&queued)
}

fn by_turns(b: &mut Bench<'_>, between: Between) {
    for (first_name, first) in Use::EVERY {
        for (then_name, then) in Use::EVERY {
            b.row(&format!("{first_name}/{then_name}"), |b| {
                let heap = untracked(b)?;
                let mut fence = InOrder::new(b)?;
                let held = [Held::new(b, heap, first)?, Held::new(b, heap, then)?];
                let mut uses = Vec::new();
                let mut left = Vec::new();
                for (turn, seed) in (0..4).zip([4, 13, 22, 31]) {
                    let held = &held[turn % 2];
                    let (work, into) = held.work(b, &mut fence, seed)?;
                    uses.push(work);
                    left.push((held, into));
                }
                run(b, uses, between)?;
                for (turn, (held, into)) in left.into_iter().enumerate() {
                    held.shows(b, &format!("turn-{turn}"), into)?;
                }
                Ok::<(), Abort>(())
            });
        }
    }
}

fn behind_a_buffer(b: &mut Bench<'_>) {
    for (first_name, first) in [("drawn", Use::Color), ("uploaded", Use::Uploaded)] {
        for (then_name, then) in Use::EVERY {
            b.row(&format!("{first_name}/{then_name}"), |b| {
                let heap = untracked(b)?;
                let mut fence = InOrder::new(b)?;
                let under = b.heap_buffer(heap, PLACE, APART * u64::from(SIZE[1]))?;
                let over = OverBuffer::new(under, 0, APART, u64::from(ROW));
                let first = Held {
                    of: first,
                    resource: b.target(&TargetSpec::read(FORMAT, SIZE).over_buffer(over))?,
                };
                let then = Held::new(b, heap, then)?;
                let written = vec![
                    first.written(b, &mut fence, 4)?,
                    then.written(b, &mut fence, 13)?,
                ];
                let into = b.zeroed(LENGTH)?;
                let read = fence.around(then.copied(into));
                run(b, vec![written, vec![read]], Between::CommandBuffers)?;
                then.shows(b, "the-last", into)
            });
        }
    }
}

fn drawn(b: &mut Bench<'_>) {
    for (name, between) in [
        ("one-command-buffer", Between::Encoders),
        ("a-command-buffer-each", Between::CommandBuffers),
        ("two-queues", Between::Queues),
    ] {
        b.row(name, |b| {
            let heap = untracked(b)?;
            let mut fence = InOrder::new(b)?;
            let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
            let corners = b.floats(&CORNERS)?;
            let mut held = Vec::new();
            for of in [Use::Color, Use::Stored, Use::Uploaded] {
                held.push(Held::new(b, heap, of)?);
            }
            let mut uses = Vec::new();
            let mut screens = Vec::new();
            for turn in 0..9u32 {
                let held = &held[(turn % 3) as usize];
                let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                let steps = drawing((reads, corners), held.resource, WHOLE);
                uses.push(vec![
                    held.written(b, &mut fence, 2 + 5 * turn)?,
                    pass(
                        vec![PassColor::cleared(screen, [0.0; 4])],
                        None,
                        fence.within(steps),
                    ),
                ]);
                screens.push(screen);
            }
            run(b, uses, between)?;
            for (turn, screen) in screens.into_iter().enumerate() {
                b.shows_texels(&format!("turn-{turn}"), screen, SIZE, Element::U8, 4)?;
            }
            Ok::<(), Abort>(())
        });
    }
}

fn barriers(b: &mut Bench<'_>) {
    const TURNS: u32 = 6;
    for (kind, dispatching) in [
        ("serial", Dispatching::Serial),
        ("concurrent", Dispatching::Concurrent),
    ] {
        for (name, by_scope) in [("scope", true), ("resources", false)] {
            b.row(&format!("{kind}/{name}"), |b| {
                let heap = untracked(b)?;
                let copies = b.kernel("compute_orders", "copy_words")?;
                let writes = b.kernel("hsw_storage_writes", "hsw_write")?;
                let reads = b.kernel("rows/rows", "rows_copy")?;
                let (width, sizes) = (b.words(&[SIZE[0]])?, b.zeroed(16)?);
                let words = Held::new(b, heap, Use::Words)?.resource;
                let texels = Held::new(b, heap, Use::Stored)?.resource;
                let mut steps = Vec::new();
                let mut left = Vec::new();
                let mut behind: Option<Vec<PassResource>> = None;
                for turn in 0..TURNS {
                    let contents = window(3 + turn);
                    let into = b.zeroed(LENGTH)?;
                    let screen = b.target(&TargetSpec::read(FORMAT, SIZE).written())?;
                    let of_words = |pipeline, from, into| {
                        (
                            pipeline,
                            vec![from, into],
                            Vec::new(),
                            [WORDS, 1, 1],
                            [4, 1, 1],
                        )
                    };
                    let of_texels = |pipeline, buffers, textures| {
                        let grid = [SIZE[0], SIZE[1], 1];
                        (pipeline, buffers, textures, grid, [4, 2, 1])
                    };
                    let (dispatches, place) = if turn % 2 == 0 {
                        left.push((into, None));
                        let from = b.buffer(&contents)?;
                        let written = of_words(copies, from, words);
                        (
                            [written, of_words(copies, words, into)],
                            PassResource::Buffer(words),
                        )
                    } else {
                        left.push((into, Some(screen)));
                        let floats: Vec<f32> = (contents.chunks(4))
                            .flat_map(|t| [t[2], t[1], t[0], t[3]])
                            .map(|code| f32::from(code) / 255.0)
                            .collect();
                        let floats = b.floats(&floats)?;
                        let written = of_texels(writes, vec![floats, width], vec![texels]);
                        (
                            [written, of_texels(reads, vec![sizes], vec![texels, screen])],
                            PassResource::Texture(texels),
                        )
                    };
                    for (pipeline, buffers, textures, grid, threads) in dispatches {
                        if let Some(resources) = behind.take() {
                            steps.push(match by_scope {
                                true => ComputeStep::BarrierScope {
                                    scope: SCOPE_BUFFERS | SCOPE_TEXTURES,
                                },
                                false => ComputeStep::BarrierResources { resources },
                            });
                        }
                        steps.push(ComputeStep::Pipeline(pipeline));
                        steps.extend((0..).zip(buffers).map(|(index, buffer)| {
                            ComputeStep::Buffer {
                                buffer,
                                offset: 0,
                                index,
                            }
                        }));
                        steps.extend(
                            (0..)
                                .zip(textures)
                                .map(|(index, texture)| ComputeStep::Texture { texture, index }),
                        );
                        steps.push(ComputeStep::DispatchThreads { grid, threads });
                        behind = Some(vec![place]);
                    }
                    // The next turn's resource lies where this one's does.
                    behind = Some(vec![
                        PassResource::Buffer(words),
                        PassResource::Texture(texels),
                    ]);
                }
                b.compute_as(dispatching, &steps)?;
                for (turn, (into, screen)) in left.into_iter().enumerate() {
                    let name = format!("turn-{turn}");
                    match screen {
                        Some(screen) => b.shows_texels(&name, screen, SIZE, Element::U8, 4)?,
                        None => shows(b, &name, into)?,
                    }
                }
                Ok(())
            });
        }
    }
}

fn read_on(b: &mut Bench<'_>) {
    const FIXTURE: &str = "harness/workloads";
    // Whole numbers of a format that keeps every one.
    const LONG: usize = (16 * WORDS) as usize;
    for since in ["nothing", "an-offset", "bytes", "another-buffer"] {
        b.row(&format!("{since}-set-since"), |b| {
            let heap = untracked(b)?;
            let (writes, reads) = (
                b.kernel(FIXTURE, "texels_in")?,
                b.kernel(FIXTURE, "texels_out")?,
            );
            let own = TargetSpec::read(PixelFormat::RGBA32Float, SIZE).written();
            let spec = own.placed(heap, PLACE);
            let first = b.target(&spec)?;
            // One of its own memory, until the pass makes the second.
            let second = b.target(&own)?;
            let contents: Vec<f32> = (1..=4 * WORDS).map(|at| at as f32).collect();
            let contents = b.floats(&contents)?;
            let (into, other) = (b.zeroed(2 * LONG)?, b.zeroed(2 * LONG)?);
            let width = || ComputeStep::Bytes {
                bytes: SIZE[0].to_le_bytes().to_vec(),
                index: 1,
            };
            let to = |buffer| ComputeStep::Buffer {
                buffer,
                offset: 0,
                index: 0,
            };
            let runs = || ComputeStep::DispatchThreads {
                grid: [SIZE[0], SIZE[1], 1],
                threads: [4, 2, 1],
            };
            let of = |pipeline, buffer| {
                [
                    ComputeStep::Pipeline(pipeline),
                    ComputeStep::Texture {
                        texture: first,
                        index: 0,
                    },
                    to(buffer),
                    width(),
                    runs(),
                ]
            };
            let mut steps = Vec::from(of(writes, contents));
            steps.push(ComputeStep::BarrierResources {
                resources: vec![PassResource::Texture(first)],
            });
            steps.extend(of(reads, into));
            steps.push(ComputeStep::NewTexture {
                spec: Box::new(spec),
                texture: second,
            });
            steps.extend(match since {
                "an-offset" => Some(ComputeStep::BufferOffset {
                    offset: LONG as u64,
                    index: 0,
                }),
                "bytes" => Some(width()),
                "another-buffer" => Some(to(other)),
                _ => None,
            });
            steps.push(runs());
            b.compute(&steps)?;
            for (name, buffer) in [("into", into), ("another", other)] {
                let texels = b.read(buffer, 2 * LONG)?;
                b.shows(name, texels, Element::F32, 16 * SIZE[0]);
            }
            Ok(())
        });
    }
}

//! What a command that reaches a buffer and a texture through an argument buffer finds of the
//! commands before it, with the declarations Metal asks for (`useResource:usage:`) and no fence.
//!
//! - `argument-buffers-in-turn-in-one-encoder`: one compute encoder, serial, or concurrent with a
//!   barrier of either form between its dispatches.
//! - `argument-buffers-in-turn-between-encoders`: each writer and each reader an encoder of one
//!   command buffer.
//! - `argument-buffers-in-turn-between-command-buffers`: each a command buffer of one queue, with none
//!   waited for.
//! - `argument-buffers-in-turn-over-a-tracked-heap`: the second case with both resources in a tracked
//!   placement heap, a reader declaring the heap alone (`useHeap:`), which orders it behind the
//!   writes of the heap's resources.
//!
//! - `argument-buffers-of-a-texture-over-a-heap-s-buffer`: words and a texture over the bytes behind
//!   them, all one buffer of a tracked heap, which a copy or a kernel writes and a kernel or a draw
//!   reads through an argument buffer, declared as resources or by their heap, in each call that
//!   declares one (`useHeap:`, `useHeaps:count:`, and a render encoder's two with stages and two
//!   without). The texture's rows follow one another, or have 256 bytes between them.
//! - `argument-buffers-that-write-a-texture-over-a-buffer`: a texture over a shared buffer, and words
//!   in a buffer of their own, which a kernel or a draw writes through an argument buffer and the
//!   next command reads: a kernel at slots or through the argument buffer, in the writer's own
//!   encoder (serial, or concurrent behind a barrier) or in one of its own, a draw, or copies. No
//!   command names the buffer under the texture, so nothing but the texture tells what was written.
//! - `argument-buffers-that-write-a-texture-over-a-managed-buffer`: the same over a managed buffer,
//!   which the writer declares written too, behind the texture.
//! - `argument-buffers-that-write-over-a-managed-buffer-between-command-buffers`: the same with each
//!   writer and each reader in a command buffer of its own, committed one right behind the other.
//!
//! - `argument-buffers-beside-a-texture-over-the-same-bytes`: the texture in a placement heap with
//!   another over the same bytes, which no command writes or reads, both declared read and written by
//!   every encoder, as a program that declares each member of a residency set does: in one encoder,
//!   in an encoder a command, and in a command buffer a command.
//! - `a-cleared-texture-beside-another-over-its-bytes`: a texture in a placement heap that a pass
//!   clears, and another over the same bytes that no command uses. An encoder behind the pass
//!   declares both read and written and its kernel touches neither: a declaration writes nothing, so
//!   the first holds its clear.
//!
//! A writer leaves a number in each of 65,536 words and texels, a reader counts those that hold it
//! and those that hold the number of the writer before, and the two take three turns. So a reader
//! that ran ahead of its writer counts old numbers, and a writer that ran ahead of the reader before
//! it leaves that one new ones. Each thread runs 64 rounds of arithmetic to its number, and a reader
//! starts with what its writer writes last. A row names the writer and the reader; one of them at
//! least reaches both resources through an argument buffer, or through one another names.
//!
//! The declared usage is what each function does: Apple's documentation leaves a use it does not name
//! undefined, so no row holds one.
//!
//! Every count is of whole numbers, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! A command is at most 65,536 threads or pixels of under 200 rounds each, every index lies inside its
//! buffer by the fixture's constants, and nothing waits on a value the GPU writes.

use super::frame_steps::over_words;
use super::frame_targets::pass;
use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{
    ComputeStep, Dispatching, PassResource, SCOPE_BUFFERS, USAGE_READ, USAGE_WRITE,
};
use crate::heap_query::HeapSpec;
use crate::render::{
    ColorState, OverBuffer, PassColor, Queued, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StepResource, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_query::Storage;
use crate::transcript::Element;
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{
    ColorWriteMask, PixelFormat, PrimitiveType, RenderStages, ResourceUsage,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("argument-buffers-in-turn-in-one-encoder", in_one_encoder),
        Scene::new("argument-buffers-in-turn-between-encoders", |b| {
            between(b, false, |b, turns| {
                b.render(&turns.into_iter().flatten().collect::<Vec<_>>())
            });
        }),
        Scene::new("argument-buffers-in-turn-over-a-tracked-heap", |b| {
            between(b, true, |b, turns| {
                b.render(&turns.into_iter().flatten().collect::<Vec<_>>())
            });
        }),
        Scene::new(
            "argument-buffers-of-a-texture-over-a-heap-s-buffer",
            over_a_buffer,
        )
        .costing(60),
        Scene::new("argument-buffers-that-write-a-texture-over-a-buffer", |b| {
            written_over_a_buffer(b, false, false)
        }),
        Scene::new(
            "argument-buffers-that-write-a-texture-over-a-managed-buffer",
            |b| written_over_a_buffer(b, true, false),
        ),
        Scene::new(
            // Row: Argument buffers tier 2, from Apple6
            "argument-buffers-that-write-over-a-managed-buffer-between-command-buffers",
            |b| written_over_a_buffer(b, true, true),
        ),
        Scene::new("argument-buffers-in-turn-between-command-buffers", |b| {
            between(b, false, |b, turns| {
                let queued: Vec<Queued> = (turns.into_iter())
                    .map(|work| Queued { other: false, work })
                    .collect();
                b.render_on_queues(&queued)
            });
        }),
        // Row: Argument buffers tier 2, from Apple6
        Scene::new(
            "argument-buffers-beside-a-texture-over-the-same-bytes",
            beside_another,
        ),
        // Row: Argument buffers tier 2, from Apple6
        Scene::new(
            "a-cleared-texture-beside-another-over-its-bytes",
            cleared_beside_another,
        ),
    ]
}

const TURNS: &str = "shader_programs/argument_turns";
/// The fixture's `SIDE` and `ROUNDS`.
const SIDE: u32 = 256;
const ROUNDS: u32 = 64;
const SIZE: [u32; 2] = [SIDE; 2];
const WORDS: usize = (SIDE * SIDE) as usize;
const TARGET: TargetSpec = TargetSpec::read(PixelFormat::R32Uint, SIZE).written();
/// The heap's bytes: the buffer lies at its start and the texture at its middle.
const HEAP: u64 = 4 << 20;
const TURN_COUNT: u32 = 3;
/// The bytes a reader counts into.
const COUNTS: usize = 16;
/// `MTLBarrierScopeTextures`.
const SCOPE_TEXTURES: u64 = 1 << 1;

/// How a kernel reaches the buffer and the texture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reach {
    Slots,
    Held,
    /// Through an argument buffer whose pointer another argument buffer holds.
    Nested,
}

impl Reach {
    const EVERY: [(&'static str, Self); 3] = [
        ("slots", Self::Slots),
        ("an-argument-buffer", Self::Held),
        ("a-nested-argument-buffer", Self::Nested),
    ];
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Writer {
    Kernel(Reach),
    /// A fragment function that writes both through the argument buffer.
    Fragment,
    /// A pass whose target the texture is, its fragment function writing the words.
    Target,
    /// Copies from a buffer of the host's.
    Blit,
}

impl Writer {
    const EVERY: [(&'static str, Self); 6] = [
        ("a-kernel-by-slots", Self::Kernel(Reach::Slots)),
        ("a-kernel", Self::Kernel(Reach::Held)),
        ("a-kernel-nested", Self::Kernel(Reach::Nested)),
        ("a-fragment", Self::Fragment),
        ("a-target", Self::Target),
        ("a-blit", Self::Blit),
    ];

    const fn by_argument_buffer(self) -> bool {
        !matches!(self, Self::Kernel(Reach::Slots) | Self::Blit)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reader {
    Kernel(Reach),
    /// A draw whose vertex function and whose fragment function read both.
    Draw,
    /// Copies, whose results a kernel counts behind the last turn.
    Blit,
}

impl Reader {
    const EVERY: [(&'static str, Self); 5] = [
        ("a-kernel-by-slots", Self::Kernel(Reach::Slots)),
        ("a-kernel", Self::Kernel(Reach::Held)),
        ("a-kernel-nested", Self::Kernel(Reach::Nested)),
        ("a-draw", Self::Draw),
        ("a-blit", Self::Blit),
    ];

    const fn by_argument_buffer(self) -> bool {
        !matches!(self, Self::Kernel(Reach::Slots) | Self::Blit)
    }
}

/// The number the fixture's `left_by` gives.
fn left_by(turn: u32, element: u32) -> u32 {
    (0..ROUNDS).fold(turn.wrapping_mul(0x9e37_79b1) ^ element, |x, _| {
        let x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        x ^ x >> 13
    })
}

/// The buffer and the texture, and the argument buffers that hold them.
#[derive(Clone, Copy)]
struct Things {
    words: Handle,
    texture: Handle,
    held: Handle,
    outer: Handle,
    /// The four counts of each turn's reader.
    counts: Handle,
    /// The heap both lie in, which a reader declares in their place, and how.
    heap: Option<(Handle, Heaps)>,
    /// The buffer under the texture, which a writer declares behind it.
    under: Option<Handle>,
    /// A texture over the texture's own bytes, which every kernel's encoder declares with it.
    beside: Option<Handle>,
}

/// The call that declares a heap.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Heaps {
    /// `useHeap:`, and `useHeap:stages:` of a render encoder.
    One,
    /// `useHeaps:count:`, and `useHeaps:count:stages:`.
    Several,
    /// A render encoder's calls without stages.
    OneWithoutStages,
    SeveralWithoutStages,
}

impl Things {
    fn new(b: &mut Bench<'_>, in_a_heap: bool) -> Result<Self, Abort> {
        let heap = in_a_heap.then(|| tracked_heap(b)).transpose()?;
        let (words, texture) = match heap {
            Some(heap) => (
                b.heap_buffer(heap, 0, 4 * WORDS as u64)?,
                b.target(&TARGET.placed(heap, HEAP / 2))?,
            ),
            None => (b.private(4 * WORDS)?, texture(b)?),
        };
        Self::of(b, words, texture, heap.map(|heap| (heap, Heaps::One)))
    }

    /// These two, `heap` the one they lie in and the call that declares it.
    fn of(
        b: &mut Bench<'_>,
        words: Handle,
        texture: Handle,
        heap: Option<(Handle, Heaps)>,
    ) -> Result<Self, Abort> {
        let held = b.arguments(&[
            ArgumentSlot::Address {
                buffer: words,
                offset: 0,
            },
            ArgumentSlot::Texture(texture),
            ArgumentSlot::Texture(texture),
        ])?;
        let outer = b.arguments(&[ArgumentSlot::Address {
            buffer: held,
            offset: 0,
        }])?;
        let counts = b.zeroed(COUNTS * TURN_COUNT as usize)?;
        Ok(Self {
            words,
            texture,
            held,
            outer,
            counts,
            heap,
            under: None,
            beside: None,
        })
    }

    fn resources(&self) -> Vec<PassResource> {
        let mut resources = vec![
            PassResource::Buffer(self.words),
            PassResource::Texture(self.texture),
        ];
        resources.extend(self.under.map(PassResource::Buffer));
        resources.extend(self.beside.map(PassResource::Texture));
        resources
    }

    /// The declarations of an encoder whose kernels reach them as `reach` with `usage`.
    fn declared(&self, reach: Reach, usage: u64) -> Vec<ComputeStep> {
        let mut steps = Vec::new();
        if reach != Reach::Slots {
            steps.push(match self.heap.filter(|_| usage == USAGE_READ) {
                Some((heap, Heaps::One | Heaps::OneWithoutStages)) => ComputeStep::UseHeap { heap },
                Some((heap, _)) => ComputeStep::UseHeaps { heaps: vec![heap] },
                None => ComputeStep::UseResources {
                    resources: self.resources(),
                    usage,
                },
            });
        }
        if reach == Reach::Nested {
            steps.push(ComputeStep::UseResource {
                resource: PassResource::Buffer(self.held),
                usage: USAGE_READ,
            });
        }
        steps
    }

    /// The steps that run `kernel`, which reaches them as `reach`, for `turn`, and counts where it
    /// `reads`.
    fn dispatched(
        &self,
        kernel: Handle,
        reach: Reach,
        (turn, reads): (u32, bool),
    ) -> Vec<ComputeStep> {
        let first = match reach {
            Reach::Slots => self.words,
            Reach::Held => self.held,
            Reach::Nested => self.outer,
        };
        let mut steps = vec![
            ComputeStep::Pipeline(kernel),
            ComputeStep::Buffer {
                buffer: first,
                offset: 0,
                index: 0,
            },
            ComputeStep::Bytes {
                bytes: turn.to_le_bytes().to_vec(),
                index: 1,
            },
        ];
        if reads {
            steps.push(ComputeStep::Buffer {
                buffer: self.counts,
                offset: COUNTS as u64 * u64::from(turn - 1),
                index: 2,
            });
        }
        if reach == Reach::Slots {
            steps.push(ComputeStep::Texture {
                texture: self.texture,
                index: 0,
            });
        }
        steps.push(ComputeStep::DispatchThreads {
            grid: [SIDE, SIDE, 1],
            threads: [8, 8, 1],
        });
        steps
    }

    fn shows(&self, b: &mut Bench<'_>) -> Result<(), Abort> {
        let bytes = b.read(self.counts, COUNTS * TURN_COUNT as usize)?;
        b.shows("counts", bytes, Element::U32, 4);
        Ok(())
    }
}

fn tracked_heap(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    b.heap(&HeapSpec::placement(HEAP, Storage::Private).tracked(HazardTrackingMode::Tracked))
}

fn texture(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    b.target(&TARGET)
}

fn writes(b: &mut Bench<'_>, reach: Reach) -> Result<Handle, Abort> {
    let entry = match reach {
        Reach::Slots => "at_write_slots",
        Reach::Held => "at_write",
        Reach::Nested => "at_write_nested",
    };
    b.kernel(TURNS, entry)
}

fn reads(b: &mut Bench<'_>, reach: Reach) -> Result<Handle, Abort> {
    let entry = match reach {
        Reach::Slots => "at_read_slots",
        Reach::Held => "at_read",
        Reach::Nested => "at_read_nested",
    };
    b.kernel(TURNS, entry)
}

fn in_one_encoder(b: &mut Bench<'_>) {
    let orders = [
        ("serial", Dispatching::Serial),
        ("behind-a-scope", Dispatching::Concurrent),
        ("behind-its-resources", Dispatching::Concurrent),
    ];
    for (order, dispatching) in orders {
        for (writer_name, writer) in Reach::EVERY {
            for (reader_name, reader) in Reach::EVERY {
                if writer == Reach::Slots && reader == Reach::Slots {
                    continue;
                }
                b.row(&format!("{order}/{writer_name}/{reader_name}"), |b| {
                    let things = Things::new(b, false)?;
                    let between = match order {
                        "serial" => None,
                        "behind-a-scope" => Some(ComputeStep::BarrierScope {
                            scope: SCOPE_BUFFERS | SCOPE_TEXTURES,
                        }),
                        _ => Some(ComputeStep::BarrierResources {
                            resources: things.resources(),
                        }),
                    };
                    let steps = in_turn(b, &things, (writer, reader), between.as_ref())?;
                    b.compute_as(dispatching, &steps)?;
                    things.shows(b)
                });
            }
        }
    }
}

/// The steps of one encoder in which a kernel writes and a kernel reads in turn, with `between`
/// behind each.
fn in_turn(
    b: &mut Bench<'_>,
    things: &Things,
    (writer, reader): (Reach, Reach),
    between: Option<&ComputeStep>,
) -> Result<Vec<ComputeStep>, Abort> {
    let (write, read) = (writes(b, writer)?, reads(b, reader)?);
    let mut steps = things.declared(writer, USAGE_READ | USAGE_WRITE);
    steps.extend(things.declared(reader, USAGE_READ | USAGE_WRITE));
    for turn in 1..=TURN_COUNT {
        steps.extend(things.dispatched(write, writer, (turn, false)));
        steps.extend(between.cloned());
        steps.extend(things.dispatched(read, reader, (turn, true)));
        steps.extend(between.cloned());
    }
    Ok(steps)
}

/// The texture and another over the same bytes of a heap, both declared read and written for each
/// kernel that reaches the first through its argument buffer.
fn beside_another(b: &mut Bench<'_>) {
    const USAGE: u64 = USAGE_READ | USAGE_WRITE;
    let writers = [
        ("a-kernel-by-slots", Reach::Slots),
        ("a-kernel", Reach::Held),
    ];
    for order in ["serial", "behind-a-scope", "encoders", "command-buffers"] {
        for (writer_name, writer) in writers {
            b.row(&format!("{order}/{writer_name}/a-kernel"), |b| {
                let heap = tracked_heap(b)?;
                let words = b.private(4 * WORDS)?;
                let [image, other] = [
                    b.target(&TARGET.placed(heap, 0))?,
                    b.target(&TARGET.placed(heap, 0))?,
                ];
                let mut things = Things::of(b, words, image, None)?;
                things.beside = Some(other);
                let reaches = (writer, Reach::Held);
                match order {
                    "serial" => {
                        let steps = in_turn(b, &things, reaches, None)?;
                        b.compute_as(Dispatching::Serial, &each_once(steps))?;
                    }
                    "behind-a-scope" => {
                        let scope = SCOPE_BUFFERS | SCOPE_TEXTURES;
                        let between = ComputeStep::BarrierScope { scope };
                        let steps = in_turn(b, &things, reaches, Some(&between))?;
                        b.compute_as(Dispatching::Concurrent, &each_once(steps))?;
                    }
                    _ => {
                        let (write, read) = (writes(b, writer)?, reads(b, Reach::Held)?);
                        let mut work = Vec::new();
                        for turn in 1..=TURN_COUNT {
                            for (kernel, reach, reads) in
                                [(write, writer, false), (read, Reach::Held, true)]
                            {
                                let mut steps = things.declared(Reach::Held, USAGE);
                                steps.extend(things.dispatched(kernel, reach, (turn, reads)));
                                work.push(encoder(steps));
                            }
                        }
                        if order == "encoders" {
                            b.render(&work)?;
                        } else {
                            let one = |work| Queued {
                                other: false,
                                work: vec![work],
                            };
                            let queued: Vec<Queued> = work.into_iter().map(one).collect();
                            b.render_on_queues(&queued)?;
                        }
                    }
                }
                things.shows(b)
            });
        }
    }
}

/// A texture of a heap a pass clears, and what it holds behind an encoder that declares it and
/// another over the same bytes read and written, whose kernel writes words of a buffer alone.
fn cleared_beside_another(b: &mut Bench<'_>) {
    // The words the kernel writes among (`words_beside_texels`).
    const WRITTEN: usize = 4 * 84 * 64;
    let formats = [
        ("rgba8", PixelFormat::RGBA8Unorm, 1024, Element::U8),
        ("bgra8", PixelFormat::BGRA8Unorm, 1024, Element::U8),
        ("rgba16f", PixelFormat::RGBA16Float, 256, Element::F16),
    ];
    for (row, format, side, element) in formats {
        b.row(row, |b| {
            let heap = HeapSpec::placement(4 * HEAP, Storage::Private);
            let heap = b.heap(&heap.tracked(HazardTrackingMode::Tracked))?;
            let spec = TargetSpec::read(format, [side; 2]).written();
            let [image, other] = [
                b.target(&spec.placed(heap, 0))?,
                b.target(&spec.placed(heap, 0))?,
            ];
            let words = b.zeroed(WRITTEN)?;
            let apart = texture(b)?;
            let held = b.arguments(&[
                ArgumentSlot::Texture(apart),
                ArgumentSlot::Address {
                    buffer: words,
                    offset: 0,
                },
            ])?;
            let kernel = b.kernel("shader_programs/words_beside_texels", "wbt_words")?;
            // Eighths, which each format holds within half a code of 255.
            let clear = PassColor::cleared(image, [0.0, 0.125, 0.875, 1.0]);
            b.render(&[
                RenderWork::Pass(RenderPass::clearing(vec![clear])),
                encoder(vec![
                    ComputeStep::UseResources {
                        usage: USAGE_READ | USAGE_WRITE,
                        resources: vec![
                            PassResource::Texture(image),
                            PassResource::Texture(other),
                            PassResource::Texture(apart),
                            PassResource::Buffer(words),
                        ],
                    },
                    ComputeStep::Pipeline(kernel),
                    ComputeStep::Buffer {
                        buffer: held,
                        offset: 0,
                        index: 0,
                    },
                    ComputeStep::DispatchThreads {
                        grid: [64, 32, 1],
                        threads: [8, 8, 1],
                    },
                ]),
            ])?;
            b.shows_texels("texels", image, [16; 2], element, 4)
        });
    }
}

/// A compute encoder of `steps`.
fn encoder(steps: Vec<ComputeStep>) -> RenderWork {
    RenderWork::Compute {
        dispatching: Dispatching::Serial,
        steps,
    }
}

/// The work of `writer` for `turn`.
fn written(
    b: &mut Bench<'_>,
    things: &Things,
    writer: Writer,
    turn: u32,
) -> Result<Vec<RenderWork>, Abort> {
    Ok(match writer {
        Writer::Kernel(reach) => {
            let kernel = writes(b, reach)?;
            let mut steps = things.declared(reach, USAGE_WRITE);
            steps.extend(things.dispatched(kernel, reach, (turn, false)));
            vec![encoder(steps)]
        }
        Writer::Fragment | Writer::Target => {
            let target = writer == Writer::Target;
            let colors = [Some(ColorState::new(PixelFormat::R32Uint).masked(
                match target {
                    true => ColorWriteMask::ALL,
                    false => ColorWriteMask::NONE,
                },
            ))];
            let fragment = if target { "at_return" } else { "at_store" };
            let spec = RenderPipelineSpec::new("at_cover", fragment, &colors);
            let mut steps = vec![
                RenderStep::Pipeline(b.pipeline(TURNS, &spec)?),
                RenderStep::UseResourceInStages {
                    resource: StepResource::Buffer(things.words),
                    usage: ResourceUsage::WRITE,
                    stages: RenderStages::FRAGMENT,
                },
                RenderStep::fragment_buffer(things.held, 0),
                RenderStep::fragment_buffer(b.words(&[turn])?, 1),
            ];
            let into = if target {
                things.texture
            } else {
                steps.push(RenderStep::UseResourceInStages {
                    resource: StepResource::Texture(things.texture),
                    usage: ResourceUsage::WRITE,
                    stages: RenderStages::FRAGMENT,
                });
                steps.extend(things.under.map(|under| RenderStep::UseResourceInStages {
                    resource: StepResource::Buffer(under),
                    usage: ResourceUsage::WRITE,
                    stages: RenderStages::FRAGMENT,
                }));
                texture(b)?
            };
            steps.push(draw(PrimitiveType::Triangle, 3));
            let color = PassColor::cleared(into, [0.0; 4]);
            vec![pass(vec![color], None, steps)]
        }
        Writer::Blit => {
            let from = b.words(&numbers(turn))?;
            vec![
                copied(from, things.words, WORDS),
                RenderWork::WriteTexture {
                    from,
                    offset: 0,
                    row_pitch: 4 * SIDE,
                    size: SIZE,
                    texture: things.texture,
                },
            ]
        }
    })
}

/// The work of `reader` for `turn`, and what counts behind every turn.
fn read(
    b: &mut Bench<'_>,
    things: &Things,
    reader: Reader,
    turn: u32,
) -> Result<[Vec<RenderWork>; 2], Abort> {
    Ok(match reader {
        Reader::Kernel(reach) => {
            let kernel = reads(b, reach)?;
            let mut steps = things.declared(reach, USAGE_READ);
            steps.extend(things.dispatched(kernel, reach, (turn, true)));
            [vec![encoder(steps)], Vec::new()]
        }
        Reader::Draw => {
            let colors = [Some(
                ColorState::new(PixelFormat::R32Uint).masked(ColorWriteMask::NONE),
            )];
            let spec = RenderPipelineSpec::new("at_cover_fresh", "at_tell", &colors);
            let number = b.words(&[turn])?;
            let stages = RenderStages::VERTEX | RenderStages::FRAGMENT;
            let steps = vec![
                RenderStep::Pipeline(b.pipeline(TURNS, &spec)?),
                match things.heap {
                    Some((heap, Heaps::One)) => RenderStep::UseHeapInStages { heap, stages },
                    Some((heap, Heaps::Several)) => RenderStep::UseHeapsInStages {
                        heaps: vec![heap],
                        stages,
                    },
                    Some((heap, Heaps::OneWithoutStages)) => RenderStep::UseHeap(heap),
                    Some((heap, Heaps::SeveralWithoutStages)) => RenderStep::UseHeaps(vec![heap]),
                    None => RenderStep::UseResources {
                        resources: vec![
                            StepResource::Buffer(things.words),
                            StepResource::Texture(things.texture),
                        ],
                        usage: ResourceUsage::READ,
                    },
                },
                RenderStep::vertex_buffer(things.held, 0),
                RenderStep::vertex_buffer(number, 1),
                RenderStep::fragment_buffer(things.held, 0),
                RenderStep::fragment_buffer(number, 1),
                RenderStep::FragmentBuffer {
                    buffer: things.counts,
                    offset: COUNTS as u64 * u64::from(turn - 1),
                    index: 2,
                },
                draw(PrimitiveType::Triangle, 3),
            ];
            let color = PassColor::cleared(texture(b)?, [0.0; 4]);
            [vec![pass(vec![color], None, steps)], Vec::new()]
        }
        Reader::Blit => {
            let kept = Things {
                words: b.private(4 * WORDS)?,
                texture: texture(b)?,
                ..*things
            };
            let copies = vec![
                copied(things.words, kept.words, WORDS),
                RenderWork::CopyTexture {
                    from: things.texture,
                    from_origin: [0, 0],
                    size: SIZE,
                    into: kept.texture,
                    into_origin: [0, 0],
                },
            ];
            let kernel = reads(b, Reach::Slots)?;
            let counted = encoder(kept.dispatched(kernel, Reach::Slots, (turn, true)));
            [copies, vec![counted]]
        }
    })
}

/// A row for each writer and each reader, one of them at least through an argument buffer, whose work
/// `run` runs in its order, the resources in a heap or not.
fn between(
    b: &mut Bench<'_>,
    in_a_heap: bool,
    run: fn(&mut Bench<'_>, Vec<Vec<RenderWork>>) -> Result<(), Abort>,
) {
    for (writer_name, writer) in Writer::EVERY {
        for (reader_name, reader) in Reader::EVERY {
            if !writer.by_argument_buffer() && !reader.by_argument_buffer() {
                continue;
            }
            b.row(&format!("{writer_name}/{reader_name}"), |b| {
                let things = Things::new(b, in_a_heap)?;
                let (mut turns, mut counted) = (Vec::new(), Vec::new());
                for turn in 1..=TURN_COUNT {
                    turns.push(written(b, &things, writer, turn)?);
                    let [reads, counts] = read(b, &things, reader, turn)?;
                    turns.push(reads);
                    counted.extend(counts);
                }
                if !counted.is_empty() {
                    turns.push(counted);
                }
                run(b, turns)?;
                things.shows(b)
            });
        }
    }
}

fn over_a_buffer(b: &mut Bench<'_>) {
    const TEXELS: usize = 4 * WORDS;
    let readers = [
        ("a-kernel", Reader::Kernel(Reach::Held)),
        ("a-draw", Reader::Draw),
    ];
    let declarations = [
        ("the-resources", None),
        ("the-heap", Some(Heaps::One)),
        ("the-heaps", Some(Heaps::Several)),
        ("the-heap-without-stages", Some(Heaps::OneWithoutStages)),
        (
            "the-heaps-without-stages",
            Some(Heaps::SeveralWithoutStages),
        ),
    ];
    for (declared, by_heap) in declarations {
        for (rows, row) in [("rows-in-turn", SIDE as usize), ("rows-apart", 320)] {
            for writer in ["a-copy", "a-kernel"] {
                for (reader_name, reader) in readers {
                    // A compute encoder's calls state no stages.
                    let without_stages = matches!(
                        by_heap,
                        Some(Heaps::OneWithoutStages | Heaps::SeveralWithoutStages)
                    );
                    if without_stages && reader != Reader::Draw {
                        continue;
                    }
                    b.row(&format!("{declared}/{rows}/{writer}/{reader_name}"), |b| {
                        let words = WORDS + row * SIDE as usize;
                        let heap = tracked_heap(b)?;
                        let into = b.heap_buffer(heap, 0, 4 * words as u64)?;
                        let row_bytes = 4 * u64::from(SIDE);
                        let over = OverBuffer::new(into, TEXELS as u64, 4 * row as u64, row_bytes);
                        let spec = TargetSpec::read(PixelFormat::R32Uint, SIZE).over_buffer(over);
                        let texture = b.target(&spec)?;
                        let things =
                            Things::of(b, into, texture, by_heap.map(|call| (heap, call)))?;
                        let copies = b.kernel("compute_orders", "copy_words")?;
                        let mut work = Vec::new();
                        for turn in 1..=TURN_COUNT {
                            let mut left = numbers(turn);
                            for y in 0..SIDE as usize {
                                left.extend_from_within(y * SIDE as usize..(y + 1) * SIDE as usize);
                                left.resize(WORDS + (y + 1) * row, 0);
                            }
                            let from = b.words(&left)?;
                            work.push(match writer {
                                "a-copy" => copied(from, into, words),
                                _ => over_words(copies, vec![(from, 0), (into, 0)], words as u32),
                            });
                            work.extend(read(b, &things, reader, turn)?.concat());
                        }
                        b.render(&work)?;
                        things.shows(b)
                    });
                }
            }
        }
    }
}

/// The texture over a shared buffer that nothing declares, or over a `managed` one that a writer
/// declares written behind the texture. Where `apart`, each encoder is a command buffer of its own,
/// in no other order.
fn written_over_a_buffer(b: &mut Bench<'_>, managed: bool, apart: bool) {
    let orders = match apart {
        true => &[("command-buffers", None)][..],
        false => &[
            ("one-encoder", Some(Dispatching::Serial)),
            ("behind-a-scope", Some(Dispatching::Concurrent)),
            ("encoders", None),
        ],
    };
    let writers = [
        ("a-kernel", Writer::Kernel(Reach::Held)),
        ("a-fragment", Writer::Fragment),
    ];
    let readers = [
        ("a-kernel-by-slots", Reader::Kernel(Reach::Slots)),
        ("a-kernel", Reader::Kernel(Reach::Held)),
        ("a-draw", Reader::Draw),
        ("a-blit", Reader::Blit),
    ];
    for (rows, row) in [("rows-in-turn", SIDE as usize), ("rows-apart", 320)] {
        for &(order, dispatching) in orders {
            for (writer_name, writer) in writers {
                for (reader_name, reader) in readers {
                    let kernels = match (writer, reader) {
                        (Writer::Kernel(write), Reader::Kernel(read)) => Some((write, read)),
                        _ => None,
                    };
                    if dispatching.is_some() && kernels.is_none() {
                        continue;
                    }
                    b.row(
                        &format!("{rows}/{order}/{writer_name}/{reader_name}"),
                        |b| {
                            let length = 4 * row * SIDE as usize;
                            let under = match managed {
                                true => b.managed(&vec![0; length])?,
                                false => b.zeroed(length)?,
                            };
                            let words = b.zeroed(4 * WORDS)?;
                            let row_bytes = 4 * u64::from(SIDE);
                            let over = OverBuffer::new(under, 0, 4 * row as u64, row_bytes);
                            let texture = b.target(&TARGET.over_buffer(over))?;
                            let mut things = Things::of(b, words, texture, None)?;
                            things.under = managed.then_some(under);
                            let mut work = Vec::new();
                            if let (Some(dispatching), Some(kernels)) = (dispatching, kernels) {
                                let between = (dispatching == Dispatching::Concurrent).then_some(
                                    ComputeStep::BarrierScope {
                                        scope: SCOPE_BUFFERS | SCOPE_TEXTURES,
                                    },
                                );
                                let steps = in_turn(b, &things, kernels, between.as_ref())?;
                                let steps = each_once(steps);
                                work.push(RenderWork::Compute { dispatching, steps });
                            } else {
                                let mut counted = Vec::new();
                                for turn in 1..=TURN_COUNT {
                                    work.extend(written(b, &things, writer, turn)?);
                                    let [reads, counts] = read(b, &things, reader, turn)?;
                                    work.extend(reads);
                                    counted.extend(counts);
                                }
                                work.extend(counted);
                            }
                            match apart {
                                true => {
                                    let one = |work| Queued {
                                        other: false,
                                        work: vec![work],
                                    };
                                    let queued: Vec<Queued> = work.into_iter().map(one).collect();
                                    b.render_on_queues(&queued)?;
                                }
                                false => b.render(&work)?,
                            }
                            things.shows(b)
                        },
                    );
                }
            }
        }
    }
}

/// `steps` without those that set at a slot what it holds, or declare what a step before them did:
/// Metal's validation layer refuses the first as redundant.
fn each_once(steps: Vec<ComputeStep>) -> Vec<ComputeStep> {
    let slot = |step: &ComputeStep| match step {
        ComputeStep::Buffer { index, .. } | ComputeStep::Bytes { index, .. } => {
            Some((false, *index))
        }
        ComputeStep::Texture { index, .. } => Some((true, *index)),
        _ => None,
    };
    let mut kept: Vec<ComputeStep> = Vec::new();
    for step in steps {
        let again = match (&step, slot(&step)) {
            (ComputeStep::UseResources { .. }, _) => kept.contains(&step),
            (_, None) => false,
            (_, held) => kept.iter().rev().find(|before| slot(before) == held) == Some(&step),
        };
        if !again {
            kept.push(step);
        }
    }
    kept
}

/// The numbers of `turn`, a word an element.
fn numbers(turn: u32) -> Vec<u32> {
    (0..WORDS as u32).map(|at| left_by(turn, at)).collect()
}

/// The copy of the first `words` words of `from` into `into`.
fn copied(from: Handle, into: Handle, words: usize) -> RenderWork {
    RenderWork::CopyBuffer {
        from,
        from_offset: 0,
        into,
        into_offset: 0,
        length: 4 * words as u64,
    }
}

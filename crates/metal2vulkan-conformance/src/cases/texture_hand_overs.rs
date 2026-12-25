//! What a managed or a shared texture hands from each command that writes it to each that reads it:
//! the host's `replaceRegion:`, blits, kernels, draws, clears, copies and resolves on one side, and a
//! fragment function, a kernel, blits, a pass that loads it and the host's `getBytes:` on the other.
//!
//! - `texture-from-each-writer-to-each-reader`: eight writers and six readers, the reader in the next
//!   command buffer, committed behind the writer's with no wait between.
//! - `texture-from-each-writer-to-each-reader-at-once`: the same in one command buffer.
//! - `texture-written-on-one-queue-read-on-another`: the same behind an event, the reader on the
//!   device's other queue.
//! - `texture-written-over-in-part`: each writer over a part of what each other one left.
//! - `texture-changed-by-host-and-gpu-in-turn`: three rounds of a blit, a kernel or a draw over one
//!   part and the host over another, the picture drawn and read back in each.
//! - `texture-levels-and-slices-from-each-writer`: the three levels of two slices, each written by
//!   another command, then one of them by the host.
//!
//! The host reads a managed texture behind `synchronizeResource:` and a completed command buffer, and
//! writes one no command buffer in flight uses, after the same where the GPU wrote it. What a host
//! reads or keeps without them is not Metal's to say, and no case asks.
//!
//! Every colour is a code of its format or a whole channel, and every edge lies between pixels, so no
//! answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a texel or a rectangle, over textures of 32 by 16
//! texels. The one value a command buffer waits for is signalled by the one committed before it.

use super::frame_steps::{filled, plain, CORNERS};
use super::frame_targets::{drawing, pass};
use super::surface_composites::{
    picture, read, shows, upload, window, FIXTURE, FORMAT, LENGTH, ROW, SIZE, WHOLE,
};
use crate::case::{Abort, Handle};
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, PassColor, Queued, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use crate::values::StoreAction;
use metal2vulkan::metal::{TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("texture-from-each-writer-to-each-reader", |b| {
            crossed(b, Between::CommandBuffers);
        }),
        Scene::new("texture-from-each-writer-to-each-reader-at-once", |b| {
            crossed(b, Between::Encoders);
        }),
        Scene::new("texture-written-on-one-queue-read-on-another", |b| {
            crossed(b, Between::Queues);
        }),
        Scene::new("texture-written-over-in-part", in_part),
        Scene::new("texture-changed-by-host-and-gpu-in-turn", in_turn),
        Scene::new(
            "texture-levels-and-slices-from-each-writer",
            levels_and_slices,
        ),
    ]
}

/// The storage of a texture both the host and the GPU reach.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Storage {
    Managed,
    Shared,
}

impl Storage {
    const EVERY: [(&'static str, Self); 2] = [("managed", Self::Managed), ("shared", Self::Shared)];

    const fn of(self, spec: TargetSpec) -> TargetSpec {
        match self {
            Self::Managed => spec.managed(),
            Self::Shared => spec.shared(),
        }
    }

    /// What the host's reads and writes of `texture` wait for.
    fn synchronized(self, texture: Handle) -> Vec<RenderWork> {
        match self {
            Self::Managed => vec![RenderWork::SynchronizeTexture(texture)],
            Self::Shared => Vec::new(),
        }
    }
}

/// What writes a texture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Writer {
    /// `replaceRegion:`.
    Host,
    /// `copyFromBuffer:toTexture:`.
    Blit,
    /// A kernel's writes.
    Kernel,
    /// `copyFromTexture:toTexture:` from a private texture.
    Copy,
    /// A draw of a private picture.
    Draw,
    /// A pass that clears, and draws nothing.
    Clear,
    /// The resolve of a pass over four samples a pixel.
    Resolve,
    /// A blit over what a pass cleared, in the same command buffer.
    BlitOverClear,
}

impl Writer {
    const EVERY: [(&'static str, Self); 8] = [
        ("the-host", Self::Host),
        ("a-blit", Self::Blit),
        ("a-kernel", Self::Kernel),
        ("a-copy", Self::Copy),
        ("a-draw", Self::Draw),
        ("a-clear", Self::Clear),
        ("a-resolve", Self::Resolve),
        ("a-blit-over-a-clear", Self::BlitOverClear),
    ];
    /// Those that write a part.
    const PARTS: [(&'static str, Self); 5] = [
        ("the-host", Self::Host),
        ("a-blit", Self::Blit),
        ("a-kernel", Self::Kernel),
        ("a-copy", Self::Copy),
        ("a-draw", Self::Draw),
    ];

    /// The work that writes contents number `seed` over the whole of `texture`.
    fn over(self, b: &mut Bench<'_>, texture: Handle, seed: u32) -> Result<Vec<RenderWork>, Abort> {
        Ok(match self {
            Self::Clear => vec![cleared(texture)],
            Self::Resolve => vec![resolved(b, texture)?],
            Self::BlitOverClear => vec![
                cleared(texture),
                upload(b.buffer(&window(seed))?, [0, 0], SIZE, texture),
            ],
            _ => vec![self.at(b, texture, seed, ([0, 0], SIZE))?],
        })
    }

    /// The work that writes the texels of contents number `seed` that lie in a part of `texture`: its
    /// origin and its size. The kernel's part lies at the origin.
    fn at(
        self,
        b: &mut Bench<'_>,
        texture: Handle,
        seed: u32,
        (origin, size): ([u32; 2], [u32; 2]),
    ) -> Result<RenderWork, Abort> {
        let texels = window(seed);
        let first = (origin[1] * ROW + origin[0] * 4) as usize;
        Ok(match self {
            Self::Host => RenderWork::ReplaceRegion {
                texture,
                origin,
                size,
                row_pitch: ROW,
                bytes: texels[first..].to_vec(),
            },
            Self::Kernel => {
                let floats: Vec<f32> = (texels.chunks(4))
                    .flat_map(|t| [t[2], t[1], t[0], t[3]])
                    .map(|code| f32::from(code) / 255.0)
                    .collect();
                RenderWork::Dispatch(Dispatch {
                    pipeline: b.kernel("hsw_storage_writes", "hsw_write")?,
                    buffers: vec![(b.floats(&floats)?, 0), (b.words(&[SIZE[0]])?, 0)],
                    textures: vec![texture],
                    grid: [size[0], size[1], 1],
                    threads: [4, 2, 1],
                })
            }
            Self::Copy => RenderWork::CopyTexture {
                from: picture(b, seed)?,
                from_origin: origin,
                size,
                into: texture,
                into_origin: origin,
            },
            Self::Draw => {
                let steps = drawing(reads(b)?, picture(b, seed)?, part(origin, size));
                pass(vec![PassColor::loaded(texture)], None, steps)
            }
            _ => upload(b.buffer(&texels)?, origin, size, texture),
        })
    }
}

fn part(origin: [u32; 2], size: [u32; 2]) -> ScissorBox {
    let [x, y, width, height] = [origin[0], origin[1], size[0], size[1]].map(u64::from);
    ScissorBox::new(x, y, width, height)
}

/// The pipeline that draws a texture's texels, and the corners of the whole target.
fn reads(b: &mut Bench<'_>) -> Result<(Handle, Handle), Abort> {
    Ok((
        plain(b, "tob_read", ColorState::new(FORMAT))?,
        b.floats(&CORNERS)?,
    ))
}

fn cleared(texture: Handle) -> RenderWork {
    let clear = PassColor::cleared(texture, [1.0, 0.0, 1.0, 1.0]);
    pass(vec![clear], None, Vec::new())
}

/// A pass over four samples a pixel, cleared and a part of it filled, that resolves into `texture`.
fn resolved(b: &mut Bench<'_>, texture: Handle) -> Result<RenderWork, Abort> {
    let samples = b.target(&TargetSpec::plain(FORMAT, SIZE).multisampled(4))?;
    let colors = [Some(ColorState::new(FORMAT))];
    let spec = RenderPipelineSpec::new("tob_rect", "tob_solid", &colors).multisampled(4);
    let mut steps = vec![
        RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
        RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
    ];
    let box_ = part([5, 3], [19, 8]);
    steps.extend(filled(b, [1.0, 1.0, 0.0, 1.0], box_)?);
    let color = PassColor::cleared(samples, [0.0, 0.0, 1.0, 1.0])
        .resolving(texture)
        .stored(StoreAction::MultisampleResolve);
    Ok(RenderWork::Pass(
        RenderPass::clearing(vec![color]).drawing(steps),
    ))
}

/// What reads a texture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reader {
    /// A fragment function, over a private target.
    Draw,
    /// A kernel that writes what it reads to a private texture.
    Kernel,
    /// `copyFromTexture:toBuffer:`.
    Blit,
    /// `copyFromTexture:toTexture:` into a private texture.
    Copy,
    /// A pass that loads it and draws over a part.
    Load,
    /// `getBytes:`, behind the last command buffer.
    Host,
}

impl Reader {
    const EVERY: [(&'static str, Self); 6] = [
        ("a-draw", Self::Draw),
        ("a-kernel", Self::Kernel),
        ("a-blit", Self::Blit),
        ("a-copy", Self::Copy),
        ("a-pass-that-loads-it", Self::Load),
        ("the-host", Self::Host),
    ];

    /// The work that reads `texture`, and the buffer it leaves the texels in, where it is not the
    /// host's.
    fn of(
        self,
        b: &mut Bench<'_>,
        storage: Storage,
        texture: Handle,
    ) -> Result<(Vec<RenderWork>, Option<Handle>), Abort> {
        if self == Self::Host {
            return Ok((storage.synchronized(texture), None));
        }
        let into = b.zeroed(LENGTH)?;
        let mut work = Vec::new();
        let left = match self {
            Self::Draw => {
                let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                let steps = drawing(reads(b)?, texture, WHOLE);
                let clear = PassColor::cleared(screen, [0.0; 4]);
                work.push(pass(vec![clear], None, steps));
                screen
            }
            Self::Kernel => {
                let screen = b.target(&TargetSpec::read(FORMAT, SIZE).written())?;
                work.push(RenderWork::Dispatch(Dispatch {
                    pipeline: b.kernel("rows/rows", "rows_copy")?,
                    buffers: vec![(b.zeroed(16)?, 0)],
                    textures: vec![texture, screen],
                    grid: [SIZE[0], SIZE[1], 1],
                    threads: [4, 2, 1],
                }));
                screen
            }
            Self::Copy => {
                let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                work.push(RenderWork::CopyTexture {
                    from: texture,
                    from_origin: [0, 0],
                    size: SIZE,
                    into: screen,
                    into_origin: [0, 0],
                });
                screen
            }
            Self::Load => {
                let mut steps = vec![
                    RenderStep::Pipeline(plain(b, "tob_solid", ColorState::new(FORMAT))?),
                    RenderStep::vertex_buffer(b.floats(&CORNERS)?, 0),
                ];
                steps.extend(filled(b, [0.0, 1.0, 0.0, 1.0], part([9, 5], [14, 6]))?);
                work.push(pass(vec![PassColor::loaded(texture)], None, steps));
                texture
            }
            _ => texture,
        };
        work.push(read(left, into));
        Ok((work, Some(into)))
    }
}

/// A texture of `storage` the host wrote contents number 1 into, which every writer and reader of the
/// family reaches.
fn held(b: &mut Bench<'_>, storage: Storage) -> Result<Handle, Abort> {
    let texture = b.target(&storage.of(TargetSpec::read(FORMAT, SIZE).written()))?;
    let first = Writer::Host.over(b, texture, 1)?;
    b.render(&first)?;
    Ok(texture)
}

/// What the host reads of `texture`.
fn host(b: &mut Bench<'_>, name: &str, texture: Handle) -> Result<(), Abort> {
    b.shows_host_texels(name, texture, SIZE, Element::U8, 4)
}

/// What lies between a writer and its reader.
#[derive(Clone, Copy)]
enum Between {
    Encoders,
    CommandBuffers,
    Queues,
}

fn crossed(b: &mut Bench<'_>, between: Between) {
    for (storage_name, storage) in Storage::EVERY {
        for (writer_name, writer) in Writer::EVERY {
            for (reader_name, reader) in Reader::EVERY {
                b.row(
                    &format!("{storage_name}/{writer_name}/{reader_name}"),
                    |b| {
                        let texture = held(b, storage)?;
                        let mut writes = writer.over(b, texture, 4)?;
                        let (mut then, left) = reader.of(b, storage, texture)?;
                        match between {
                            Between::Encoders => {
                                writes.extend(then);
                                b.render(&writes)?;
                            }
                            Between::CommandBuffers => {
                                b.render_on_queues(&[
                                    Queued {
                                        other: false,
                                        work: writes,
                                    },
                                    Queued {
                                        other: false,
                                        work: then,
                                    },
                                ])?;
                            }
                            Between::Queues => {
                                writes.push(RenderWork::SignalEvent(1));
                                then.insert(0, RenderWork::WaitForEvent(1));
                                b.render_on_queues(&[
                                    Queued {
                                        other: false,
                                        work: writes,
                                    },
                                    Queued {
                                        other: true,
                                        work: then,
                                    },
                                ])?;
                            }
                        }
                        match left {
                            Some(into) => shows(b, "texels", into),
                            None => host(b, "texels", texture),
                        }
                    },
                );
            }
        }
    }
}

fn in_part(b: &mut Bench<'_>) {
    for (storage_name, storage) in Storage::EVERY {
        for (first_name, first) in Writer::EVERY {
            for (then_name, then) in Writer::PARTS {
                b.row(&format!("{storage_name}/{first_name}/{then_name}"), |b| {
                    let texture = held(b, storage)?;
                    let place = match then {
                        Writer::Kernel => ([0, 0], [21, 11]),
                        _ => ([7, 2], [18, 9]),
                    };
                    let mut before = first.over(b, texture, 4)?;
                    let over = then.at(b, texture, 5, place)?;
                    let (drawn, screen) = Reader::Draw.of(b, storage, texture)?;
                    if then == Writer::Host {
                        before.extend(storage.synchronized(texture));
                        b.render(&before)?;
                        before.clear();
                    }
                    let mut after = vec![over];
                    after.extend(drawn);
                    after.extend(storage.synchronized(texture));
                    let queued = [before, after].map(|work| Queued { other: false, work });
                    b.render_on_queues(&queued)?;
                    if let Some(screen) = screen {
                        shows(b, "drawn", screen)?;
                    }
                    host(b, "host", texture)
                });
            }
        }
    }
}

fn in_turn(b: &mut Bench<'_>) {
    for (storage_name, storage) in Storage::EVERY {
        for (writer_name, writer) in &Writer::PARTS[1..] {
            b.row(&format!("{storage_name}/{writer_name}"), |b| {
                let texture = held(b, storage)?;
                for round in 0..3 {
                    // The host's part and the GPU's lie over one another by a column or more.
                    let hosts = ([12 - round, 1 + round], [17, 8]);
                    let gpus = match writer {
                        Writer::Kernel => ([0, 0], [14 + round, 12]),
                        _ => ([3 + round, 4], [13, 11 - round]),
                    };
                    let replaced = Writer::Host.at(b, texture, 6 + round, hosts)?;
                    let (seen, before) = Reader::Draw.of(b, storage, texture)?;
                    let over = writer.at(b, texture, 9 + round, gpus)?;
                    let (again, after) = Reader::Kernel.of(b, storage, texture)?;
                    let mut first = vec![replaced];
                    first.extend(seen);
                    let mut then = vec![over];
                    then.extend(again);
                    then.extend(storage.synchronized(texture));
                    b.render_on_queues(&[first, then].map(|work| Queued { other: false, work }))?;
                    for (name, left) in [("before", before), ("after", after)] {
                        if let Some(left) = left {
                            shows(b, &format!("round-{round}/{name}"), left)?;
                        }
                    }
                    host(b, &format!("round-{round}/host"), texture)?;
                }
                Ok(())
            });
        }
    }
}

const LEVELS: u32 = 3;
const SLICES: u32 = 2;

/// The view of one level of one slice of `texture`.
fn one(b: &mut Bench<'_>, texture: Handle, at: ReadAt) -> Result<Handle, Abort> {
    b.view(
        texture,
        &ViewRequest {
            call: ViewCall::LevelsSlices,
            format: FORMAT,
            texture_type: TextureType::Type2D,
            first_level: at.level.into(),
            level_count: 1,
            first_slice: at.slice.into(),
            slice_count: 1,
            swizzle: TextureSwizzleChannels::DEFAULT,
        },
    )
}

/// The first `size` texels of contents number `seed`, in rows of [`ROW`] bytes.
fn replaced(texture: Handle, at: ReadAt, seed: u32) -> RenderWork {
    RenderWork::ReplaceSlice {
        texture,
        at,
        size: TargetShape::level_size(SIZE, at.level),
        row_pitch: ROW,
        bytes: window(seed),
    }
}

fn levels_and_slices(b: &mut Bench<'_>) {
    const WRITERS: [Writer; 5] = [
        Writer::Host,
        Writer::Blit,
        Writer::Kernel,
        Writer::Copy,
        Writer::Draw,
    ];
    for (storage_name, storage) in Storage::EVERY {
        // Each level of each slice has each of the five writers in one of the turns.
        for turn in 0..WRITERS.len() {
            b.row(&format!("{storage_name}/turn-{turn}"), |b| {
                let shape = TargetShape::array(SLICES).leveled(LEVELS);
                let spec = TargetSpec::read(FORMAT, SIZE).written().shaped(shape);
                let texture = b.target(&storage.of(spec))?;
                let places: Vec<ReadAt> = (0..SLICES)
                    .flat_map(|slice| (0..LEVELS).map(move |level| ReadAt::new(level, slice)))
                    .collect();
                let first: Vec<RenderWork> = (1..)
                    .zip(&places)
                    .map(|(seed, &at)| replaced(texture, at, seed))
                    .collect();
                b.render(&first)?;
                let mut views = Vec::new();
                let mut writes = Vec::new();
                for (at, &place) in places.iter().enumerate() {
                    let view = one(b, texture, place)?;
                    views.push(view);
                    let size = TargetShape::level_size(SIZE, place.level);
                    let seed = 11 + at as u32;
                    writes.push(match WRITERS[(at + turn) % WRITERS.len()] {
                        Writer::Host => replaced(texture, place, seed),
                        Writer::Draw => {
                            let steps = drawing(reads(b)?, picture(b, seed)?, part([0, 0], size));
                            let place = AttachmentPlace {
                                level: place.level,
                                slice: place.slice,
                                ..AttachmentPlace::BASE
                            };
                            let color = PassColor::cleared(texture, [0.0; 4]).placed(place);
                            pass(vec![color], None, steps)
                        }
                        writer => writer.at(b, view, seed, ([0, 0], size))?,
                    });
                }
                // The host's writes are done before a command buffer that uses the texture is
                // committed.
                writes.sort_by_key(|work| !matches!(work, RenderWork::ReplaceSlice { .. }));
                let mut drawn = Vec::new();
                let mut screens = Vec::new();
                for (&place, &view) in places.iter().zip(&views) {
                    let size = TargetShape::level_size(SIZE, place.level);
                    let screen = b.target(&TargetSpec::read(FORMAT, SIZE))?;
                    let steps = drawing(reads(b)?, view, part([0, 0], size));
                    drawn.push(pass(
                        vec![PassColor::cleared(screen, [0.0; 4])],
                        None,
                        steps,
                    ));
                    screens.push(screen);
                }
                drawn.extend(storage.synchronized(texture));
                b.render_on_queues(&[
                    Queued {
                        other: false,
                        work: writes,
                    },
                    Queued {
                        other: false,
                        work: drawn.clone(),
                    },
                ])?;
                let shown = |b: &mut Bench<'_>, when: &str| {
                    for (&at, &screen) in places.iter().zip(&screens) {
                        let size = TargetShape::level_size(SIZE, at.level);
                        let name = format!("{when}/slice-{}-level-{}", at.slice, at.level);
                        b.shows_texels(&format!("{name}/drawn"), screen, SIZE, Element::U8, 4)?;
                        let name = format!("{name}/host");
                        b.shows_host_slice(&name, (texture, at), size, Element::U8, 4)?;
                    }
                    Ok::<(), Abort>(())
                };
                shown(b, "each-written")?;
                // One level of one slice, by the host.
                let changed = places[(turn * 2 + 1) % places.len()];
                let mut again = vec![replaced(texture, changed, 20)];
                again.extend(drawn);
                b.render(&again)?;
                shown(b, "one-changed")
            });
        }
    }
}

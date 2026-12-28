//! Encoders drawn by lot over the same few buffers and textures.
//!
//! - `encoders-drawn-by-lot`: twelve rows, each a fixed chance order of forty encoders in one to four
//!   command buffers: dispatches of serial encoders, and of concurrent ones with a barrier wherever two
//!   meet, copies and fills, and passes of up to three draws that load or clear their target, take
//!   their sources in the vertex and the fragment function, store into a buffer, and take their
//!   counts from memory a dispatch wrote. Each word written is made of the word that lay there and of
//!   one read elsewhere, so a write that comes late, early or not at all is carried to the end.
//! - `encoders-drawn-over-two-queues`: twelve rows of forty-eight such encoders that two queues take in
//!   turns of up to six, ordered by one shared event alone. A queue waits for the other's last turn where
//!   an encoder of its own meets what that one touched, often in the middle of a command buffer, and
//!   what meets nothing runs beside it, a texture both read included. The command buffers of the two are
//!   committed in a chance order, all before any is waited for.
//!
//! - `encoders-ordered-by-fences`: the rows of `encoders-drawn-by-lot` over buffers and textures of an
//!   untracked heap, which Metal orders by nothing but the program's fences. Each encoder updates a
//!   fence of its own behind its last stage, and a pass another behind its vertex functions. An encoder
//!   waits for the last one that wrote what it touches, and where it writes, for those that read it
//!   since: a pass ahead of the first stage that needs it, and for a pass that only its vertex
//!   functions read, behind them. So the words are those of `encoders-drawn-by-lot`.
//!
//! No order was written for a hazard: the cases of one hazard each hold it apart, and these hold what
//! meets by chance. Every word is a whole number, so no answer rounds.
//!
//! # Why this family is safe
//!
//! Each dispatch has at most 256 threads and each draw at most 256 pixels, of two instances at most;
//! no function loops. Every offset lies inside its resource, an indirect count is one a kernel bounds,
//! and nothing reads what the same pass or the same stretch of a concurrent encoder writes. Of two
//! queues, each signals behind every turn, waits only for the turn before, and waits for it ahead of its
//! next signal, so the event's value rises by one a turn and no wait is for a later one.

use super::by_lot::Lot;
use crate::case::{Abort, Handle};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource};
use crate::heap_query::HeapSpec;
use crate::render::{
    BlitPass, BlitStep, BufferRows, ColorState, HeapPlace, PassColor, Plane, Queued, ReadAt,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, TargetSpec, TexelPlace,
};
use crate::scene::{Bench, Scene};
use crate::texture_query::Storage;
use crate::transcript::Element;
use crate::values::HazardTrackingMode;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, RenderStages};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("encoders-drawn-by-lot", orders),
        Scene::new("encoders-drawn-over-two-queues", two_queues),
        Scene::new(FENCED, fenced),
    ]
}

const FENCED: &str = "encoders-ordered-by-fences";
const FIXTURE: &str = "shader_programs/orders_by_lot";
const ROWS: u32 = 12;
const ENCODERS: u32 = 40;
/// The encoders of a row of two queues, and the most of a queue's turn.
const SHARED: u32 = 48;
const TURN: u32 = 6;
/// The texels along each side of a texture, and the words of a buffer: as many as it has texels.
const SIDE: u32 = 16;
const WORDS: u32 = SIDE * SIDE;
/// The buffers, of which the odd ones are private.
const BUFFERS: usize = 4;
/// The textures, private: two of `RGBA8Unorm`, the first of them without shader writes, and two of
/// `R32Uint`.
const TEXTURES: [(PixelFormat, bool); 4] = [
    (PixelFormat::RGBA8Unorm, false),
    (PixelFormat::RGBA8Unorm, true),
    (PixelFormat::R32Uint, true),
    (PixelFormat::R32Uint, true),
];
/// The places of indirect arguments, and the bytes from one to the next: a draw's four words, and a
/// dispatch's three behind them.
const PLACES: u32 = 4;
const PLACE: u32 = 32;
/// The bytes from one resource of a heap to the next, more than any holds.
const APART: u64 = 64 << 10;
/// `MTLBarrierScopeBuffers | MTLBarrierScopeTextures`.
const EVERYTHING: u64 = 3;

/// A resource a step reads or writes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Thing {
    Words(usize),
    Texels(usize),
    Arguments,
}

impl Lot {
    /// One of `of` that is none of `but`.
    fn but(&mut self, of: usize, but: &[usize]) -> usize {
        loop {
            let one = self.below(of as u32) as usize;
            if !but.contains(&one) {
                return one;
            }
        }
    }

    /// A box of up to `SIDE` texels a side: its origin and its size.
    fn region(&mut self) -> ([u32; 2], [u32; 2]) {
        let mut along = || {
            let size = 1 + self.below(SIDE);
            (self.below(SIDE - size + 1), size)
        };
        let ((x, width), (y, height)) = (along(), along());
        ([x, y], [width, height])
    }
}

/// Whether texture `at` holds 8-bit codes, and not whole words.
fn coded(at: usize) -> bool {
    TEXTURES[at].0 == PixelFormat::RGBA8Unorm
}

/// What an encoder holds bound, so that nothing is bound twice over: a program that does is one
/// Metal's validation stops.
#[derive(Default)]
struct Bound(Vec<(Slot, Handle)>);

/// Where an encoder holds an object.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Pipeline,
    Texture(u32),
    Buffer(u32),
    VertexBuffer,
}

impl Bound {
    /// Whether `handle` is another than `slot` holds, which holds it from here on.
    fn sets(&mut self, slot: Slot, handle: Handle) -> bool {
        match self.0.iter_mut().find(|(held, _)| *held == slot) {
            Some((_, held)) if *held == handle => false,
            Some((_, held)) => {
                *held = handle;
                true
            }
            None => {
                self.0.push((slot, handle));
                true
            }
        }
    }
}

/// What a function's name calls `thing`.
fn kind(thing: Thing) -> &'static str {
    match thing {
        Thing::Words(_) => "words",
        Thing::Texels(at) if coded(at) => "codes",
        Thing::Texels(_) => "whole",
        Thing::Arguments => "arguments",
    }
}

/// The bytes of a shader's `Step`.
fn step_bytes(from: u32, into: u32, salt: u32) -> Vec<u8> {
    [from, into, salt, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// A row's resources and pipelines.
struct Table {
    buffers: Vec<Handle>,
    textures: Vec<Handle>,
    arguments: Handle,
    /// By the kernel's name.
    kernels: Vec<(String, Handle)>,
    /// By the fragment function's name.
    pipelines: Vec<(String, Handle)>,
}

fn named(of: &[(String, Handle)], name: &str) -> Handle {
    of.iter()
        .find(|(held, _)| held == name)
        .map(|(_, handle)| *handle)
        .expect("every name is made")
}

impl Table {
    /// The resources, each with words of its own.
    fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        Self::over(b, None)
    }

    /// The same, one behind another in `heap` where one is named.
    fn over(b: &mut Bench<'_>, heap: Option<Handle>) -> Result<Self, Abort> {
        let mut places = (0..).step_by(APART as usize);
        let mut place = || {
            let offset = places.next().expect("no end of them");
            heap.map(|heap| HeapPlace { heap, offset })
        };
        let private = |b: &mut Bench<'_>, place: Option<HeapPlace>, length: u32| match place {
            Some(HeapPlace { heap, offset }) => b.heap_buffer(heap, offset, length.into()),
            None => b.private(length as usize),
        };
        let seed = |of: u32| -> Vec<u32> {
            (0..WORDS)
                .map(|n| (n + 1 + of * WORDS).wrapping_mul(0x9e37_79b1))
                .collect()
        };
        let mut first = Vec::new();
        let mut buffers = Vec::new();
        for at in 0..BUFFERS {
            let words = b.words(&seed(at as u32))?;
            buffers.push(match at % 2 {
                0 if heap.is_none() => words,
                _ => {
                    let private = private(b, place(), 4 * WORDS)?;
                    first.push(copied((words, 0), (private, 0), 4 * WORDS));
                    private
                }
            });
        }
        let mut textures = Vec::new();
        for (at, (format, written)) in TEXTURES.into_iter().enumerate() {
            let mut spec = TargetSpec::read(format, [SIDE; 2]);
            spec.shader_write = written;
            spec.heap = place();
            let texture = b.target(&spec)?;
            first.push(RenderWork::WriteTexture {
                from: b.words(&seed((BUFFERS + at) as u32))?,
                offset: 0,
                row_pitch: 4 * SIDE,
                size: [SIDE; 2],
                texture,
            });
            textures.push(texture);
        }
        let arguments = private(b, place(), PLACES * PLACE)?;
        let held: Vec<u32> = (0..PLACES)
            .flat_map(|n| [3, 1 + n % 2, 0, 0, 1 + n, 1, 1, 0])
            .collect();
        let held = b.words(&held)?;
        first.push(copied((held, 0), (arguments, 0), PLACES * PLACE));
        b.render(&first)?;
        let mut kernels = Vec::new();
        for from in ["words", "codes", "whole"] {
            for into in ["words", "codes", "whole", "arguments"] {
                if into != "arguments" || from == "words" {
                    let name = format!("{from}_to_{into}");
                    kernels.push((name.clone(), b.kernel(FIXTURE, &name)?));
                }
            }
        }
        let mut pipelines = Vec::new();
        for (into, format) in [
            ("codes", PixelFormat::RGBA8Unorm),
            ("whole", PixelFormat::R32Uint),
        ] {
            for from in ["of_words", "of_codes", "of_whole", "and_stores"] {
                let name = format!("{into}_{from}");
                let colors = [Some(ColorState::new(format))];
                let spec = RenderPipelineSpec::new("corner_of_words", &name, &colors);
                pipelines.push((name.clone(), b.pipeline(FIXTURE, &spec)?));
            }
        }
        Ok(Self {
            buffers,
            textures,
            arguments,
            kernels,
            pipelines,
        })
    }

    /// The steps of one dispatch, what it reads and what it writes.
    fn dispatch(&self, lot: &mut Lot, bound: &mut Bound) -> (Vec<ComputeStep>, Vec<Thing>, Thing) {
        let into = match lot.below(9) {
            0..4 => Thing::Words(lot.below(BUFFERS as u32) as usize),
            4..8 => Thing::Texels(1 + lot.below(TEXTURES.len() as u32 - 1) as usize),
            _ => Thing::Arguments,
        };
        let of_words = into == Thing::Arguments || lot.one_in(2);
        let from = match (of_words, into) {
            (true, Thing::Words(at)) => Thing::Words(lot.but(BUFFERS, &[at])),
            (true, _) => Thing::Words(lot.below(BUFFERS as u32) as usize),
            (false, Thing::Texels(at)) => Thing::Texels(lot.but(TEXTURES.len(), &[at])),
            (false, _) => Thing::Texels(lot.below(TEXTURES.len() as u32) as usize),
        };
        let name = format!("{}_to_{}", kind(from), kind(into));
        let mut steps = Vec::new();
        let kernel = named(&self.kernels, &name);
        if bound.sets(Slot::Pipeline, kernel) {
            steps.push(ComputeStep::Pipeline(kernel));
        }
        for (index, thing) in [(0, from), (1, into)] {
            let buffer = match thing {
                Thing::Words(at) => self.buffers[at],
                Thing::Arguments => self.arguments,
                Thing::Texels(at) => {
                    let texture = self.textures[at];
                    if bound.sets(Slot::Texture(index), texture) {
                        steps.push(ComputeStep::Texture { texture, index });
                    }
                    continue;
                }
            };
            if bound.sets(Slot::Buffer(index), buffer) {
                steps.push(ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index,
                });
            }
        }
        let ([x, y], [width, height]) = lot.region();
        let mut reads = vec![from];
        let (place, grid) = match into {
            Thing::Arguments => (lot.below(PLACES) * PLACE / 4, [1, 1, 1]),
            // One to four threadgroups of eight words.
            Thing::Words(_) if lot.one_in(4) => {
                reads.push(Thing::Arguments);
                (lot.below(WORDS - 4 * 8), [0; 3])
            }
            _ => (y * SIDE + x, [width, height, 1]),
        };
        steps.push(ComputeStep::Bytes {
            bytes: step_bytes(lot.below(WORDS), place, lot.below(1 << 20)),
            index: 2,
        });
        steps.push(match grid {
            [0, ..] => ComputeStep::DispatchThreadgroupsIndirect {
                buffer: self.arguments,
                offset: u64::from(lot.below(PLACES) * PLACE + 16),
                threads: [8, 1, 1],
            },
            grid => ComputeStep::DispatchThreads {
                grid,
                threads: [8, 1, 1],
            },
        });
        (steps, reads, into)
    }

    /// One compute encoder of up to five dispatches.
    fn dispatches(&self, lot: &mut Lot) -> RenderWork {
        let concurrent = lot.one_in(2);
        let (mut steps, mut bound) = (Vec::new(), Bound::default());
        // What the dispatches since the last barrier read and wrote.
        let (mut read, mut written) = (Vec::new(), Vec::new());
        for _ in 0..1 + lot.below(5) {
            let (dispatch, reads, into) = self.dispatch(lot, &mut bound);
            let meets = read.contains(&into)
                || (written.iter()).any(|held| *held == into || reads.contains(held));
            if concurrent && meets {
                steps.push(match lot.one_in(2) {
                    true => ComputeStep::BarrierScope { scope: EVERYTHING },
                    false => ComputeStep::BarrierResources {
                        resources: (written.iter().chain(&read))
                            .map(|thing| match *thing {
                                Thing::Words(at) => PassResource::Buffer(self.buffers[at]),
                                Thing::Texels(at) => PassResource::Texture(self.textures[at]),
                                Thing::Arguments => PassResource::Buffer(self.arguments),
                            })
                            .collect(),
                    },
                });
                (read, written) = (Vec::new(), Vec::new());
            }
            read.extend(reads);
            written.push(into);
            steps.extend(dispatch);
        }
        let dispatching = match concurrent {
            true => Dispatching::Concurrent,
            false => Dispatching::Serial,
        };
        RenderWork::Compute { dispatching, steps }
    }

    /// One pass of up to three draws.
    fn pass(&self, lot: &mut Lot) -> RenderWork {
        let target = lot.below(TEXTURES.len() as u32) as usize;
        let texture = self.textures[target];
        let color = match lot.one_in(4) {
            true if coded(target) => PassColor::cleared(
                texture,
                [0.0, 1.0, 0.0, 1.0].map(|c| c * f64::from(lot.below(2))),
            ),
            true => PassColor::cleared(texture, [f64::from(lot.below(1 << 20)), 0.0, 0.0, 0.0]),
            false => PassColor::loaded(texture),
        };
        let into = kind(Thing::Texels(target));
        // The buffer one draw of the pass stores into, which none of its draws reads.
        let stored = lot.one_in(3).then(|| lot.below(BUFFERS as u32) as usize);
        let others: Vec<usize> = stored.into_iter().collect();
        let draws = 1 + lot.below(3);
        let storing = lot.below(draws);
        let (mut steps, mut bound) = (Vec::new(), Bound::default());
        let mut scissor = None;
        for draw in 0..draws {
            let buffer = |lot: &mut Lot| self.buffers[lot.but(BUFFERS, &others)];
            let into_buffer = stored.filter(|_| draw == storing);
            let from = match into_buffer.is_some() || lot.one_in(2) {
                true => None,
                false => Some(lot.but(TEXTURES.len(), &[target])),
            };
            let name = match (into_buffer, from) {
                (Some(_), _) => format!("{into}_and_stores"),
                (None, Some(at)) => format!("{into}_of_{}", kind(Thing::Texels(at))),
                (None, None) => format!("{into}_of_words"),
            };
            let pipeline = named(&self.pipelines, &name);
            if bound.sets(Slot::Pipeline, pipeline) {
                steps.push(RenderStep::Pipeline(pipeline));
            }
            let vertex = buffer(lot);
            if bound.sets(Slot::VertexBuffer, vertex) {
                steps.push(RenderStep::vertex_buffer(vertex, 0));
            }
            match from {
                Some(at) => {
                    let texture = self.textures[at];
                    if bound.sets(Slot::Texture(0), texture) {
                        steps.push(RenderStep::FragmentTexture { texture, index: 0 });
                    }
                }
                None => {
                    let buffer = buffer(lot);
                    if bound.sets(Slot::Buffer(0), buffer) {
                        steps.push(RenderStep::FragmentBuffer {
                            buffer,
                            offset: 0,
                            index: 0,
                        });
                    }
                }
            }
            let step = step_bytes(lot.below(WORDS), lot.below(WORDS), lot.below(1 << 20));
            steps.push(RenderStep::VertexBytes {
                bytes: step.clone(),
                index: 1,
            });
            steps.push(RenderStep::FragmentBytes {
                bytes: step,
                index: 1,
            });
            if let Some(at) = into_buffer {
                steps.push(RenderStep::FragmentBuffer {
                    buffer: self.buffers[at],
                    offset: 0,
                    index: 2,
                });
            }
            let region = lot.region();
            if scissor.replace(region) != Some(region) {
                let ([x, y], [width, height]) = region;
                let [x, y, width, height] = [x, y, width, height].map(u64::from);
                steps.push(RenderStep::Scissor(ScissorBox::new(x, y, width, height)));
            }
            let primitive = PrimitiveType::Triangle;
            // A draw that stores has one instance, so that no two of its pixels meet.
            steps.push(match into_buffer.is_none() && lot.one_in(3) {
                true => RenderStep::DrawIndirect {
                    primitive,
                    arguments: self.arguments,
                    offset: u64::from(lot.below(PLACES) * PLACE),
                },
                false => RenderStep::Draw {
                    primitive,
                    first: 0,
                    count: 3,
                    instances: 1 + u32::from(into_buffer.is_none() && lot.one_in(3)),
                },
            });
        }
        RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps))
    }

    /// What every resource holds, read back once all is done.
    fn shows(&self, b: &mut Bench<'_>) -> Result<(), Abort> {
        for (at, &buffer) in self.buffers.iter().enumerate() {
            let read = b.zeroed(4 * WORDS as usize)?;
            b.render(&[copied((buffer, 0), (read, 0), 4 * WORDS)])?;
            let bytes = b.read(read, 4 * WORDS as usize)?;
            b.shows(&format!("buffer-{at}"), bytes, Element::U32, SIDE);
        }
        for (at, &texture) in self.textures.iter().enumerate() {
            let (element, lanes) = match coded(at) {
                true => (Element::U8, 4),
                false => (Element::U32, 1),
            };
            b.shows_texels(&format!("texture-{at}"), texture, [SIDE; 2], element, lanes)?;
        }
        Ok(())
    }

    /// One encoder.
    fn encoder(&self, lot: &mut Lot) -> RenderWork {
        let buffer = lot.below(BUFFERS as u32) as usize;
        let texture = lot.below(TEXTURES.len() as u32) as usize;
        let (origin, size) = lot.region();
        // The first byte of a buffer's rows that lie as the region's do.
        let offset = u64::from(4 * SIDE * origin[1]);
        match lot.below(16) {
            0..5 => self.dispatches(lot),
            5..11 => self.pass(lot),
            11 => {
                let into = self.buffers[lot.but(BUFFERS, &[buffer])];
                let words = 1 + lot.below(WORDS / 2);
                let mut at = || u64::from(4 * lot.below(WORDS - words + 1));
                copied((self.buffers[buffer], at()), (into, at()), 4 * words)
            }
            12 => RenderWork::FillBuffer {
                buffer: self.buffers[buffer],
                offset,
                length: u64::from(4 * size[0]),
                value: lot.below(256) as u8,
            },
            13 => RenderWork::ReadTexture {
                texture: self.textures[texture],
                into: self.buffers[buffer],
                offset,
                row_pitch: 4 * SIDE,
                size,
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
            14 => RenderWork::WriteTextureAt {
                from: self.buffers[buffer],
                offset,
                row_pitch: 4 * SIDE,
                size,
                texture: self.textures[texture],
                origin,
            },
            _ => RenderWork::CopyTexture {
                from: self.textures[texture],
                from_origin: [0; 2],
                size,
                // The other texture of its format.
                into: self.textures[texture ^ 1],
                into_origin: origin,
            },
        }
    }
}

/// What an encoder reads and writes.
#[derive(Default)]
struct Touched {
    read: Vec<Handle>,
    written: Vec<Handle>,
    /// Of what it reads, what the vertex functions of a pass do and the draws' counts.
    early: Vec<Handle>,
    /// And what anything else does.
    late: Vec<Handle>,
}

impl Touched {
    /// Of a piece of [`Table::encoder`]'s.
    fn of(work: &RenderWork) -> Self {
        let mut all = Touched::default();
        match work {
            RenderWork::Compute { steps, .. } => {
                for step in steps {
                    match *step {
                        ComputeStep::Buffer { buffer, index, .. } => all.bound(buffer, index == 1),
                        ComputeStep::Texture { texture, index } => all.bound(texture, index == 1),
                        ComputeStep::DispatchThreadgroupsIndirect { buffer, .. } => {
                            all.bound(buffer, false);
                        }
                        _ => {}
                    }
                }
            }
            RenderWork::Pass(pass) => {
                (all.written).extend(pass.colors.iter().filter_map(|color| color.texture));
                for step in &pass.steps {
                    match *step {
                        RenderStep::VertexBuffer { buffer, .. } => all.read_early(buffer),
                        RenderStep::FragmentBuffer { buffer, index, .. } => {
                            all.bound(buffer, index == 2);
                        }
                        RenderStep::FragmentTexture { texture, .. } => all.bound(texture, false),
                        RenderStep::DrawIndirect { arguments, .. } => all.read_early(arguments),
                        _ => {}
                    }
                }
            }
            RenderWork::FillBuffer { buffer, .. } => all.bound(*buffer, true),
            RenderWork::CopyBuffer { from, into, .. }
            | RenderWork::CopyTexture { from, into, .. }
            | RenderWork::ReadTexture {
                texture: from,
                into,
                ..
            }
            | RenderWork::WriteTextureAt {
                from,
                texture: into,
                ..
            } => {
                all.bound(*from, false);
                all.bound(*into, true);
            }
            _ => unreachable!("no encoder of these rows"),
        }
        all
    }

    fn bound(&mut self, handle: Handle, written: bool) {
        match written {
            true => self.written.push(handle),
            false => {
                self.read.push(handle);
                self.late.push(handle);
            }
        }
    }

    fn read_early(&mut self, handle: Handle) {
        self.read.push(handle);
        self.early.push(handle);
    }

    /// Whether one writes what the other touches, so that their order shows.
    fn meets(&self, other: &Touched) -> bool {
        let reaches = |a: &Touched, b: &Touched| {
            (a.written.iter()).any(|held| b.written.contains(held) || b.read.contains(held))
        };
        reaches(self, other) || reaches(other, self)
    }
}

/// A copy of `length` bytes between two buffers, each from its byte on.
fn copied(from: (Handle, u64), into: (Handle, u64), length: u32) -> RenderWork {
    RenderWork::CopyBuffer {
        from: from.0,
        from_offset: from.1,
        into: into.0,
        into_offset: into.1,
        length: u64::from(length),
    }
}

/// The encoders of a row, a command buffer each list.
fn drawn(table: &Table, row: u32) -> Vec<Vec<RenderWork>> {
    let mut lot = Lot::of_row(row);
    let mut queued = vec![Vec::new()];
    for at in 0..ENCODERS {
        if at % (ENCODERS / 4) == 5 && lot.one_in(2) {
            queued.push(Vec::new());
        }
        let encoder = table.encoder(&mut lot);
        queued.last_mut().expect("one at least").push(encoder);
    }
    queued
}

fn orders(b: &mut Bench<'_>) {
    for row in 0..ROWS {
        b.row(&format!("order-{row}"), |b| {
            let table = Table::new(b)?;
            let queued: Vec<Queued> = (drawn(&table, row).into_iter())
                .map(|work| Queued { other: false, work })
                .collect();
            b.render_on_queues(&queued)?;
            table.shows(b)
        });
    }
}

/// The command buffers of a row of two queues, in the order they are committed.
fn turns(table: &Table, lot: &mut Lot) -> Vec<Queued> {
    let mut queues = [vec![Vec::new()], vec![Vec::new()]];
    // What each queue touched that the other has not waited for.
    let mut unwaited = [Vec::<Touched>::new(), Vec::new()];
    let (mut queue, mut value, mut left) = (0, 0, SHARED);
    while left > 0 {
        let turn = (1 + lot.below(TURN)).min(left);
        left -= turn;
        let work = queues[queue].last_mut().expect("one at least");
        let mut waits = value > 0;
        for _ in 0..turn {
            let encoder = table.encoder(lot);
            let touched = Touched::of(&encoder);
            if waits && unwaited[1 - queue].iter().any(|held| held.meets(&touched)) {
                work.push(RenderWork::WaitForEvent(value));
                unwaited[1 - queue].clear();
                waits = false;
            }
            unwaited[queue].push(touched);
            work.push(encoder);
        }
        if waits {
            work.push(RenderWork::WaitForEvent(value));
            unwaited[1 - queue].clear();
        }
        value += 1;
        work.push(RenderWork::SignalEvent(value));
        // Only behind a signal, so that no work of the queue's is one its next signal does not follow in
        // the same command buffer.
        if lot.one_in(2) {
            queues[queue].push(Vec::new());
        }
        queue = 1 - queue;
    }
    let mut made = queues.map(|queue| queue.into_iter().filter(|work| !work.is_empty()));
    let mut queued = Vec::new();
    loop {
        let queue = lot.below(2) as usize;
        let of = |queue: usize, work| Queued {
            other: queue == 1,
            work,
        };
        match made[queue].next() {
            Some(work) => queued.push(of(queue, work)),
            None => {
                queued.extend(made[1 - queue].by_ref().map(|work| of(1 - queue, work)));
                return queued;
            }
        }
    }
}

fn two_queues(b: &mut Bench<'_>) {
    for row in 0..ROWS {
        b.row(&format!("turns-{row}"), |b| {
            let table = Table::new(b)?;
            let queued = turns(&table, &mut Lot::of_row(ROWS + row));
            b.render_on_queues(&queued)?;
            table.shows(b)
        });
    }
}

/// The fences an encoder updates: behind all it does, and a pass's behind its vertex functions.
#[derive(Clone, Copy)]
struct Fences {
    behind: Handle,
    early: Option<Handle>,
}

/// The accesses of a resource that the next one may have to wait for: the last that wrote it, and
/// those that read it since.
#[derive(Default)]
struct Since {
    written: Option<Handle>,
    read: Vec<Handle>,
}

/// What the encoders of a row did to each resource, as the fences that tell when.
#[derive(Default)]
struct Order(Vec<(Handle, Since)>);

impl Order {
    fn of(&mut self, resource: Handle) -> &mut Since {
        let at = match self.0.iter().position(|(held, _)| *held == resource) {
            Some(at) => at,
            None => {
                self.0.push((resource, Since::default()));
                self.0.len() - 1
            }
        };
        &mut self.0[at].1
    }

    /// The fences an encoder that does `touched` waits for, each with whether a vertex function or a
    /// draw's count needs it; `fences` are its own from here on.
    fn waits(&mut self, touched: &Touched, fences: Fences) -> Vec<(Handle, bool)> {
        let mut waits: Vec<(Handle, bool)> = Vec::new();
        let mut wait = |fence: Handle, early: bool| {
            match waits.iter_mut().find(|(held, _)| *held == fence) {
                Some((_, held)) => *held |= early,
                None => waits.push((fence, early)),
            };
        };
        for &resource in &touched.read {
            if let Some(written) = self.of(resource).written {
                wait(written, touched.early.contains(&resource));
            }
        }
        for &resource in &touched.written {
            let since = self.of(resource);
            since
                .written
                .iter()
                .chain(&since.read)
                .for_each(|&fence| wait(fence, false));
        }
        for &resource in &touched.read {
            let fence = match fences.early {
                Some(early) if !touched.late.contains(&resource) => early,
                _ => fences.behind,
            };
            self.of(resource).read.push(fence);
        }
        for &resource in &touched.written {
            *self.of(resource) = Since {
                written: Some(fences.behind),
                read: Vec::new(),
            };
        }
        waits
    }
}

/// `work`, an encoder of [`Table::encoder`]'s, that waits for `waits` and updates `fences`.
fn beside(work: RenderWork, waits: &[(Handle, bool)], fences: Fences) -> RenderWork {
    let step = match work {
        RenderWork::Compute {
            dispatching,
            steps: mut dispatches,
        } => {
            let mut steps: Vec<_> = (waits.iter())
                .map(|&(fence, _)| ComputeStep::WaitForFence { fence })
                .collect();
            steps.append(&mut dispatches);
            steps.push(ComputeStep::UpdateFence {
                fence: fences.behind,
            });
            return RenderWork::Compute { dispatching, steps };
        }
        RenderWork::Pass(mut pass) => {
            let stage = |early| match early {
                true => RenderStages::VERTEX,
                false => RenderStages::FRAGMENT,
            };
            let mut steps: Vec<_> = (waits.iter())
                .map(|&(fence, early)| RenderStep::WaitForFence {
                    fence,
                    before: stage(early),
                })
                .collect();
            steps.append(&mut pass.steps);
            for (fence, early) in [(fences.early, true), (Some(fences.behind), false)] {
                steps.extend(fence.map(|fence| RenderStep::UpdateFence {
                    fence,
                    after: stage(early),
                }));
            }
            pass.steps = steps;
            return RenderWork::Pass(pass);
        }
        RenderWork::CopyBuffer {
            from,
            from_offset,
            into,
            into_offset,
            length,
        } => BlitStep::Bytes {
            from,
            from_offset,
            into,
            into_offset,
            length,
        },
        RenderWork::FillBuffer {
            buffer,
            offset,
            length,
            value,
        } => BlitStep::Fill {
            buffer,
            offset,
            length,
            value,
        },
        RenderWork::ReadTexture {
            texture,
            into: buffer,
            offset,
            row_pitch,
            size,
            plane,
            at,
        } => BlitStep::Out {
            from: texture,
            from_place: TexelPlace { at, origin: [0; 2] },
            size,
            into: BufferRows {
                buffer,
                offset,
                row_pitch,
            },
            plane,
        },
        RenderWork::WriteTextureAt {
            from: buffer,
            offset,
            row_pitch,
            size,
            texture,
            origin,
        } => BlitStep::In {
            from: BufferRows {
                buffer,
                offset,
                row_pitch,
            },
            size,
            into: texture,
            into_place: TexelPlace {
                at: ReadAt::BASE,
                origin,
            },
            plane: Plane::Whole,
        },
        RenderWork::CopyTexture {
            from,
            from_origin,
            size,
            into,
            into_origin,
        } => {
            let place = |origin| TexelPlace {
                at: ReadAt::BASE,
                origin,
            };
            BlitStep::Across {
                from,
                from_place: place(from_origin),
                size,
                into,
                into_place: place(into_origin),
            }
        }
        _ => unreachable!("no encoder of these rows"),
    };
    RenderWork::Blit(BlitPass {
        waits: waits.iter().map(|&(fence, _)| fence).collect(),
        steps: vec![step],
        updates: Some(fences.behind),
    })
}

fn fenced(b: &mut Bench<'_>) {
    for row in 0..ROWS {
        b.row(&format!("order-{row}"), |b| {
            let resources = (BUFFERS + TEXTURES.len() + 1) as u64;
            let heap = HeapSpec::placement(resources * APART, Storage::Private);
            let heap = b.heap(&heap.tracked(HazardTrackingMode::Untracked))?;
            let table = Table::over(b, Some(heap))?;
            let mut order = Order::default();
            let mut queued = Vec::new();
            for work in drawn(&table, row) {
                let mut waiting = Vec::new();
                for encoder in work {
                    let touched = Touched::of(&encoder);
                    let fences = Fences {
                        behind: b.fence()?,
                        early: match encoder {
                            RenderWork::Pass(_) => Some(b.fence()?),
                            _ => None,
                        },
                    };
                    let waits = order.waits(&touched, fences);
                    waiting.push(beside(encoder, &waits, fences));
                }
                queued.push(Queued {
                    other: false,
                    work: waiting,
                });
            }
            b.render_on_queues(&queued)?;
            table.shows(b)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Metal orders the encoders of an untracked heap by the program's fences as it orders tracked ones
    /// by itself: every row ends with the same words.
    #[test]
    fn fences_order_the_rows_as_tracking_does() {
        let [tracked, fenced] = ["encoders-drawn-by-lot", FENCED].map(|case| {
            let mut rows = crate::recording::only_outcome(case).root.children;
            rows.retain(|row| row.name.as_str().starts_with("order-"));
            rows
        });
        assert_eq!(tracked.len(), ROWS as usize);
        assert_eq!(tracked, fenced);
    }
}

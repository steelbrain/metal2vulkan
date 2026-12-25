//! Pictures a decoder writes into the outputs of its pool while the frames that show the last ones
//! are still to run: every command buffer is committed before the host waits for any.
//!
//! An output is a surface of two planes, 4:2:0, and a texture lies over each.
//!
//! - `output-written-again-behind-its-reader`: six pictures into one output, each shown before the
//!   next takes its place, by a draw and by a copy in turn.
//! - `output-in-new-textures-for-each-picture`: a pool of two outputs. The decoder makes a texture
//!   over each plane for the picture it writes, the frame makes others for the one it shows, and the
//!   program lets go of all of them before it commits.
//! - `outputs-that-pictures-are-made-from`: seven pictures decoded in the order 0, 3, 1, 2, 6, 4, 5
//!   and shown in the order of their numbers, in a pool of three outputs. Four are copied from the
//!   two pictures around them, block by block, and corrected, and an output takes the next picture as
//!   soon as nothing is left to show it or to be made from it.
//! - `picture-shown-again-while-the-next-is-written`: each picture is shown twice, the second time
//!   while the decoder may already write the next one into the other output.
//!
//! The rows of each: `one-queue`, where only the order of the commands keeps a write behind the reads
//! before it, and two with the decoder on a queue of its own and an event between the two, its
//! command buffers committed in their turn or all of them first.
//!
//! Every value is a code of its format, every edge lies between pixels and every sample at a texel's
//! centre, so no answer rests on how a GPU rounds. No picture is converted to another colour space.
//!
//! # Why this family is safe
//!
//! Every value a command buffer waits for is signalled by another of the same call, none of which
//! waits for a later one of its own queue. Each command is a blit or a rectangle, over planes of 64
//! by 32 texels at most.

use super::frame_queues::{both_orders, show, Turns};
use super::frame_steps::{plain, CORNERS};
use super::frame_targets::{drawing, pass};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, OverBuffer, PassColor, Plane, Queued, ReadAt, Released, RenderWork, ScissorBox,
    TargetSpec, VideoPlane,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("output-written-again-behind-its-reader", |b| {
            each_way(b, |b| one_output(b, &EIGHT));
        }),
        Scene::new("output-in-new-textures-for-each-picture", |b| {
            each_way(b, |b| new_textures(b, &TEN));
        }),
        Scene::new("outputs-that-pictures-are-made-from", |b| {
            each_way(b, |b| made_from_others(b, &EIGHT));
        }),
        Scene::new("picture-shown-again-while-the-next-is-written", shown_again),
    ]
}

/// The texels of a picture's first plane; its second has half as many each way.
const SIZE: [u32; 2] = [64, 32];
/// The bytes between two rows of an output, and where its second plane begins.
const PITCH: u32 = 256;
const CHROMA_AT: u32 = PITCH * SIZE[1];

/// What an output holds.
struct Kind {
    ostype: [u8; 4],
    /// The bytes of a code, and the lowest bit of one.
    code: u32,
    shift: u32,
    formats: [PixelFormat; 2],
}

const EIGHT: Kind = Kind {
    ostype: *b"420v",
    code: 1,
    shift: 0,
    formats: [PixelFormat::R8Unorm, PixelFormat::RG8Unorm],
};

/// Ten bits a code, in the top of 16.
const TEN: Kind = Kind {
    ostype: *b"x420",
    code: 2,
    shift: 6,
    formats: [PixelFormat::R16Unorm, PixelFormat::RG16Unorm],
};

/// The sides of plane `at`.
const fn sides(at: usize) -> [u32; 2] {
    [SIZE[0] >> at, SIZE[1] >> at]
}

impl Kind {
    /// The bytes of a row of either plane, without its padding: chroma has half as many pairs.
    const fn row(&self) -> u32 {
        SIZE[0] * self.code
    }

    fn length(&self, at: usize) -> usize {
        (self.row() * sides(at)[1]) as usize
    }

    /// A new output, which holds one code all over.
    fn output(&self, b: &mut Bench<'_>) -> Result<Handle, Abort> {
        b.buffer(&vec![0x40; (CHROMA_AT + PITCH * sides(1)[1]) as usize])
    }

    /// New textures over the planes of `output`.
    fn textures(&self, b: &mut Bench<'_>, output: Handle) -> Result<[Handle; 2], Abort> {
        let mut made = [Handle(0); 2];
        for (at, made) in made.iter_mut().enumerate() {
            let pitch = u64::from(PITCH);
            let plane = VideoPlane {
                ostype: self.ostype,
                size: SIZE,
                code: self.code,
                planes: [(0, pitch), (u64::from(CHROMA_AT), pitch)],
                plane: at as u32,
            };
            let over = OverBuffer::of_a_video_surface(output, plane);
            *made = b.target(&TargetSpec::read(self.formats[at], sides(at)).over_buffer(over))?;
        }
        Ok(made)
    }

    /// The codes of `size` texels of plane `at` of picture `number`.
    fn codes(&self, at: usize, number: u32, [width, height]: [u32; 2]) -> Vec<u8> {
        let step = 3 + 2 * number + 4 * at as u32;
        (0..width * height * (1 + at as u32))
            .flat_map(|n| {
                let code = (n * step + n / 29 + 37 * number) << self.shift;
                code.to_le_bytes().into_iter().take(self.code as usize)
            })
            .collect()
    }

    /// The copy of picture `number`'s codes into the box at `origin`, in texels of the first plane,
    /// of each plane.
    fn decoded(
        &self,
        b: &mut Bench<'_>,
        number: u32,
        ([x, y], [width, height]): Block,
        into: [Handle; 2],
    ) -> Result<Vec<RenderWork>, Abort> {
        let mut work = Vec::new();
        for (at, texture) in into.into_iter().enumerate() {
            let size = [width >> at, height >> at];
            work.push(RenderWork::WriteTextureAt {
                from: b.buffer(&self.codes(at, number, size))?,
                offset: 0,
                row_pitch: width * self.code,
                size,
                texture,
                origin: [x >> at, y >> at],
            });
        }
        Ok(work)
    }
}

/// A box of a picture: where it begins and its sides, all even, in texels of the first plane.
type Block = ([u32; 2], [u32; 2]);
const WHOLE: Block = ([0, 0], SIZE);

/// What the frames show pictures with.
struct Screen<'k> {
    kind: &'k Kind,
    corners: Handle,
    reads: [Handle; 2],
}

impl<'k> Screen<'k> {
    fn new(b: &mut Bench<'_>, kind: &'k Kind) -> Result<Self, Abort> {
        let [first, second] = kind.formats.map(ColorState::new);
        Ok(Self {
            kind,
            corners: b.floats(&CORNERS)?,
            reads: [plain(b, "tob_read", first)?, plain(b, "tob_read", second)?],
        })
    }

    /// The frame called `name`: each plane of `picture` drawn, or copied, onto a target of its own,
    /// which is read behind it.
    fn frame(
        &self,
        b: &mut Bench<'_>,
        all: &mut Turns,
        name: &str,
        picture: [Handle; 2],
        drawn: bool,
    ) -> Result<Vec<RenderWork>, Abort> {
        let mut work = Vec::new();
        let mut reads = Vec::new();
        for (at, texture) in picture.into_iter().enumerate() {
            let size = sides(at);
            let screen = b.target(&TargetSpec::read(self.kind.formats[at], size))?;
            work.push(match drawn {
                true => {
                    let [width, height] = size.map(u64::from);
                    let whole = ScissorBox::new(0, 0, width, height);
                    let steps = drawing((self.reads[at], self.corners), texture, whole);
                    pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps)
                }
                false => RenderWork::CopyTexture {
                    from: texture,
                    from_origin: [0, 0],
                    size,
                    into: screen,
                    into_origin: [0, 0],
                },
            });
            let length = self.kind.length(at);
            let into = b.zeroed(length)?;
            reads.push(RenderWork::ReadTexture {
                texture: screen,
                into,
                offset: 0,
                row_pitch: self.kind.row(),
                size,
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            let element = match self.kind.code {
                1 => Element::U8,
                _ => Element::U16,
            };
            let name = format!("{name}/plane-{at}");
            all.shown.push((name, into, length, element, SIZE[0]));
        }
        work.extend(reads);
        Ok(work)
    }
}

/// The turns `build` makes on one queue with no event, and on two.
fn each_way(b: &mut Bench<'_>, build: impl Fn(&mut Bench<'_>) -> Result<Turns, Abort>) {
    b.row("one-queue", |b| {
        let Turns { turns, shown } = build(b)?;
        let queued: Vec<Queued> = (turns.into_iter())
            .map(|(_, work)| Queued { other: false, work })
            .collect();
        b.render_on_queues(&queued)?;
        show(b, shown)
    });
    both_orders(b, build);
}

fn one_output(b: &mut Bench<'_>, kind: &Kind) -> Result<Turns, Abort> {
    let mut all = Turns::default();
    let screen = Screen::new(b, kind)?;
    let output = kind.output(b)?;
    let output = kind.textures(b, output)?;
    for number in 0..6 {
        all.other(kind.decoded(b, number, WHOLE, output)?);
        let name = format!("picture-{number}");
        let work = screen.frame(b, &mut all, &name, output, number % 2 == 0)?;
        all.main(work);
    }
    Ok(all)
}

fn new_textures(b: &mut Bench<'_>, kind: &Kind) -> Result<Turns, Abort> {
    let mut all = Turns::default();
    let screen = Screen::new(b, kind)?;
    let pool = [kind.output(b)?, kind.output(b)?];
    let let_go = |textures: [Handle; 2]| {
        textures.map(|texture| RenderWork::Release(Released::Texture(texture)))
    };
    for number in 0..6 {
        let output = pool[number as usize % pool.len()];
        let written = kind.textures(b, output)?;
        let mut work = kind.decoded(b, number, WHOLE, written)?;
        work.extend(let_go(written));
        all.other(work);
        let read = kind.textures(b, output)?;
        let name = format!("picture-{number}");
        let mut work = screen.frame(b, &mut all, &name, read, number % 3 != 1)?;
        work.extend(let_go(read));
        all.main(work);
    }
    Ok(all)
}

/// A turn of [`made_from_others`].
enum Turn {
    /// A picture of its own codes, into an output.
    Alone { number: u32, into: usize },
    /// A picture made from those two outputs hold.
    Between {
        number: u32,
        into: usize,
        from: [usize; 2],
    },
    /// The frame that shows a picture an output holds.
    Shown { number: u32, output: usize },
}

fn made_from_others(b: &mut Bench<'_>, kind: &Kind) -> Result<Turns, Abort> {
    use Turn::{Alone, Between, Shown};
    /// The side of a block, in texels of the first plane.
    const BLOCK: u32 = 16;
    let turn = |number, output| Shown { number, output };
    let between = |number, into, from| Between { number, into, from };
    let turns = [
        Alone { number: 0, into: 0 },
        Alone { number: 3, into: 1 },
        turn(0, 0),
        between(1, 2, [0, 1]),
        turn(1, 2),
        between(2, 2, [0, 1]),
        turn(2, 2),
        turn(3, 1),
        Alone { number: 6, into: 0 },
        between(4, 2, [1, 0]),
        turn(4, 2),
        between(5, 2, [1, 0]),
        turn(5, 2),
        turn(6, 0),
    ];
    let mut all = Turns::default();
    let screen = Screen::new(b, kind)?;
    let mut pool = Vec::new();
    for _ in 0..3 {
        let output = kind.output(b)?;
        pool.push(kind.textures(b, output)?);
    }
    for turn in turns {
        match turn {
            Alone { number, into } => {
                let work = kind.decoded(b, number, WHOLE, pool[into])?;
                all.other(work);
            }
            Between { number, into, from } => {
                let mut work = Vec::new();
                for block in 0..SIZE[0] / BLOCK * (SIZE[1] / BLOCK) {
                    let to = [block * BLOCK % SIZE[0], block * BLOCK / SIZE[0] * BLOCK];
                    // From the one or the other, moved along by a few texels where there is room.
                    let source = pool[from[(block * number % 3 % 2) as usize]];
                    let by = 2 * (block % 3) + 2 * number;
                    let along = (to[0] + by).min(SIZE[0] - BLOCK);
                    for (at, (from, into)) in source.into_iter().zip(pool[into]).enumerate() {
                        work.push(RenderWork::CopyTexture {
                            from,
                            from_origin: [along >> at, to[1] >> at],
                            size: [BLOCK >> at; 2],
                            into,
                            into_origin: to.map(|to| to >> at),
                        });
                    }
                }
                let corrected = ([6 * number, 2 * number], [20, 12]);
                work.extend(kind.decoded(b, number, corrected, pool[into])?);
                all.other(work);
            }
            Shown { number, output } => {
                let name = format!("picture-{number}");
                let work = screen.frame(b, &mut all, &name, pool[output], true)?;
                all.main(work);
            }
        }
    }
    Ok(all)
}

fn shown_again(b: &mut Bench<'_>) {
    const PICTURES: u64 = 5;
    for (row, events, decoder_first) in [
        ("one-queue", false, false),
        ("in-order", true, false),
        ("second-queue-first", true, true),
    ] {
        b.row(row, |b| {
            let screen = Screen::new(b, &EIGHT)?;
            let mut pool = Vec::new();
            for _ in 0..2 {
                let output = EIGHT.output(b)?;
                pool.push(EIGHT.textures(b, output)?);
            }
            let mut all = Turns::default();
            let mut queued = Vec::new();
            for number in 0..PICTURES {
                let output = pool[number as usize % pool.len()];
                // The decoder signals 2n + 1 behind picture n, and the frame that first shows it
                // 2n + 2: the picture before it, in the output the next one takes, was shown for
                // the last time by then.
                let mut work = Vec::new();
                if events && number > 0 {
                    work.push(RenderWork::WaitForEvent(2 * number));
                }
                work.extend(EIGHT.decoded(b, number as u32, WHOLE, output)?);
                if events {
                    work.push(RenderWork::SignalEvent(2 * number + 1));
                }
                queued.push(Queued {
                    other: events,
                    work,
                });
                let mut work = Vec::new();
                if number > 0 {
                    let last = pool[(number as usize - 1) % pool.len()];
                    let name = format!("picture-{}-again", number - 1);
                    work.extend(screen.frame(b, &mut all, &name, last, number % 2 == 0)?);
                }
                if events {
                    work.push(RenderWork::WaitForEvent(2 * number + 1));
                }
                let name = format!("picture-{number}");
                work.extend(screen.frame(b, &mut all, &name, output, true)?);
                if events {
                    work.push(RenderWork::SignalEvent(2 * number + 2));
                }
                queued.push(Queued { other: false, work });
            }
            if decoder_first {
                queued.sort_by_key(|queued| !queued.other);
            }
            b.render_on_queues(&queued)?;
            show(b, all.shown)
        });
    }
}

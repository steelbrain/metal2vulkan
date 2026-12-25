//! One IOSurface the CPU and the GPU use in turn: what each reads of the other's writes.
//!
//! A program is a list of [`Step`]s both sides run alike. Each GPU step is a command buffer of its
//! own, committed and not waited for; a CPU step first waits for every one before it, then locks
//! the surface. So a step sees every write before it, and nothing here reads what the GPU still
//! writes.
//!
//! A surface is [`SIDE`] texels a side of four 8-bit channels, its rows [`ROW`] bytes apart. What
//! lies past a row's texels is no part of an answer: where the GPU has memory of its own, a texture
//! holds no such bytes.

use crate::api_probes::Facts;
use crate::case::{Answer, Failure};
use crate::event_orders::Status;

/// The texels along each side of a surface.
pub const SIDE: u32 = 8;

/// The bytes of a row's texels.
pub const TEXELS: usize = SIDE as usize * 4;

/// The bytes from one row to the next, longer than a row's texels, as a video decoder's are.
pub const ROW: usize = 256;

/// The bytes of a surface.
pub const BYTES: usize = ROW * SIDE as usize;

/// Texels `[x, y]` on, `[width, height]` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub at: [u32; 2],
    pub size: [u32; 2],
}

const fn rect(x: u32, y: u32, width: u32, height: u32) -> Rect {
    Rect {
        at: [x, y],
        size: [width, height],
    }
}

/// The whole surface.
const WHOLE: Rect = rect(0, 0, SIDE, SIDE);

/// One step. `through` is a texture's number and `queue` a queue's, 0 or 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// `newTextureWithDescriptor:iosurface:plane:` of the surface of this number, as the texture of
    /// that number.
    Make { through: usize, surface: usize },
    /// The program lets the texture go.
    Release { through: usize },
    /// The CPU writes [`texel`]s of `turn` into the rectangle, under a lock.
    CpuWrites { surface: usize, turn: u8, of: Rect },
    /// The CPU reads every texel, under a lock for reading alone or for writing too.
    CpuReads { surface: usize, read_only: bool },
    /// A render pass that loads the texture and draws the rectangle in [`colour`] `turn`.
    Draw {
        through: usize,
        turn: u8,
        of: Rect,
        queue: usize,
    },
    /// A blit of [`texel`]s of `turn` from a buffer into the rectangle.
    Copy {
        through: usize,
        turn: u8,
        of: Rect,
        queue: usize,
    },
    /// A kernel reads every texel.
    KernelReads { through: usize, queue: usize },
}

/// Which program [`crate::case::Side::surface_turns`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turns {
    InTurn,
    TwoTextures,
    MadeBetween,
    TwoSurfaces,
}

/// The most surfaces and textures a program holds at once.
pub const SURFACES: usize = 2;
pub const TEXTURES: usize = 2;
pub const QUEUES: usize = 2;

const fn cpu(surface: usize, turn: u8, of: Rect) -> Step {
    Step::CpuWrites { surface, turn, of }
}

const fn read_only(surface: usize) -> Step {
    Step::CpuReads {
        surface,
        read_only: true,
    }
}

const fn read_for_writing(surface: usize) -> Step {
    Step::CpuReads {
        surface,
        read_only: false,
    }
}

const fn make(through: usize, surface: usize) -> Step {
    Step::Make { through, surface }
}

const fn draw(through: usize, turn: u8, of: Rect, queue: usize) -> Step {
    Step::Draw {
        through,
        turn,
        of,
        queue,
    }
}

const fn copy(through: usize, turn: u8, of: Rect, queue: usize) -> Step {
    Step::Copy {
        through,
        turn,
        of,
        queue,
    }
}

const fn kernel(through: usize, queue: usize) -> Step {
    Step::KernelReads { through, queue }
}

/// The CPU and the GPU write parts of one surface by turns; the draw and the copy reach the last
/// texel of their rows.
const IN_TURN: &[Step] = &[
    make(0, 0),
    cpu(0, 1, WHOLE),
    kernel(0, 0),
    draw(0, 2, rect(2, 1, 6, 5), 0),
    read_only(0),
    cpu(0, 3, rect(0, 4, 4, 4)),
    kernel(0, 0),
    read_for_writing(0),
    copy(0, 4, rect(4, 5, 4, 3), 0),
    kernel(0, 0),
    draw(0, 5, rect(0, 0, 1, 8), 0),
    read_only(0),
    read_only(0),
    cpu(0, 6, rect(7, 7, 1, 1)),
    draw(0, 7, rect(6, 7, 1, 1), 0),
    read_for_writing(0),
];

/// Two textures over one surface: each reads what the other wrote, on one queue and on another.
const TWO_TEXTURES: &[Step] = &[
    make(0, 0),
    make(1, 0),
    cpu(0, 1, WHOLE),
    draw(0, 2, rect(0, 0, 5, 5), 0),
    kernel(1, 0),
    copy(1, 3, rect(3, 3, 5, 5), 0),
    kernel(0, 0),
    draw(0, 4, rect(6, 0, 2, 2), 1),
    kernel(1, 0),
    copy(1, 5, rect(0, 6, 2, 2), 1),
    draw(0, 6, rect(0, 7, 8, 1), 0),
    kernel(1, 1),
    cpu(0, 7, rect(4, 4, 1, 1)),
    kernel(0, 0),
    kernel(1, 1),
    read_only(0),
];

/// Textures made after the writes and let go right behind their own.
const MADE_BETWEEN: &[Step] = &[
    cpu(0, 1, WHOLE),
    make(0, 0),
    kernel(0, 0),
    draw(0, 2, rect(1, 1, 7, 3), 0),
    Step::Release { through: 0 },
    make(1, 0),
    kernel(1, 0),
    cpu(0, 3, rect(0, 5, 8, 2)),
    Step::Release { through: 1 },
    read_only(0),
    make(0, 0),
    kernel(0, 0),
    copy(0, 4, rect(7, 0, 1, 8), 0),
    Step::Release { through: 0 },
    read_only(0),
];

/// Two surfaces filled, drawn over and read by turns, as a player shows its frames.
const TWO_SURFACES: &[Step] = &[
    make(0, 0),
    make(1, 1),
    cpu(0, 1, WHOLE),
    kernel(0, 0),
    draw(0, 2, rect(0, 6, 8, 2), 0),
    cpu(1, 3, WHOLE),
    kernel(1, 0),
    draw(1, 4, rect(0, 6, 8, 2), 0),
    read_only(0),
    cpu(0, 5, WHOLE),
    kernel(0, 0),
    draw(0, 6, rect(0, 6, 8, 2), 0),
    read_only(1),
    cpu(1, 7, WHOLE),
    kernel(1, 0),
    draw(1, 8, rect(0, 6, 8, 2), 0),
    kernel(0, 0),
    read_only(0),
    read_only(1),
];

impl Turns {
    pub const fn steps(self) -> &'static [Step] {
        match self {
            Self::InTurn => IN_TURN,
            Self::TwoTextures => TWO_TEXTURES,
            Self::MadeBetween => MADE_BETWEEN,
            Self::TwoSurfaces => TWO_SURFACES,
        }
    }
}

/// The texel the CPU or a blit writes at `[x, y]` in `turn`: its place, so none can stand for
/// another's.
pub const fn texel(turn: u8, x: u32, y: u32) -> [u8; 4] {
    [turn, 0x10 + x as u8, 0x20 + y as u8, 0x80 + turn]
}

/// The bytes of a rectangle of [`texel`]s, its rows one after the other.
pub fn texels(turn: u8, of: Rect) -> Vec<u8> {
    let [x, y] = of.at;
    let [width, height] = of.size;
    (y..y + height)
        .flat_map(|y| (x..x + width).flat_map(move |x| texel(turn, x, y)))
        .collect()
}

/// The 8-bit codes a draw of `turn` leaves in each texel.
pub const fn colour(turn: u8) -> [u8; 4] {
    [0xF0 - turn, 0xE0 + turn, turn, 0xFF]
}

/// What `apr_rect` and `apr_colour` read for a draw: the rectangle's corners in clip space, then
/// its colour.
pub fn drawn(turn: u8, of: Rect) -> [u32; 8] {
    let across = |x: u32| 2.0 * x as f32 / SIDE as f32 - 1.0;
    let [x, y] = of.at;
    let [width, height] = of.size;
    let corners = [
        across(x),
        -across(y),
        across(x + width),
        -across(y + height),
    ];
    let codes = colour(turn).map(|code| f32::from(code) / 255.0);
    std::array::from_fn(|at| match at {
        0..4 => corners[at].to_bits(),
        _ => codes[at - 4].to_bits(),
    })
}

/// The texels of a surface's bytes, without what lies past each row's.
pub fn without_padding(bytes: &[u8]) -> Vec<u8> {
    (bytes.chunks(ROW).flat_map(|row| &row[..TEXELS]).copied()).collect()
}

/// A command buffer waited for: it completed, or its status is the program's answer.
pub fn completed(status: &Status) -> Answer<()> {
    match status {
        Status::Read(word) if word == "Completed" => Ok(()),
        _ => Err(Failure::named("CommandBuffer", format!("{status:?}"))),
    }
}

/// One side's own calls, a step each.
pub trait Turning {
    fn make(&mut self, through: usize, surface: usize) -> Answer<()>;
    fn release(&mut self, through: usize);
    /// Wait for every command buffer committed so far.
    fn settle(&mut self) -> Answer<()>;
    /// Write `bytes`, rows of the rectangle, into the locked surface.
    fn cpu_writes(&mut self, surface: usize, of: Rect, bytes: &[u8]) -> Answer<()>;
    /// The surface's [`BYTES`], under a lock.
    fn cpu_reads(&mut self, surface: usize, read_only: bool) -> Answer<Vec<u8>>;
    /// Commit a draw of [`drawn`]'s words.
    fn draw(&mut self, through: usize, words: [u32; 8], queue: usize) -> Answer<()>;
    /// Commit a blit of `bytes` into the rectangle.
    fn copy(&mut self, through: usize, of: Rect, bytes: &[u8], queue: usize) -> Answer<()>;
    /// Commit a kernel that reads the texture into result `at`, of 64 words.
    fn kernel_reads(&mut self, through: usize, at: usize, queue: usize) -> Answer<()>;
    /// The words of result `at`, once settled.
    fn result(&mut self, at: usize) -> Answer<Vec<u32>>;
}

/// Run `turns` on `side`. A command buffer of another queue than the one before it follows once
/// that one completed.
pub fn run(turns: Turns, side: &mut dyn Turning) -> Answer<Facts> {
    let mut read = Vec::new();
    let mut last_queue = 0;
    for (at, &step) in turns.steps().iter().enumerate() {
        let queue = match step {
            Step::Draw { queue, .. }
            | Step::Copy { queue, .. }
            | Step::KernelReads { queue, .. } => queue,
            _ => last_queue,
        };
        if queue != last_queue {
            side.settle()?;
            last_queue = queue;
        }
        match step {
            Step::Make { through, surface } => side.make(through, surface)?,
            Step::Release { through } => side.release(through),
            Step::CpuWrites { surface, turn, of } => {
                side.settle()?;
                side.cpu_writes(surface, of, &texels(turn, of))?;
            }
            Step::CpuReads { surface, read_only } => {
                side.settle()?;
                let bytes = without_padding(&side.cpu_reads(surface, read_only)?);
                read.push((format!("step-{at}/cpu-reads-surface-{surface}"), Ok(bytes)));
            }
            Step::Draw {
                through, turn, of, ..
            } => side.draw(through, drawn(turn, of), queue)?,
            Step::Copy {
                through, turn, of, ..
            } => side.copy(through, of, &texels(turn, of), queue)?,
            Step::KernelReads { through, .. } => {
                side.kernel_reads(through, at, queue)?;
                let name = format!("step-{at}/kernel-reads-texture-{through}");
                read.push((name, Err(at)));
            }
        }
    }
    side.settle()?;
    let mut facts = Facts::new();
    for (name, answer) in read {
        facts = match answer {
            Ok(bytes) => facts.bytes(name, bytes),
            Err(at) => facts.words(name, &side.result(at)?),
        };
    }
    Ok(facts)
}

/// What every read of `turns` answers where each step sees every write before it: the expectation
/// of the case's own test, no site.
#[cfg(test)]
pub fn expected(turns: Turns) -> Vec<Vec<u8>> {
    let mut surfaces = [[[0u8; 4]; (SIDE * SIDE) as usize]; SURFACES];
    let mut of_texture = [0; TEXTURES];
    let mut reads = Vec::new();
    for &step in turns.steps() {
        let mut write = |surface: usize, of: Rect, code: &dyn Fn(u32, u32) -> [u8; 4]| {
            for y in of.at[1]..of.at[1] + of.size[1] {
                for x in of.at[0]..of.at[0] + of.size[0] {
                    surfaces[surface][(y * SIDE + x) as usize] = code(x, y);
                }
            }
        };
        match step {
            Step::Make { through, surface } => of_texture[through] = surface,
            Step::Release { .. } => {}
            Step::CpuWrites { surface, turn, of } => {
                write(surface, of, &|x, y| texel(turn, x, y));
            }
            Step::Copy {
                through, turn, of, ..
            } => write(of_texture[through], of, &|x, y| texel(turn, x, y)),
            Step::Draw {
                through, turn, of, ..
            } => write(of_texture[through], of, &|_, _| colour(turn)),
            Step::CpuReads { surface, .. } => reads.push(surfaces[surface].concat()),
            Step::KernelReads { through, .. } => reads.push(surfaces[of_texture[through]].concat()),
        }
    }
    reads
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Turns; 4] = [
        Turns::InTurn,
        Turns::TwoTextures,
        Turns::MadeBetween,
        Turns::TwoSurfaces,
    ];

    /// Every write shows in the next read of its surface: a side that lost any one of them answers
    /// another byte there.
    #[test]
    fn every_write_is_read_before_it_is_gone() {
        for turns in ALL {
            let steps = turns.steps();
            for (at, step) in steps.iter().enumerate() {
                let turn = match *step {
                    Step::CpuWrites { turn, .. } => texel(turn, 0, 0)[3],
                    Step::Copy { turn, .. } => texel(turn, 0, 0)[3],
                    Step::Draw { turn, .. } => colour(turn)[0],
                    _ => continue,
                };
                let before = (steps[..at].iter())
                    .filter(|s| matches!(s, Step::CpuReads { .. } | Step::KernelReads { .. }))
                    .count();
                let seen = (expected(turns)[before..].iter()).any(|read| {
                    read.as_chunks::<4>()
                        .0
                        .iter()
                        .any(|t| t[3] == turn || t[0] == turn)
                });
                assert!(seen, "{turns:?} step {at}");
            }
        }
    }

    /// The status word both sides read of a completed command buffer lets a program go on.
    #[test]
    fn a_completed_command_buffer_is_no_failure() {
        assert!(completed(&Status::read("Completed")).is_ok());
        assert!(completed(&Status::read("Error")).is_err());
        assert!(completed(&Status::NeverSettled).is_err());
    }

    /// Every rectangle lies inside a surface, and a drawn one starts and ends on whole texels.
    #[test]
    fn every_rectangle_is_inside() {
        for turns in ALL {
            for step in turns.steps() {
                if let Step::Draw { of, .. } | Step::Copy { of, .. } | Step::CpuWrites { of, .. } =
                    step
                {
                    assert!((0..2).all(|axis| of.at[axis] + of.size[axis] <= SIDE));
                }
            }
        }
    }
}

//! Hundreds of small command buffers, each over what the last one left, as a program makes that
//! commits after every little thing or that waits after each. All but the two queues' are committed as
//! soon as they are encoded: Metal's queue holds 64 that have not completed, and one more waits.
//!
//! - `four-hundred-command-buffers-of-one-draw`: a rectangle each onto one target, empty command
//!   buffers among them, and copies of what stands at eight of them.
//! - `three-hundred-command-buffers-of-one-kind-each`: a kernel, an upload and a draw by turns, over one
//!   buffer, one texture and one target.
//! - `two-queues-in-a-hundred-turns`: the same target drawn on by two queues in an event's order.
//! - `host-and-kernel-by-turns`: words the host writes, a kernel adds to and the host reads, sixty
//!   times over, each command buffer waited for.
//!
//! Every colour is a code of its format and every edge lies between pixels, so no answer rests on how a
//! GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of 64 threads or a rectangle, over textures of 64 by 32 texels.
//! Every value a command buffer waits for is signalled by another of the same call, none of which waits
//! for a later one of its own queue.

use super::frame_queues::{both_orders, Turns};
use super::frame_steps::{over_words, plain, CORNERS};
use super::frame_targets::{drawing, pass};
use super::many_draws::{color, corners, solid, DRAWS, FORMAT, SIDES};
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, PassColor, Plane, Queued, ReadAt, RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::PrimitiveType;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("four-hundred-command-buffers-of-one-draw", one_draw),
        Scene::new("three-hundred-command-buffers-of-one-kind-each", kinds),
        Scene::new("two-queues-in-a-hundred-turns", |b| {
            both_orders(b, two_queues);
        }),
        Scene::new("host-and-kernel-by-turns", by_turns),
    ]
}

/// The bytes of a row of [`SIDES`], and of all of it.
const ROW: u32 = 4 * SIDES[0];
const LENGTH: usize = (ROW * SIDES[1]) as usize;
const WORDS: u32 = 64;

/// The rectangle of draw `n` onto `target`, which the first one clears.
fn drawn(solid: Handle, target: Handle, n: u32) -> RenderWork {
    let onto = match n {
        0 => PassColor::cleared(target, [0.0; 4]),
        _ => PassColor::loaded(target),
    };
    let bytes = |values: [f32; 4]| values.into_iter().flat_map(f32::to_le_bytes).collect();
    // Apart, so that a draw left out or drawn late shows.
    let place = n * 37 % DRAWS;
    pass(
        vec![onto],
        None,
        vec![
            RenderStep::Pipeline(solid),
            RenderStep::VertexBytes {
                bytes: bytes(corners(place)),
                index: 0,
            },
            RenderStep::FragmentBytes {
                bytes: bytes(color(n)),
                index: 0,
            },
            draw(PrimitiveType::Triangle, 6),
        ],
    )
}

/// The copy of all of `target` into a buffer of `shown`.
fn copied(
    b: &mut Bench<'_>,
    shown: &mut Turns,
    name: String,
    target: Handle,
) -> Result<RenderWork, Abort> {
    let into = b.zeroed(LENGTH)?;
    shown.shown.push((name, into, LENGTH, Element::U8, ROW));
    Ok(RenderWork::ReadTexture {
        texture: target,
        into,
        offset: 0,
        row_pitch: ROW,
        size: SIDES,
        plane: Plane::Whole,
        at: ReadAt::BASE,
    })
}

/// Commits every turn on one queue, one behind another, and shows what they left.
fn run(b: &mut Bench<'_>, all: Turns) -> Result<(), Abort> {
    let queued: Vec<_> = (all.turns.into_iter())
        .map(|(other, work)| Queued { other, work })
        .collect();
    b.render_as_encoded(&queued)?;
    super::frame_queues::show(b, all.shown)
}

fn one_draw(b: &mut Bench<'_>) {
    b.row("in-flight", |b| {
        let mut all = Turns::default();
        let solid = solid(b)?;
        let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
        for n in 0..400 {
            all.main(vec![drawn(solid, target, n)]);
            if n % 7 == 3 {
                all.main(Vec::new());
            }
            if n % 50 == 49 {
                let copy = copied(b, &mut all, format!("behind-{n}"), target)?;
                all.main(vec![copy]);
            }
        }
        run(b, all)
    });
}

fn kinds(b: &mut Bench<'_>) {
    b.row("in-flight", |b| {
        let mut all = Turns::default();
        let raises = b.kernel("compute_orders", "raise_words")?;
        let reads = plain(b, "tob_read", ColorState::new(FORMAT))?;
        let whole = b.floats(&CORNERS)?;
        let by = b.words(&[0x0002_0105])?;
        let words = b.words(&[0xff00_0000; WORDS as usize])?;
        let texture = b.target(&TargetSpec::read(FORMAT, SIDES))?;
        let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
        let clears = [[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]];
        for (clear, texture) in clears.into_iter().zip([texture, target]) {
            all.main(vec![pass(
                vec![PassColor::cleared(texture, clear)],
                None,
                Vec::new(),
            )]);
        }
        for n in 0..100u32 {
            all.main(vec![over_words(raises, vec![(words, 0), (by, 0)], WORDS)]);
            all.main(vec![RenderWork::WriteTextureAt {
                from: words,
                offset: 0,
                row_pitch: 64,
                size: [16, 4],
                texture,
                origin: [n * 7 % 49, n * 5 % 29],
            }]);
            let part = ScissorBox::new(
                (n * 7 % 40).into(),
                (n * 3 % 20).into(),
                (9 + n % 16).into(),
                (5 + n % 8).into(),
            );
            let steps = drawing((reads, whole), texture, part);
            all.main(vec![pass(vec![PassColor::loaded(target)], None, steps)]);
            if n % 25 == 24 {
                let copy = copied(b, &mut all, format!("behind-{n}"), target)?;
                all.main(vec![copy]);
            }
        }
        run(b, all)
    });
}

fn two_queues(b: &mut Bench<'_>) -> Result<Turns, Abort> {
    let mut all = Turns::default();
    let solid = solid(b)?;
    let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
    for n in 0..100 {
        let mut work = vec![drawn(solid, target, n)];
        if n % 50 == 49 {
            work.push(copied(b, &mut all, format!("behind-{n}"), target)?);
        }
        match n % 2 {
            0 => all.main(work),
            _ => all.other(work),
        }
    }
    Ok(all)
}

fn by_turns(b: &mut Bench<'_>) {
    const LENGTH: u32 = 4 * WORDS;
    for (name, managed) in [("shared", false), ("managed", true)] {
        b.row(name, |b| {
            let raises = b.kernel("compute_orders", "raise_words")?;
            let start: Vec<u32> = (0..WORDS).map(|n| n.wrapping_mul(0x0101_0107)).collect();
            let bytes: Vec<u8> = start.iter().copied().flat_map(u32::to_le_bytes).collect();
            let words = match managed {
                true => b.managed(&bytes)?,
                false => b.buffer(&bytes)?,
            };
            let by = b.words(&[0x0010_0003])?;
            let read = b.zeroed(LENGTH as usize)?;
            for round in 0..60u32 {
                // A few words more, which move through the buffer.
                let first = round * 5 % 56;
                let written = (0..8).map(|n| (round + 1) * 0x0001_0001 + n);
                b.render(&[
                    RenderWork::ModifyBuffer {
                        buffer: words,
                        offset: u64::from(4 * first),
                        bytes: written.flat_map(u32::to_le_bytes).collect(),
                    },
                    over_words(raises, vec![(words, 0), (by, 0)], WORDS),
                    RenderWork::CopyBuffer {
                        from: words,
                        from_offset: 0,
                        into: read,
                        into_offset: 0,
                        length: LENGTH.into(),
                    },
                ])?;
                if round % 12 == 11 {
                    let bytes = b.read(read, LENGTH as usize)?;
                    b.shows(&format!("round-{round}"), bytes, Element::U32, 8);
                }
            }
            Ok(())
        });
    }
}

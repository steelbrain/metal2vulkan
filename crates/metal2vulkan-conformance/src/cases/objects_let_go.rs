//! Buffers and textures a program lets go of while the command buffer that uses them runs. A new
//! object as large takes each one's place at once: a buffer whose every byte is 0xff, or a texture
//! nothing is loaded into. What the frames show must be the old ones'.
//!
//! - `buffers-let-go-while-their-frame-runs`: eight frames of two thousand rectangles, each from a
//!   buffer of its own that goes as the next frame is encoded.
//! - `textures-let-go-while-their-frame-runs`: a picture uploaded, drawn and copied by each frame, and
//!   the target it is drawn onto, both let go of so.
//! - `textures-filled-by-the-host-by-turns`: a shared or a managed texture for each frame in flight,
//!   which the host fills as the others are drawn.
//!
//! Each command buffer is committed as soon as it is encoded. Every colour is a code of its format, and
//! every edge lies between pixels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle, over textures of 64 by 32 texels. The host writes no texture
//! a command buffer in flight uses, and Metal keeps what a command buffer uses until it completes.

use super::frame_targets::pass;
use super::long_command_buffers::{drawn_from, rectangles, texels, Draws, Left, ROW, WHOLE};
use super::many_draws::{DRAWS, FORMAT, SIDES};
use crate::render::{PassColor, Queued, Released, RenderStep, RenderWork, TargetSpec};
use crate::scene::{Bench, Scene};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("buffers-let-go-while-their-frame-runs", buffers),
        Scene::new("textures-let-go-while-their-frame-runs", textures),
        Scene::new("textures-filled-by-the-host-by-turns", by_turns),
    ]
}

const FRAMES: u32 = 8;

fn buffers(b: &mut Bench<'_>) {
    b.row("eight-frames", |b| {
        let draws = Draws::new(b)?;
        let mut held = Vec::new();
        for frame in 0..FRAMES {
            held.push(b.buffer(&rectangles(0..DRAWS, 700 * frame))?);
        }
        let mut left = Left::default();
        let mut queued = Vec::new();
        for frame in 0..FRAMES {
            let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
            let mut work = Vec::new();
            if frame > 0 {
                let last = held[frame as usize - 1];
                work.push(RenderWork::Release(Released::Buffer(last)));
            }
            let mut steps = vec![RenderStep::Pipeline(draws.solid)];
            // Its own rectangles twice, the second time from the middle on.
            let own = held[frame as usize];
            steps.extend(drawn_from(own, 0..DRAWS));
            steps.extend(drawn_from(own, DRAWS / 2..DRAWS));
            let clear = PassColor::cleared(target, [0.0; 4]);
            work.push(pass(vec![clear], None, steps));
            work.push(left.copy(b, format!("frame-{frame}"), target)?);
            queued.push(Queued { other: false, work });
        }
        b.render_as_encoded(&queued)?;
        left.show(b)
    });
}

fn textures(b: &mut Bench<'_>) {
    b.row("eight-frames", |b| {
        let draws = Draws::new(b)?;
        let buffer = b.buffer(&rectangles(0..DRAWS, 0))?;
        let mut held = Vec::new();
        for _ in 0..FRAMES {
            let picture = b.target(&TargetSpec::read(FORMAT, SIDES))?;
            held.push([picture, b.target(&TargetSpec::read(FORMAT, SIDES))?]);
        }
        let mut left = Left::default();
        let mut queued = Vec::new();
        for frame in 0..FRAMES {
            let [picture, target] = held[frame as usize];
            let mut work = Vec::new();
            if frame > 0 {
                let last = held[frame as usize - 1];
                work.extend(last.map(|last| RenderWork::Release(Released::Texture(last))));
            }
            work.push(RenderWork::WriteTexture {
                from: b.buffer(&texels(20 + frame))?,
                offset: 0,
                row_pitch: ROW,
                size: SIDES,
                texture: picture,
            });
            // The picture, and rectangles over all but some rows of it.
            let from = 100 * frame;
            let steps = draws.over(picture, WHOLE, buffer, from..from + 1000);
            let clear = PassColor::cleared(target, [0.0; 4]);
            work.push(pass(vec![clear], None, steps));
            work.push(left.copy(b, format!("frame-{frame}/target"), target)?);
            work.push(left.copy(b, format!("frame-{frame}/picture"), picture)?);
            queued.push(Queued { other: false, work });
        }
        b.render_as_encoded(&queued)?;
        left.show(b)
    });
}

fn by_turns(b: &mut Bench<'_>) {
    const HELD: u32 = 4;
    for (name, managed) in [("shared", false), ("managed", true)] {
        b.row(name, |b| {
            let draws = Draws::new(b)?;
            let buffer = b.buffer(&rectangles(0..DRAWS, 0))?;
            let spec = TargetSpec::read(FORMAT, SIDES);
            let mut held = Vec::new();
            for _ in 0..HELD {
                held.push(b.target(&match managed {
                    true => spec.managed(),
                    false => spec.shared(),
                })?);
            }
            let target = b.target(&TargetSpec::read(FORMAT, SIDES))?;
            let mut left = Left::default();
            for lap in 0..3 {
                let mut queued = Vec::new();
                for at in 0..HELD {
                    let frame = lap * HELD + at;
                    let texture = held[at as usize];
                    let [x, y] = [frame * 5 % 20, frame * 3 % 9];
                    let bytes = texels(40 + frame);
                    // All of it first, and then a part.
                    let (origin, size) = match lap {
                        0 => ([0, 0], SIDES),
                        _ => ([x, y], [SIDES[0] - x - 7, SIDES[1] - y - 3]),
                    };
                    let steps = draws.over(texture, WHOLE, buffer, 90 * frame..90 * frame + 900);
                    let clear = PassColor::cleared(target, [0.0; 4]);
                    let work = vec![
                        RenderWork::ReplaceRegion {
                            texture,
                            origin,
                            size,
                            row_pitch: ROW,
                            bytes: bytes[..(ROW * size[1]) as usize].to_vec(),
                        },
                        pass(vec![clear], None, steps),
                        left.copy(b, format!("frame-{frame}"), target)?,
                    ];
                    queued.push(Queued { other: false, work });
                }
                b.render_as_encoded(&queued)?;
            }
            left.show(b)
        });
    }
}

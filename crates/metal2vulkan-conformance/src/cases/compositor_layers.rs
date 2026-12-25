//! What a window system or a page does with a picture between drawing it and showing it: groups of
//! layers drawn into a texture of their own, masked, blurred, scaled, or remade in another size.
//!
//! - `layers-flattened-then-laid-over`: each group of two layers drawn into one texture that the groups
//!   of a frame use by turns, a group that holds another, and three frames of them.
//! - `layers-masked-by-a-picture`: a group multiplied by a mask's alpha, or by what the mask leaves, and
//!   laid over the screen.
//! - `shadow-blurred-under-its-window`: a shape summed with its neighbours along its rows, then along
//!   its columns, and laid under the window that casts it, as the window moves.
//! - `window-remade-in-another-size`: a window whose texture each frame lets go of while the frame's
//!   command buffer still draws it, for one of another size.
//! - `pictures-drawn-at-whole-scales`: parts of a picture two, three and four times as large.
//!
//! The frames of a case are command buffers committed with no wait between, each copied out at its end.
//!
//! A layer's texels are opaque, or transparent and black, so a blend keeps one of its two operands; the
//! blurred shape's are small whole numbers, whose sixteenths a half holds. Every edge lies between
//! pixels and no sample on the line between two texels, so no answer rests on how a GPU rounds.
//!
//! # Why this family is safe
//!
//! Each command is a blit or a rectangle, over textures of 32 by 16 texels at most.

use super::compositor_frames::{over, run, Placed, KEPT, PLACED};
use super::frame_steps::adding;
use super::frame_targets::pass;
use super::surface_composites::{picture, read, surface, window, FORMAT, LENGTH, ROW, SIZE};
use crate::case::{Abort, Handle};
use crate::render::{
    Blend, ColorState, PassColor, Plane, Queued, ReadAt, Released, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{BlendFactor, PixelFormat};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("layers-flattened-then-laid-over", flattened).announcing(PLACED),
        Scene::new("layers-masked-by-a-picture", masked).announcing(PLACED),
        Scene::new("shadow-blurred-under-its-window", blurred).announcing(PLACED),
        Scene::new("window-remade-in-another-size", remade).announcing(PLACED),
        Scene::new("pictures-drawn-at-whole-scales", scaled).announcing(PLACED),
    ]
}

/// The whole of a texture of the screen's size.
const ALL: ([u32; 2], [u32; 2]) = ([0, 0], SIZE);

/// The pass that lays `layers`, each at a place of its own, over `onto`.
fn laid(placed: &Placed, onto: PassColor, layers: &[(Handle, [i32; 2])]) -> RenderWork {
    let steps = layers
        .iter()
        .flat_map(|&(layer, at)| placed.steps((layer, SIZE), ALL, at, (KEPT, SIZE)))
        .collect();
    pass(vec![onto], None, steps)
}

fn flattened(b: &mut Bench<'_>) {
    b.row("three-frames", |b| {
        let layers = [
            picture(b, 1)?,
            picture(b, 2)?,
            picture(b, 3)?,
            picture(b, 4)?,
        ];
        let groups = [
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
            b.target(&TargetSpec::read(FORMAT, SIZE))?,
        ];
        let screens = [surface(b, 1)?, surface(b, 2)?];
        let placed = Placed::new(b, over())?;
        let mut frames = Vec::new();
        for frame in 0..3 {
            let screen = screens[frame as usize % 2];
            let empty = |group| PassColor::cleared(group, [0.0; 4]);
            let work = vec![
                laid(
                    &placed,
                    PassColor::cleared(screen, [0.0, 0.0, 1.0, 1.0]),
                    &[(layers[0], [-20, 2 * frame])],
                ),
                laid(
                    &placed,
                    empty(groups[0]),
                    &[(layers[1], [frame, 0]), (layers[2], [16, 9])],
                ),
                laid(
                    &placed,
                    PassColor::loaded(screen),
                    &[(groups[0], [6, -3 + frame])],
                ),
                // The same texture for the next group, which goes into another one's.
                laid(
                    &placed,
                    empty(groups[0]),
                    &[(layers[3], [-9, 4]), (layers[0], [11, -6 - frame])],
                ),
                laid(
                    &placed,
                    empty(groups[1]),
                    &[(layers[2], [3, 11]), (groups[0], [2, 1])],
                ),
                laid(
                    &placed,
                    empty(groups[0]),
                    &[(groups[1], [0, 2]), (layers[1], [27, -2])],
                ),
                laid(
                    &placed,
                    PassColor::loaded(screen),
                    &[(groups[1], [-14, 5]), (groups[0], [13 - frame, 4])],
                ),
            ];
            frames.push(copied_out(b, work, screen)?);
        }
        run(b, frames)
    });
}

/// `work` and the copy of `screen` into a new buffer behind it, and that buffer.
fn copied_out(
    b: &mut Bench<'_>,
    mut work: Vec<RenderWork>,
    screen: Handle,
) -> Result<(Vec<RenderWork>, Handle), Abort> {
    let into = b.zeroed(LENGTH)?;
    work.push(read(screen, into));
    Ok((work, into))
}

fn masked(b: &mut Bench<'_>) {
    for (name, kept) in [
        ("by-its-alpha", BlendFactor::SourceAlpha),
        ("by-what-it-leaves", BlendFactor::OneMinusSourceAlpha),
    ] {
        b.row(name, |b| {
            let layers = [picture(b, 1)?, picture(b, 2)?];
            // Opaque in stripes across, whose rows start one texel apart.
            let stripes: Vec<u8> = (0..SIZE[0] * SIZE[1])
                .flat_map(|at| match (at % SIZE[0] + at / SIZE[0]) % 7 < 4 {
                    true => [(at * 5) as u8, 40, at as u8, 255],
                    false => [0; 4],
                })
                .collect();
            let mask = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let group = b.target(&TargetSpec::read(FORMAT, SIZE))?;
            let screen = surface(b, 1)?;
            let layer = Placed::new(b, over())?;
            let state = ColorState::new(FORMAT).blended(Blend::added(BlendFactor::Zero, kept));
            let by_mask = Placed::new(b, state)?;
            let mut frames = Vec::new();
            for frame in 0..3 {
                let mut work = Vec::new();
                if frame == 0 {
                    work.push(RenderWork::WriteTexture {
                        from: b.buffer(&stripes)?,
                        offset: 0,
                        row_pitch: ROW,
                        size: SIZE,
                        texture: mask,
                    });
                }
                // The mask is drawn in the pass of what it cuts, and moves.
                let mut steps = layer.steps((layers[1], SIZE), ALL, [frame, 1], (KEPT, SIZE));
                steps.extend(by_mask.steps((mask, SIZE), ALL, [0, 0], (KEPT, SIZE)));
                steps.extend(by_mask.steps(
                    (mask, SIZE),
                    ([4, 2], [16, 8]),
                    [8 + 2 * frame, 4],
                    (KEPT, SIZE),
                ));
                work.push(pass(vec![PassColor::cleared(group, [0.0; 4])], None, steps));
                work.push(laid(
                    &layer,
                    PassColor::cleared(screen, [0.0, 1.0, 0.0, 1.0]),
                    &[(layers[0], [0, 0]), (group, [-2, 1])],
                ));
                frames.push(copied_out(b, work, screen)?);
            }
            run(b, frames)
        });
    }
}

fn blurred(b: &mut Bench<'_>) {
    const HELD: PixelFormat = PixelFormat::RGBA16Float;
    /// 0, 1, 2, 4 and 8 as halves.
    const HALVES: [u16; 5] = [0, 0x3c00, 0x4000, 0x4400, 0x4800];
    b.row("four-places", |b| {
        // A box of the window is opaque, with an alpha of 1; the rest of its texels are 0.
        let texels: Vec<u8> = (0..SIZE[0] * SIZE[1])
            .flat_map(|at| {
                let (x, y) = (at % SIZE[0], at / SIZE[0]);
                match (2..13).contains(&x) && (2..9).contains(&y) {
                    true => [
                        HALVES[1 + (x + y) as usize % 4],
                        HALVES[1 + (x / 2) as usize % 4],
                        HALVES[1 + (y / 3) as usize % 4],
                        HALVES[1],
                    ],
                    false => [0; 4],
                }
            })
            .flat_map(u16::to_le_bytes)
            .collect();
        let contents = b.buffer(&texels)?;
        let [window, across, down, screen] = {
            let spec = TargetSpec::read(HELD, SIZE);
            [
                b.target(&spec)?,
                b.target(&spec)?,
                b.target(&spec)?,
                b.target(&spec)?,
            ]
        };
        let sums = Placed::new(b, adding(ColorState::new(HELD)))?;
        let lays = Placed::new(
            b,
            ColorState::new(HELD).blended(Blend::added(
                BlendFactor::One,
                BlendFactor::OneMinusSourceAlpha,
            )),
        )?;
        let mut queued = Vec::new();
        let mut left = Vec::new();
        for (frame, at) in [[0, 0], [7, 3], [18, 6], [-1, -1]].into_iter().enumerate() {
            let mut work = Vec::new();
            if frame == 0 {
                work.push(RenderWork::WriteTexture {
                    from: contents,
                    offset: 0,
                    row_pitch: 2 * ROW,
                    size: SIZE,
                    texture: window,
                });
            }
            // A quarter, a half and a quarter of the texel before, the texel, and the one after.
            for (from, into, step) in [(window, across, [1, 0]), (across, down, [0, 1])] {
                let mut steps = Vec::new();
                for (by, share) in [(-1, 0.25), (0, 0.5), (1, 0.25)] {
                    steps.extend(sums.steps(
                        (from, SIZE),
                        ALL,
                        step.map(|n: i32| n * by),
                        ([share; 4], SIZE),
                    ));
                }
                work.push(pass(vec![PassColor::cleared(into, [0.0; 4])], None, steps));
            }
            // The shadow is the sums' alpha alone, and a little lower.
            let mut steps = lays.steps(
                (down, SIZE),
                ALL,
                at.map(|n: i32| n + 2),
                ([0.0, 0.0, 0.0, 1.0], SIZE),
            );
            steps.extend(lays.steps((window, SIZE), ALL, at, (KEPT, SIZE)));
            work.push(pass(
                vec![PassColor::cleared(screen, [16.0, 32.0, 64.0, 1.0])],
                None,
                steps,
            ));
            let into = b.zeroed(2 * LENGTH)?;
            work.push(RenderWork::ReadTexture {
                texture: screen,
                into,
                offset: 0,
                row_pitch: 2 * ROW,
                size: SIZE,
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
            queued.push(Queued { other: false, work });
            left.push(into);
        }
        b.render_on_queues(&queued)?;
        for (at, frame) in left.into_iter().enumerate() {
            let bytes = b.read(frame, 2 * LENGTH)?;
            b.shows(&format!("frame-{at}"), bytes, Element::U16, 4 * SIZE[0]);
        }
        b.shows_texels("blurred", down, SIZE, Element::U16, 4)
    });
}

fn remade(b: &mut Bench<'_>) {
    /// Each frame's size of the window, and its place.
    const FRAMES: [([u32; 2], [i32; 2]); 7] = [
        ([10, 6], [2, 1]),
        ([18, 9], [2, 1]),
        ([32, 16], [0, 0]),
        ([7, 13], [21, 2]),
        ([24, 5], [-3, 9]),
        ([24, 5], [4, 10]),
        ([11, 8], [15, -2]),
    ];
    for (name, passes) in [("drawn-once", 1), ("drawn-by-two-passes", 2)] {
        b.row(name, |b| {
            let behind = picture(b, 5)?;
            let screen = surface(b, 1)?;
            let placed = Placed::new(b, over())?;
            let mut frames = Vec::new();
            for (frame, (size, at)) in FRAMES.into_iter().enumerate() {
                let contents = b.buffer(&window(9 + frame as u32))?;
                let texture = b.target(&TargetSpec::read(FORMAT, size))?;
                let mut work = vec![
                    RenderWork::WriteTexture {
                        from: contents,
                        offset: 0,
                        row_pitch: ROW,
                        size,
                        texture,
                    },
                    laid(
                        &placed,
                        PassColor::cleared(screen, [0.0; 4]),
                        &[(behind, [0, 0])],
                    ),
                ];
                for number in 0..passes {
                    let steps = placed.steps(
                        (texture, size),
                        ([0, 0], size),
                        [at[0] + 3 * number, at[1]],
                        (KEPT, SIZE),
                    );
                    work.push(pass(vec![PassColor::loaded(screen)], None, steps));
                }
                let into = b.zeroed(LENGTH)?;
                work.push(read(screen, into));
                work.push(RenderWork::Release(Released::Texture(texture)));
                frames.push((work, into));
            }
            run(b, frames)
        });
    }
}

fn scaled(b: &mut Bench<'_>) {
    b.row("two-three-and-four", |b| {
        let texture = picture(b, 6)?;
        let screen = surface(b, 1)?;
        let placed = Placed::new(b, ColorState::new(FORMAT))?;
        let mut steps: Vec<RenderStep> = Vec::new();
        for (from, extent, at, scale) in [
            ([8u32, 2u32], [16, 8], [0, 0], 2),
            ([12, 5], [4, 3], [1, 2], 3),
            ([3, 7], [5, 4], [17, -3], 3),
            ([20, 9], [3, 2], [16, 8], 4),
            ([15, 0], [1, 1], [29, 13], 4),
        ] {
            steps.extend(placed.enlarged(
                (texture, SIZE),
                (from, extent),
                (at, scale),
                (KEPT, SIZE),
            ));
        }
        let work = vec![pass(
            vec![PassColor::cleared(screen, [0.0; 4])],
            None,
            steps,
        )];
        let frame = copied_out(b, work, screen)?;
        run(b, vec![frame])
    });
}

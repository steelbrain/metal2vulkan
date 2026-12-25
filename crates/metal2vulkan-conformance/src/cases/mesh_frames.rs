//! Frames whose boxes mesh functions build, after an object function has kept those a window shows, as
//! a renderer of small clusters does.
//!
//! - `boxes-kept-by-an-object-function-for-each-frame`: one list of a hundred and twenty-eight boxes
//!   under a window that moves, sixteen boxes a draw, some draws of which keep none.
//! - `boxes-drawn-by-meshes-and-vertices-by-turns`: draws of meshes, of an object function's meshes and
//!   of a vertex function between one another in a pass, over boxes a copy replaces for each frame.
//! - `boxes-kept-by-what-the-last-pass-drew`: the object function reads a small picture that the pass
//!   before drew, and keeps the boxes that begin in a tile it shows.
//! - `hundreds-of-mesh-draws`: three hundred draws a pass of a few boxes each, each from another place
//!   of the list and under a view of its own.
//!
//! Each draw launches one mesh threadgroup at most, and one mesh's boxes lie over one another in their
//! order, so every pixel's box is the last one's. Every box covers whole pixels and every colour is a
//! code of its format.
//!
//! # Why this family is safe
//!
//! Each draw is of one object threadgroup of one thread and one mesh of sixteen boxes at most, over 64
//! by 32 pixels, and each loop of the fixture ends at sixteen.

use super::frame_targets::pass;
use super::gpu_frames::rectangles;
use super::stage_frames::Frames;
use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, MeshPipelineSpec, PassColor, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec,
};
use crate::scene::{Bench, Scene};
use metal2vulkan::metal::PixelFormat;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("boxes-kept-by-an-object-function-for-each-frame", kept),
        Scene::new("boxes-drawn-by-meshes-and-vertices-by-turns", by_turns),
        Scene::new("boxes-kept-by-what-the-last-pass-drew", behind_a_picture),
        Scene::new("hundreds-of-mesh-draws", hundreds),
    ]
}

const FIXTURE: &str = "mesh_feeds";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SCREEN: [u32; 2] = [64, 32];
/// Boxes of a list, the bytes of one, and the most a draw takes.
const BOXES: u32 = 128;
const BOX: u32 = 24;
const RUN: u32 = 16;
const FRAMES: u32 = 6;
/// The bytes from one view to the next, a multiple Metal asks of every Mac.
const VIEW: u32 = 256;
/// The sides of a tile of the small picture.
const TILE: u32 = 8;

/// The boxes of set `seed` over a field of `field` pixels: a place, sides, a colour and one of four
/// marks, which four boxes in a row share.
fn boxes(seed: u32, field: [u32; 2]) -> Vec<u32> {
    (0..BOXES)
        .flat_map(|n| {
            let k = seed * 43 + n;
            let size = [2 + k * 5 % 13, 2 + k * 7 % 9];
            let at = [k * 29 % (field[0] - size[0]), k * 23 % (field[1] - size[1])];
            let color = 0xff00_0000 | (k.wrapping_mul(0x0035_1b0d) & 0x00ff_ffff);
            [at[0], at[1], size[0], size[1], color, 1 << (k / 4 % 4)]
        })
        .collect()
}

/// A view: the boxes' move, the run of boxes a draw takes and the marks it asks for.
#[derive(Clone, Copy)]
struct View {
    by: [i32; 2],
    first: u32,
    count: u32,
    marks: u32,
}

/// The buffer of `views`, [`VIEW`] bytes from one to the next.
fn views(b: &mut Bench<'_>, views: &[View]) -> Result<Handle, Abort> {
    let words: Vec<u32> = (views.iter())
        .flat_map(|view| {
            let by = view.by.map(i32::cast_unsigned);
            let mut words = vec![by[0], by[1], SCREEN[0], SCREEN[1]];
            words.extend([view.first, view.count, view.marks, TILE]);
            words.resize(VIEW as usize / 4, 0);
            words
        })
        .collect();
    b.words(&words)
}

/// What draws boxes: the meshes of a run as it is, those an object function keeps, and vertices.
struct Draws {
    runs: Handle,
    kept: Handle,
    vertices: Handle,
}

impl Draws {
    fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        let colors = [ColorState::new(FORMAT)];
        let color = StageFunction::named("mfd_color");
        let runs = MeshPipelineSpec::new(StageFunction::named("mfd_run"), color, &colors);
        let colors = [Some(ColorState::new(FORMAT))];
        Ok(Self {
            runs: b.mesh_pipeline_of(FIXTURE, &runs)?,
            kept: launched_by(b, "mfd_keep")?,
            vertices: b.pipeline(
                FIXTURE,
                &RenderPipelineSpec::new("mfd_box", "mfd_drawn", &colors),
            )?,
        })
    }
}

/// The pipeline whose meshes the object function `object` launches.
fn launched_by(b: &mut Bench<'_>, object: &str) -> Result<Handle, Abort> {
    let colors = [ColorState::new(FORMAT)];
    let color = StageFunction::named("mfd_color");
    let spec = MeshPipelineSpec::new(StageFunction::named("mfd_kept"), color, &colors)
        .launched_by(StageFunction::named(object));
    b.mesh_pipeline_of(FIXTURE, &spec)
}

/// The step that binds view `n` of `views` to the mesh functions.
fn mesh_view(views: Handle, n: u32) -> RenderStep {
    RenderStep::MeshBuffer {
        buffer: views,
        offset: u64::from(VIEW * n),
        index: 1,
    }
}

/// The steps that draw the boxes the object function of `pipeline` keeps under view `n` of `views`.
fn keeping(pipeline: Handle, list: Handle, views: Handle, n: u32) -> [RenderStep; 6] {
    let object = |buffer, offset, index| RenderStep::ObjectBuffer {
        buffer,
        offset,
        index,
    };
    [
        RenderStep::Pipeline(pipeline),
        object(list, 0, 0),
        object(views, u64::from(VIEW * n), 1),
        RenderStep::MeshBuffer {
            buffer: list,
            offset: 0,
            index: 0,
        },
        mesh_view(views, n),
        RenderStep::DrawObjectThreadgroups {
            groups: [1; 3],
            object: [1; 3],
            mesh: [1; 3],
        },
    ]
}

/// The steps that draw the run of view `n` of `views` as one mesh.
fn running(pipeline: Handle, list: Handle, views: Handle, n: u32) -> [RenderStep; 4] {
    [
        RenderStep::Pipeline(pipeline),
        RenderStep::MeshBuffer {
            buffer: list,
            offset: 0,
            index: 0,
        },
        mesh_view(views, n),
        RenderStep::DrawMeshThreadgroups {
            groups: [1; 3],
            mesh: [1; 3],
        },
    ]
}

/// The steps that draw `count` boxes from the first of view `n` of `views` by their vertices.
fn plainly(pipeline: Handle, list: Handle, views: Handle, n: u32, count: u32) -> [RenderStep; 4] {
    [
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(list, 0),
        RenderStep::VertexBuffer {
            buffer: views,
            offset: u64::from(VIEW * n),
            index: 1,
        },
        rectangles(count),
    ]
}

fn kept(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let keeps = launched_by(b, "mfd_keep")?;
        let list = b.words(&boxes(1, [220, 90]))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let of: Vec<View> = (0..BOXES / RUN)
                .map(|run| View {
                    by: [31, 11].map(|step| -((frame * step) as i32)),
                    first: run * RUN,
                    count: RUN,
                    marks: if run == frame {
                        0
                    } else {
                        0xf ^ (1 << (frame % 4))
                    },
                })
                .collect();
            let views = views(b, &of)?;
            let steps: Vec<_> = (0..BOXES / RUN)
                .flat_map(|run| keeping(keeps, list, views, run))
                .collect();
            let work = vec![
                pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn by_turns(b: &mut Bench<'_>) {
    b.row("six-frames", |b| {
        let draws = Draws::new(b)?;
        let list = b.zeroed((BOX * BOXES) as usize)?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            let of: Vec<View> = (0..12)
                .map(|n| View {
                    by: [n * 3 % 7, n * 5 % 4].map(u32::cast_signed),
                    first: (frame * 12 + n) * 17 % (BOXES - RUN),
                    count: 1 + (frame + n) * 5 % RUN,
                    marks: 0b1011,
                })
                .collect();
            let views = views(b, &of)?;
            let mut steps = Vec::new();
            for (n, view) in (0u32..).zip(&of) {
                match n % 3 {
                    0 => steps.extend(running(draws.runs, list, views, n)),
                    1 => steps.extend(keeping(draws.kept, list, views, n)),
                    _ => steps.extend(plainly(draws.vertices, list, views, n, view.count)),
                }
            }
            let onto = match frame {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let work = vec![
                RenderWork::CopyBuffer {
                    from: b.words(&boxes(10 + frame, [56, 28]))?,
                    from_offset: 0,
                    into: list,
                    into_offset: 0,
                    length: u64::from(BOX * BOXES),
                },
                pass(vec![onto], None, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn behind_a_picture(b: &mut Bench<'_>) {
    const TILES: PixelFormat = PixelFormat::RGBA8Uint;
    b.row("six-frames", |b| {
        let keeps = launched_by(b, "mfd_keep_shown")?;
        let colors = [Some(ColorState::new(TILES))];
        let shows = b.pipeline(
            FIXTURE,
            &RenderPipelineSpec::new("mfd_box", "mfd_shown", &colors),
        )?;
        let list = b.words(&boxes(20, SCREEN))?;
        let tiles = SCREEN.map(|side| side / TILE);
        let picture = b.target(&TargetSpec::read(TILES, tiles))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..FRAMES {
            // Two boxes of whole tiles.
            let shown: Vec<u32> = (0..2)
                .flat_map(|n| {
                    let k = 2 * frame + n;
                    [k * 3 % 6, k % 3, 1 + k % 3, 1 + k * 2 % 3, 0, 1]
                })
                .collect();
            let shown = b.words(&shown)?;
            let mut words = vec![0, 0, tiles[0], tiles[1], 0, 2, 1, 1];
            words.resize(VIEW as usize / 4, 0);
            let over_tiles = b.words(&words)?;
            let of: Vec<View> = (0..BOXES / RUN)
                .map(|run| View {
                    by: [0; 2],
                    first: run * RUN,
                    count: RUN,
                    marks: 0xf,
                })
                .collect();
            let views = views(b, &of)?;
            let mut steps = vec![RenderStep::ObjectTexture {
                texture: picture,
                index: 0,
            }];
            steps.extend((0..BOXES / RUN).flat_map(|run| keeping(keeps, list, views, run)));
            let work = vec![
                pass(
                    vec![PassColor::cleared(picture, [0.0; 4])],
                    None,
                    plainly(shows, shown, over_tiles, 0, 2).into(),
                ),
                pass(vec![PassColor::cleared(screen, [0.0; 4])], None, steps),
                frames.copy(b, format!("frame-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

fn hundreds(b: &mut Bench<'_>) {
    const EACH: u32 = 300;
    b.row("three-passes", |b| {
        let draws = Draws::new(b)?;
        let list = b.words(&boxes(30, [60, 30]))?;
        let screen = b.target(&TargetSpec::read(FORMAT, SCREEN))?;
        let mut frames = Frames::default();
        for frame in 0..3 {
            let of: Vec<View> = (0..EACH)
                .map(|n| {
                    let k = frame * EACH + n;
                    View {
                        by: [k * 7 % 9, k * 11 % 6].map(|by| by as i32 - 3),
                        first: k * 13 % (BOXES - 5),
                        count: 1 + k % 4,
                        marks: 0xf,
                    }
                })
                .collect();
            let views = views(b, &of)?;
            // Runs of draws of one kind, whose lists stay bound.
            let mut steps = Vec::new();
            for n in 0..EACH {
                let all = match n / 25 % 2 {
                    0 => running(draws.runs, list, views, n).to_vec(),
                    _ => keeping(draws.kept, list, views, n).to_vec(),
                };
                match n % 25 {
                    0 => steps.extend(all),
                    // The view alone changes, for each stage that reads it.
                    _ => steps.extend(all.into_iter().filter(|step| match step {
                        RenderStep::Pipeline(_) => false,
                        RenderStep::ObjectBuffer { index, .. }
                        | RenderStep::MeshBuffer { index, .. } => *index == 1,
                        _ => true,
                    })),
                }
            }
            let onto = match frame {
                0 => PassColor::cleared(screen, [0.0; 4]),
                _ => PassColor::loaded(screen),
            };
            let work = vec![
                pass(vec![onto], None, steps),
                frames.copy(b, format!("pass-{frame}"), screen)?,
            ];
            frames.push(work);
        }
        frames.run_as_encoded(b)
    });
}

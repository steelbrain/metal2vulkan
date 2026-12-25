//! Pictures composited from surfaces: what a pass that draws a surface reads of it, where a pass, a
//! blit or a kernel writes the surface around it.
//!
//! - `surfaces-composited-in-part`: three frames, a command buffer each, over one surface that is kept
//!   from frame to frame. Each draws two windows' surfaces, one over the other, inside the scissor of
//!   what changed, and the rest of the picture stays.
//! - `surface-sampled-behind-its-writer`: one command buffer writes a surface, draws it, writes it
//!   again and draws it again, by passes, blits and kernels. Each draw reads the writes before it and
//!   none behind it: Metal tracks a surface's texture as any other
//!   (`MTLHazardTrackingModeTracked`).
//! - `surfaces-composited-behind-an-event`: one queue draws two surfaces by turns and another
//!   composites them, each command buffer behind the value of a shared event the last one of the other
//!   queue signals. Every command buffer is committed before the host waits for one, the composites
//!   last or first.
//!
//! A window's texels are opaque, or transparent and black, so a blend keeps one of its two operands and
//! no answer rests on how a GPU rounds. On the runtime's side a buffer stands for each surface
//! ([`PlaneTexels`]).
//!
//! # Why this family is safe
//!
//! Each command is a blit, a dispatch of a thread a texel or a rectangle, over surfaces of 32 by 16
//! texels. Every event value waited for is signalled by a command buffer of the same call, and none
//! waits for one behind it in its own queue.

use super::surface_targets::pattern;
use crate::case::{Abort, Handle};
use crate::render::{
    Blend, ColorState, Dispatch, OverBuffer, PassColor, Plane, PlaneTexels, Queued, ReadAt,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{BlendFactor, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("surfaces-composited-in-part", in_part),
        Scene::new("surface-sampled-behind-its-writer", behind_its_writer),
        Scene::new("surfaces-composited-behind-an-event", behind_an_event),
    ]
}

/// The fixture whose rectangle every draw is.
pub(super) const FIXTURE: &str = "tob_renders";
/// The format of every surface.
pub(super) const FORMAT: PixelFormat = PixelFormat::BGRA8Unorm;
/// The sides of every surface.
pub(super) const SIZE: [u32; 2] = [32, 16];
/// The bytes of a row of texels, and from one row of a surface to the next.
pub(super) const ROW: u32 = 4 * SIZE[0];
const PITCH: u32 = 256;
/// The bytes of the texels of a surface.
pub(super) const LENGTH: usize = (ROW * SIZE[1]) as usize;

/// The texels of a window's contents number `seed`: opaque, its corners transparent and black.
pub(super) fn window(seed: u32) -> Vec<u8> {
    let mut texels = pattern(ROW * SIZE[1], seed);
    for (at, texel) in texels.chunks_mut(4).enumerate() {
        let (x, y) = (at as u32 % SIZE[0], at as u32 / SIZE[0]);
        let from_side = x.min(SIZE[0] - 1 - x) + y.min(SIZE[1] - 1 - y);
        texel[3] = 0xff;
        if from_side < 6 {
            texel.fill(0);
        }
    }
    texels
}

/// A texture over a new surface.
pub(super) fn surface(b: &mut Bench<'_>, seed: u32) -> Result<Handle, Abort> {
    let bytes = b.buffer(&pattern(PITCH * SIZE[1], seed))?;
    let plane = PlaneTexels {
        size: SIZE,
        texel: 4,
    };
    let over = OverBuffer::new(bytes, 0, u64::from(PITCH), u64::from(ROW)).of_a_surface(plane);
    b.target(&TargetSpec::read(FORMAT, SIZE).written().over_buffer(over))
}

/// What a draw of a whole texture over a target of its size takes.
struct Draws {
    pipeline: Handle,
    corners: Handle,
}

impl Draws {
    /// `over`: the source over the destination; else the source alone.
    fn new(b: &mut Bench<'_>, over: bool) -> Result<Self, Abort> {
        let state = ColorState::new(FORMAT);
        let colors = [Some(match over {
            true => state.blended(Blend::added(
                BlendFactor::One,
                BlendFactor::OneMinusSourceAlpha,
            )),
            false => state,
        })];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
        Ok(Self {
            pipeline: b.pipeline(FIXTURE, &spec)?,
            corners: b.floats(&[-1.0, -1.0, 1.0, 1.0])?,
        })
    }

    /// The pass that draws each of `textures` inside its scissor, in their order.
    fn pass(&self, color: PassColor, textures: &[(Handle, ScissorBox)]) -> RenderWork {
        let mut steps = vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::vertex_buffer(self.corners, 0),
        ];
        for &(texture, box_) in textures {
            steps.extend([
                RenderStep::FragmentTexture { texture, index: 0 },
                RenderStep::Scissor(box_),
                draw(PrimitiveType::Triangle, 6),
            ]);
        }
        RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps))
    }
}

/// The copy of every texel of `texture` into `into`.
pub(super) fn read(texture: Handle, into: Handle) -> RenderWork {
    RenderWork::ReadTexture {
        texture,
        into,
        offset: 0,
        row_pitch: ROW,
        size: SIZE,
        plane: Plane::Whole,
        at: ReadAt::BASE,
    }
}

/// Emit the texels `buffer` holds.
pub(super) fn shows(b: &mut Bench<'_>, name: &str, buffer: Handle) -> Result<(), Abort> {
    let bytes = b.read(buffer, LENGTH)?;
    b.shows(name, bytes, Element::U8, ROW);
    Ok(())
}

/// The copy of `size` texels at `origin` of contents that `from` holds whole into `texture`.
pub(super) fn upload(
    from: Handle,
    origin: [u32; 2],
    size: [u32; 2],
    texture: Handle,
) -> RenderWork {
    RenderWork::WriteTextureAt {
        from,
        offset: u64::from(origin[1] * ROW + origin[0] * 4),
        row_pitch: ROW,
        size,
        texture,
        origin,
    }
}

pub(super) const WHOLE: ScissorBox = ScissorBox::new(0, 0, SIZE[0] as u64, SIZE[1] as u64);

fn in_part(b: &mut Bench<'_>) {
    b.row("three-frames", |b| {
        let screen = surface(b, 1)?;
        let (below, above) = (surface(b, 2)?, surface(b, 3)?);
        let contents = [
            b.buffer(&window(4))?,
            b.buffer(&window(5))?,
            b.buffer(&window(6))?,
        ];
        let draws = Draws::new(b, true)?;
        let frames = [b.zeroed(LENGTH)?, b.zeroed(LENGTH)?, b.zeroed(LENGTH)?];
        // Both windows whole, over a clear.
        let left = ScissorBox::new(0, 0, 20, 16);
        let right = ScissorBox::new(12, 0, 20, 16);
        let clear = PassColor::cleared(screen, [0.0, 0.0, 1.0, 1.0]);
        let first = vec![
            upload(contents[0], [0, 0], SIZE, below),
            upload(contents[1], [0, 0], SIZE, above),
            draws.pass(clear, &[(below, left), (above, right)]),
            read(screen, frames[0]),
        ];
        // A part of the window below changed, a part of which the window above covers.
        let dirty = ScissorBox::new(8, 3, 10, 6);
        let second = vec![
            upload(contents[2], [8, 3], [10, 6], below),
            draws.pass(
                PassColor::loaded(screen),
                &[(below, dirty), (above, ScissorBox::new(12, 3, 6, 6))],
            ),
            read(screen, frames[1]),
        ];
        // Two parts changed in one pass, one of them in the window above alone.
        let third = vec![
            upload(contents[2], [0, 12], [32, 4], above),
            draws.pass(
                PassColor::loaded(screen),
                &[
                    (above, ScissorBox::new(12, 12, 20, 4)),
                    (below, ScissorBox::new(1, 9, 5, 2)),
                ],
            ),
            read(screen, frames[2]),
        ];
        let queued = [first, second, third].map(|work| Queued { other: false, work });
        b.render_on_queues(&queued)?;
        for (at, frame) in frames.into_iter().enumerate() {
            shows(b, &format!("frame-{at}"), frame)?;
        }
        Ok::<(), Abort>(())
    });
}

/// What writes a surface.
#[derive(Clone, Copy)]
enum Writer {
    Pass,
    Blit,
    Kernel,
}

fn behind_its_writer(b: &mut Bench<'_>) {
    for (name, writer) in [
        ("a-pass", Writer::Pass),
        ("a-blit", Writer::Blit),
        ("a-kernel", Writer::Kernel),
    ] {
        b.row(name, |b| {
            let (screen, source) = (surface(b, 1)?, surface(b, 2)?);
            let draws = Draws::new(b, false)?;
            let mut writes = Vec::new();
            for seed in [4, 5, 6] {
                writes.push(match writer {
                    Writer::Pass => {
                        let picture = picture(b, seed)?;
                        draws.pass(PassColor::cleared(source, [0.0; 4]), &[(picture, WHOLE)])
                    }
                    Writer::Blit => upload(b.buffer(&window(seed))?, [0, 0], SIZE, source),
                    Writer::Kernel => {
                        let bgra = window(seed);
                        let values: Vec<f32> = (bgra.chunks(4))
                            .flat_map(|t| [t[2], t[1], t[0], t[3]])
                            .map(|code| f32::from(code) / 255.0)
                            .collect();
                        RenderWork::Dispatch(Dispatch {
                            pipeline: b.kernel("hsw_storage_writes", "hsw_write")?,
                            buffers: vec![(b.floats(&values)?, 0), (b.words(&[SIZE[0]])?, 0)],
                            textures: vec![source],
                            grid: [SIZE[0], SIZE[1], 1],
                            threads: [4, 2, 1],
                        })
                    }
                });
            }
            let mut writes = writes.into_iter();
            let mut work = Vec::new();
            work.extend(writes.next());
            let clear = PassColor::cleared(screen, [0.0, 1.0, 0.0, 1.0]);
            work.push(draws.pass(clear, &[(source, ScissorBox::new(1, 1, 18, 9))]));
            work.extend(writes.next());
            let load = PassColor::loaded(screen);
            work.push(draws.pass(load, &[(source, ScissorBox::new(10, 6, 20, 8))]));
            work.extend(writes.next());
            b.render(&work)?;
            b.shows_texels("screen", screen, SIZE, Element::U8, 4)?;
            b.shows_texels("source", source, SIZE, Element::U8, 4)
        });
    }
}

/// A private texture of contents number `seed`.
pub(super) fn picture(b: &mut Bench<'_>, seed: u32) -> Result<Handle, Abort> {
    let texture = b.target(&TargetSpec::read(FORMAT, SIZE))?;
    let contents = b.buffer(&window(seed))?;
    b.render(&[upload(contents, [0, 0], SIZE, texture)])?;
    Ok(texture)
}

/// The frames of [`behind_an_event`].
const FRAMES: usize = 4;

fn behind_an_event(b: &mut Bench<'_>) {
    for (name, composites_first) in [
        ("composites-committed-last", false),
        ("composites-committed-first", true),
    ] {
        b.row(name, |b| {
            let screen = surface(b, 1)?;
            let sources = [surface(b, 2)?, surface(b, 3)?];
            let draws = Draws::new(b, false)?;
            let mut writers = Vec::new();
            let mut composites = Vec::new();
            let mut frames = Vec::new();
            for frame in 0..FRAMES {
                // Values 2f + 1 and 2f + 2: frame f is drawn, and it is composited.
                let value = 2 * frame as u64;
                let source = sources[frame % 2];
                let picture = picture(b, 4 + frame as u32)?;
                let mut work = Vec::new();
                if frame > 0 {
                    work.push(RenderWork::WaitForEvent(value));
                }
                let color = PassColor::cleared(source, [0.0; 4]);
                work.push(draws.pass(color, &[(picture, WHOLE)]));
                work.push(RenderWork::SignalEvent(value + 1));
                writers.push(Queued { other: false, work });
                let into = b.zeroed(LENGTH)?;
                let color = match frame {
                    0 => PassColor::cleared(screen, [0.0, 1.0, 0.0, 1.0]),
                    _ => PassColor::loaded(screen),
                };
                let box_ = ScissorBox::new(7 * frame as u64, 3 * frame as u64, 9, 6);
                let work = vec![
                    RenderWork::WaitForEvent(value + 1),
                    draws.pass(color, &[(source, box_)]),
                    read(screen, into),
                    RenderWork::SignalEvent(value + 2),
                ];
                composites.push(Queued { other: true, work });
                frames.push(into);
            }
            let queued = match composites_first {
                true => [composites, writers].concat(),
                false => [writers, composites].concat(),
            };
            b.render_on_queues(&queued)?;
            for (at, frame) in frames.into_iter().enumerate() {
                shows(b, &format!("frame-{at}"), frame)?;
            }
            for (name, source) in ["even", "odd"].into_iter().zip(sources) {
                b.shows_texels(&format!("{name}-source"), source, SIZE, Element::U8, 4)?;
            }
            Ok::<(), Abort>(())
        });
    }
}

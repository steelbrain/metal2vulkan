//! What a draw reads of a managed vertex or index buffer that an earlier draw read and that was
//! written since: by the host, which names the range with `didModifyRange:`, or by the GPU, whose
//! writes a later command reads with no `synchronizeResource:`, a call that is for the host's reads.
//!
//! A managed buffer has one copy on a device whose memory the host shares and two on one with memory
//! of its own; what a draw reads is the same on both. Each row draws a triangle, writes the buffer
//! and draws again into a second target, so each of the two targets shows one state of the buffer.
//!
//! - the host's write: between the two draws' command buffers; between the second draw's encoding and
//!   its command buffer's commit; of a part of the buffer; and of a part after the GPU wrote another;
//! - the GPU's: a blit copy, `fillBuffer:range:value:` and a compute function, each in the draws' own
//!   command buffer, in the first's, and in one between them.
//!
//! # Why this family is safe
//!
//! Each command is a triangle over 16 by 8 pixels, or a blit or a dispatch of at most 24 bytes, inside
//! its buffers. No command buffer is in flight while the host writes.

use crate::case::{Abort, Handle};
use crate::render::{
    ColorState, Dispatch, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{IndexType, PixelFormat, PrimitiveType};

/// The family's one case.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("managed-buffers-drawn-and-written", drawn)]
}

/// The sides of each target.
const SIZE: [u32; 2] = [16, 8];

/// A triangle over the lower right half of a square of the left 8 pixels, and one over the upper
/// left half of the right 8.
const LEFT: [f32; 6] = [7.25, 7.25, 7.25, 0.25, 0.25, 7.25];
const RIGHT: [f32; 6] = [8.25, 0.25, 15.25, 0.25, 8.25, 7.25];

/// What a row's managed buffer is to its draws.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// The triangle's three positions, [`LEFT`]'s and then [`RIGHT`]'s.
    Vertices,
    /// Its three 32-bit indices into both triangles' positions: a blit's offsets and lengths are
    /// multiples of four bytes on macOS.
    Indices,
}

impl Role {
    /// The bytes that draw the left triangle and those that draw the right.
    fn states(self) -> [Vec<u8>; 2] {
        match self {
            Self::Vertices => [LEFT, RIGHT].map(bytes),
            Self::Indices => [[0u32, 1, 2], [3, 4, 5]]
                .map(|at| at.into_iter().flat_map(u32::to_le_bytes).collect()),
        }
    }

    /// The length of one vertex or one index.
    const fn stride(self) -> u64 {
        match self {
            Self::Vertices => 8,
            Self::Indices => 4,
        }
    }
}

fn bytes(floats: [f32; 6]) -> Vec<u8> {
    floats.into_iter().flat_map(f32::to_le_bytes).collect()
}

/// A row's objects.
struct Drawing {
    role: Role,
    pipeline: Handle,
    frame: Handle,
    /// Both triangles' positions, which the indexed draws read.
    positions: Handle,
    managed: Handle,
    targets: [Handle; 2],
}

impl Drawing {
    /// The objects of `role`, the managed buffer holding `held`.
    fn made(b: &mut Bench<'_>, role: Role, held: &[u8]) -> Result<Self, Abort> {
        let colors = [Some(ColorState::new(PixelFormat::R8Unorm))];
        let spec = RenderPipelineSpec::of(
            crate::render::StageFunction::named("pi_place"),
            Some(crate::render::StageFunction::of(
                b.library("psc_sample_coverage")?,
                "psc_white",
            )),
            &colors,
        );
        let pipeline = b.pipeline("primitive_ids", &spec)?;
        let target = TargetSpec::plain(PixelFormat::R8Unorm, SIZE);
        Ok(Self {
            role,
            pipeline,
            frame: b.floats(&[SIZE[0] as f32, SIZE[1] as f32, 0.0, 0.0])?,
            positions: b.floats(&[LEFT, RIGHT].concat())?,
            managed: b.managed(held)?,
            targets: [b.target(&target)?, b.target(&target)?],
        })
    }

    /// The draw into target `at`.
    fn draw(&self, at: usize) -> RenderWork {
        let (vertices, draw) = match self.role {
            Role::Vertices => (self.managed, draw(PrimitiveType::Triangle, 3)),
            Role::Indices => (
                self.positions,
                RenderStep::DrawIndexedPlain {
                    primitive: PrimitiveType::Triangle,
                    count: 3,
                    index_type: IndexType::UInt32,
                    indices: self.managed,
                    offset: 0,
                },
            ),
        };
        let clear = PassColor::cleared(self.targets[at], [0.0; 4]);
        RenderWork::Pass(RenderPass::clearing(vec![clear]).drawing(vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::vertex_buffer(vertices, 0),
            RenderStep::vertex_buffer(self.frame, 1),
            draw,
        ]))
    }

    /// The host's write of `bytes` from `offset`.
    fn modified(&self, offset: u64, bytes: &[u8]) -> RenderWork {
        RenderWork::ModifyBuffer {
            buffer: self.managed,
            offset,
            bytes: bytes.to_vec(),
        }
    }

    fn shows(&self, b: &mut Bench<'_>) -> Result<(), Abort> {
        for (name, target) in ["first", "second"].into_iter().zip(self.targets) {
            b.shows_texels(name, target, SIZE, Element::U8, 1)?;
        }
        Ok(())
    }
}

/// One GPU write of the managed buffer.
#[derive(Clone, Copy)]
enum Written {
    Copy,
    Fill,
    Compute,
}

impl Written {
    /// The write that leaves `drawing`'s buffer drawing another triangle.
    fn work(self, b: &mut Bench<'_>, drawing: &Drawing) -> Result<RenderWork, Abort> {
        let [_, right] = drawing.role.states();
        Ok(match self {
            Self::Copy => RenderWork::CopyBuffer {
                from: b.buffer(&right)?,
                from_offset: 0,
                into: drawing.managed,
                into_offset: 0,
                length: right.len() as u64,
            },
            // The first position becomes the target's corner; the first index, 3 before, 0.
            Self::Fill => RenderWork::FillBuffer {
                buffer: drawing.managed,
                offset: 0,
                length: drawing.role.stride(),
                value: 0,
            },
            // `scale_and_offset` stores each float it reads, times the scale, plus its place.
            Self::Compute => {
                let mut input = RIGHT;
                for (at, value) in (0u8..).zip(&mut input) {
                    *value -= f32::from(at);
                }
                RenderWork::Dispatch(Dispatch {
                    pipeline: b.kernel("examples/runtime_examples", "scale_and_offset")?,
                    buffers: vec![
                        (b.floats(&input)?, 0),
                        (drawing.managed, 0),
                        (b.floats(&[1.0])?, 0),
                    ],
                    textures: Vec::new(),
                    grid: [6, 1, 1],
                    threads: [6, 1, 1],
                })
            }
        })
    }

    /// The bytes the first draw reads.
    fn before(self, role: Role) -> Vec<u8> {
        let [left, _] = role.states();
        match (self, role) {
            (Self::Fill, Role::Indices) => [vec![3, 0, 0, 0], left[4..].to_vec()].concat(),
            _ => left,
        }
    }
}

fn drawn(b: &mut Bench<'_>) {
    for (name, role) in [("vertices", Role::Vertices), ("indices", Role::Indices)] {
        let [left, right] = role.states();
        let part = role.stride() as usize..2 * role.stride() as usize;
        b.row(&format!("{name}-written-between-command-buffers"), |b| {
            let drawing = Drawing::made(b, role, &left)?;
            b.render(&[drawing.draw(0)])?;
            b.render(&[drawing.modified(0, &right), drawing.draw(1)])?;
            drawing.shows(b)
        });
        b.row(&format!("{name}-written-before-the-commit"), |b| {
            let drawing = Drawing::made(b, role, &left)?;
            b.render(&[drawing.draw(0)])?;
            b.render(&[drawing.draw(1), drawing.modified(0, &right)])?;
            drawing.shows(b)
        });
        b.row(&format!("{name}-written-in-part"), |b| {
            let drawing = Drawing::made(b, role, &left)?;
            b.render(&[drawing.draw(0)])?;
            let modified = drawing.modified(role.stride(), &right[part.clone()]);
            b.render(&[modified, drawing.draw(1)])?;
            drawing.shows(b)
        });
        b.row(&format!("{name}-written-in-part-after-a-copy"), |b| {
            let drawing = Drawing::made(b, role, &left)?;
            let copy = Written::Copy.work(b, &drawing)?;
            b.render(&[drawing.draw(0), copy])?;
            let modified = drawing.modified(role.stride(), &left[part.clone()]);
            b.render(&[modified, drawing.draw(1)])?;
            drawing.shows(b)
        });
        let writes = match role {
            Role::Vertices => &[
                ("copied", Written::Copy),
                ("filled", Written::Fill),
                ("computed", Written::Compute),
            ][..],
            Role::Indices => &[("copied", Written::Copy), ("filled", Written::Fill)],
        };
        for &(how, write) in writes {
            for (when, between) in [
                ("between-draws", &[0, 0, 0][..]),
                ("with-the-first-draw", &[0, 0, 1]),
                ("in-a-command-buffer-between", &[0, 1, 2]),
            ] {
                b.row(&format!("{name}-{how}-{when}"), |b| {
                    let drawing = Drawing::made(b, role, &write.before(role))?;
                    let work = [drawing.draw(0), write.work(b, &drawing)?, drawing.draw(1)];
                    for at in 0..3 {
                        let held: Vec<RenderWork> = (between.iter().zip(&work))
                            .filter(|&(&of, _)| of == at)
                            .map(|(_, piece)| piece.clone())
                            .collect();
                        if !held.is_empty() {
                            b.render(&held)?;
                        }
                    }
                    drawing.shows(b)
                });
            }
        }
    }
}

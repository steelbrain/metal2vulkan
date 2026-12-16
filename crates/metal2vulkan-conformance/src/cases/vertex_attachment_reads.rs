//! A vertex function that reads the texture its own render pass renders at colour 0, at the level
//! and slice the pass renders, and hands what it read to the fragment stage, which writes it to
//! colour 1: what the read answers beside the pass's earlier draws, a memory barrier and a clear.
//!
//! | case | what it asks |
//! |---|---|
//! | `vertex-attachment-reads-load-read` | a loaded target, a draw that writes one probed texel, then a draw whose vertex function reads three texels of the target |
//! | `vertex-attachment-reads-load-sample` | the same read through a nearest pixel-coordinate sampler at level 0 |
//! | `vertex-attachment-reads-load-barrier-read` | the write, a barrier over the render targets after the fragment stage and before the vertex stage, then the read |
//! | `vertex-attachment-reads-load-second-barrier-read` | the write, the read, a write of a second probed texel, the barrier, then a second read |
//! | `vertex-attachment-reads-load-second-read` | the same with no barrier |
//! | `vertex-attachment-reads-clear-read` | a target its pass clears, the write, then the read |
//! | `vertex-attachment-reads-load-both-read` | the write, then one draw whose vertex function and fragment function both read the same texels |
//! | `vertex-attachment-reads-load-read-mask-none` | the first row with the reading pipeline's colour 0 write mask none |
//! | `vertex-attachment-reads-load-other-level` | a target of two levels whose pass renders level 0, the write, then reads of level 0 and of level 1 |
//! | `vertex-attachment-reads-load-both-read-rgba8-managed-indexed` | the both row with an `RGBA8Unorm` target of managed storage and shader-read, shader-write, render-target and pixel-format-view usage (`0x17`), read by the vertex function through texture slot 4 and by the fragment function through slot 0, in a draw of 16-bit indices, `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:` |
//!
//! Every texture is 32x32 `BGRA8Unorm` but the managed row's target, which is `RGBA8Unorm`. The
//! target (colour 0) has render-target and shader-read usage, and shader-write and pixel-format-view
//! usage too in the managed row, and holds `PRE` before the read's pass, from a pass of its own
//! that clears it; the other-level row's level 1 holds `L1`. Colour 1, and colour 2 in the two both
//! rows, are cleared to `OUT0` by the read's pass. The functions are the owned fixture `var_reads`,
//! and in the managed row `var_slot_reads`, the same functions with the vertex function's read at
//! texture slot 4. Each reading draw draws three instances, the managed row's from the indices 0
//! to 5; instance `k` draws a 4x4 rectangle of colour 1 and each of its vertices
//! reads the target at probe `k`'s texel and level (`Probe`), which the fragment function writes
//! there, flat. Probe 0 lies at a texel no draw writes, probe 1 inside the first write's
//! rectangle (`W1`) and probe 2 inside the second write's (`W2`, the two-read rows), or at
//! level 1 in the other-level row. No reading rectangle covers a probed texel or a written one.
//! Except in the mask-none row, the reading draw writes `RD` into the target over its own
//! rectangles, so the draw renders the texture its vertex function reads.
//!
//! **What Metal answers, and what this suite holds us to.** The recordings are Metal's answer;
//! every site compares exactly but where an allowance below names it. Apple documents a read that
//! races a write of the same pass as unordered: its "Resource synchronization" page says that
//! without synchronization "a load operation from one command can run before, during, or after a
//! store operation", and its "Synchronizing stages within a pass" page that "Metal doesn't support
//! intrapass barriers that wait for the tile or fragment stages on devices that have a
//! tile-based deferred rendering (TBDR) architecture, such as Apple silicon GPUs". So a probe that
//! no write of the pass reaches (probe 0 of a loaded pass, the level-1 probe) compares exactly,
//! and a probe a write of the pass reaches may also read what the runtime orders there:
//!
//! - the first write's texel at the pass's first reading draw, and the clear at a probe no draw
//!   writes in the clearing row, which the runtime orders ahead of that draw (`docs/API.md`'s
//!   accepted difference [`DRAWN_WITHOUT_BARRIER`], or [`MAC2_BARRIER`] where the barrier stands
//!   between the write and the read);
//! - the second write's texel at the second read after the barrier, which the runtime orders as a
//!   Mac2 GPU's barrier does ([`MAC2_BARRIER`]);
//! - the second write's texel at the second read with no barrier, which no side orders
//!   ([`DRAWN_WITHOUT_BARRIER`]).
//!
//! The target's own texels after the pass are attachment writes alone, which Metal orders in
//! primitive order, and compare exactly. Whether each reading rectangle holds one value throughout,
//! and colour 1 is untouched outside them, is a site of its own (`seen-uniform`).

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    AttachmentPlace, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, ScissorBox, TargetShape, TargetSpec,
};
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use metal2vulkan::metal::{
    BarrierScope, ColorWriteMask, IndexType, PixelFormat, PrimitiveType, RenderStages,
};

use super::pass_start_reads::{
    color_bytes, corners, texel, texel_rows, DRAWN_WITHOUT_BARRIER, MAC2_BARRIER,
};

/// The owned fixture of the reads and the writes.
const FIXTURE: &str = "var_reads";

/// `var_rect` and `var_solid`: the draws that write the target.
const RECT: &str = "var_rect";
const SOLID: &str = "var_solid";

/// `var_probe_read` and `var_probe_sample`: the vertex functions that read the target.
const PROBE_READ: &str = "var_probe_read";
const PROBE_SAMPLE: &str = "var_probe_sample";

/// `var_seen` and `var_seen_both`: the fragment functions of the reading draws.
const SEEN: &str = "var_seen";
const SEEN_BOTH: &str = "var_seen_both";

/// The managed row's owned fixture: `var_reads`' rectangle, solid colour, vertex read and both
/// reads, the vertex function reading its texture at slot [`SLOT_VERTEX_TEXTURE`].
const SLOT_FIXTURE: &str = "var_slot_reads";
const SLOT_RECT: &str = "vsr_rect";
const SLOT_SOLID: &str = "vsr_solid";
const SLOT_PROBE_READ: &str = "vsr_probe_read";
const SLOT_SEEN_BOTH: &str = "vsr_seen_both";

/// The vertex texture slot the managed row's vertex function reads the target through; its
/// fragment function reads it through slot 0.
const SLOT_VERTEX_TEXTURE: u32 = 4;

/// The format of every texture but the managed row's target.
const FORMAT: PixelFormat = PixelFormat::BGRA8Unorm;

/// The managed row's target's format.
const MANAGED_FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// The managed row's indices, 16 bits each: the six vertices of one rectangle, as `vsr_corner`
/// takes a vertex id.
const INDICES: [u16; 6] = [0, 1, 2, 3, 4, 5];

/// Bytes one texel of [`FORMAT`] takes.
const TEXEL: usize = 4;

/// The side of every texture's level 0.
const SIDE: u32 = 32;

/// The runs record mode takes each row over.
const RUNS: u32 = 3;

/// What the target holds before the read's pass, and its level 1 in the other-level row.
const PRE: [f64; 4] = [0.2, 0.4, 0.6, 1.0];
const L1: [f64; 4] = [60.0 / 255.0, 180.0 / 255.0, 140.0 / 255.0, 1.0];

/// The clearing row's clear of the target.
const CLR: [f64; 4] = [200.0 / 255.0, 40.0 / 255.0, 120.0 / 255.0, 160.0 / 255.0];

/// What the first and the second write draw.
const W1: [f64; 4] = [30.0 / 255.0, 230.0 / 255.0, 90.0 / 255.0, 1.0];
const W2: [f64; 4] = [250.0 / 255.0, 120.0 / 255.0, 20.0 / 255.0, 1.0];

/// What a reading draw renders into the target over its own rectangles.
const RD: [f64; 4] = [10.0 / 255.0, 70.0 / 255.0, 250.0 / 255.0, 1.0];

/// The clear of colours 1 and 2.
const OUT0: [f64; 4] = [0.0; 4];

/// The first and the second write's rectangles.
const WRITE_1: ScissorBox = ScissorBox::new(8, 0, 4, 4);
const WRITE_2: ScissorBox = ScissorBox::new(16, 0, 4, 4);

/// The whole of level 0.
const FULL: ScissorBox = ScissorBox::new(0, 0, SIDE as u64, SIDE as u64);

/// The texel and level of the target a probe reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Probe {
    texel: [u32; 2],
    level: u32,
}

/// A texel no draw writes, one inside [`WRITE_1`], one inside [`WRITE_2`], and the other-level
/// row's texel of level 1.
const P0: Probe = Probe {
    texel: [2, 2],
    level: 0,
};
const P1: Probe = Probe {
    texel: [10, 2],
    level: 0,
};
const P2: Probe = Probe {
    texel: [18, 2],
    level: 0,
};
const P_LEVEL_1: Probe = Probe {
    texel: [2, 2],
    level: 1,
};

/// Bytes one probe takes in the fixture's `constant VarProbe *` binding: the rectangle's two
/// clip-space corners (`float4`), the texel (`uint2`), the level and a pad (`uint` each).
const PROBE_BYTES: usize = 32;

/// The rectangle read `read`'s instance `k` draws: 4x4, below the writes and apart from each other.
const fn rect(read: usize, k: usize) -> ScissorBox {
    ScissorBox::new(4 + 8 * k as u64, 16 + 8 * read as u64, 4, 4)
}

/// The colour attachments' states: the target written, and a colour that draw does not write.
const WRITTEN: ColorState = ColorState::new(FORMAT);
const UNWRITTEN: ColorState = ColorState::new(FORMAT).masked(ColorWriteMask::NONE);

/// The writes' pipelines, of two colours and of three: the target alone written.
const WRITER_2: [Option<ColorState>; 2] = [Some(WRITTEN), Some(UNWRITTEN)];
const WRITER_3: [Option<ColorState>; 3] = [Some(WRITTEN), Some(UNWRITTEN), Some(UNWRITTEN)];

/// The reads' pipelines: every colour written, or the target unwritten (the mask-none row).
const READER_2: [Option<ColorState>; 2] = [Some(WRITTEN), Some(WRITTEN)];
const READER_2_MASKED: [Option<ColorState>; 2] = [Some(UNWRITTEN), Some(WRITTEN)];
const READER_3: [Option<ColorState>; 3] = [Some(WRITTEN), Some(WRITTEN), Some(WRITTEN)];

/// The managed row's pipelines: its `RGBA8Unorm` target at colour 0.
const MANAGED_WRITTEN: ColorState = ColorState::new(MANAGED_FORMAT);
const MANAGED_WRITER_3: [Option<ColorState>; 3] =
    [Some(MANAGED_WRITTEN), Some(UNWRITTEN), Some(UNWRITTEN)];
const MANAGED_READER_3: [Option<ColorState>; 3] =
    [Some(MANAGED_WRITTEN), Some(WRITTEN), Some(WRITTEN)];

/// The draw of a write: two triangles of six vertices, one instance.
const RECT_DRAW: RenderStep = RenderStep::Draw {
    primitive: PrimitiveType::Triangle,
    first: 0,
    count: 6,
    instances: 1,
};

/// The draw of a read: one rectangle an instance, three instances.
const PROBE_DRAW: RenderStep = RenderStep::Draw {
    primitive: PrimitiveType::Triangle,
    first: 0,
    count: 6,
    instances: 3,
};

/// The managed row's draw of a read: [`PROBE_DRAW`] of [`INDICES`], from `indices`.
const fn indexed_probe_draw(indices: Handle) -> RenderStep {
    RenderStep::DrawIndexedInstanced {
        primitive: PrimitiveType::Triangle,
        count: INDICES.len() as u32,
        index_type: IndexType::UInt16,
        indices,
        offset: 0,
        instances: 3,
    }
}

/// [`INDICES`]' bytes, as the index buffer holds them.
fn index_bytes() -> Vec<u8> {
    INDICES.iter().flat_map(|i| i.to_le_bytes()).collect()
}

/// The barrier between a write and a read: over the render targets, after the fragment stage,
/// before the vertex stage.
const BARRIER: RenderStep = RenderStep::BarrierScope {
    scope: BarrierScope::RENDER_TARGETS,
    after: RenderStages::FRAGMENT,
    before: RenderStages::VERTEX,
};

/// A row of the family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    LoadRead,
    LoadSample,
    LoadBarrierRead,
    LoadSecondBarrierRead,
    LoadSecondRead,
    ClearRead,
    LoadBothRead,
    LoadReadMaskNone,
    LoadOtherLevel,
    LoadBothReadManagedIndexed,
}

/// A row: its case's name and its shape.
struct Row {
    case: &'static str,
    shape: Shape,
}

/// Every row.
const ROWS: [Row; 10] = [
    Row {
        case: "vertex-attachment-reads-load-read",
        shape: Shape::LoadRead,
    },
    Row {
        case: "vertex-attachment-reads-load-sample",
        shape: Shape::LoadSample,
    },
    Row {
        case: "vertex-attachment-reads-load-barrier-read",
        shape: Shape::LoadBarrierRead,
    },
    Row {
        case: "vertex-attachment-reads-load-second-barrier-read",
        shape: Shape::LoadSecondBarrierRead,
    },
    Row {
        case: "vertex-attachment-reads-load-second-read",
        shape: Shape::LoadSecondRead,
    },
    Row {
        case: "vertex-attachment-reads-clear-read",
        shape: Shape::ClearRead,
    },
    Row {
        case: "vertex-attachment-reads-load-both-read",
        shape: Shape::LoadBothRead,
    },
    Row {
        case: "vertex-attachment-reads-load-read-mask-none",
        shape: Shape::LoadReadMaskNone,
    },
    Row {
        case: "vertex-attachment-reads-load-other-level",
        shape: Shape::LoadOtherLevel,
    },
    Row {
        case: "vertex-attachment-reads-load-both-read-rgba8-managed-indexed",
        shape: Shape::LoadBothReadManagedIndexed,
    },
];

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    ROWS.iter()
        .map(|row| Box::new(VertexAttachmentRead { row }) as _)
        .collect()
}

/// A case: one row.
pub struct VertexAttachmentRead {
    row: &'static Row,
}

/// The handles a row's work names.
struct Handles {
    writer: Handle,
    reader: Handle,
    /// The target, colour 1 and, in the both rows, colour 2, each with the buffer it is read into.
    textures: Vec<(Handle, Handle)>,
    /// The managed row's index buffer.
    indices: Option<Handle>,
}

impl Handles {
    /// Placeholders: the work's shape with no side's handles, for the input fingerprint.
    fn placeholders(row: &Row) -> Self {
        Self {
            writer: Handle(0),
            reader: Handle(0),
            textures: vec![(Handle(0), Handle(0)); row.colors()],
            indices: row.indexed().then_some(Handle(0)),
        }
    }
}

/// The site of what read `read` saw at probe `k`, under `seen` (or `own`, the both row's fragment
/// reads).
fn probe_site(read: usize, k: usize) -> String {
    format!("r{}-p{k}", read + 1)
}

/// A texel's bytes as a probe's site holds them.
fn texel_value(rgba: [f64; 4]) -> Value {
    Value::Bytes(texel(rgba).to_vec())
}

impl Row {
    /// Whether the fragment function reads the target too, into colour 2.
    fn both(&self) -> bool {
        matches!(
            self.shape,
            Shape::LoadBothRead | Shape::LoadBothReadManagedIndexed
        )
    }

    /// Whether the row is the managed row: its own target, its own fixture, its vertex read at
    /// [`SLOT_VERTEX_TEXTURE`] and its reading draw of [`INDICES`].
    fn indexed(&self) -> bool {
        self.shape == Shape::LoadBothReadManagedIndexed
    }

    /// The row's owned fixture.
    fn fixture(&self) -> &'static str {
        match self.indexed() {
            true => SLOT_FIXTURE,
            false => FIXTURE,
        }
    }

    /// The fixture's functions the row's shaders name, joined.
    fn entries(&self) -> String {
        match self.indexed() {
            true => [SLOT_RECT, SLOT_SOLID, SLOT_PROBE_READ, SLOT_SEEN_BOTH].join("+"),
            false => [RECT, SOLID, PROBE_READ, PROBE_SAMPLE, SEEN, SEEN_BOTH].join("+"),
        }
    }

    /// The target's format.
    fn format(&self) -> PixelFormat {
        match self.indexed() {
            true => MANAGED_FORMAT,
            false => FORMAT,
        }
    }

    /// The bytes of the target's texel of `rgba`, in its format's channel order.
    fn target_texel(&self, rgba: [f64; 4]) -> [u8; TEXEL] {
        let [b, g, r, a] = texel(rgba);
        match self.format() {
            PixelFormat::RGBA8Unorm => [r, g, b, a],
            _ => [b, g, r, a],
        }
    }

    /// The vertex texture slot the reading draw binds the target at.
    fn vertex_slot(&self) -> u32 {
        match self.indexed() {
            true => SLOT_VERTEX_TEXTURE,
            false => 0,
        }
    }

    /// How many colour attachments the read's pass has: the target and colour 1, and colour 2
    /// where the fragment function reads too.
    fn colors(&self) -> usize {
        match self.both() {
            true => 3,
            false => 2,
        }
    }

    /// The writes' pipeline.
    fn writer(&self) -> RenderPipelineSpec<'static> {
        if self.indexed() {
            return RenderPipelineSpec::new(SLOT_RECT, SLOT_SOLID, &MANAGED_WRITER_3);
        }
        match self.colors() {
            3 => RenderPipelineSpec::new(RECT, SOLID, &WRITER_3),
            _ => RenderPipelineSpec::new(RECT, SOLID, &WRITER_2),
        }
    }

    /// The reads' pipeline.
    fn reader(&self) -> RenderPipelineSpec<'static> {
        match self.shape {
            Shape::LoadSample => RenderPipelineSpec::new(PROBE_SAMPLE, SEEN, &READER_2),
            Shape::LoadBothRead => RenderPipelineSpec::new(PROBE_READ, SEEN_BOTH, &READER_3),
            Shape::LoadReadMaskNone => RenderPipelineSpec::new(PROBE_READ, SEEN, &READER_2_MASKED),
            Shape::LoadBothReadManagedIndexed => {
                RenderPipelineSpec::new(SLOT_PROBE_READ, SLOT_SEEN_BOTH, &MANAGED_READER_3)
            }
            _ => RenderPipelineSpec::new(PROBE_READ, SEEN, &READER_2),
        }
    }

    /// The target's levels.
    fn levels(&self) -> u32 {
        match self.shape {
            Shape::LoadOtherLevel => 2,
            _ => 1,
        }
    }

    /// Whether the read's pass clears the target rather than loading it.
    fn cleared(&self) -> bool {
        self.shape == Shape::ClearRead
    }

    /// Whether the row writes [`WRITE_2`] and reads a second time, and whether the barrier stands
    /// before that second read.
    fn second(&self) -> Option<bool> {
        match self.shape {
            Shape::LoadSecondBarrierRead => Some(true),
            Shape::LoadSecondRead => Some(false),
            _ => None,
        }
    }

    /// How many reading draws the row encodes.
    fn reads(&self) -> usize {
        1 + usize::from(self.second().is_some())
    }

    /// The probes every reading draw of the row reads.
    fn probes(&self) -> [Probe; 3] {
        match self.shape {
            Shape::LoadOtherLevel => [P0, P1, P_LEVEL_1],
            _ => [P0, P1, P2],
        }
    }

    /// The bytes of read `read`'s probe binding.
    fn probe_bytes(&self, read: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(3 * PROBE_BYTES);
        for (k, probe) in self.probes().iter().enumerate() {
            bytes.extend(corners([SIDE; 2], rect(read, k)));
            bytes.extend(probe.texel[0].to_le_bytes());
            bytes.extend(probe.texel[1].to_le_bytes());
            bytes.extend(probe.level.to_le_bytes());
            bytes.extend(0u32.to_le_bytes());
        }
        bytes
    }

    /// The target's spec: shader-read, of [`Row::levels`]; in the managed row, of managed
    /// storage and shader-write and pixel-format-view usage too.
    fn target(&self) -> TargetSpec {
        if self.indexed() {
            return (TargetSpec::read(MANAGED_FORMAT, [SIDE; 2]))
                .written()
                .viewed()
                .managed();
        }
        let spec = TargetSpec::read(FORMAT, [SIDE; 2]);
        match self.levels() {
            1 => spec,
            levels => spec.shaped(TargetShape::chain(levels)),
        }
    }

    /// The row's work: the passes that fill the target, the read's pass, then a read of each colour
    /// into its buffer.
    fn work(&self, h: &Handles) -> Vec<RenderWork> {
        let target = h.textures[0].0;
        let mut work = vec![RenderWork::Pass(RenderPass::clearing(vec![
            PassColor::cleared(target, PRE),
        ]))];
        if self.levels() > 1 {
            work.push(RenderWork::Pass(RenderPass::clearing(vec![
                PassColor::cleared(target, L1).placed(AttachmentPlace::level(1)),
            ])));
        }
        let write = |color: [f64; 4], area: ScissorBox| {
            vec![
                RenderStep::Pipeline(h.writer),
                RenderStep::VertexBytes {
                    bytes: corners([SIDE; 2], area),
                    index: 0,
                },
                RenderStep::FragmentBytes {
                    bytes: color_bytes(color),
                    index: 0,
                },
                RenderStep::Scissor(area),
                RECT_DRAW,
            ]
        };
        // The target is bound to the vertex function's texture 0 at the first read alone: the
        // encoder keeps it through the second write's pipeline, so a second set would be one of
        // the same texture, which Metal's validation names redundant.
        let read = |at: usize| {
            let mut steps = vec![
                RenderStep::Pipeline(h.reader),
                RenderStep::VertexBytes {
                    bytes: self.probe_bytes(at),
                    index: 0,
                },
            ];
            if at == 0 {
                steps.push(RenderStep::VertexTexture {
                    texture: target,
                    index: self.vertex_slot(),
                });
            }
            steps.push(RenderStep::FragmentBytes {
                bytes: color_bytes(RD),
                index: 0,
            });
            if self.both() {
                steps.push(RenderStep::FragmentTexture {
                    texture: target,
                    index: 0,
                });
            }
            steps.push(RenderStep::Scissor(FULL));
            steps.push(match h.indices {
                Some(indices) => indexed_probe_draw(indices),
                None => PROBE_DRAW,
            });
            steps
        };
        let mut steps = write(W1, WRITE_1);
        if self.shape == Shape::LoadBarrierRead {
            steps.push(BARRIER);
        }
        steps.extend(read(0));
        if let Some(barrier) = self.second() {
            steps.extend(write(W2, WRITE_2));
            if barrier {
                steps.push(BARRIER);
            }
            steps.extend(read(1));
        }
        let mut colors = vec![match self.cleared() {
            true => PassColor::cleared(target, CLR),
            false => PassColor::loaded(target),
        }];
        for &(texture, _) in &h.textures[1..] {
            colors.push(PassColor::cleared(texture, OUT0));
        }
        work.push(RenderWork::Pass(
            RenderPass::clearing(colors).drawing(steps),
        ));
        for &(texture, into) in &h.textures {
            work.push(RenderWork::ReadTexture {
                texture,
                into,
                offset: 0,
                row_pitch: SIDE * TEXEL as u32,
                size: [SIDE; 2],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
        }
        work
    }

    /// The probe sites the row records under `seen` (and under `own` in the both row).
    fn probe_sites(&self) -> Vec<(usize, usize)> {
        (0..self.reads())
            .flat_map(|read| (0..3).map(move |k| (read, k)))
            .collect()
    }

    /// Each probe site a write of the pass reaches, the answers it may hold besides Metal's, and
    /// the accepted difference that says so (the module docs). The fragment function's reads of
    /// the both row are held alike under `own`.
    fn loosened(&self) -> Vec<(String, Vec<Value>, &'static str)> {
        let first = match self.shape {
            Shape::LoadBarrierRead => MAC2_BARRIER,
            _ => DRAWN_WITHOUT_BARRIER,
        };
        let mut sites = vec![(
            format!("seen/{}", probe_site(0, 1)),
            vec![texel_value(PRE), texel_value(W1)],
            first,
        )];
        if self.cleared() {
            for k in [0, 2] {
                sites.push((
                    format!("seen/{}", probe_site(0, k)),
                    vec![texel_value(PRE), texel_value(CLR)],
                    DRAWN_WITHOUT_BARRIER,
                ));
            }
        }
        if let Some(barrier) = self.second() {
            sites.push((
                format!("seen/{}", probe_site(1, 1)),
                vec![texel_value(PRE), texel_value(W1)],
                DRAWN_WITHOUT_BARRIER,
            ));
            sites.push((
                format!("seen/{}", probe_site(1, 2)),
                vec![texel_value(PRE), texel_value(W2)],
                match barrier {
                    true => MAC2_BARRIER,
                    false => DRAWN_WITHOUT_BARRIER,
                },
            ));
        }
        if self.both() {
            sites.push((
                format!("own/{}", probe_site(0, 1)),
                vec![texel_value(PRE), texel_value(W1)],
                DRAWN_WITHOUT_BARRIER,
            ));
        }
        sites
    }

    /// Whether `bytes`, a colour the reads wrote, holds one value over each reading rectangle and
    /// [`OUT0`] everywhere else.
    fn uniform(&self, bytes: &[u8]) -> bool {
        let at = |x: u32, y: u32| {
            let from = (y as usize * SIDE as usize + x as usize) * TEXEL;
            &bytes[from..from + TEXEL]
        };
        (0..SIDE).all(|y| {
            (0..SIDE).all(|x| {
                let mut owner = None;
                for read in 0..self.reads() {
                    for k in 0..3 {
                        let area = rect(read, k);
                        if inside(area, x, y) {
                            owner = Some(area);
                        }
                    }
                }
                match owner {
                    Some(area) => at(x, y) == &centre(bytes, area)[..],
                    None => at(x, y) == &texel(OUT0)[..],
                }
            })
        })
    }
}

/// The texel at the centre of `area` in `bytes`, a 32x32 texture's tight rows.
fn centre(bytes: &[u8], area: ScissorBox) -> [u8; TEXEL] {
    let (x, y) = (area.x + area.width / 2, area.y + area.height / 2);
    let from = (y as usize * SIDE as usize + x as usize) * TEXEL;
    let mut texel = [0u8; TEXEL];
    texel.copy_from_slice(&bytes[from..from + TEXEL]);
    texel
}

/// Whether `area` holds the pixel `(x, y)`.
fn inside(area: ScissorBox, x: u32, y: u32) -> bool {
    let (x, y) = (u64::from(x), u64::from(y));
    (area.x..area.x + area.width).contains(&x) && (area.y..area.y + area.height).contains(&y)
}

impl Case for VertexAttachmentRead {
    fn name(&self) -> &'static str {
        self.row.case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn record_runs(&self) -> u32 {
        RUNS
    }

    /// The managed row's replay prints the runtime's counters across it, which name the form its
    /// reads took (`Metrics::attachment_loop_reads`, `Metrics::attachment_read_copies`,
    /// `Metrics::attachment_in_place_reads`, the shadows gauge): a diagnostic, never a site.
    fn diagnostic(&self, _opened: std::time::Instant) -> Option<Vec<String>> {
        self.row.indexed().then(|| {
            vec![format!(
                "the target: {:?}, managed, usage ShaderRead | ShaderWrite | RenderTarget | \
                 PixelFormatView (0x17), read through vertex slot {SLOT_VERTEX_TEXTURE} and \
                 fragment slot 0",
                MANAGED_FORMAT
            )]
        })
    }

    fn allowances(&self) -> Vec<Allowance> {
        self.row
            .loosened()
            .into_iter()
            .map(|(site, values, slug)| {
                Allowance::new(
                    format!("case/{site}"),
                    Loosening::AnyOf(values),
                    Justification::accepted(slug),
                )
            })
            .collect()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let name = self.row.fixture();
        let fixture = Fixture::new(name);
        let entry = self.row.entries();
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{name}{extension}"),
                entry: entry.clone(),
                source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let name = self.row.fixture();
        let fixture = Fixture::new(name);
        let mut inputs = vec![
            Input {
                name: format!("air:{name}"),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: format!("air-typed:{name}"),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("pipeline:writer", &self.row.writer().words()),
            Input::bytes("pipeline:reader", &self.row.reader().words()),
            Input::bytes("target:0", &self.row.target().words()),
        ];
        for at in 1..self.row.colors() {
            inputs.push(Input::bytes(
                format!("target:{at}"),
                &TargetSpec::plain(FORMAT, [SIDE; 2]).words(),
            ));
        }
        if self.row.indexed() {
            inputs.push(Input::bytes("buffer:indices", &index_bytes()));
        }
        let work = self.row.work(&Handles::placeholders(self.row));
        for (at, piece) in work.iter().enumerate() {
            if let RenderWork::Pass(pass) = piece {
                inputs.push(Input::bytes(format!("pass:{at}"), &pass.words()));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let name = self.row.fixture();
        let loaded = Fixture::new(name).loaded().map_err(|why| Abort {
            at: format!("library:{name}"),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let writer = made(
            sites,
            "pipeline:writer",
            side.render_pipeline(library, &self.row.writer()),
        )?;
        let reader = made(
            sites,
            "pipeline:reader",
            side.render_pipeline(library, &self.row.reader()),
        )?;
        let mut textures = Vec::new();
        for at in 0..self.row.colors() {
            let spec = match at {
                0 => self.row.target(),
                _ => TargetSpec::plain(FORMAT, [SIDE; 2]),
            };
            let texture = made(sites, &format!("target:{at}"), side.target(&spec))?;
            let into = made(
                sites,
                &format!("read-back:{at}"),
                side.zeroed_buffer(SIDE as usize * SIDE as usize * TEXEL),
            )?;
            textures.push((texture, into));
        }
        let indices = match self.row.indexed() {
            true => Some(made(sites, "buffer:indices", side.buffer(&index_bytes()))?),
            false => None,
        };
        let handles = Handles {
            writer,
            reader,
            textures,
            indices,
        };
        let work = self.row.work(&handles);
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        // Each piece's own answer, so a refusal is named at its piece rather than read as a
        // difference in the texels.
        let mut pieces = Node::branch("pieces", Vec::new());
        for (at, piece) in work.iter().enumerate() {
            pieces = pieces.with(Node::leaf(
                format!("{at}-{}", piece.call()),
                Observed::value(match outcome.refused.get(at).and_then(Option::as_ref) {
                    Some(failure) => failure.recorded(),
                    None => Value::ok(Value::Absent),
                }),
            ));
        }
        sites.push(pieces);
        if let Some((at, failure)) =
            (0..work.len()).find_map(|at| outcome.refused.get(at)?.as_ref().map(|f| (at, f)))
        {
            return Err(Abort {
                at: format!("pieces/{at}"),
                failure: failure.clone(),
            });
        }
        let mut read_back = Vec::new();
        for (at, &(_, into)) in handles.textures.iter().enumerate() {
            read_back.push(call(
                sites,
                &format!("read:{at}"),
                side.read_buffer(into, 0, SIDE as usize * SIDE as usize * TEXEL),
                |_| Value::Absent,
            )?);
        }
        sites.push(Node::leaf(
            "target",
            Observed::value(texel_rows(&read_back[0], SIDE)),
        ));
        for (colour, name) in [(1, "seen"), (2, "own")] {
            let Some(bytes) = read_back.get(colour) else {
                continue;
            };
            let mut probes = Node::branch(name, Vec::new());
            for (read, k) in self.row.probe_sites() {
                probes = probes.with(Node::leaf(
                    probe_site(read, k),
                    Observed::value(Value::Bytes(centre(bytes, rect(read, k)).to_vec())),
                ));
            }
            sites.push(probes);
            sites.push(Node::leaf(
                format!("{name}-uniform"),
                Observed::value(Value::Bool(self.row.uniform(bytes))),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_row_has_a_name_of_its_own_and_names_accepted_differences() {
        let names: BTreeSet<&str> = ROWS.iter().map(|row| row.case).collect();
        assert_eq!(names.len(), ROWS.len());
        for named in [MAC2_BARRIER, DRAWN_WITHOUT_BARRIER] {
            assert!(
                crate::allowance::accepted_differences()
                    .iter()
                    .any(|slug| slug == named),
                "{named}"
            );
        }
    }

    /// Every colour a site can hold is a texel of its own, kept exactly by a store, so an answer
    /// names where it came from: the target before the pass, its level 1, the clear, each write,
    /// the reading draw's own colour, and colour 1's clear (a draw that did not run).
    #[test]
    fn every_colour_is_a_texel_of_its_own() {
        let colours = [PRE, L1, CLR, W1, W2, RD, OUT0];
        let texels: BTreeSet<[u8; TEXEL]> = colours.iter().map(|c| texel(*c)).collect();
        assert_eq!(texels.len(), colours.len());
        for colour in colours {
            for channel in colour {
                let code = channel * 255.0;
                assert!((code - code.round()).abs() < 1e-9, "{colour:?}");
            }
        }
    }

    /// Probe 0 lies in no write, probe 1 in the first alone, probe 2 in the second alone, and no
    /// reading rectangle covers a probed texel or a written one.
    #[test]
    fn the_probes_lie_where_the_module_says() {
        let at = |p: Probe| (p.texel[0], p.texel[1]);
        let (x, y) = at(P0);
        assert!(!inside(WRITE_1, x, y) && !inside(WRITE_2, x, y));
        let (x, y) = at(P1);
        assert!(inside(WRITE_1, x, y) && !inside(WRITE_2, x, y));
        let (x, y) = at(P2);
        assert!(!inside(WRITE_1, x, y) && inside(WRITE_2, x, y));
        for read in 0..2 {
            for k in 0..3 {
                let area = rect(read, k);
                for probe in [P0, P1, P2] {
                    let (x, y) = at(probe);
                    assert!(!inside(area, x, y), "rect {read} {k}");
                }
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        if inside(area, x, y) {
                            assert!(!inside(WRITE_1, x, y) && !inside(WRITE_2, x, y));
                        }
                    }
                }
                for (other_read, other) in (0..2).flat_map(|r| (0..3).map(move |k| (r, k))) {
                    if (other_read, other) == (read, k) {
                        continue;
                    }
                    let o = rect(other_read, other);
                    let apart = area.x + area.width <= o.x
                        || o.x + o.width <= area.x
                        || area.y + area.height <= o.y
                        || o.y + o.height <= area.y;
                    assert!(apart, "rects {read} {k} and {other_read} {other}");
                }
            }
        }
        // The level-1 probe lies inside level 1's 16x16.
        assert!(P_LEVEL_1.texel[0] < SIDE >> 1 && P_LEVEL_1.texel[1] < SIDE >> 1);
    }

    /// Each probe takes the fixture's `VarProbe` layout: 32 bytes, the corners at 0, the texel at
    /// 16 and the level at 24.
    #[test]
    fn the_probe_binding_takes_the_fixtures_layout() {
        for row in &ROWS {
            for read in 0..row.reads() {
                let bytes = row.probe_bytes(read);
                assert_eq!(bytes.len(), 3 * PROBE_BYTES, "{}", row.case);
                for (k, probe) in row.probes().iter().enumerate() {
                    let at = k * PROBE_BYTES;
                    assert_eq!(&bytes[at..at + 16], &corners([SIDE; 2], rect(read, k))[..]);
                    let word =
                        |from: usize| u32::from_le_bytes(bytes[from..from + 4].try_into().unwrap());
                    assert_eq!([word(at + 16), word(at + 20)], probe.texel);
                    assert_eq!(word(at + 24), probe.level);
                }
            }
        }
    }

    /// Every allowance names a site the row records, and a probe a write of the pass reaches is
    /// the only kind loosened: probe 0 of a loaded pass and the level-1 probe compare exactly.
    #[test]
    fn every_allowance_names_a_site_the_row_records() {
        for row in &ROWS {
            let recorded = value_sites(row);
            for (site, values, _) in row.loosened() {
                assert!(recorded.contains(&site), "{}: {site}", row.case);
                assert!(values.contains(&texel_value(PRE)), "{}: {site}", row.case);
            }
            let loosened: Vec<String> = row.loosened().into_iter().map(|(s, ..)| s).collect();
            if !row.cleared() {
                assert!(!loosened.contains(&"seen/r1-p0".to_owned()), "{}", row.case);
            }
            if row.shape == Shape::LoadOtherLevel {
                assert!(!loosened.contains(&"seen/r1-p2".to_owned()));
            }
        }
    }

    /// The handles of a row's work: the pipelines 1 and 2, the target 10, and the index buffer
    /// 30 in the managed row.
    fn numbered(row: &Row) -> Handles {
        Handles {
            writer: Handle(1),
            reader: Handle(2),
            textures: (0..row.colors() as u32)
                .map(|at| (Handle(10 + 2 * at), Handle(11 + 2 * at)))
                .collect(),
            indices: row.indexed().then_some(Handle(30)),
        }
    }

    /// Each row makes the two pipelines it draws with, draws with both, and sets the target as the
    /// vertex function's texture, at the row's slot, a single time.
    #[test]
    fn every_row_draws_with_the_pipelines_it_makes() {
        for row in &ROWS {
            let mut drawn = BTreeSet::new();
            let mut vertex_reads = 0;
            for work in row.work(&numbered(row)) {
                let RenderWork::Pass(pass) = work else {
                    continue;
                };
                for step in &pass.steps {
                    match step {
                        RenderStep::Pipeline(Handle(at)) => {
                            drawn.insert(*at);
                        }
                        RenderStep::VertexTexture {
                            texture: Handle(10),
                            index,
                        } => {
                            assert_eq!(*index, row.vertex_slot(), "{}", row.case);
                            vertex_reads += 1;
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(drawn, BTreeSet::from([1, 2]), "{}", row.case);
            // The target is set once per pass, however many draws read it: a second set of the
            // same texture is one Metal's validation names redundant.
            assert_eq!(vertex_reads, 1, "{}", row.case);
        }
    }

    /// The managed row asks what its module docs say: an `RGBA8Unorm` (`MTLPixelFormat` 70)
    /// target of managed storage and shader-read, shader-write, render-target and
    /// pixel-format-view usage, read through vertex slot 4 and fragment slot 0, by an instanced
    /// draw of six 16-bit indices from its own index buffer; every other row's target is of none
    /// of those, so its fingerprint is the one it always had.
    #[test]
    fn the_managed_row_reads_its_target_through_two_slots_in_an_indexed_draw() {
        let row = ROWS
            .iter()
            .find(|row| row.indexed())
            .expect("the managed row");
        let spec = row.target();
        assert_eq!(spec.format.as_raw(), 70);
        assert_eq!(
            (spec.shader_read, spec.shader_write, spec.pixel_format_view),
            (true, true, true)
        );
        assert!(spec.managed && !spec.shared && !spec.unknown_usage);
        assert_eq!(index_bytes(), [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0]);
        let mut fragment_reads = 0;
        let mut indexed_draws = 0;
        for work in row.work(&numbered(row)) {
            let RenderWork::Pass(pass) = work else {
                continue;
            };
            for step in &pass.steps {
                match step {
                    RenderStep::FragmentTexture {
                        texture: Handle(10),
                        index: 0,
                    } => fragment_reads += 1,
                    RenderStep::DrawIndexedInstanced {
                        primitive: PrimitiveType::Triangle,
                        count: 6,
                        index_type: IndexType::UInt16,
                        indices: Handle(30),
                        offset: 0,
                        instances: 3,
                    } => indexed_draws += 1,
                    RenderStep::Draw { instances: 3, .. } => panic!("a reading draw not indexed"),
                    _ => {}
                }
            }
        }
        assert_eq!((fragment_reads, indexed_draws), (1, 1));
        for other in ROWS.iter().filter(|other| !other.indexed()) {
            let spec = other.target();
            assert!(!spec.managed && !spec.pixel_format_view && !spec.shader_write);
            assert_eq!(other.fixture(), FIXTURE, "{}", other.case);
        }
    }

    /// The bytes of a 32x32 texture, tight rows, whose texel `(x, y)` is `at(x, y)`.
    fn image(at: impl Fn(u32, u32) -> [u8; TEXEL]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(SIDE as usize * SIDE as usize * TEXEL);
        for y in 0..SIDE {
            for x in 0..SIDE {
                bytes.extend(at(x, y));
            }
        }
        bytes
    }

    /// Whether the reading draw renders into the target over its rectangles.
    fn renders(row: &Row) -> bool {
        row.shape != Shape::LoadReadMaskNone
    }

    /// The target's texels after the read's pass: what the pass begins with, the writes over their
    /// rectangles and, where the reading draw renders, `RD` over its rectangles.
    fn target_after(row: &Row) -> Vec<u8> {
        let base = match row.cleared() {
            true => CLR,
            false => PRE,
        };
        image(|x, y| {
            let read_rect =
                (0..row.reads()).any(|read| (0..3).any(|k| inside(rect(read, k), x, y)));
            if renders(row) && read_rect {
                row.target_texel(RD)
            } else if inside(WRITE_1, x, y) {
                row.target_texel(W1)
            } else if row.second().is_some() && inside(WRITE_2, x, y) {
                row.target_texel(W2)
            } else {
                row.target_texel(base)
            }
        })
    }

    /// Every site the row records beside the call sites: the target's texels, each probe under
    /// `seen` (and `own`), and whether colour 1 (and colour 2) holds one value a rectangle.
    fn value_sites(row: &Row) -> Vec<String> {
        let mut sites = vec!["target".to_owned(), "seen-uniform".to_owned()];
        let probes = row.probe_sites();
        sites.extend(
            probes
                .iter()
                .map(|&(read, k)| format!("seen/{}", probe_site(read, k))),
        );
        if row.both() {
            sites.push("own-uniform".to_owned());
            sites.extend(
                probes
                    .iter()
                    .map(|&(read, k)| format!("own/{}", probe_site(read, k))),
            );
        }
        sites
    }

    /// Metal's recorded target after the pass holds the pass's start, every write and, where the
    /// reading draw renders, its colour over its rectangles: attachment writes alone, which Metal
    /// orders in primitive order (the module docs). And each reading rectangle holds one value,
    /// colour 1 untouched outside them.
    #[test]
    fn metal_keeps_each_write_in_the_target() {
        for row in &ROWS {
            let Ok(recording) = crate::recording::read(row.case) else {
                println!("{}: no recording in the tree yet", row.case);
                continue;
            };
            let want = texel_rows(&target_after(row), SIDE);
            for answer in &recording.answers {
                for outcome in &answer.outcomes {
                    let root = &outcome.transcript.root;
                    let target = root.child("target").expect("no target site");
                    assert_eq!(target.observed.value, want, "{}", row.case);
                    let uniform = root.child("seen-uniform").expect("no seen-uniform site");
                    assert_eq!(uniform.observed.value, Value::Bool(true), "{}", row.case);
                }
            }
        }
    }

    /// The expected target is not the target the pass began with: it holds the first write, and
    /// the reading draw's colour where that draw renders.
    #[test]
    fn the_expected_target_holds_each_write() {
        for row in &ROWS {
            let after = target_after(row);
            assert_eq!(after.len(), SIDE as usize * SIDE as usize * TEXEL);
            assert_eq!(
                centre(&after, WRITE_1),
                row.target_texel(W1),
                "{}",
                row.case
            );
            match renders(row) {
                true => assert_eq!(
                    centre(&after, rect(0, 0)),
                    row.target_texel(RD),
                    "{}",
                    row.case
                ),
                false => assert_ne!(
                    centre(&after, rect(0, 0)),
                    row.target_texel(RD),
                    "{}",
                    row.case
                ),
            }
        }
    }
}

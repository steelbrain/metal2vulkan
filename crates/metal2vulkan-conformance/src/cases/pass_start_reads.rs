//! A draw that reads its own pass's color attachment's texture with no barrier, as the pass's first
//! command: what it reads of the pass's clear.
//!
//! | case | what it asks |
//! |---|---|
//! | `pass-start-barrier-{private,over-buffer}-read` | a pass that clears a 32x32 target, then a draw that reads the target at its own pixels through a scissor |
//! | `pass-start-barrier-{private,over-buffer}-sample` | the same draw sampling the target in pixel coordinates |
//!
//! Each target holds two colors from an earlier pass, which the read's pass clears. The
//! functions are the owned fixture `psb_reads`: each read returns the texel's channels reordered
//! as `(b, r, g)` and opaque, so a draw that read is told from one that did not run.
//!
//! **What Metal answers, and what this suite holds us to.** The M3 Max this suite records on orders
//! nothing here: every draw reads, at its pixels, the texels from before its pass. The rows accept
//! the clear too: what the load and the draws before the read wrote, both x86 Macs' answer at a
//! pass's first draw, which the runtime gives at the pass's first draw that reads the attachment, as
//! it orders the load and the draws before that draw ahead of it:
//! `docs/ACCEPTED-DIFFERENCES.md`'s entry [`DRAWN_WITHOUT_BARRIER`].
//!
//! The same reads behind a barrier over the render targets are no cases: Metal's feature table gives
//! that barrier to Mac2 GPUs and to no Apple one, so on the device recorded it is undefined. The
//! runtime's device tests hold them (`target_barriers`).
//!
//! A texture's texels are recorded as their runs of equal rows, each row's texels as their runs
//! of equal texels (`fresh_contents::texel_runs`): a lossless encoding whose size follows how often
//! the answer changes down the target and along a row.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, OverBuffer, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec,
};
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// The owned fixture of the rectangle and the reads.
const FIXTURE: &str = "psb_reads";

/// Its functions, as the cases' recordings name them.
const FUNCTIONS: &str = "psb_rect+psb_solid+psb_read+psb_sample+psb_masked+psb_under";

/// `psb_rect`: a rectangle from a buffer's two clip-space corners.
const RECT: &str = "psb_rect";

/// `psb_solid`, `psb_read` and `psb_sample` (the fixture's own comments).
const SOLID: &str = "psb_solid";
const READ: &str = "psb_read";
const SAMPLE: &str = "psb_sample";

/// The format of every target.
const FORMAT: PixelFormat = PixelFormat::BGRA8Unorm;

/// Bytes one texel of [`FORMAT`] takes.
const TEXEL: usize = 4;

/// The one colour attachment every pipeline carries.
const COLOR_STATE: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// The slug of `docs/ACCEPTED-DIFFERENCES.md`'s entry the rows name.
pub const DRAWN_WITHOUT_BARRIER: &str = "a-draw-that-reads-its-own-pass-s-color-attachment-with-no-barrier-reads-at-the-pass-s-first-such-draw-what-the-load-and-the-draws-before-it-rendered";

/// The runs record mode takes each row over.
const RUNS: u32 = 3;

/// The side of the targets.
const SMALL: u32 = 32;

/// The bytes of a target.
const BYTES: usize = (SMALL * SMALL) as usize * TEXEL;

/// The reading scissor: inside the target, off its edges.
const AREA: ScissorBox = ScissorBox::new(4, 4, 20, 12);

/// What the targets hold before the read's pass: [`BEFORE`] everywhere, and [`BAND`] over their
/// left half, from an earlier pass.
const BEFORE: [f64; 4] = [0.2, 0.4, 0.6, 1.0];
const BAND: [f64; 4] = [0.8, 0.6, 0.2, 1.0];

/// The clear of the read's pass. Each channel is a whole code over 255, so a store keeps it
/// exactly.
const CLEAR: [f64; 4] = [200.0 / 255.0, 40.0 / 255.0, 120.0 / 255.0, 160.0 / 255.0];

/// The code a store of `channel` keeps.
fn code(channel: f64) -> u8 {
    (channel.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The `BGRA8Unorm` bytes of the color `rgba`.
pub(super) fn texel(rgba: [f64; 4]) -> [u8; TEXEL] {
    [code(rgba[2]), code(rgba[1]), code(rgba[0]), code(rgba[3])]
}

/// What `psb_read` and `psb_sample` write for the texel `seen` (bytes): its channels as
/// `(b, r, g)`, opaque.
fn reordered([b, g, r, _]: [u8; TEXEL]) -> [u8; TEXEL] {
    [g, r, b, 255]
}

/// The bytes of a `size` target, tight rows, whose texel `(x, y)` is `at(x, y)`.
fn image(size: [u32; 2], at: impl Fn(u32, u32) -> [u8; TEXEL]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(size[0] as usize * size[1] as usize * TEXEL);
    for y in 0..size[1] {
        for x in 0..size[0] {
            bytes.extend(at(x, y));
        }
    }
    bytes
}

/// Whether `area` holds the pixel `(x, y)`.
fn inside(area: ScissorBox, x: u32, y: u32) -> bool {
    let (x, y) = (u64::from(x), u64::from(y));
    (area.x..area.x + area.width).contains(&x) && (area.y..area.y + area.height).contains(&y)
}

/// The corners, in clip space, of the whole target: what `psb_rect` takes.
fn whole() -> Vec<u8> {
    [-1.0f32, -1.0, 1.0, 1.0]
        .iter()
        .flat_map(|edge| edge.to_le_bytes())
        .collect()
}

/// The corners, in clip space, of a `size` target's pixels inside `area`.
pub(super) fn corners(size: [u32; 2], area: ScissorBox) -> Vec<u8> {
    let x = |p: u64| p as f32 / size[0] as f32 * 2.0 - 1.0;
    let y = |p: u64| 1.0 - p as f32 / size[1] as f32 * 2.0;
    [
        x(area.x),
        y(area.y + area.height),
        x(area.x + area.width),
        y(area.y),
    ]
    .iter()
    .flat_map(|edge| edge.to_le_bytes())
    .collect()
}

/// A color's bytes, as `psb_solid`'s `constant float4 &` takes them.
pub(super) fn color_bytes(rgba: [f64; 4]) -> Vec<u8> {
    rgba.iter()
        .flat_map(|channel| (*channel as f32).to_le_bytes())
        .collect()
}

/// The draw of a rectangle: two triangles of six vertices, one instance.
const RECT_DRAW: RenderStep = RenderStep::Draw {
    primitive: PrimitiveType::Triangle,
    first: 0,
    count: 6,
    instances: 1,
};

/// The pipeline of the fragment function `fragment`.
fn pipeline(fragment: &str) -> RenderPipelineSpec<'_> {
    RenderPipelineSpec::new(RECT, fragment, &COLOR_STATE)
}

/// A row: its case's name, whether its target lies over a buffer, and the function that reads it.
struct Row {
    case: &'static str,
    over_buffer: bool,
    read: &'static str,
}

/// Every row.
const ROWS: [Row; 4] = [
    row("pass-start-barrier-private-read", false, READ),
    row("pass-start-barrier-private-sample", false, SAMPLE),
    row("pass-start-barrier-over-buffer-read", true, READ),
    row("pass-start-barrier-over-buffer-sample", true, SAMPLE),
];

const fn row(case: &'static str, over_buffer: bool, read: &'static str) -> Row {
    Row {
        case,
        over_buffer,
        read,
    }
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    ROWS.iter()
        .map(|row| Box::new(PassStartRead { row }) as _)
        .collect()
}

/// A case: one row.
pub struct PassStartRead {
    row: &'static Row,
}

/// The handles a row's work names: the pipelines of [`SOLID`] and of the row's read, its target,
/// and the buffer the target is read back into.
struct Handles {
    solid: Handle,
    read: Handle,
    target: Handle,
    into: Handle,
}

impl Row {
    /// The functions the row draws with: the pipelines it makes.
    fn functions(&self) -> [&'static str; 2] {
        [SOLID, self.read]
    }

    /// The target, over the start of `buffer` where it lies over one.
    fn target(&self, buffer: Handle) -> TargetSpec {
        let spec = TargetSpec::read(FORMAT, [SMALL; 2]);
        match self.over_buffer {
            true => {
                let row = u64::from(SMALL) * TEXEL as u64;
                spec.over_buffer(OverBuffer::new(buffer, 0, row, row))
            }
            false => spec,
        }
    }

    /// The row's work: its two passes, then a read of the target into its buffer.
    fn work(&self, h: &Handles) -> Vec<RenderWork> {
        let half = ScissorBox::new(0, 0, u64::from(SMALL / 2), u64::from(SMALL));
        let band = vec![
            RenderStep::Pipeline(h.solid),
            RenderStep::VertexBytes {
                bytes: corners([SMALL; 2], half),
                index: 0,
            },
            RenderStep::FragmentBytes {
                bytes: color_bytes(BAND),
                index: 0,
            },
            RenderStep::Scissor(half),
            RECT_DRAW,
        ];
        let read = vec![
            RenderStep::Pipeline(h.read),
            RenderStep::VertexBytes {
                bytes: whole(),
                index: 0,
            },
            RenderStep::FragmentTexture {
                texture: h.target,
                index: 0,
            },
            RenderStep::Scissor(AREA),
            RECT_DRAW,
        ];
        let cleared = |color, steps| {
            let color = PassColor::cleared(h.target, color);
            RenderWork::Pass(RenderPass::clearing(vec![color]).drawing(steps))
        };
        vec![
            cleared(BEFORE, band),
            cleared(CLEAR, read),
            RenderWork::ReadTexture {
                texture: h.target,
                into: h.into,
                offset: 0,
                row_pitch: SMALL * TEXEL as u32,
                size: [SMALL; 2],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            },
        ]
    }

    /// What the runtime answers: the clear, where the read reads it (the module docs).
    fn drawn() -> Vec<u8> {
        image([SMALL; 2], |x, y| match inside(AREA, x, y) {
            true => reordered(texel(CLEAR)),
            false => texel(CLEAR),
        })
    }
}

/// The site the target's texels are recorded at.
const TEXELS: &str = "texels-0";

/// A target's texels, `width` to a row, as its runs of equal rows (the module docs): each
/// `{at, rows, texels}`, `at` the run's first row and `texels` the row's runs of equal texels.
pub(super) fn texel_rows(bytes: &[u8], width: u32) -> Value {
    let row = (width as usize * TEXEL).max(1);
    let mut runs = Vec::new();
    let mut held: Option<(usize, &[u8], u64)> = None;
    for (at, texels) in bytes.chunks(row).enumerate() {
        match held {
            Some((_, last, ref mut rows)) if last == texels => *rows += 1,
            _ => {
                runs.extend(held.map(rows_value));
                held = Some((at, texels, 1));
            }
        }
    }
    runs.extend(held.map(rows_value));
    Value::List(runs)
}

/// One run of [`texel_rows`].
fn rows_value((at, texels, rows): (usize, &[u8], u64)) -> Value {
    Value::fields([
        ("at", Value::Uint(at as u64)),
        ("rows", Value::Uint(rows)),
        ("texels", super::fresh_contents::texel_runs(texels, TEXEL)),
    ])
}

impl Case for PassStartRead {
    fn name(&self) -> &'static str {
        self.row.case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn record_runs(&self) -> u32 {
        RUNS
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The clear whole, as well as Metal's recorded texels, and nothing else (the module docs).
        vec![Allowance::new(
            format!("case/{TEXELS}"),
            Loosening::AnyOf(vec![texel_rows(&Row::drawn(), SMALL)]),
            Justification::accepted(DRAWN_WITHOUT_BARRIER),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Fixture::new(FIXTURE).shaders(&[FUNCTIONS])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let mut inputs = vec![
            Input {
                name: format!("air:{FIXTURE}"),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: format!("air-typed:{FIXTURE}"),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
        ];
        for function in self.row.functions() {
            inputs.push(Input::bytes(
                format!("pipeline:{function}"),
                &pipeline(function).words(),
            ));
        }
        let target = self.row.target(Handle(0));
        inputs.push(Input::bytes("target:0", &target.words()));
        if self.row.over_buffer {
            inputs.push(Input::bytes("buffer:0", &vec![0; BYTES]));
        }
        let none = Handles {
            solid: Handle(0),
            read: Handle(0),
            target: Handle(0),
            into: Handle(0),
        };
        for (at, work) in self.row.work(&none).iter().enumerate() {
            if let RenderWork::Pass(pass) = work {
                inputs.push(Input::bytes(format!("pass:{at}"), &pass.words()));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: format!("library:{FIXTURE}"),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let mut pipelines = [Handle(0); 2];
        for (made_as, function) in pipelines.iter_mut().zip(self.row.functions()) {
            *made_as = made(
                sites,
                &format!("pipeline:{function}"),
                side.render_pipeline(library, &pipeline(function)),
            )?;
        }
        let [solid, read] = pipelines;
        let buffer = match self.row.over_buffer {
            true => made(sites, "buffer:0", side.buffer(&[0; BYTES]))?,
            false => Handle(0),
        };
        let target = made(sites, "target:0", side.target(&self.row.target(buffer)))?;
        let into = made(sites, "read-back:0", side.zeroed_buffer(BYTES))?;
        let work = self.row.work(&Handles {
            solid,
            read,
            target,
            into,
        });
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
        let bytes = call(sites, "read:0", side.read_buffer(into, 0, BYTES), |_| {
            Value::Absent
        })?;
        let texels = Observed::value(texel_rows(&bytes, SMALL));
        sites.push(Node::leaf(TEXELS, texels));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn every_row_has_a_name_of_its_own_and_an_accepted_difference() {
        let names: BTreeSet<&str> = ROWS.iter().map(|row| row.case).collect();
        assert_eq!(names.len(), ROWS.len());
        let accepted = crate::allowance::accepted_differences();
        assert!(accepted.iter().any(|slug| slug == DRAWN_WITHOUT_BARRIER));
    }

    /// The bytes [`texel_rows`] encodes, `width` texels to a row.
    fn rebuild(value: &Value, width: u32) -> Vec<u8> {
        let Value::List(runs) = value else {
            panic!("the rows are a list");
        };
        let mut bytes = Vec::new();
        let mut rows = 0u64;
        for run in runs {
            let Value::Fields(fields) = run else {
                panic!("a run of rows is fields");
            };
            let word = |name: &str| match fields[name] {
                Value::Uint(word) => word,
                _ => panic!("{name} is a word"),
            };
            assert_eq!(word("at"), rows);
            let Value::List(texel_runs) = &fields["texels"] else {
                panic!("a row's texels are a list");
            };
            let mut row = Vec::new();
            for texel_run in texel_runs {
                let Value::Fields(texel_run) = texel_run else {
                    panic!("a run of texels is fields");
                };
                let (Value::Uint(at), Value::Uint(count), Value::Bytes(texel)) =
                    (&texel_run["at"], &texel_run["texels"], &texel_run["texel"])
                else {
                    panic!("a run of texels is its first, its count and its texel");
                };
                assert_eq!(*at as usize, row.len() / TEXEL);
                for _ in 0..*count {
                    row.extend_from_slice(texel);
                }
            }
            assert!(row.len() <= width as usize * TEXEL);
            for _ in 0..word("rows") {
                bytes.extend_from_slice(&row);
            }
            rows += word("rows");
        }
        bytes
    }

    /// The runs of rows are lossless: the answer the rows accept, and an image whose every row and
    /// texel differs from its neighbours, rebuild from them; and a run of rows holds rows that
    /// differ from the next run's.
    #[test]
    fn the_rows_rebuild_the_bytes_they_came_from() {
        let images = [
            (Row::drawn(), SMALL),
            (image([7, 5], |x, y| [x as u8, y as u8, 3, 4]), 7),
            (Vec::new(), 7),
        ];
        for (bytes, width) in &images {
            let rows = texel_rows(bytes, *width);
            assert_eq!(rebuild(&rows, *width), *bytes);
            let Value::List(runs) = rows else {
                panic!("the rows are a list");
            };
            for pair in runs.windows(2) {
                let texels = |value: &Value| match value {
                    Value::Fields(fields) => fields["texels"].clone(),
                    _ => panic!("a run of rows is fields"),
                };
                assert_ne!(texels(&pair[0]), texels(&pair[1]));
            }
        }
    }

    /// Metal's recorded answer: every read reads, at its pixels, the texels from before its pass, and
    /// every texel outside the read's scissor is the pass's clear.
    #[test]
    fn metal_reads_the_texels_from_before_the_pass() {
        let before = image([SMALL; 2], |x, y| match inside(AREA, x, y) {
            true if x < SMALL / 2 => reordered(texel(BAND)),
            true => reordered(texel(BEFORE)),
            false => texel(CLEAR),
        });
        let want = texel_rows(&before, SMALL);
        for row in &ROWS {
            let recording = crate::recording::read(row.case).unwrap_or_else(|e| panic!("{e}"));
            for outcome in recording.answers.iter().flat_map(|a| &a.outcomes) {
                let node = (outcome.transcript.root.child(TEXELS)).expect("no texels site");
                assert_eq!(node.observed.value, want, "{}", row.case);
            }
        }
    }
}

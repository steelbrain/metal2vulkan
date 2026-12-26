//! How a **viewport** maps a draw where its extent is negative, or larger than any target.
//!
//! `x = originX + (x_c / w + 1) * width / 2` takes any `width`, and `MTLViewport`'s fields are
//! `double`s, so a program may state a viewport that mirrors a draw or that a target is a small
//! part of. Each case is one pass:
//!
//! | case | what it draws, and what the target then says |
//! |---|---|
//! | `mirrored-viewports` | a triangle of no symmetry through viewports of every sign of width and height, then through the mirrored one under each cull mode: where it lands, what the fragment function reads of its position, and which side faces front |
//! | `viewports-past-the-largest-target` | the same triangle through viewports 40,000 pixels wide, one of them mirrored and one whose origin lies 70,000 pixels off the target, and a rectangle of a few pixels' width through one 40,000 tall and one 40,000 both ways, each of which ends in its cell |
//! | `viewports-beside-the-target` | a rectangle through viewports 40,000 pixels wide or tall that lie wholly left, right, above and below the target, then through one of the target's own size: the last draws alone |
//!
//! An M3 Max leaves that documented formula at a viewport 40,000 pixels tall: it draws nothing
//! through one that starts in the target, and through one that reaches 20,000 past it on each side
//! an edge 6 pixels across from end to end lands more than a pixel from where its ends put it. The
//! runtime follows the formula there, so this case holds no such draw: its tall viewports end in
//! the target and draw rectangles, which both draw as the formula says.
//!
//! `rfb_position` returns the fragment's `[[position]]` x, y and z, and 1 for a front-facing
//! primitive, -1 for a back-facing one. The triangle's depth is one value, so no interpolation
//! rounds it, and its edges pass no pixel centre within a twentieth of a pixel, so every rule of
//! coverage draws the same pixels.
//!
//! Nothing here can fault a GPU: one pass a case, at most six draws of three or four vertices over
//! a small target, no loop in the fixture, and a scissor rectangle inside the target for each draw
//! of the wide viewports.

use super::viewport_cuts::{drawn, plane, target_spec, work, CLEAR, FORMAT};
use crate::case::{made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, ScissorBox, ViewportRect,
};
use crate::transcript::{Digest, Sites};
use metal2vulkan::metal::{CullMode, PrimitiveType};

/// The name of the mirrored viewports' case.
pub const MIRRORED: &str = "mirrored-viewports";

/// The name of the wide viewports' case.
pub const WIDE: &str = "viewports-past-the-largest-target";

/// The name of the case whose wide viewports reach no pixel.
pub const BESIDE: &str = "viewports-beside-the-target";

/// The owned fixture the triangle and the position's reader come from.
const FIXTURE: &str = "rfb_viewports";

/// `rfb_span`: a quad over the clip square's y, from a buffer's x0 to its x1; its first three
/// vertices are a triangle whose right angle lies at x0 and y -1.
const SPAN: &str = "rfb_span";

/// `rfb_position`: the position the fragment reads, and its facing.
const POSITION: &str = "rfb_position";

/// The side of one cell of a target, in pixels: each draw lands in a cell of its own.
const CELL: u32 = 12;

/// How far apart the spans lie in their buffer.
const SPAN_STRIDE: u64 = 16;

/// How many runs record mode takes each case over, as `viewport_cuts` does.
const RUNS: u32 = 8;

/// The depth every vertex has.
const DEPTH: f32 = 0.25;

/// The triangle: the span's first three vertices.
const TRIANGLE: RenderStep = RenderStep::Draw {
    primitive: PrimitiveType::Triangle,
    first: 0,
    count: 3,
    instances: 1,
};

/// The span whole: a rectangle.
const RECTANGLE: RenderStep = RenderStep::Draw {
    primitive: PrimitiveType::TriangleStrip,
    first: 0,
    count: 4,
    instances: 1,
};

/// One draw: its viewport, its cull mode, the clip-space x of its span's two ends, and what of the
/// span it draws.
#[derive(Clone)]
struct Shot {
    viewport: ViewportRect,
    cull: CullMode,
    span: [f32; 2],
    draw: RenderStep,
}

/// A case: its name and its draws, one a cell, `columns` cells a row.
struct ViewportMaps {
    name: &'static str,
    columns: u32,
    shots: Vec<Shot>,
}

/// Every case of the family, in the order the report lists them.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(mirrored()), Box::new(wide()), Box::new(beside())]
}

/// Where cell `at` of a target of `columns` cells a row starts.
fn cell(at: usize, columns: u32) -> [u32; 2] {
    let at = at as u32;
    [CELL * (at % columns), CELL * (at / columns)]
}

/// Every sign of an 8 by 8 viewport, then the mirrored one culling each side.
fn mirrored() -> ViewportMaps {
    const COLUMNS: u32 = 3;
    let signs = [
        ([1.0, 1.0], CullMode::None),
        ([1.0, -1.0], CullMode::None),
        ([-1.0, 1.0], CullMode::None),
        ([-1.0, -1.0], CullMode::None),
        ([-1.0, 1.0], CullMode::Front),
        ([-1.0, 1.0], CullMode::Back),
    ];
    let shots = signs.into_iter().enumerate().map(|(at, (sign, cull))| {
        let start = cell(at, COLUMNS).map(f64::from);
        // The same 8 by 8 pixels whatever the signs: a negative extent starts at the far edge.
        let side = |axis: usize| {
            let near = start[axis] + 2.0;
            match sign[axis] < 0.0 {
                true => (near + 8.0, -8.0),
                false => (near, 8.0),
            }
        };
        let ((x, width), (y, height)) = (side(0), side(1));
        Shot {
            viewport: ViewportRect::new([x, y], [width, height]),
            cull,
            span: [-0.95, 0.45],
            draw: TRIANGLE,
        }
    });
    ViewportMaps {
        name: MIRRORED,
        columns: COLUMNS,
        shots: shots.collect(),
    }
}

/// Viewports 40,000 pixels wide, tall, both and mirrored, and one 80,000 wide that starts 70,000
/// left of the target, each drawing over some pixels of its cell.
fn wide() -> ViewportMaps {
    const COLUMNS: u32 = 5;
    const FAR: f64 = 40_000.0;
    let shot = |at: usize, x: (f64, f64), y: (f64, f64), draw: RenderStep| {
        // The columns the span covers, from a fifth of a pixel past the cell's third to past its
        // eighth, as clip-space x of the viewport.
        let start = f64::from(cell(at, COLUMNS)[0]);
        let clip = |column: f64| (2.0 * (start + column - x.0) / x.1 - 1.0) as f32;
        Shot {
            viewport: ViewportRect::new([x.0, y.0], [x.1, y.1]),
            cull: CullMode::None,
            span: [clip(2.2), clip(8.2)],
            draw,
        }
    };
    let middle = |at: usize| f64::from(cell(at, COLUMNS)[0]) + 6.0;
    let near = |at: usize| (f64::from(cell(at, COLUMNS)[0]) + 2.0, 8.0);
    let across = |at: usize| (middle(at) - FAR / 2.0, FAR);
    let rows = (2.0, 8.0);
    // From above the target to a fifth of a pixel past a cell's ninth row.
    let tall = (9.2 - FAR, FAR);
    ViewportMaps {
        name: WIDE,
        columns: COLUMNS,
        shots: vec![
            shot(0, across(0), rows, TRIANGLE),
            shot(1, near(1), tall, RECTANGLE),
            shot(2, across(2), tall, RECTANGLE),
            shot(3, (middle(3) + FAR / 2.0, -FAR), rows, TRIANGLE),
            shot(4, (-70_000.0, 2.0 * FAR), rows, TRIANGLE),
        ],
    }
}

/// Viewports past any target's size on each side of this one, and then one over its last cell.
fn beside() -> ViewportMaps {
    const COLUMNS: u32 = 3;
    const FAR: f64 = 40_000.0;
    let whole = f64::from(CELL * COLUMNS);
    let last = cell(4, COLUMNS).map(f64::from);
    let shots = [
        ([-2.0 * FAR, 0.0], [FAR, whole]),
        ([FAR, 0.0], [FAR, whole]),
        ([0.0, -2.0 * FAR], [whole, FAR]),
        ([0.0, FAR], [whole, FAR]),
        ([last[0] + 2.0, last[1] + 2.0], [8.0, 8.0]),
    ];
    let shot = |(origin, extent)| Shot {
        viewport: ViewportRect::new(origin, extent),
        cull: CullMode::None,
        span: [-1.0, 1.0],
        draw: RECTANGLE,
    };
    ViewportMaps {
        name: BESIDE,
        columns: COLUMNS,
        shots: shots.into_iter().map(shot).collect(),
    }
}

impl ViewportMaps {
    /// The target's size: whole rows of cells.
    fn size(&self) -> [u32; 2] {
        let rows = (self.shots.len() as u32).div_ceil(self.columns);
        [CELL * self.columns, CELL * rows]
    }

    /// The spans' buffer: each draw's two ends and its depth at both.
    fn spans(&self) -> Vec<u8> {
        (self.shots.iter())
            .flat_map(|shot| [shot.span[0], shot.span[1], DEPTH, DEPTH])
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    /// The pass's pipeline.
    fn pipeline(colors: &[Option<ColorState>]) -> RenderPipelineSpec<'_> {
        RenderPipelineSpec::new(SPAN, POSITION, colors)
    }

    /// The pass's steps: each draw through its viewport, cut to its cell.
    fn steps(&self, state: Handle, spans: Handle) -> Vec<RenderStep> {
        let mut steps = vec![RenderStep::Pipeline(state)];
        let side = u64::from(CELL);
        for (at, shot) in self.shots.iter().enumerate() {
            let [x, y] = cell(at, self.columns).map(u64::from);
            steps.extend([
                RenderStep::Viewport(shot.viewport),
                RenderStep::Scissor(ScissorBox::new(x, y, side, side)),
                RenderStep::Cull(shot.cull),
                RenderStep::VertexBuffer {
                    buffer: spans,
                    offset: at as u64 * SPAN_STRIDE,
                    index: 0,
                },
                shot.draw.clone(),
            ]);
        }
        steps
    }
}

impl Case for ViewportMaps {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn record_runs(&self) -> u32 {
        RUNS
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture::new(FIXTURE);
        fixture.shaders(&[&format!("{SPAN}+{POSITION}")])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let text = |name: &str, extension| {
            Ok::<_, String>(Input {
                name: name.to_owned(),
                digest: Digest::sha256(fixture.text(extension)?.as_bytes()),
            })
        };
        // The pass's own words carry every viewport by its bits; a handle's number is a side's
        // own, so a placeholder stands in for each.
        let placeholder = Handle(0);
        let clear = [f64::from(CLEAR); 4];
        let pass = RenderPass::clearing(vec![PassColor::cleared(placeholder, clear)])
            .drawing(self.steps(placeholder, placeholder));
        let colors = [Some(ColorState::new(FORMAT))];
        Ok(vec![
            text("air", RUNTIME_TEXT)?,
            text("air-typed", METAL_TEXT)?,
            Input::bytes("render-pipeline", &Self::pipeline(&colors).words()),
            Input::bytes("target", &target_spec(self.size()).words()),
            Input::bytes("buffer:spans", &self.spans()),
            Input::bytes("pass", &pass.words()),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: crate::case::Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let colors = [Some(ColorState::new(FORMAT))];
        let state = made(
            sites,
            "render-pipeline",
            side.render_pipeline(library, &Self::pipeline(&colors)),
        )?;
        let size = self.size();
        let target = made(sites, "target", side.target(&target_spec(size)))?;
        let spans = made(sites, "buffer:spans", side.buffer(&self.spans()))?;
        let read_back = made(
            sites,
            "buffer:read-back",
            side.zeroed_buffer(plane(size) as usize),
        )?;
        let work = work(target, read_back, size, self.steps(state, spans));
        drawn(side, sites, &work, read_back, size)
    }
}

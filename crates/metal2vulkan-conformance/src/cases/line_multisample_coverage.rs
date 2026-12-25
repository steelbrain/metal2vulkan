//! How many of each pixel's samples a line covers in a pass of four samples, and, in three more
//! cases, in passes of one, two and four ([`LineCoverage`]).
//!
//! Apple's headers do not say how Metal rasterizes a line into a multisampled target. Vulkan
//! describes three rules for a line of width 1. Bresenham's (vkspec 34.11.2) draws the pixels whose
//! diamond the line exits and covers **every** sample of each, so a pixel holds 0 or 4 samples of 4
//! whatever the sample count. The rectangle (34.11.1, `RECTANGULAR`) and the non-strict
//! parallelogram (34.11.1, "Non strict lines") cover the samples inside a shape around the segment,
//! so a pixel the shape crosses in part holds some of its samples. The runtime asks for Bresenham's
//! mode at one sample a pixel, and for the device's default rule at more (`metal2vulkan-runtime`'s
//! `render.rs`; under alpha to coverage or alpha to one at any count). These cases record which
//! answer is Metal's.
//!
//! # The draws
//!
//! Three draws, each in a pass of its own on a target of its own: an 8 by 8 `RGBA8Unorm` texture of
//! four samples, cleared to 0, stored and resolved (`StoreAndMultisampleResolve`) into its own 8 by
//! 8 single-sample `RGBA8Unorm` texture. Each is one `drawPrimitives:` of `MTLPrimitiveTypeLine`,
//! two vertices, through the owned fixture `tob_renders`: `tob_triangle` places vertex `vid` at the
//! clip-space `float2` its vertex buffer holds at `vid`, and `tob_solid` returns the `float4` its
//! fragment buffer holds, `(0, 0, 0, 1)` here. The pipeline enables no blending, no alpha to
//! coverage and no alpha to one.
//!
//! The endpoints, in pixels from the target's top-left corner (`x` right, `y` down), and in clip
//! space (`x / 4 - 1`, `1 - y / 4`, each exact in `f32`):
//!
//! | draw | from | to | clip from | clip to |
//! |---|---|---|---|---|
//! | `diagonal` | (0.5, 0.5) | (7.5, 6.0) | (-0.875, 0.875) | (0.875, -0.5) |
//! | `horizontal` | (0.5, 4.25) | (7.5, 4.25) | (-0.875, -0.0625) | (0.875, -0.0625) |
//! | `vertical` | (3.25, 0.5) | (3.25, 7.5) | (-0.1875, 0.875) | (-0.1875, -0.875) |
//!
//! No sample of Vulkan's four standard positions lies on an edge of any line's rectangle or
//! parallelogram (`tests::no_standard_sample_lies_on_an_edge`), so neither sample rule meets a tie
//! here. Under Bresenham's rule a line on a pixel row's boundary would run through the corners of
//! that row's diamonds, a tie a device breaks by its own rule, so the horizontal runs a quarter
//! pixel into row 4: a rectangle of width 1 then holds `y` in `[3.75, 4.75]`, three of row 4's
//! standard samples and one of row 3's, where Bresenham's rule draws row 4 whole and row 3 not at
//! all. The vertical runs a quarter pixel into column 3 for the same reason along `x`. The
//! diagonal's slope is 11/14, not 45 degrees, so it has one major axis; its end (7.5, 6.0) is the
//! corner two diamonds of column 7 share, which Vulkan's perturbation of the endpoints settles:
//! the perturbed end lies in neither, so Bresenham's rule draws no pixel of column 7.
//!
//! # The observable
//!
//! Each draw's answer is an 8 by 8 table, one `u8` a pixel, row by row from the top: the samples of
//! four the line covered, `k = round(alpha * 4)` of the resolved texel's alpha, since a covered
//! sample holds alpha 1 and an uncovered one the clear's 0. The table is compared exactly. The
//! resolved bytes themselves are not compared: two samples of four resolve halfway between two
//! codes, and that rounding is the device's own (`device-rounded-resolve`), which is not this
//! case's question.
//!
//! # What the recording settles
//!
//! Metal's own, from the committed recording on an Apple M3 Max under macOS 27.0.1, three runs
//! folding into one outcome. The samples of four each pixel holds, row 0 at the top:
//!
//! ```text
//! diagonal          horizontal        vertical
//! 2 1 0 0 0 0 0 0   0 0 0 0 0 0 0 0   0 0 0 2 0 0 0 0
//! 0 3 2 0 0 0 0 0   0 0 0 0 0 0 0 0   0 0 1 3 0 0 0 0
//! 0 0 2 2 0 0 0 0   0 0 0 0 0 0 0 0   0 0 1 3 0 0 0 0
//! 0 0 0 2 3 0 0 0   1 1 1 1 1 1 1 0   0 0 1 3 0 0 0 0
//! 0 0 0 0 1 4 2 0   1 3 3 3 3 3 3 2   0 0 1 3 0 0 0 0
//! 0 0 0 0 0 0 2 1   0 0 0 0 0 0 0 0   0 0 1 3 0 0 0 0
//! 0 0 0 0 0 0 0 1   0 0 0 0 0 0 0 0   0 0 1 3 0 0 0 0
//! 0 0 0 0 0 0 0 0   0 0 0 0 0 0 0 0   0 0 1 1 0 0 0 0
//! ```
//!
//! **Metal covers samples, not whole pixels: those inside the line's parallelogram.** Every count
//! of the three tables is the number of Vulkan's four standard sample positions inside the
//! parallelogram Vulkan describes for a non-strict line of width 1 (34.11.1, "Non strict lines"):
//! along the major axis strictly between the two endpoints, and along the minor axis less than half
//! a pixel from the segment (`tests::metal_covers_the_samples_inside_the_lines_parallelogram`).
//! For the horizontal and the vertical that parallelogram is the line's rectangle. For the diagonal
//! it is not: the rectangle of width 1 would hold 36 samples and differ from Metal's table at 8
//! pixels, where the parallelogram holds Metal's 28.
//!
//! Vulkan names no line mode for Metal's parallelogram: `RECTANGULAR` is the rectangle and
//! `BRESENHAM` whole pixels, and `DEFAULT`, the runtime's at more than one sample, draws the
//! rectangle where the device's `strictLines` is true and a shape of the driver's own near it
//! where it is false. Bresenham's whole pixels would differ from the three tables at 13, 15 and 15
//! pixels. What each device's default draws, and where it differs, is the known-gaps ledger's.
//!
//! # One, two and four samples
//!
//! Each of these cases draws four lines, `level`, `upright`, `shallow` and `steep`, at width 1, and
//! the two slanted ones and the level one again at width 3 (Apple's `setLineWidth:` SPI), into
//! targets of its one sample count, a case a count because a device need not have two samples. At
//! one sample the runtime draws by Bresenham's rule.
//!
//! # Nothing here can fault a GPU
//!
//! At most seven passes a case, one draw of two vertices a pass, 8 by 8 targets, no loop in the
//! fixture, and every endpoint inside its target.

use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// The case's name.
pub const NAME: &str = "line-multisample-coverage";

/// The owned fixture the vertex and fragment functions come from.
const FIXTURE: &str = "tob_renders";

/// `tob_triangle`: vertex `vid` at the clip-space point its buffer holds at `vid`.
const VERTEX: &str = "tob_triangle";

/// `tob_solid`: the `float4` a fragment buffer holds, unchanged.
const FRAGMENT: &str = "tob_solid";

/// The format of the multisampled target and of the texture it resolves into.
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// Bytes one texel of [`FORMAT`] takes.
const TEXEL: u32 = 4;

/// The targets' size.
const SIZE: [u32; 2] = [8, 8];

/// The multisampled target's samples.
const SAMPLES: u32 = 4;

/// The colour every draw stores: opaque black, so a covered sample's alpha is 1.
const COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// How far apart the lines' endpoint pairs lie in the points buffer: two `float2`s, which is the
/// granularity every render case of the suite binds a `constant` buffer at.
const POINT_STRIDE: u64 = 16;

/// The three lines, each a site's name and its endpoints in pixels from the target's top-left
/// corner, `y` down.
const LINES: [(&str, [[f32; 2]; 2]); 3] = [
    ("diagonal", [[0.5, 0.5], [7.5, 6.0]]),
    ("horizontal", [[0.5, 4.25], [7.5, 4.25]]),
    ("vertical", [[3.25, 0.5], [3.25, 7.5]]),
];

/// The cases of one sample count each: their names and counts.
const COUNTS: [(&str, u32); 3] = [
    ("line-coverage-one-sample", 1),
    ("line-coverage-two-samples", 2),
    ("line-coverage-four-samples", 4),
];

/// Those cases' lines: each a site's name, its width and its endpoints in pixels, as
/// [`LINES`]'.
const WIDTHS: [(&str, f32, [[f32; 2]; 2]); 7] = [
    ("level", 1.0, [[0.5625, 4.1875], [7.4375, 4.1875]]),
    ("upright", 1.0, [[3.1875, 0.5625], [3.1875, 7.4375]]),
    ("shallow", 1.0, [[0.5625, 1.1875], [7.4375, 3.4375]]),
    ("steep", 1.0, [[1.1875, 0.5625], [4.9375, 7.4375]]),
    ("level-wide", 3.0, [[0.5625, 4.1875], [7.4375, 4.1875]]),
    ("shallow-wide", 3.0, [[0.5625, 2.1875], [7.4375, 4.4375]]),
    ("steep-wide", 3.0, [[2.1875, 0.5625], [5.9375, 7.4375]]),
];

/// The clip-space point of the pixel position `[x, y]`: `x / 4 - 1` and `1 - y / 4` over
/// [`SIZE`], each exact in `f32` for every endpoint of [`LINES`].
fn clip([x, y]: [f32; 2]) -> [f32; 2] {
    [
        x * 2.0 / SIZE[0] as f32 - 1.0,
        1.0 - y * 2.0 / SIZE[1] as f32,
    ]
}

/// The points buffer: each of `lines`' two clip-space endpoints, one line every [`POINT_STRIDE`]
/// bytes.
fn points(lines: impl IntoIterator<Item = [[f32; 2]; 2]>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for ends in lines {
        let start = bytes.len();
        for end in ends {
            bytes.extend(clip(end).iter().flat_map(|axis| axis.to_le_bytes()));
        }
        bytes.resize(start + POINT_STRIDE as usize, 0);
    }
    bytes
}

/// The colour buffer: [`COLOR`].
fn color() -> Vec<u8> {
    COLOR
        .iter()
        .flat_map(|channel| channel.to_le_bytes())
        .collect()
}

/// The one colour state, of [`FORMAT`].
fn colors() -> [Option<ColorState>; 1] {
    [Some(ColorState::new(FORMAT))]
}

/// The pipeline: the line's vertices and the solid colour, at `samples`.
fn pipeline(colors: &[Option<ColorState>], samples: u32) -> RenderPipelineSpec<'_> {
    let plain = RenderPipelineSpec::new(VERTEX, FRAGMENT, colors);
    match samples {
        1 => plain,
        _ => plain.multisampled(samples),
    }
}

/// The target of `samples` a line renders into.
fn target_spec(samples: u32) -> TargetSpec {
    let plain = TargetSpec::plain(FORMAT, SIZE);
    match samples {
        1 => plain,
        _ => plain.multisampled(samples),
    }
}

/// The single-sample texture a target resolves into, which the read-back copies.
fn resolve_spec() -> TargetSpec {
    TargetSpec::plain(FORMAT, SIZE)
}

/// Bytes one resolved texture's level 0 takes.
fn plane() -> u32 {
    TEXEL * SIZE[0] * SIZE[1]
}

/// The pass of the line `at`: its target cleared to zero, stored and resolved into `resolve`, and
/// its one draw.
fn pass(at: usize, target: Handle, resolve: Handle, held: &Held) -> RenderPass {
    RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4]).resolving(resolve)]).drawing(
        vec![
            RenderStep::Pipeline(held.pipeline),
            RenderStep::VertexBuffer {
                buffer: held.points,
                offset: at as u64 * POINT_STRIDE,
                index: 0,
            },
            RenderStep::fragment_buffer(held.color, 0),
            RenderStep::Draw {
                primitive: PrimitiveType::Line,
                first: 0,
                count: 2,
                instances: 1,
            },
        ],
    )
}

/// What every pass binds.
struct Held {
    pipeline: Handle,
    points: Handle,
    color: Handle,
}

impl Held {
    /// The set an input fingerprint is taken over: a side's handle numbers are its own and none of
    /// them reaches the words, so any set states the same passes.
    const fn fingerprint() -> Self {
        Self {
            pipeline: Handle(0),
            points: Handle(0),
            color: Handle(0),
        }
    }
}

/// The samples of `samples` a resolved texel's alpha comes to, to the nearest whole sample: a
/// resolve averages the covered samples' alpha of 1 with the others' 0, so `k` samples of four
/// resolve to `k * 255 / 4`, which the device rounds either way where it is not a whole code.
fn covered(texel: &[u8], samples: u32) -> u8 {
    let alpha = u32::from(texel.get(3).copied().unwrap_or(0));
    ((alpha * samples + 127) / 255) as u8
}

/// One draw's table: [`covered`] of each texel of a resolved level 0, row by row.
fn table(texels: &[u8], samples: u32) -> Vec<u8> {
    (texels.chunks(TEXEL as usize))
        .map(|texel| covered(texel, samples))
        .collect()
}

/// The layout a table is read under: one `u8` a pixel, a row of the layout a row of pixels, so a
/// diff names the pixel whose count moved.
fn table_layout() -> ByteLayout {
    let [width, height] = SIZE;
    ByteLayout::rows(height, Element::U8, width, width, Gaps::Ignored)
}

/// The shader reference both texts of the fixture give.
fn shader_refs() -> Result<Vec<ShaderRef>, String> {
    let fixture = Fixture::new(FIXTURE);
    fixture.shaders(&[&format!("{VERTEX}+{FRAGMENT}")])
}

/// A line into a target of four samples, three times: what each pixel's samples hold after the
/// resolve.
pub struct LineMultisampleCoverage;

impl Case for LineMultisampleCoverage {
    fn name(&self) -> &'static str {
        NAME
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let states = colors();
        let mut inputs = fixture.inputs()?;
        inputs.extend([
            Input::bytes("render-pipeline", &pipeline(&states, SAMPLES).words()),
            Input::bytes("target", &target_spec(SAMPLES).words()),
            Input::bytes("resolve", &resolve_spec().words()),
            Input::bytes("buffer:points", &points(LINES.map(|(_, ends)| ends))),
            Input::bytes("buffer:color", &color()),
        ]);
        // Each pass's own words, which carry its draw and its resolving store; a handle's number is
        // a side's own, so placeholders stand in.
        let held = Held::fingerprint();
        for (at, (name, _)) in LINES.iter().enumerate() {
            inputs.push(Input::bytes(
                format!("pass:{name}"),
                &pass(at, Handle(0), Handle(0), &held).words(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        let states = colors();
        let held = Held {
            pipeline: made(
                sites,
                "render-pipeline",
                side.render_pipeline(library, &pipeline(&states, SAMPLES)),
            )?,
            points: made(
                sites,
                "buffer:points",
                side.buffer(&points(LINES.map(|(_, ends)| ends))),
            )?,
            color: made(sites, "buffer:color", side.buffer(&color()))?,
        };
        let read_back = made(
            sites,
            "buffer:read-back",
            side.zeroed_buffer(LINES.len() * plane() as usize),
        )?;

        // A fresh target and a fresh resolve texture a line, each read back into its own plane of
        // the read-back buffer, so no table holds another draw's samples.
        let mut work = Vec::new();
        for (at, (name, _)) in LINES.iter().enumerate() {
            let target = made(
                sites,
                &format!("target:{name}"),
                side.target(&target_spec(SAMPLES)),
            )?;
            let resolve = made(
                sites,
                &format!("resolve:{name}"),
                side.target(&resolve_spec()),
            )?;
            work.push(RenderWork::Pass(pass(at, target, resolve, &held)));
            work.push(RenderWork::ReadTexture {
                texture: resolve,
                into: read_back,
                offset: at as u64 * u64::from(plane()),
                row_pitch: TEXEL * SIZE[0],
                size: SIZE,
                at: ReadAt::BASE,
                plane: Plane::Whole,
            });
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;

        let mut pieces = Node::branch("pieces", Vec::new());
        for (at, (name, _)) in LINES.iter().enumerate() {
            for (which, what) in ["pass", "read"].iter().enumerate() {
                let refused = outcome.refused.get(2 * at + which).and_then(Option::as_ref);
                pieces = pieces.with(Node::leaf(
                    format!("{name}/{what}"),
                    Observed::value(match refused {
                        Some(failure) => failure.recorded(),
                        None => Value::ok(Value::Absent),
                    }),
                ));
            }
        }
        sites.push(pieces);
        if let Some(failure) = outcome.refused.iter().flatten().next() {
            return Err(Abort {
                at: "pieces".to_owned(),
                failure: failure.clone(),
            });
        }

        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, LINES.len() * plane() as usize),
            |_| Value::Absent,
        )?;
        for (at, (name, _)) in LINES.iter().enumerate() {
            let first = at * plane() as usize;
            let texels = &bytes[first..first + plane() as usize];
            sites.push(Node::branch(*name, Vec::new()).with(Node::leaf(
                "coverage",
                Observed::bytes(table(texels, SAMPLES), table_layout()),
            )));
        }
        Ok(())
    }
}

/// Level, upright and slanted lines (`WIDTHS`), of one pixel's width and of three, into targets
/// of `samples`: what each pixel's samples hold.
pub struct LineCoverage {
    name: &'static str,
    samples: u32,
}

impl LineCoverage {
    /// The pass of the line `at`: its target cleared to zero, resolved into `resolve` where it has
    /// more samples than one, its line at its width.
    fn pass(&self, at: usize, target: Handle, resolve: Handle, held: &Held) -> RenderPass {
        let color = PassColor::cleared(target, [0.0; 4]);
        let color = match self.samples {
            1 => color,
            _ => color.resolving(resolve),
        };
        let (_, width, _) = WIDTHS[at];
        RenderPass::clearing(vec![color]).drawing(vec![
            RenderStep::Pipeline(held.pipeline),
            RenderStep::LineWidth {
                bits: width.to_bits(),
            },
            RenderStep::VertexBuffer {
                buffer: held.points,
                offset: at as u64 * POINT_STRIDE,
                index: 0,
            },
            RenderStep::fragment_buffer(held.color, 0),
            RenderStep::Draw {
                primitive: PrimitiveType::Line,
                first: 0,
                count: 2,
                instances: 1,
            },
        ])
    }
}

impl Case for LineCoverage {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let states = colors();
        let points = points(WIDTHS.map(|(.., ends)| ends));
        let mut inputs = fixture.inputs()?;
        inputs.extend([
            Input::bytes("render-pipeline", &pipeline(&states, self.samples).words()),
            Input::bytes("target", &target_spec(self.samples).words()),
            Input::bytes("resolve", &resolve_spec().words()),
            Input::bytes("buffer:points", &points),
            Input::bytes("buffer:color", &color()),
        ]);
        let held = Held::fingerprint();
        for (at, (name, ..)) in WIDTHS.iter().enumerate() {
            inputs.push(Input::bytes(
                format!("pass:{name}"),
                &self.pass(at, Handle(0), Handle(0), &held).words(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        let states = colors();
        let points = points(WIDTHS.map(|(.., ends)| ends));
        let held = Held {
            pipeline: made(
                sites,
                "render-pipeline",
                side.render_pipeline(library, &pipeline(&states, self.samples)),
            )?,
            points: made(sites, "buffer:points", side.buffer(&points))?,
            color: made(sites, "buffer:color", side.buffer(&color()))?,
        };
        let read_back = made(
            sites,
            "buffer:read-back",
            side.zeroed_buffer(WIDTHS.len() * plane() as usize),
        )?;
        let mut work = Vec::new();
        for (at, (name, ..)) in WIDTHS.iter().enumerate() {
            let target = side.target(&target_spec(self.samples));
            let target = made(sites, &format!("target:{name}"), target)?;
            let resolve = match self.samples {
                1 => target,
                _ => {
                    let resolve = side.target(&resolve_spec());
                    made(sites, &format!("resolve:{name}"), resolve)?
                }
            };
            work.push(RenderWork::Pass(self.pass(at, target, resolve, &held)));
            work.push(RenderWork::ReadTexture {
                texture: resolve,
                into: read_back,
                offset: at as u64 * u64::from(plane()),
                row_pitch: TEXEL * SIZE[0],
                size: SIZE,
                at: ReadAt::BASE,
                plane: Plane::Whole,
            });
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        if let Some(failure) = outcome.refused.iter().flatten().next() {
            return Err(Abort {
                at: "render".to_owned(),
                failure: failure.clone(),
            });
        }
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, WIDTHS.len() * plane() as usize),
            |_| Value::Absent,
        )?;
        for ((name, ..), texels) in WIDTHS.iter().zip(bytes.chunks(plane() as usize)) {
            sites.push(Node::branch(*name, Vec::new()).with(Node::leaf(
                "coverage",
                Observed::bytes(table(texels, self.samples), table_layout()),
            )));
        }
        Ok(())
    }
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    let mut cases: Vec<Box<dyn Case>> = vec![Box::new(LineMultisampleCoverage)];
    for (name, samples) in COUNTS {
        cases.push(Box::new(LineCoverage { name, samples }));
    }
    cases
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vulkan's standard positions of four samples, in a pixel from its top-left corner (vkspec,
    /// Standard Sample Locations).
    const STANDARD: [[f64; 2]; 4] = [
        [0.375, 0.125],
        [0.875, 0.375],
        [0.125, 0.625],
        [0.625, 0.875],
    ];

    /// Every endpoint lies inside the target, and its clip-space point maps back to it exactly, so
    /// the endpoints the doc comment states are the ones the draws use.
    #[test]
    fn every_endpoint_lies_inside_the_target_and_converts_exactly() {
        for (name, ends) in LINES {
            for [x, y] in ends {
                assert!(
                    x > 0.0 && x < SIZE[0] as f32 && y > 0.0 && y < SIZE[1] as f32,
                    "{name}'s endpoint ({x}, {y}) is inside the target"
                );
                let [cx, cy] = clip([x, y]);
                assert_eq!((cx + 1.0) * SIZE[0] as f32 / 2.0, x, "{name}'s x");
                assert_eq!((1.0 - cy) * SIZE[1] as f32 / 2.0, y, "{name}'s y");
            }
        }
    }

    /// No line runs at 45 degrees, so each has one major axis under Bresenham's rule.
    #[test]
    fn every_line_has_one_major_axis() {
        for (name, [[x0, y0], [x1, y1]]) in LINES {
            assert_ne!((x1 - x0).abs(), (y1 - y0).abs(), "{name}'s slope");
        }
    }

    /// Where a point lies against a shape whose inside is where every one of its conditions
    /// `(low, value, high)` holds `low < value < high`.
    #[derive(Debug, PartialEq)]
    enum Place {
        Inside,
        Outside,
        /// On an edge: a tie, which a device breaks by its own rule.
        Edge,
    }

    /// The [`Place`] the conditions `conditions` give.
    fn place(conditions: [(f64, f64, f64); 2]) -> Place {
        if conditions
            .iter()
            .any(|&(low, value, high)| value == low || value == high)
        {
            Place::Edge
        } else if conditions
            .iter()
            .all(|&(low, value, high)| low < value && value < high)
        {
            Place::Inside
        } else {
            Place::Outside
        }
    }

    /// The line `[a, b]` in `f64`: its start and its run.
    fn line([a, b]: [[f32; 2]; 2]) -> ([f64; 2], [f64; 2]) {
        let start = a.map(f64::from);
        (
            start,
            [f64::from(b[0]) - start[0], f64::from(b[1]) - start[1]],
        )
    }

    /// Where `point` lies against the rectangle of width 1 centred on the line (vkspec 34.11.1,
    /// `RECTANGULAR`): between the perpendiculars through the endpoints, and less than half a pixel
    /// from the segment. Squared and scaled, so exact in `f64` for this case's dyadic coordinates.
    fn rectangle(ends: [[f32; 2]; 2], point: [f64; 2]) -> Place {
        let ([ax, ay], [dx, dy]) = line(ends);
        let [rx, ry] = [point[0] - ax, point[1] - ay];
        let length = dx * dx + dy * dy;
        let across = dx * ry - dy * rx;
        place([
            (0.0, dx * rx + dy * ry, length),
            (-1.0, 4.0 * across * across, length),
        ])
    }

    /// Where `point` lies against the parallelogram of a non-strict line of width 1 (vkspec
    /// 34.11.1, "Non strict lines"): along the major axis (`x` where the runs are equal) between
    /// the two endpoints, and along the minor axis less than half a pixel from the segment.
    fn parallelogram(ends: [[f32; 2]; 2], point: [f64; 2]) -> Place {
        let (start, run) = line(ends);
        let (major, minor) = if run[0].abs() >= run[1].abs() {
            (0, 1)
        } else {
            (1, 0)
        };
        let r = [point[0] - start[0], point[1] - start[1]];
        let extent = run[major] * run[major];
        let across = r[minor] * run[major] - r[major] * run[minor];
        place([
            (0.0, r[major] * run[major], extent),
            (-1.0, 4.0 * across * across, extent),
        ])
    }

    /// The four standard sample points of each pixel, the pixels row by row from the top.
    fn pixels() -> Vec<[[f64; 2]; 4]> {
        let mut all = Vec::new();
        for py in 0..SIZE[1] {
            for px in 0..SIZE[0] {
                all.push(STANDARD.map(|[sx, sy]| [f64::from(px) + sx, f64::from(py) + sy]));
            }
        }
        all
    }

    /// The table a shape gives a line: the standard samples of each pixel inside it.
    fn table_of(shape: impl Fn([f64; 2]) -> Place) -> Vec<u8> {
        pixels()
            .iter()
            .map(|samples| {
                samples
                    .iter()
                    .filter(|at| shape(**at) == Place::Inside)
                    .count() as u8
            })
            .collect()
    }

    /// **No standard sample lies on an edge of a line's rectangle or of its parallelogram**. Each
    /// such sample would be a tie of that rule, which a device breaks by its own rule, and the
    /// recording would hold that device's tie-break rather than Metal's rule.
    #[test]
    fn no_standard_sample_lies_on_an_edge() {
        for (name, ends) in LINES {
            for (at, samples) in pixels().iter().enumerate() {
                for point in samples {
                    assert_ne!(
                        rectangle(ends, *point),
                        Place::Edge,
                        "{name}: {point:?} of pixel {at} is on the rectangle's edge"
                    );
                    assert_ne!(
                        parallelogram(ends, *point),
                        Place::Edge,
                        "{name}: {point:?} of pixel {at} is on the parallelogram's edge"
                    );
                }
            }
        }
    }

    /// The table the recording holds for the line `name`.
    fn recorded(name: &str) -> Vec<u8> {
        let recording = crate::recording::read(NAME).expect("the recording");
        for answer in &recording.answers {
            for outcome in &answer.outcomes {
                let node = outcome
                    .transcript
                    .root
                    .child(name)
                    .and_then(|line| line.child("coverage"))
                    .expect("the line's coverage");
                if let Value::Bytes(bytes) = &node.observed.value {
                    return bytes.clone();
                }
            }
        }
        panic!("the recorded table of {name}");
    }

    /// **Metal covers the standard samples inside each line's parallelogram**, every count of all
    /// three recorded tables, and the rectangle of width 1 is a different answer: it gives the
    /// horizontal's and the vertical's tables, which are the parallelogram's too, and differs from
    /// the diagonal's at 8 pixels.
    #[test]
    fn metal_covers_the_samples_inside_the_lines_parallelogram() {
        for (name, ends) in LINES {
            let metal = recorded(name);
            assert_eq!(
                table_of(|point| parallelogram(ends, point)),
                metal,
                "{name}: the parallelogram's table"
            );
            let boxed = table_of(|point| rectangle(ends, point));
            let differ = boxed
                .iter()
                .zip(&metal)
                .filter(|(ours, theirs)| ours != theirs)
                .count();
            let expected = match name {
                "diagonal" => 8,
                _ => 0,
            };
            assert_eq!(
                differ, expected,
                "{name}: pixels where the rectangle differs"
            );
        }
    }

    /// The sample positions of each count of [`COUNTS`], in a pixel from its top-left
    /// corner (vkspec, Standard Sample Locations).
    fn positions(samples: u32) -> Vec<[f64; 2]> {
        match samples {
            1 => vec![[0.5, 0.5]],
            2 => vec![[0.75, 0.75], [0.25, 0.25]],
            _ => STANDARD.to_vec(),
        }
    }

    /// No sample of [`COUNTS`] lies on an edge of a line's parallelogram of its width, which a
    /// device would settle by its own rule, and every endpoint lies inside the target and converts
    /// exactly.
    #[test]
    fn no_sample_of_any_count_lies_on_an_edge() {
        for (name, width, ends) in WIDTHS {
            for [x, y] in ends {
                assert!(x > 0.0 && x < SIZE[0] as f32 && y > 0.0 && y < SIZE[1] as f32);
                let [cx, cy] = clip([x, y]);
                assert_eq!((cx + 1.0) * SIZE[0] as f32 / 2.0, x, "{name}'s x");
                assert_eq!((1.0 - cy) * SIZE[1] as f32 / 2.0, y, "{name}'s y");
            }
            let ([ax, ay], [dx, dy]) = line(ends);
            for at in 0..SIZE[0] * SIZE[1] {
                let pixel = [f64::from(at % SIZE[0]), f64::from(at / SIZE[0])];
                for [sx, sy] in COUNTS.into_iter().flat_map(|(_, count)| positions(count)) {
                    let [rx, ry] = [pixel[0] + sx - ax, pixel[1] + sy - ay];
                    let (along, run, across) = match dx.abs() >= dy.abs() {
                        true => (rx, dx, ry * dx - rx * dy),
                        false => (ry, dy, rx * dy - ry * dx),
                    };
                    assert!(along != 0.0 && along != run, "{name}: an end at pixel {at}");
                    let half = f64::from(width) * run.abs() / 2.0;
                    assert_ne!(across.abs(), half, "{name}: a side at pixel {at}");
                }
            }
        }
    }

    /// A resolved alpha reads as the nearest whole sample, whichever way the device rounded a
    /// count that is not a whole code.
    #[test]
    fn a_resolved_alpha_reads_as_its_samples() {
        for (alpha, samples) in [
            (0, 0),
            (63, 1),
            (64, 1),
            (127, 2),
            (128, 2),
            (191, 3),
            (192, 3),
            (255, 4),
        ] {
            assert_eq!(
                covered(&[0, 0, 0, alpha], SAMPLES),
                samples,
                "alpha {alpha}"
            );
        }
    }
}

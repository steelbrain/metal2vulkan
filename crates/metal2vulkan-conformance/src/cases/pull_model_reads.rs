//! Metal's pull-model interpolation: what a fragment function reads of an `interpolant` where it
//! says it reads it.
//!
//! | case | what it asks |
//! |---|---|
//! | `pull-model-places` | `interpolate_at_center`, `interpolate_at_centroid`, `interpolate_at_sample` at each sample and `interpolate_at_offset` at four offsets, of `float4`, `float2`, `float`, `half4` and `half` inputs, with perspective and without, at one sample and at four |
//! | `pull-model-in-a-branch` | a read at an offset, at a constant sample and at a sample found at run time, past a return the pixel's horizontal neighbour takes |
//!
//! The first case's full-screen triangle hands each vertex its own place in the target as the
//! value, two `RGBA8Unorm` codes a sixteenth of a pixel, so a read without perspective is a whole
//! number of codes that names the place it was read at. The vertices of the reads at the center, at
//! the centroid and without perspective have a `w` of 1, 3.75 and 3.25: one with perspective is
//! then a number of codes that is not near a half (`tests::no_read_is_near_a_rounding`), and
//! nothing rests on the last bits of a device's interpolation. The other rows' vertices have a `w`
//! of 1: with another, a read with perspective at a sample or an offset is the device's own, which
//! may extrapolate the center's value along the quad's derivatives. At four samples each pixel's
//! samples hold one value, which the resolve keeps. The triangle covers every pixel whole and no
//! edge of it touches one, so a centroid is the centre. The viewport is wider than the target, so
//! that the triangle lies inside it and no device clips it into others.
//!
//! The second case's function rounds its reads to sixteenths itself and packs them into whole
//! numbers. Its draw keeps to pixels whose run-time index is a sample of the pipeline.
//!
//! The offsets are multiples of a sixteenth inside the pixel, Metal's own from its upper-left
//! corner. Nothing here can fault a GPU: one triangle a pass over 4 by 4 targets, no loop.

use crate::allowance::Allowance;
use crate::case::{made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, Dispatch, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, StageFunction, TargetSpec, ViewportRect,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites};
use metal2vulkan::metal::PixelFormat;

use super::extended_range_targets::{fixture_inputs, program};

/// The owned fixtures.
const READS: &str = "pull_model_interpolants";
const BRANCH: &str = "pull_model_divergent";
const VERTEX: &str = "pm_place";
const BRANCH_FRAGMENT: &str = "pmd_branch_reads";
const KERNEL: &str = "pm_read_samples";

/// Every target's side.
const SIDE: u32 = 4;

/// The two sample counts.
const COUNTS: [u32; 2] = [1, 4];

/// The viewport's side and the triangle's two short sides, in pixels: the long one lies past every
/// pixel of the target, and no vertex lies outside the viewport.
const REACH: f32 = 10.0;

/// The triangle in clip space before its `w`, each vertex's `w`, and its place in pixels.
const VERTICES: [([f32; 2], f32, [f32; 2]); 3] = [
    ([-1.0, 1.0], 1.0, [0.0, 0.0]),
    ([1.0, 1.0], 3.75, [REACH, 0.0]),
    ([-1.0, -1.0], 3.25, [0.0, REACH]),
];

/// A form a fragment function reads.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Sample(u32),
    Offset([f32; 2]),
}

/// One pass: its function, its attachments, and the buffers it is given.
struct Row {
    name: &'static str,
    fragment: &'static str,
    attachments: usize,
    arguments: &'static [Form],
}

const OFFSETS: [[f32; 2]; 4] = [[0.25, 0.75], [0.5, 0.5], [0.0, 0.9375], [0.875, 0.125]];

const fn row(
    name: &'static str,
    fragment: &'static str,
    attachments: usize,
    arguments: &'static [Form],
) -> Row {
    Row {
        name,
        fragment,
        attachments,
        arguments,
    }
}

const ROWS: [Row; 13] = [
    row("center", "pm_center", 2, &[]),
    row("centroid", "pm_centroid", 2, &[]),
    row("sample-0", "pm_sample", 2, &[Form::Sample(0)]),
    row("sample-1", "pm_sample", 2, &[Form::Sample(1)]),
    row("sample-2", "pm_sample", 2, &[Form::Sample(2)]),
    row("sample-3", "pm_sample", 2, &[Form::Sample(3)]),
    row("offset-0", "pm_offset", 2, &[Form::Offset(OFFSETS[0])]),
    row("offset-1", "pm_offset", 2, &[Form::Offset(OFFSETS[1])]),
    row("offset-2", "pm_offset", 2, &[Form::Offset(OFFSETS[2])]),
    row("offset-3", "pm_offset", 2, &[Form::Offset(OFFSETS[3])]),
    row(
        "no-perspective",
        "pm_linear",
        2,
        &[Form::Sample(3), Form::Offset(OFFSETS[3])],
    ),
    row(
        "narrow",
        "pm_narrow",
        4,
        &[Form::Sample(1), Form::Offset(OFFSETS[0])],
    ),
    row(
        "half",
        "pm_half",
        4,
        &[Form::Sample(2), Form::Offset(OFFSETS[2])],
    ),
];

/// The value a place in the target is given, in codes.
fn codes([x, y]: [f32; 2]) -> [f32; 4] {
    [32.0 * x, 32.0 * y, 128.0 - 32.0 * x, 128.0 - 32.0 * y]
}

fn floats(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

/// `pm_place`'s positions, with each vertex's `w` or with 1.
fn positions(perspective: bool) -> Vec<u8> {
    floats(VERTICES.iter().flat_map(|&([x, y], w, _)| {
        let w = if perspective { w } else { 1.0 };
        [x * w, y * w, 0.5 * w, w]
    }))
}

/// The first case's vertex values.
fn values() -> Vec<u8> {
    floats((VERTICES.iter()).flat_map(|&(_, _, at)| codes(at).map(|code| code / 255.0)))
}

/// The second case's: each vertex's place over the target's side.
fn branch_values() -> Vec<u8> {
    floats(
        VERTICES
            .iter()
            .flat_map(|&(_, _, [x, y])| [x / 4.0, y / 4.0, 0.0, 1.0]),
    )
}

/// The viewport, and the two vertex buffers, bound inline.
fn vertices(positions: Vec<u8>, values: Vec<u8>) -> [RenderStep; 3] {
    let [positions, values] = [(positions, 0), (values, 1)]
        .map(|(bytes, index)| RenderStep::VertexBytes { bytes, index });
    let viewport = RenderStep::Viewport(ViewportRect {
        origin: [0.0; 2],
        size: [f64::from(REACH); 2],
        depth: [0.0, 1.0],
    });
    [viewport, positions, values]
}

const COLORS: [Option<ColorState>; 4] = [Some(ColorState::new(PixelFormat::RGBA8Unorm)); 4];
const BRANCH_COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(PixelFormat::RGBA32Float))];

impl Row {
    /// Whether the row's vertices have each its own `w`.
    fn perspective(&self) -> bool {
        matches!(self.fragment, "pm_center" | "pm_centroid" | "pm_linear")
    }

    fn pipeline(&self, samples: u32) -> RenderPipelineSpec<'static> {
        RenderPipelineSpec::new(VERTEX, self.fragment, &COLORS[..self.attachments])
            .multisampled(samples)
    }

    fn steps(&self, pipeline: Handle) -> Vec<RenderStep> {
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        steps.extend(vertices(positions(self.perspective()), values()));
        for (form, index) in self.arguments.iter().zip(0..) {
            let bytes = match form {
                Form::Sample(sample) => sample.to_le_bytes().to_vec(),
                Form::Offset(offset) => floats(*offset),
            };
            steps.push(RenderStep::FragmentBytes { bytes, index });
        }
        steps.push(RenderStep::triangle());
        steps
    }
}

fn target() -> TargetSpec {
    TargetSpec::plain(PixelFormat::RGBA8Unorm, [SIDE; 2])
}

fn branch_pipeline(library: Handle) -> RenderPipelineSpec<'static> {
    let fragment = StageFunction::of(library, BRANCH_FRAGMENT);
    RenderPipelineSpec::of(StageFunction::named(VERTEX), Some(fragment), &BRANCH_COLORS)
        .multisampled(COUNTS[1])
}

fn branch_target() -> TargetSpec {
    TargetSpec::read(PixelFormat::RGBA32Float, [SIDE; 2]).multisampled(COUNTS[1])
}

/// The second case's pass, over the pixels whose `x + y` is below 4 in the first two columns.
fn branch_pass(pipeline: Handle, target: Handle) -> RenderPass {
    let mut steps = vec![RenderStep::Pipeline(pipeline)];
    steps.extend(vertices(positions(false), branch_values()));
    steps.push(RenderStep::Scissor(ScissorBox::new(0, 0, 2, 3)));
    steps.push(RenderStep::triangle());
    RenderPass::clearing(vec![PassColor::cleared(target, [-1.0; 4])]).drawing(steps)
}

/// Bytes of the second case's samples: a `float4` each.
const BRANCH_BYTES: u32 = SIDE * SIDE * COUNTS[1] * 16;

/// A case of this module.
#[derive(Clone, Copy, PartialEq)]
pub enum PullModelReads {
    Places,
    Branch,
}

/// Every case of this module.
pub fn all() -> Vec<PullModelReads> {
    vec![PullModelReads::Places, PullModelReads::Branch]
}

impl PullModelReads {
    fn places(self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(READS).library(side, sites, "library")?;
        let (pitch, level) = (SIDE * 4, SIDE * SIDE * 4);
        for samples in COUNTS {
            for row in &ROWS {
                let name = format!("{samples}-samples/{}", row.name);
                let pipeline = side.render_pipeline(library, &row.pipeline(samples));
                let pipeline = made(sites, &format!("{name}/pipeline"), pipeline)?;
                let length = level as usize * row.attachments;
                let into = made(sites, &format!("{name}/buffer"), side.zeroed_buffer(length))?;
                let mut colors = Vec::new();
                let mut reads = Vec::new();
                for at in 0..row.attachments {
                    let kept = side.target(&target());
                    let kept = made(sites, &format!("{name}/target-{at}"), kept)?;
                    let color = if samples == 1 {
                        PassColor::cleared(kept, [1.0; 4])
                    } else {
                        let samples = side.target(&target().multisampled(samples));
                        let samples = made(sites, &format!("{name}/samples-{at}"), samples)?;
                        PassColor::cleared(samples, [1.0; 4]).resolving(kept)
                    };
                    colors.push(color);
                    reads.push(RenderWork::ReadTexture {
                        texture: kept,
                        into,
                        offset: u64::from(level) * at as u64,
                        row_pitch: pitch,
                        size: [SIDE; 2],
                        plane: Plane::Whole,
                        at: ReadAt::BASE,
                    });
                }
                let pass = RenderPass::clearing(colors).drawing(row.steps(pipeline));
                let mut work = vec![RenderWork::Pass(pass)];
                work.extend(reads);
                let outcome = made(sites, &format!("{name}/render"), side.render(&work))?;
                program(sites, &format!("{name}/program"), &outcome, &work);
                let bytes = side.read_buffer(into, 0, length);
                let bytes = made(sites, &format!("{name}/read-back"), bytes)?;
                for (at, held) in bytes.chunks(level as usize).enumerate() {
                    let layout = ByteLayout::image(
                        Aspect::Color,
                        [SIDE; 2],
                        Element::U8,
                        pitch,
                        pitch,
                        Gaps::Compared,
                    );
                    sites.push(Node::leaf(
                        format!("{name}/color-{at}"),
                        Observed::bytes(held.to_vec(), layout),
                    ));
                }
            }
        }
        Ok(())
    }

    fn branch(self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let reads = Fixture::new(READS).library(side, sites, "library:reads")?;
        let branch = Fixture::new(BRANCH).library(side, sites, "library:branch")?;
        let pipeline = side.render_pipeline(reads, &branch_pipeline(branch));
        let pipeline = made(sites, "pipeline", pipeline)?;
        let kernel = made(sites, "kernel", side.compute_pipeline(reads, KERNEL))?;
        let target = made(sites, "target", side.target(&branch_target()))?;
        let length = BRANCH_BYTES as usize;
        let into = made(sites, "buffer", side.zeroed_buffer(length))?;
        let work = [
            RenderWork::Pass(branch_pass(pipeline, target)),
            RenderWork::Dispatch(Dispatch {
                pipeline: kernel,
                buffers: vec![(into, 0)],
                textures: vec![target],
                grid: [SIDE, SIDE, COUNTS[1]],
                threads: [SIDE, SIDE, 1],
            }),
        ];
        let outcome = made(sites, "render", side.render(&work))?;
        program(sites, "program", &outcome, &work);
        let bytes = made(sites, "read-back", side.read_buffer(into, 0, length))?;
        let row_pitch = BRANCH_BYTES / SIDE;
        let layout = ByteLayout {
            region: Region::Buffer {
                offset: 0,
                length: u64::from(BRANCH_BYTES),
            },
            element: Element::F32,
            row_offset: 0,
            row_elements: row_pitch / 4,
            row_pitch,
            rows: SIDE,
            image_pitch: BRANCH_BYTES,
            images: 1,
            gaps: Gaps::Compared,
        };
        sites.push(Node::leaf("samples", Observed::bytes(bytes, layout)));
        Ok(())
    }
}

impl Case for PullModelReads {
    fn name(&self) -> &'static str {
        match self {
            PullModelReads::Places => "pull-model-places",
            PullModelReads::Branch => "pull-model-in-a-branch",
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every value still compares exactly.
        let mut notes = vec![
            Degradation::DeviceInterpolation,
            Degradation::DeviceInterpolationOffset,
            Degradation::ExtrapolatedInterpolation,
        ];
        if *self == PullModelReads::Places {
            notes.push(Degradation::HalfOutputFastMathBlend);
            notes.push(Degradation::MultisamplePosition);
        }
        (notes.into_iter())
            .map(|note| crate::replay::notice_allowance(note.code()))
            .collect()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture::new(READS);
        if *self == PullModelReads::Branch {
            let mut shaders = fixture.shaders(&[VERTEX, KERNEL])?;
            shaders.extend(Fixture::new(BRANCH).shaders(&[BRANCH_FRAGMENT])?);
            return Ok(shaders);
        }
        let mut entries = vec![VERTEX];
        entries.extend(ROWS.iter().map(|row| row.fragment));
        entries.dedup();
        fixture.shaders(&entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("reads", READS)?;
        if *self == PullModelReads::Branch {
            inputs.extend(fixture_inputs("branch", BRANCH)?);
            inputs.push(Input::bytes("target", &branch_target().words()));
            let pipeline = branch_pipeline(Handle(0)).words();
            inputs.push(Input::bytes("pipeline", &pipeline));
            let pass = branch_pass(Handle(0), Handle(0)).words();
            inputs.push(Input::bytes("pass", &pass));
            return Ok(inputs);
        }
        inputs.push(Input::bytes("target", &target().words()));
        for samples in COUNTS {
            for row in &ROWS {
                let mut words = row.pipeline(samples).words();
                let pass = RenderPass::clearing(Vec::new()).drawing(row.steps(Handle(0)));
                words.extend(pass.words());
                let at = format!("{samples}-samples:{}", row.name);
                inputs.push(Input::bytes(at, &words));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        match self {
            PullModelReads::Places => self.places(side, sites),
            PullModelReads::Branch => self.branch(side, sites),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;
    use crate::transcript::Value;

    /// Metal's four sample places, in pixels from the pixel's upper-left corner.
    const PLACES: [[f32; 2]; 4] = [
        [0.375, 0.125],
        [0.875, 0.375],
        [0.125, 0.625],
        [0.625, 0.875],
    ];

    const CENTER: Form = Form::Offset([0.5; 2]);

    fn place(form: Form, samples: u32) -> [f32; 2] {
        match form {
            Form::Sample(sample) if samples == 4 => PLACES[sample as usize],
            Form::Offset(offset) => offset,
            _ => [0.5; 2],
        }
    }

    /// The codes read at `at`, in pixels, with perspective or without.
    fn read(at: [f32; 2], perspective: bool) -> [f64; 4] {
        // The triangle's barycentrics: 0 at (0, 0), 1 right of it, 2 below it.
        let one = f64::from(at[0]) / f64::from(REACH);
        let two = f64::from(at[1]) / f64::from(REACH);
        let weights = [1.0 - one - two, one, two];
        let weigh = |lane: usize| {
            let (mut over, mut under) = (0.0, 0.0);
            for (weight, &(_, w, corner)) in weights.iter().zip(&VERTICES) {
                let w = if perspective { f64::from(w) } else { 1.0 };
                over += weight * f64::from(codes(corner)[lane]) / w;
                under += weight / w;
            }
            over / under
        };
        [0, 1, 2, 3].map(weigh)
    }

    /// What each attachment of `row` reads at the pixel `pixel`, in codes.
    fn expected(row: &Row, samples: u32, pixel: [u32; 2]) -> Vec<[f64; 4]> {
        let at = |form| {
            let place = place(form, samples);
            [pixel[0] as f32 + place[0], pixel[1] as f32 + place[1]]
        };
        let first = row.arguments.first().copied().unwrap_or(CENTER);
        // A perspective input reads as one without where every `w` is 1.
        let perspective = row.perspective();
        match row.fragment {
            "pm_linear" => row
                .arguments
                .iter()
                .map(|&form| read(at(form), false))
                .collect(),
            "pm_narrow" | "pm_half" => {
                let forms = [CENTER, CENTER, row.arguments[0], row.arguments[1]];
                forms.map(|form| read(at(form), false)).to_vec()
            }
            _ => vec![read(at(first), perspective), read(at(first), false)],
        }
    }

    /// Every row's reads, with their sites.
    fn every() -> impl Iterator<Item = (String, usize, Vec<[f64; 4]>)> {
        COUNTS.into_iter().flat_map(|samples| {
            ROWS.iter().flat_map(move |row| {
                (0..SIDE * SIDE).map(move |pixel| {
                    let reads = expected(row, samples, [pixel % SIDE, pixel / SIDE]);
                    assert_eq!(reads.len(), row.attachments);
                    let name = format!("{samples}-samples/{}", row.name);
                    (name, pixel as usize, reads)
                })
            })
        })
    }

    /// No read lies within a 64th of a code of where a conversion to `RGBA8Unorm` rounds the
    /// other way.
    #[test]
    fn no_read_is_near_a_rounding() {
        for (name, pixel, reads) in every() {
            for code in reads.into_iter().flatten() {
                assert!(
                    (0.0..=255.0).contains(&code),
                    "{name}: pixel {pixel}: {code}"
                );
                let from = (code - code.floor() - 0.5).abs();
                assert!(from > 1.0 / 64.0, "{name}: pixel {pixel}: {code}");
            }
        }
    }

    /// Metal's recording reads each interpolant at the place the function names.
    #[test]
    fn metal_reads_each_interpolant_at_its_place() {
        let root = only_outcome("pull-model-places").root;
        for (name, pixel, reads) in every() {
            for (at, read) in reads.iter().enumerate() {
                let site = format!("{name}/color-{at}");
                let Some(Value::Bytes(bytes)) = root.child(&site).map(|node| &node.observed.value)
                else {
                    panic!("{site} holds no bytes");
                };
                let held = &bytes[4 * pixel..4 * pixel + 4];
                let want = read.map(|code| code.round() as u8);
                assert_eq!(held, want, "{site}: pixel {pixel}: {read:?}");
            }
        }
    }

    /// Metal's recording of the branch: the odd column's reads packed at their places, the even
    /// one's zeros, and the clear where the draw did not reach.
    #[test]
    fn metal_reads_past_a_return() {
        let root = only_outcome("pull-model-in-a-branch").root;
        let Some(Value::Bytes(bytes)) = root.child("samples").map(|node| &node.observed.value)
        else {
            panic!("no samples");
        };
        for (at, held) in bytes.chunks(16).enumerate() {
            let pixel = at as u32 / 4;
            let (x, y) = (pixel % SIDE, pixel / SIDE);
            let packed = |form| {
                let [px, py] = place(form, 4);
                let sixteenths = |at: u32, place: f32| (at as f32 + place) * 16.0;
                64.0 * sixteenths(x, px) + sixteenths(y, py)
            };
            let want = match (x, y) {
                (0, 0..=2) => [0.0; 4],
                (1, 0..=2) => [
                    packed(Form::Offset([0.25, 0.75])),
                    packed(Form::Sample(2)),
                    packed(Form::Sample(x + y)),
                    1.0,
                ],
                _ => [-1.0; 4],
            };
            assert_eq!(*held, floats(want), "pixel ({x}, {y}): {want:?}");
        }
    }
}

//! Varyings read without perspective at a sample, at the pixel's centre and at the centroid, in
//! pixels a triangle covers in part.
//!
//! One case over the owned fixture `sample_interpolants`: a triangle whose three vertices have
//! unequal `w`s, each varying the vertex's own place in the target, drawn into a four-sample 8 by 8
//! target by two fragment functions. One runs once a sample and writes the place of its sample
//! (`[[sample_no_perspective]]`) and of the pixel's centre (`[[center_no_perspective]]`) in
//! sixteenths of a pixel; the other runs once a pixel and writes the centre's and whether the
//! centroid (`[[centroid_no_perspective]]`) lies in the pixel and in the triangle. A kernel reads
//! every sample.
//!
//! An interpolation with perspective, or at another place, writes other numbers: the varying is
//! linear in the target only without perspective. No sample and no centre of a pixel lies within
//! 1/32 of a pixel of the triangle's edges (`tests::no_sample_lies_on_an_edge`), so what is covered
//! rests on no rounding, and where in a partly covered pixel a device puts the centroid is not
//! compared.
//!
//! Nothing here can fault a GPU: two draws of one triangle, and two dispatches of 64 threads that
//! each read four samples.

use crate::allowance::Allowance;
use crate::case::{call, drawn_or_refused, made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, Dispatch, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::PixelFormat;

/// The fixture of the triangle and its two fragment functions.
const DRAWS: Fixture = Fixture {
    name: "sample_interpolants",
    entry: "sip_triangle",
};

/// The fixture whose kernel reads every sample of a 4-sample 8 by 8 texture.
const READS: Fixture = Fixture {
    name: "wm_samples",
    entry: "wm_read_samples",
};

/// The fragment functions, each a pass, with the site its samples are compared at.
const FRAGMENTS: [(&str, &str); 2] = [("samples", "sip_samples"), ("centroids", "sip_centroids")];

/// The target: the side the kernel reads, and its samples.
const SIDE: u32 = 8;
const SAMPLES: u32 = 4;

/// The target's format, in which every number the fragment functions write is exact, and its clear.
const FORMAT: PixelFormat = PixelFormat::RGBA16Float;
const CLEAR: [f64; 4] = [-1.0; 4];
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// Bytes the kernel writes a pass: a `float4` a sample.
const SAMPLE_BYTES: u32 = 16 * SAMPLES * SIDE * SIDE;

/// The layout they are compared under: texels in rows, each texel's four samples in order.
fn layout(pass: usize) -> ByteLayout {
    let row_pitch = SAMPLE_BYTES / SIDE;
    ByteLayout {
        region: Region::Buffer {
            offset: pass as u64 * u64::from(SAMPLE_BYTES),
            length: u64::from(SAMPLE_BYTES),
        },
        element: Element::F32,
        row_offset: 0,
        row_elements: row_pitch / 4,
        row_pitch,
        rows: SIDE,
        image_pitch: SAMPLE_BYTES,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The target of each pass, which the kernel reads.
fn target() -> TargetSpec {
    TargetSpec::read(FORMAT, [SIDE; 2]).multisampled(SAMPLES)
}

/// The pipeline of a fragment function.
fn pipeline(fragment: &'static str) -> RenderPipelineSpec<'static> {
    RenderPipelineSpec::new(DRAWS.entry, fragment, &COLORS).multisampled(SAMPLES)
}

/// The case.
pub struct SampleInterpolants;

impl Case for SampleInterpolants {
    fn name(&self) -> &'static str {
        "sample-interpolants"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every value still compares exactly.
        [
            Degradation::ClippedCoverageSplit,
            Degradation::DeviceInterpolation,
            Degradation::MultisamplePosition,
        ]
        .map(|note| crate::replay::notice_allowance(note.code()))
        .to_vec()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            for (fixture, entry) in [
                (DRAWS, DRAWS.entry),
                (DRAWS, FRAGMENTS[0].1),
                (DRAWS, FRAGMENTS[1].1),
                (READS, READS.entry),
            ] {
                shaders.push(ShaderRef {
                    fixture: format!("{}{extension}", fixture.name),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for (fixture, what) in [(DRAWS, "draws"), (READS, "reads")] {
            for (text, extension) in [("air", RUNTIME_TEXT), ("air-typed", METAL_TEXT)] {
                inputs.push(Input {
                    name: format!("{text}:{what}"),
                    digest: Digest::sha256(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        inputs.push(Input::bytes("target", &target().words()));
        for (site, fragment) in FRAGMENTS {
            let words = pipeline(fragment).words();
            inputs.push(Input::bytes(format!("pipeline:{site}"), &words));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let mut libraries = Vec::new();
        for (fixture, what) in [(DRAWS, "library/draws"), (READS, "library/reads")] {
            let loaded = fixture.loaded().map_err(|why| Abort {
                at: what.to_owned(),
                failure: Failure::named("FixtureNotRead", why),
            })?;
            libraries.push(made(sites, what, side.library(&loaded.source()))?);
        }
        let read = made(
            sites,
            "pipeline/read",
            side.compute_pipeline(libraries[1], READS.entry),
        )?;
        let length = SAMPLE_BYTES as usize * FRAGMENTS.len();
        let samples = made(sites, "buffer/samples", side.zeroed_buffer(length))?;
        let mut work = Vec::new();
        for (at, (site, fragment)) in FRAGMENTS.into_iter().enumerate() {
            let state = side.render_pipeline(libraries[0], &pipeline(fragment));
            let state = made(sites, &format!("pipeline/{site}"), state)?;
            let color = made(sites, &format!("target/{site}"), side.target(&target()))?;
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(color, CLEAR)])
                    .drawing(vec![RenderStep::Pipeline(state), RenderStep::triangle()]),
            ));
            // The kernel writes buffer 1, and reads no buffer 0.
            let into = (samples, at as u64 * u64::from(SAMPLE_BYTES));
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: read,
                buffers: vec![into, into],
                textures: vec![color],
                grid: [SIDE, SIDE, 1],
                threads: [SIDE, SIDE, 1],
            }));
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(samples, 0, length),
            |_| Value::Absent,
        )?;
        for (at, ((site, _), held)) in (FRAGMENTS.iter())
            .zip(bytes.chunks(SAMPLE_BYTES as usize))
            .enumerate()
        {
            let refused = (2 * at..2 * at + 2).find_map(|piece| outcome.refusal(piece));
            let node = Node::leaf(*site, Observed::bytes(held.to_vec(), layout(at)));
            sites.push(drawn_or_refused(node, refused));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The triangle's corners, as the fixture states them.
    const CORNERS: [[f64; 2]; 3] = [[0.6875, 1.4375], [7.6875, 1.4375], [2.25, 6.875]];

    /// Metal's and Vulkan's four standard sample places, in sixteenths of a pixel.
    const PLACES: [[f64; 2]; 4] = [[6.0, 2.0], [14.0, 6.0], [2.0, 10.0], [10.0, 14.0]];

    /// How far inside the triangle `at` lies, in pixels, below 0 outside it.
    fn inside(at: [f64; 2]) -> f64 {
        (0..3)
            .map(|edge| {
                let (a, b) = (CORNERS[edge], CORNERS[(edge + 1) % 3]);
                let along = [b[0] - a[0], b[1] - a[1]];
                let cross = along[0] * (at[1] - a[1]) - along[1] * (at[0] - a[0]);
                cross / along[0].hypot(along[1])
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// The samples of the target, each with its pixel, its place in it and whether it is covered.
    fn samples() -> impl Iterator<Item = ([f64; 2], [f64; 2], bool)> {
        (0..SIDE * SIDE).flat_map(|pixel| {
            let corner = [f64::from(pixel % SIDE), f64::from(pixel / SIDE)];
            PLACES.map(|place| {
                let at = [corner[0] + place[0] / 16.0, corner[1] + place[1] / 16.0];
                (corner, place, inside(at) > 0.0)
            })
        })
    }

    /// No sample, and no centre of a pixel, lies so near an edge that a rounding of the edge's
    /// place decides whether it is covered; and some pixels are covered in part.
    #[test]
    fn no_sample_lies_on_an_edge() {
        let mut in_part = 0;
        for (corner, place, _) in samples() {
            let at = [corner[0] + place[0] / 16.0, corner[1] + place[1] / 16.0];
            assert!(inside(at).abs() > 1.0 / 32.0, "{at:?}");
            let centre = [corner[0] + 0.5, corner[1] + 0.5];
            assert!(inside(centre).abs() > 1.0 / 32.0, "{centre:?}");
        }
        let covered: Vec<bool> = samples().map(|(.., covered)| covered).collect();
        for pixel in covered.chunks(SAMPLES as usize) {
            let held = pixel.iter().filter(|covered| **covered).count();
            in_part += usize::from(held > 0 && held < SAMPLES as usize);
        }
        assert_eq!(in_part, 15);
    }

    /// Metal's recording: each covered sample holds its own place and the centre's, and each
    /// covered pixel's centroid lies in the pixel and in the triangle.
    #[test]
    fn metal_reads_each_varying_at_its_place() {
        let Ok(recording) = crate::recording::read(SampleInterpolants.name()) else {
            println!("sample-interpolants: no recording in the tree yet");
            return;
        };
        for outcome in recording.answers.iter().flat_map(|metal| &metal.outcomes) {
            for (site, _) in FRAGMENTS {
                let node = outcome.transcript.root.child(site).expect("the samples");
                let Value::Bytes(bytes) = &node.observed.value else {
                    panic!("{site}: {:?}", node.observed.value);
                };
                for (held, (corner, place, covered)) in bytes.chunks(16).zip(samples()) {
                    let held: Vec<f32> = (held.chunks(4))
                        .map(|lane| f32::from_le_bytes(lane.try_into().expect("four bytes")))
                        .collect();
                    let want = match (covered, site) {
                        (false, _) => [-1.0; 4],
                        (true, "samples") => [place[0] as f32, place[1] as f32, 8.0, 8.0],
                        (true, _) => [8.0, 8.0, 1.0, 1.0],
                    };
                    assert_eq!(held, want, "{site}: pixel {corner:?}, sample at {place:?}");
                }
            }
        }
    }
}

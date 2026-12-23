//! What Metal draws of a point of any size, and of a primitive with a vertex at no place.
//!
//! Two cases over the owned fixture `primitive_sizes_and_positions`, whose vertex functions take each
//! vertex's whole clip-space position from buffer 0 and whose fragment function writes white:
//!
//! - `point-sizes`: one point a row, of a `[[point_size]]` of 0, between 0 and 1, and 1 and above, at
//!   a pixel's centre, at a corner four pixels share, and a quarter of a pixel from both. A program
//!   hides a point by a size of 0, and Vulkan takes no size that is not above 0. No row holds a size
//!   below 0 or a NaN: an Apple M3 Max under macOS 27.0.1 drew the four by four pixels at the
//!   target's far corner for -1 and the whole target for a NaN, wherever the point lay, and drew
//!   nothing for the least normal `float`.
//! - `positions-at-no-place`: one draw of two primitives a row, points, lines or triangles, the first
//!   with a vertex whose position holds a NaN in one lane, is all zeros, or has a `w` of 0, the second
//!   whole. A program throws a primitive away so, and Vulkan says nothing of a NaN there.
//!
//! A row is the set of pixels its draw covered and the samples a counting visibility result saw, each
//! in a pass of its own over one 8 by 8 target. Every row of a case goes into one command buffer.
//!
//! Nothing here can fault a GPU: at most two primitives a pass, no index buffer, no loop.

use crate::allowance::Allowance;
use crate::case::{call, drawn_or_refused, made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::transcript::{Digest, Negative, Node, Observed, Sites, Value};
use crate::values::VisibilityResultMode;
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// The fixture every function comes from.
const FIXTURE: Fixture = Fixture {
    name: "primitive_sizes_and_positions",
    entry: "psp_white",
};

/// The target's side in pixels.
const SIDE: u32 = 8;

/// The target's format, one byte a channel.
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// Bytes one row of the target takes.
const ROW_PITCH: u32 = SIDE * 4;

/// Bytes one pass's target takes in the read-back buffer.
const TARGET_BYTES: u32 = SIDE * ROW_PITCH;

/// The one colour attachment the pipelines write.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// One pass: a draw of `positions` as `primitive`, through `psp_point` at `size` where it states one,
/// else through `psp_plain`.
struct Row {
    name: String,
    primitive: PrimitiveType,
    size: Option<f32>,
    positions: Vec<[f32; 4]>,
}

impl Row {
    /// The positions' bytes, as buffer 0 takes them.
    fn position_bytes(&self) -> Vec<u8> {
        (self.positions.iter().flatten())
            .flat_map(|lane| lane.to_le_bytes())
            .collect()
    }

    /// The words the case's fingerprint covers.
    fn words(&self) -> Vec<u8> {
        let mut bytes = self.name.as_bytes().to_vec();
        bytes.extend(self.primitive.as_raw().to_le_bytes());
        bytes.extend(self.size.map_or(0, f32::to_bits).to_le_bytes());
        bytes.extend(self.position_bytes());
        bytes
    }
}

/// The clip-space `x` and `y` of the place `(x, y)` in pixels.
fn clip([x, y]: [f32; 2]) -> [f32; 2] {
    let half = SIDE as f32 / 2.0;
    [x / half - 1.0, 1.0 - y / half]
}

/// The position of the place `(x, y)` in pixels, inside the depth range.
fn at(place: [f32; 2]) -> [f32; 4] {
    let [x, y] = clip(place);
    [x, y, 0.25, 1.0]
}

/// The points of `point-sizes`: each size at each place.
fn sizes() -> Vec<Row> {
    let sizes = [
        ("zero", 0.0),
        ("minus-zero", -0.0),
        ("0.25", 0.25),
        ("0.5", 0.5),
        ("0.75", 0.75),
        ("0.999", 0.999),
        ("1", 1.0),
        ("1.5", 1.5),
        ("2", 2.0),
    ];
    let places = [
        ("centre", [3.5, 3.5]),
        ("corner", [4.0, 4.0]),
        ("quarter", [3.75, 3.75]),
    ];
    let mut rows = Vec::new();
    for (size, value) in sizes {
        for (place, pixels) in places {
            rows.push(Row {
                name: format!("{size}/{place}"),
                primitive: PrimitiveType::Point,
                size: Some(value),
                positions: vec![at(pixels)],
            });
        }
    }
    rows
}

/// The draws of `positions-at-no-place`: each primitive type with its first vertex at each of the
/// places that are none, and whole.
fn positions() -> Vec<Row> {
    let nan = f32::NAN;
    // The first vertex as it is where nothing is wrong with it, and what each row puts there.
    let whole = at([1.25, 1.25]);
    let [x, y, z, w] = whole;
    let firsts = [
        ("whole", whole),
        ("nan-x", [nan, y, z, w]),
        ("nan-y", [x, nan, z, w]),
        ("nan-z", [x, y, nan, w]),
        ("nan-w", [x, y, z, nan]),
        ("all-nan", [nan; 4]),
        ("zeros", [0.0; 4]),
        ("zero-w", [x, y, 0.0, 0.0]),
        ("infinite-x", [f32::INFINITY, y, z, w]),
    ];
    // The other vertices of the first primitive, then the second's: the second lies in the right
    // half of the target, the first in the left.
    let shapes: [(&str, PrimitiveType, &[[f32; 2]]); 3] = [
        ("point", PrimitiveType::Point, &[[6.5, 6.5]]),
        (
            "line",
            PrimitiveType::Line,
            &[[2.75, 5.25], [5.25, 1.25], [6.75, 5.25]],
        ),
        (
            "triangle",
            PrimitiveType::Triangle,
            &[
                [1.25, 6.75],
                [3.75, 6.75],
                [5.25, 1.25],
                [5.25, 6.75],
                [7.75, 6.75],
            ],
        ),
    ];
    let mut rows = Vec::new();
    for (shape, primitive, others) in shapes {
        for (what, first) in firsts {
            let mut positions = vec![first];
            positions.extend(others.iter().map(|&place| at(place)));
            rows.push(Row {
                name: format!("{shape}/{what}"),
                primitive,
                size: (primitive == PrimitiveType::Point).then_some(1.0),
                positions,
            });
        }
    }
    rows
}

/// The pixels of one row's bytes the draw covered.
fn coverage(bytes: &[u8]) -> Value {
    let covered: Vec<String> = (bytes.chunks(4).enumerate())
        .filter(|(_, texel)| texel.iter().any(|&channel| channel != 0))
        .map(|(at, _)| format!("{},{}", at as u32 % SIDE, at as u32 / SIDE))
        .collect();
    match covered.is_empty() {
        true => Value::Nothing(Negative::DrewNothing),
        false => Value::set(covered),
    }
}

/// A case of this family.
pub struct PrimitivePlaces {
    name: &'static str,
    rows: fn() -> Vec<Row>,
}

/// The family.
pub fn all() -> Vec<PrimitivePlaces> {
    vec![
        PrimitivePlaces {
            name: "point-sizes",
            rows: sizes,
        },
        PrimitivePlaces {
            name: "positions-at-no-place",
            rows: positions,
        },
    ]
}

impl Case for PrimitivePlaces {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every coverage still compares exactly.
        vec![crate::replay::notice_allowance(
            Degradation::DevicePointSize.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            for entry in ["psp_point", "psp_plain", FIXTURE.entry] {
                shaders.push(ShaderRef {
                    fixture: format!("{}{extension}", FIXTURE.name),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(FIXTURE.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let rows: Vec<u8> = (self.rows)().iter().flat_map(Row::words).collect();
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(FIXTURE.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(FIXTURE.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("target", &TargetSpec::read(FORMAT, [SIDE; 2]).words()),
            Input::bytes("rows", &rows),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = FIXTURE.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let mut pipelines = Vec::new();
        for vertex in ["psp_point", "psp_plain"] {
            let spec = RenderPipelineSpec::new(vertex, FIXTURE.entry, &COLORS);
            pipelines.push(made(
                sites,
                &format!("pipeline/{vertex}"),
                side.render_pipeline(library, &spec),
            )?);
        }
        let target = made(
            sites,
            "target",
            side.target(&TargetSpec::read(FORMAT, [SIDE; 2])),
        )?;
        let rows = (self.rows)();
        let texels = rows.len() * TARGET_BYTES as usize;
        let read_back = made(sites, "buffer/read-back", side.zeroed_buffer(texels))?;
        let counts = made(sites, "buffer/counts", side.zeroed_buffer(rows.len() * 8))?;

        let mut work = Vec::with_capacity(rows.len() * 2);
        for (at, row) in rows.iter().enumerate() {
            let mut steps = vec![
                RenderStep::Pipeline(pipelines[usize::from(row.size.is_none())]),
                RenderStep::VertexBytes {
                    bytes: row.position_bytes(),
                    index: 0,
                },
            ];
            if let Some(size) = row.size {
                steps.push(RenderStep::VertexBytes {
                    bytes: size.to_le_bytes().to_vec(),
                    index: 1,
                });
            }
            steps.extend([
                RenderStep::VisibilityResultMode {
                    mode: VisibilityResultMode::Counting,
                    offset: 8 * at as u64,
                },
                RenderStep::Draw {
                    primitive: row.primitive,
                    first: 0,
                    count: row.positions.len() as u32,
                    instances: 1,
                },
            ]);
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])])
                    .counting_into(counts)
                    .drawing(steps),
            ));
            work.push(RenderWork::ReadTexture {
                texture: target,
                into: read_back,
                offset: at as u64 * u64::from(TARGET_BYTES),
                row_pitch: ROW_PITCH,
                size: [SIDE; 2],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(read_back, 0, texels),
            |_| Value::Absent,
        )?;
        let counted = call(
            sites,
            "counted",
            side.read_buffer(counts, 0, rows.len() * 8),
            |_| Value::Absent,
        )?;
        for (at, ((row, texels), count)) in (rows.iter())
            .zip(bytes.chunks(TARGET_BYTES as usize))
            .zip(counted.chunks(8))
            .enumerate()
        {
            let refused = (outcome.refusal(2 * at)).or_else(|| outcome.refusal(2 * at + 1));
            let samples = u64::from_le_bytes(count.try_into().expect("eight bytes"));
            let node = Node::branch(row.name.clone(), Vec::new())
                .with(Node::leaf("coverage", Observed::value(coverage(texels))))
                .with(Node::leaf("samples", Observed::value(Value::Uint(samples))));
            sites.push(drawn_or_refused(node, refused));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Each row of a case names a site of its own.
    #[test]
    fn the_rows_name_distinct_sites() {
        for case in all() {
            let rows = (case.rows)();
            let names: BTreeSet<&str> = rows.iter().map(|row| row.name.as_str()).collect();
            assert_eq!(names.len(), rows.len(), "{}", case.name);
        }
    }
}

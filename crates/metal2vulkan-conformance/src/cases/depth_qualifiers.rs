//! Depth outputs the shading language bounds by the primitive's own depth, and the depth bias of a
//! triangle drawn as its edges.
//!
//! Two cases over the owned fixture `depth_qualifiers`, whose vertex function draws one triangle
//! inside the target at one clip-space z:
//!
//! - `depth-qualified-outputs`: a fragment function returns a `[[depth(less)]]` at or below the
//!   triangle's depth, or a `[[depth(greater)]]` at or above it, and the attachment holds a depth
//!   between them: the output passes a test the triangle's own depth fails, and the other way round.
//!   A test taken early at the triangle's depth answers wrongly. An output past the bound is
//!   undefined in Metal, so no row holds one.
//! - `depth-bias-of-edges`: a constant depth bias of either sign over the triangle filled and drawn
//!   under `MTLTriangleFillModeLines`: whether Metal biases a triangle's edges. A row says where the
//!   stored depths lie beside the triangle's own; how far a bias moves one is the device's.
//!
//! No depth of the first case lies halfway between two codes of `Depth16Unorm`, which each device
//! rounds its own way.
//!
//! Nothing here can fault a GPU: one draw of one triangle a pass, a 16 by 16 target, no loop.

use crate::case::{
    call, drawn_or_refused, made, Abort, Case, Failure, Handle, Input, MetalSource, Side,
};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, DepthBiasValues, PassColor, PassDepth, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use crate::values::VisibilityResultMode;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, PixelFormat, PrimitiveType, TriangleFillMode};

/// The fixture every function comes from.
const FIXTURE: Fixture = Fixture {
    name: "depth_qualifiers",
    entry: "dql_triangle",
};

/// The targets' side in pixels.
const SIDE: u32 = 16;

/// The one colour attachment, which counts nothing: the depth is the case.
const COLOR: PixelFormat = PixelFormat::R32Float;
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(COLOR))];

/// Bytes a row of the depth takes in the read-back buffer, and the plane.
const ROW_PITCH: u32 = 64;
const PLANE_BYTES: u32 = SIDE * ROW_PITCH;

/// The depth formats, with the bytes of a texel.
const FORMATS: [(&str, PixelFormat, u32); 2] = [
    ("depth32", PixelFormat::Depth32Float, 4),
    ("depth16", PixelFormat::Depth16Unorm, 2),
];

/// One pass, by its place in [`FORMATS`].
struct Row {
    name: String,
    format: usize,
    fragment: &'static str,
    /// The depth the attachment is cleared to.
    clear: f64,
    compare: CompareFunction,
    /// The triangle's depth, and the output's where the function has one.
    z: f32,
    output: Option<f32>,
    fill: TriangleFillMode,
    bias: f32,
}

impl Row {
    /// The words the case's fingerprint covers.
    fn words(&self) -> Vec<u8> {
        let mut bytes = self.name.as_bytes().to_vec();
        bytes.extend(self.clear.to_bits().to_le_bytes());
        bytes.extend(self.compare.as_raw().to_le_bytes());
        bytes.extend(self.fill.as_raw().to_le_bytes());
        for number in [self.z, self.output.unwrap_or(-1.0), self.bias] {
            bytes.extend(number.to_bits().to_le_bytes());
        }
        bytes
    }
}

/// The rows of `depth-qualified-outputs`: the attachment holds 0.4, a whole code of
/// `Depth16Unorm`: Metal's clear drops the fraction of any other, where a device may round it.
fn qualified() -> Vec<Row> {
    let qualifiers = [
        (
            "less",
            "dql_less",
            [(0.75, [0.75, 0.4, 0.25]), (0.375, [0.375, 0.25, 0.0])],
        ),
        (
            "greater",
            "dql_greater",
            [(0.25, [0.25, 0.4, 0.75]), (0.625, [0.625, 0.75, 1.0])],
        ),
    ];
    let compares = [
        ("less", CompareFunction::Less),
        ("equal", CompareFunction::Equal),
        ("greater", CompareFunction::Greater),
    ];
    let mut rows = Vec::new();
    for (format, (depth, ..)) in FORMATS.iter().enumerate() {
        for (qualifier, fragment, places) in qualifiers {
            for (test, compare) in compares {
                for (z, output) in (places.iter()).flat_map(|&(z, outputs)| outputs.map(|o| (z, o)))
                {
                    rows.push(Row {
                        name: format!("{depth}/{qualifier}/z-{z}/output-{output}/test-{test}"),
                        format,
                        fragment,
                        clear: 0.4,
                        compare,
                        z,
                        output: Some(output),
                        fill: TriangleFillMode::Fill,
                        bias: 0.0,
                    });
                }
            }
        }
    }
    rows
}

/// The rows of `depth-bias-of-edges`: about an eighth of the range, in the format's own unit.
fn edges() -> Vec<Row> {
    let fills = [
        ("fill", TriangleFillMode::Fill),
        ("lines", TriangleFillMode::Lines),
    ];
    let mut rows = Vec::new();
    for (format, (depth, ..)) in FORMATS.iter().enumerate() {
        let unit = [2_097_152.0, 8192.0][format];
        for (drawn, fill) in fills {
            for (sign, bias) in [("none", 0.0), ("away", unit), ("nearer", -unit)] {
                rows.push(Row {
                    name: format!("{depth}/{drawn}/{sign}"),
                    format,
                    fragment: "dql_plain",
                    clear: 1.0,
                    compare: CompareFunction::Always,
                    z: 0.5,
                    output: None,
                    fill,
                    bias,
                });
            }
        }
    }
    rows
}

/// The distinct depths of `plane`, each as its bits and a `Depth32Float`'s number, in a set.
fn depths(plane: &[u8], size: u32) -> Value {
    let mut words = Vec::new();
    for row in plane.chunks(ROW_PITCH as usize) {
        for texel in row[..(SIDE * size) as usize].chunks(size as usize) {
            words.push(match *texel {
                [a, b, c, d] => {
                    let bits = u32::from_le_bytes([a, b, c, d]);
                    format!("{bits:#010x} {}", f32::from_bits(bits))
                }
                [a, b] => format!("{:#06x}", u16::from_le_bytes([a, b])),
                _ => unreachable!("a texel of two or four bytes"),
            });
        }
    }
    Value::set(words)
}

/// Where the depths of `plane` lie beside the triangle's own, `z`, in a set.
fn sides(plane: &[u8], size: u32, z: f32, clear: f64) -> Value {
    let mut held = Vec::new();
    for row in plane.chunks(ROW_PITCH as usize) {
        for texel in row[..(SIDE * size) as usize].chunks(size as usize) {
            let depth = match *texel {
                [a, b, c, d] => f32::from_le_bytes([a, b, c, d]),
                [a, b] => f32::from(u16::from_le_bytes([a, b])) / 65535.0,
                _ => unreachable!("a texel of two or four bytes"),
            };
            held.push(match depth {
                _ if f64::from(depth) == clear => "the clear value",
                _ if (depth - z).abs() < 1.0 / 1024.0 => "its own",
                _ if depth < z => "nearer",
                _ => "farther",
            });
        }
    }
    Value::set(held)
}

/// A case of this family.
pub struct DepthQualifiers {
    name: &'static str,
    fragments: &'static [&'static str],
    rows: fn() -> Vec<Row>,
}

/// The family.
pub fn all() -> Vec<DepthQualifiers> {
    vec![
        DepthQualifiers {
            name: "depth-qualified-outputs",
            fragments: &["dql_less", "dql_greater"],
            rows: qualified,
        },
        DepthQualifiers {
            name: "depth-bias-of-edges",
            fragments: &["dql_plain"],
            rows: edges,
        },
    ]
}

impl Case for DepthQualifiers {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            for entry in [FIXTURE.entry].iter().chain(self.fragments) {
                shaders.push(ShaderRef {
                    fixture: format!("{}{extension}", FIXTURE.name),
                    entry: (*entry).to_owned(),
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
            Input::bytes("target", &TargetSpec::plain(COLOR, [SIDE; 2]).words()),
            Input::bytes("rows", &rows),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = FIXTURE.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let color = made(
            sites,
            "target/color",
            side.target(&TargetSpec::plain(COLOR, [SIDE; 2])),
        )?;
        let (mut targets, mut pipelines) = (Vec::new(), Vec::new());
        for (name, format, _) in FORMATS {
            let target = side.target(&TargetSpec::plain(format, [SIDE; 2]));
            targets.push(made(sites, &format!("target/{name}"), target)?);
            for &fragment in self.fragments {
                let mut spec = RenderPipelineSpec::new(FIXTURE.entry, fragment, &COLORS);
                spec.depth_format = Some(format);
                let pipeline = side.render_pipeline(library, &spec);
                let at = format!("pipeline/{name}/{fragment}");
                pipelines.push(((name, fragment), made(sites, &at, pipeline)?));
            }
        }
        let rows = (self.rows)();
        let mut states: Vec<(CompareFunction, Handle)> = Vec::new();
        for row in &rows {
            if states.iter().any(|(compare, _)| *compare == row.compare) {
                continue;
            }
            let mut state = DepthStencilDescriptor::default();
            state.depth_compare_function = row.compare;
            state.depth_write_enabled = true;
            let at = format!("state/{:?}", row.compare);
            let state = made(sites, &at, side.depth_stencil_state(&state))?;
            states.push((row.compare, state));
        }
        let length = rows.len() * PLANE_BYTES as usize;
        let read_back = made(sites, "buffer/read-back", side.zeroed_buffer(length))?;
        let counts = made(sites, "buffer/counts", side.zeroed_buffer(rows.len() * 8))?;

        let mut work = Vec::with_capacity(rows.len() * 2);
        for (at, row) in rows.iter().enumerate() {
            let depth = targets[row.format];
            let of = (FORMATS[row.format].0, row.fragment);
            let pipeline = pipelines.iter().find(|(key, _)| *key == of);
            let state = states.iter().find(|(compare, _)| *compare == row.compare);
            let mut steps = vec![
                RenderStep::Pipeline(pipeline.expect("a pipeline a row").1),
                RenderStep::DepthStencilState(state.expect("a state a row").1),
                RenderStep::FillMode(row.fill),
                RenderStep::DepthBias(DepthBiasValues::new(row.bias, 0.0, 0.0)),
                RenderStep::VertexBytes {
                    bytes: row.z.to_le_bytes().to_vec(),
                    index: 0,
                },
            ];
            steps.extend(row.output.map(|output| RenderStep::FragmentBytes {
                bytes: output.to_le_bytes().to_vec(),
                index: 0,
            }));
            steps.extend([
                RenderStep::VisibilityResultMode {
                    mode: VisibilityResultMode::Counting,
                    offset: 8 * at as u64,
                },
                RenderStep::Draw {
                    primitive: PrimitiveType::Triangle,
                    first: 0,
                    count: 3,
                    instances: 1,
                },
            ]);
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(color, [0.0; 4])])
                    .with_depth(PassDepth::cleared(depth, row.clear))
                    .counting_into(counts)
                    .drawing(steps),
            ));
            work.push(RenderWork::ReadTexture {
                texture: depth,
                into: read_back,
                offset: at as u64 * u64::from(PLANE_BYTES),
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
            side.read_buffer(read_back, 0, length),
            |_| Value::Absent,
        )?;
        let counted = call(
            sites,
            "counted",
            side.read_buffer(counts, 0, rows.len() * 8),
            |_| Value::Absent,
        )?;
        for (at, ((row, plane), count)) in (rows.iter())
            .zip(bytes.chunks(PLANE_BYTES as usize))
            .zip(counted.chunks(8))
            .enumerate()
        {
            let refused = (2 * at..2 * at + 2).find_map(|piece| outcome.refusal(piece));
            let size = FORMATS[row.format].2;
            let stored = match row.output {
                Some(_) => depths(plane, size),
                None => sides(plane, size, row.z, row.clear),
            };
            let mut node = Node::branch(row.name.clone(), Vec::new())
                .with(Node::leaf("stored", Observed::value(stored)));
            // Which pixels an edge covers is the device's line rule, so a drawn edge is not counted.
            if row.fill == TriangleFillMode::Fill {
                let count = u64::from_le_bytes(count.try_into().expect("eight bytes"));
                node = node.with(Node::leaf("drawn", Observed::value(Value::Uint(count))));
            }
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

    /// No row returns a depth past its qualifier's bound, which Metal leaves undefined.
    #[test]
    fn no_output_passes_its_bound() {
        for row in qualified() {
            let output = row.output.expect("a depth output");
            let within = match row.fragment {
                "dql_less" => output <= row.z,
                _ => output >= row.z,
            };
            assert!(within, "{}", row.name);
        }
    }
}

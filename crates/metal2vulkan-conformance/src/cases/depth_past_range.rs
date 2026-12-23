//! The depth an attachment stores where a fragment's leaves the viewport's range.
//!
//! Two cases over the owned fixture `depth_past_range`, whose vertex function covers the target with
//! one triangle at one clip-space z, for `Depth32Float` and `Depth16Unorm`, under the viewport depth
//! ranges `[0, 1]` and `[0, 0.4]`, in both depth clip modes:
//!
//! - `depth-outputs-past-range`: a fragment function returns a `[[depth(any)]]` below 0, inside the
//!   range, inside `[0, 1]` and past the range, above 1, and NaN. The pass stores it under `Always`,
//!   then draws the same output again under `Equal`, whose samples it counts: the test compares the
//!   value the attachment stored or it does not.
//! - `depth-bias-past-range`: a depth bias carries a triangle at the far plane past the range, as a
//!   shadow map's bias does, and one at the near plane below it. The colour is the
//!   `[[position]].z` the fragment reads, which holds the bias or does not, in thousandths: the
//!   bias's unit is the device's.
//!
//! No depth lies halfway between two codes of `Depth16Unorm`, which each device rounds its own way.
//!
//! The probe `viewport_depth_past_unit.m` asked the first question of a depth output that repeats the
//! rasterized depth.
//!
//! Nothing here can fault a GPU: two draws of one triangle a pass, a 2 by 2 target, no loop.

use crate::case::{call, drawn_or_refused, made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, DepthBiasValues, PassColor, PassDepth, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, TargetSpec, ViewportRect,
};
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use crate::values::VisibilityResultMode;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, DepthClipMode, PixelFormat, PrimitiveType};

/// The fixture every function comes from.
const FIXTURE: Fixture = Fixture {
    name: "depth_past_range",
    entry: "dpr_cover",
};

/// The targets' side in pixels.
const SIDE: u32 = 2;

/// The colour target's format: the `[[position]].z` a fragment read.
const COLOR: PixelFormat = PixelFormat::R32Float;

/// The one colour attachment the pipelines write.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(COLOR))];

/// Bytes a row of either target takes in the read-back buffer.
const ROW_PITCH: u32 = 16;

/// Bytes one target's texels take there, and where the depth's start past the colour's.
const TARGET_BYTES: u32 = SIDE * ROW_PITCH;

/// The depth the attachment is cleared to, and the colour, which no fragment of a case writes.
const CLEAR: f64 = 0.75;
const COLOR_CLEAR: f64 = -9.0;

/// The depth formats, with the bytes of a texel.
const FORMATS: [(&str, PixelFormat, u32); 2] = [
    ("depth32", PixelFormat::Depth32Float, 4),
    ("depth16", PixelFormat::Depth16Unorm, 2),
];

/// The viewports' far planes; every near plane is 0. Both are a whole code of `Depth16Unorm`, so no
/// device's rounding decides a stored word.
const FAR: [(&str, f64); 2] = [("far-1", 1.0), ("far-0.4", 0.4)];

const CLIPS: [(&str, DepthClipMode); 2] = [
    ("clip", DepthClipMode::Clip),
    ("clamp", DepthClipMode::Clamp),
];

/// What moves a row's depth past the range.
#[derive(Clone, Copy)]
enum Past {
    /// The fragment function's `[[depth(any)]]`, over a triangle at clip-space z 0.5.
    Output(f32),
    /// A constant depth bias, over a triangle at this clip-space z.
    Bias { z: f32, bias: f32 },
}

/// One pass, by its place in [`FORMATS`].
struct Row {
    name: String,
    format: usize,
    far: f64,
    clip: DepthClipMode,
    past: Past,
}

impl Row {
    /// The words the case's fingerprint covers.
    fn words(&self) -> Vec<u8> {
        let mut bytes = self.name.as_bytes().to_vec();
        bytes.extend(self.far.to_bits().to_le_bytes());
        bytes.extend(self.clip.as_raw().to_le_bytes());
        let numbers = match self.past {
            Past::Output(depth) => [depth, 0.0],
            Past::Bias { z, bias } => [z, bias],
        };
        bytes.extend(numbers.iter().flat_map(|n| n.to_bits().to_le_bytes()));
        bytes
    }
}

/// `pasts` over every format, viewport and clip mode.
fn over_states(pasts: impl Fn(usize) -> Vec<(&'static str, Past)>) -> Vec<Row> {
    let mut rows = Vec::new();
    for (format, (depth, ..)) in FORMATS.iter().enumerate() {
        for (range, far) in FAR {
            for (mode, clip) in CLIPS {
                for (what, past) in pasts(format) {
                    rows.push(Row {
                        name: format!("{depth}/{range}/{mode}/{what}"),
                        format,
                        far,
                        clip,
                        past,
                    });
                }
            }
        }
    }
    rows
}

/// The rows of `depth-outputs-past-range`.
fn outputs() -> Vec<Row> {
    over_states(|_| {
        [
            ("minus-0.5", -0.5),
            ("0.4", 0.4),
            ("0.875", 0.875),
            ("1.5", 1.5),
            ("nan", f32::NAN),
        ]
        .map(|(what, depth)| (what, Past::Output(depth)))
        .to_vec()
    })
}

/// The rows of `depth-bias-past-range`: about an eighth of the range, in the format's own unit.
fn biases() -> Vec<Row> {
    over_states(|format| {
        let bias = [1_048_576.0, 8192.0][format];
        vec![
            ("far", Past::Bias { z: 1.0, bias }),
            (
                "near",
                Past::Bias {
                    z: 0.0,
                    bias: -bias,
                },
            ),
        ]
    })
}

/// The distinct words of `texels`, each as its bits and its number, in a set: every pixel of a row
/// reads alike, or the row says which words it holds.
fn words(texels: &[u8], size: u32) -> Value {
    let mut words = Vec::new();
    for row in texels.chunks(ROW_PITCH as usize) {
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

/// The distinct numbers of `texels`, 32-bit floats, to a thousandth.
fn thousandths(texels: &[u8]) -> Value {
    let words = (texels.chunks(ROW_PITCH as usize))
        .flat_map(|row| row[..(SIDE * 4) as usize].as_chunks::<4>().0)
        .map(|texel| {
            // `+ 0.0` makes a negative zero positive.
            let number = (f32::from_le_bytes(*texel) * 1000.0).round() / 1000.0 + 0.0;
            format!("{number}")
        });
    Value::set(words)
}

/// A state that compares by `compare` and writes the depth where `writes`.
fn state(compare: CompareFunction, writes: bool) -> DepthStencilDescriptor {
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = compare;
    state.depth_write_enabled = writes;
    state
}

/// A case of this family.
pub struct DepthPastRange {
    name: &'static str,
    fragment: &'static str,
    rows: fn() -> Vec<Row>,
}

/// The family.
pub fn all() -> Vec<DepthPastRange> {
    vec![
        DepthPastRange {
            name: "depth-outputs-past-range",
            fragment: "dpr_output",
            rows: outputs,
        },
        DepthPastRange {
            name: "depth-bias-past-range",
            fragment: "dpr_position",
            rows: biases,
        },
    ]
}

impl Case for DepthPastRange {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            for entry in [FIXTURE.entry, self.fragment] {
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
        let clears = [CLEAR, COLOR_CLEAR].map(|clear| clear.to_bits().to_le_bytes());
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
            Input::bytes("clears", &clears.concat()),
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
        let writing = made(
            sites,
            "state/always",
            side.depth_stencil_state(&state(CompareFunction::Always, true)),
        )?;
        let testing = made(
            sites,
            "state/equal",
            side.depth_stencil_state(&state(CompareFunction::Equal, false)),
        )?;
        let mut formats = Vec::new();
        for (name, format, _) in FORMATS {
            let mut spec = RenderPipelineSpec::new(FIXTURE.entry, self.fragment, &COLORS);
            spec.depth_format = Some(format);
            formats.push((
                made(
                    sites,
                    &format!("pipeline/{name}"),
                    side.render_pipeline(library, &spec),
                )?,
                made(
                    sites,
                    &format!("target/{name}"),
                    side.target(&TargetSpec::plain(format, [SIDE; 2])),
                )?,
            ));
        }
        let rows = (self.rows)();
        let texels = rows.len() * 2 * TARGET_BYTES as usize;
        let read_back = made(sites, "buffer/read-back", side.zeroed_buffer(texels))?;
        let counts = made(sites, "buffer/counts", side.zeroed_buffer(rows.len() * 16))?;

        let mut work = Vec::with_capacity(rows.len() * 3);
        for (at, row) in rows.iter().enumerate() {
            let (pipeline, depth) = formats[row.format];
            let mut viewport = ViewportRect::new([0.0; 2], [f64::from(SIDE); 2]);
            viewport.depth = [0.0, row.far];
            let mut steps = vec![
                RenderStep::Viewport(viewport),
                RenderStep::Pipeline(pipeline),
                RenderStep::DepthClip(row.clip),
            ];
            let z = match row.past {
                Past::Output(depth) => {
                    steps.push(RenderStep::FragmentBytes {
                        bytes: depth.to_le_bytes().to_vec(),
                        index: 0,
                    });
                    0.5
                }
                Past::Bias { z, bias } => {
                    steps.push(RenderStep::DepthBias(DepthBiasValues::new(bias, 0.0, 0.0)));
                    z
                }
            };
            steps.push(RenderStep::VertexBytes {
                bytes: z.to_le_bytes().to_vec(),
                index: 0,
            });
            for (draw, state) in [writing, testing].into_iter().enumerate() {
                steps.extend([
                    RenderStep::DepthStencilState(state),
                    RenderStep::VisibilityResultMode {
                        mode: VisibilityResultMode::Counting,
                        offset: (16 * at + 8 * draw) as u64,
                    },
                    RenderStep::Draw {
                        primitive: PrimitiveType::Triangle,
                        first: 0,
                        count: 3,
                        instances: 1,
                    },
                ]);
            }
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(color, [COLOR_CLEAR; 4])])
                    .with_depth(PassDepth::cleared(depth, CLEAR))
                    .counting_into(counts)
                    .drawing(steps),
            ));
            for (plane, texture) in [color, depth].into_iter().enumerate() {
                work.push(RenderWork::ReadTexture {
                    texture,
                    into: read_back,
                    offset: (2 * at + plane) as u64 * u64::from(TARGET_BYTES),
                    row_pitch: ROW_PITCH,
                    size: [SIDE; 2],
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                });
            }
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
            side.read_buffer(counts, 0, rows.len() * 16),
            |_| Value::Absent,
        )?;
        for (at, ((row, texels), counts)) in (rows.iter())
            .zip(bytes.chunks(2 * TARGET_BYTES as usize))
            .zip(counted.chunks(16))
            .enumerate()
        {
            let refused = (3 * at..3 * at + 3).find_map(|piece| outcome.refusal(piece));
            let (color, depth) = texels.split_at(TARGET_BYTES as usize);
            let count = |draw: usize| {
                let bytes = counts[8 * draw..8 * draw + 8].try_into();
                Observed::value(Value::Uint(u64::from_le_bytes(bytes.expect("eight bytes"))))
            };
            let node = Node::branch(row.name.clone(), Vec::new())
                .with(Node::leaf(
                    "stored",
                    Observed::value(words(depth, FORMATS[row.format].2)),
                ))
                .with(Node::leaf(
                    "position-z",
                    Observed::value(match row.past {
                        Past::Output(_) => words(color, 4),
                        Past::Bias { .. } => thousandths(color),
                    }),
                ))
                .with(Node::leaf("drawn", count(0)))
                .with(Node::leaf("equal", count(1)));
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

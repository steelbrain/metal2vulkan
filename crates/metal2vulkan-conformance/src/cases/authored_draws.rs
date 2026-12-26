//! Draws of the committed fixtures' vertex and fragment functions over inputs stated as data.
//!
//! The rows are the authored cases of those two stages, by the list the kernels' family reads
//! ([`super::programs`]): the lines of `programs.tsv` whose state begins with `draws`. Each is one
//! render pass, stated and run as a row of [`super::fixture_draws`] is; this module reads the
//! authored case as such a row.
//!
//! An authored case states one function. The one beside it is a fixture too, named in the row's
//! state (`stages/...`): a vertex function of one triangle over the whole target, which gives each
//! input of the fragment function a value, or a fragment function that writes the position or the
//! output a vertex function's case observes. A vertex function whose case observes a buffer draws
//! without rasterization.
//!
//! The answer is what the authored case selects of what the pass leaves: a target, whole or its
//! first texels, each sample of one of several samples, or bytes of a buffer. It is compared
//! exactly.

use super::fixture_draws::{FixtureDraws, Named, Text};
use super::programs::{authored, listed, silent, Rest, Row};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, RUNTIME_TEXT};
use serde::Deserialize;
use serde_json::{json, Map, Value};

/// The generated vertex function of a fragment function's case, and the generated fragment function
/// of a vertex function's.
const PASSTHROUGH: &str = "metal2vulkan_passthrough_vertex";
const OBSERVER: &str = "metal2vulkan_observer_fragment";

/// The notices a case's pipelines announce, as [`super::fixture_draws`] states its own.
pub(super) const NOTICES: &[(Degradation, &[&str])] = &[
    (
        Degradation::ArgumentPixelSamplerScaling,
        &["draws-tail-argument-samplers"],
    ),
    (
        Degradation::CappedLodBias,
        &["draws-a2-fragment-bias-clamp"],
    ),
    (
        Degradation::ClippedCoverageSplit,
        &[
            "draws-coverage-loop",
            "draws-coverage-natural",
            "draws-sample-rate",
        ],
    ),
    (
        Degradation::DeviceFragmentRuns,
        &[
            "draws-coverage-loop",
            "draws-coverage-natural",
            "draws-multisample",
            "draws-stx-stencil-ms",
        ],
    ),
    (
        Degradation::DeviceInterpolation,
        &[
            "draws-coverage-loop",
            "draws-coverage-natural",
            "draws-fca-vertex-absent-attribute",
            "draws-fragment-varying-color",
            "draws-k7-tess-quad-probe",
            "draws-multisample",
            "draws-pull-model-divergent",
            "draws-tail-argument-samplers",
            "draws-tail-argument-sparse-samples",
            "draws-tessellation",
            "draws-vertex-amplification-id-layer",
            "draws-vertex-varying-triangle",
        ],
    ),
    (
        Degradation::DeviceInterpolationOffset,
        &["draws-pull-model-divergent"],
    ),
    (
        Degradation::ExtrapolatedInterpolation,
        &[
            "draws-coverage-loop",
            "draws-coverage-natural",
            "draws-pull-model-divergent",
        ],
    ),
    (
        Degradation::FragmentSimdgroupGrouping,
        &[
            "draws-fragment-discard-hoist",
            "draws-gsm2-fill-moduli",
            "draws-gsm2-helper-threads",
            "draws-gsm2-helper-threads-msl22",
            "draws-gsm2-quad-ops",
        ],
    ),
    (
        Degradation::HalfOutputFastMathBlend,
        &[
            "draws-smp-constexpr-array",
            "draws-tail-argument-sparse-samples",
        ],
    ),
    (Degradation::LoopedSampleOutputs, &["draws-sample-rate"]),
    (
        Degradation::PixelSamplerScaling,
        &[
            "draws-a4-fragment-select-sample",
            "draws-air-1-8-sampling",
            "draws-mip-level-sampling",
            "draws-unk-calculate-lod",
        ],
    ),
    (
        Degradation::QuadsSplitByClipping,
        &[
            "draws-fragment-discard-hoist",
            "draws-gsm2-helper-threads",
            "draws-gsm2-helper-threads-msl22",
            "draws-gsm2-quad-ops",
        ],
    ),
    (
        Degradation::ReductionOrder,
        &["draws-gsm2-simd-products", "draws-rvc-simd-vertex"],
    ),
    (
        Degradation::RestrictedDepthUpload,
        &[
            "draws-abt-descriptor-sets",
            "draws-sample-rate",
            "draws-unk-calculate-lod",
        ],
    ),
    (Degradation::StencilOutputOverlap, &["draws-stx-stencil"]),
    (
        Degradation::TessellationFactorEdgeCases,
        &[
            "draws-icb-render-patch-template",
            "draws-k7-tess-quad-domain",
            "draws-k7-tess-quad-probe",
            "draws-k7-tess-triangle-domain",
            "draws-k7-tess-triangle-probe",
            "draws-men2-eight-bit-points",
            "draws-tessellation",
        ],
    ),
    (
        Degradation::TessellationFractionalSpacing,
        &[
            "draws-k7-tess-quad-domain",
            "draws-k7-tess-quad-probe",
            "draws-k7-tess-triangle-domain",
        ],
    ),
    (
        Degradation::TessellationTriangleOrder,
        &[
            "draws-icb-render-patch-template",
            "draws-k7-tess-quad-domain",
            "draws-k7-tess-quad-probe",
            "draws-k7-tess-triangle-domain",
            "draws-k7-tess-triangle-probe",
            "draws-men2-eight-bit-points",
            "draws-tessellation",
        ],
    ),
    (
        Degradation::TessellationWinding,
        &[
            "draws-icb-render-patch-template",
            "draws-k7-tess-quad-domain",
            "draws-k7-tess-quad-probe",
            "draws-k7-tess-triangle-domain",
            "draws-k7-tess-triangle-probe",
            "draws-men2-eight-bit-points",
            "draws-tessellation",
        ],
    ),
    (
        Degradation::UnorderedFetchWithinDraw,
        &[
            "draws-exf-fetch-blend",
            "draws-exf-fetch-count",
            "draws-exf-fetch-three",
            "draws-exf2-fetch-unwritten",
            "draws-msf-fetch-ms",
        ],
    ),
    (
        Degradation::VertexSimdgroupGrouping,
        &[
            "draws-gsm2-fill-moduli",
            "draws-gsm2-quad-ops",
            "draws-gsm2-simd-products",
            "draws-gsm2-vertex-quad-permutes",
            "draws-gsm2-vertex-votes-shifts",
            "draws-rvc-simd-vertex",
        ],
    ),
];

/// The family's cases, one a fixture, in the list's order.
pub fn all() -> Vec<FixtureDraws> {
    let mut cases: Vec<FixtureDraws> = Vec::new();
    for row in listed().into_iter().filter(Row::draws) {
        let named = Named {
            case: row.case,
            fixture: row.fixture,
            row: row.title,
        };
        FixtureDraws::push(&mut cases, named, Text::Authored(row));
    }
    cases
}

/// What an authored case of a vertex or a fragment function states.
#[derive(Debug, Deserialize)]
struct Authored {
    stage: String,
    entry: String,
    compare: Value,
    output: Selected,
    #[serde(default)]
    raster_sample_count: Option<u32>,
    #[serde(default)]
    render_targets: Vec<Attachment>,
    #[serde(default)]
    depth_stencil: Option<DepthStencil>,
    #[serde(default)]
    render_pass_rate_map: Option<RateMap>,
    #[serde(default)]
    draw: Option<Map<String, Value>>,
    #[serde(default)]
    tessellation: Option<Patches>,
    #[serde(default)]
    vertex_inputs: Vec<Attribute>,
    #[serde(default)]
    vertex_observation: Option<Value>,
    #[serde(default)]
    buffers: Vec<Value>,
    #[serde(default)]
    function_constants: Vec<Value>,
    #[serde(default)]
    textures: Vec<Value>,
    #[serde(default)]
    texture_arrays: Vec<TextureArray>,
    #[serde(default)]
    samplers: Vec<Value>,
    #[serde(default)]
    argument_buffer_buffers: Vec<Value>,
    #[serde(default)]
    argument_buffer_textures: Vec<Value>,
    #[serde(default)]
    argument_buffer_samplers: Vec<Value>,
    /// What the generated vertex function writes, which its text holds.
    #[serde(default, rename = "varying_values")]
    _varying_values: Value,
    #[serde(flatten)]
    rest: Rest,
}

/// The part of what the pass leaves that is the answer.
#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Selected {
    RenderTarget {
        index: u32,
        origin: [u32; 2],
        dimensions: [u32; 2],
    },
    Depth {
        origin: [u32; 2],
        dimensions: [u32; 2],
    },
    Stencil {
        origin: [u32; 2],
        dimensions: [u32; 2],
    },
    Buffer {
        binding: u32,
        offset: usize,
        length: usize,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attachment {
    index: u32,
    format: String,
    dimensions: [u32; 2],
    initial_bytes_b64: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DepthStencil {
    dimensions: [u32; 2],
    #[serde(default)]
    initial_depth_b64: Option<String>,
    #[serde(default)]
    initial_stencil_b64: Option<String>,
    #[serde(default)]
    state: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RateMap {
    screen_size: [u32; 2],
    layers: Value,
}

/// The buffer of one attribute.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attribute {
    location: u32,
    format: String,
    stride: u32,
    #[serde(default)]
    dynamic_stride: bool,
    bytes_b64: String,
}

/// Textures at consecutive indices from `binding`, the elements of one array argument.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TextureArray {
    binding: u32,
    role: String,
    texture_type: String,
    format: String,
    elements: Vec<Map<String, Value>>,
}

/// A draw of patches, each reading its own factors, the same in every instance.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Patches {
    factors: Vec<Factors>,
    instance_count: u32,
    amplification_count: u32,
    control_points: Vec<Attribute>,
    patch_inputs: Vec<Attribute>,
    #[serde(default)]
    partition_mode: Option<String>,
    #[serde(default)]
    output_winding: Option<String>,
    #[serde(default)]
    cull_mode: Option<String>,
}

/// One patch's factors, the bits of `half`s.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Factors {
    edge_f16: Vec<u16>,
    inside_f16: Vec<u16>,
}

/// The line of [`super::fixture_draws`]'s list that states the pass of `row`'s authored case.
pub(super) fn line(row: &Row) -> Result<String, String> {
    let case: Authored = serde_json::from_value(authored(row)?)
        .map_err(|error| format!("{}: {error}", row.title))?;
    let pass = (case.pass(row)).map_err(|why| format!("{}: {why}", row.title))?;
    Ok(pass.to_string())
}

impl Authored {
    /// The pass the case states, as a row of draws.
    fn pass(&self, row: &Row) -> Result<Value, String> {
        silent(&self.rest)?;
        if self.compare != json!({"kind": "exact"}) {
            return Err(format!("a comparison of {}", self.compare));
        }
        let rasterizes = self.stage == "fragment" || self.vertex_observation.is_some();
        let samples = self.raster_sample_count.unwrap_or(1);
        let mut pass = Map::new();
        pass.insert("size".to_owned(), json!(self.size()?));
        pass.insert("raster_sample_count".to_owned(), json!(samples));
        let mut targets: Vec<Value> = (self.render_targets.iter())
            .map(|target| self.color(target, samples))
            .collect::<Result<_, _>>()?;
        if !rasterizes {
            // Metal makes no encoder of a pass without an attachment; nothing draws into it.
            targets = vec![json!({
                "index": 0, "format": "r8_unorm", "clear": [0, 0, 0, 0], "answer": false,
            })];
        }
        pass.insert("render_targets".to_owned(), targets.into());
        if let Some(held) = &self.depth_stencil {
            let (depth, stencil) = match &self.output {
                Selected::Depth { origin, dimensions }
                | Selected::Stencil { origin, dimensions }
                    if *origin != [0, 0] || *dimensions != held.dimensions =>
                {
                    return Err("a part of a depth or stencil target".to_owned());
                }
                Selected::Depth { .. } => (true, false),
                Selected::Stencil { .. } => (false, true),
                _ => (false, false),
            };
            for (name, format, bytes, answer) in [
                ("depth", "depth32_float", &held.initial_depth_b64, depth),
                ("stencil", "stencil8", &held.initial_stencil_b64, stencil),
            ] {
                let Some(bytes) = bytes else { continue };
                pass.insert(
                    name.to_owned(),
                    json!({
                        "format": format, "bytes_b64": bytes, "answer": answer,
                        "samples": samples > 1,
                    }),
                );
            }
        }
        if row.layered() {
            pass.insert("layers".to_owned(), 1.into());
        }
        if let Some(map) = &self.render_pass_rate_map {
            let stated = json!({"screen": map.screen_size, "layers": map.layers});
            pass.insert("rate_map".to_owned(), stated);
            pass.insert("viewport".to_owned(), json!(map.screen_size));
        }
        pass.insert(
            "draws".to_owned(),
            vec![self.drawn(row, rasterizes)?].into(),
        );
        Ok(pass.into())
    }

    /// The targets' one size. A pass without one is a single pixel, or no pixel at all.
    fn size(&self) -> Result<[u32; 2], String> {
        let sizes = (self.render_targets.iter().map(|target| target.dimensions))
            .chain(self.depth_stencil.iter().map(|held| held.dimensions));
        let mut size = None;
        for held in sizes {
            if *size.get_or_insert(held) != held {
                return Err("targets of two sizes".to_owned());
            }
        }
        Ok(size.unwrap_or([1, 1]))
    }

    fn color(&self, target: &Attachment, samples: u32) -> Result<Value, String> {
        let mut stated = json!({
            "index": target.index, "format": target.format,
            "bytes_b64": target.initial_bytes_b64, "answer": false, "samples": samples > 1,
        });
        let answer = match &self.output {
            Selected::RenderTarget {
                index,
                origin,
                dimensions,
            } if *index == target.index => (origin, dimensions),
            _ => return Ok(stated),
        };
        let (origin, dimensions) = answer;
        if *origin != [0, 0] || (samples > 1 && *dimensions != target.dimensions) {
            return Err("a part of a target from inside it".to_owned());
        }
        stated["answer"] = true.into();
        if *dimensions != target.dimensions {
            stated["answer_size"] = json!(dimensions);
        }
        Ok(stated)
    }

    /// The case's one draw.
    fn drawn(&self, row: &Row, rasterizes: bool) -> Result<Value, String> {
        let mut draw = match (&self.draw, &self.tessellation) {
            (Some(draw), None) => draw.clone(),
            (None, Some(_)) => Map::new(),
            _ => return Err("one draw is of vertices or of patches".to_owned()),
        };
        let (own, layout) = self.own_stage(row)?;
        let beside = |entry: &str| -> Result<Value, String> {
            let fixture = row
                .beside()
                .ok_or("the row names no stage beside its own")?;
            Ok(json!({"entry": entry, "fixture": fixture}))
        };
        match self.stage.as_str() {
            "fragment" => {
                draw.insert("vertex".to_owned(), beside(PASSTHROUGH)?);
                draw.insert("fragment".to_owned(), own);
            }
            "vertex" => {
                draw.insert("vertex".to_owned(), own);
                if rasterizes {
                    draw.insert("fragment".to_owned(), beside(OBSERVER)?);
                }
                if let Some(layout) = layout {
                    draw.insert("vertex_descriptor".to_owned(), layout);
                }
            }
            other => return Err(format!("a {other} function")),
        }
        draw.insert("rasterize".to_owned(), rasterizes.into());
        draw.insert("topology".to_owned(), self.draw.is_some().into());
        if let Some(patches) = &self.tessellation {
            draw.insert("patches".to_owned(), patches.stated(row)?);
            let cull = patches.cull_mode.as_deref().unwrap_or("none");
            draw.insert("state".to_owned(), json!({"cull": cull}));
        }
        if let Some(held) = &self.depth_stencil {
            draw.insert("state".to_owned(), held.state());
        }
        Ok(draw.into())
    }

    /// The case's own function with what it binds, and the layout of its attributes, each read from
    /// a buffer of its own at the highest index no other buffer takes.
    fn own_stage(&self, row: &Row) -> Result<(Value, Option<Value>), String> {
        let mut buffers = self.buffers.clone();
        if let Selected::Buffer {
            binding,
            offset,
            length,
        } = &self.output
        {
            let of = (buffers.iter_mut())
                .find(|buffer| buffer["binding"] == json!(binding))
                .ok_or_else(|| format!("no buffer at {binding}"))?;
            of["answer"] = json!([offset, length]);
        }
        let taken: Vec<u64> = (buffers.iter())
            .filter_map(|buffer| buffer["binding"].as_u64())
            .collect();
        let steps = [
            ("per_vertex", &self.vertex_inputs[..]),
            (
                "per_patch_control_point",
                (self.tessellation.as_ref()).map_or(&[][..], |of| &of.control_points),
            ),
            (
                "per_patch",
                (self.tessellation.as_ref()).map_or(&[][..], |of| &of.patch_inputs),
            ),
        ];
        let mut inputs: Vec<(&str, &Attribute)> = (steps.into_iter())
            .flat_map(|(step, of)| of.iter().map(move |input| (step, input)))
            .collect();
        inputs.sort_by_key(|(_, input)| input.location);
        let slots = (0..31u64).rev().filter(|slot| !taken.contains(slot));
        let (mut attributes, mut layouts) = (Vec::new(), Vec::new());
        for ((step, input), slot) in inputs.into_iter().zip(slots) {
            attributes.push(json!({
                "index": input.location, "format": input.format, "buffer": slot,
            }));
            layouts.push(json!({
                "buffer": slot, "stride": input.stride, "step": step,
                "dynamic": input.dynamic_stride,
            }));
            buffers.push(json!({
                "binding": slot, "role": "input", "bytes_b64": input.bytes_b64,
            }));
        }
        let layout =
            (!attributes.is_empty()).then(|| json!({"attributes": attributes, "layouts": layouts}));

        let mut stage = Map::new();
        stage.insert("entry".to_owned(), self.entry.as_str().into());
        // Metal makes no pipeline of a function a constant gates but through its constant values,
        // which may be none.
        let text = Fixture::new(row.fixture).text(RUNTIME_TEXT)?;
        if text.contains("air.function_constant") || !self.function_constants.is_empty() {
            let constants = self.function_constants.clone();
            stage.insert("function_constants".to_owned(), constants.into());
        }
        let mut textures = self.textures.clone();
        textures.extend(self.texture_arrays.iter().flat_map(TextureArray::textures));
        for (name, of) in [
            ("buffers", &buffers),
            ("textures", &textures),
            ("samplers", &self.samplers),
            ("argument_buffer_buffers", &self.argument_buffer_buffers),
            ("argument_buffer_textures", &self.argument_buffer_textures),
            ("argument_buffer_samplers", &self.argument_buffer_samplers),
        ] {
            if !of.is_empty() {
                stage.insert(name.to_owned(), of.clone().into());
            }
        }
        Ok((stage.into(), layout))
    }
}

impl DepthStencil {
    /// The draw's depth and stencil state: the one the case states, or, where it states none, the
    /// one that writes what the function gives each aspect the pass holds.
    fn state(&self) -> Value {
        if let Some(state) = &self.state {
            return state.clone();
        }
        let mut state = Map::new();
        if self.initial_depth_b64.is_some() {
            state.insert("depth_compare".to_owned(), "always".into());
            state.insert("depth_write".to_owned(), true.into());
        }
        if self.initial_stencil_b64.is_some() {
            let face = json!({
                "compare": "always", "stencil_failure": "keep", "depth_failure": "keep",
                "depth_stencil_pass": "replace",
            });
            state.insert("front".to_owned(), face.clone());
            state.insert("back".to_owned(), face);
        }
        state.into()
    }
}

impl TextureArray {
    /// Each element as the texture it is, at its own index.
    fn textures(&self) -> impl Iterator<Item = Value> + '_ {
        (self.binding..).zip(&self.elements).map(|(binding, of)| {
            let mut texture = of.clone();
            for (name, value) in [
                ("binding", json!(binding)),
                ("role", json!(self.role)),
                ("texture_type", json!(self.texture_type)),
                ("format", json!(self.format)),
            ] {
                texture.insert(name.to_owned(), value);
            }
            texture.into()
        })
    }
}

impl Patches {
    fn stated(&self, row: &Row) -> Result<Value, String> {
        if self.amplification_count != 1 {
            return Err("an amplified draw of patches".to_owned());
        }
        let words = (self.factors.iter()).flat_map(|of| of.edge_f16.iter().chain(&of.inside_f16));
        let factors: Vec<Value> = words.map(|word| json!(word)).collect();
        Ok(json!({
            "control_points": row.patch_points().ok_or("the row states no control points")?,
            "count": self.factors.len(),
            "factors": {"u16": factors},
            "partition": self.partition_mode.as_deref().unwrap_or("integer"),
            "winding": self.output_winding.as_deref().unwrap_or("counter_clockwise"),
            "instances": self.instance_count,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::Case;
    use std::collections::BTreeSet;

    /// Every listed row states a pass the runner reads, of fixtures that hold the functions it
    /// names, and no two cases share a name.
    #[test]
    fn every_authored_draw_states_a_pass_the_family_runs() {
        let mut cases = BTreeSet::new();
        for case in all() {
            case.states_what_runs("draws-");
            assert!(
                cases.insert(case.name()),
                "{} is in two places",
                case.name()
            );
        }
        assert!(!cases.is_empty(), "no authored draw is listed");
    }

    /// A pass's targets have one size, and a part of one is its first texels.
    #[test]
    fn a_target_of_another_size_is_refused() {
        let case = |size: [u32; 2], origin: [u32; 2]| -> Authored {
            serde_json::from_value(json!({
                "stage": "fragment", "entry": "f", "compare": {"kind": "exact"},
                "output": {
                    "kind": "render_target", "index": 0, "origin": origin, "dimensions": [1, 1],
                },
                "render_targets": [
                    {"index": 0, "format": "r32_uint", "dimensions": [2, 1], "initial_bytes_b64": ""},
                    {"index": 1, "format": "r32_uint", "dimensions": size, "initial_bytes_b64": ""},
                ],
            }))
            .expect("a case")
        };
        assert_eq!(case([2, 1], [0, 0]).size(), Ok([2, 1]));
        assert!(case([1, 1], [0, 0]).size().is_err());
        let part = |of: &Authored| of.color(&of.render_targets[0], 1);
        let first = part(&case([2, 1], [0, 0])).expect("its first texels");
        assert_eq!(first["answer_size"], json!([1, 1]));
        assert!(part(&case([2, 1], [1, 0])).is_err());
    }
}

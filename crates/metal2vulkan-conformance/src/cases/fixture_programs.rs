//! Kernels of the committed fixtures that no authored case dispatches, over inputs written here.
//!
//! `fixture-kernels.jsonl` holds the rows, one JSON object a line: the case and the row by name,
//! the fixture, and then what an authored case of `metal2vulkan-validation` states of a kernel, by
//! the same names ([`super::programs`] runs both). Three things are written shorter:
//!
//! * a resource's bytes and a function constant's are values: `"u32": [1, 2]`. A list under a type
//!   (`TYPES`) holds numbers, bit patterns (`"0x7e00"`), the words `"nan"`, `"inf"` and `"-inf"`,
//!   progressions `[first, step, count]`, and `{"times": 3, "of": [..]}`; `"zeros": 64` is 64
//!   bytes of 0;
//! * `"answer": true` on a buffer or a texture has its bytes, or its level 0, compared, and
//!   `"answer": [offset, length]` that part of a buffer. A resource without a `role` is an
//!   input, and with an answer one the kernel writes;
//! * `"grid"` and `"threads"` are the dispatch, a size's missing axes are 1, and the stage and the
//!   exact comparison go without saying; `"stage_in_region"` is the origin and the size of the
//!   stage-in region.
//!
//! And one more is stated: `"argument_buffer_bound"` has a member of an argument buffer name a
//! resource the row binds too, `{"buffer_binding": 1, "field_offset": 24, "names": {"buffer": 6}}`,
//! so that what the kernel writes through the member can be an answer. The resource may be such a
//! buffer itself, whose own members are stated before the member that names it. One the kernel
//! does not declare as an argument is stated past Metal's tables, a buffer from 31 on and a texture
//! from 128 on, and is made resident and not bound.
//!
//! `cost`, on a case's first row, is what a run in parts deals the case out by ([`Case::cost`]).
//!
//! `why` says what a row's inputs are there to show, where the fixture's own comment does not. A
//! case is one fixture, so a crash or a refusal names the shader; **to rerun a row that differs**,
//! run its case alone, `conformance replay fixture-NAME`. The shader's source is the fixture's
//! `.metal` under `crates/metal2vulkan-validation/fixtures/public/`.
//!
//! Every answer compares exactly: the inputs are chosen so that each value a kernel computes from
//! them is one the specifications give. Nothing here can fault a GPU: small dispatches, bounded
//! loops, and every access inside a resource, or outside a texture, where Metal defines it.

use super::programs::{refused_row, samples, Bench, Program};
use crate::allowance::Allowance;
use crate::case::{Abort, Case, Failure, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::replay::notice_allowance;
use crate::transcript::{Node, Sites};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Map, Value};

/// The rows.
const LIST: &str = include_str!("../../fixture-kernels.jsonl");

/// The notices a case's pipelines or textures announce beside the device's own arithmetic
/// ([`crate::replay::NATIVE_NOTES`]), by the cases that provoke them. None loosens an answer.
const NOTICES: &[(Degradation, &[&str])] = &[
    (
        Degradation::ArgumentPixelSamplerScaling,
        &[
            "fixture-forms-handles-by-reference",
            "fixture-held-members-macos11",
            "fixture-held-members-macos26",
            "fixture-msf-runtime-samplers",
            "fixture-parked-heap-handles",
            "fixture-pph-accesses",
            "fixture-px-edges",
            "fixture-unbound-handles",
            "fixture-unv-runtime-levels",
        ],
    ),
    (
        Degradation::BicubicFilterArithmetic,
        &["fixture-wrg-sampler-positions", "fixture-xr-bicubic"],
    ),
    (
        Degradation::CubeGradientFootprint,
        &[
            "fixture-ani-cube-grad",
            "fixture-msl-sample-gradients",
            "fixture-unk-cube-grad-table",
        ],
    ),
    (
        Degradation::CubeGradientFootprint,
        &["fixture-forms-texture-functions"],
    ),
    (
        Degradation::DeviceReconvergence,
        &[
            "fixture-forms-switch-into-a-loop",
            "fixture-pad-simd-shape",
            "fixture-rows-attend",
            "fixture-simd-divergent",
            "fixture-simd-masks",
            "fixture-simd-ops",
            "fixture-simd-uniform",
            "fixture-sums-in-a-branch",
            "fixture-unit-axes-walk",
            "fixture-workloads",
            "fixture-workloads-repeated-sums",
        ],
    ),
    (
        Degradation::F16FmaDoubleRounding,
        &[
            "fixture-forms-matrix-numbers",
            "fixture-forms-seldom-operands",
            "fixture-simd-matrix",
        ],
    ),
    (
        Degradation::PixelSamplerScaling,
        &[
            "fixture-a2-clamp-to-zero",
            "fixture-a8r-targets",
            "fixture-forms-texture-functions",
            "fixture-fpv-rgbx-textures",
            "fixture-function-constant-interface",
            "fixture-gated-arguments-macos12",
            "fixture-gated-arguments-macos26",
            "fixture-handles",
            "fixture-heap-samples",
            "fixture-kernel-texture-unit-bit-test",
            "fixture-msf-runtime-samplers",
            "fixture-placed-by-constants-macos12",
            "fixture-placed-by-constants-macos26",
            "fixture-px-edges",
            "fixture-rgbx-sample-half",
            "fixture-rows",
            "fixture-rrp-mirror-clamp",
            "fixture-sampling",
            "fixture-sampling-completion",
            "fixture-sampling-tail",
            "fixture-unv-runtime-levels",
            "fixture-workloads",
            "fixture-xr-bicubic",
        ],
    ),
    (
        Degradation::ReductionOrder,
        &[
            "fixture-forms-group-functions",
            "fixture-forms-group-numbers",
            "fixture-forms-matrix-numbers",
            "fixture-forms-products-of-odd-numbers",
            "fixture-forms-seldom-operands",
            "fixture-rows-attend",
            "fixture-simd-matrix",
            "fixture-simd-ops",
            "fixture-simd-uniform",
            "fixture-sums-in-a-branch",
            "fixture-workloads-repeated-sums",
        ],
    ),
    (
        Degradation::RestrictedDepthRange,
        &[
            "fixture-forms-arrays-of-texture-shapes",
            "fixture-forms-shapes-in-argument-buffers",
            "fixture-msf-compare-filter",
            "fixture-rows",
            "fixture-sampling",
            "fixture-wrg-gather-depth-positions",
        ],
    ),
    (
        Degradation::RestrictedDepthUpload,
        &[
            "fixture-depth-fill",
            "fixture-forms-arrays-of-texture-shapes",
            "fixture-forms-block-reads",
            "fixture-forms-level-queries",
            "fixture-forms-null-textures",
            "fixture-forms-shapes-in-argument-buffers",
            "fixture-forms-texture-functions",
            "fixture-handles",
            "fixture-kernel-block-read",
            "fixture-msf-compare-filter",
            "fixture-msl-texture-sizes",
            "fixture-psc-sample-coverage",
            "fixture-read-sampler-loop",
            "fixture-rows",
            "fixture-sampling",
            "fixture-texture-ops",
            "fixture-wrg-gather-depth-positions",
        ],
    ),
    (
        Degradation::SwizzledOpaqueBlackBorder,
        &["fixture-handles", "fixture-px-edges", "fixture-xr-bicubic"],
    ),
    (
        Degradation::ThreadPointerBits,
        &[
            "fixture-forms-threadgroup-pointers",
            "fixture-pointer-bytes",
        ],
    ),
    (Degradation::ViewBaseTexelOffset, &["fixture-xr-bicubic"]),
];

/// The types a list of values has, with the bytes of one.
const TYPES: [(&str, usize); 10] = [
    ("u8", 1),
    ("i8", 1),
    ("u16", 2),
    ("i16", 2),
    ("f16", 2),
    ("u32", 4),
    ("i32", 4),
    ("f32", 4),
    ("u64", 8),
    ("i64", 8),
];

/// What names a row.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Named {
    case: &'static str,
    fixture: &'static str,
    entry: &'static str,
    row: &'static str,
    /// How many common cases' time the case takes ([`Case::cost`]), stated on its first row where it
    /// is many.
    cost: Option<u32>,
}

/// One line of the list.
#[derive(Clone, Copy, Debug)]
struct Row {
    named: Named,
    line: &'static str,
}

/// The kernels of one fixture, over the rows the list holds for it.
pub struct FixturePrograms {
    rows: Vec<Row>,
}

/// The family's cases, in the list's order.
pub fn all() -> Vec<FixturePrograms> {
    let mut cases: Vec<FixturePrograms> = Vec::new();
    for line in LIST.lines() {
        let named = serde_json::from_str::<Named>(line)
            .unwrap_or_else(|error| panic!("fixture-kernels.jsonl: {error}: {line}"));
        let row = Row { named, line };
        match cases.last_mut() {
            Some(case) if case.rows[0].named.case == named.case => case.rows.push(row),
            _ => cases.push(FixturePrograms { rows: vec![row] }),
        }
    }
    cases
}

impl Row {
    /// What the line states, as an authored case would.
    fn stated(&self) -> Result<Value, String> {
        let mut row: Map<String, Value> =
            serde_json::from_str(self.line).map_err(|error| error.to_string())?;
        for name in ["case", "fixture", "row", "why", "cost"] {
            row.remove(name);
        }
        let mut dispatch = Map::new();
        for (name, field) in [("grid", "grid"), ("threads", "threads_per_threadgroup")] {
            let size = row.remove(name).ok_or_else(|| format!("no {name}"))?;
            dispatch.insert(field.to_owned(), three_axes(size));
        }
        if let Some(region) = row.remove("stage_in_region") {
            let [origin, size]: [Value; 2] =
                serde_json::from_value(region).map_err(|error| error.to_string())?;
            let region = json!({"origin": origin, "size": size});
            dispatch.insert("stage_in_region".to_owned(), region);
        }
        row.insert("dispatch".to_owned(), dispatch.into());
        row.insert("stage".to_owned(), "kernel".into());
        row.insert("compare".to_owned(), json!({"kind": "exact"}));
        let mut answers = Vec::new();
        for kind in ["buffers", "textures", "argument_buffer_textures"] {
            for resource in (row.get_mut(kind).and_then(Value::as_array_mut))
                .into_iter()
                .flatten()
            {
                written_out(resource)?;
                answers.extend(answered(kind, resource)?);
            }
        }
        for (name, value) in &mut row {
            let held = matches!(
                name.as_str(),
                "argument_buffer_buffers" | "function_constants" | "kernel_stage_inputs"
            );
            for resource in value.as_array_mut().into_iter().flatten().filter(|_| held) {
                written_out(resource)?;
            }
        }
        if answers.is_empty() {
            return Err("nothing is an answer".to_owned());
        }
        row.insert("output".to_owned(), answers.remove(0));
        row.insert("also".to_owned(), answers.into());
        Ok(row.into())
    }

    fn program(&self) -> Result<Program, String> {
        let of = |why: String| format!("{}: {why}", self.named.row);
        let mut stated = self.stated().map_err(of)?;
        // A row states an imageblock by its size alone.
        if let Some(size) = stated.get_mut("imageblock") {
            *size = json!({"dimensions": size.take()});
        }
        let program =
            serde_json::from_value::<Program>(stated).map_err(|error| of(error.to_string()))?;
        program.check().map_err(of)?;
        Ok(program)
    }
}

/// `size` with the axes it leaves out, which are 1.
fn three_axes(mut size: Value) -> Value {
    if let Some(axes) = size.as_array_mut() {
        axes.resize(axes.len().max(3), 1.into());
    }
    size
}

/// `resource` with its values as `bytes_b64`, and a function constant's type as `scalar_type`.
pub(super) fn written_out(resource: &mut Value) -> Result<(), String> {
    let of = resource.as_object_mut().ok_or("a resource is an object")?;
    if let Some(size) = of.remove("dimensions") {
        of.insert("dimensions".to_owned(), three_axes(size));
    }
    let bound = ["binding", "buffer_binding"]
        .iter()
        .any(|name| of.contains_key(*name));
    let sized = of.contains_key("min_filter") || of.contains_key("length");
    if bound && !of.contains_key("role") && !sized {
        let role = match (of.contains_key("answer"), of.contains_key("texture_type")) {
            (false, _) => "input",
            (true, true) => "output",
            (true, false) => "in_out",
        };
        of.insert("role".to_owned(), role.into());
    }
    let mut bytes = None;
    if let Some(count) = of.remove("zeros") {
        let count = count.as_u64().ok_or("`zeros` is a count of bytes")?;
        bytes = Some(vec![0; count as usize]);
    }
    for (name, size) in TYPES {
        let Some(values) = of.remove(name) else {
            continue;
        };
        if bytes.is_some() {
            return Err("a resource's bytes are stated twice".to_owned());
        }
        let mut out = Vec::new();
        for value in values.as_array().ok_or("values are a list")? {
            append(&mut out, name, size, value)?;
        }
        let constant = of.contains_key("index") && !of.contains_key("format");
        if constant && !of.contains_key("scalar_type") {
            of.insert("scalar_type".to_owned(), name.into());
        }
        bytes = Some(out);
    }
    if let Some(bytes) = bytes {
        let text = base64::engine::general_purpose::STANDARD.encode(bytes);
        of.insert("bytes_b64".to_owned(), text.into());
    }
    Ok(())
}

/// The bytes of one item of a list of `name`s, `size` bytes each.
fn append(out: &mut Vec<u8>, name: &str, size: usize, item: &Value) -> Result<(), String> {
    let wrong = || format!("{item} is no {name}");
    if let Some([first, step, count]) = item.as_array().map(Vec::as_slice) {
        let count = count.as_u64().ok_or_else(wrong)?;
        if let (Some(first), Some(step)) = (first.as_i64(), step.as_i64()) {
            for at in 0..count as i64 {
                append(out, name, size, &(first + step * at).into())?;
            }
            return Ok(());
        }
        let (first, step) = (first.as_f64(), step.as_f64());
        let (first, step) = first.zip(step).ok_or_else(wrong)?;
        for at in 0..count {
            append(out, name, size, &(first + step * at as f64).into())?;
        }
        return Ok(());
    }
    if let Some(again) = item.as_object() {
        let times = again.get("times").and_then(Value::as_u64);
        let of = again.get("of").and_then(Value::as_array);
        let (times, of) = times.zip(of).ok_or_else(wrong)?;
        for item in (0..times).flat_map(|_| of) {
            append(out, name, size, item)?;
        }
        return Ok(());
    }
    let bits = item.as_str().and_then(|text| text.strip_prefix("0x"));
    let word = match (bits, name) {
        (Some(bits), _) => u64::from_str_radix(bits, 16).map_err(|_| wrong())?,
        (None, "f16" | "f32") => {
            let value = match item.as_str() {
                Some("nan") => f32::NAN,
                Some("inf") => f32::INFINITY,
                Some("-inf") => f32::NEG_INFINITY,
                _ => item.as_f64().ok_or_else(wrong)? as f32,
            };
            match name {
                "f16" => super::rgb10a2_srgb::half_bits(value).into(),
                _ => value.to_bits().into(),
            }
        }
        _ => (item.as_u64())
            .or_else(|| item.as_i64().map(|value| value as u64))
            .ok_or_else(wrong)?,
    };
    out.extend(&word.to_le_bytes()[..size]);
    Ok(())
}

/// The output `resource`'s `answer` states, an authored case's of a `kind`, if it is one.
pub(super) fn answered(kind: &str, resource: &mut Value) -> Result<Option<Value>, String> {
    let of = resource.as_object_mut().ok_or("a resource is an object")?;
    let Some(answer) = of.remove("answer") else {
        return Ok(None);
    };
    let binding = of.get("binding").cloned().unwrap_or(Value::Null);
    if kind == "textures" {
        let dimensions = of.get("dimensions").cloned().unwrap_or(Value::Null);
        return Ok(Some(json!({
            "kind": "texture", "binding": binding, "origin": [0, 0, 0], "dimensions": dimensions,
        })));
    }
    if kind == "argument_buffer_textures" {
        let of = |name: &str| of.get(name).cloned().unwrap_or(Value::Null);
        return Ok(Some(json!({
            "kind": "argument_buffer_texture", "buffer_binding": of("buffer_binding"),
            "field_offset": of("field_offset"), "origin": [0, 0, 0], "dimensions": of("dimensions"),
        })));
    }
    let text = of.get("bytes_b64").and_then(Value::as_str).unwrap_or("");
    let whole = (base64::engine::general_purpose::STANDARD.decode(text))
        .map_err(|error| error.to_string())?
        .len();
    let (offset, length) = match answer.as_array().map(Vec::as_slice) {
        Some([offset, length]) => (offset.clone(), length.clone()),
        _ => (0.into(), whole.into()),
    };
    Ok(Some(json!({
        "kind": "buffer", "binding": binding, "offset": offset, "length": length,
    })))
}

impl FixturePrograms {
    fn fixture(&self) -> Fixture {
        Fixture {
            name: self.rows[0].named.fixture,
            entry: self.rows[0].named.entry,
        }
    }

    /// What fills the multisample textures the kernels read, where they read any.
    fn fill(&self) -> Result<Option<Fixture>, String> {
        for row in &self.rows {
            if row.program()?.multisampled() {
                return Ok(Some(Fixture::new(samples::FIXTURE)));
            }
        }
        Ok(None)
    }
}

impl Case for FixturePrograms {
    fn name(&self) -> &'static str {
        self.rows[0].named.case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut entries: Vec<&str> = Vec::new();
        for row in &self.rows {
            if !entries.contains(&row.named.entry) {
                entries.push(row.named.entry);
            }
        }
        let mut shaders = self.fixture().shaders(&entries)?;
        if let Some(fill) = self.fill()? {
            shaders.extend(fill.shaders(&samples::ENTRIES)?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture().inputs()?;
        if let Some(fill) = self.fill()? {
            inputs.extend(fill.inputs()?.into_iter().map(|input| Input {
                name: format!("{} {}", fill.name, input.name),
                ..input
            }));
        }
        for row in &self.rows {
            let stated = row.stated()?.to_string();
            inputs.push(Input::bytes(row.named.row, stated.as_bytes()));
        }
        Ok(inputs)
    }

    fn allowances(&self) -> Vec<Allowance> {
        (NOTICES.iter())
            .filter(|(_, cases)| cases.contains(&self.name()))
            .map(|(kind, _)| notice_allowance(kind.code()))
            .collect()
    }

    fn cost(&self) -> u32 {
        self.rows[0].named.cost.unwrap_or(1)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let mut bench = Bench::at("library", self.fixture(), side, sites)?;
        let fill = self.fill().map_err(|why| Abort {
            at: "rows".to_owned(),
            failure: Failure::named("RowNotRead", why),
        })?;
        if let Some(fill) = fill {
            bench.samples = Some(fill.library(side, sites, "sample fill")?);
        }
        for row in &self.rows {
            let program = row.program().map_err(|why| Abort {
                at: row.named.row.to_owned(),
                failure: Failure::named("RowNotRead", why),
            })?;
            match bench.run(side, &program) {
                Ok(answer) => sites.push(Node {
                    name: row.named.row.to_owned(),
                    ..answer
                }),
                Err(failure) => refused_row(sites, row.named.row, failure),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::programs::{undefined_reads, with_constants};
    use super::*;
    use std::collections::BTreeSet;

    /// Every line states a program the family runs, of a fixture that holds its entry point, and
    /// no two rows of a case or two cases share a name.
    #[test]
    fn every_line_states_a_program_the_family_runs() {
        let mut names = BTreeSet::new();
        for case in all() {
            assert!(
                names.insert(case.name()),
                "{} is in two places",
                case.name()
            );
            assert!(case.name().starts_with("fixture-"), "{}", case.name());
            let texts = [crate::fixture::RUNTIME_TEXT, crate::fixture::METAL_TEXT]
                .map(|text| case.fixture().text(text).expect("a committed fixture"));
            let mut rows = BTreeSet::new();
            for row in &case.rows {
                let Named { fixture, entry, .. } = row.named;
                assert!(
                    rows.insert(row.named.row),
                    "{}: {:?}",
                    case.name(),
                    row.named
                );
                assert_eq!(fixture, case.fixture().name, "{}", case.name());
                for text in &texts {
                    assert!(crate::fixture::defines(text, entry), "{:?}", row.named);
                }
                row.program()
                    .unwrap_or_else(|why| panic!("{}: {why}", case.name()));
            }
        }
        for (kind, cases) in NOTICES {
            for case in *cases {
                assert!(names.contains(case), "{}: {case} is no case", kind.code());
            }
        }
    }

    /// No row reads a function constant it gives no value ([`undefined_reads`]).
    #[test]
    fn every_constant_a_row_s_kernel_reads_has_a_value() {
        let mut left_out = Vec::new();
        for case in all() {
            let Some(library) = with_constants(case.fixture()) else {
                continue;
            };
            for row in &case.rows {
                let given = row.program().and_then(|program| program.constants());
                let given = given.unwrap_or_else(|why| panic!("{}: {why}", case.name()));
                let reads = undefined_reads(&library, row.named.entry, &given);
                if !reads.is_empty() {
                    left_out.push(format!("{:?}: {reads:?}", row.named));
                }
            }
        }
        assert!(left_out.is_empty(), "{}", left_out.join("\n"));
    }

    /// The bytes of a list are its values', in order.
    #[test]
    fn a_list_of_values_is_their_bytes() {
        let bytes = |text: &str| {
            let mut resource: Value = serde_json::from_str(text).unwrap();
            written_out(&mut resource).map(|()| {
                let text = resource["bytes_b64"].as_str().unwrap().to_owned();
                (base64::engine::general_purpose::STANDARD.decode(text)).unwrap()
            })
        };
        assert_eq!(
            bytes(r#"{"u8": [1, [2, 3, 3], "0xff"]}"#),
            Ok(vec![1, 2, 5, 8, 255])
        );
        let again = r#"{"u8": [{"times": 2, "of": [1, [2, 0, 2]]}]}"#;
        assert_eq!(bytes(again), Ok(vec![1, 2, 2, 1, 2, 2]));
        assert_eq!(bytes(r#"{"i16": [-2]}"#), Ok(vec![254, 255]));
        assert_eq!(
            bytes(r#"{"f16": [1.5, "inf"]}"#),
            Ok(vec![0, 0x3e, 0, 0x7c])
        );
        assert_eq!(
            bytes(r#"{"f32": [[0.5, 0.5, 2]]}"#),
            Ok([0.5f32, 1.0].map(f32::to_le_bytes).concat())
        );
        assert_eq!(bytes(r#"{"zeros": 3}"#), Ok(vec![0; 3]));
        assert!(bytes(r#"{"u32": [0.5]}"#).is_err());
        assert!(bytes(r#"{"u32": [1], "zeros": 4}"#).is_err());
    }
}

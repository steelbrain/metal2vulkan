//! Kernels of the committed fixtures over inputs stated as data.
//!
//! `programs.tsv` lists the rows: an authored case each, which states every byte one kernel reads
//! (its buffers, textures, samplers, argument buffers, function constants and grid) and which of
//! the bytes it writes are its answer. A case of this family is one fixture and runs every row
//! listed for it, so a crash or a refusal names the shader.
//!
//! **To rerun a row that differs**, run its case alone: `conformance replay program-NAME`. The
//! site names the row, and the difference the element of its answer. The row's inputs are the line
//! of `crates/metal2vulkan-validation/corpus/cases/shard_NNN.jsonl` whose `case_id` the list gives;
//! its `rationale` says what the kernel computes and why the answer is one value. The shader's
//! source is the fixture's `.metal` under `crates/metal2vulkan-validation/fixtures/public/`.
//!
//! The authored line is read as the case runs. A field this family does not run ends the case
//! with an error that names it, so nothing a row states is dropped in silence. The answer is
//! compared exactly, over the bytes the authored case selects: a kernel may leave the others
//! undefined. A row the list marks `runs: bounded` computes what the specifications state a bound
//! for and no one answer: its answer compares column by column ([`crate::float_columns`]), and its
//! `left out` site counts the elements no bound is stated for.
//!
//! Nothing here can fault a GPU: the checker that admits an authored case holds every access inside
//! a resource, or outside a texture, where Metal defines it, and every loop to a stated bound.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::authored_names;
use crate::case::{
    call, Abort, Answer, ArgumentSlot, Case, Failure, Handle, Input, Linking, MetalSource,
    RateMapLayer, RateMapRequest, SamplerSpec, Side, StageInAttribute, StageInLayout, StageInput,
    TextureRole, TextureSpec, TilePipelineSpec, TileStep,
};
use crate::compute_pass::{
    ComputePass, ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::ray_tracing::{AccelerationSpec, IntersectionEntry, IntersectionTable};
use crate::recording::ShaderRef;
use crate::render::{ReadAt, RenderWork};
use crate::replay::notice_allowance;
use crate::sparse_query::MappedTexels;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use crate::work::Plane;
use metal2vulkan::metal::{
    PixelFormat, SamplerAddressMode, StepFunction, TextureType, TextureUsage,
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

pub(super) mod samples;

/// The list of rows, `scripts/conformance-programs/programs.py`'s output.
pub(super) const LIST: &str = include_str!("../../programs.tsv");

/// One line of the list.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// The case the row belongs to.
    pub case: &'static str,
    /// The fixture, as [`Fixture::name`] takes it.
    pub fixture: &'static str,
    /// The corpus shard its authored case stands in.
    pub shard: u32,
    pub entry: &'static str,
    /// The authored case's `case_id`, the digest of everything it states that a run reads.
    pub id: &'static str,
    /// The authored case's name, the row's site.
    pub title: &'static str,
    /// `runs`, `runs: bounded`, what the row waits for, or why it is left out.
    pub state: &'static str,
}

impl Row {
    /// Whether the suite runs the row.
    pub fn runs(&self) -> bool {
        self.state == "runs" || self.bounded()
    }

    /// Whether the row's answer compares column by column, under the specifications' bounds.
    pub fn bounded(&self) -> bool {
        self.state == "runs: bounded"
    }

    /// The words of a state that begins with `draws`: what the pass of a vertex or a fragment
    /// function's row has beside what its authored case states ([`super::authored_draws`]).
    fn drawing(&self) -> Option<impl Iterator<Item = &'static str>> {
        let mut words = self.state.split(' ');
        (words.next() == Some("draws")).then_some(words)
    }

    /// Whether the suite runs the row as a draw.
    pub fn draws(&self) -> bool {
        self.drawing().is_some()
    }

    /// The fixture of the generated stage the row draws with.
    pub fn beside(&self) -> Option<&'static str> {
        self.drawing()?.find(|word| word.starts_with("stages/"))
    }

    /// Whether the functions name a slice, so that the pass renders an array of one.
    pub fn layered(&self) -> bool {
        self.drawing()
            .is_some_and(|mut words| words.any(|word| word == "layered"))
    }

    /// The control points of a patch, of a post-tessellation vertex function.
    pub fn patch_points(&self) -> Option<u32> {
        let mut words = self.drawing()?;
        words.find_map(|word| word.strip_prefix("patch:")?.parse().ok())
    }

    fn of(line: &'static str) -> Option<Self> {
        let mut fields = line.split('\t');
        let mut next = || fields.next();
        Some(Self {
            case: next()?,
            fixture: next()?,
            shard: next()?.parse().ok()?,
            entry: next()?,
            id: next()?,
            title: next()?,
            state: next()?,
        })
    }
}

/// The one element of its row that holds a `half` product's rounding error: the row, the element's
/// byte offset, and its two answers. The kernel's `fma(1025.0h, 0x1.ff8p-1h, -1024.0h)` rounds once
/// on Metal, to `-0x1p-10h` (`0x9400`); a device whose `Fma` rounds the product first
/// (docs/PRECISION-NOTES.md, `NativeFma` and `DeviceArithmetic`) has 1024 there, and answers 0.
const PRODUCT_ERROR: (&str, usize, [u64; 2]) = (
    "truncating-zero-extending-fusing-and-clamping-at-once",
    36,
    [0x9400, 0],
);

/// What a row compares under beside its columns: each of [`PRODUCT_ERROR`]'s two answers at its own
/// element, where the function announces that the device's `Fma` is in it.
fn product_error(row: &Row) -> Option<Allowance> {
    let (title, offset, answers) = PRODUCT_ERROR;
    (row.title == title).then(|| {
        Allowance::new(
            format!("case/{title}/answer/{offset}"),
            Loosening::AnyOf(answers.map(Value::Uint).to_vec()),
            Justification::any_notice(&[Degradation::NativeFma, Degradation::DeviceArithmetic]),
        )
    })
}

/// Every line of the list.
pub fn listed() -> Vec<Row> {
    (LIST.lines())
        .filter(|line| !line.starts_with('#'))
        .map(|line| Row::of(line).unwrap_or_else(|| panic!("programs.tsv: {line}")))
        .collect()
}

/// The notices a case's pipelines or textures announce beside the device's own arithmetic
/// ([`crate::replay::NATIVE_NOTES`]), by the cases that provoke them. None loosens an answer: a row
/// compares exactly, or under its columns' bounds.
const NOTICES: &[(Degradation, &[&str])] = &[
    (
        Degradation::ArgumentPixelSamplerScaling,
        &[
            "pab-present-buffers-merged",
            "tail-argument-samplers",
            "ubh-returned-pack",
            "ubh-typed-handles",
            "ubh-typed-returned-pack",
            "ubh-untyped-buffer-handles",
        ],
    ),
    (
        Degradation::BicubicFilterArithmetic,
        &[
            "a2-bicubic-weights",
            "bcu-address",
            "bcu-edges",
            "bcu-formats",
            "bcu-forms",
            "bcx-rules",
            "bcx-table",
            "kernel-bicubic-repeat-wrap",
        ],
    ),
    (
        Degradation::CubeGradientFootprint,
        &[
            "tail-argument-cube-gradient",
            "unk-cube-grad-lod",
            "unk-sample-grad",
        ],
    ),
    (
        Degradation::DeviceReconvergence,
        &[
            "a3-multi-level-break-tail",
            "a3-quad-votes-divergent",
            "dsm-whole-by-buffer",
            "dsm-whole-by-simdgroup",
            "dsm2-zero-sign",
            "dsx-lane-reads",
            "gsm2-quad-ops",
            "gsm2-simd-products",
        ],
    ),
    (
        Degradation::F16FmaDoubleRounding,
        &[
            "dsm-uniform",
            "dsm-whole-by-buffer",
            "dsm-whole-by-simdgroup",
            "dsm2-zero-sign",
            "dsm2-zero-sign-uniform",
            "kernel-simdgroup-matrix-block",
            "kernel-simdgroup-matrix-threadgroup-block",
        ],
    ),
    (
        Degradation::PixelSamplerScaling,
        &[
            "a4-sample-grad",
            "bcx-half-read",
            "handles",
            "hlf-float-read",
            "kernel-handle-word-joins",
            "kernel-sampled-texture-array-select",
            "kernel-texture-writes-and-depth-samples",
            "mip-level-sampling",
            "msf-runtime-samplers",
            "smp-runtime-array",
        ],
    ),
    (
        Degradation::ReductionOrder,
        &[
            "a3-matrix-thread-elements",
            "a4-half-prefix-sum",
            "dsm-uniform",
            "dsm-whole-by-buffer",
            "dsm-whole-by-simdgroup",
            "dsm2-zero-sign",
            "dsm2-zero-sign-uniform",
            "gsm2-simd-products",
            "kernel-exact-anchored-math-and-simd",
            "kernel-simd-and-quad-shuffles",
            "kernel-simd-variant-leftovers",
            "kernel-simdgroup-matrix-block",
            "kernel-simdgroup-matrix-threadgroup-block",
        ],
    ),
    (
        Degradation::RestrictedDepthRange,
        &[
            "handles",
            "kernel-depth-array-read-compare-gather",
            "msf-compare-filter",
            "tail-argument-samplers",
            "unk-gather",
            "unk-sample-grad",
        ],
    ),
    (
        Degradation::RestrictedDepthUpload,
        &[
            "handles",
            "kernel-depth-array-read-compare-gather",
            "kernel-texture-reads-and-queries",
            "kernel-texture-writes-and-depth-samples",
            "msf-compare-filter",
            "tail-argument-samplers",
            "unk-gather",
            "unk-read-depth-cube",
            "unk-sample-grad",
            "unk-size-queries",
        ],
    ),
    (Degradation::SwizzledOpaqueBlackBorder, &["a2-border-color"]),
    (
        Degradation::UnmeasuredGroupSpeculation,
        &["a3-quad-votes-divergent"],
    ),
];

/// The library that defines the visible functions a case's kernels link or call through a table, by
/// the case.
const LINKED: &[(&str, &str)] = &[
    ("intersection-table-entries", "linked/triangle_hit_filter"),
    ("ubh-untyped-buffer-handles", "linked/ubh_visible_handles"),
    ("visible-table-caller", "linked/visible_table_ops"),
];

/// The shard file `shard` of the authored cases, whole.
fn shard_text(shard: u32) -> Result<String, String> {
    let path = metal2vulkan_devtools::validation_dir()
        .join("corpus/cases")
        .join(format!("shard_{shard:03}.jsonl"));
    std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
}

/// The line of `row`'s authored case in `text`, its shard's.
fn authored_line<'a>(text: &'a str, row: &Row) -> Result<&'a str, String> {
    let id = format!("\"case_id\":\"{}\"", row.id);
    (text.lines().find(|line| line.contains(&id)))
        .ok_or_else(|| format!("shard {} has no case {}", row.shard, row.id))
}

/// `row`'s authored case, read from its shard.
pub(super) fn authored(row: &Row) -> Result<serde_json::Value, String> {
    let text = shard_text(row.shard)?;
    serde_json::from_str(authored_line(&text, row)?)
        .map_err(|error| format!("{}: {error}", row.title))
}

/// The committed fixtures' kernels that authored cases dispatch, one case a fixture.
pub struct Programs {
    rows: Vec<Row>,
}

/// The family's cases: each run of the list's lines of one fixture that the suite runs.
pub fn all() -> Vec<Programs> {
    let mut cases: Vec<Programs> = Vec::new();
    for row in listed().into_iter().filter(Row::runs) {
        match cases.last_mut() {
            Some(case) if case.rows[0].case == row.case => case.rows.push(row),
            _ => cases.push(Programs { rows: vec![row] }),
        }
    }
    cases
}

impl Programs {
    /// The fixtures the case runs beside its own, with the entries each is run by: the visible
    /// functions its kernels link, and what fills the multisample textures they read.
    fn beside(&self) -> Result<Vec<(Fixture, Vec<String>)>, String> {
        let programs = self.programs()?;
        let mut beside = Vec::new();
        if let Some(linked) = self.linked() {
            let names: BTreeSet<&str> = (programs.iter())
                .flat_map(|(_, program)| program.linked())
                .collect();
            beside.push((linked, names.into_iter().map(str::to_owned).collect()));
        }
        if programs.iter().any(|(_, program)| program.multisampled()) {
            let entries = samples::ENTRIES.map(str::to_owned);
            beside.push((Fixture::new(samples::FIXTURE), entries.to_vec()));
        }
        Ok(beside)
    }

    /// The library of the visible functions the case's kernels link, where they link any.
    fn linked(&self) -> Option<Fixture> {
        let stem = self.name().trim_start_matches("program-");
        let (_, name) = LINKED.iter().find(|(case, _)| *case == stem)?;
        // No entry of it is run by itself.
        Some(Fixture { name, entry: "" })
    }

    fn fixture(&self) -> Fixture {
        Fixture {
            name: self.rows[0].fixture,
            entry: self.rows[0].entry,
        }
    }

    /// What each row states, read from its shard.
    fn programs(&self) -> Result<Vec<(Row, Program)>, String> {
        let text = shard_text(self.rows[0].shard)?;
        (self.rows.iter())
            .map(|row| {
                let line = authored_line(&text, row)?;
                let program = serde_json::from_str::<Program>(line)
                    .map_err(|error| format!("{}: {error}", row.title))?;
                program
                    .check()
                    .map_err(|why| format!("{}: {why}", row.title))?;
                Ok((*row, program.unfolded()))
            })
            .collect()
    }
}

impl Case for Programs {
    fn name(&self) -> &'static str {
        self.rows[0].case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut entries: Vec<&str> = Vec::new();
        for row in &self.rows {
            if !entries.contains(&row.entry) {
                entries.push(row.entry);
            }
        }
        let mut shaders = self.fixture().shaders(&entries)?;
        for (fixture, entries) in self.beside()? {
            let entries: Vec<&str> = entries.iter().map(String::as_str).collect();
            shaders.extend(fixture.shaders(&entries)?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture().inputs()?;
        for (fixture, _) in self.beside()? {
            let of = fixture.inputs()?.into_iter();
            inputs.extend(of.map(|input| Input {
                name: format!("{} {}", fixture.name, input.name),
                ..input
            }));
        }
        for row in &self.rows {
            inputs.push(Input::bytes(row.title, row.id.as_bytes()));
        }
        Ok(inputs)
    }

    fn allowances(&self) -> Vec<Allowance> {
        let stem = self.name().trim_start_matches("program-");
        let notices = (NOTICES.iter())
            .filter(|(_, cases)| cases.contains(&stem))
            .map(|(kind, _)| notice_allowance(kind.code()));
        let bounds = (self.rows.iter()).filter(|row| row.bounded());
        let bounds = bounds.flat_map(|row| {
            let path = format!("case/{}/answer", row.title);
            crate::float_columns::allowances(row.entry, row.title, &path)
        });
        let fused = self.rows.iter().filter_map(product_error);
        notices.chain(bounds).chain(fused).collect()
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let programs = self.programs().map_err(|why| Abort {
            at: "programs".to_owned(),
            failure: Failure::named("AuthoredCaseNotRead", why),
        })?;
        let mut bench = Bench::at("library", self.fixture(), side, sites)?;
        if let Some(linked) = self.linked() {
            bench.linked = Some(linked.library(side, sites, "linked library")?);
        }
        if programs.iter().any(|(_, program)| program.multisampled()) {
            let fill = Fixture::new(samples::FIXTURE);
            bench.samples = Some(fill.library(side, sites, "sample fill")?);
        }
        for (row, program) in &programs {
            let answered = bench
                .run(side, program)
                .and_then(|answer| match row.bounded() {
                    true => program.by_columns(row.title, answer),
                    false => Ok(answer),
                });
            match answered {
                Ok(answer) => sites.push(Node {
                    name: row.title.to_owned(),
                    ..answer
                }),
                // The row's site is its refusal, and the rows after it still run.
                Err(failure) => refused_row(sites, row.title, failure),
            }
        }
        Ok(())
    }
}

/// A row that failed: `failure` at the site `row`.
pub(super) fn refused_row(sites: &mut Sites, row: &str, failure: Failure) {
    let _ = call::<()>(sites, row, Err(failure), |()| Value::Absent);
}

/// What an authored kernel case states.
#[derive(Debug, Deserialize)]
pub(super) struct Program {
    entry: String,
    stage: String,
    compare: BTreeMap<String, String>,
    output: Output,
    /// More answers of the same run, which [`super::fixture_programs`]' rows state.
    #[serde(default)]
    also: Vec<Output>,
    dispatch: Option<Grid>,
    #[serde(default)]
    buffers: Vec<Bytes>,
    #[serde(default)]
    textures: Vec<Texture>,
    #[serde(default)]
    samplers: Vec<Sampler>,
    #[serde(default)]
    function_constants: Vec<Constant>,
    #[serde(default)]
    threadgroup_memory: Vec<Threadgroup>,
    #[serde(default)]
    kernel_stage_inputs: Vec<StageIn>,
    #[serde(default)]
    argument_buffer_buffers: Vec<Bytes>,
    #[serde(default)]
    argument_buffer_textures: Vec<Texture>,
    #[serde(default)]
    argument_buffer_samplers: Vec<Sampler>,
    #[serde(default)]
    argument_buffer_bound: Vec<BoundMember>,
    #[serde(default)]
    texture_arrays: Vec<TextureArray>,
    #[serde(default)]
    visible_function_tables: Vec<Table>,
    #[serde(default)]
    visible_function_references: Vec<Visible>,
    #[serde(default)]
    acceleration_structures: Vec<Acceleration>,
    #[serde(default)]
    intersection_function_tables: Vec<Intersections>,
    #[serde(default)]
    imageblock: Option<Imageblock>,
    #[serde(default)]
    render_targets: Vec<Target>,
    #[serde(flatten)]
    rest: Rest,
}

/// A visible function table bound at a buffer index: `size` entries, the ones no function is stated
/// for nil.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    binding: u32,
    size: usize,
    entries: Vec<Visible>,
}

/// A visible function the kernel links. Its library is the case's ([`LINKED`]), or the kernel's
/// own.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Visible {
    function: String,
    #[serde(default)]
    index: usize,
    #[serde(default, rename = "module_sha256")]
    _module: String,
}

/// An acceleration structure bound at a buffer index: of the primitives its triangles state, or of
/// an instance of [`crate::ray_tracing::TRIANGLE`] for each child reference.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Acceleration {
    binding: u32,
    #[serde(default)]
    kind: AccelerationKind,
    #[serde(default)]
    primitive_triangles_b64: Option<Base64>,
    #[serde(default)]
    child_references: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum AccelerationKind {
    #[default]
    Instance,
    Primitive,
}

impl Acceleration {
    fn spec(&self) -> Result<AccelerationSpec, String> {
        match (self.kind, &self.primitive_triangles_b64) {
            (AccelerationKind::Instance, None)
                if self.child_references.iter().all(|of| *of == 0) =>
            {
                Ok(AccelerationSpec::Instances(self.child_references.len()))
            }
            (AccelerationKind::Primitive, Some(Base64(bytes)))
                if bytes.len().is_multiple_of(36) =>
            {
                let words = bytes.as_chunks::<4>().0.iter();
                let vertices = words.map(|word| f32::from_le_bytes(*word)).collect();
                Ok(AccelerationSpec::Primitive(vertices))
            }
            _ => Err(format!("the acceleration structure at {}", self.binding)),
        }
    }
}

/// A table of intersection functions bound at a buffer index: `size` entries, the ones nothing is
/// stated for empty.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Intersections {
    binding: u32,
    size: usize,
    entries: Vec<Intersection>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Intersection {
    /// A function the kernel links, of the case's library of them ([`LINKED`]).
    Linked {
        function: String,
        index: usize,
        #[serde(rename = "module_sha256")]
        _module: String,
    },
    OpaqueTriangle {
        index: usize,
        signature: Vec<Signature>,
    },
}

/// `MTLIntersectionFunctionSignature`'s options, by the names the authored cases give them.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Signature {
    Instancing = 1,
    TriangleData = 2,
    WorldSpaceData = 4,
}

impl Intersection {
    fn entry(&self) -> (usize, IntersectionEntry<'_>) {
        match self {
            Intersection::Linked {
                function, index, ..
            } => (*index, IntersectionEntry::Function(function)),
            Intersection::OpaqueTriangle { index, signature } => {
                let bits = signature.iter().fold(0, |bits, of| bits | *of as u64);
                (*index, IntersectionEntry::OpaqueTriangle(bits))
            }
        }
    }
}

/// The size of the imageblock a kernel takes. One with a coverage is a tile function's, whose
/// members are the attachments of its render pass; one without is each threadgroup's own.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Imageblock {
    dimensions: [u32; 2],
    #[serde(default)]
    implicit_coverage: Option<Coverage>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Coverage {
    FullSingleSample,
}

/// A colour attachment of a tile function's pass, loaded with the bytes it starts from.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    index: u32,
    format: String,
    dimensions: [u32; 2],
    initial_bytes_b64: Base64,
}

/// Textures at consecutive indices from `binding`, the elements of one array argument.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TextureArray {
    binding: u32,
    role: Role,
    texture_type: Kind,
    format: String,
    elements: Vec<TextureElement>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TextureElement {
    dimensions: [u32; 3],
    bytes_b64: Base64,
}

impl TextureArray {
    /// Each element as the texture it is, at its own index.
    fn textures(self) -> impl Iterator<Item = Texture> {
        (self.binding..)
            .zip(self.elements)
            .map(move |(binding, of)| Texture {
                place: Place {
                    binding,
                    buffer_binding: 0,
                    field_offset: 0,
                },
                role: self.role,
                texture_type: self.texture_type,
                format: self.format.clone(),
                dimensions: of.dimensions,
                mip_levels: 1,
                sample_count: 1,
                sparse: None,
                start: Start {
                    bytes_b64: Some(of.bytes_b64),
                    initial_bytes_b64: None,
                },
                rest: Rest::new(),
            })
    }
}

/// The fields of an authored case that change nothing of a run: its names and why it is as it is,
/// the bounds its checker held it to, and the accesses outside a texture it declares.
const SILENT: [&str; 11] = [
    "air_sha256",
    "authored_by",
    "case_id",
    "creation_bound",
    "execution_safety",
    "fuel",
    "name",
    "no_effect",
    "out_of_bounds",
    "public_source",
    "rationale",
];

/// The first field of `rest` that states something no family runs, if there is one.
pub(super) fn silent(rest: &Rest) -> Result<(), String> {
    for (field, value) in rest {
        let empty = value.is_null()
            || (value.as_array()).is_some_and(Vec::is_empty)
            || (value.as_object()).is_some_and(serde_json::Map::is_empty);
        if !empty && !SILENT.contains(&field.as_str()) {
            return Err(format!("the family does not run `{field}`"));
        }
    }
    Ok(())
}

/// Which bytes of what the kernel wrote are the answer.
#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Output {
    Buffer {
        binding: u32,
        offset: usize,
        length: usize,
    },
    Texture {
        binding: u32,
        origin: [u32; 3],
        dimensions: [u32; 3],
    },
    ArgumentBufferTexture {
        buffer_binding: u32,
        field_offset: usize,
        origin: [u32; 3],
        dimensions: [u32; 3],
    },
    RenderTarget {
        index: u32,
        origin: [u32; 2],
        dimensions: [u32; 2],
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {
    grid: [u32; 3],
    threads_per_threadgroup: [u32; 3],
    #[serde(default)]
    stage_in_region: Option<Region>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Region {
    origin: [u32; 3],
    size: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    Input,
    Output,
    InOut,
}

/// Where a resource goes: its own index, or the member of the argument buffer bound at an index.
#[derive(Clone, Copy, Debug, Deserialize)]
pub(super) struct Place {
    #[serde(default)]
    pub(super) binding: u32,
    #[serde(default)]
    buffer_binding: u32,
    #[serde(default)]
    field_offset: usize,
}

/// The bytes a resource starts from, under whichever of its two names the role gives them.
#[derive(Debug, Deserialize)]
pub(super) struct Start {
    #[serde(default)]
    bytes_b64: Option<Base64>,
    #[serde(default)]
    initial_bytes_b64: Option<Base64>,
}

impl Start {
    pub(super) fn bytes(&self) -> Result<&[u8], String> {
        match (&self.bytes_b64, &self.initial_bytes_b64) {
            (Some(bytes), None) | (None, Some(bytes)) => Ok(&bytes.0),
            _ => Err("a resource states its bytes once".to_owned()),
        }
    }
}

/// The fields of a resource this family does not know, of which there may be none.
pub(super) type Rest = BTreeMap<String, serde_json::Value>;

#[derive(Debug, Deserialize)]
#[serde(transparent)]
struct Base64(#[serde(with = "crate::base64_bytes")] Vec<u8>);

#[derive(Debug, Deserialize)]
pub(super) struct Bytes {
    #[serde(flatten)]
    place: Place,
    role: Role,
    /// Where in the buffer its bind starts, which [`super::fixture_programs`]' rows state.
    #[serde(default)]
    offset: u64,
    #[serde(flatten)]
    start: Start,
    /// A rate map whose parameter data the buffer holds, in place of bytes.
    #[serde(default)]
    rasterization_rate_map: Option<RateMap>,
    #[serde(flatten)]
    rest: Rest,
}

/// A member of an argument buffer that names a resource the row also binds, so that what the
/// function writes through the member can be an answer.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BoundMember {
    buffer_binding: u32,
    field_offset: usize,
    names: BoundAs,
}

/// Where the resource a [`BoundMember`] names is bound.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum BoundAs {
    Buffer(u32),
    Texture(u32),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RateMap {
    screen_size: [u32; 2],
    layers: Vec<RateLayer>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RateLayer {
    horizontal: Vec<f32>,
    vertical: Vec<f32>,
}

impl Bytes {
    /// The buffer on `side` with those of `members` that are its own written into it.
    fn holding(&self, side: &mut dyn Side, members: &[(Place, ArgumentSlot)]) -> Answer<Handle> {
        let own: Vec<_> = (members.iter())
            .filter(|(place, _)| place.buffer_binding == self.place.binding)
            .collect();
        if own.is_empty() {
            return self.made(side);
        }
        let bytes = self.start.bytes().map_err(stated)?;
        side.argument_buffer(&argument_words(bytes, &own)?)
    }

    /// The buffer on `side`: the bytes stated, or its rate map's parameter data.
    fn made(&self, side: &mut dyn Side) -> Answer<Handle> {
        let Some(map) = &self.rasterization_rate_map else {
            return side.buffer(self.start.bytes().map_err(stated)?);
        };
        let layers: Vec<RateMapLayer> = (map.layers.iter())
            .map(|layer| RateMapLayer {
                horizontal: layer.horizontal.clone(),
                vertical: layer.vertical.clone(),
            })
            .collect();
        let map = side.rate_map(&RateMapRequest::new(map.screen_size, &layers))?;
        let held = side.rate_map_facts(map, &[])?.parameter_size;
        let buffer = side.zeroed_buffer(held as usize)?;
        side.copy_rate_map_parameters(map, buffer, 0)?;
        Ok(buffer)
    }
}

/// An authored texture's shape: `dimensions` hold a 1D array's layers second, and a 2D array's or a
/// cube's layers, faces counted, third.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Buffer,
    D1,
    D1Array,
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
    D2Multisample,
    D2MultisampleArray,
}

impl Kind {
    fn metal(self) -> TextureType {
        match self {
            Kind::Buffer => TextureType::TextureBuffer,
            Kind::D1 => TextureType::Type1D,
            Kind::D1Array => TextureType::Type1DArray,
            Kind::D2 => TextureType::Type2D,
            Kind::D2Array => TextureType::Type2DArray,
            Kind::D3 => TextureType::Type3D,
            Kind::Cube => TextureType::Cube,
            Kind::CubeArray => TextureType::CubeArray,
            Kind::D2Multisample => TextureType::Type2DMultisample,
            Kind::D2MultisampleArray => TextureType::Type2DMultisampleArray,
        }
    }

    /// The extent of level `level` in texels, and the layers.
    fn extent(self, [width, second, third]: [u32; 3], level: u32) -> ([u32; 3], u32) {
        let half = |axis: u32| (axis >> level).max(1);
        match self {
            Kind::Buffer | Kind::D1 => ([half(width), 1, 1], 1),
            Kind::D1Array => ([half(width), 1, 1], second),
            Kind::D3 => ([half(width), half(second), half(third)], 1),
            Kind::D2
            | Kind::D2Array
            | Kind::Cube
            | Kind::CubeArray
            | Kind::D2Multisample
            | Kind::D2MultisampleArray => ([half(width), half(second), 1], third),
        }
    }

    /// `arrayLength` of `layers` layers.
    fn array_length(self, layers: u32) -> u32 {
        match self {
            Kind::D1Array | Kind::D2Array => layers,
            Kind::CubeArray => layers / 6,
            _ => 1,
        }
    }
}

const fn one() -> u32 {
    1
}

#[derive(Debug, Deserialize)]
pub(super) struct Texture {
    #[serde(flatten)]
    pub(super) place: Place,
    role: Role,
    texture_type: Kind,
    format: String,
    dimensions: [u32; 3],
    #[serde(default = "one")]
    mip_levels: u32,
    #[serde(default = "one")]
    sample_count: u32,
    /// What is mapped of a sparse texture.
    #[serde(default)]
    sparse: Option<Sparse>,
    #[serde(flatten)]
    start: Start,
    #[serde(flatten)]
    rest: Rest,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sparse {
    mappings: Vec<MappedTexels>,
}

/// One level of one layer of a texture: its extent, and where its texels lie in the bytes.
struct Part {
    level: u32,
    layer: u32,
    size: [u32; 3],
    from: usize,
}

impl Texture {
    fn format(&self) -> Result<PixelFormat, String> {
        authored_names::pixel_format(&self.format)
    }

    /// Each level of each layer, level 0's layers first, and the texels of all.
    fn parts(&self) -> (Vec<Part>, usize) {
        let (mut parts, mut from) = (Vec::new(), 0);
        for level in 0..self.mip_levels {
            let (size, layers) = self.texture_type.extent(self.dimensions, level);
            for layer in 0..layers {
                parts.push(Part {
                    level,
                    layer,
                    size,
                    from,
                });
                from += size.iter().product::<u32>() as usize;
            }
        }
        (parts, from)
    }

    fn multisampled(&self) -> bool {
        matches!(
            self.texture_type,
            Kind::D2Multisample | Kind::D2MultisampleArray
        )
    }

    /// The bytes of a texel, or of a sample of one: the texture's bytes are its texels alone, with
    /// no gap.
    fn texel(&self) -> Result<u32, String> {
        let texels = self.parts().1 * self.sample_count as usize;
        let bytes = self.start.bytes()?.len();
        match texels != 0 && bytes.is_multiple_of(texels) {
            true => Ok((bytes / texels) as u32),
            false => Err(format!("{bytes} bytes for {texels} texels")),
        }
    }

    /// The texture on `side`, and for a texture buffer the buffer under it.
    fn made(&self, side: &mut dyn Side, bench: &Bench) -> Answer<(Handle, Option<Handle>)> {
        if let Some(library) = bench.samples.filter(|_| self.multisampled()) {
            return Ok((samples::made(side, self, library)?, None));
        }
        let bytes = self.start.bytes().map_err(stated)?;
        let texel = self.texel().map_err(stated)?;
        let format = self.format().map_err(stated)?;
        let mut usage = match self.role {
            Role::Input => TextureUsage::SHADER_READ,
            Role::Output => TextureUsage::SHADER_WRITE,
            Role::InOut => TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
        };
        if bench.read_write.contains(&self.place.binding) {
            usage = usage | TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        }
        let updated = matches!(
            format,
            PixelFormat::R32Uint | PixelFormat::R32Sint | PixelFormat::RG32Uint
        );
        if bench.atomics && updated && self.role != Role::Input {
            usage = usage | TextureUsage::SHADER_READ | TextureUsage::SHADER_ATOMIC;
        }
        let (size, layers) = self.texture_type.extent(self.dimensions, 0);
        if let Kind::Buffer = self.texture_type {
            let buffer = side.buffer(bytes)?;
            let run = bytes.len() as u64;
            let request =
                TextureRequest::texel_buffer(format.as_raw(), size[0], buffer, 0, run).used(usage);
            return Ok((side.texture(&request)?, Some(buffer)));
        }
        let (parts, _) = self.parts();
        let uploads: Vec<Upload<'_>> = (parts.iter())
            .map(|part| {
                let [width, height, depth] = part.size;
                let row_pitch = width * texel;
                let length = (row_pitch * height * depth) as usize;
                Upload {
                    level: part.level,
                    slice: part.layer,
                    origin: [0; 3],
                    size: part.size,
                    bytes: &bytes[part.from * texel as usize..][..length],
                    row_pitch,
                    rows: height * depth,
                    image_pitch: match self.texture_type {
                        Kind::D3 => row_pitch * height,
                        _ => 0,
                    },
                }
            })
            .collect();
        let request = TextureRequest {
            texture_type: self.texture_type.metal(),
            size,
            levels: self.mip_levels,
            slices: self.texture_type.array_length(layers),
            usage,
            uploads: &uploads,
            ..TextureRequest::read_2d(format.as_raw(), size[0], size[1])
        };
        let texture = match &self.sparse {
            Some(sparse) => side.mapped_texture(&request, &sparse.mappings)?,
            None => side.texture(&request)?,
        };
        Ok((texture, None))
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct Sampler {
    #[serde(flatten)]
    place: Place,
    address_mode: String,
    min_filter: String,
    mag_filter: String,
    mip_filter: String,
    normalized_coordinates: bool,
    #[serde(default)]
    lod_min_clamp: Option<f32>,
    #[serde(default)]
    lod_max_clamp: Option<f32>,
    #[serde(default)]
    bind_lod_clamps: Option<[f32; 2]>,
    #[serde(default)]
    compare_function: Option<String>,
    #[serde(flatten)]
    rest: Rest,
}

impl Sampler {
    fn spec(&self) -> Result<SamplerSpec, String> {
        let mode = match self.address_mode.as_str() {
            "mirrored_repeat" => SamplerAddressMode::MirrorRepeat,
            mode => authored_names::address_mode(mode)?,
        };
        let filter = |of: &str| authored_names::filter(of);
        let mut spec = SamplerSpec::new().addressed(mode);
        spec.r_address_mode = mode;
        spec.min_filter = filter(&self.min_filter)?;
        spec.mag_filter = filter(&self.mag_filter)?;
        spec.mip_filter = authored_names::mip_filter(&self.mip_filter)?;
        spec.normalized_coordinates = self.normalized_coordinates;
        spec.lod_min_clamp = self.lod_min_clamp.unwrap_or(spec.lod_min_clamp);
        spec.lod_max_clamp = self.lod_max_clamp.unwrap_or(spec.lod_max_clamp);
        if let Some(function) = &self.compare_function {
            spec.compare_function = authored_names::compare_function(function)?;
        }
        Ok(spec)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Constant {
    index: u32,
    scalar_type: String,
    #[serde(default = "one")]
    lanes: u32,
    bytes_b64: Base64,
}

impl Constant {
    pub(super) fn value(&self) -> Result<ConstantValue, String> {
        let scalar = match self.scalar_type.as_str() {
            "bool" => "bool",
            "i8" => "char",
            "u8" => "uchar",
            "i16" => "short",
            "u16" => "ushort",
            "i32" => "int",
            "u32" => "uint",
            "i64" => "long",
            "u64" => "ulong",
            "f16" => "half",
            "f32" => "float",
            other => return Err(format!("no function constant is an {other}")),
        };
        let name = match self.lanes {
            1 => scalar.to_owned(),
            lanes => format!("{scalar}{lanes}"),
        };
        Ok(ConstantValue {
            at: ConstantAt::Index(self.index),
            data_type: authored_names::data_type(&name)?,
            bytes: self.bytes_b64.0.clone(),
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Threadgroup {
    binding: u32,
    length: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StageIn {
    location: u32,
    format: String,
    stride: u32,
    #[serde(default)]
    dynamic_stride: bool,
    bytes_b64: Base64,
}

/// A row's own statement that this family cannot run: an error of the suite's data.
pub(super) fn stated(why: String) -> Failure {
    Failure::named("AuthoredCaseNotRun", why)
}

impl Program {
    /// The values of the function constants the row states.
    pub(super) fn constants(&self) -> Result<Vec<ConstantValue>, String> {
        (self.function_constants.iter())
            .map(Constant::value)
            .collect()
    }

    /// `answered`, what a run left, with its answer's bytes under a site for each column of the
    /// row `title` ([`crate::float_columns`]).
    fn by_columns(&self, title: &str, answered: Node) -> Answer<Node> {
        let children = (answered.children.into_iter()).map(|site| {
            let Value::Bytes(bytes) = &site.observed.value else {
                return Ok(site);
            };
            let columns = self.columns(title, bytes).map_err(stated)?;
            Ok(Node::branch(site.name, columns))
        });
        Ok(Node::branch(
            answered.name,
            children.collect::<Answer<_>>()?,
        ))
    }

    /// The sites of the answer `bytes` under the entry point's columns.
    fn columns(&self, title: &str, bytes: &[u8]) -> Result<Vec<Node>, String> {
        let buffers = (self.buffers.iter())
            .map(|buffer| Ok((buffer.place.binding, buffer.start.bytes()?)))
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        crate::float_columns::nodes(&self.entry, title, bytes, &buffers)
    }

    /// The case with the elements of its texture arrays among its textures.
    fn unfolded(mut self) -> Self {
        let elements = self.texture_arrays.drain(..);
        (self.textures).extend(elements.flat_map(TextureArray::textures));
        self
    }

    /// The names of the visible functions the kernel links, those of its tables too.
    fn linked(&self) -> impl Iterator<Item = &str> {
        let entries = self
            .visible_function_tables
            .iter()
            .flat_map(|of| &of.entries);
        let intersections = (self.intersection_function_tables.iter())
            .flat_map(|of| &of.entries)
            .filter_map(|of| match of.entry() {
                (_, IntersectionEntry::Function(name)) => Some(name),
                (_, IntersectionEntry::OpaqueTriangle(_)) => None,
            });
        (self.visible_function_references.iter().chain(entries))
            .map(|of| of.function.as_str())
            .chain(intersections)
    }

    /// Whether the kernel reads a multisample texture.
    pub(super) fn multisampled(&self) -> bool {
        self.textures.iter().any(Texture::multisampled)
    }

    /// The tile size of a tile function's pass, for a case of one.
    fn tile(&self) -> Option<[u32; 2]> {
        let imageblock = self.imageblock.as_ref()?;
        (imageblock.implicit_coverage).map(|Coverage::FullSingleSample| imageblock.dimensions)
    }

    fn resources(&self) -> Resources<'_> {
        Resources {
            buffers: &self.buffers,
            textures: &self.textures,
            samplers: &self.samplers,
            argument_buffer_buffers: &self.argument_buffer_buffers,
            argument_buffer_textures: &self.argument_buffer_textures,
            argument_buffer_samplers: &self.argument_buffer_samplers,
            argument_buffer_bound: &self.argument_buffer_bound,
        }
    }

    /// Why the family cannot run what the case states, if it cannot.
    pub(super) fn check(&self) -> Result<(), String> {
        if self.stage != "kernel" || self.dispatch.is_none() {
            return Err(format!("a {} function", self.stage));
        }
        if self.compare.get("kind").map(String::as_str) != Some("exact") {
            return Err(format!("a comparison of {:?}", self.compare));
        }
        let attached = !self.render_targets.is_empty();
        if attached != self.tile().is_some() {
            return Err(
                "a tile function without attachments, or attachments without one".to_owned(),
            );
        }
        silent(&self.rest)?;
        self.resources().check()
    }

    /// The stage input, and the bind step of each attribute's buffer: the attributes in the order
    /// of their indices, each from a buffer of its own at the highest index no other buffer takes.
    fn stage_input(&self, side: &mut dyn Side) -> Answer<(Option<StageInput>, Vec<ComputeStep>)> {
        let mut inputs: Vec<&StageIn> = self.kernel_stage_inputs.iter().collect();
        if inputs.is_empty() {
            return Ok((None, Vec::new()));
        }
        inputs.sort_by_key(|input| input.location);
        let taken = |slot: &u32| (self.buffers.iter()).any(|of| of.place.binding == *slot);
        let slots = (0..31).rev().filter(|slot| !taken(slot));
        let (mut attributes, mut layouts, mut binds) = (Vec::new(), Vec::new(), Vec::new());
        for (input, slot) in inputs.into_iter().zip(slots) {
            let format = authored_names::attribute_format(&input.format).map_err(stated)?;
            attributes.push(StageInAttribute {
                index: input.location,
                format,
                offset: 0,
                buffer_index: slot,
            });
            layouts.push(StageInLayout {
                buffer_index: slot,
                stride: (!input.dynamic_stride).then_some(input.stride),
                step_function: StepFunction::ThreadPositionInGridX,
                step_rate: 1,
            });
            let buffer = side.buffer(&input.bytes_b64.0)?;
            binds.push(match input.dynamic_stride {
                true => ComputeStep::BufferWithStride {
                    buffer,
                    offset: 0,
                    stride: input.stride.into(),
                    index: slot,
                },
                false => ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index: slot,
                },
            });
        }
        Ok((Some(StageInput::new(attributes, layouts, 0)), binds))
    }
}

/// What a case's rows share.
pub(super) struct Bench {
    /// Whether the fixture updates a texture atomically, which a texture's usage states.
    atomics: bool,
    /// Where the fixture's functions take a texture they read and write.
    read_write: Vec<u32>,
    /// Whether the fixture declares function constants: Metal makes no pipeline of a function one
    /// of them gates but through its constant values, which may be none.
    constants: bool,
    pub(super) library: Handle,
    /// The library of the visible functions the kernels link.
    linked: Option<Handle>,
    /// The library that fills the multisample textures the kernels read.
    pub(super) samples: Option<Handle>,
    /// Each pipeline, by its entry point and the constants it was specialized with.
    pipelines: Vec<(String, Handle)>,
}

/// The resources a row binds to one function.
#[derive(Clone, Copy)]
pub(super) struct Resources<'a> {
    pub(super) buffers: &'a [Bytes],
    pub(super) textures: &'a [Texture],
    pub(super) samplers: &'a [Sampler],
    pub(super) argument_buffer_buffers: &'a [Bytes],
    pub(super) argument_buffer_textures: &'a [Texture],
    pub(super) argument_buffer_samplers: &'a [Sampler],
    pub(super) argument_buffer_bound: &'a [BoundMember],
}

impl Resources<'_> {
    /// The field of a resource no family of this kind runs, if one states one.
    pub(super) fn check(&self) -> Result<(), String> {
        let rests = (self.buffers.iter().chain(self.argument_buffer_buffers))
            .map(|of| &of.rest)
            .chain((self.textures.iter().chain(self.argument_buffer_textures)).map(|of| &of.rest))
            .chain((self.samplers.iter().chain(self.argument_buffer_samplers)).map(|of| &of.rest));
        match rests.flat_map(BTreeMap::keys).next() {
            Some(field) => Err(format!("the family does not run a resource's `{field}`")),
            None => Ok(()),
        }
    }
}

/// Metal's argument tables: the buffers and the textures a function can take. A row states a
/// resource an argument buffer alone leads to past them, at an index no function can declare: it is
/// made, made resident and read as the others are, and not bound, as Metal's validation layer
/// refuses a binding the function does not use.
const BUFFER_TABLE: u32 = 31;
const TEXTURE_TABLE: u32 = 128;

/// One call of an encoder that binds a resource, or makes one an argument buffer names resident.
pub(super) enum Bound {
    Buffer {
        buffer: Handle,
        offset: u64,
        index: u32,
    },
    Texture {
        texture: Handle,
        index: u32,
    },
    Sampler {
        sampler: Handle,
        clamps: Option<[f32; 2]>,
        index: u32,
    },
    Used {
        resource: PassResource,
        written: bool,
    },
}

impl Bound {
    fn step(self) -> ComputeStep {
        match self {
            Bound::Buffer {
                buffer,
                offset,
                index,
            } => ComputeStep::Buffer {
                buffer,
                offset,
                index,
            },
            Bound::Texture { texture, index } => ComputeStep::Texture { texture, index },
            Bound::Sampler {
                sampler,
                clamps: None,
                index,
            } => ComputeStep::Sampler { sampler, index },
            Bound::Sampler {
                sampler,
                clamps: Some([lod_min, lod_max]),
                index,
            } => ComputeStep::ClampedSampler {
                sampler,
                lod_min,
                lod_max,
                index,
            },
            Bound::Used { resource, written } => ComputeStep::UseResource {
                resource,
                usage: match written {
                    true => USAGE_READ | USAGE_WRITE,
                    false => USAGE_READ,
                },
            },
        }
    }
}

/// A function's resources made on a side.
pub(super) struct Placed<'a> {
    /// The calls that bind them.
    pub(super) bound: Vec<Bound>,
    /// The bound buffers, each by its index.
    pub(super) buffers: Vec<(u32, Handle)>,
    /// The bound textures, each with the buffer under a texture buffer.
    pub(super) textures: Vec<Held<'a>>,
    /// The textures an argument buffer names.
    member_textures: Vec<Held<'a>>,
    /// The buffers argument buffers point at, in the order the resources list them.
    pub(super) pointed: Vec<Handle>,
}

/// One resource of an argument buffer: what it is, where it goes, whether the function writes it.
struct Member {
    place: Place,
    resource: PassResource,
    written: bool,
}

impl Bench {
    /// The bench of `fixture`'s functions, its library made at the site `at`.
    pub(super) fn at(
        at: &str,
        fixture: Fixture,
        side: &mut dyn Side,
        sites: &mut Sites,
    ) -> Result<Self, Abort> {
        let text = (fixture.text(crate::fixture::RUNTIME_TEXT)).unwrap_or_default();
        Ok(Self {
            atomics: text.contains("_explicit_texture_"),
            read_write: read_write(&text),
            constants: text.contains("air.function_constant"),
            library: fixture.library(side, sites, at)?,
            linked: None,
            samples: None,
            pipelines: Vec::new(),
        })
    }

    /// The pipeline of `program`. One with a stage input is its row's own.
    fn pipeline(
        &mut self,
        side: &mut dyn Side,
        program: &Program,
        input: Option<&StageInput>,
    ) -> Answer<Handle> {
        let entry = program.entry.as_str();
        let constants = program.constants().map_err(stated)?;
        let functions: Vec<&str> = program.linked().collect();
        // A table's functions may be of the kernel's own library.
        let own = (!program.visible_function_tables.is_empty()).then_some(self.library);
        if let (Some(library), false) = (self.linked.or(own), functions.is_empty()) {
            // `maxCallStackDepth` is Metal's default: no visible function calls another.
            let linking = Linking {
                library,
                functions: &functions,
                and: None,
                depth: 1,
                constants: None,
            };
            return side.compute_pipeline_linking(self.library, entry, &linking);
        }
        if let Some(input) = input {
            return match constants.is_empty() {
                true => side.compute_pipeline_with_stage_input(self.library, entry, input),
                false => side.compute_pipeline_with_constants_and_stage_input(
                    self.library,
                    entry,
                    &constants,
                    input,
                ),
            };
        }
        let key = format!("{entry}/{constants:?}");
        if let Some((_, held)) = self.pipelines.iter().find(|(of, _)| *of == key) {
            return Ok(*held);
        }
        let pipeline = match self.constants {
            false => side.compute_pipeline(self.library, entry)?,
            true => side.compute_pipeline_with_constants(self.library, entry, &constants)?,
        };
        self.pipelines.push((key, pipeline));
        Ok(pipeline)
    }

    /// Make `resources` on `side`, each buffer an argument buffer where others name it as theirs.
    pub(super) fn place<'a>(
        &self,
        side: &mut dyn Side,
        resources: Resources<'a>,
    ) -> Answer<Placed<'a>> {
        let mut bound = Vec::new();
        // The textures, each bound or a member of an argument buffer, and their buffers.
        let mut members: Vec<(Place, ArgumentSlot)> = Vec::new();
        let mut named: Vec<Member> = Vec::new();
        let mut textures: Vec<Held> = Vec::new();
        let mut member_textures: Vec<Held> = Vec::new();
        for texture in resources.textures {
            let (held, under) = texture.made(side, self)?;
            if texture.place.binding < TEXTURE_TABLE {
                bound.push(Bound::Texture {
                    texture: held,
                    index: texture.place.binding,
                });
            }
            textures.push((texture, held, under));
        }
        for texture in resources.argument_buffer_textures {
            let (held, under) = texture.made(side, self)?;
            member_textures.push((texture, held, under));
            members.push((texture.place, ArgumentSlot::Texture(held)));
            named.push(Member {
                place: texture.place,
                resource: PassResource::Texture(held),
                written: texture.role != Role::Input,
            });
        }
        let mut pointed = Vec::new();
        for buffer in resources.argument_buffer_buffers {
            let held = buffer.made(side)?;
            pointed.push(held);
            let address = ArgumentSlot::Address {
                buffer: held,
                offset: 0,
            };
            members.push((buffer.place, address));
            named.push(Member {
                place: buffer.place,
                resource: PassResource::Buffer(held),
                written: buffer.role != Role::Input,
            });
        }
        for sampler in resources.samplers {
            bound.push(Bound::Sampler {
                sampler: side.sampler(&sampler.spec().map_err(stated)?)?,
                clamps: sampler.bind_lod_clamps,
                index: sampler.place.binding,
            });
        }
        for sampler in resources.argument_buffer_samplers {
            let spec = sampler.spec().map_err(stated)?.for_argument_buffer();
            members.push((sampler.place, ArgumentSlot::Sampler(side.sampler(&spec)?)));
        }

        let mut buffers: Vec<(u32, Handle)> = Vec::new();
        for member in resources.argument_buffer_bound {
            let place = Place {
                binding: 0,
                buffer_binding: member.buffer_binding,
                field_offset: member.field_offset,
            };
            if (buffers.iter()).any(|(index, _)| *index == member.buffer_binding) {
                return Err(stated(format!(
                    "a member of the buffer at {}, which a member before it names",
                    member.buffer_binding
                )));
            }
            let (slot, resource) = match member.names {
                BoundAs::Texture(at) => {
                    let texture = (textures.iter())
                        .find(|(texture, ..)| texture.place.binding == at)
                        .map(|(_, held, _)| *held)
                        .ok_or_else(|| stated(format!("no texture at {at}")))?;
                    (
                        ArgumentSlot::Texture(texture),
                        PassResource::Texture(texture),
                    )
                }
                BoundAs::Buffer(at) => {
                    let held = (buffers.iter())
                        .find(|(index, _)| *index == at)
                        .map(|(_, held)| *held);
                    let buffer = match held {
                        Some(held) => held,
                        None => {
                            let of = (resources.buffers.iter())
                                .find(|buffer| buffer.place.binding == at)
                                .ok_or_else(|| stated(format!("no buffer at {at}")))?;
                            let held = of.holding(side, &members)?;
                            buffers.push((at, held));
                            held
                        }
                    };
                    let address = ArgumentSlot::Address { buffer, offset: 0 };
                    (address, PassResource::Buffer(buffer))
                }
            };
            members.push((place, slot));
            named.push(Member {
                place,
                resource,
                written: true,
            });
        }
        for buffer in resources.buffers {
            let index = buffer.place.binding;
            let made = (buffers.iter()).find(|(at, _)| *at == index);
            let held = match made {
                Some((_, held)) => *held,
                None => buffer.holding(side, &members)?,
            };
            if index < BUFFER_TABLE {
                bound.push(Bound::Buffer {
                    buffer: held,
                    offset: buffer.offset,
                    index,
                });
            }
            if made.is_none() {
                buffers.push((index, held));
            }
        }
        for of in named {
            if !(buffers.iter()).any(|(index, _)| *index == of.place.buffer_binding) {
                return Err(stated(
                    "a member of an argument buffer not bound".to_owned(),
                ));
            }
            bound.push(Bound::Used {
                resource: of.resource,
                written: of.written,
            });
        }
        Ok(Placed {
            bound,
            buffers,
            textures,
            member_textures,
            pointed,
        })
    }

    /// Dispatch `program`, and what it left: the command buffer's status and the answer's bytes.
    pub(super) fn run(&mut self, side: &mut dyn Side, program: &Program) -> Answer<Node> {
        if let Some(tile) = program.tile() {
            return self.run_tile(side, program, tile);
        }
        let (input, binds) = program.stage_input(side)?;
        let pipeline = self.pipeline(side, program, input.as_ref())?;
        let mut steps = vec![ComputeStep::Pipeline(pipeline)];
        steps.extend(binds);

        let Placed {
            bound,
            buffers,
            textures,
            member_textures,
            ..
        } = self.place(side, program.resources())?;
        steps.extend(bound.into_iter().map(Bound::step));
        for table in &program.visible_function_tables {
            let mut entries = vec![None; table.size];
            for entry in &table.entries {
                *(entries.get_mut(entry.index))
                    .ok_or_else(|| stated("an entry past its table".to_owned()))? =
                    Some(entry.function.as_str());
            }
            let functions = self.linked.unwrap_or(self.library);
            steps.push(ComputeStep::FunctionTable {
                table: side.function_table(pipeline, functions, &entries)?,
                index: table.binding,
            });
        }
        for structure in &program.acceleration_structures {
            let spec = structure.spec().map_err(stated)?;
            steps.push(ComputeStep::AccelerationStructure {
                structure: side.acceleration_structure(&spec)?,
                index: structure.binding,
            });
        }
        for table in &program.intersection_function_tables {
            let entries: Vec<_> = table.entries.iter().map(Intersection::entry).collect();
            steps.push(ComputeStep::IntersectionTable {
                table: side.intersection_table(&IntersectionTable {
                    pipeline,
                    functions: self.linked.unwrap_or(self.library),
                    size: table.size,
                    entries: &entries,
                })?,
                index: table.binding,
            });
        }
        for memory in &program.threadgroup_memory {
            steps.push(ComputeStep::ThreadgroupMemory {
                length: memory.length,
                index: memory.binding,
            });
        }
        if let Some(imageblock) = &program.imageblock {
            let [width, height] = imageblock.dimensions;
            steps.push(ComputeStep::ImageblockSize { width, height });
        }
        let dispatch = program.dispatch.as_ref().expect("checked as it was read");
        if input.is_some() || dispatch.stage_in_region.is_some() {
            let whole = Region {
                origin: [0; 3],
                size: dispatch.grid,
            };
            let region = dispatch.stage_in_region.as_ref().unwrap_or(&whole);
            steps.push(ComputeStep::StageInRegion {
                origin: region.origin,
                size: region.size,
            });
        }
        steps.push(ComputeStep::DispatchThreads {
            grid: dispatch.grid,
            threads: dispatch.threads_per_threadgroup,
        });

        let outcome = side.compute_pass(&ComputePass {
            dispatching: Dispatching::Serial,
            steps: &steps,
        })?;
        if let Some((at, failure)) = outcome.first_refusal() {
            return Err(failure.clone().at_step(at));
        }
        if let Some(error) = outcome.error {
            return Err(Failure::named("CommandBufferError", format!("{error:?}")));
        }
        let status = Node::leaf("status", Observed::value(outcome.status));
        let left = Left {
            buffers,
            textures,
            member_textures,
            targets: Vec::new(),
        };
        let mut sites = vec![status];
        for (nth, output) in [&program.output]
            .into_iter()
            .chain(&program.also)
            .enumerate()
        {
            let name = match nth {
                0 => "answer".to_owned(),
                _ => format!("answer {}", nth + 1),
            };
            sites.push(Node::leaf(name, left.answer(side, output)?));
        }
        Ok(Node::branch("", sites))
    }

    /// Run `program`, a tile function, in one pass of tiles of `tile` over its attachments, and
    /// what it left as [`Self::run`] gives it.
    ///
    /// The state states the case's threadgroup as its limit, as every tile pipeline of the suite
    /// states its own ([`TilePipelineSpec::max_total_threads_per_threadgroup`]).
    fn run_tile(&mut self, side: &mut dyn Side, program: &Program, tile: [u32; 2]) -> Answer<Node> {
        let alone = program.textures.is_empty()
            && program.samplers.is_empty()
            && program.function_constants.is_empty()
            && program.threadgroup_memory.is_empty()
            && program.kernel_stage_inputs.is_empty()
            && program.linked().next().is_none()
            && program.argument_buffer_buffers.is_empty()
            && program.argument_buffer_textures.is_empty()
            && program.argument_buffer_samplers.is_empty();
        if !alone || self.constants {
            return Err(stated("a tile function of more than buffers".to_owned()));
        }
        let dispatch = program.dispatch.as_ref().expect("checked as it was read");
        let mut attached: Vec<&Target> = program.render_targets.iter().collect();
        attached.sort_by_key(|target| target.index);
        let mut formats = Vec::new();
        let mut targets = Vec::new();
        for (index, target) in attached.into_iter().enumerate() {
            let [width, height] = target.dimensions;
            if target.index as usize != index || [width, height, 1] != dispatch.grid {
                return Err(stated("an attachment out of its place".to_owned()));
            }
            let format = authored_names::pixel_format(&target.format).map_err(stated)?;
            let bytes = &target.initial_bytes_b64.0;
            let texel = bytes.len() as u32 / (width * height);
            let spec = TextureSpec::new(
                format,
                target.dimensions,
                width * texel,
                TextureRole::RenderTarget,
            );
            formats.push(format);
            targets.push((target, side.texture_2d_in_role(&spec, bytes)?, texel));
        }
        let threads = dispatch.threads_per_threadgroup;
        let spec = TilePipelineSpec::new(&program.entry, &formats, threads.iter().product());
        let state = side.tile_pipeline(self.library, &spec)?;
        let mut steps = vec![TileStep::Pipeline(state)];
        let mut buffers = Vec::new();
        for buffer in &program.buffers {
            let (held, index) = (buffer.made(side)?, buffer.place.binding);
            steps.push(TileStep::TileBuffer {
                buffer: held,
                offset: 0,
                index,
            });
            buffers.push((index, held));
        }
        steps.push(TileStep::DispatchThreadsPerTile(threads));
        let handles: Vec<Handle> = targets.iter().map(|(_, held, _)| *held).collect();
        let outcome = side.tile_pass(&handles, tile, &steps)?;
        let refused = outcome.refused.iter().enumerate();
        if let Some((at, failure)) = refused.flat_map(|(at, of)| Some((at, of.as_ref()?))).next() {
            return Err(failure.clone().at_step(at));
        }
        if let Some(error) = outcome.error {
            return Err(Failure::named("CommandBufferError", format!("{error:?}")));
        }
        let status = Node::leaf("status", Observed::value(outcome.status));
        let left = Left {
            buffers,
            textures: Vec::new(),
            member_textures: Vec::new(),
            targets,
        };
        let answer = left.answer(side, &program.output)?;
        Ok(Node::branch("", vec![status, Node::leaf("answer", answer)]))
    }
}

/// Where `text`'s functions take a texture of `access::read_write`: Metal has such a texture hold
/// both usages, whatever of the two a row's answer needs.
fn read_write(text: &str) -> Vec<u32> {
    (text.lines())
        .filter(|line| line.contains("!\"air.texture\"") && line.contains("!\"air.read_write\""))
        .filter_map(|line| line.split("!\"air.location_index\", i32 ").nth(1))
        .filter_map(|rest| {
            let mut numbers = rest.split(", i32 ").map(|text| {
                let digits = text.split(|c: char| !c.is_ascii_digit()).next();
                digits.unwrap_or_default().parse::<u32>()
            });
            let first = numbers.next()?.ok()?;
            // An array of textures takes a place for each.
            let count = numbers.next()?.ok()?;
            Some(first..first + count)
        })
        .flatten()
        .collect()
}

/// The words of an argument buffer that starts from `bytes`, with `members` in their places.
fn argument_words(bytes: &[u8], members: &[&(Place, ArgumentSlot)]) -> Answer<Vec<ArgumentSlot>> {
    let mut words: Vec<ArgumentSlot> = (bytes.chunks(8))
        .map(|chunk| {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            ArgumentSlot::Plain(u64::from_le_bytes(word))
        })
        .collect();
    for (place, member) in members {
        let word = (place.field_offset.is_multiple_of(8))
            .then(|| words.get_mut(place.field_offset / 8))
            .flatten()
            .ok_or_else(|| stated(format!("a member at byte {}", place.field_offset)))?;
        *word = *member;
    }
    Ok(words)
}

/// The bytes `output` selects of `buffers` and `textures`.
pub(super) fn answer(
    side: &mut dyn Side,
    output: &Output,
    buffers: &[(u32, Handle)],
    textures: &[Held<'_>],
) -> Answer<Observed> {
    let left = Left {
        buffers: buffers.to_vec(),
        textures: textures.to_vec(),
        member_textures: Vec::new(),
        targets: Vec::new(),
    };
    left.answer(side, output)
}

/// A texture of a row on its side, and for a texture buffer the buffer under it.
pub(super) type Held<'a> = (&'a Texture, Handle, Option<Handle>);

/// What a pass wrote, for the row's output to select from.
struct Left<'a> {
    /// Each bound buffer, under its index.
    buffers: Vec<(u32, Handle)>,
    textures: Vec<Held<'a>>,
    /// The textures an argument buffer names.
    member_textures: Vec<Held<'a>>,
    /// Each attachment, with the bytes of a texel.
    targets: Vec<(&'a Target, Handle, u32)>,
}

impl Left<'_> {
    /// The bytes `output` selects.
    fn answer(&self, side: &mut dyn Side, output: &Output) -> Answer<Observed> {
        match *output {
            Output::Buffer {
                binding,
                offset,
                length,
            } => {
                let (_, buffer) = (self.buffers.iter())
                    .find(|(index, _)| *index == binding)
                    .ok_or_else(|| stated(format!("no buffer at {binding}")))?;
                let bytes = side.read_buffer(*buffer, offset as u64, length)?;
                let element = match (offset | length).is_multiple_of(4) {
                    true => Element::U32,
                    false => Element::U8,
                };
                let layout = ByteLayout::buffer(offset as u64, length as u64, element);
                Ok(Observed::bytes(bytes, layout))
            }
            Output::Texture {
                binding,
                origin,
                dimensions,
            } => {
                let held = (self.textures.iter())
                    .find(|(texture, ..)| texture.place.binding == binding)
                    .ok_or_else(|| stated(format!("no texture at {binding}")))?;
                texture_answer(side, held, origin, dimensions)
            }
            Output::ArgumentBufferTexture {
                buffer_binding,
                field_offset,
                origin,
                dimensions,
            } => {
                let at = |place: &Place| (place.buffer_binding, place.field_offset);
                let held = (self.member_textures.iter())
                    .find(|(texture, ..)| at(&texture.place) == (buffer_binding, field_offset))
                    .ok_or_else(|| stated(format!("no texture at byte {field_offset}")))?;
                texture_answer(side, held, origin, dimensions)
            }
            Output::RenderTarget {
                index,
                origin: [x, y],
                dimensions: [columns, rows],
            } => {
                let (target, held, texel) = (self.targets.iter())
                    .find(|(target, ..)| target.index == index)
                    .ok_or_else(|| stated(format!("no attachment {index}")))?;
                let size = target.dimensions;
                let row = size[0] * texel;
                let left = side.read_texture(*held, size, row)?;
                let image = (row * size[1]) as usize;
                Ok(region(
                    &left,
                    *texel,
                    (row, image),
                    [x, y, 0],
                    [columns, rows, 1],
                ))
            }
        }
    }
}

/// The texels of `held` that `origin` and `dimensions` select.
fn texture_answer(
    side: &mut dyn Side,
    (texture, held, under): &Held<'_>,
    origin: [u32; 3],
    dimensions: [u32; 3],
) -> Answer<Observed> {
    let texel = texture.texel().map_err(stated)?;
    let (whole, _) = texture.texture_type.extent(texture.dimensions, 0);
    let row = whole[0] * texel;
    let image = (row * whole[1]) as usize;
    let left = match under {
        Some(buffer) => side.read_buffer(*buffer, 0, image)?,
        None => read_images(side, texture, *held, whole, row)?,
    };
    // The region's second axis is a 1D array's layers, and its third a 3D texture's planes or the
    // layers of any other.
    let (origin, dimensions) = match texture.texture_type {
        Kind::D1Array => ([origin[0], 0, origin[1]], [dimensions[0], 1, dimensions[1]]),
        _ => (origin, dimensions),
    };
    Ok(region(&left, texel, (row, image), origin, dimensions))
}

/// The region `origin` and `dimensions` select of the images `left` holds one after another, row
/// after row: `texel` bytes a texel, `row` bytes a row and `image` bytes an image.
fn region(
    left: &[u8],
    texel: u32,
    (row, image): (u32, usize),
    origin: [u32; 3],
    dimensions: [u32; 3],
) -> Observed {
    let pitch = dimensions[0] * texel;
    let mut bytes = Vec::new();
    for at in origin[2]..origin[2] + dimensions[2] {
        for y in origin[1]..origin[1] + dimensions[1] {
            let from = at as usize * image + (y * row + origin[0] * texel) as usize;
            bytes.extend(&left[from..][..pitch as usize]);
        }
    }
    let element = match texel {
        1 => Element::U8,
        2 => Element::U16,
        _ => Element::U32,
    };
    let count = dimensions[1] * dimensions[2];
    let layout = ByteLayout::rows(
        count,
        element,
        pitch / element.size(),
        pitch,
        Gaps::Compared,
    );
    Observed::bytes(bytes, layout)
}

/// Level 0 of every layer and plane of `held`, one after another, `row` bytes a row.
fn read_images(
    side: &mut dyn Side,
    texture: &Texture,
    held: Handle,
    whole: [u32; 3],
    row: u32,
) -> Answer<Vec<u8>> {
    let size = [whole[0], whole[1]];
    let image = u64::from(row * whole[1]);
    let (_, layers) = texture.texture_type.extent(texture.dimensions, 0);
    let places: Vec<ReadAt> = match texture.texture_type {
        Kind::D3 => (0..whole[2]).map(ReadAt::depth_plane).collect(),
        _ => (0..layers).map(|layer| ReadAt::new(0, layer)).collect(),
    };
    let length = image as usize * places.len();
    let into = side.zeroed_buffer(length)?;
    let copies: Vec<RenderWork> = (places.into_iter().enumerate())
        .map(|(n, at)| RenderWork::ReadTexture {
            texture: held,
            into,
            offset: n as u64 * image,
            row_pitch: row,
            size,
            plane: Plane::Whole,
            at,
        })
        .collect();
    let outcome = side.render(&copies)?;
    for piece in 0..copies.len() {
        if let Some(failure) = outcome.refusal(piece) {
            return Err(failure.clone());
        }
    }
    side.read_buffer(into, 0, length)
}

/// `fixture`, decoded, where it declares function constants.
#[cfg(test)]
pub(super) fn with_constants(fixture: Fixture) -> Option<metal2vulkan_air::Decoded> {
    let text = (fixture.text(crate::fixture::RUNTIME_TEXT)).expect("a committed fixture");
    text.contains("air.function_constant").then(|| {
        let mut meter = metal2vulkan_air::budget::Meter::new(&metal2vulkan::Budget::standard());
        let bitcode = fixture.bitcode().expect("a fixture that assembles");
        metal2vulkan_air::decode(&bitcode, &mut meter)
            .unwrap_or_else(|why| panic!("{}: {why}", fixture.name))
    })
}

/// The function constants without a value that `entry` of `library`, made with `given`, still reads.
///
/// `newFunctionWithName:constantValues:error:` makes such a function, and Metal leaves what it reads
/// undefined. A kernel that branched on one had no end on an M3 Max and held its GPU until the
/// process died, where the runtime reads the constant as false and lavapipe ends it: no row may
/// state one.
#[cfg(test)]
pub(super) fn undefined_reads(
    library: &metal2vulkan_air::Decoded,
    entry: &str,
    given: &[ConstantValue],
) -> Vec<u32> {
    use metal2vulkan_air::canon::{specialize, ConstValue, SpecRequest};
    let constants = (given.iter())
        .map(|value| {
            let crate::function_facts::ConstantAt::Index(index) = value.at else {
                panic!("a row states its constants by their indices");
            };
            let held = ConstValue {
                ty: value.data_type,
                bytes: value.bytes.clone().into(),
            };
            (index, held)
        })
        .collect();
    let request = SpecRequest {
        call_stack_depth: 1,
        open_cl_mode: false,
        entry: entry.to_owned(),
        constants,
    };
    let mut meter = metal2vulkan_air::budget::Meter::new(&metal2vulkan::Budget::standard());
    specialize(library.module.clone(), &library.abi, &request, &mut meter)
        .unwrap_or_else(|why| panic!("{entry}: {why}"))
        .undefined_reads
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan::metal::DataType;

    /// The `case_id`s of the authored cases over committed fixtures, with each one's shard and
    /// fixture path.
    fn authored() -> BTreeMap<String, (u32, String)> {
        let field = |line: &str, name: &str| {
            let (_, rest) = line.split_once(&format!("\"{name}\":\""))?;
            Some(rest.split_once('"')?.0.to_owned())
        };
        let mut found = BTreeMap::new();
        for shard in 0..64 {
            for line in shard_text(shard).expect("a committed shard").lines() {
                if let Some(source) = field(line, "public_source") {
                    let id = field(line, "case_id").expect("an authored case has its id");
                    found.insert(id, (shard, source));
                }
            }
        }
        found
    }

    /// A row under bounds has columns, and keeps elements to compare: one whose every element is left
    /// out would run and hold nothing. Its bytes compare once each, or are counted as left out.
    #[test]
    fn every_bounded_row_compares_elements() {
        for case in all() {
            if !case.rows.iter().any(Row::bounded) {
                continue;
            }
            for (row, program) in case.programs().expect("a committed shard") {
                if !row.bounded() {
                    continue;
                }
                assert!(
                    !crate::float_columns::of(row.entry, row.title).is_empty(),
                    "{}: no column of {}",
                    row.title,
                    row.entry
                );
                let Output::Buffer { length, .. } = program.output else {
                    panic!("{}: the columns are a buffer's", row.title);
                };
                let nodes = (program.columns(row.title, &vec![0; length]))
                    .unwrap_or_else(|why| panic!("{}: {why}", row.title));
                let mut names = BTreeSet::new();
                let mut compared = 0;
                for node in &nodes {
                    assert!(names.insert(&node.name), "{}: {}", row.title, node.name);
                    if let Value::Bytes(bytes) = &node.observed.value {
                        compared += bytes.len();
                    }
                }
                assert!(compared > 0, "{}: every element is left out", row.title);
                assert!(compared <= length, "{}", row.title);
            }
        }
    }

    /// The list holds each authored case over a committed fixture once, where it stands, and no
    /// other: a new one, or one whose statement moved, is a line for the script to write.
    #[test]
    fn the_list_holds_every_authored_case_over_a_committed_fixture() {
        let authored = authored();
        let mut seen = BTreeSet::new();
        for row in listed() {
            let (shard, source) = (authored.get(row.id))
                .unwrap_or_else(|| panic!("{}: no authored case {}", row.title, row.id));
            let named = row.fixture.trim_start_matches("./");
            assert!(source.ends_with(&format!("/{named}.ll")), "{}", row.title);
            assert_eq!(row.shard, *shard, "{}", row.title);
            assert!(seen.insert(row.id), "{} is listed twice", row.title);
        }
        let missing: Vec<_> = (authored.iter())
            .filter(|(id, _)| !seen.contains(id.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "run scripts/conformance-programs/programs.py: {missing:?}"
        );
    }

    fn program(more: &str) -> Result<Program, String> {
        let text = format!(
            r#"{{"entry":"k","stage":"kernel","compare":{{"kind":"exact"}},"case_id":"0",
            "output":{{"kind":"buffer","binding":0,"offset":0,"length":4}},
            "dispatch":{{"grid":[1,1,1],"threads_per_threadgroup":[1,1,1]}},"imageblock":null{more}}}"#
        );
        let program = serde_json::from_str::<Program>(&text).map_err(|error| error.to_string())?;
        program.check().map(|()| program)
    }

    /// A field the family does not run is an error that names it, in the case and in a resource.
    #[test]
    fn every_case_a_notice_names_runs() {
        let running: BTreeSet<&str> = (listed().into_iter())
            .filter(Row::runs)
            .map(|row| row.case.trim_start_matches("program-"))
            .collect();
        for (kind, cases) in NOTICES {
            for case in *cases {
                assert!(
                    running.contains(case),
                    "{}: {case} runs no row",
                    kind.code()
                );
            }
        }
    }

    #[test]
    fn a_field_the_family_does_not_run_is_an_error_that_names_it() {
        program(r#","sparse_heaps":[]"#).expect("an empty field states nothing");
        let why = program(r#","sparse_heaps":[{"binding":0}]"#).unwrap_err();
        assert!(why.contains("`sparse_heaps`"), "{why}");
        let sampled = |more: &str| {
            program(&format!(
                r#","textures":[{{"binding":0,"role":"input","texture_type":"d2",
                "format":"rgba8_unorm","dimensions":[2,1,1],"bytes_b64":"AAAAAAAAAAA="{more}}}]"#
            ))
        };
        let texture = sampled("").expect("a texture of two texels");
        assert_eq!(texture.textures[0].texel(), Ok(4));
        assert_eq!(texture.textures[0].format(), Ok(PixelFormat::RGBA8Unorm));
        let why = sampled(r#","swizzle":"bgra""#).unwrap_err();
        assert!(why.contains("`swizzle`"), "{why}");
    }

    /// Every name the authored cases spell a Metal value by is one Metal has.
    #[test]
    fn metal_values_are_found_by_their_authored_names() {
        let format = |name| authored_names::pixel_format(name).unwrap();
        assert_eq!(format("rgba8_unorm_srgb"), PixelFormat::RGBA8UnormSRGB);
        assert_eq!(format("a1bgr5_unorm"), PixelFormat::A1BGR5Unorm);
        assert_eq!(format("depth32_float"), PixelFormat::Depth32Float);
        let constant = Constant {
            index: 3,
            scalar_type: "u8".to_owned(),
            lanes: 4,
            bytes_b64: Base64(vec![1, 2, 3, 4]),
        };
        assert_eq!(constant.value().unwrap().data_type, DataType::UChar4);
    }

    /// The product's rounding error compares as either of its two answers, at its own element alone
    /// and only where the function announces its `Fma`: a third answer there differs, and so do the
    /// same two answers at the element after it.
    #[test]
    fn a_products_rounding_error_is_one_of_two_answers() {
        use crate::allowance::Offered;
        let (title, offset, [fused, apart]) = PRODUCT_ERROR;
        let case = (all().into_iter())
            .find(|case| case.rows.iter().any(|row| row.title == title))
            .expect("the row's case");
        let recording = crate::recording::read(case.name()).expect("a committed recording");
        let metal = (recording.answer().expect("Metal's answer").deterministic())
            .expect("one transcript")
            .clone();
        let answered = |offset: usize, word: u64, announced: &[String]| {
            let mut ours = metal.clone();
            let mut sites = ours.root.children.iter_mut();
            let row = (sites.find(|node| node.name == title)).expect("the row's site");
            let answer = (row.children.iter_mut()).find(|node| node.name == "answer");
            let Value::Bytes(bytes) = &mut answer.expect("the row's answer").observed.value else {
                panic!("the row answers bytes");
            };
            let word = u32::try_from(word).expect("a 32-bit element");
            bytes[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
            let offered = Offered::notices(announced);
            crate::compare::compare_run(&metal, &ours, &case.allowances(), offered, false)
        };
        for kind in [Degradation::NativeFma, Degradation::DeviceArithmetic] {
            let announced = [kind.code().to_owned()];
            let same = answered(offset, fused, &announced);
            assert!(same.is_exact(), "Metal's own answer: {same:?}");
            let rounded = answered(offset, apart, &announced);
            assert!(rounded.divergences.is_empty(), "{rounded:?}");
            assert_eq!(rounded.announced.len(), 1, "{rounded:?}");
            for (offset, word, why) in [
                (offset, fused + 1, "a third answer"),
                (offset + 4, fused, "the element after it"),
                (offset + 4, apart, "the element after it"),
            ] {
                let held = answered(offset, word, &announced);
                assert_eq!(held.divergences.len(), 1, "{why}: {held:?}");
            }
        }
        let silent = answered(offset, apart, &[]);
        assert!(!silent.divergences.is_empty() || !silent.bad_allowances.is_empty());
    }

    /// The bytes of a mipmapped array are level 0's layers, then level 1's.
    #[test]
    fn a_textures_bytes_are_its_levels_layers_in_order() {
        let texture = program(
            r#","textures":[{"binding":0,"role":"input","texture_type":"cube_array","mip_levels":2,
            "format":"r8_unorm","dimensions":[2,2,12],"bytes_b64":""}]"#,
        )
        .expect("a cube array of two cubes");
        let texture = &texture.textures[0];
        let (parts, texels) = texture.parts();
        assert_eq!((parts.len(), texels), (24, 12 * 4 + 12));
        let last = parts.last().expect("a part");
        assert_eq!((last.level, last.layer, last.size), (1, 11, [1, 1, 1]));
        assert_eq!(last.from, texels - 1);
        assert_eq!(texture.texture_type.array_length(12), 2);
    }
}

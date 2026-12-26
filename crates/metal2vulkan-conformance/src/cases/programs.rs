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
//! undefined.
//!
//! Nothing here can fault a GPU: the checker that admits an authored case holds every access inside
//! a resource, or outside a texture, where Metal defines it, and every loop to a stated bound.

use crate::allowance::Allowance;
use crate::authored_names;
use crate::case::{
    call, Abort, Answer, ArgumentSlot, Case, Failure, Handle, Input, MetalSource, SamplerSpec,
    Side, StageInAttribute, StageInLayout, StageInput,
};
use crate::compute_pass::{
    ComputePass, ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::recording::ShaderRef;
use crate::render::{ReadAt, RenderWork};
use crate::replay::notice_allowance;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use crate::work::Plane;
use metal2vulkan::metal::{
    PixelFormat, SamplerAddressMode, StepFunction, TextureType, TextureUsage,
};
use serde::Deserialize;
use std::collections::BTreeMap;

/// The list of rows, `scripts/conformance-programs/programs.py`'s output.
const LIST: &str = include_str!("../../programs.tsv");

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
    /// `runs`, what the row waits for, or why it is left out.
    pub state: &'static str,
}

impl Row {
    /// Whether the suite runs the row.
    pub fn runs(&self) -> bool {
        self.state == "runs"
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

/// Every line of the list.
pub fn listed() -> Vec<Row> {
    (LIST.lines())
        .filter(|line| !line.starts_with('#'))
        .map(|line| Row::of(line).unwrap_or_else(|| panic!("programs.tsv: {line}")))
        .collect()
}

/// The notices a case's pipelines or textures announce beside the device's own arithmetic
/// ([`crate::replay::NATIVE_NOTES`]), by the cases that provoke them. None loosens an answer: every
/// row compares exactly.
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
        &["a2-bicubic-weights", "bcu-forms"],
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
        Degradation::F16FmaDoubleRounding,
        &[
            "dsm-uniform",
            "dsm-whole-by-buffer",
            "dsm-whole-by-simdgroup",
            "dsm2-zero-sign",
            "dsm2-zero-sign-uniform",
        ],
    ),
    (
        Degradation::PixelSamplerScaling,
        &[
            "a4-sample-grad",
            "handles",
            "mip-level-sampling",
            "msf-runtime-samplers",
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
        ],
    ),
    (
        Degradation::RestrictedDepthRange,
        &[
            "handles",
            "tail-argument-samplers",
            "unk-gather",
            "unk-sample-grad",
        ],
    ),
    (
        Degradation::RestrictedDepthUpload,
        &[
            "handles",
            "tail-argument-samplers",
            "unk-gather",
            "unk-read-depth-cube",
            "unk-sample-grad",
        ],
    ),
    (Degradation::SwizzledOpaqueBlackBorder, &["a2-border-color"]),
    (
        Degradation::UnmeasuredGroupSpeculation,
        &["a3-quad-votes-divergent"],
    ),
];

/// The shard file `shard` of the authored cases, whole.
fn shard_text(shard: u32) -> Result<String, String> {
    let path = metal2vulkan_devtools::validation_dir()
        .join("corpus/cases")
        .join(format!("shard_{shard:03}.jsonl"));
    std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))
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
                let id = format!("\"case_id\":\"{}\"", row.id);
                let line = (text.lines().find(|line| line.contains(&id)))
                    .ok_or_else(|| format!("shard {} has no case {}", row.shard, row.id))?;
                let program = serde_json::from_str::<Program>(line)
                    .map_err(|error| format!("{}: {error}", row.title))?;
                program
                    .check()
                    .map_err(|why| format!("{}: {why}", row.title))?;
                Ok((*row, program))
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
        self.fixture().shaders(&entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture().inputs()?;
        for row in &self.rows {
            inputs.push(Input::bytes(row.title, row.id.as_bytes()));
        }
        Ok(inputs)
    }

    fn allowances(&self) -> Vec<Allowance> {
        let stem = self.name().trim_start_matches("program-");
        (NOTICES.iter())
            .filter(|(_, cases)| cases.contains(&stem))
            .map(|(kind, _)| notice_allowance(kind.code()))
            .collect()
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let programs = self.programs().map_err(|why| Abort {
            at: "programs".to_owned(),
            failure: Failure::named("AuthoredCaseNotRead", why),
        })?;
        let mut bench = Bench::at("library", self.fixture(), side, sites)?;
        for (row, program) in &programs {
            match bench.run(side, program) {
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
    /// The size of each threadgroup's explicit imageblock, which [`super::fixture_programs`]' rows
    /// state.
    #[serde(default)]
    imageblock: Option<[u32; 2]>,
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
    #[serde(flatten)]
    rest: Rest,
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
type Rest = BTreeMap<String, serde_json::Value>;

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
        }
    }

    /// The extent of level `level` in texels, and the layers.
    fn extent(self, [width, second, third]: [u32; 3], level: u32) -> ([u32; 3], u32) {
        let half = |axis: u32| (axis >> level).max(1);
        match self {
            Kind::Buffer | Kind::D1 => ([half(width), 1, 1], 1),
            Kind::D1Array => ([half(width), 1, 1], second),
            Kind::D3 => ([half(width), half(second), half(third)], 1),
            Kind::D2 | Kind::D2Array | Kind::Cube | Kind::CubeArray => {
                ([half(width), half(second), 1], third)
            }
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
    #[serde(flatten)]
    start: Start,
    #[serde(flatten)]
    rest: Rest,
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

    /// The bytes of a texel: the texture's bytes are its texels alone, with no gap.
    fn texel(&self) -> Result<u32, String> {
        let (_, texels) = self.parts();
        let bytes = self.start.bytes()?.len();
        match texels != 0 && bytes.is_multiple_of(texels) {
            true => Ok((bytes / texels) as u32),
            false => Err(format!("{bytes} bytes for {texels} texels")),
        }
    }

    /// The texture on `side`, and for a texture buffer the buffer under it.
    fn made(&self, side: &mut dyn Side, bench: &Bench) -> Answer<(Handle, Option<Handle>)> {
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
        let texture = side.texture(&TextureRequest {
            texture_type: self.texture_type.metal(),
            size,
            levels: self.mip_levels,
            slices: self.texture_type.array_length(layers),
            usage,
            uploads: &uploads,
            ..TextureRequest::read_2d(format.as_raw(), size[0], size[1])
        })?;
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
        for (field, value) in &self.rest {
            let empty = value.is_null()
                || (value.as_array()).is_some_and(Vec::is_empty)
                || (value.as_object()).is_some_and(serde_json::Map::is_empty);
            if !empty && !SILENT.contains(&field.as_str()) {
                return Err(format!("the family does not run `{field}`"));
            }
        }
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
    pub(super) textures: Vec<(&'a Texture, Handle, Option<Handle>)>,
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
        let mut textures: Vec<(&Texture, Handle, Option<Handle>)> = Vec::new();
        for texture in resources.textures {
            let (held, under) = texture.made(side, self)?;
            bound.push(Bound::Texture {
                texture: held,
                index: texture.place.binding,
            });
            textures.push((texture, held, under));
        }
        for texture in resources.argument_buffer_textures {
            let (held, _) = texture.made(side, self)?;
            members.push((texture.place, ArgumentSlot::Texture(held)));
            named.push(Member {
                place: texture.place,
                resource: PassResource::Texture(held),
                written: texture.role != Role::Input,
            });
        }
        for buffer in resources.argument_buffer_buffers {
            let held = side.buffer(buffer.start.bytes().map_err(stated)?)?;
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
                            let held = side.buffer(of.start.bytes().map_err(stated)?)?;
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
            let (bytes, index) = (buffer.start.bytes().map_err(stated)?, buffer.place.binding);
            let of = |(place, _): &&(Place, ArgumentSlot)| place.buffer_binding == index;
            let made = (buffers.iter()).find(|(at, _)| *at == index);
            let held = match (made.copied(), members.iter().any(|member| of(&member))) {
                (Some((_, held)), _) => held,
                (None, false) => side.buffer(bytes)?,
                (None, true) => {
                    let held: Vec<_> = members.iter().filter(of).collect();
                    side.argument_buffer(&argument_words(bytes, &held)?)?
                }
            };
            bound.push(Bound::Buffer {
                buffer: held,
                offset: buffer.offset,
                index,
            });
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
        })
    }

    /// Dispatch `program`, and what it left: the command buffer's status and the answer's bytes.
    pub(super) fn run(&mut self, side: &mut dyn Side, program: &Program) -> Answer<Node> {
        let (input, binds) = program.stage_input(side)?;
        let pipeline = self.pipeline(side, program, input.as_ref())?;
        let mut steps = vec![ComputeStep::Pipeline(pipeline)];
        steps.extend(binds);

        let Placed {
            bound,
            buffers,
            textures,
        } = self.place(side, program.resources())?;
        steps.extend(bound.into_iter().map(Bound::step));
        for memory in &program.threadgroup_memory {
            steps.push(ComputeStep::ThreadgroupMemory {
                length: memory.length,
                index: memory.binding,
            });
        }
        if let Some([width, height]) = program.imageblock {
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
        let mut left = vec![status];
        for (nth, output) in [&program.output]
            .into_iter()
            .chain(&program.also)
            .enumerate()
        {
            let name = match nth {
                0 => "answer".to_owned(),
                _ => format!("answer {}", nth + 1),
            };
            let answer = answer(side, output, &buffers, &textures)?;
            left.push(Node::leaf(name, answer));
        }
        Ok(Node::branch("", left))
    }
}

/// Where `text`'s functions take a texture of `access::read_write`: Metal has such a texture hold
/// both usages, whatever of the two a row's answer needs.
fn read_write(text: &str) -> Vec<u32> {
    (text.lines())
        .filter(|line| line.contains("!\"air.texture\"") && line.contains("!\"air.read_write\""))
        .filter_map(|line| line.split("!\"air.location_index\", i32 ").nth(1))
        .filter_map(|rest| rest.split(',').next()?.parse().ok())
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

/// The bytes `output` selects of what the pass left.
pub(super) fn answer(
    side: &mut dyn Side,
    output: &Output,
    buffers: &[(u32, Handle)],
    textures: &[(&Texture, Handle, Option<Handle>)],
) -> Answer<Observed> {
    match *output {
        Output::Buffer {
            binding,
            offset,
            length,
        } => {
            let (_, buffer) = (buffers.iter())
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
            let (texture, held, under) = (textures.iter())
                .find(|(texture, ..)| texture.place.binding == binding)
                .ok_or_else(|| stated(format!("no texture at {binding}")))?;
            let texel = texture.texel().map_err(stated)?;
            let (whole, _) = texture.texture_type.extent(texture.dimensions, 0);
            let row = whole[0] * texel;
            let image = (row * whole[1]) as usize;
            let left = match under {
                Some(buffer) => side.read_buffer(*buffer, 0, image)?,
                None => read_images(side, texture, *held, whole, row)?,
            };
            // The region selected, row after row: its second axis is a 1D array's layers, and its
            // third a 3D texture's planes or the layers of any other.
            let layers = matches!(texture.texture_type, Kind::D1Array);
            let (rows, images) = match layers {
                true => ([0, 1], [origin[1], dimensions[1]]),
                false => ([origin[1], dimensions[1]], [origin[2], dimensions[2]]),
            };
            let width = (dimensions[0] * texel) as usize;
            let mut bytes = Vec::new();
            for at in images[0]..images[0] + images[1] {
                for y in rows[0]..rows[0] + rows[1] {
                    let from = at as usize * image + (y * row + origin[0] * texel) as usize;
                    bytes.extend(&left[from..][..width]);
                }
            }
            let element = match texel {
                1 => Element::U8,
                2 => Element::U16,
                _ => Element::U32,
            };
            let count = rows[1] * images[1];
            let pitch = width as u32;
            let layout = ByteLayout::rows(
                count,
                element,
                pitch / element.size(),
                pitch,
                Gaps::Compared,
            );
            Ok(Observed::bytes(bytes, layout))
        }
    }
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
    use std::collections::BTreeSet;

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
        program(r#","texture_arrays":[]"#).expect("an empty field states nothing");
        let why = program(r#","texture_arrays":[{"binding":0}]"#).unwrap_err();
        assert!(why.contains("`texture_arrays`"), "{why}");
        let sampled = |more: &str| {
            program(&format!(
                r#","textures":[{{"binding":0,"role":"input","texture_type":"d2",
                "format":"rgba8_unorm","dimensions":[2,1,1],"bytes_b64":"AAAAAAAAAAA="{more}}}]"#
            ))
        };
        let texture = sampled("").expect("a texture of two texels");
        assert_eq!(texture.textures[0].texel(), Ok(4));
        assert_eq!(texture.textures[0].format(), Ok(PixelFormat::RGBA8Unorm));
        let why = sampled(r#","sample_count":4"#).unwrap_err();
        assert!(why.contains("`sample_count`"), "{why}");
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

//! `vertex-attribute-classes`, `stage-input-attribute-classes` and `patch-attribute-classes`: which
//! formats Metal makes a pipeline state of for an attribute of each class, and the same three of a
//! library built for macOS 11 (`…-of-macos-11`). `attribute-classes-of-bools` asks the same of the
//! declared types `bool` and `bool4`, which no format is a value of, in a vertex function and in a
//! kernel, and `patch-attribute-classes-of-bools` at a patch's control point and as a patch's own.
//!
//! The format sweeps (`vertex_formats`, `integer_vertex_attributes`, `wide_int_attributes`) compare
//! what each format reads as in an attribute Metal takes it for. These ask of every format and each
//! of eight declared types, floats and integers of each sign and width, whether a state is made at
//! all: a 32-bit integer format in a `float4` attribute and an unsigned format in an `int4` one are
//! pairs a program states by mistake, and whether it gets a state or nil decides what it draws.
//!
//! A vertex function, a kernel and a post-tessellation vertex function each state and read their
//! attributes by a path of its own (`MTLVertexDescriptor`, `MTLStageInputOutputDescriptor`, and a
//! patch's control-point call and argument), so each is asked for itself. The library built for
//! macOS 11 asks whether the answer is the function's or the deployment target's.
//!
//! A site is one pair, named by the function and the format. `Invalid` is left out of each table: it
//! is the absence of an attribute, which `vertex-attributes-the-function-does-not-read` asks.
//!
//! The integer formats of the other sign than an integer attribute's are left out too.
//!
//! These make pipeline states and commit no work.
//!
//! `vertex-attribute-casts` and `vertex-attribute-casts-of-macos-11` draw the pairs of a vertex
//! function that cast between widths and to a float from 32 bits: a 32-bit integer format read as a
//! `float4` or a `half4`, and an integer one read as a narrower integer. A pair Metal makes a state of
//! draws eight points, whose vertices write the attribute they fetched into a buffer; one it makes
//! none of is that answer alone. No rasterization, no attachment, no loop, and every fetch and write
//! inside its buffer.

use crate::case::{
    call, drawn_or_refused, made, Abort, Case, Handle, Input, MetalSource, Side, StageInAttribute,
    StageInLayout, StageInput,
};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction, TessellationState,
    VertexAttribute, VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::{
    AttributeFormat, PrimitiveType, StepFunction, VertexFormat, VertexStepFunction,
};

/// The size of the widest format, which every layout's element has.
const STRIDE: u32 = 16;

/// Who reads the attributes of a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reader {
    /// A vertex function.
    Vertex,
    /// A kernel, through its `[[stage_in]]`.
    Kernel,
    /// A post-tessellation vertex function, a control point's and a patch's.
    Patch,
}

/// The entry points of the readers named, one a declared type.
macro_rules! entries {
    ($($reader:literal),+) => {
        &[$(
            concat!("ac_", $reader, "_float4"),
            concat!("ac_", $reader, "_half4"),
            concat!("ac_", $reader, "_int4"),
            concat!("ac_", $reader, "_uint4"),
            concat!("ac_", $reader, "_short4"),
            concat!("ac_", $reader, "_ushort4"),
            concat!("ac_", $reader, "_char4"),
            concat!("ac_", $reader, "_uchar4"),
        )+]
    };
}

impl Reader {
    fn entries(self) -> &'static [&'static str] {
        match self {
            Reader::Vertex => entries!("vertex"),
            Reader::Kernel => entries!("kernel"),
            Reader::Patch => entries!("point", "patch"),
        }
    }

    /// Every format the reader's descriptor states an attribute as, by its raw value.
    fn formats(self) -> Vec<(u32, &'static str)> {
        match self {
            Reader::Kernel => AttributeFormat::ALL
                .iter()
                .filter(|&&format| format != AttributeFormat::Invalid)
                .map(|format| (format.as_raw(), format.name()))
                .collect(),
            Reader::Vertex | Reader::Patch => VertexFormat::ALL
                .iter()
                .filter(|&&format| format != VertexFormat::Invalid)
                .map(|format| (format.as_raw(), format.name()))
                .collect(),
        }
    }
}

/// The descriptor that reads attribute 0 as `format` from buffer 1.
fn stage_input(format: AttributeFormat) -> StageInput {
    let attribute = StageInAttribute {
        index: 0,
        format,
        offset: 0,
        buffer_index: 1,
    };
    let layout = StageInLayout {
        buffer_index: 1,
        stride: Some(STRIDE),
        step_function: StepFunction::ThreadPositionInGridX,
        step_rate: 1,
    };
    StageInput::new(vec![attribute], vec![layout], 0)
}

/// The render pipeline of `entry` that reads attribute 0 as `format` from buffer 1, handed to
/// `then`.
fn render_pipeline<R>(
    entry: &str,
    format: VertexFormat,
    then: impl FnOnce(&RenderPipelineSpec<'_>) -> R,
) -> R {
    let vertex = StageFunction::named(entry);
    let step = match entry {
        entry if entry.starts_with("ac_point_") => VertexStepFunction::PerPatchControlPoint,
        entry if entry.starts_with("ac_patch_") => VertexStepFunction::PerPatch,
        _ => VertexStepFunction::PerVertex,
    };
    let attributes = [VertexAttribute::new(0, format, 0, 1)];
    let layouts = [VertexBufferLayout {
        index: 1,
        stride: VertexStride::Bytes(STRIDE),
        step,
        rate: 1,
    }];
    let layout = VertexLayout::new(&attributes, &layouts);
    then(&match step {
        VertexStepFunction::PerVertex => RenderPipelineSpec::converting(vertex, layout),
        _ => RenderPipelineSpec::tessellating(vertex, layout, TessellationState::new()),
    })
}

/// The signed integer formats and the unsigned ones, four of a width, narrow to wide.
const SIGNED: [VertexFormat; 12] = [
    VertexFormat::Char,
    VertexFormat::Char2,
    VertexFormat::Char3,
    VertexFormat::Char4,
    VertexFormat::Short,
    VertexFormat::Short2,
    VertexFormat::Short3,
    VertexFormat::Short4,
    VertexFormat::Int,
    VertexFormat::Int2,
    VertexFormat::Int3,
    VertexFormat::Int4,
];
const UNSIGNED: [VertexFormat; 12] = [
    VertexFormat::UChar,
    VertexFormat::UChar2,
    VertexFormat::UChar3,
    VertexFormat::UChar4,
    VertexFormat::UShort,
    VertexFormat::UShort2,
    VertexFormat::UShort3,
    VertexFormat::UShort4,
    VertexFormat::UInt,
    VertexFormat::UInt2,
    VertexFormat::UInt3,
    VertexFormat::UInt4,
];

/// How the format of raw value `format` meets the type `entry` declares its attribute as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Meeting {
    /// An integer format of the other sign than an integer attribute's.
    OtherSign,
    /// A cast [`AttributeCasts`] draws of a vertex function: a 32-bit integer format into a float,
    /// an integer one into a narrower integer.
    Cast,
    /// Any other pair.
    Plain,
}

fn meeting(entry: &str, format: u32) -> Meeting {
    let of = |formats: &[VertexFormat; 12]| {
        (formats.iter().position(|f| f.as_raw() == format)).map(|at| 8u32 << (at / 4))
    };
    let (signed, bits) = match (of(&SIGNED), of(&UNSIGNED)) {
        (Some(bits), _) => (true, bits),
        (_, Some(bits)) => (false, bits),
        _ => return Meeting::Plain,
    };
    let (declared, holds) = match entry.rsplit('_').next() {
        Some("int4") => (true, 32),
        Some("short4") => (true, 16),
        Some("char4") => (true, 8),
        Some("uint4") => (false, 32),
        Some("ushort4") => (false, 16),
        Some("uchar4") => (false, 8),
        _ if bits == 32 => return Meeting::Cast,
        _ => return Meeting::Plain,
    };
    match (signed == declared, bits > holds) {
        (false, _) => Meeting::OtherSign,
        (true, true) => Meeting::Cast,
        (true, false) => Meeting::Plain,
    }
}

/// A case of the family.
pub struct AttributeClasses {
    name: &'static str,
    fixture: &'static str,
    reader: Reader,
}

/// The cases of the functions whose attribute is a `bool` or a `bool4`.
const BOOLS: [BoolAttributes; 2] = [
    BoolAttributes {
        name: "attribute-classes-of-bools",
        fixture: "forms/bool_attributes",
        entries: &[
            "ac_vertex_bool",
            "ac_vertex_bool4",
            "ac_kernel_bool",
            "ac_kernel_bool4",
        ],
    },
    BoolAttributes {
        name: "patch-attribute-classes-of-bools",
        fixture: "forms/bool_patch_attributes",
        entries: &[
            "ac_point_bool",
            "ac_point_bool4",
            "ac_patch_bool",
            "ac_patch_bool4",
        ],
    },
];

/// The fixture's library for macOS 26, and the one for macOS 11.
const NOW: &str = "forms/attribute_classes";
const MACOS_11: &str = "forms/attribute_classes_macos11";

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    let mut cases: Vec<Box<dyn Case>> = Vec::new();
    for case in classes() {
        cases.push(Box::new(case));
    }
    for case in BOOLS {
        cases.push(Box::new(case));
    }
    for (name, fixture) in [
        ("vertex-attribute-casts", NOW),
        ("vertex-attribute-casts-of-macos-11", MACOS_11),
    ] {
        cases.push(Box::new(AttributeCasts { name, fixture }));
    }
    cases
}

/// The cases that make states and draw nothing.
fn classes() -> [AttributeClasses; 6] {
    [
        ("vertex-attribute-classes", NOW, Reader::Vertex),
        ("stage-input-attribute-classes", NOW, Reader::Kernel),
        ("patch-attribute-classes", NOW, Reader::Patch),
        (
            "vertex-attribute-classes-of-macos-11",
            MACOS_11,
            Reader::Vertex,
        ),
        (
            "stage-input-attribute-classes-of-macos-11",
            MACOS_11,
            Reader::Kernel,
        ),
        (
            "patch-attribute-classes-of-macos-11",
            MACOS_11,
            Reader::Patch,
        ),
    ]
    .map(|(name, fixture, reader)| AttributeClasses {
        name,
        fixture,
        reader,
    })
}

impl AttributeClasses {
    /// The pairs the case asks of `entry`: each format by its raw value and its name.
    fn pairs(&self, entry: &str) -> Vec<(u32, &'static str)> {
        let asked = |format| match meeting(entry, format) {
            Meeting::OtherSign => false,
            Meeting::Cast => self.reader != Reader::Vertex,
            Meeting::Plain => true,
        };
        let formats = self.reader.formats().into_iter();
        formats.filter(|&(format, _)| asked(format)).collect()
    }

    /// The fixture, by the reader's first entry point: one library holds them all.
    fn fixture(&self) -> Fixture {
        Fixture {
            name: self.fixture,
            entry: self.reader.entries()[0],
        }
    }
}

/// Whether `side` makes a state of `entry` that reads its attribute as the format of raw value
/// `format`.
fn state_made(
    side: &mut dyn Side,
    reader: Reader,
    library: Handle,
    entry: &str,
    format: u32,
) -> bool {
    match reader {
        Reader::Kernel => AttributeFormat::try_from(format).is_ok_and(|format| {
            side.compute_pipeline_with_stage_input(library, entry, &stage_input(format))
                .is_ok()
        }),
        Reader::Vertex | Reader::Patch => VertexFormat::try_from(format).is_ok_and(|format| {
            render_pipeline(entry, format, |spec| {
                side.render_pipeline(library, spec).is_ok()
            })
        }),
    }
}

impl Case for AttributeClasses {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        self.fixture().shaders(self.reader.entries())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture().inputs()?;
        for entry in self.reader.entries() {
            let mut words = Vec::new();
            for (format, name) in self.pairs(entry) {
                words.extend(name.bytes());
                match (self.reader, VertexFormat::try_from(format)) {
                    (Reader::Kernel, _) | (_, Err(_)) => words.extend(format.to_le_bytes()),
                    (_, Ok(format)) => {
                        words.extend(render_pipeline(entry, format, |spec| spec.words()));
                    }
                }
            }
            inputs.push(Input::bytes(format!("states:{entry}"), &words));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture().library(side, sites, "library")?;
        for entry in self.reader.entries() {
            for (format, name) in self.pairs(entry) {
                let made = state_made(side, self.reader, library, entry, format);
                let made = Observed::value(Value::Bool(made));
                sites.push(Node::leaf(format!("{entry}/{name}/pipeline-made"), made));
            }
        }
        Ok(())
    }
}

/// A case of every format beside an attribute of [`BOOLS`].
struct BoolAttributes {
    name: &'static str,
    fixture: &'static str,
    entries: &'static [&'static str],
}

impl BoolAttributes {
    fn fixture(&self) -> Fixture {
        Fixture {
            name: self.fixture,
            entry: self.entries[0],
        }
    }

    fn reader(entry: &str) -> Reader {
        match entry {
            entry if entry.starts_with("ac_kernel_") => Reader::Kernel,
            entry if entry.starts_with("ac_vertex_") => Reader::Vertex,
            _ => Reader::Patch,
        }
    }
}

impl Case for BoolAttributes {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        self.fixture().shaders(self.entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture().inputs()?;
        for entry in self.entries {
            let formats = Self::reader(entry).formats();
            let names: Vec<u8> = formats.iter().flat_map(|(_, name)| name.bytes()).collect();
            inputs.push(Input::bytes(format!("states:{entry}"), &names));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture().library(side, sites, "library")?;
        for entry in self.entries {
            let reader = Self::reader(entry);
            for (format, name) in reader.formats() {
                let made = state_made(side, reader, library, entry, format);
                let made = Observed::value(Value::Bool(made));
                sites.push(Node::leaf(format!("{entry}/{name}/pipeline-made"), made));
            }
        }
        Ok(())
    }
}

/// Vertices a draw of a pair fetches.
const ROWS: u32 = 8;

/// The words component `c` of row `r` holds, `WORDS[(r + 3 c) % 8]`: small values, one `half` holds
/// and one it does not, one past `float`'s 24 bits, and the ends of the signed range.
const WORDS: [u32; 8] = [
    0,
    1,
    2049,
    65504,
    0x7fff_ffff,
    0x8000_0000,
    16_777_217,
    0xffff_fffe,
];

/// Bytes of the answer buffer a pair has: eight of the widest type.
const ANSWER_BYTES: u32 = ROWS * STRIDE;

/// The element of the type `entry` declares its attribute as, with the bytes of four.
fn declared(entry: &str) -> (Element, u32) {
    match entry.rsplit('_').next() {
        Some("float4") => (Element::F32, 16),
        Some("half4") => (Element::F16, 8),
        Some("short4" | "ushort4") => (Element::U16, 8),
        Some("char4" | "uchar4") => (Element::U8, 4),
        _ => (Element::U32, 16),
    }
}

/// The pairs drawn, each entry point with a format.
fn casts() -> Vec<(&'static str, VertexFormat)> {
    let mut out = Vec::new();
    for &entry in Reader::Vertex.entries() {
        for format in SIGNED.into_iter().chain(UNSIGNED) {
            if meeting(entry, format.as_raw()) == Meeting::Cast {
                out.push((entry, format));
            }
        }
    }
    out
}

/// The site of one pair drawn.
fn row_name(entry: &str, format: VertexFormat) -> String {
    format!("{entry}/{}/rows", format.name())
}

/// The records buffer 1 holds.
fn records() -> Vec<u8> {
    let word = |row: usize, component: usize| WORDS[(row + 3 * component) % 8];
    (0..ROWS as usize)
        .flat_map(|row| (0..4).flat_map(move |component| word(row, component).to_le_bytes()))
        .collect()
}

/// A case that draws the pairs.
pub struct AttributeCasts {
    name: &'static str,
    fixture: &'static str,
}

impl AttributeCasts {
    fn fixture(&self) -> Fixture {
        Fixture {
            name: self.fixture,
            entry: "ac_vertex_float4",
        }
    }
}

impl Case for AttributeCasts {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        self.fixture().shaders(Reader::Vertex.entries())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture().inputs()?;
        inputs.push(Input::bytes("records", &records()));
        let mut pipelines = Vec::new();
        for (entry, format) in casts() {
            pipelines.extend(entry.bytes().chain(format.name().bytes()));
            pipelines.extend(render_pipeline(entry, format, |spec| spec.words()));
        }
        inputs.push(Input::bytes("pipelines", &pipelines));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture().library(side, sites, "library")?;
        let mut drawn = Vec::new();
        for (entry, format) in casts() {
            match render_pipeline(entry, format, |spec| side.render_pipeline(library, spec)) {
                Ok(state) => drawn.push((entry, format, state)),
                // No state: the pair's whole answer.
                Err(_) => sites.push(Node::leaf(
                    row_name(entry, format),
                    Observed::value(Value::Bool(false)),
                )),
            }
        }
        // A Mac that makes none of them runs nothing.
        if drawn.is_empty() {
            return Ok(());
        }
        let records = made(sites, "buffer/records", side.buffer(&records()))?;
        let size = drawn.len() * ANSWER_BYTES as usize;
        let out = made(sites, "buffer/answers", side.zeroed_buffer(size))?;
        let mut work = Vec::with_capacity(drawn.len());
        for (at, &(_, _, state)) in drawn.iter().enumerate() {
            let steps = vec![
                RenderStep::Pipeline(state),
                RenderStep::VertexBuffer {
                    buffer: out,
                    offset: at as u64 * u64::from(ANSWER_BYTES),
                    index: 0,
                },
                RenderStep::VertexBuffer {
                    buffer: records,
                    offset: 0,
                    index: 1,
                },
                RenderStep::Draw {
                    primitive: PrimitiveType::Point,
                    first: 0,
                    count: ROWS,
                    instances: 1,
                },
            ];
            work.push(RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps)));
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let bytes = call(sites, "read-back", side.read_buffer(out, 0, size), |_| {
            Value::Absent
        })?;
        for (at, &(entry, format, _)) in drawn.iter().enumerate() {
            let (element, width) = declared(entry);
            let first = at * ANSWER_BYTES as usize;
            let answer = bytes[first..first + (ROWS * width) as usize].to_vec();
            let layout = ByteLayout::rows(ROWS, element, 4, width, Gaps::Compared);
            let rows = Node::leaf(row_name(entry, format), Observed::bytes(answer, layout));
            sites.push(drawn_or_refused(rows, outcome.refusal(at)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pair of a vertex function is asked once: its state alone, drawn, or left out as of the
    /// other sign.
    #[test]
    fn a_vertex_function_s_pairs_are_asked_once() {
        let case = &classes()[0];
        assert_eq!(case.reader, Reader::Vertex);
        let casts = casts();
        // Eight formats into each float, and the wider ones of its sign into each narrow integer.
        assert_eq!(casts.len(), 2 * 8 + 2 * 4 + 2 * 8);
        for &entry in Reader::Vertex.entries() {
            for (format, name) in Reader::Vertex.formats() {
                let state = case.pairs(entry).contains(&(format, name));
                let drawn = casts
                    .iter()
                    .any(|&(e, f)| (e, f.as_raw()) == (entry, format));
                let other = meeting(entry, format) == Meeting::OtherSign;
                let asked = [state, drawn, other].into_iter().filter(|&x| x).count();
                assert_eq!(asked, 1, "{entry}, {name}");
            }
        }
    }

    /// Metal's recordings, of a library built for macOS 26 and of one for macOS 11: a state for a
    /// `float4` and a `half4` of every format but a 32-bit integer one, whoever reads it, and for an
    /// integer of the integer formats of its sign alone.
    #[test]
    fn metal_makes_a_state_by_the_class_alone() {
        for case in classes() {
            let metal = crate::recording::only_outcome(case.name);
            for &entry in case.reader.entries() {
                let float = entry.ends_with("_float4") || entry.ends_with("_half4");
                for (format, name) in case.pairs(entry) {
                    let integer = SIGNED.into_iter().chain(UNSIGNED);
                    let at = integer.map(|f| f.as_raw()).position(|f| f == format);
                    let want = match at {
                        Some(at) => !float || at % 12 < 8,
                        None => float,
                    };
                    let site = format!("{entry}/{name}/pipeline-made");
                    let node = metal.root.child(&site).expect("a recorded pair");
                    assert_eq!(
                        node.observed.value,
                        Value::Bool(want),
                        "{}, {site}",
                        case.name
                    );
                }
            }
        }
    }

    /// Metal reads an integer cast to a narrower one as its low bits, with the components the format
    /// does not hold as 0, 0 and 1; and makes no state of a 32-bit integer read as a float.
    #[test]
    fn metal_keeps_the_low_bits_of_an_integer_cast_to_a_narrower_one() {
        let fetched = records();
        let (fetched, _) = fetched.as_chunks::<{ STRIDE as usize }>();
        for case in [
            "vertex-attribute-casts",
            "vertex-attribute-casts-of-macos-11",
        ] {
            let metal = crate::recording::only_outcome(case);
            for (entry, format) in casts() {
                let site = row_name(entry, format);
                let node = metal.root.child(&site).expect("a recorded pair");
                let (element, width) = declared(entry);
                if matches!(element, Element::F32 | Element::F16) {
                    assert_eq!(node.observed.value, Value::Bool(false), "{case}, {site}");
                    continue;
                }
                let of = |formats: [VertexFormat; 12]| formats.iter().position(|&f| f == format);
                let at = of(SIGNED).or(of(UNSIGNED)).expect("an integer format");
                let (bytes, count) = (1usize << (at / 4), at % 4 + 1);
                let lane = width as usize / 4;
                let mut want = Vec::new();
                for record in fetched {
                    for component in 0..4 {
                        let mut value = [u8::from(component == 3), 0, 0, 0];
                        if component < count {
                            value[..bytes].copy_from_slice(&record[component * bytes..][..bytes]);
                        }
                        want.extend_from_slice(&value[..lane]);
                    }
                }
                assert_eq!(node.observed.value, Value::Bytes(want), "{case}, {site}");
            }
        }
    }
}

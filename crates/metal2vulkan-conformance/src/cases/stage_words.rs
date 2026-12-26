//! What a render pipeline's functions leave in memory and in their target, for shapes the
//! translator once refused or answered wrongly: the effects a fragment makes after its discard,
//! declarations a function constant takes away, and thread objects several stores write.
//!
//! | case | fixture | what it asks |
//! |---|---|---|
//! | `fragment-effects-after-a-discard` | `fragment_discarded_effects` | which stores, atomics and texture writes of a fragment stand once it discarded, where a quad holds kept and discarded pixels side by side |
//! | `render-pipelines-under-a-function-constant` | `specialized_stages` | a vertex attribute, a color input, a raster order group and `bool` varyings, with function constant 0 false and true: which pipelines Metal makes, and what they draw |
//! | `fragment-thread-memory` | `fragment_thread_memory` | what is left in the thread objects of a function compiled without optimization: twelve of 32 KiB with their first and last word written on either side of a branch, and a struct chosen from a buffer member by member, with a loop over what was chosen |
//! | `fragment-thread-fields-written-again` | `fragment_field_writes` | what the fields of a struct in thread memory hold, compiled without optimization, once each is written several times: in one block, in the arms of a branch and of a switch, by the turns of a loop, whole and by member, at an index the pixel gives, and by a function called twice |
//!
//! A row is one fragment function and what it is drawn with: one pass over a 16 by 8 `RGBA32Uint`
//! target cleared to `CLEAR`, one draw of a fullscreen triangle or two, and then the target, each
//! buffer the function writes and the texture it writes, whole. Every value is an unsigned integer,
//! so every byte compares exactly. A buffer or texture the function writes holds `FILL` in every
//! byte before the pass, so a word a discarded fragment left alone is compared like any other.
//!
//! Metal refuses three of the rows' pipelines: the vertex function that reads attribute 1 behind a
//! vertex descriptor without it, and the fragment function that declares a color input the pipeline
//! has no attachment for, whether or not it reads the input. Such a row (`Row::refused`) holds
//! whether its pipeline was refused, and draws nothing.
//!
//! Nothing here can fault a GPU: one or two triangles a row into one small target, every index a
//! pixel's own, and every loop bounded at 7 steps by the source.

use crate::allowance::Allowance;
use crate::case::{
    call, made, pipeline_or_refused, Abort, Case, Handle, Input, MetalSource, Side, TextureRole,
    TextureSpec,
};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::function_facts::ConstantValue;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, TargetSpec, VertexAttribute, VertexBufferLayout, VertexLayout,
};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::{PixelFormat, VertexFormat};

/// The name of the case that draws `specialized_stages`.
const UNDER_A_CONSTANT: &str = "render-pipelines-under-a-function-constant";

/// The target's extent, and the written texture's.
const SIZE: [u32; 2] = [16, 8];

/// Both textures' format: four 32-bit unsigned words a texel.
const FORMAT: PixelFormat = PixelFormat::RGBA32Uint;

/// Bytes of one row of either texture.
const ROW_PITCH: u32 = SIZE[0] * 16;

/// Bytes of one whole texture.
const TEXTURE_BYTES: usize = (SIZE[1] * ROW_PITCH) as usize;

/// Every channel of the target's clear value.
const CLEAR: u32 = 7;

/// The byte everything a fragment function writes holds before the pass.
const FILL: u8 = 0xab;

/// The pixels of a row's target.
const PIXELS: usize = (SIZE[0] * SIZE[1]) as usize;

/// The one color attachment every pipeline writes.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(FORMAT))];

/// The vertex buffer a row's vertex descriptor reads.
const VERTICES: u32 = 1;

/// The attributes of `sps_attribute_vertex`: a position and a color.
const ATTRIBUTES: [VertexAttribute; 2] = [
    VertexAttribute::new(0, VertexFormat::Float4, 0, VERTICES),
    VertexAttribute::new(1, VertexFormat::UInt4, 16, VERTICES),
];

const LAYOUTS: [VertexBufferLayout; 1] = [VertexBufferLayout::per_vertex(VERTICES, 32)];

/// One fragment buffer: its bytes, and where the row compares it, its elements a row of the site.
struct Buffer {
    bytes: Vec<u8>,
    written: Option<u32>,
}

/// One pipeline, drawn.
struct Row {
    name: &'static str,
    vertex: &'static str,
    fragment: &'static str,
    /// Function constant 0, for both functions; `None` in a fixture that has none.
    on: Option<bool>,
    /// How many of [`ATTRIBUTES`] the vertex descriptor names; `None` for no vertex descriptor.
    attributes: Option<usize>,
    /// `setVertexBytes:length:atIndex:` 0.
    vertex_bytes: Option<u32>,
    /// The fragment buffers from 0 up.
    buffers: Vec<Buffer>,
    /// Whether the function writes texture 0.
    texture: bool,
    draws: usize,
    /// Whether Metal refuses the row's pipeline, so that the answer is the refusal alone.
    refused: bool,
}

impl Row {
    fn new(vertex: &'static str, fragment: &'static str, buffers: Vec<Buffer>) -> Self {
        Self {
            name: fragment,
            vertex,
            fragment,
            on: None,
            attributes: None,
            vertex_bytes: None,
            buffers,
            texture: false,
            draws: 1,
            refused: false,
        }
    }

    /// The row's function constants, as its functions are made with them.
    fn constants(&self) -> Option<Vec<ConstantValue>> {
        self.on.map(|on| vec![ConstantValue::bool_at(0, on)])
    }

    fn pipeline_spec<'a>(&self, constants: Option<&'a [ConstantValue]>) -> RenderPipelineSpec<'a> {
        let stage = |entry| {
            let stage = StageFunction::named(entry);
            constants.map_or(stage, |constants| stage.specialized(constants))
        };
        let mut spec =
            RenderPipelineSpec::of(stage(self.vertex), Some(stage(self.fragment)), &COLORS);
        spec.vertex_layout = self
            .attributes
            .map(|count| VertexLayout::new(&ATTRIBUTES[..count], &LAYOUTS));
        spec
    }
}

/// One case: a fixture and the rows drawn from it.
pub struct StageWords {
    name: &'static str,
    fixture: &'static str,
    rows: fn() -> Vec<Row>,
}

fn words(values: impl IntoIterator<Item = u32>) -> Vec<u8> {
    values.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// A buffer the function reads.
fn read(values: impl IntoIterator<Item = u32>) -> Buffer {
    Buffer {
        bytes: words(values),
        written: None,
    }
}

/// A buffer of `a_pixel` words for each pixel, which the function writes.
fn written(a_pixel: u32) -> Buffer {
    Buffer {
        bytes: vec![FILL; PIXELS * 4 * a_pixel as usize],
        written: Some(SIZE[0] * a_pixel),
    }
}

/// Which pixels of a 4 by 4 tile are kept: quads that keep one pixel, three, two and all four.
const KEEP: [u32; 16] = [1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1];

fn effect_rows() -> Vec<Row> {
    let row = |fragment, more: Vec<Buffer>| {
        let buffers = std::iter::once(read(KEEP)).chain(more).collect();
        Row::new("fde_vertex", fragment, buffers)
    };
    vec![
        row("fde_store", vec![written(1)]),
        row("fde_before", vec![written(2)]),
        // The sums start at 0, so each word is the sum over the pixels kept.
        row(
            "fde_atomic",
            vec![Buffer {
                bytes: vec![0; 32 * 4],
                written: Some(16),
            }],
        ),
        row("fde_loop", vec![written(4), read([3])]),
        row("fde_copy", vec![written(8), read((0..32).map(|i| i + 50))]),
        Row {
            texture: true,
            ..row("fde_texture", Vec::new())
        },
        row("fde_nested", vec![written(1)]),
    ]
}

/// The bits of the three vertices' `lit` and `mask`, a hexadecimal digit a vertex.
const FLAGS: u32 = 0x3a5;

fn constant_rows() -> Vec<Row> {
    let attribute = |name, on, count| Row {
        name,
        on: Some(on),
        attributes: Some(count),
        ..Row::new("sps_attribute_vertex", "sps_attribute_fragment", Vec::new())
    };
    let source = || read((0..64).map(|i| i * 3 + 1));
    let fetch = |name, fragment, on, more: Vec<Buffer>| Row {
        name,
        on: Some(on),
        draws: 2,
        ..Row::new(
            "sps_vertex",
            fragment,
            std::iter::once(source()).chain(more).collect(),
        )
    };
    let unattached = |name, on| Row {
        refused: true,
        ..fetch(name, "sps_unattached_fetch", on, Vec::new())
    };
    vec![
        attribute("attribute-gated-off-unstated", false, 1),
        attribute("attribute-gated-off-stated", false, 2),
        Row {
            refused: true,
            ..attribute("attribute-read-unstated", true, 1)
        },
        attribute("attribute-read-stated", true, 2),
        Row {
            name: "bool-varyings",
            on: Some(false),
            vertex_bytes: Some(FLAGS),
            ..Row::new("sps_flag_vertex", "sps_flag_fragment", Vec::new())
        },
        fetch("color-input-dead", "sps_fetch", false, Vec::new()),
        fetch("color-input-read", "sps_fetch", true, Vec::new()),
        fetch(
            "ordered-color-input-dead",
            "sps_ordered_fetch",
            false,
            Vec::new(),
        ),
        fetch(
            "ordered-color-input-read",
            "sps_ordered_fetch",
            true,
            Vec::new(),
        ),
        fetch(
            "ordered-buffer-dead",
            "sps_ordered_buffer",
            false,
            vec![written(1)],
        ),
        fetch(
            "ordered-buffer-read",
            "sps_ordered_buffer",
            true,
            vec![written(1)],
        ),
        unattached("unattached-color-input-dead", false),
        unattached("unattached-color-input-read", true),
    ]
}

fn object_rows() -> Vec<Row> {
    // `FtmItem` is `a`, `b`, `c` and, at offset 16, `d`, of 32 bytes.
    let items = (0u32..5).flat_map(|k| {
        let float = |v: u32| (v as f32).to_bits();
        let d = [k + 1, 10 * k + 2, 20 * k + 3].map(float);
        [
            7 + 10 * k,
            float(100 + k),
            50 + k,
            60 + 3 * k,
            d[0],
            d[1],
            d[2],
            0,
        ]
    });
    vec![
        Row::new("ftm_vertex", "ftm_objects", vec![read([1000])]),
        Row::new("ftm_vertex", "ftm_choices", vec![read(items)]),
    ]
}

fn field_rows() -> Vec<Row> {
    // `FfwInput` is four weights and two colors.
    let input = [0.0f32, 0.25, 0.5, 0.75]
        .into_iter()
        .chain([1.0, 2.0, 3.0, 0.0])
        .chain([4.0, 6.0, 8.0, 0.0])
        .map(f32::to_bits);
    [
        "ffw_straight",
        "ffw_arms",
        "ffw_loop",
        "ffw_whole",
        "ffw_indexed",
        "ffw_called",
    ]
    .map(|fragment| Row::new("ffw_vertex", fragment, vec![read(input.clone())]))
    .into()
}

/// The three vertices of a fullscreen triangle, each a position and a color. Every vertex holds
/// the same color but for its last word, which a flat varying takes from the provoking vertex.
fn vertices() -> Vec<u8> {
    [[-1.0f32, -1.0], [3.0, -1.0], [-1.0, 3.0]]
        .iter()
        .zip(0u32..)
        .flat_map(|([x, y], vertex)| {
            let position = [*x, *y, 0.5, 1.0].map(f32::to_bits);
            words(position.into_iter().chain([10, 20, 30, 40 + vertex]))
        })
        .collect()
}

/// The layout of either texture: one row of the layout per row of texels.
fn texels() -> ByteLayout {
    ByteLayout::image(
        Aspect::Color,
        SIZE,
        Element::U32,
        SIZE[0] * 4,
        ROW_PITCH,
        Gaps::Compared,
    )
}

/// The cases of the family.
pub fn all() -> Vec<StageWords> {
    vec![
        StageWords {
            name: "fragment-effects-after-a-discard",
            fixture: "fragment_discarded_effects",
            rows: effect_rows,
        },
        StageWords {
            name: UNDER_A_CONSTANT,
            fixture: "specialized_stages",
            rows: constant_rows,
        },
        StageWords {
            name: "fragment-thread-memory",
            fixture: "fragment_thread_memory",
            rows: object_rows,
        },
        StageWords {
            name: "fragment-thread-fields-written-again",
            fixture: "fragment_field_writes",
            rows: field_rows,
        },
    ]
}

impl StageWords {
    fn fixture(&self, entry: &'static str) -> Fixture {
        Fixture {
            name: self.fixture,
            entry,
        }
    }
}

impl Case for StageWords {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notice set alone, which loosens no value: a device may order a color input's read
        // between draws alone, and each draw is one fullscreen triangle, which overlaps itself
        // nowhere.
        let kind = Degradation::UnorderedFetchWithinDraw;
        match self.name {
            UNDER_A_CONSTANT => vec![crate::replay::notice_allowance(kind.code())],
            _ => Vec::new(),
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let rows = (self.rows)();
        let mut entries: Vec<&str> = Vec::new();
        for entry in rows.iter().flat_map(|row| [row.vertex, row.fragment]) {
            if !entries.contains(&entry) {
                entries.push(entry);
            }
        }
        self.fixture(rows[0].vertex).shaders(&entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let rows = (self.rows)();
        let mut inputs = self.fixture(rows[0].vertex).inputs()?;
        inputs.extend([
            Input::bytes("target", &TargetSpec::read(FORMAT, SIZE).words()),
            Input::bytes("clear", &CLEAR.to_le_bytes()),
            Input::bytes("vertices", &vertices()),
        ]);
        for row in &rows {
            let constants = row.constants();
            let at = |of: &str| format!("{}/{of}", row.name);
            inputs.push(Input::bytes(
                at("pipeline"),
                &row.pipeline_spec(constants.as_deref()).words(),
            ));
            for (index, buffer) in row.buffers.iter().enumerate() {
                inputs.push(Input::bytes(at(&format!("buffer:{index}")), &buffer.bytes));
            }
            inputs.push(Input::bytes(
                at("draws"),
                &words([row.vertex_bytes.unwrap_or(0), row.draws as u32]),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let rows = (self.rows)();
        let library = self
            .fixture(rows[0].vertex)
            .library(side, sites, "library")?;
        let target = made(
            sites,
            "target",
            side.target(&TargetSpec::read(FORMAT, SIZE)),
        )?;
        let vertices = made(sites, "vertices", side.buffer(&vertices()))?;
        for row in &rows {
            let at = |site: &str| format!("{}/{site}", row.name);
            let constants = row.constants();
            let pipeline = side.render_pipeline(library, &row.pipeline_spec(constants.as_deref()));
            if row.refused {
                sites.value(at("pipeline-refused"), Value::Bool(pipeline.is_err()));
                continue;
            }
            let pipeline = match pipeline_or_refused(sites, &at("pipeline"), pipeline) {
                Ok(pipeline) => pipeline,
                Err(failure) => {
                    sites.push(Node::leaf(row.name, Observed::value(failure.recorded())));
                    continue;
                }
            };
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            if row.attributes.is_some() {
                steps.push(RenderStep::vertex_buffer(vertices, VERTICES));
            }
            if let Some(word) = row.vertex_bytes {
                steps.push(RenderStep::VertexBytes {
                    bytes: words([word]),
                    index: 0,
                });
            }
            let mut buffers: Vec<Handle> = Vec::new();
            for (index, buffer) in row.buffers.iter().enumerate() {
                let handle = made(
                    sites,
                    &at(&format!("buffer/{index}")),
                    side.buffer(&buffer.bytes),
                )?;
                steps.push(RenderStep::FragmentBuffer {
                    buffer: handle,
                    offset: 0,
                    index: index as u32,
                });
                buffers.push(handle);
            }
            let mut texture = None;
            if row.texture {
                let spec = TextureSpec::new(FORMAT, SIZE, ROW_PITCH, TextureRole::Write);
                let handle = made(
                    sites,
                    &at("texture"),
                    side.texture_2d_in_role(&spec, &[FILL; TEXTURE_BYTES]),
                )?;
                steps.push(RenderStep::FragmentTexture {
                    texture: handle,
                    index: 0,
                });
                texture = Some(handle);
            }
            steps.extend(std::iter::repeat_n(RenderStep::triangle(), row.draws));
            let read_back = made(
                sites,
                &at("buffer/target"),
                side.zeroed_buffer(TEXTURE_BYTES),
            )?;
            let work = [
                RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::cleared(target, [f64::from(CLEAR); 4])])
                        .drawing(steps),
                ),
                RenderWork::ReadTexture {
                    texture: target,
                    into: read_back,
                    offset: 0,
                    row_pitch: ROW_PITCH,
                    size: SIZE,
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                },
            ];
            let outcome = call(sites, &at("render"), side.render(&work), |outcome| {
                outcome.status.clone()
            })?;
            if let Some(failure) = outcome.refusal(0).or_else(|| outcome.refusal(1)) {
                sites.push(Node::leaf(row.name, Observed::value(failure.recorded())));
                continue;
            }
            let mut answer = Vec::new();
            let drawn = call(
                sites,
                &at("read-back/target"),
                side.read_buffer(read_back, 0, TEXTURE_BYTES),
                |_| Value::Absent,
            )?;
            answer.push(Node::leaf("target", Observed::bytes(drawn, texels())));
            for (index, buffer) in row.buffers.iter().enumerate() {
                let Some(a_row) = buffer.written else {
                    continue;
                };
                let bytes = call(
                    sites,
                    &at(&format!("read-back/buffer/{index}")),
                    side.read_buffer(buffers[index], 0, buffer.bytes.len()),
                    |_| Value::Absent,
                )?;
                let layout = ByteLayout::rows(
                    bytes.len() as u32 / (4 * a_row),
                    Element::U32,
                    a_row,
                    4 * a_row,
                    Gaps::Compared,
                );
                answer.push(Node::leaf(
                    format!("buffer-{index}"),
                    Observed::bytes(bytes, layout),
                ));
            }
            if let Some(texture) = texture {
                let bytes = call(
                    sites,
                    &at("read-back/texture"),
                    side.read_texture(texture, SIZE, ROW_PITCH),
                    |_| Value::Absent,
                )?;
                answer.push(Node::leaf("texture", Observed::bytes(bytes, texels())));
            }
            sites.push(Node::branch(row.name, answer));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Each row has a site of its own, and each buffer it compares is whole rows of words.
    #[test]
    fn each_row_has_its_own_site_and_whole_rows() {
        for case in all() {
            let mut names = BTreeSet::new();
            for row in (case.rows)() {
                assert!(names.insert(row.name), "{}: twice", row.name);
                for buffer in &row.buffers {
                    if let Some(a_row) = buffer.written {
                        assert_eq!(buffer.bytes.len() % (4 * a_row as usize), 0, "{}", row.name);
                    }
                }
            }
        }
    }

    /// A tile holds a quad with one pixel kept and one with every pixel kept, so a discarded pixel
    /// runs beside kept ones, and alone.
    #[test]
    fn the_quads_of_a_tile_keep_different_pixels() {
        let kept: BTreeSet<u32> = [[0, 0], [2, 0], [0, 2], [2, 2]]
            .iter()
            .map(|[x, y]| [0, 1, 4, 5].iter().map(|at| KEEP[y * 4 + x + at]).sum())
            .collect();
        assert_eq!(kept, BTreeSet::from([1, 2, 3, 4]));
    }
}

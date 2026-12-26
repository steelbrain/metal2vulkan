//! The render passes of `option-pairs-render.tsv`.
//!
//! A row draws twice into a target, a tag of 0 and a tag of 1 (`fragments` says what a fragment
//! writes), after something wrote the target and before something reads it.

use super::{
    bytes_of, copied_out, cut, reading, target, uint_at, upload, Class, Copied, Flow, Row, Table,
    Target, Wanted, FIXTURE, PITCH, SIDE, SIZE,
};
use crate::case::{Abort, ArgumentSlot, Handle};
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::indirect_commands::{EncodedCommand, IcbDescriptor, RenderCommandStep};
use crate::render::{
    AttachmentPlace, Blend, BlendColorChannels, BlitStep, BufferRows, ColorState, Dispatch,
    MeshPipelineSpec, PassColor, PassDepth, PassStencil, Plane, ReadAt, RenderPass,
    RenderPipelineSpec, RenderStep, RenderWork, ScissorBox, StageFunction, StepResource,
    TargetShape, TargetSpec, TessellationState, TexelPlace, VertexAttribute, VertexBufferLayout,
    VertexLayout, VertexStride, ViewportRect,
};
use crate::scene::{Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::{LoadAction, StoreAction, VisibilityResultMode};
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, CompareFunction, CullMode, DepthClipMode,
    IndexType, IndirectCommandType, PixelFormat, PrimitiveTopologyClass, PrimitiveType,
    ResourceUsage, StencilOperation, VertexFormat, VertexStepFunction,
};
use std::sync::LazyLock;

pub(super) static TABLE: LazyLock<Table> =
    LazyLock::new(|| Table::read(include_str!("../../../option-pairs-render.tsv")));

/// What the rows of a format announce: points and patches are among the ways to draw, and a fetch and
/// a fragment function's writes among what the draws do.
const NOTES: [Degradation; 6] = [
    Degradation::DeviceFragmentRuns,
    Degradation::DevicePointSize,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationTriangleOrder,
    Degradation::TessellationWinding,
    Degradation::UnorderedFetchWithinDraw,
];

/// [`NOTES`] and that of a format of a shared exponent.
const SHARED_NOTES: [Degradation; 7] = [
    Degradation::DeviceFragmentRuns,
    Degradation::DevicePointSize,
    Degradation::SharedExponentKept,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationTriangleOrder,
    Degradation::TessellationWinding,
    Degradation::UnorderedFetchWithinDraw,
];

/// [`NOTES`] and those of an extended range format.
const EXTENDED_NOTES: [Degradation; 9] = [
    Degradation::DeviceFragmentRuns,
    Degradation::DevicePointSize,
    Degradation::ExtendedRangeBlend,
    Degradation::ExtendedRangeDocumentedPadding,
    Degradation::ExtendedRangeFetch,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationTriangleOrder,
    Degradation::TessellationWinding,
    Degradation::UnorderedFetchWithinDraw,
];

/// A case for each format, of the rows whose target is of it.
pub(super) fn all() -> Vec<Scene> {
    vec![
        Scene::new("option-pairs-render-rgba8", of_format::<0>).announcing(&NOTES),
        Scene::new("option-pairs-render-srgb8", of_format::<1>).announcing(&NOTES),
        Scene::new("option-pairs-render-rgb10", of_format::<2>).announcing(&NOTES),
        Scene::new("option-pairs-render-half", of_format::<3>).announcing(&NOTES),
        Scene::new("option-pairs-render-float32", of_format::<4>).announcing(&NOTES),
        Scene::new("option-pairs-render-uint32", of_format::<5>).announcing(NOTES.split_at(1).1),
        Scene::new("option-pairs-render-rgb9e5", of_format::<6>).announcing(&SHARED_NOTES),
        Scene::new("option-pairs-render-b5g6r5", of_format::<7>).announcing(&NOTES),
        Scene::new("option-pairs-render-xr10", of_format::<8>).announcing(&EXTENDED_NOTES),
    ]
}

fn of_format<const AT: usize>(b: &mut Bench<'_>) {
    for row in TABLE.rows_of("format", AT) {
        b.row(&row.name(), |b| drawn(b, &row));
    }
}

/// The words [`Class::pattern`] takes for what stands in a texture before a row's pass: in the
/// target, in its sibling, and in the samples.
const BEFORE: u32 = 101;
const SIBLING: u32 = 77;
const SAMPLED: u32 = 55;
/// The word a row's fragments take, and the one a pass behind it draws by.
const WORD: u32 = 11;
const BEHIND: u32 = 7;
const SAMPLES: u32 = 4;
/// `clearColor`.
pub(super) const CLEAR: [f64; 4] = [1.0, 0.0, 1.0, 0.0];
pub(super) const WHOLE: [f32; 4] = [0.0, 0.0, SIDE as f32, SIDE as f32];
/// The place of the target's size right of it.
const OUTSIDE: [f32; 4] = [SIDE as f32, 0.0, 2.0 * SIDE as f32, SIDE as f32];
/// Where a buffer of draws holds the second one, and where the five of an instanced draw start.
const DRAW: u64 = 256;
const INSTANCES: u64 = 512;
/// The first instance of an instanced or an indirect draw.
const FIRST_INSTANCE: u32 = 3;
/// Where the words a vertex function writes end and a fragment's start, and the words of both.
const WRITTEN: usize = 16 + 128;
const RESTART: u32 = u32::MAX;

/// The attachment of `texture` at `at`, as a pass's own texture or as what it resolves into.
pub(super) fn attachment_place(at: ReadAt, resolves: bool) -> AttachmentPlace {
    let mut place = AttachmentPlace::BASE;
    if resolves {
        place.resolve_level = at.level;
        place.resolve_slice = at.slice;
        place.resolve_depth_plane = at.depth_plane;
    } else {
        place.level = at.level;
        place.slice = at.slice;
        place.depth_plane = at.depth_plane;
    }
    place
}

/// The bytes of a `PairDraw` of the fixture.
fn draw_bytes(edges: [f32; 4], depth: f32, tag: u32, turned: bool) -> Vec<u8> {
    let mut words = edges.map(f32::to_bits).to_vec();
    words.extend([depth.to_bits(), tag, u32::from(turned), 0]);
    bytes_of(&words)
}

/// The entry of the fixture's fragment functions for `class`, among attachments as `others` says.
fn fragment_entry(class: &Class, others: &str, fetches: bool) -> String {
    let of = if class.whole() { "uint" } else { "float" };
    let beside = match others {
        "alone" => "",
        "hole" => "_hole",
        _ => "_two",
    };
    let fetch = if fetches { "_fetch" } else { "" };
    format!("pair_{of}{beside}{fetch}")
}

/// The constants of a row's functions.
fn constants(row: &Row<'_>) -> [ConstantValue; 8] {
    let source = match row.of("source") {
        "bytes" | "buffer" => 0,
        "arguments" => 1,
        _ => 2,
    };
    let corners = match row.of("primitive") {
        _ if row.is("draw", "patches") => 0,
        "triangles" => 0,
        "strip" => 1,
        "lines" => 2,
        _ => 3,
    };
    [
        uint_at(0, source),
        ConstantValue::bool_at(1, row.is("writes", "buffer")),
        ConstantValue::bool_at(2, row.is("writes", "texture")),
        ConstantValue::bool_at(3, row.is("reads", "sibling")),
        ConstantValue::bool_at(4, row.is("writes", "vertex")),
        ConstantValue::bool_at(5, row.is("place", "layers")),
        ConstantValue::bool_at(6, !row.is("vertices", "number")),
        uint_at(7, corners),
    ]
}

/// The constants of a plain draw of triangles by bytes, which stands before or behind a row's.
fn plain_constants() -> [ConstantValue; 8] {
    [
        uint_at(0, 0),
        ConstantValue::bool_at(1, false),
        ConstantValue::bool_at(2, false),
        ConstantValue::bool_at(3, false),
        ConstantValue::bool_at(4, false),
        ConstantValue::bool_at(5, false),
        ConstantValue::bool_at(6, false),
        uint_at(7, 0),
    ]
}

/// The pass that draws `edges` over a target of `class`, `color`, by `word`.
pub(super) fn plain_pass(
    b: &mut Bench<'_>,
    class: &Class,
    samples: u32,
    color: PassColor,
    (edges, word): ([f32; 4], u32),
) -> Result<RenderPass, Abort> {
    let constants = plain_constants();
    let entry = fragment_entry(class, "alone", false);
    let colors = [Some(ColorState::new(class.format))];
    let spec = RenderPipelineSpec::of(
        StageFunction::named("pair_vertex").specialized(&constants),
        Some(StageFunction::named(&entry).specialized(&constants)),
        &colors,
    );
    let pipeline = b.pipeline(FIXTURE, &spec.multisampled(samples))?;
    let draws = b.buffer(&draw_bytes(edges, 0.5, 0, false))?;
    Ok(RenderPass::clearing(vec![color]).drawing(vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::vertex_buffer(draws, 0),
        RenderStep::FragmentBytes {
            bytes: bytes_of(&[word]),
            index: 0,
        },
        crate::scene::draw(PrimitiveType::Triangle, 6),
    ]))
}

/// What the target holds before the row's pass, by `before`.
fn stands_before(
    b: &mut Bench<'_>,
    row: &Row<'_>,
    flow: &mut Flow,
    target: &Target,
) -> Result<(), Abort> {
    let class = &target.class;
    let pitch = SIDE * class.texel();
    for (part, at) in target.parts.iter().enumerate() {
        match (row.of("before"), target.over) {
            ("nothing", _) => {}
            ("host", Some(buffer)) => flow.put(RenderWork::ModifyBuffer {
                buffer,
                offset: 0,
                bytes: class.pattern(0, BEFORE, PITCH),
            }),
            ("host", None) => flow.put(RenderWork::ReplaceSlice {
                texture: target.texture,
                at: *at,
                size: SIZE,
                row_pitch: pitch,
                bytes: class.pattern(0, BEFORE, pitch),
            }),
            ("copy", _) => {
                let step = upload(b, class, BEFORE, (target.texture, *at))?;
                flow.blit(vec![step]);
            }
            ("kernel", _) => {
                let fill = filled_by_kernel(b, target, part, BEFORE)?;
                flow.dispatch(fill);
            }
            _ => {
                let mut place = target.place;
                place.slice += part as u32;
                let color = PassColor::cleared(target.attached, CLEAR);
                let color = color.placed(attachment_place(place, false));
                flow.pass(plain_pass(b, class, 1, color, (WHOLE, BEFORE))?);
            }
        }
    }
    Ok(())
}

/// The dispatch that reads part `part` of `target` into the words of `into`.
pub(super) fn read_by_kernel(
    b: &mut Bench<'_>,
    target: &Target,
    part: usize,
    into: Handle,
) -> Result<Dispatch, Abort> {
    let entry = if target.class.whole() {
        "pair_read_uint"
    } else {
        "pair_read"
    };
    Ok(Dispatch {
        pipeline: b.kernel_with(FIXTURE, entry, &reading(target.plane(part)))?,
        buffers: vec![(into, 0)],
        textures: vec![target.read[part]],
        grid: [SIDE, SIDE, 1],
        threads: [SIDE, SIDE, 1],
    })
}

/// The dispatch that writes the texels of `word` to part `part` of `target`.
pub(super) fn filled_by_kernel(
    b: &mut Bench<'_>,
    target: &Target,
    part: usize,
    word: u32,
) -> Result<Dispatch, Abort> {
    let entry = if target.class.whole() {
        "pair_fill_uint"
    } else {
        "pair_fill"
    };
    let word = b.words(&[word])?;
    Ok(Dispatch {
        pipeline: b.kernel_with(FIXTURE, entry, &reading(target.plane(part)))?,
        buffers: vec![(word, 0)],
        textures: vec![target.read[part]],
        grid: [SIDE, SIDE, 1],
        threads: [SIDE, SIDE, 1],
    })
}

/// What reads the target behind a row's work, by `after`, `size` texels of each part of it.
pub(super) fn stands_after(
    b: &mut Bench<'_>,
    after: &str,
    flow: &mut Flow,
    target: &Target,
    size: [u32; 2],
) -> Result<Vec<Copied>, Abort> {
    let class = &target.class;
    let own = (class.element, class.lanes);
    let mut shown = Vec::new();
    for (part, at) in target.parts.iter().enumerate() {
        let name = match target.parts.len() {
            1 => "target".to_owned(),
            _ => format!("target-{part}"),
        };
        let out = |b: &mut Bench<'_>, name| {
            copied_out(b, name, (target.texture, *at, Plane::Whole), size, own)
        };
        match after {
            "host" => {
                if target.managed {
                    flow.blit(vec![BlitStep::Synchronize(StepResource::Texture(
                        target.texture,
                    ))]);
                }
            }
            "copy" => {
                let (step, copied) = out(b, name)?;
                flow.blit(vec![step]);
                shown.push(copied);
            }
            "copied" => {
                let other = b.target(&TargetSpec::read(target.held, SIZE))?;
                flow.blit(vec![BlitStep::Across {
                    from: target.texture,
                    from_place: TexelPlace::first(*at),
                    size,
                    into: other,
                    into_place: TexelPlace::first(ReadAt::BASE),
                }]);
                let from = (other, ReadAt::BASE, Plane::Whole);
                let (step, copied) = copied_out(b, name, from, size, own)?;
                flow.blit(vec![step]);
                shown.push(copied);
            }
            "kernel" => {
                let into = b.zeroed((SIDE * SIDE * 4) as usize)?;
                let read = read_by_kernel(b, target, part, into)?;
                flow.dispatch(read);
                shown.push(Copied {
                    name,
                    buffer: into,
                    size: SIZE,
                    element: Element::U32,
                    lanes: 1,
                });
            }
            "sampled" => {
                let entry = if class.whole() {
                    "pair_sampled_uint"
                } else {
                    "pair_sampled"
                };
                let constants = reading(target.plane(part));
                let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
                let spec = RenderPipelineSpec::of(
                    StageFunction::named("pair_whole"),
                    Some(StageFunction::named(entry).specialized(&constants)),
                    &colors,
                );
                let pipeline = b.pipeline(FIXTURE, &spec)?;
                let answer = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
                let color = PassColor::cleared(answer, CLEAR);
                flow.pass(RenderPass::clearing(vec![color]).drawing(vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::FragmentTexture {
                        texture: target.read[part],
                        index: 0,
                    },
                    RenderStep::triangle(),
                ]));
                let from = (answer, ReadAt::BASE, Plane::Whole);
                let (step, copied) = copied_out(b, name, from, size, (Element::U32, 1))?;
                flow.blit(vec![step]);
                shown.push(copied);
            }
            _ => {
                let mut place = target.place;
                place.slice += part as u32;
                let color = PassColor::loaded(target.attached);
                let color = color.placed(attachment_place(place, false));
                let corner = [0.0, 0.0, 2.0, 2.0];
                flow.pass(plain_pass(b, class, 1, color, (corner, BEHIND))?);
                let (step, copied) = out(b, name)?;
                flow.blit(vec![step]);
                shown.push(copied);
            }
        }
    }
    Ok(shown)
}

/// Emit what the host reads of `size` texels of each part of `target`.
pub(super) fn shows_host(b: &mut Bench<'_>, target: &Target, size: [u32; 2]) -> Result<(), Abort> {
    let class = &target.class;
    for (part, at) in target.parts.iter().enumerate() {
        let name = match target.parts.len() {
            1 => "target".to_owned(),
            _ => format!("target-{part}"),
        };
        match target.over {
            Some(buffer) => {
                let bytes = b.read(buffer, (PITCH * SIDE) as usize)?;
                let bytes = cut(&bytes, PITCH, class.texel(), size);
                b.shows(
                    &name,
                    class.channels(bytes),
                    class.element,
                    size[0] * class.lanes,
                );
            }
            None => {
                let of = (target.texture, *at);
                let bytes = b.host_slice(of, size, size[0] * class.texel())?;
                b.shows(
                    &name,
                    class.channels(bytes),
                    class.element,
                    size[0] * class.lanes,
                );
            }
        }
    }
    Ok(())
}

/// Emit the first `size` texels of each of `shown`, of a row of `class`.
pub(super) fn shows_copied(
    b: &mut Bench<'_>,
    class: &Class,
    shown: Vec<Copied>,
    size: [u32; 2],
) -> Result<(), Abort> {
    for copied in shown {
        let texel = copied.lanes * copied.element.size();
        let pitch = copied.size[0] * texel;
        let bytes = b.read(copied.buffer, (pitch * copied.size[1]) as usize)?;
        let size = [0, 1].map(|axis| size[axis].min(copied.size[axis]));
        let bytes = cut(&bytes, pitch, texel, size);
        let bytes = match copied.element == class.element {
            true => class.channels(bytes),
            false => bytes,
        };
        b.shows(&copied.name, bytes, copied.element, size[0] * copied.lanes);
    }
    Ok(())
}

/// The state of the row's colour attachment.
fn color_state(row: &Row<'_>, class: &Class) -> ColorState {
    let state = ColorState::new(class.format);
    let factors = |source_rgb, destination_rgb, source_alpha, destination_alpha, operation| Blend {
        source_rgb,
        destination_rgb,
        rgb: operation,
        source_alpha,
        destination_alpha,
        alpha: operation,
    };
    use BlendFactor as F;
    match row.of("blend") {
        "none" => state,
        "over" => state.blended(factors(
            F::SourceAlpha,
            F::OneMinusSourceAlpha,
            F::SourceAlpha,
            F::OneMinusSourceAlpha,
            BlendOperation::Add,
        )),
        "constant" => state.blended(factors(
            F::BlendColor,
            F::OneMinusBlendColor,
            F::BlendAlpha,
            F::OneMinusBlendAlpha,
            BlendOperation::Add,
        )),
        "max" => state.blended(factors(F::One, F::One, F::One, F::One, BlendOperation::Max)),
        "masked" => state.masked(ColorWriteMask::RED | ColorWriteMask::BLUE),
        _ => state.masked(ColorWriteMask::NONE),
    }
}

/// What the row's draws are made of, however they are encoded.
struct Drawing {
    pipeline: Handle,
    /// The two draws, the second [`DRAW`] bytes on, and the instances from [`INSTANCES`].
    draws: Handle,
    /// Each corner as a pair of `float`, where a function or a layout reads a buffer of them.
    corners: Option<Handle>,
    word: Option<Handle>,
    arguments: Option<(Handle, [StepResource; 2])>,
    /// The words the row's functions write.
    written: Handle,
    vertex_writes: bool,
    fragment_writes: bool,
    primitive: PrimitiveType,
    count: u32,
    indices: Option<(Handle, IndexType, u32)>,
}

/// The corners a draw of `primitive` takes, as the fixture's `pair_unit` numbers them.
fn corners(primitive: &str, patches: bool) -> Vec<[f32; 2]> {
    let list = [[0, 0], [2, 0], [0, 2], [2, 0], [2, 2], [0, 2]];
    let strips = [
        [0, 0],
        [2, 0],
        [0, 2],
        [2, 2],
        [0, 0],
        [1, 0],
        [0, 2],
        [1, 2],
        [1, 0],
        [2, 0],
        [1, 2],
        [2, 2],
    ];
    let halves = |places: &[[i16; 2]]| {
        let half = |place: &[i16; 2]| place.map(|at| f32::from(at) / 2.0);
        places.iter().map(half).collect()
    };
    let along = |across: u32, count: u32| {
        let place = |at: u32| [(at % across) as f32, (at / across) as f32];
        (0..count).map(place).collect()
    };
    match primitive {
        _ if patches => halves(&strips[..4]),
        "triangles" => halves(&list),
        "strip" => halves(&strips),
        "lines" => along(2, 2 * SIDE),
        _ => along(SIDE, SIDE * SIDE),
    }
}

fn drawing(
    b: &mut Bench<'_>,
    row: &Row<'_>,
    class: &Class,
    (samples, words, written): (u32, Handle, Handle),
) -> Result<Drawing, Abort> {
    let (patches, mesh) = (row.is("draw", "patches"), row.is("draw", "mesh"));
    let commands = row.is("draw", "commands");
    let layered = row.is("place", "layers");
    let constants = constants(row);
    let entry = fragment_entry(class, row.of("others"), row.is("reads", "fetch"));
    let fragment = StageFunction::named(&entry).specialized(&constants);
    let state = color_state(row, class);
    let depth = (row.is("depth", "tested") || row.is("depth", "still"))
        .then_some(PixelFormat::Depth32Float);
    let stencil = row.is("depth", "stencil").then_some(PixelFormat::Stencil8);
    let beside = ColorState::new(PixelFormat::RGBA8Unorm);
    let primitive = row.of("primitive");
    let pipeline = if mesh {
        let nothing = ColorState::new(PixelFormat::Invalid);
        let colors = match row.of("others") {
            "alone" => vec![state],
            "hole" => vec![nothing, state],
            _ => vec![state, beside],
        };
        let mesh = StageFunction::named(match primitive {
            "triangles" => "pair_mesh_triangles",
            "lines" => "pair_mesh_lines",
            _ => "pair_mesh_points",
        });
        let spec = MeshPipelineSpec::new(mesh.specialized(&constants), fragment, &colors);
        b.mesh_pipeline_of(FIXTURE, &spec.over(samples, depth, stencil))?
    } else {
        let colors = match row.of("others") {
            "alone" => vec![Some(state)],
            "hole" => vec![None, Some(state)],
            _ => vec![Some(state), Some(beside)],
        };
        let attributes = row.is("vertices", "attributes");
        let vertex = StageFunction::named(match (patches, attributes) {
            (true, true) => "pair_patch_attributes",
            (true, false) => "pair_patch",
            (false, true) => "pair_vertex_attributes",
            (false, false) => "pair_vertex",
        });
        let vertex = vertex.specialized(&constants);
        let mut spec = RenderPipelineSpec::of(vertex, Some(fragment), &colors)
            .multisampled(samples)
            .depth_stencil(depth, stencil);
        let places = [VertexAttribute::new(0, VertexFormat::Float2, 0, 1)];
        let layouts = [VertexBufferLayout {
            index: 1,
            stride: VertexStride::Bytes(8),
            step: match patches {
                true => VertexStepFunction::PerPatchControlPoint,
                false => VertexStepFunction::PerVertex,
            },
            rate: 1,
        }];
        if attributes {
            spec.vertex_layout = Some(VertexLayout::new(&places, &layouts));
        }
        if patches {
            spec.tessellation = Some(TessellationState::new());
        }
        if layered {
            spec = spec.topology_class(match primitive {
                "lines" => PrimitiveTopologyClass::Line,
                "points" => PrimitiveTopologyClass::Point,
                _ => PrimitiveTopologyClass::Triangle,
            });
        }
        if commands {
            spec = spec.for_indirect_commands();
        }
        b.pipeline(FIXTURE, &spec)?
    };
    let places = corners(primitive, patches);
    let (list, count) = match primitive {
        _ if patches => (PrimitiveType::Triangle, 4),
        "triangles" => (PrimitiveType::Triangle, 6),
        "strip" => (PrimitiveType::TriangleStrip, 4),
        "lines" => (PrimitiveType::Line, 2 * SIDE),
        _ => (PrimitiveType::Point, SIDE * SIDE),
    };
    let order: Vec<u32> = match primitive {
        "triangles" => vec![1, 2, 0, 4, 5, 3],
        "strip" => vec![4, 5, 6, 7, RESTART, 8, 9, 10, 11],
        _ => (0..count).collect(),
    };
    // Eight bytes of the buffer lie before the indices, which no draw reads.
    let indices = match row.of("indices") {
        "none" => None,
        width => {
            let short = width == "short";
            let mut bytes = vec![0; 8];
            for index in &order {
                match short {
                    true => bytes.extend((*index as u16).to_le_bytes()),
                    false => bytes.extend(index.to_le_bytes()),
                }
            }
            let kind = if short {
                IndexType::UInt16
            } else {
                IndexType::UInt32
            };
            Some((b.buffer(&bytes)?, kind, order.len() as u32))
        }
    };
    let corners = match row.is("vertices", "number") {
        true => None,
        false => Some(b.floats(&places.concat())?),
    };
    let word = match row.of("source") {
        "buffer" => Some({
            let mut held = vec![0; 64];
            held.push(WORD);
            b.words(&held)?
        }),
        _ => None,
    };
    let arguments = match row.of("source") {
        "arguments" => {
            let word = b.words(&[0, 0, 0, WORD])?;
            let table = b.arguments(&[
                ArgumentSlot::Address {
                    buffer: word,
                    offset: 12,
                },
                ArgumentSlot::Texture(words),
            ])?;
            Some((
                table,
                [StepResource::Buffer(word), StepResource::Texture(words)],
            ))
        }
        _ => None,
    };
    Ok(Drawing {
        pipeline,
        draws: b.buffer(&draws(row))?,
        corners,
        word,
        arguments,
        written,
        vertex_writes: row.is("writes", "vertex"),
        fragment_writes: row.is("writes", "buffer"),
        primitive: list,
        count,
        indices,
    })
}

/// The bytes of [`Drawing::draws`].
fn draws(row: &Row<'_>) -> Vec<u8> {
    let left = [0.0, 0.0, 4.0, 8.0];
    // The pass's own texels stay where neither draw goes, but for a target that begins undefined.
    let all = row.is("load", "dontcare") || row.is("place", "layers");
    let first = match row.of("depth") {
        "tested" | "stencil" if !row.is("place", "layers") => left,
        _ => WHOLE,
    };
    let second = if all { WHOLE } else { [2.0, 2.0, 6.0, 8.0] };
    let depths = match row.of("depth") {
        "still" => [0.75, 0.25],
        _ => [0.25, 0.5],
    };
    let past = if row.is("raster", "clamped") {
        -0.5
    } else {
        depths[1]
    };
    let turned = row.is("raster", "culled");
    let two = [
        draw_bytes(first, depths[0], 0, false),
        draw_bytes(second, past, 1, turned),
    ];
    let mut bytes = two[0].clone();
    bytes.resize(DRAW as usize, 0);
    bytes.extend(&two[1]);
    bytes.resize(
        INSTANCES as usize + FIRST_INSTANCE as usize * two[0].len(),
        0,
    );
    bytes.extend(two.concat());
    bytes
}

impl Drawing {
    /// The steps that bind what both draws read and write, but for the draws' own buffer.
    fn bound(&self, mesh: bool, commands: bool) -> Vec<RenderStep> {
        let vertex = |buffer, index| match mesh {
            true => RenderStep::MeshBuffer {
                buffer,
                offset: 0,
                index,
            },
            false => RenderStep::vertex_buffer(buffer, index),
        };
        let mut steps = Vec::new();
        if commands {
            // A command's own buffers are addresses: the pass says what they are.
            let read = [Some(self.draws), self.corners, self.word];
            let table = self.arguments.map(|(table, _)| table);
            let read = read.into_iter().chain([table]).flatten();
            let mut resources: Vec<StepResource> = read.map(StepResource::Buffer).collect();
            resources.extend(
                self.indices
                    .map(|(indices, ..)| StepResource::Buffer(indices)),
            );
            steps.push(RenderStep::UseResources {
                resources,
                usage: ResourceUsage::READ,
            });
            if self.vertex_writes || self.fragment_writes {
                steps.push(RenderStep::UseResources {
                    resources: vec![StepResource::Buffer(self.written)],
                    usage: ResourceUsage::READ | ResourceUsage::WRITE,
                });
            }
        } else {
            steps.extend(self.corners.map(|corners| vertex(corners, 1)));
            if self.vertex_writes {
                steps.push(vertex(self.written, 3));
            }
            steps.extend(self.word.map(|buffer| RenderStep::FragmentBuffer {
                buffer,
                offset: 256,
                index: 0,
            }));
            let table = self.arguments.map(|(table, _)| table);
            steps.extend(table.map(|table| RenderStep::fragment_buffer(table, 1)));
            if self.fragment_writes {
                steps.push(RenderStep::fragment_buffer(self.written, 2));
            }
        }
        if let Some((_, reached)) = self.arguments {
            steps.push(RenderStep::UseResources {
                resources: reached.to_vec(),
                usage: ResourceUsage::READ,
            });
        }
        steps
    }

    /// The host's encoding of the two draws as indirect commands.
    fn commands(&self, b: &mut Bench<'_>) -> Result<Handle, Abort> {
        let descriptor = IcbDescriptor {
            command_types: match self.indices {
                Some(_) => IndirectCommandType::DRAW_INDEXED,
                None => IndirectCommandType::DRAW,
            },
            inherit_pipeline_state: true,
            max_vertex_buffer_bind_count: 4,
            max_fragment_buffer_bind_count: 3,
            ..IcbDescriptor::new()
        };
        let command = |tag: u64| {
            use RenderCommandStep as S;
            let vertex = |buffer, offset, index| S::VertexBuffer {
                buffer,
                offset,
                index,
            };
            let fragment = |buffer, offset, index| S::FragmentBuffer {
                buffer,
                offset,
                index,
            };
            let mut steps = vec![vertex(self.draws, tag * DRAW, 0)];
            steps.extend(self.corners.map(|corners| vertex(corners, 0, 1)));
            if self.vertex_writes {
                steps.push(vertex(self.written, 0, 3));
            }
            steps.extend(self.word.map(|word| fragment(word, 256, 0)));
            steps.extend(self.arguments.map(|(table, _)| fragment(table, 0, 1)));
            if self.fragment_writes {
                steps.push(fragment(self.written, 0, 2));
            }
            steps.push(match self.indices {
                None => S::Draw {
                    primitive: self.primitive,
                    first: 0,
                    count: self.count,
                    instances: 1,
                    base_instance: 0,
                },
                Some((indices, index_type, count)) => S::DrawIndexed {
                    primitive: self.primitive,
                    count,
                    index_type,
                    indices,
                    offset: 8,
                    instances: 1,
                    base_vertex: 0,
                    base_instance: 0,
                },
            });
            EncodedCommand::Render(steps)
        };
        b.commands(&descriptor, &[command(0), command(1)])
    }

    /// The draws as `draw` encodes them, each under a visibility result of its own where the pass
    /// counts by `mode`.
    fn drawn(
        &self,
        b: &mut Bench<'_>,
        draw: &str,
        mode: Option<VisibilityResultMode>,
    ) -> Result<Vec<RenderStep>, Abort> {
        let counted = |tag: u64| {
            mode.map(|mode| RenderStep::VisibilityResultMode {
                mode,
                offset: 8 * tag,
            })
        };
        let mut steps: Vec<RenderStep> = counted(0).into_iter().collect();
        let of_instances = RenderStep::VertexBuffer {
            buffer: self.draws,
            offset: INSTANCES,
            index: 0,
        };
        let primitive = self.primitive;
        match draw {
            "commands" => {
                steps.push(RenderStep::ExecuteCommands {
                    commands: self.commands(b)?,
                    first: 0,
                    count: 2,
                });
                return Ok(steps);
            }
            "instanced" => {
                let (indices, index_type, count) = self.indices.expect("the draw takes indices");
                steps.push(of_instances);
                steps.push(RenderStep::DrawIndexed {
                    primitive,
                    count,
                    index_type,
                    indices,
                    offset: 8,
                    instances: 2,
                    base_vertex: 0,
                    base_instance: FIRST_INSTANCE,
                });
                return Ok(steps);
            }
            _ => {}
        }
        // An indirect draw's arguments: the vertices or the indices, one instance, the first of
        // them, the base vertex of an indexed one, and the first instance.
        let places = |tag: u32| match self.indices {
            Some((_, _, count)) => vec![count, 1, 0, 0, FIRST_INSTANCE + tag],
            None => vec![self.count, 1, 0, FIRST_INSTANCE + tag],
        };
        let one = places(0).len() as u64 * 4;
        let arguments = match draw {
            "indirect" | "indexedindirect" => Some(b.words(&[places(0), places(1)].concat())?),
            _ => None,
        };
        let factors = match draw {
            "patches" => Some(b.buffer(&0x3c00_u16.to_le_bytes().repeat(6))?),
            _ => None,
        };
        steps.extend(factors.map(|factors| RenderStep::TessellationFactorBuffer {
            buffer: Some(factors),
            offset: 0,
            instance_stride: 0,
        }));
        for tag in 0..2 {
            if tag > 0 {
                steps.extend(counted(tag));
            }
            steps.push(match draw {
                "indirect" | "indexedindirect" => of_instances.clone(),
                "mesh" => RenderStep::MeshBuffer {
                    buffer: self.draws,
                    offset: tag * DRAW,
                    index: 0,
                },
                _ if tag > 0 => RenderStep::VertexBufferOffset {
                    offset: DRAW,
                    index: 0,
                },
                _ => RenderStep::vertex_buffer(self.draws, 0),
            });
            steps.push(match draw {
                "direct" => crate::scene::draw(primitive, self.count),
                "indexed" => {
                    let (indices, index_type, count) =
                        self.indices.expect("the draw takes indices");
                    RenderStep::DrawIndexedPlain {
                        primitive,
                        count,
                        index_type,
                        indices,
                        offset: 8,
                    }
                }
                "indirect" => RenderStep::DrawIndirect {
                    primitive,
                    arguments: arguments.expect("made above"),
                    offset: tag * one,
                },
                "indexedindirect" => {
                    let (indices, index_type, _) = self.indices.expect("the draw takes indices");
                    RenderStep::DrawIndexedIndirect {
                        primitive,
                        index_type,
                        indices,
                        index_offset: 8,
                        arguments: arguments.expect("made above"),
                        offset: tag * one,
                    }
                }
                "mesh" => RenderStep::DrawMeshThreadgroups {
                    groups: [1; 3],
                    mesh: [1; 3],
                },
                _ => RenderStep::DrawPatches {
                    control_points: 4,
                    first: 0,
                    count: 1,
                    patch_indices: None,
                    patch_index_offset: 0,
                    instances: 1,
                    base_instance: 0,
                },
            });
        }
        // One binding serves both indirect draws.
        if matches!(draw, "indirect" | "indexedindirect") {
            let mut seen = false;
            steps.retain(|step| *step != of_instances || !std::mem::replace(&mut seen, true));
        }
        Ok(steps)
    }
}

/// The depth or stencil state of the row's draws.
fn depth_state(b: &mut Bench<'_>, row: &Row<'_>) -> Result<Option<Handle>, Abort> {
    let mut state = DepthStencilDescriptor::default();
    match row.of("depth") {
        "none" => return Ok(None),
        "stencil" => {
            let mut face = StencilDescriptor::default();
            face.stencil_compare_function = CompareFunction::NotEqual;
            face.depth_stencil_pass_operation = StencilOperation::Replace;
            state.front_face_stencil = face;
            state.back_face_stencil = face;
        }
        depth => {
            state.depth_compare_function = CompareFunction::Less;
            state.depth_write_enabled = depth == "tested";
        }
    }
    b.depth_state(&state).map(Some)
}

/// The steps of the row's `raster`.
fn raster_steps(row: &Row<'_>) -> Vec<RenderStep> {
    let whole = [f64::from(SIDE); 2];
    match row.of("raster") {
        "plain" => Vec::new(),
        "scissor" => vec![RenderStep::Scissor(ScissorBox::new(1, 1, 5, 6))],
        "viewport" => vec![RenderStep::Viewport(ViewportRect::new([2.0, 1.0], whole))],
        "culled" => vec![RenderStep::Cull(CullMode::Back)],
        "clamped" => vec![RenderStep::DepthClip(DepthClipMode::Clamp)],
        _ => vec![RenderStep::Viewport(ViewportRect::new([0.0, 0.0], whole))],
    }
}

/// The attachment beside the row's own, where it has one.
struct Beside {
    color: PassColor,
    /// What holds its texels behind the pass.
    kept: Option<Handle>,
}

pub(super) fn drawn(b: &mut Bench<'_>, row: &Row<'_>) -> Result<(), Abort> {
    let target = target(
        b,
        Wanted {
            class: Class::named(row.of("format")),
            memory: row.of("memory"),
            place: row.of("place"),
            view: row.of("view"),
            samples: 1,
            levels: 1,
            rendered: true,
            written: row.is("before", "kernel"),
            fenced: row.is("fence", "fenced"),
            sibling: row.is("reads", "sibling"),
        },
    )?;
    let class = &target.class;
    let layered = row.is("place", "layers");
    let single = row.is("samples", "one");
    let samples = if single { 1 } else { SAMPLES };
    let size = match row.is("raster", "area") {
        true => [6, 6],
        false => SIZE,
    };
    // A texture of the pass's own size, samples and layers.
    let attachment = |format| {
        let mut spec = TargetSpec::read(format, SIZE).multisampled(samples);
        spec.shape = match (layered, single) {
            (false, _) => None,
            (true, true) => Some(TargetShape::array(2)),
            (true, false) => Some(TargetShape::multisample_array(2)),
        };
        spec
    };
    let memoryless = |format| {
        let mut spec = attachment(format).memoryless();
        spec.shader_read = false;
        spec
    };
    let mut flow = Flow::new(b, row.is("fence", "fenced"))?;

    // What the functions read and write beside the target.
    let words = b.target(&TargetSpec::read(PixelFormat::R32Uint, SIZE))?;
    let whole = Class::named("uint32");
    let mut made = vec![upload(b, &whole, SIBLING, (words, ReadAt::BASE))?];
    let marks = match row.is("writes", "texture") {
        true => {
            let marks =
                b.target(&TargetSpec::read(PixelFormat::R32Uint, [SIDE, 2 * SIDE]).written())?;
            made.push(BlitStep::In {
                from: BufferRows {
                    buffer: b.zeroed((SIDE * SIDE * 8) as usize)?,
                    offset: 0,
                    row_pitch: SIDE * 4,
                },
                size: [SIDE, 2 * SIDE],
                into: marks,
                into_place: TexelPlace::first(ReadAt::BASE),
                plane: Plane::Whole,
            });
            Some(marks)
        }
        false => None,
    };
    if let Some(alias) = target.alias {
        made.push(upload(b, &whole, SIBLING, (alias, ReadAt::BASE))?);
    }
    flow.blit(made);
    if let Some((at, _)) = target.sibling {
        let step = upload(b, class, SIBLING, (target.texture, at))?;
        flow.blit(vec![step]);
    }

    // The samples a row resolves, which it may load.
    let sampled = match row.of("samples") {
        "one" => None,
        "resolved" => Some(b.target(&memoryless(class.format))?),
        _ => Some(b.target(&attachment(class.format))?),
    };
    if let (Some(texture), "load") = (sampled, row.of("load")) {
        for layer in 0..target.parts.len() as u32 {
            let color = PassColor::cleared(texture, CLEAR).placed(AttachmentPlace::slice(layer));
            flow.pass(plain_pass(b, class, samples, color, (WHOLE, SAMPLED))?);
        }
    }

    stands_before(b, row, &mut flow, &target)?;
    flow.relation(row.of("since"));

    // The pass.
    let load = match row.of("load") {
        "clear" => LoadAction::Clear,
        "load" => LoadAction::Load,
        _ => LoadAction::DontCare,
    };
    let mut color = PassColor::cleared(sampled.unwrap_or(target.attached), CLEAR);
    color.load = load;
    color.place = attachment_place(target.place, sampled.is_some());
    color.resolve = sampled.map(|_| target.attached);
    let store = match row.of("samples") {
        "one" => StoreAction::Store,
        "resolved" => StoreAction::MultisampleResolve,
        _ => StoreAction::StoreAndMultisampleResolve,
    };
    let late = row.is("store", "late");
    color.store = if late { StoreAction::Unknown } else { store };
    let beside = match row.of("others") {
        "second" => {
            let texture = b.target(&attachment(PixelFormat::RGBA8Unorm))?;
            let mut color = PassColor::cleared(texture, CLEAR);
            let kept = match single {
                true => texture,
                false => {
                    let mut spec = TargetSpec::read(PixelFormat::RGBA8Unorm, SIZE);
                    spec.shape = layered.then(|| TargetShape::array(2));
                    let resolved = b.target(&spec)?;
                    color.resolve = Some(resolved);
                    color.store = StoreAction::MultisampleResolve;
                    resolved
                }
            };
            Some(Beside {
                color,
                kept: Some(kept),
            })
        }
        "memoryless" => {
            let texture = b.target(&memoryless(PixelFormat::RGBA8Unorm))?;
            Some(Beside {
                color: PassColor::cleared(texture, CLEAR).stored(StoreAction::DontCare),
                kept: None,
            })
        }
        _ => None,
    };
    let mut colors = Vec::new();
    if row.is("others", "hole") {
        colors.push(PassColor::none());
    }
    let index = colors.len() as u32;
    colors.push(color);
    colors.extend(beside.iter().map(|beside| beside.color));
    let mut pass = RenderPass::clearing(colors);
    let store = if single {
        StoreAction::Store
    } else {
        StoreAction::DontCare
    };
    let depth = match row.of("depth") {
        "none" => None,
        "stencil" => {
            let texture = b.target(&attachment(PixelFormat::Stencil8))?;
            pass = pass.with_stencil(PassStencil::cleared(texture, 0).stored(store));
            Some((texture, Element::U8, "stencil"))
        }
        depth => {
            let texture = b.target(&attachment(PixelFormat::Depth32Float))?;
            let clear = if depth == "tested" { 1.0 } else { 0.5 };
            pass = pass.with_depth(PassDepth::cleared(texture, clear).stored(store));
            Some((texture, Element::F32, "depth"))
        }
    };
    if row.is("raster", "area") {
        pass.size = Some(size);
    }
    if layered {
        pass.array_length = 2;
    }
    let mode = match row.of("counts") {
        "none" => None,
        "boolean" => Some(VisibilityResultMode::Boolean),
        _ => Some(VisibilityResultMode::Counting),
    };
    let counts = b.zeroed(16)?;
    if mode.is_some() {
        pass = pass.counting_into(counts);
    }
    let written = b.zeroed(WRITTEN * 4)?;
    let drawing = drawing(b, row, class, (samples, words, written))?;
    let mut steps = vec![RenderStep::Pipeline(drawing.pipeline)];
    if let Some(state) = depth_state(b, row)? {
        steps.push(RenderStep::DepthStencilState(state));
        if row.is("depth", "stencil") {
            steps.push(RenderStep::StencilReference(1));
        }
    }
    steps.extend(raster_steps(row));
    if row.is("blend", "constant") {
        let channels = [1.0, 0.0, 0.0, 1.0];
        steps.push(RenderStep::BlendColor(BlendColorChannels::new(channels)));
    }
    if row.is("source", "bytes") {
        steps.push(RenderStep::FragmentBytes {
            bytes: bytes_of(&[WORD]),
            index: 0,
        });
    }
    let texture = |texture, index| RenderStep::FragmentTexture { texture, index };
    if row.is("source", "texture") {
        steps.push(texture(words, 0));
    }
    steps.extend(marks.map(|marks| texture(marks, 1)));
    steps.extend(target.sibling.map(|(_, view)| texture(view, 2)));
    let draw = row.of("draw");
    steps.extend(drawing.bound(draw == "mesh", draw == "commands"));
    steps.extend(drawing.drawn(b, draw, mode)?);
    if late {
        steps.push(RenderStep::ColorStoreAction {
            action: match row.of("samples") {
                "one" => StoreAction::Store,
                "resolved" => StoreAction::MultisampleResolve,
                _ => StoreAction::StoreAndMultisampleResolve,
            },
            index,
        });
    }
    flow.pass(pass.drawing(steps));

    flow.relation(row.of("until"));
    let mut shown = stands_after(b, row.of("after"), &mut flow, &target, size)?;

    // What the pass left beside the target.
    let mut last = Vec::new();
    let layers: Vec<ReadAt> = (0..target.parts.len() as u32)
        .map(|layer| ReadAt::new(0, layer))
        .collect();
    let mut out = |b: &mut Bench<'_>, name: &str, texture, of| -> Result<(), Abort> {
        for at in &layers {
            let name = match layers.len() {
                1 => name.to_owned(),
                _ => format!("{name}-{}", at.slice),
            };
            let (step, copied) = copied_out(b, name, (texture, *at, Plane::Whole), size, of)?;
            last.push(step);
            shown.push(copied);
        }
        Ok(())
    };
    if let Some(kept) = beside.and_then(|beside| beside.kept) {
        out(b, "second", kept, (Element::U8, 4))?;
    }
    if let Some((texture, element, name)) = depth.filter(|_| single) {
        out(b, name, texture, (element, 1))?;
    }
    if let (Some(texture), true) = (sampled, row.is("samples", "kept")) {
        let mut spec = TargetSpec::read(class.format, SIZE);
        spec.shape = layered.then(|| TargetShape::array(2));
        let resolved = b.target(&spec)?;
        for layer in 0..target.parts.len() as u32 {
            let color = PassColor::loaded(texture)
                .placed(AttachmentPlace::slice(layer).resolving_into(0, layer))
                .resolving(resolved)
                .stored(StoreAction::MultisampleResolve);
            // Metal's validation layer refuses a pass that loads and draws nothing, so this one draws
            // outside the target.
            flow.pass(plain_pass(b, class, samples, color, (OUTSIDE, 0))?);
        }
        out(b, "kept", resolved, (class.element, class.lanes))?;
    }
    if !last.is_empty() {
        flow.blit(last);
    }
    flow.run(b)?;

    if row.is("after", "host") {
        shows_host(b, &target, size)?;
    }
    shows_copied(b, class, shown, size)?;
    if row.is("writes", "buffer") || row.is("writes", "vertex") {
        let bytes = b.read(written, WRITTEN * 4)?;
        b.shows("written", bytes, Element::U32, SIDE);
    }
    if let Some(marks) = marks {
        b.shows_texels("marks", marks, [SIDE, 2 * SIDE], Element::U32, 1)?;
    }
    if let Some(mode) = mode {
        let bytes = b.read(counts, 16)?;
        for (tag, count) in bytes.as_chunks::<8>().0.iter().enumerate() {
            let count = u64::from_le_bytes(*count);
            // A boolean result is any number but 0.
            let count = match mode {
                VisibilityResultMode::Boolean => Value::Bool(count != 0),
                _ => Value::Uint(count),
            };
            b.shows_value(&format!("count-{tag}"), count);
        }
    }
    Ok(())
}
